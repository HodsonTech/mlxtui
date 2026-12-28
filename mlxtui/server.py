"""Build, start and stop the mlx-lm or mlx-vlm server."""
import os
import shlex
import signal
import subprocess
import time
import urllib.request

from .config import LOG, LOG_DIR


def served_model_id(c):
    """The name clients must ask for. mlx_lm answers to the alias 'default_model'; mlx_vlm needs the real repo id."""
    return c["model"] if c.get("engine") == "mlx_vlm" else "default_model"


def server_cmd(c):
    if c.get("engine") == "mlx_vlm":
        cmd = [c.get("python_vlm") or c.get("python_lm"), "-m", "mlx_vlm.server",
               "--model", c["model"], "--host", c["host"], "--port", str(c["port"])]
    else:
        cmd = [c.get("python_lm"), "-m", "mlx_lm", "server",
               "--model", c["model"], "--host", c["host"], "--port", str(c["port"]),
               "--temp", c["temp"], "--top-p", c["top_p"], "--max-tokens", c["max_tokens"]]
        if c["top_k"] not in ("", "0"):
            cmd += ["--top-k", c["top_k"]]
        if c["min_p"] not in ("", "0", "0.0"):
            cmd += ["--min-p", c["min_p"]]
        if c["thinking"] == "off":
            cmd += ["--chat-template-args", '{"enable_thinking": false}']
        if c["kv_bits"] != "off":
            cmd += ["--kv-bits", c["kv_bits"]]
    if c["extra"].strip():
        try:
            extra = shlex.split(c["extra"])
        except ValueError:
            extra = []
        if c.get("engine") == "mlx_vlm":
            # --prompt-cache-* are mlx_lm flags; mlx_vlm.server rejects them and exits at once.
            cleaned, skip = [], False
            for a in extra:
                if skip:
                    skip = False
                    continue
                if a.startswith("--prompt-cache"):
                    skip = not ("=" in a)
                    continue
                cleaned.append(a)
            extra = cleaned
        cmd += extra
    return cmd


def failure_lines(n=8):
    """The error lines from the last server log, for showing why a start failed."""
    try:
        with open(LOG, errors="replace") as f:
            lines = [l.strip() for l in f.read().splitlines() if l.strip()]
    except OSError:
        return []
    hits = [i for i, l in enumerate(lines) if "error" in l.lower() or "traceback" in l.lower()]
    if not hits:
        return lines[-n:]
    return lines[hits[-1]:hits[-1] + n]


def server_pids():
    try:
        out = subprocess.check_output(["pgrep", "-f", r"mlx_lm server|mlx_lm\.server|mlx_vlm\.server"], text=True)
    except subprocess.CalledProcessError:
        return []
    me = os.getpid()
    return [int(p) for p in out.split() if int(p) != me]


LOAD_START = ("Pre-loading language model", "Loading model:")
LOAD_DONE = ("Language model ready", "Model and processor loaded successfully")


def load_state():
    """'preloading' or 'loaded' from the current server log, or None if the log shows no load."""
    try:
        with open(LOG, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    start = max((i for i, l in enumerate(lines) if any(s in l for s in LOAD_START)), default=None)
    if start is None:
        return None
    done = any(any(d in l for d in LOAD_DONE) for l in lines[start:])
    return "loaded" if done else "preloading"


def api_state(c):
    """'stopped' | 'preloading' | 'loading' | 'ready'"""
    if not server_pids():
        return "stopped"
    if load_state() == "preloading":
        return "preloading"
    host = "127.0.0.1" if c["host"] == "0.0.0.0" else c["host"]
    try:
        urllib.request.urlopen(f"http://{host}:{c['port']}/v1/models", timeout=0.6)
        return "ready"
    except Exception:
        return "loading"


def start(c):
    if server_pids():
        return "A server is already running - stop it first (X)."
    py = c.get("python_vlm") if c.get("engine") == "mlx_vlm" else c.get("python_lm")
    if not py:
        return "No Python set for this engine - run: mlxtui --setup"
    if not c.get("model"):
        return "No model chosen - press Enter on Model to pick one."
    os.makedirs(LOG_DIR, exist_ok=True)
    root = c.get("model_root") or (c["cache_roots"][0] if c["cache_roots"] else "")
    env = dict(os.environ, HF_HOME=root, HF_HUB_OFFLINE="1")
    if os.path.isdir(c["model"]):  # a local folder needs no download lookups
        env.pop("HF_HUB_OFFLINE")
    note = ""
    if c.get("auto_context", True) and c.get("engine") != "mlx_vlm":
        from .context import recommend  # local import: clients imports this module
        ctx, note = recommend(c)
        if ctx and "hermes-mlx" in c.get("clients", []):
            from . import clients
            try:
                clients.set_hermes_mlx_context(ctx)
            except (OSError, RuntimeError) as e:
                note += f" (hermes not updated: {e})"
    with open(LOG, "w") as lf:
        subprocess.Popen(server_cmd(c), stdout=lf, stderr=lf, env=env, start_new_session=True)
    msg = "Starting... loading weights (30-60s for big models)."
    return f"{msg} {note}" if note else msg


def stop():
    pids = server_pids()
    if not pids:
        return "Not running."
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    for _ in range(30):
        if not server_pids():
            return "Stopped."
        time.sleep(0.2)
    for p in server_pids():
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    return "Stopped (forced)."
