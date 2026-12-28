"""Point pi, opencode and hermes at the local mlx server by editing their config files.

Each file is backed up once (file + '.bak-mlxtui') before the first change.
"""
import json
import os
import re
import shutil

from .config import HOME
from .server import served_model_id

PROVIDER = "mlx_lm"        # provider id used in pi and opencode
HERMES_PROVIDER = "mlx-local"

PATHS = {
    "pi": os.path.join(HOME, ".pi", "agent", "models.json"),
    "pi-settings": os.path.join(HOME, ".pi", "agent", "settings.json"),
    "opencode": os.path.join(HOME, ".config", "opencode", "opencode.jsonc"),
    "hermes": os.path.join(HOME, ".hermes", "config.yaml"),
    "hermes-mlx": os.path.join(HOME, ".hermes", "profiles", "mlx", "config.yaml"),
}
LABELS = {"pi": "pi", "opencode": "opencode", "hermes": "hermes (default)", "hermes-mlx": "hermes -p mlx"}


def installed_clients():
    """Tools whose config file exists on this Mac."""
    found = [k for k in LABELS if os.path.exists(PATHS[k])]
    if os.path.exists(PATHS["pi-settings"]) and "pi" not in found and os.path.exists(PATHS["pi"]):
        found.append("pi")
    return found


def _backup(p):
    if os.path.exists(p) and not os.path.exists(p + ".bak-mlxtui"):
        shutil.copy2(p, p + ".bak-mlxtui")


def _jload(p):
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _jsave(p, d):
    _backup(p)
    with open(p, "w") as f:
        json.dump(d, f, indent=2)


def _yaml_block(lines):
    return next((i for i, l in enumerate(lines) if re.match(r"^model:\s*$", l)), None)


def _yaml_get(path, key):
    with open(path) as f:
        lines = f.read().split("\n")
    st = _yaml_block(lines)
    if st is None:
        return None
    for l in lines[st + 1:]:
        if re.match(r"^\S", l):
            break
        m = re.match(rf"^\s+{key}:\s*(.*)$", l)
        if m:
            return m.group(1).strip().strip("'\"")
    return None


def _yaml_set(path, **kv):
    _backup(path)
    with open(path) as f:
        lines = f.read().split("\n")
    st = _yaml_block(lines)
    if st is None:
        raise RuntimeError("no top-level model: block in " + path)
    end = st + 1
    while end < len(lines) and (lines[end].startswith(" ") or lines[end] == ""):
        end += 1
    for k, v in kv.items():
        for i in range(st + 1, end):
            if re.match(rf"^\s+{k}:", lines[i]):
                lines[i] = re.sub(rf"^(\s+{k}:).*$", lambda m: f"{m.group(1)} {v}", lines[i])
                break
        else:
            lines.insert(st + 1, f"  {k}: {v}")
            end += 1
    with open(path, "w") as f:
        f.write("\n".join(lines))


def _yaml_ensure_provider(path, port, model_id):
    """Add (or refresh) the local provider block under providers: in a hermes config."""
    with open(path) as f:
        lines = f.read().split("\n")
    block = [f"  {HERMES_PROVIDER}:", f"    name: Local mlx server (127.0.0.1:{port})",
             f"    base_url: http://127.0.0.1:{port}/v1", "    api_key: not-needed",
             f"    default_model: {model_id}", "    discover_models: false",
             "    request_timeout_seconds: 600", "    stale_timeout_seconds: 1200",
             "    models:", f"      {model_id}: {{}}"]
    for i, l in enumerate(lines):
        if l == f"  {HERMES_PROVIDER}:":
            j = i + 1
            while j < len(lines) and (lines[j].startswith("    ") or lines[j] == ""):
                j += 1
            del lines[i:j]
            break
    p = next((i for i, l in enumerate(lines) if re.match(r"^providers:\s*$", l)), None)
    if p is None:
        lines += ["providers:"] + block
    else:
        lines[p + 1:p + 1] = block
    _backup(path)
    with open(path, "w") as f:
        f.write("\n".join(lines))


def client_points_at_mlx(name):
    """True if the tool's config already uses the local server."""
    try:
        if name == "opencode":
            return _jload(PATHS[name]).get("model", "").startswith(PROVIDER + "/")
        if name == "pi":
            return _jload(PATHS["pi-settings"]).get("defaultProvider") == PROVIDER
        if name == "hermes":
            return _yaml_get(PATHS[name], "provider") == HERMES_PROVIDER
        if name == "hermes-mlx":
            return "8888" not in (_yaml_get(PATHS[name], "base_url") or "")
    except (OSError, ValueError):
        return False
    return False


def set_hermes_mlx_context(tokens):
    """Set the context window hermes -p mlx will budget for."""
    _yaml_set(PATHS["hermes-mlx"], context_length=str(tokens))


def refresh_mlx_clients(c):
    """After a model or engine change, re-point every installed tool that already uses the local
    server, so it knows the new model id. Tools on Unsloth are left alone. Returns one-line notes."""
    notes = []
    for name in installed_clients():
        if not client_points_at_mlx(name):
            continue
        try:
            notes.append(set_client(name, c))
        except (OSError, ValueError) as e:
            notes.append(f"{name}: not updated ({e})")
    return notes


def tool_context(c):
    """Context window to tell the tools, from the settings. Falls back to 65536 if the value is not a number."""
    try:
        return max(1024, int(str(c.get("tool_context", "")).strip()))
    except ValueError:
        return 65536


def set_client(name, c):
    """Point one tool at the local server. Returns a one-line result."""
    mlx_url = f"http://127.0.0.1:{c['port']}/v1"
    ctx = tool_context(c)
    mid = served_model_id(c)
    if name == "opencode":
        d = _jload(PATHS[name])
        d.setdefault("provider", {})[PROVIDER] = {
            "npm": "@ai-sdk/openai-compatible", "name": "Local mlx server",
            "options": {"baseURL": mlx_url, "apiKey": "not-needed"},
            "models": {mid: {"name": "Local model", "limit": {"context": ctx, "output": 16384}}}}
        d["model"] = d["small_model"] = f"{PROVIDER}/{mid}"
        _jsave(PATHS[name], d)
        return f"opencode -> {d['model']}"
    if name == "pi":
        m = _jload(PATHS["pi"])
        s = _jload(PATHS["pi-settings"])
        zero = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        inputs = ["text", "image"] if c.get("engine") == "mlx_vlm" else ["text"]
        m.setdefault("providers", {})[PROVIDER] = {
            "baseUrl": mlx_url, "api": "openai-completions", "apiKey": "not-needed",
            "models": [{"id": mid, "name": "Local mlx server", "reasoning": False,
                        "input": inputs, "contextWindow": ctx, "maxTokens": 16384, "cost": zero}]}
        s["defaultProvider"], s["defaultModel"] = PROVIDER, mid
        _jsave(PATHS["pi"], m)
        _jsave(PATHS["pi-settings"], s)
        return f"pi -> {PROVIDER}/{mid}"
    if name == "hermes":
        p = PATHS[name]
        _yaml_ensure_provider(p, c["port"], mid)
        _yaml_set(p, provider=HERMES_PROVIDER, default=mid)
        return f"hermes -> {HERMES_PROVIDER} / {mid}"
    if name == "hermes-mlx":
        p = PATHS[name]
        _yaml_set(p, base_url=mlx_url, default=mid, api_key="not-needed")
        return f"hermes -p mlx -> {mlx_url}"
    return "unknown tool"
