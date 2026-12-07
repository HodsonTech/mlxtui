"""Find MLX models in Hugging Face cache folders and decide which engine should serve each one."""
import json
import os
import subprocess

# Run by the configured Python to list the model types each engine package knows.
_PROBE = (
    "import importlib.util, json, pkgutil\n"
    "out = {}\n"
    "for pkg in ('mlx_lm', 'mlx_vlm'):\n"
    "    try:\n"
    "        spec = importlib.util.find_spec(pkg + '.models')\n"
    "        out[pkg] = sorted(n for _, n, _ in pkgutil.iter_modules(spec.submodule_search_locations))\n"
    "    except Exception:\n"
    "        out[pkg] = []\n"
    "print(json.dumps(out))\n"
)


def probe_types(python):
    """Return {'mlx_lm': [...], 'mlx_vlm': [...]} for a Python interpreter, or {} if it fails."""
    if not python or not os.path.exists(python):
        return {}
    try:
        out = subprocess.check_output([python, "-c", _PROBE], text=True, timeout=60, stderr=subprocess.DEVNULL)
        return json.loads(out.strip().splitlines()[-1])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return {}


def latest_snapshot(root, repo):
    snaps = os.path.join(root, "hub", "models--" + repo.replace("/", "--"), "snapshots")
    try:
        dirs = [os.path.join(snaps, x) for x in os.listdir(snaps)
                if not x.startswith(".") and os.path.isdir(os.path.join(snaps, x))]
    except OSError:
        return None
    return max(dirs, key=os.path.getmtime) if dirs else None


def find_models(roots):
    """Return [(repo_id, cache_root, size_bytes)] for every MLX-style (safetensors) model in the given roots."""
    found, seen = [], set()
    for root in roots:
        hub = os.path.join(root, "hub")
        if not os.path.isdir(hub):
            continue
        for d in sorted(os.listdir(hub)):
            if not d.startswith("models--"):
                continue
            repo = d[len("models--"):].replace("--", "/", 1)
            if repo in seen:
                continue
            snap = latest_snapshot(root, repo)
            if not snap or "config.json" not in os.listdir(snap):
                continue
            weights = [f for f in os.listdir(snap) if f.endswith(".safetensors")]
            if not weights:
                continue
            size = sum(os.stat(os.path.join(snap, f)).st_size for f in weights)
            seen.add(repo)
            found.append((repo, root, size))
    found.sort(key=lambda m: m[0].lower())
    return found


def has_vision_weights(snap):
    idx = os.path.join(snap, "model.safetensors.index.json")
    if not os.path.exists(idx):
        return False  # single-file weights: can't tell from the index
    with open(idx) as f:
        keys = json.load(f).get("weight_map", {}).keys()
    return any(any(t in k for t in ("vision", "visual", "image")) for k in keys)


def model_engine(repo, root, supported=None):
    """'mlx_vlm' if the model has vision weights or mlx_lm cannot load its type; otherwise 'mlx_lm'.

    supported: {'mlx_lm': [types], 'mlx_vlm': [types]} from setup. Without it only vision weights decide.
    """
    snap = latest_snapshot(root, repo)
    if not snap:
        return None
    try:
        with open(os.path.join(snap, "config.json")) as f:
            mtype = json.load(f).get("model_type", "")
    except (OSError, ValueError):
        return None
    lm_knows = True if not supported else mtype in supported.get("mlx_lm", [])
    if has_vision_weights(snap) or not lm_knows:
        return "mlx_vlm"
    return "mlx_lm"
