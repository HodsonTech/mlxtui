"""Paths and saved settings. Nothing personal is hard-coded here; setup fills in the config file."""
import copy
import json
import os

HOME = os.path.expanduser("~")
CONFIG_DIR = os.environ.get("MLXTUI_CONFIG_DIR", os.path.join(HOME, ".config", "mlxtui"))
CONFIG = os.path.join(CONFIG_DIR, "config.json")
LOG_DIR = os.environ.get("MLXTUI_LOG_DIR", os.path.join(HOME, "Library", "Logs", "mlxtui"))
LOG = os.path.join(LOG_DIR, "server.log")


def default_cache_root():
    """Folder that holds hub/ for Hugging Face downloads, using the same rules as huggingface_hub."""
    hub = os.environ.get("HF_HUB_CACHE")
    if hub:
        return os.path.dirname(os.path.normpath(os.path.expanduser(hub)))
    home = os.environ.get("HF_HOME")
    if home:
        return os.path.expanduser(home)
    return os.path.join(HOME, ".cache", "huggingface")


DEFAULTS = {
    "model": "",                      # repo id or local folder; blank = first model found
    "model_root": "",                 # cache folder the chosen model was found in
    "engine": "mlx_lm",               # mlx_lm (text) or mlx_vlm (vision)
    "cache_roots": [],                # filled in by setup
    "python_lm": "",                  # Python that can run `-m mlx_lm`
    "python_vlm": "",                 # Python that can run `-m mlx_vlm`
    "supported": {},                  # model types each engine can load (from setup)
    "host": "127.0.0.1",
    "port": "8080",
    "temp": "1.0",
    "top_p": "0.95",
    "top_k": "64",
    "min_p": "0",
    "max_tokens": "8192",
    "thinking": "default",
    "kv_bits": "off",
    "auto_context": True,             # size the context window from free memory at each start
    "context_margin_gb": "6",         # RAM kept free for other apps when auto_context is on
    "extra": "",
    "tool_context": "65536",          # context window the tools (pi, opencode, hermes) are told to use
    "clients": [],                    # tools mlxtui manages, e.g. ["pi", "opencode"]
}


def load():
    c = copy.deepcopy(DEFAULTS)
    if not c["cache_roots"]:
        c["cache_roots"] = [default_cache_root()]
    try:
        with open(CONFIG) as f:
            saved = json.load(f)
        c.update({k: v for k, v in saved.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    # The standard Hugging Face cache is always scanned, plus any extra folders saved in config.
    default = default_cache_root()
    if default not in c["cache_roots"]:
        c["cache_roots"] = [default] + list(c["cache_roots"])
    return c


def save(c):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG, "w") as f:
        json.dump(c, f, indent=2)
