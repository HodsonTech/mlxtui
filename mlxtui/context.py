"""Work out the largest context window that fits in free memory when the server starts.

The model weights are already resident when this is called, so the budget is the RAM the
OS can still hand out (free + inactive + speculative + purgeable pages), minus a safety margin.
Swap is not counted: the model's GPU memory must stay resident, and swapped pages would
make generation crawl or fail.
"""
import json
import os
import re
import subprocess

from .models import latest_snapshot

CANDIDATES = [16384, 32768, 65536, 131072, 262144, 524288, 1048576]


def kv_bytes_per_token(config, kv_bits="off"):
    """Size of the KV cache for one token, from a model's config.json values."""
    layers = config["num_hidden_layers"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    bits = 16 if kv_bits in ("off", "", None) else int(kv_bits)
    return 2 * layers * kv_heads * head_dim * bits / 8


def pick_context(per_token_bytes, budget_bytes, native_max):
    """Largest standard context size whose KV cache fits the budget. 0 if none fits."""
    best = 0
    for ctx in CANDIDATES:
        if ctx > native_max:
            break
        if per_token_bytes * ctx <= budget_bytes:
            best = ctx
    return best


def reclaimable_bytes():
    """RAM macOS can hand out without swapping: free + inactive + speculative + purgeable."""
    out = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = {k.strip(): int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", out, re.M)}
    keys = ["Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"]
    return sum(pages.get(k, 0) for k in keys) * page


def gpu_wired_bytes():
    """The GPU's wired-memory limit (iogpu.wired_limit_mb), or 0 when macOS reports none."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"], text=True)
        return int(out.strip()) * 1048576
    except (subprocess.SubprocessError, ValueError, OSError):
        return 0


def weight_bytes(folder):
    return sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(".safetensors"))


def model_dir(c):
    """Folder holding the model's config.json: a local folder, or the newest cached snapshot."""
    if os.path.isdir(c["model"]):
        return c["model"]
    root = c.get("model_root") or (c["cache_roots"][0] if c["cache_roots"] else "")
    return latest_snapshot(root, c["model"])


def recommend(c):
    """Return (context_tokens, note). context_tokens is 0 when no recommendation could be made."""
    folder = model_dir(c)
    if not folder:
        return 0, "auto context skipped: model folder not found"
    try:
        with open(os.path.join(folder, "config.json")) as f:
            config = json.load(f)
        per_token = kv_bytes_per_token(config, c.get("kv_bits", "off"))
        native = config.get("max_position_embeddings", 262144)
        margin = float(c.get("context_margin_gb", 6)) * 1e9
        budget = reclaimable_bytes() - margin
        wired = gpu_wired_bytes()
        if wired:  # the KV cache lives on the GPU, so it must also fit under the GPU's limit
            budget = min(budget, wired - weight_bytes(folder))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        return 0, f"auto context skipped: {e}"
    ctx = pick_context(per_token, budget, native)
    if not ctx:
        return 0, f"auto context: nothing fits in {budget / 1e9:.1f} GB of KV room"
    return ctx, f"auto context: {ctx} tokens ({budget / 1e9:.1f} GB KV room after {margin / 1e9:.0f} GB margin)"
