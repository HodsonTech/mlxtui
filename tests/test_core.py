"""Tests for model discovery, engine choice, server commands and tool config edits.

Run with:  python3 -m unittest discover -s tests -v
Everything happens in temporary folders; your real config and caches are never touched.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlxtui import clients, context, server  # noqa: E402
from mlxtui.context import kv_bytes_per_token, pick_context, recommend  # noqa: E402
from mlxtui.models import find_models, has_vision_weights, model_engine  # noqa: E402
from mlxtui.server import served_model_id, server_cmd  # noqa: E402


def make_model(root, repo, model_type, weight_keys=None, weights_file="model.safetensors"):
    snap = os.path.join(root, "hub", "models--" + repo.replace("/", "--"), "snapshots", "abc123")
    os.makedirs(snap, exist_ok=True)
    with open(os.path.join(snap, "config.json"), "w") as f:
        json.dump({"model_type": model_type}, f)
    with open(os.path.join(snap, weights_file), "wb") as f:
        f.write(b"x" * 1000)
    if weight_keys is not None:
        with open(os.path.join(snap, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {k: weights_file for k in weight_keys}}, f)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "cache")
        make_model(self.root, "org/text-only", "llama", weight_keys=["model.layers.0.weight"])
        make_model(self.root, "org/vision", "gemma4", weight_keys=["model.layers.0.weight", "vision_tower.x"])
        make_model(self.root, "org/unknown-type", "newarch", weight_keys=["layers.0.weight"])
        os.makedirs(os.path.join(self.root, "hub", "models--org--no-weights", "snapshots", "x"))

    def test_find_models_skips_folders_without_weights(self):
        repos = [r for r, _, _ in find_models([self.root])]
        self.assertEqual(repos, ["org/text-only", "org/unknown-type", "org/vision"])

    def test_find_models_dedupes_across_roots(self):
        other = os.path.join(self.tmp, "other")
        make_model(other, "org/text-only", "llama")
        found = find_models([self.root, other])
        self.assertEqual([r for r, _, _ in found].count("org/text-only"), 1)

    def test_vision_weights_detected(self):
        snap = os.path.join(self.root, "hub", "models--org--vision", "snapshots", "abc123")
        self.assertTrue(has_vision_weights(snap))
        snap = os.path.join(self.root, "hub", "models--org--text-only", "snapshots", "abc123")
        self.assertFalse(has_vision_weights(snap))

    def test_engine_choice(self):
        supported = {"mlx_lm": ["llama", "gemma4"], "mlx_vlm": ["gemma4", "newarch"]}
        self.assertEqual(model_engine("org/text-only", self.root, supported), "mlx_lm")
        self.assertEqual(model_engine("org/vision", self.root, supported), "mlx_vlm")
        self.assertEqual(model_engine("org/unknown-type", self.root, supported), "mlx_vlm")

    def test_engine_without_supported_list_uses_vision_only(self):
        self.assertEqual(model_engine("org/text-only", self.root), "mlx_lm")
        self.assertEqual(model_engine("org/vision", self.root), "mlx_vlm")


class ServerTests(unittest.TestCase):
    base = {"model": "org/m", "engine": "mlx_lm", "python_lm": "/py/lm", "python_vlm": "/py/vlm",
            "host": "127.0.0.1", "port": "8080", "temp": "1.0", "top_p": "0.95", "top_k": "64",
            "min_p": "0", "max_tokens": "8192", "thinking": "default", "kv_bits": "off", "extra": ""}

    def test_text_engine_command(self):
        cmd = server_cmd(self.base)
        self.assertEqual(cmd[:4], ["/py/lm", "-m", "mlx_lm", "server"])
        self.assertIn("--top-k", cmd)
        self.assertNotIn("--min-p", cmd)

    def test_vision_engine_command_uses_vlm_python(self):
        c = dict(self.base, engine="mlx_vlm")
        self.assertEqual(server_cmd(c)[:3], ["/py/vlm", "-m", "mlx_vlm.server"])

    def test_model_names_by_engine(self):
        self.assertEqual(served_model_id(self.base), "default_model")
        self.assertEqual(served_model_id(dict(self.base, engine="mlx_vlm")), "org/m")

    def test_extra_args_are_appended(self):
        cmd = server_cmd(dict(self.base, extra="--prompt-cache-size 4"))
        self.assertEqual(cmd[-2:], ["--prompt-cache-size", "4"])


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = dict(clients.PATHS)
        t = self.tmp
        clients.PATHS.update({
            "pi": os.path.join(t, "pi", "models.json"),
            "pi-settings": os.path.join(t, "pi", "settings.json"),
            "opencode": os.path.join(t, "oc", "opencode.jsonc"),
            "hermes": os.path.join(t, "hermes", "config.yaml"),
            "hermes-mlx": os.path.join(t, "hermes", "mlx", "config.yaml"),
        })
        for p in (clients.PATHS["pi"], clients.PATHS["opencode"]):
            os.makedirs(os.path.dirname(p), exist_ok=True)
        os.makedirs(os.path.dirname(clients.PATHS["hermes-mlx"]), exist_ok=True)
        os.makedirs(os.path.dirname(clients.PATHS["hermes"]), exist_ok=True)
        with open(clients.PATHS["pi"], "w") as f:
            json.dump({"providers": {}}, f)
        with open(clients.PATHS["pi-settings"], "w") as f:
            json.dump({}, f)
        with open(clients.PATHS["opencode"], "w") as f:
            json.dump({}, f)
        with open(clients.PATHS["hermes"], "w") as f:
            f.write("model:\n  default: old\n  provider: other\n")
        with open(clients.PATHS["hermes-mlx"], "w") as f:
            f.write("model:\n  provider: custom\n  base_url: http://x:8888/v1\n  default: old\n")

    def tearDown(self):
        clients.PATHS.clear()
        clients.PATHS.update(self.saved)

    def cfg(self, engine="mlx_vlm"):
        return {"model": "example-org/Test-Model", "engine": engine, "port": "8080"}

    def test_pi_gets_real_model_name_and_image_input_for_vision(self):
        clients.set_client("pi", self.cfg())
        with open(clients.PATHS["pi"]) as f:
            m = json.load(f)
        entry = m["providers"]["mlx_lm"]["models"][0]
        self.assertEqual(entry["id"], "example-org/Test-Model")
        self.assertEqual(entry["input"], ["text", "image"])
        self.assertTrue(clients.client_points_at_mlx("pi"))

    def test_text_engine_uses_alias(self):
        clients.set_client("opencode", self.cfg(engine="mlx_lm"))
        with open(clients.PATHS["opencode"]) as f:
            self.assertEqual(json.load(f)["model"], "mlx_lm/default_model")

    def test_hermes_switch_and_backup(self):
        clients.set_client("hermes", self.cfg())
        with open(clients.PATHS["hermes"]) as f:
            text = f.read()
        self.assertIn("provider: mlx-local", text)
        self.assertIn("default: example-org/Test-Model", text)
        self.assertTrue(os.path.exists(clients.PATHS["hermes"] + ".bak-mlxtui"))

    def test_hermes_mlx_profile(self):
        clients.set_client("hermes-mlx", self.cfg())
        with open(clients.PATHS["hermes-mlx"]) as f:
            text = f.read()
        self.assertIn("base_url: http://127.0.0.1:8080/v1", text)
        self.assertIn("default: example-org/Test-Model", text)


class ContextTests(unittest.TestCase):
    # Qwen3-Coder-30B-A3B shape: 48 layers, 4 KV heads, head dim 128
    CFG = {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128,
           "hidden_size": 2048, "num_attention_heads": 32, "max_position_embeddings": 262144}

    def test_kv_bytes_per_token(self):
        self.assertEqual(kv_bytes_per_token(self.CFG, "off"), 98304)   # 16-bit
        self.assertEqual(kv_bytes_per_token(self.CFG, "8"), 49152)
        self.assertEqual(kv_bytes_per_token(self.CFG, "4"), 24576)

    def test_head_dim_falls_back_to_hidden_size(self):
        cfg = dict(self.CFG)
        del cfg["head_dim"]
        # 2048 hidden / 32 heads = head dim 64, so half the 128-dim cost
        self.assertEqual(kv_bytes_per_token(cfg, "off"), 2 * 48 * 4 * 64 * 16 / 8)

    def test_pick_context_respects_budget(self):
        per_token = kv_bytes_per_token(self.CFG, "8")
        # 6.4 GB is exactly 128k at 8-bit; a bit less than that must drop to 64k
        self.assertEqual(pick_context(per_token, 6.5e9, 262144), 131072)
        self.assertEqual(pick_context(per_token, 6.0e9, 262144), 65536)

    def test_pick_context_respects_native_max(self):
        per_token = kv_bytes_per_token(self.CFG, "8")
        self.assertEqual(pick_context(per_token, 1e12, 65536), 65536)

    def test_pick_context_nothing_fits(self):
        self.assertEqual(pick_context(98304, 1e6, 262144), 0)

    def test_recommend_uses_model_folder_and_margin(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(self.CFG, f)
            c = {"model": d, "kv_bits": "8", "context_margin_gb": "6"}
            with mock.patch.object(context, "reclaimable_bytes", return_value=20e9):
                ctx, note = recommend(c)
            # 20 GB - 6 GB margin = 14 GB budget; 14 GB / 49152 B per token ~ 285k, capped at native 262144
            self.assertEqual(ctx, 262144)
            self.assertIn("auto context", note)

    def test_start_writes_hermes_context_when_managed(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(self.CFG, f)
            c = {"model": d, "kv_bits": "8", "context_margin_gb": "6", "engine": "mlx_lm",
                 "clients": ["hermes-mlx"], "python_lm": "/bin/echo", "port": "8080",
                 "host": "127.0.0.1", "temp": "1", "top_p": "1", "top_k": "0", "min_p": "0",
                 "max_tokens": "8192", "thinking": "default", "extra": "", "cache_roots": [d]}
            path = os.path.join(d, "hermes.yaml")
            with open(path, "w") as f:
                f.write("model:\n  provider: custom\n  context_length: 65536\n")
            with mock.patch.object(clients, "PATHS", dict(clients.PATHS, **{"hermes-mlx": path})), \
                 mock.patch.object(context, "reclaimable_bytes", return_value=20e9), \
                 mock.patch.object(server, "server_pids", return_value=[]), \
                 mock.patch.object(server.subprocess, "Popen"), \
                 mock.patch.object(server, "LOG", os.path.join(d, "server.log")), \
                 mock.patch.object(server, "LOG_DIR", d):
                msg = server.start(c)
            with open(path) as f:
                text = f.read()
            self.assertIn("context_length: 262144", text)
            self.assertIn("auto context", msg)


if __name__ == "__main__":
    unittest.main()
