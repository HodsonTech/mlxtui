# mlxtui

![mlxtui settings screen](docs/screenshot.png)

A terminal control panel for running local MLX language and vision models on a Mac.

It lets you:

- pick a model from your Hugging Face cache folders (sizes and a memory-fit check included)
- start, stop and restart an **mlx-lm** (text) or **mlx-vlm** (vision) server
- point tools such as **pi**, **opencode** and **hermes** at that server

The engine is chosen for you when you pick a model: models with vision weights (or that mlx-lm can't load) use mlx-vlm, the rest use mlx-lm.

## Requirements

- macOS on Apple silicon
- Python 3.9 or newer
- mlx-lm and/or mlx-vlm installed in some Python (see below)

## Install

```sh
git clone https://github.com/HodsonTech/mlxtui.git
cd mlxtui
pip install -e .        # or: pipx install .
```

This puts an `mlxtui` command on your PATH.

To install the engines in a private environment:

```sh
python3 -m venv ~/mlxtui-venv
~/mlxtui-venv/bin/pip install mlx-lm mlx-vlm
```

## First-time setup

The first time you run `mlxtui`, it asks a few questions:

1. **Model folders:** where your Hugging Face cache is. It uses `HF_HUB_CACHE`, then `HF_HOME`, then `~/.cache/huggingface` as the default. Add any extra folders, such as an external drive.
2. **Python for mlx-lm** and **Python for mlx-vlm:** the interpreters that can import each engine. Setup looks for them on your PATH and lists what it finds.
3. **Host and port:** `127.0.0.1` and `8080` by default.
4. **Tools to manage:** setup only offers tools whose config files it finds (pi, opencode, hermes).

Run `mlxtui --setup` any time to change these answers. Everything is saved to `~/.config/mlxtui/config.json`.

## Using it

Run `mlxtui` to open the screen.

| Key | Action |
|---|---|
| Up / Down | move between settings |
| Enter | edit the selected setting or open its picker |
| S / X / R | start / stop / restart the server |
| L | show the server log |
| Q | quit (asks first if the server is still running) |

Settings that change how the server runs apply the next time it starts.

## What it edits

- **Your settings:** `~/.config/mlxtui/config.json`
- **Tool configs**, only for tools you chose: pi (`~/.pi/agent/models.json`, `settings.json`), opencode (`~/.config/opencode/opencode.jsonc`), hermes (`~/.hermes/config.yaml` and `profiles/mlx/config.yaml`). Each file is backed up once as `<file>.bak-mlxtui` before the first change.
- **Server log:** `~/Library/Logs/mlxtui/server.log`

mlxtui never starts a server on its own when it edits tool configs. Start the server yourself, from the screen or with S.

## Model names

- **mlx-lm** answers to the alias `default_model`, so tools keep working when you switch models.
- **mlx-vlm** needs the real repo name, so mlxtui writes that into the tool configs for you.

## Limitations

- Vision detection checks for vision tensors in the weight index. Models stored as a single weights file can't be checked this way and default to mlx-lm unless mlx-vlm can't load them.
- The server runs on your Mac only by default. Setting the host to `0.0.0.0` exposes it to your network with no password.
- Tested on a single Mac only.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

The tests use temporary folders and don't touch your real config or model cache.

## License

MIT. See [LICENSE](LICENSE). You may use, change and sell this software, as long as the copyright notice stays in your copies.
