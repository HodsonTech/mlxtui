# Changelog

## Unreleased

- Always scan the standard Hugging Face cache (`~/.cache/huggingface`), in addition to any extra folders saved in the config. Before, only the saved folders were scanned, so models in the internal cache could be missing from the picker.

## 0.1.0

- First release: terminal control panel for mlx-lm and mlx-vlm servers.
