"""First-run setup (and `mlxtui --setup`): asks the few things only you can know, then saves them."""
import os
import shutil
import sys

from . import clients
from .config import CONFIG, load, save, default_cache_root
from .models import probe_types

INSTALL_HINT = (
    "  To install the engines in a private environment:\n"
    "      python3 -m venv ~/mlxtui-venv\n"
    "      ~/mlxtui-venv/bin/pip install mlx-lm mlx-vlm\n"
    "  Then point setup at ~/mlxtui-venv/bin/python."
)


def ask(question, default=""):
    shown = f" [{default}]" if default else ""
    answer = input(f"{question}{shown}: ").strip()
    return answer or default


def ask_yes(question, default=True):
    d = "Y/n" if default else "y/N"
    answer = input(f"{question} [{d}]: ").strip().lower()
    if not answer:
        return default
    return answer.startswith("y")


def candidate_pythons():
    seen, out = set(), []
    for p in [shutil.which("python3"), sys.executable, shutil.which("python")]:
        if p and os.path.realpath(p) not in seen:
            seen.add(os.path.realpath(p))
            out.append(p)
    return out


def ask_python(label, package):
    """Ask for a Python that can import `package`. Returns (path, probe) or ('', {}) if skipped."""
    have = []
    for p in candidate_pythons():
        found = probe_types(p)
        if found.get(package):
            have.append((p, found))
    if have:
        print(f"  Found {label} in: {have[0][0]}")
    else:
        print(f"  No Python with {package} found on this Mac.")
        print(INSTALL_HINT)
    default = have[0][0] if have else ""
    while True:
        path = ask(f"  Python for {label} (blank to skip)", default)
        if not path:
            return "", {}
        found = probe_types(path)
        if found.get(package):
            return path, found
        print(f"  {path} can't import {package}. Try again, or leave blank and run setup later.")
        default = ""


def run_setup():
    c = load()
    print("mlxtui setup. Press Enter to accept the value in brackets.\n")

    print("1. Model folders (Hugging Face cache folders that contain models)")
    default_root = c["cache_roots"][0] if c["cache_roots"] else default_cache_root()
    roots = [ask("   Main folder", default_root)]
    while True:
        extra = ask("   Another folder with models (blank to finish)", "")
        if not extra:
            break
        roots.append(extra)
    c["cache_roots"] = [os.path.expanduser(r) for r in roots]
    for r in c["cache_roots"]:
        if not os.path.isdir(r):
            print(f"   note: {r} doesn't exist yet (it will be used once it does).")

    print("\n2. Python for the text engine (mlx_lm)")
    c["python_lm"], found_lm = ask_python("mlx_lm", "mlx_lm")

    print("\n3. Python for the vision engine (mlx_vlm)")
    c["python_vlm"], found_vlm = ask_python("mlx_vlm", "mlx_vlm")
    c["supported"] = {"mlx_lm": found_lm.get("mlx_lm", []), "mlx_vlm": found_vlm.get("mlx_vlm", [])}

    print("\n4. Server address")
    c["host"] = ask("   Host (127.0.0.1 = this Mac only)", c["host"])
    c["port"] = ask("   Port", c["port"])

    print("\n5. Tools to manage")
    installed = clients.installed_clients()
    if not installed:
        print("   No pi, opencode or hermes config files found; nothing to manage yet.")
        c["clients"] = []
    else:
        c["clients"] = [k for k in installed if ask_yes(f"   Manage {clients.LABELS[k]}?", True)]

    save(c)
    print(f"\nSaved {CONFIG}")
    if not c["python_lm"] and not c["python_vlm"]:
        print("No engine Python was set. Run `mlxtui --setup` again after installing mlx-lm or mlx-vlm.")
    print("Setup complete.\n")
