"""Entry point: `mlxtui` or `python -m mlxtui`."""
import os
import shlex
import sys

from . import __version__
from .config import CONFIG, load
from .server import server_cmd
from .setup import run_setup

USAGE = """usage: mlxtui [--setup] [--cmd] [--version]

  (no options)  open the control screen (runs first-time setup if needed)
  --setup       run the setup questions again
  --cmd         print the server command that would run, then exit
  --version     print the version and exit
"""


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        print(USAGE)
        return 0
    if "--version" in argv:
        print(__version__)
        return 0
    if "--setup" in argv or not os.path.exists(CONFIG):
        run_setup()
        if "--setup" in argv:
            return 0
    c = load()
    if "--cmd" in argv:
        print(shlex.join(server_cmd(c)))
        return 0
    from .ui import start_ui
    start_ui()
    return 0


if __name__ == "__main__":
    sys.exit(main())
