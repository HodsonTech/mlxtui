"""The curses screens: settings, model picker, tool switcher and server controls."""
import curses
import os
import textwrap
import time

from . import clients
from .config import LOG, load, save
from .models import find_models, model_engine
from .server import api_state, failure_lines, server_pids, start, stop

HELP = {
    "engine": "mlx_lm = text-only server for most MLX models. mlx_vlm = vision server, so images can go in chats. Picking a model sets this for you.",
    "model": "Which model the server loads. The list shows MLX models found in your Hugging Face cache folders, with sizes. Bigger than your GPU memory limit means it will crawl or fail. Press Enter to pick one.",
    "host": "Who may connect. 127.0.0.1 means only this Mac. 0.0.0.0 opens it to every device on your network (no password, so leave it alone unless you mean it).",
    "port": "The door number the server listens on. Tools reach it at http://127.0.0.1:PORT/v1. Change it only if something else already uses the port.",
    "temp": "Randomness of the replies. 0 = always the most likely word (precise, but can get stuck repeating). 0.6-1.0 = more natural and varied.",
    "top_p": "Only choose from the smallest group of likely words whose odds add up to this share. 0.95 is a good default; 1.0 turns the filter off.",
    "top_k": "Only choose from the K most likely words. 64 is a good default; 0 turns the limit off.",
    "min_p": "Drop any word whose odds are below this fraction of the best word's. 0 turns it off.",
    "max_tokens": "The longest reply the server will produce (about 3/4 of a word per token). Thinking models need 8192 or more or they may be cut off.",
    "thinking": "For models that reason before answering. 'default' lets the model think (slower, usually better). 'off' skips it for fast direct answers.",
    "kv_bits": "Stores the conversation memory (KV cache) at 8 or 4 bits. Lets long chats fit, with a small quality cost. 'off' is full quality.",
    "tool_context": "Context window the tools use, in tokens (e.g. 65536 or 131072). Applies to pi and opencode; the tools' own limit. Changing it updates tools that already use this server.",
    "extra": "Anything else to hand straight to the server, typed as on the command line. Example: --prompt-cache-size 4. Leave blank if unsure.",
    "_clients": "Choose which tools (pi, opencode, hermes) talk to this server. Press Enter to open the screen; it only edits the tools' config files and does not start or stop anything.",
}

# (key, label, kind, options-or-help)
FIELDS = [
    ("model", "Model", "model", ""),
    ("engine", "Engine", "choice", ["mlx_lm", "mlx_vlm"]),
    ("host", "Host", "text", HELP["host"]),
    ("port", "Port", "text", HELP["port"]),
    ("temp", "Temperature", "text", HELP["temp"]),
    ("top_p", "Top-p", "text", HELP["top_p"]),
    ("top_k", "Top-k", "text", HELP["top_k"]),
    ("min_p", "Min-p", "text", HELP["min_p"]),
    ("max_tokens", "Max tokens", "text", HELP["max_tokens"]),
    ("thinking", "Thinking", "choice", ["default", "off"]),
    ("kv_bits", "KV cache quant", "choice", ["off", "8", "4"]),
    ("tool_context", "Tool context", "text", HELP["tool_context"]),
    ("extra", "Extra args", "text", HELP["extra"]),
    ("_clients", "Tools", "clients", HELP["_clients"]),
]

BLUE, BOX, SEL, HEAD, WARN, GOOD, BAR = 1, 2, 3, 4, 5, 6, 7


def wired_gb():
    import subprocess
    try:
        v = int(subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"]))
        return v / 1000 if v else None
    except Exception:
        return None


def ram_gb():
    import subprocess
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
    except Exception:
        return 0


def init_colors():
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(BLUE, curses.COLOR_WHITE, curses.COLOR_BLUE)
    curses.init_pair(BOX, curses.COLOR_BLACK, curses.COLOR_WHITE)
    curses.init_pair(SEL, curses.COLOR_WHITE, curses.COLOR_BLACK)
    curses.init_pair(HEAD, curses.COLOR_YELLOW, curses.COLOR_BLUE)
    curses.init_pair(WARN, curses.COLOR_YELLOW, curses.COLOR_RED)
    curses.init_pair(GOOD, curses.COLOR_GREEN, curses.COLOR_BLUE)
    curses.init_pair(BAR, curses.COLOR_BLACK, curses.COLOR_CYAN)


def put(win, y, x, s, attr=0):
    h, w = win.getmaxyx()
    if 0 <= y < h and x < w:
        try:
            win.addstr(y, x, s[: max(0, w - x - (1 if y == h - 1 else 0))], attr)
        except curses.error:
            pass


def popup(scr, title, lines, h=None, w=None):
    H, W = scr.getmaxyx()
    w = w or min(W - 4, max(len(title) + 6, max((len(l) for l in lines), default=10) + 6))
    h = h or min(H - 2, len(lines) + 4)
    y, x = (H - h) // 2, (W - w) // 2
    win = curses.newwin(h, w, y, x)
    win.bkgd(" ", curses.color_pair(BAR))
    win.box()
    put(win, 0, 2, f" {title} ", curses.color_pair(BAR) | curses.A_BOLD)
    return win


def prompt(scr, title, value, hint=""):
    win = popup(scr, title, [hint, " " * 60], w=70, h=7)
    buf = list(value)
    curses.curs_set(1)
    scr.timeout(-1)
    while True:
        win.erase(); win.box()
        put(win, 0, 2, f" {title} ", curses.color_pair(BAR) | curses.A_BOLD)
        put(win, 2, 3, hint, curses.color_pair(BAR))
        put(win, 3, 3, "".join(buf)[-62:].ljust(62), curses.color_pair(SEL))
        put(win, 5, 3, "Enter = accept   Esc = cancel", curses.color_pair(BAR))
        win.move(3, 3 + min(len(buf), 62))
        win.refresh()
        k = scr.getch()
        if k in (10, 13):
            curses.curs_set(0)
            return "".join(buf).strip()
        if k == 27:
            curses.curs_set(0)
            return None
        if k in (127, curses.KEY_BACKSPACE, 8):
            if buf:
                buf.pop()
        elif k == 21:
            buf = []
        elif 32 <= k < 127:
            buf.append(chr(k))


def pick(scr, title, items, current=0):
    """items: list of (label, detail, attr). Returns the chosen index, or None."""
    H, W = scr.getmaxyx()
    h = min(H - 2, len(items) + 5)
    hint = "Up/Down choose   Enter select   Esc cancel"
    w = min(W - 4, max(max(len(a) + len(b) for a, b, _ in items) + 12, len(hint) + 8, len(title) + 8), 100)
    win = popup(scr, title, [], h=h, w=w)
    win.keypad(True)
    sel, top = current, 0
    vis = h - 5
    scr.timeout(-1)
    while True:
        win.erase(); win.box()
        put(win, 0, 2, f" {title} ", curses.color_pair(BAR) | curses.A_BOLD)
        if sel < top: top = sel
        if sel >= top + vis: top = sel - vis + 1
        for i in range(vis):
            j = top + i
            if j >= len(items): break
            a, b, attr = items[j]
            row = f" {a}".ljust(w - 8 - len(b)) + b + " "
            put(win, 2 + i, 2, row, curses.color_pair(SEL) | curses.A_BOLD if j == sel else curses.color_pair(attr or BAR))
        put(win, h - 2, 3, "Up/Down choose   Enter select   Esc cancel", curses.color_pair(BAR))
        win.refresh()
        k = scr.getch()
        if k == curses.KEY_UP: sel = (sel - 1) % len(items)
        elif k == curses.KEY_DOWN: sel = (sel + 1) % len(items)
        elif k in (10, 13): return sel
        elif k == 27: return None


def message(scr, title, lines):
    win = popup(scr, title, lines + ["", "Press any key"])
    for i, l in enumerate(lines):
        put(win, 2 + i, 3, l, curses.color_pair(BAR))
    win.refresh()
    scr.timeout(-1)
    scr.getch()


def show_log(scr):
    try:
        with open(LOG, errors="replace") as f:
            lines = f.read().splitlines()[-18:]
    except OSError:
        lines = ["(no log yet)"]
    win = popup(scr, "Server log (last lines)", lines, h=min(scr.getmaxyx()[0] - 2, 24), w=scr.getmaxyx()[1] - 6)
    for i, l in enumerate(lines):
        put(win, 2 + i, 2, l, curses.color_pair(BAR))
    put(win, win.getmaxyx()[0] - 2, 3, "Press any key", curses.color_pair(BAR) | curses.A_BOLD)
    win.refresh()
    scr.timeout(-1)
    scr.getch()


def choose_model(scr, c, models):
    items = [(m, f"{sz / 1e9:5.1f} GB", BOX) for m, _, sz in models]
    items.append(("[ type a repo id or folder path... ]", "", BOX))
    cur = next((i for i, (m, _, _) in enumerate(models) if m == c["model"]), 0)
    i = pick(scr, "Select model", items, cur)
    if i is None:
        return
    if i < len(models):
        repo, root, _ = models[i]
        c["model"], c["model_root"] = repo, root
        eng = model_engine(repo, root, c.get("supported"))
        if eng:
            c["engine"] = eng
    else:
        v = prompt(scr, "Model", c["model"], "HF repo id (org/name) or folder path")
        if v:
            c["model"] = v
            c["model_root"] = c["cache_roots"][0] if c["cache_roots"] else ""
    save(c)


def managed_clients(c):
    """Tools chosen in setup that also have a config file on this Mac."""
    found = clients.installed_clients()
    chosen = c.get("clients") or found
    return [k for k in found if k in chosen]


def clients_screen(scr, c):
    installed = managed_clients(c)
    if not installed:
        message(scr, "Tools", ["No pi, opencode or hermes config found on this Mac.",
                               "Install one, then run: mlxtui --setup"])
        return
    sel, note = 0, ""
    scr.timeout(-1)
    while True:
        scr.erase(); H, W = scr.getmaxyx()
        scr.bkgd(" ", curses.color_pair(BLUE))
        put(scr, 0, 0, " TOOLS ".center(W), curses.color_pair(BAR) | curses.A_BOLD)
        put(scr, 2, 3, "Which tools should talk to this server?", curses.color_pair(BLUE) | curses.A_BOLD)
        win = curses.newwin(len(installed) + 4, min(W - 6, 60), 4, 3)
        win.bkgd(" ", curses.color_pair(BOX)); win.box()
        put(win, 0, 2, " Tools ", curses.color_pair(BOX) | curses.A_BOLD)
        for i, k in enumerate(installed):
            state = "server" if clients.client_points_at_mlx(k) else "other"
            row = f" {clients.LABELS[k]:<20} {state}"
            put(win, 2 + i, 2, row.ljust(win.getmaxyx()[1] - 4),
                curses.color_pair(SEL) | curses.A_BOLD if i == sel else curses.color_pair(BOX))
        put(scr, 4 + len(installed) + 5, 3, f"Server = http://127.0.0.1:{c['port']}/v1 (model: {c['model'] or '(none)'})", curses.color_pair(HEAD))
        put(scr, 4 + len(installed) + 6, 3, "Start the server yourself; this only changes the tools' configs.", curses.color_pair(HEAD))
        if note:
            put(scr, 4 + len(installed) + 8, 3, note, curses.color_pair(HEAD) | curses.A_BOLD)
        put(scr, H - 1, 0, " Enter=point at server  A=all  Esc=back ".ljust(W - 1), curses.color_pair(BAR))
        scr.noutrefresh(); win.noutrefresh(); curses.doupdate()
        k = scr.getch()
        try:
            if k == curses.KEY_UP: sel = (sel - 1) % len(installed)
            elif k == curses.KEY_DOWN: sel = (sel + 1) % len(installed)
            elif k in (10, 13):
                note = clients.set_client(installed[sel], c)
            elif k in (ord("a"), ord("A")):
                note = "; ".join(clients.set_client(n, c) for n in installed)
            elif k in (27, ord("q"), ord("Q")):
                return
        except Exception as e:
            note = f"Error: {e}"


def draw(scr, c, sel, status, note, models):
    scr.erase()
    H, W = scr.getmaxyx()
    scr.bkgd(" ", curses.color_pair(BLUE))
    put(scr, 0, 0, " MLXTUI  -  LOCAL MLX SERVER ".center(W), curses.color_pair(BAR) | curses.A_BOLD)
    st = {"ready": ("RUNNING", GOOD), "preloading": ("PRE-LOADING...", HEAD),
          "loading": ("LOADING...", HEAD), "stopped": ("STOPPED", WARN)}[status]
    put(scr, 2, 3, "Server status:", curses.color_pair(BLUE) | curses.A_BOLD)
    put(scr, 2, 18, f" {st[0]} ", curses.color_pair(st[1]) | curses.A_BOLD)
    if status == "ready":
        put(scr, 2, 30, f"http://{c['host']}:{c['port']}/v1", curses.color_pair(BLUE))
    bw = min(W - 6, 86)
    win = curses.newwin(len(FIELDS) + 4, bw, 4, 3)
    win.bkgd(" ", curses.color_pair(BOX)); win.box()
    put(win, 0, 2, " Settings ", curses.color_pair(BOX) | curses.A_BOLD)
    for i, (k, label, kind, _) in enumerate(FIELDS):
        v = c.get(k, "")
        if k == "_clients":
            v = "  ".join(f"{n}:{'server' if clients.client_points_at_mlx(n) else 'other'}" for n in managed_clients(c)) or "(none)"
            v += "   >"
        if k == "model":
            v = v.split("/")[-1] if v else "(none - press Enter)"
        row = f" {label:<16} {v}"
        attr = curses.color_pair(SEL) | curses.A_BOLD if i == sel else curses.color_pair(BOX)
        put(win, 2 + i, 2, row.ljust(bw - 4), attr)
    y = 4 + len(FIELDS) + 5
    msz = next((s for m, _, s in models if m == c["model"]), None)
    if msz:
        w = wired_gb()
        lim = w if w else ram_gb() * 0.67
        ok = msz / 1e9 + 4 < lim
        line = f"Model weights: {msz / 1e9:.1f} GB   GPU memory limit: {lim:.0f} GB"
        put(scr, y, 3, line + ("   fits" if ok else "   TOO BIG - will likely fail or swap"),
            curses.color_pair(GOOD if ok else WARN) | curses.A_BOLD)
        y += 1
    key = FIELDS[sel][0]
    put(scr, y, 3, FIELDS[sel][1].upper() + ":", curses.color_pair(HEAD) | curses.A_BOLD)
    for n, ln in enumerate(textwrap.wrap(HELP.get(key, ""), min(W - 8, 84))[:5]):
        put(scr, y + 1 + n, 3, ln, curses.color_pair(BLUE))
    if note:
        put(scr, y + 7, 3, note, curses.color_pair(HEAD) | curses.A_BOLD)
    put(scr, H - 1, 0, " Up/Down=choose  Enter=edit  S=start  X=stop  R=restart  L=log  Q=quit ".ljust(W - 1), curses.color_pair(BAR))
    scr.noutrefresh(); win.noutrefresh(); curses.doupdate()


def run(scr):
    curses.curs_set(0)
    init_colors()
    scr.keypad(True)
    c = load()
    models = find_models(c["cache_roots"])
    sel, note, status, last = 0, "", "stopped", 0
    watching = False  # True from a start until the server is ready or stopped by hand
    while True:
        if time.time() - last > 1.0:
            prev, status, last = status, api_state(c), time.time()
            if prev == "preloading" and status == "ready":
                note = "Pre-load complete: the model is loaded and the server is ready."
            if watching and status == "ready":
                watching = False
            if watching and prev != "stopped" and status == "stopped":
                watching = False
                shown = [l[:72] for l in failure_lines()] or ["The server exited with no error text. See the log (L)."]
                message(scr, "Server stopped during start", shown)
                note = "Start failed. Fix the setting, then press S."
        draw(scr, c, sel, status, note, models)
        scr.timeout(1000)
        k = scr.getch()
        if k == -1:
            continue
        note = ""
        if k == curses.KEY_UP: sel = (sel - 1) % len(FIELDS)
        elif k == curses.KEY_DOWN: sel = (sel + 1) % len(FIELDS)
        elif k in (10, 13, ord(" ")):
            key, label, kind, opts = FIELDS[sel]
            synced = []
            if kind == "clients":
                clients_screen(scr, c)
            elif kind == "model":
                models = find_models(c["cache_roots"])
                choose_model(scr, c, models)
                synced = clients.refresh_mlx_clients(c)
            elif kind == "choice":
                c[key] = opts[(opts.index(c[key]) + 1) % len(opts)]
                save(c)
                synced = clients.refresh_mlx_clients(c) if key == "engine" else []
            else:
                v = prompt(scr, label, c[key], opts)
                if v is not None:
                    c[key] = v
                    save(c)
                    if key == "tool_context":
                        synced = clients.refresh_mlx_clients(c)
            if status != "stopped":
                note = "Changes apply the next time the server starts (R to restart)."
            if synced:
                note = (note + "  " if note else "") + "Tools updated: " + "; ".join(synced)
        elif k in (ord("s"), ord("S")):
            note = start(c); last = 0; watching = True
        elif k in (ord("x"), ord("X")):
            note = stop(); last = 0; watching = False
        elif k in (ord("r"), ord("R")):
            stop(); note = start(c); last = 0; watching = True
        elif k in (ord("l"), ord("L")):
            show_log(scr)
        elif k in (ord("q"), ord("Q")):
            if server_pids():
                i = pick(scr, "Server is still running",
                         [("Leave it running", "", BOX), ("Stop it and quit", "", BOX), ("Cancel", "", BOX)])
                if i is None or i == 2:
                    continue
                if i == 1:
                    stop()
            return


def start_ui():
    os.environ.setdefault("ESCDELAY", "50")
    curses.wrapper(run)
