#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""Single OS-agnostic canonical launcher for BitLock Web UI (`bitlock --serve`).

Works identically on Linux, macOS, Windows, and Android/Termux using Python 3 stdlib only
(zero external packages and zero per-OS shell/batch/desktop duplicates).

- When `tkinter` and a desktop display are available, displays a compact weathered-stone
  launcher window matching `assets/bitlock-icon.svg` with a single `Start BitLock` button.
- When headless or `tkinter` is unavailable (or `--no-gui` is passed), launches
  `bitlock --serve --open` directly and handles clean shutdown on `Ctrl+C`.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
ICON_SVG_PATH = REPO_ROOT / "assets" / "bitlock-icon.svg"
DEFAULT_PORT = 8096
DEFAULT_HOST = "127.0.0.1"
MAX_CONFIGURABLE_COMPUTE_UNITS = 4096


def validate_compute_units(raw: str) -> str:
    """Validate `--compute-units` identically to Rust `parse_compute_units_spec`."""
    trimmed = raw.strip()
    if not trimmed:
        raise argparse.ArgumentTypeError(
            f"invalid --compute-units value '': expected 'auto', '0', or 1..={MAX_CONFIGURABLE_COMPUTE_UNITS}"
        )
    if trimmed.lower() == "auto":
        return "auto"
    try:
        val = int(trimmed, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --compute-units value '{trimmed}': expected 'auto', '0', or 1..={MAX_CONFIGURABLE_COMPUTE_UNITS}"
        ) from exc
    if val < 0 or val > MAX_CONFIGURABLE_COMPUTE_UNITS:
        raise argparse.ArgumentTypeError(
            f"invalid --compute-units value '{val}': must be between 1 and {MAX_CONFIGURABLE_COMPUTE_UNITS} (or 'auto')"
        )
    return "auto" if val == 0 else str(val)


def exe_name() -> str:
    return "bitlock.exe" if os.name == "nt" else "bitlock"


def find_bitlock_binary() -> Path | None:
    name = exe_name()
    candidates = [
        REPO_ROOT / "engine" / "target" / "release" / name,
        REPO_ROOT / "engine" / "target" / "debug" / name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which(name) or shutil.which("bitlock")
    return Path(found) if found else None


def build_bitlock_binary(on_status=None) -> Path:
    cargo = shutil.which("cargo")
    if not cargo:
        raise RuntimeError("bitlock binary not found and 'cargo' is not on PATH.")
    if on_status:
        on_status("Building BitLock (release, offline)…")
    manifest = REPO_ROOT / "engine" / "Cargo.toml"
    # Build the full package (both `bitlock` binary and `libbitlock.so` cdylib) so they stay in sync.
    cmd = [cargo, "build", "--release", "--offline", "--manifest-path", str(manifest)]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"cargo build failed with exit code {res.returncode}")
    binary = find_bitlock_binary()
    if not binary:
        raise RuntimeError("Build finished, but bitlock binary could not be located.")
    return binary


def build_serve_command(binary: Path, args: argparse.Namespace) -> list[str]:
    cmd = [str(binary), "--serve", "--host", args.host, "--port", str(args.port)]
    if args.lan:
        cmd.append("--lan")
    if args.compute_units is not None:
        cmd.extend(["--compute-units", args.compute_units])
    if args.model:
        cmd.extend(["--model", args.model])
    for mdir in args.models_dir or []:
        cmd.extend(["--models-dir", mdir])
    if not args.no_open:
        cmd.append("--open")
    return cmd


def server_url(host: str, port: int) -> str:
    browse_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    return f"http://{browse_host}:{port}"


def is_server_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/status", timeout=0.6) as resp:
            return 200 <= resp.status < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
    except OSError:
        pass


def has_gui_environment() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def try_import_tk():
    if not has_gui_environment():
        return None
    try:
        import tkinter as tk  # noqa: PLC0415
        return tk
    except Exception:
        return None


def draw_bitlock_emblem(canvas, size: int = 72) -> None:
    """Render the weathered grey limestone BL tablet (matching assets/bitlock-icon.svg)."""
    s = size / 64.0

    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * s, y * s)

    def poly(coords: list[tuple[float, float]], **kw) -> None:
        flat: list[float] = []
        for x, y in coords:
            flat.extend(pt(x, y))
        canvas.create_polygon(flat, **kw)

    # Outer chamfered limestone tablet face & rim
    outer = [
        (13.5, 2.5), (50.5, 2.5), (57.0, 5.2), (61.5, 11.5),
        (61.5, 50.5), (58.8, 57.0), (52.5, 61.5), (11.5, 61.5),
        (5.2, 57.0), (2.5, 50.5), (2.5, 13.5), (5.2, 7.0),
    ]
    poly(outer, fill="#7c7c7a", outline="#b4b4b2", width=max(1.0, 1.3 * s))

    # Inner recessed stone bezel
    inner = [
        (13.0, 6.5), (51.0, 6.5), (55.5, 9.0), (57.5, 13.0),
        (57.5, 51.0), (55.0, 55.5), (51.0, 57.5), (13.0, 57.5),
        (8.5, 55.0), (6.5, 51.0), (6.5, 13.0), (9.0, 8.5),
    ]
    poly(inner, fill="#70706e", outline="#484846", width=max(0.8, 0.9 * s))

    # Subtle weathered cracks & mineral pits
    canvas.create_line(*pt(2.5, 17.5), *pt(7.8, 18.8), *pt(10.6, 17.2), fill="#3a3a38", width=max(0.8, 0.9 * s))
    canvas.create_line(*pt(53.5, 61.5), *pt(51.8, 56.2), *pt(54.0, 52.8), fill="#353533", width=max(0.8, 0.9 * s))
    for px, py, pr in ((11, 9, 0.9), (51, 11, 1.0), (9, 50, 0.9), (54, 52, 0.8), (18, 54, 0.7)):
        x0, y0 = pt(px - pr, py - pr)
        x1, y1 = pt(px + pr, py + pr)
        canvas.create_oval(x0, y0, x1, y1, fill="#383836", outline="")

    # Intaglio carved dark BL with subtle lower-right highlight lip
    font_px = max(14, int(round(size * 0.44)))
    cx, cy = pt(32.0, 32.5)
    canvas.create_text(cx + 0.8 * s, cy + 0.9 * s, text="BL", fill="#d4d4d2", font=("DejaVu Sans", font_px, "bold"))
    canvas.create_text(cx, cy, text="BL", fill="#242423", font=("DejaVu Sans", font_px, "bold"))


def build_window_icon_photo(tk):
    """Build a 32x32 weathered limestone BL taskbar/window icon without external packages."""
    size = 32
    img = tk.PhotoImage(width=size, height=size)
    rows: list[str] = []
    # Minimal 5x7 bitmap glyphs for 'B' and 'L' centered on the 32x32 stone tablet
    glyph_b = [
        "11110",
        "10001",
        "10001",
        "11110",
        "10001",
        "10001",
        "11110",
    ]
    glyph_l = [
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "11111",
    ]

    def is_glyph(px: int, py: int, ox: int, oy: int, glyph: list[str]) -> bool:
        gx = (px - ox) // 2
        gy = (py - oy) // 2
        return 0 <= gy < 7 and 0 <= gx < 5 and glyph[gy][gx] == "1"

    for y in range(size):
        line: list[str] = []
        for x in range(size):
            # Rounded corner mask (radius ~4 px)
            dx = max(0, 4 - x, x - (size - 5))
            dy = max(0, 4 - y, y - (size - 5))
            if dx * dx + dy * dy > 20:
                line.append("#09090b")
                continue
            on_rim = x in (1, size - 2) or y in (1, size - 2) or (dx * dx + dy * dy >= 14)
            if is_glyph(x, y, 5, 9, glyph_b) or is_glyph(x, y, 17, 9, glyph_l):
                line.append("#1e1e1d")
            elif is_glyph(x - 1, y - 1, 5, 9, glyph_b) or is_glyph(x - 1, y - 1, 17, 9, glyph_l):
                line.append("#cfcfcd")
            elif on_rim:
                line.append("#b4b4b2" if (x + y) < size else "#444442")
            else:
                shade = 152 - ((x + y) * 44) // (2 * size)
                line.append(f"#{shade:02x}{shade:02x}{max(0, shade - 2):02x}")
        rows.append("{" + " ".join(line) + "}")
    img.put(" ".join(rows))
    return img


def run_gui(tk, args: argparse.Namespace) -> int:
    root = tk.Tk()
    root.title("BitLock Launcher")
    root.configure(bg="#09090b")
    root.resizable(False, False)
    try:
        win_icon = build_window_icon_photo(tk)
        root.iconphoto(True, win_icon)
        root._bitlock_icon_ref = win_icon  # keep reference alive for Tk
    except Exception:
        pass

    state = {
        "proc": None,
        "starting": False,
        "url": server_url(args.host, args.port),
        "compute_units": args.compute_units or "",
    }

    card = tk.Frame(root, bg="#09090b", padx=28, pady=24)
    card.pack(fill="both", expand=True)

    emblem = tk.Canvas(card, width=72, height=72, bg="#09090b", highlightthickness=0)
    emblem.pack(pady=(0, 10))
    draw_bitlock_emblem(emblem, 72)

    title = tk.Label(card, text="BITLOCK", bg="#09090b", fg="#e5dcc8", font=("Segoe UI", 16, "bold"))
    title.pack()
    sub = tk.Label(
        card,
        text="Pure-integer Vulkan runtime",
        bg="#09090b",
        fg="#9ca3af",
        font=("Segoe UI", 9),
    )
    sub.pack(pady=(2, 12))

    cu_row = tk.Frame(card, bg="#09090b")
    cu_row.pack(pady=(0, 12))
    tk.Label(
        cu_row,
        text="GPU CUs:",
        bg="#09090b",
        fg="#9ca3af",
        font=("Segoe UI", 9),
    ).pack(side="left", padx=(0, 6))
    cu_var = tk.StringVar(value="" if args.compute_units is None else args.compute_units)
    cu_entry = tk.Entry(
        cu_row,
        textvariable=cu_var,
        width=10,
        bg="#18181b",
        fg="#ececef",
        insertbackground="#ececef",
        relief="flat",
        highlightthickness=1,
        highlightbackground="#27272a",
        highlightcolor="#d4a743",
        font=("Segoe UI", 9),
    )
    cu_entry.pack(side="left")
    tk.Label(
        cu_row,
        text="(auto)",
        bg="#09090b",
        fg="#71717a",
        font=("Segoe UI", 8),
    ).pack(side="left", padx=(6, 0))

    status_var = tk.StringVar(value="Ready to launch")
    status_lbl = tk.Label(card, textvariable=status_var, bg="#09090b", fg="#c5a467", font=("Segoe UI", 9))
    status_lbl.pack(pady=(0, 12))

    btn_row = tk.Frame(card, bg="#09090b")
    btn_row.pack()

    def set_status(text: str, color: str = "#c5a467") -> None:
        root.after(0, lambda: (status_var.set(text), status_lbl.configure(fg=color)))

    def sync_buttons() -> None:
        proc = state["proc"]
        running = proc is not None and proc.poll() is None
        cu_entry.configure(state="disabled" if (state["starting"] or running) else "normal")
        if state["starting"]:
            primary_btn.configure(text="Starting…", state="disabled", bg="#3f3f46", fg="#a1a1aa")
            open_btn.configure(state="disabled")
        elif running:
            primary_btn.configure(text="Stop BitLock", state="normal", bg="#991b1b", fg="#f5e6c8")
            open_btn.configure(state="normal")
        else:
            primary_btn.configure(text="Start BitLock", state="normal", bg="#d4a743", fg="#09090b")
            open_btn.configure(state="disabled")

    def launch_worker() -> None:
        try:
            binary = find_bitlock_binary()
            if not binary:
                binary = build_bitlock_binary(on_status=lambda s: set_status(s, "#f59e0b"))
            raw_cu = state["compute_units"]
            eff_args = argparse.Namespace(**vars(args))
            eff_args.compute_units = validate_compute_units(raw_cu) if raw_cu else None
            cmd = build_serve_command(binary, eff_args)
            # Launch without duplicating browser open; launcher opens URL once ready.
            cmd = [c for c in cmd if c != "--open"]
            set_status("Starting server…", "#f59e0b")
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            state["proc"] = proc
            url = state["url"]
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and proc.poll() is None:
                if is_server_ready(url):
                    break
                time.sleep(0.2)
            state["starting"] = False
            if proc.poll() is not None:
                set_status(f"Server exited (code {proc.returncode})", "#ef4444")
            else:
                set_status(f"Running at {url}", "#22c55e")
                if not args.no_open:
                    webbrowser.open(url)
            root.after(0, sync_buttons)
        except Exception as exc:
            state["starting"] = False
            set_status(str(exc), "#ef4444")
            root.after(0, sync_buttons)

    def on_primary() -> None:
        proc = state["proc"]
        if proc is not None and proc.poll() is None:
            set_status("Stopping…", "#9ca3af")
            stop_process(proc)
            state["proc"] = None
            set_status("Stopped", "#9ca3af")
            sync_buttons()
            return
        if state["starting"]:
            return
        raw_cu = cu_var.get().strip()
        if raw_cu:
            try:
                validate_compute_units(raw_cu)
            except argparse.ArgumentTypeError as exc:
                set_status(str(exc), "#ef4444")
                return
        state["compute_units"] = raw_cu
        state["starting"] = True
        sync_buttons()
        threading.Thread(target=launch_worker, daemon=True).start()

    primary_btn = tk.Button(
        btn_row,
        text="Start BitLock",
        command=on_primary,
        bg="#d4a743",
        fg="#09090b",
        activebackground="#e5dcc8",
        activeforeground="#09090b",
        relief="flat",
        padx=18,
        pady=8,
        font=("Segoe UI", 10, "bold"),
        cursor="hand2",
    )
    primary_btn.pack(side="left", padx=(0, 8))

    open_btn = tk.Button(
        btn_row,
        text="Open UI",
        command=lambda: webbrowser.open(state["url"]),
        bg="#18181b",
        fg="#ececef",
        activebackground="#27272a",
        activeforeground="#ececef",
        relief="flat",
        padx=14,
        pady=8,
        font=("Segoe UI", 10),
        state="disabled",
        cursor="hand2",
    )
    open_btn.pack(side="left")

    def poll_proc() -> None:
        proc = state["proc"]
        if proc is not None and proc.poll() is not None and not state["starting"]:
            state["proc"] = None
            set_status(f"Stopped (code {proc.returncode})", "#9ca3af")
            sync_buttons()
        root.after(1000, poll_proc)

    def on_close() -> None:
        stop_process(state["proc"])
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(1000, poll_proc)
    root.mainloop()
    return 0


def run_cli(args: argparse.Namespace) -> int:
    binary = find_bitlock_binary()
    if not binary:
        binary = build_bitlock_binary(on_status=print)
    cmd = build_serve_command(binary, args)
    url = server_url(args.host, args.port)
    print(f"Starting BitLock at {url} ({' '.join(cmd)})")
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\nStopping BitLock…")
        stop_process(proc)
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OS-agnostic canonical launcher for BitLock Web UI.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument("--lan", action="store_true", help="Expose BitLock on LAN (0.0.0.0)")
    parser.add_argument(
        "--compute-units",
        type=validate_compute_units,
        default=None,
        metavar="N|auto",
        help=f"Override GPU Compute Unit count (AMD CU / NVIDIA SM / Intel Xe-Core, 1..={MAX_CONFIGURABLE_COMPUTE_UNITS} or auto)",
    )
    parser.add_argument("--model", help="Optional checkpoint directory to preload")
    parser.add_argument("--models-dir", action="append", default=[], help="Model directory to scan (repeatable)")
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--no-gui", action="store_true", help="Launch directly in CLI mode without the launcher window")
    parser.add_argument("--check", action="store_true", help="Print resolved launcher info and exit without starting")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tk = None if args.no_gui else try_import_tk()
    if args.check:
        binary = find_bitlock_binary()
        print(f"platform={platform.system()} ({os.name})")
        print(f"icon={ICON_SVG_PATH} (exists={ICON_SVG_PATH.is_file()})")
        print(f"binary={binary}")
        print(f"gui_available={tk is not None}")
        print(f"url={server_url(args.host, args.port)}")
        print(f"compute_units={args.compute_units if args.compute_units is not None else 'auto'}")
        if binary:
            print(f"cmd={' '.join(build_serve_command(binary, args))}")
        return 0
    if tk is not None:
        return run_gui(tk, args)
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
