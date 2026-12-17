#!/usr/bin/env python3
"""
Capture real, non-synthetic Linux OS desktop screen recordings via Xvfb + metacity + GTK3
(real FreeType/Pango/Cairo font rendering, real GTK3 widgets, real scrollbars, real window chrome)
and live `ffmpeg -f x11grab` directly into lossless RGB24 Matroska (.mkv / FFV1).

Produces two clips in ./clips/:
  1. real_os_scroll.mkv   (960x544 @ 30fps, 120 frames = 4.0s, 100% novel non-repeating scroll)
  2. real_os_tabs_30s.mkv (960x544 @ 30fps, 900 frames = 30.0s, real multi-tab developer workflow
                           with tab revisits, continued scrolling, and live status/log updates)
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(REPO_DIR, "clips")


def _run_gtk_app(mode: str, duration_s: float) -> None:
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango

    W, H = 960, 544

    css = b"""
    window { background-color: #1e222a; color: #abb2bf; }
    headerbar { background-color: #21252b; color: #dcdfe4; min-height: 28px; }
    treeview { background-color: #21252b; color: #abb2bf; font-family: "DejaVu Sans", sans-serif; font-size: 11px; }
    treeview:selected { background-color: #2c313a; color: #ffffff; }
    textview, textview text { background-color: #1e222a; color: #abb2bf; font-family: "DejaVu Sans Mono", monospace; font-size: 11px; }
    notebook > header { background-color: #21252b; }
    notebook > header tab { background-color: #21252b; color: #8b949e; padding: 4px 12px; font-size: 11px; }
    notebook > header tab:checked { background-color: #1e222a; color: #e6edf3; border-bottom: 2px solid #528bff; }
    .statusbar { background-color: #21252b; color: #9da5b4; font-family: "DejaVu Sans Mono", monospace; font-size: 10px; padding: 3px 10px; }
    progressbar trough { min-height: 10px; background-color: #2c313a; }
    progressbar progress { min-height: 10px; background-color: #3fb950; }
    """
    provider = Gtk.CssProvider()
    provider.load_from_data(css)
    Gtk.StyleContext.add_provider_for_screen(
        Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )

    win = Gtk.Window(title="Workspace — mp6")
    win.set_default_size(W, H)
    win.set_size_request(W, H)
    win.set_decorated(True)
    win.move(0, 0)

    vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    win.add(vbox)

    paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
    paned.set_position(196)
    vbox.pack_start(paned, True, True, 0)

    # Left sidebar: real Gtk.TreeView file tree
    tree_store = Gtk.TreeStore(str)
    root_it = tree_store.append(None, ["mp6/"])
    for name in [
        "Makefile",
        "README.md",
        "mp6.py",
        "mp6_core.c",
        "bench_v1.py",
        "generate_clips_v1.py",
        "capture_real_os_clips.py",
        "requirements.txt",
    ]:
        tree_store.append(root_it, [name])
    tests_it = tree_store.append(root_it, ["tests/"])
    tree_store.append(tests_it, ["test_mp6_roundtrip.py"])
    assets_it = tree_store.append(root_it, ["assets/"])
    for a in ["real_os_scroll.png", "real_os_tabs_30s.png", "clip1_ide.png", "clip2_agent.png"]:
        tree_store.append(assets_it, [a])

    tv_files = Gtk.TreeView(model=tree_store)
    renderer = Gtk.CellRendererText()
    col = Gtk.TreeViewColumn("Explorer", renderer, text=0)
    tv_files.append_column(col)
    tv_files.expand_all()
    left_sw = Gtk.ScrolledWindow()
    left_sw.add(tv_files)
    paned.add1(left_sw)

    def _make_code_view(filepath: str, max_lines: int = 900):
        buf = Gtk.TextBuffer()
        tag_kw = buf.create_tag("kw", foreground="#c678dd", weight=Pango.Weight.BOLD)
        tag_str = buf.create_tag("str", foreground="#98c379")
        tag_cmt = buf.create_tag("cmt", foreground="#5c6370", style=Pango.Style.ITALIC)
        tag_num = buf.create_tag("num", foreground="#d19a66")
        tag_ln = buf.create_tag("ln", foreground="#4b5263")

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[:max_lines]

        kw_re = re.compile(
            r"\b(def|class|return|import|from|for|while|if|elif|else|static|inline|const|void|int|uint8_t|uint16_t|uint32_t|uint64_t|int32_t|float|double|for|sizeof|struct|return|assert)\b"
        )
        num_re = re.compile(r"\b(0x[0-9a-fA-F]+|\d+(?:\.\d+)?)\b")

        it = buf.get_end_iter()
        for idx, line in enumerate(lines, 1):
            ln_txt = f"{idx:4d}  "
            buf.insert_with_tags(it, ln_txt, tag_ln)
            s = line.rstrip("\n") + "\n"
            stripped = s.lstrip()
            if stripped.startswith(("//", "#", "/*", "*")):
                buf.insert_with_tags(it, s, tag_cmt)
                continue
            start_off = it.get_offset()
            buf.insert(it, s)
            for m in kw_re.finditer(s):
                a = buf.get_iter_at_offset(start_off + m.start())
                b = buf.get_iter_at_offset(start_off + m.end())
                buf.apply_tag(tag_kw, a, b)
            for m in num_re.finditer(s):
                a = buf.get_iter_at_offset(start_off + m.start())
                b = buf.get_iter_at_offset(start_off + m.end())
                buf.apply_tag(tag_num, a, b)
            for m in re.finditer(r'"[^"\n]*"', s):
                a = buf.get_iter_at_offset(start_off + m.start())
                b = buf.get_iter_at_offset(start_off + m.end())
                buf.apply_tag(tag_str, a, b)

        view = Gtk.TextView(buffer=buf)
        view.set_editable(False)
        view.set_cursor_visible(True)
        view.set_left_margin(6)
        view.set_right_margin(6)
        view.set_wrap_mode(Gtk.WrapMode.NONE)
        sw = Gtk.ScrolledWindow()
        sw.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.ALWAYS)
        sw.add(view)
        return sw, view

    sw_c, view_c = _make_code_view(os.path.join(REPO_DIR, "mp6_core.c"), max_lines=900)
    sw_py, view_py = _make_code_view(os.path.join(REPO_DIR, "mp6.py"), max_lines=900)

    # Tab 3: Live build & benchmark output console + progress bars
    diag_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    diag_box.set_border_width(10)
    hdr_lbl = Gtk.Label(label="Build & Verification Console — Native C Core + Codec Suite")
    hdr_lbl.set_xalign(0.0)
    diag_box.pack_start(hdr_lbl, False, False, 0)

    pbar = Gtk.ProgressBar()
    pbar.set_show_text(True)
    pbar.set_fraction(0.15)
    pbar.set_text("Streaming Verify: 15%")
    diag_box.pack_start(pbar, False, False, 0)

    list_store = Gtk.ListStore(str, str, str, str)
    for row in [
        ("rans_c_core", "32-bit rANS", "PASS", "bit-exact"),
        ("header_crc32", "64B taste hdr", "PASS", "tamper rejected"),
        ("soaking_tessera", "RGB24 lossless", "PASS", "SHA-256 exact"),
        ("decode_stream", "O(1) RAM gen", "PASS", "parity verified"),
        ("world_sponge", "static cam", "PASS", "half-pel MV"),
        ("block_dct", "fallback track", "PASS", "deterministic"),
    ]:
        list_store.append(list(row))
    tv_diag = Gtk.TreeView(model=list_store)
    for i, cname in enumerate(["Subsystem", "Codec Track", "Status", "Verification"]):
        r = Gtk.CellRendererText()
        c = Gtk.TreeViewColumn(cname, r, text=i)
        c.set_min_width(140)
        tv_diag.append_column(c)
    diag_box.pack_start(tv_diag, False, False, 4)

    log_buf = Gtk.TextBuffer()
    log_buf.set_text("[00:00.0] gcc -O3 -fopenmp -shared -fPIC mp6_core.c -o libmp6_core.so\n"
                     "[00:00.4] linked native C core (FNV-1a strip hash + 32-bit rANS + OpenMP)\n")
    log_view = Gtk.TextView(buffer=log_buf)
    log_view.set_editable(False)
    log_sw = Gtk.ScrolledWindow()
    log_sw.add(log_view)
    diag_box.pack_start(log_sw, True, True, 0)

    nb = Gtk.Notebook()
    nb.append_page(sw_c, Gtk.Label(label="mp6_core.c"))
    nb.append_page(sw_py, Gtk.Label(label="mp6.py"))
    nb.append_page(diag_box, Gtk.Label(label="Build & Verify"))
    paned.add2(nb)

    # Bottom status bar
    status_lbl = Gtk.Label(label="UTF-8  |  LF  |  C99 / Python3  |  Line 1  |  Ready")
    status_lbl.set_xalign(0.0)
    status_lbl.get_style_context().add_class("statusbar")
    vbox.pack_start(status_lbl, False, False, 0)

    win.show_all()
    win.maximize()

    state = {"tick": 0, "c_scroll": 0.0, "py_scroll": 0.0, "t0": time.monotonic()}

    def _on_tick():
        state["tick"] += 1
        tk = state["tick"]
        elapsed = time.monotonic() - state["t0"]
        if elapsed > duration_s + 2.5:
            Gtk.main_quit()
            return False

        if mode == "scroll":
            # 100% strictly novel downward scroll through mp6_core.c — ZERO looping!
            vadj = sw_c.get_vadjustment()
            state["c_scroll"] += 26.0  # ~1.5 lines per 33ms tick
            vadj.set_value(min(vadj.get_upper() - vadj.get_page_size(), state["c_scroll"]))
            approx_line = 1 + int(state["c_scroll"] / 15.0)
            status_lbl.set_text(
                f"mp6_core.c  |  UTF-8  |  Line {approx_line:4d}, Col {(tk % 48) + 1:2d}  |  Tick {tk:04d}  |  100% Novel Scroll"
            )
        else:
            # 30-second multi-tab developer workflow: real tab revisits + ongoing scrolling + live logs
            phase = int(elapsed / 3.0) % 6
            if phase in (0, 3):
                nb.set_current_page(0)
                if tk % 2 == 0:
                    vadj = sw_c.get_vadjustment()
                    state["c_scroll"] += 12.0
                    vadj.set_value(min(vadj.get_upper() - vadj.get_page_size(), state["c_scroll"]))
                ln = 1 + int(state["c_scroll"] / 15.0)
                status_lbl.set_text(f"mp6_core.c  |  Tab 1/3  |  Line {ln:4d}  |  t={elapsed:5.1f}s")
            elif phase in (1, 4):
                nb.set_current_page(1)
                if tk % 2 == 0:
                    vadj = sw_py.get_vadjustment()
                    state["py_scroll"] += 14.0
                    vadj.set_value(min(vadj.get_upper() - vadj.get_page_size(), state["py_scroll"]))
                ln = 1 + int(state["py_scroll"] / 15.0)
                status_lbl.set_text(f"mp6.py  |  Tab 2/3  |  Line {ln:4d}  |  t={elapsed:5.1f}s")
            else:
                nb.set_current_page(2)
                frac = min(1.0, (elapsed / max(1.0, duration_s)))
                pbar.set_fraction(frac)
                pbar.set_text(f"Verification Suite: {int(frac * 100):d}% ({tk} frames)")
                if tk % 10 == 0:
                    it = log_buf.get_end_iter()
                    log_buf.insert(it, f"[{elapsed:05.1f}s] frame_check #{tk:04d} crc32=OK area_conserved=True\n")
                    lv_adj = log_sw.get_vadjustment()
                    lv_adj.set_value(lv_adj.get_upper())
                status_lbl.set_text(f"Build & Verify  |  Tab 3/3  |  Progress {int(frac * 100)}%  |  t={elapsed:5.1f}s")
        return True

    GLib.timeout_add(33, _on_tick)
    Gtk.main()


def capture_clip(name: str, mode: str, n_frames: int, display_num: int = 97) -> str:
    os.makedirs(CLIPS_DIR, exist_ok=True)
    out_path = os.path.join(CLIPS_DIR, f"{name}.mkv")
    disp = f":{display_num}"
    duration_s = n_frames / 30.0

    xvfb = None
    wm = None
    app = None
    try:
        xvfb = subprocess.Popen(
            ["Xvfb", disp, "-screen", "0", "960x544x24", "-ac", "+extension", "RENDER"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.8)

        env = os.environ.copy()
        env["DISPLAY"] = disp
        env["GTK_THEME"] = "Adwaita:dark"
        env["NO_AT_BRIDGE"] = "1"

        wm = subprocess.Popen(
            ["metacity", "--replace", "--no-composite"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.6)

        app = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--run-app", mode, "--duration", str(duration_s + 2.0)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.2)

        # Live X11 desktop capture directly from Xvfb framebuffer into lossless RGB24 FFV1
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "x11grab",
            "-draw_mouse", "1",
            "-framerate", "30",
            "-video_size", "960x544",
            "-i", disp,
            "-frames:v", str(n_frames),
            "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0",
            out_path,
        ]
        t0 = time.perf_counter()
        subprocess.check_call(cmd)
        dt = time.perf_counter() - t0
        sz_kb = os.stat(out_path).st_size / 1024.0
        print(f"[x11grab] Captured {out_path} ({n_frames}f @ 30fps, {sz_kb:.1f} KB lossless FFV1 source) in {dt:.1f}s", flush=True)
        return out_path
    finally:
        for p in (app, wm, xvfb):
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=3)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-app", choices=["scroll", "tabs"], default=None)
    ap.add_argument("--duration", type=float, default=6.0)
    args = ap.parse_args()
    if args.run_app is not None:
        _run_gtk_app(args.run_app, args.duration)
        return 0

    capture_clip("real_os_scroll", "scroll", n_frames=120, display_num=97)
    capture_clip("real_os_tabs_30s", "tabs", n_frames=900, display_num=98)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
