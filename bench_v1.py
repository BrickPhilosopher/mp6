#!/usr/bin/env python3
"""
Hardened Hostile-Referee Benchmark Suite for MP.6 v1.0.

Measures exact standalone disk bytes, encode FPS, cold subprocess decode FPS,
and peak RSS (VmHWM MB) for EVERY codec in identical RGB24 space:
  1. Real OS Desktop Screen Recordings (live `ffmpeg -f x11grab` via GTK3 + metacity):
       - real_os_scroll   (960x544 @ 30fps, 120f = 4s, 100% novel non-repeating scroll)
       - real_os_tabs_30s (960x544 @ 30fps, 900f = 30s, real multi-tab developer workflow)
     Head-to-head lossless RGB24 race against FFV1, libaom-av1 lossless, libx264rgb,
     zstd --long=31 -19, and LZMA2 (xz -6), plus lossy YUV420 SVT-AV1 CRF12 comparator.
  2. Synthetic Stress Suite (`generate_clips_v1.py`) + Xiph Foreman Honest Boundary:
       - clip1_ide, clip2_agent (lossless comparators + lossy comparators)
       - clip3_cam, clip4_foreman (matched-quality vs SVT-AV1, libx265, libx264)
  3. Long-Horizon Synthetic Tab-Cycle Scaling (4s, 15s, 30s, 60s = 1,800f):
       - Includes cold subprocess VmHWM peak RAM for BOTH batch `decode_bytes()`
         and O(1) streaming `decode_stream()`.
  4. Selective Structural / Metadata Layer Read (`water_mask`) across ALL 6 clips.
"""
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
import mp6

ASSETS_DIR = os.path.join(REPO_DIR, "assets")
OUT_DIR = os.path.join(REPO_DIR, "out")
SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def _run_timed_cmd(cmd: List[str], stdin_path: Optional[str] = None, stdout_devnull: bool = True) -> Tuple[float, float]:
    """Run external command via `/usr/bin/time -v` and return (elapsed_s, peak_rss_mb)."""
    t0 = time.perf_counter()
    wrapped = ["/usr/bin/time", "-v", *cmd]
    stdin_f = open(stdin_path, "rb") if stdin_path else None
    try:
        proc = subprocess.run(
            wrapped,
            stdin=stdin_f,
            stdout=subprocess.DEVNULL if stdout_devnull else subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    finally:
        if stdin_f is not None:
            stdin_f.close()
    dt = time.perf_counter() - t0
    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_txt)
    rss_mb = (int(m.group(1)) / 1024.0) if m else 0.0
    return dt, round(rss_mb, 1)


def _measure_mp6_cold_decode(mp6_path: str, n_frames: int, stream: bool) -> dict:
    """Measure cold fresh-subprocess decode FPS, peak RSS (VmHWM MB), and SHA-256."""
    if stream:
        code = (
            "import hashlib, json, resource, sys, time; "
            "sys.path.insert(0, sys.argv[1]); import mp6; "
            "t0 = time.perf_counter(); "
            "b = open(sys.argv[2], 'rb').read(); "
            "h = hashlib.sha256(); n = 0\n"
            "for fr in mp6.decode_stream(b):\n"
            "    h.update(fr.tobytes()); n += 1\n"
            "dt = time.perf_counter() - t0; "
            "vm = 0\n"
            "for ln in open('/proc/self/status'):\n"
            "    if ln.startswith('VmHWM:'): vm = int(ln.split()[1])\n"
            "print(json.dumps({'n': n, 'dt': dt, 'rss_mb': round(vm/1024.0, 1), 'sha': h.hexdigest()}))"
        )
    else:
        code = (
            "import hashlib, json, resource, sys, time; "
            "sys.path.insert(0, sys.argv[1]); import mp6; "
            "t0 = time.perf_counter(); "
            "b = open(sys.argv[2], 'rb').read(); "
            "fr, _ = mp6.decode_bytes(b); "
            "dt = time.perf_counter() - t0; "
            "sha = hashlib.sha256(fr.tobytes()).hexdigest(); "
            "vm = 0\n"
            "for ln in open('/proc/self/status'):\n"
            "    if ln.startswith('VmHWM:'): vm = int(ln.split()[1])\n"
            "print(json.dumps({'n': int(fr.shape[0]), 'dt': dt, 'rss_mb': round(vm/1024.0, 1), 'sha': sha}))"
        )
    out = subprocess.check_output([sys.executable, "-c", code, REPO_DIR, mp6_path]).decode("utf-8")
    d = json.loads(out)
    return {
        "dec_s": round(d["dt"], 3),
        "dec_fps": round(n_frames / max(1e-6, d["dt"]), 1),
        "peak_rss_mb": d["rss_mb"],
        "sha256": d["sha"],
    }


def _decode_ffmpeg_rgb_telemetry(encoded_path: str, n_frames: int) -> Tuple[float, float]:
    """Cold subprocess decode of any ffmpeg-readable stream to RGB24 -> (dec_fps, peak_rss_mb)."""
    dt, rss_mb = _run_timed_cmd([
        "ffmpeg", "-v", "error", "-i", encoded_path,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], stdout_devnull=True)
    return round(n_frames / max(1e-6, dt), 1), rss_mb


def _bench_lossless_suite(
    clip_path: str, ref_rgb: np.ndarray, ref_sha: str, td: str, tag: str, include_aom: bool = True
) -> Dict[str, dict]:
    """Run all bit-exact RGB24 lossless comparators with encode/decode FPS & peak RSS MB."""
    T, H, W, _ = ref_rgb.shape
    raw_path = os.path.join(td, f"{tag}_raw.rgb")
    with open(raw_path, "wb") as f:
        f.write(np.ascontiguousarray(ref_rgb, dtype=np.uint8).tobytes())

    out: Dict[str, dict] = {}

    # 1. FFV1 lossless (-level 3 -g 9999 -coder 1 -context 1 -pix_fmt bgr0)
    raw_in = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", raw_path]
    ffv1_p = os.path.join(td, f"{tag}_ffv1.mkv")
    enc_s, enc_rss = _run_timed_cmd([
        "ffmpeg", "-y", "-v", "error", *raw_in,
        "-c:v", "ffv1", "-level", "3", "-g", "9999", "-coder", "1", "-context", "1",
        "-pix_fmt", "bgr0", ffv1_p,
    ])
    dec_fps, dec_rss = _decode_ffmpeg_rgb_telemetry(ffv1_p, T)
    dec_fr, _, _ = mp6.read_video_rgb(ffv1_p)
    exact = bool(np.array_equal(ref_rgb, dec_fr))
    assert exact, f"FFV1 not bit-exact on {tag}!"
    sz = os.stat(ffv1_p).st_size
    out["ffv1_lossless"] = {
        "bytes": sz, "kb": round(sz / 1024.0, 2), "bit_exact": exact,
        "enc_fps": round(T / max(1e-6, enc_s), 1), "enc_rss_mb": enc_rss,
        "dec_fps": dec_fps, "dec_rss_mb": dec_rss,
    }

    # 2. libaom-av1 true RGB24 lossless (-aom-params lossless=1 -cpu-used 6 -row-mt 1 -tiles 2x2 -g 9999 -pix_fmt gbrp)
    if include_aom:
        aom_p = os.path.join(td, f"{tag}_aom_ll.mkv")
        enc_s, enc_rss = _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", *raw_in,
            "-c:v", "libaom-av1", "-aom-params", "lossless=1",
            "-cpu-used", "6", "-row-mt", "1", "-tiles", "2x2",
            "-g", "9999", "-pix_fmt", "gbrp", aom_p,
        ])
        dec_fps, dec_rss = _decode_ffmpeg_rgb_telemetry(aom_p, T)
        dec_fr, _, _ = mp6.read_video_rgb(aom_p)
        exact = bool(np.array_equal(ref_rgb, dec_fr))
        assert exact, f"libaom-av1 lossless not bit-exact on {tag}!"
        sz = os.stat(aom_p).st_size
        out["libaom_av1_lossless"] = {
            "bytes": sz, "kb": round(sz / 1024.0, 2), "bit_exact": exact,
            "enc_fps": round(T / max(1e-6, enc_s), 1), "enc_rss_mb": enc_rss,
            "dec_fps": dec_fps, "dec_rss_mb": dec_rss,
        }

    # 3. libx264rgb lossless (-crf 0 -preset veryslow -g 9999 and -g 60)
    for gop in (9999, 60):
        x264r_p = os.path.join(td, f"{tag}_x264rgb_g{gop}.mkv")
        gop_flags = ["-g", str(gop)] if gop == 9999 else ["-g", "60", "-keyint_min", "60"]
        enc_s, enc_rss = _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", *raw_in,
            "-c:v", "libx264rgb", "-crf", "0", "-preset", "veryslow",
            *gop_flags, x264r_p,
        ])
        dec_fps, dec_rss = _decode_ffmpeg_rgb_telemetry(x264r_p, T)
        dec_fr, _, _ = mp6.read_video_rgb(x264r_p)
        exact = bool(np.array_equal(ref_rgb, dec_fr))
        assert exact, f"libx264rgb g{gop} not bit-exact on {tag}!"
        sz = os.stat(x264r_p).st_size
        out[f"libx264rgb_g{gop}"] = {
            "bytes": sz, "kb": round(sz / 1024.0, 2), "bit_exact": exact,
            "enc_fps": round(T / max(1e-6, enc_s), 1), "enc_rss_mb": enc_rss,
            "dec_fps": dec_fps, "dec_rss_mb": dec_rss,
        }

    # 4. zstd --long=31 -19 on raw RGB24
    zst_p = os.path.join(td, f"{tag}_raw.rgb.zst")
    zst_dec_p = os.path.join(td, f"{tag}_raw_zst_dec.rgb")
    enc_s, enc_rss = _run_timed_cmd(["zstd", "--long=31", "-19", "-T0", "-q", "-f", raw_path, "-o", zst_p])
    dec_s, dec_rss = _run_timed_cmd(["zstd", "--long=31", "-d", "-q", "-f", zst_p, "-o", zst_dec_p])
    h = hashlib.sha256()
    with open(zst_dec_p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    exact = (h.hexdigest() == ref_sha)
    assert exact, f"zstd not bit-exact on {tag}!"
    os.remove(zst_dec_p)
    sz = os.stat(zst_p).st_size
    out["zstd_long31_19"] = {
        "bytes": sz, "kb": round(sz / 1024.0, 2), "bit_exact": exact,
        "enc_fps": round(T / max(1e-6, enc_s), 1), "enc_rss_mb": enc_rss,
        "dec_fps": round(T / max(1e-6, dec_s), 1), "dec_rss_mb": dec_rss,
    }

    # 5. LZMA2 (xz -6 -T0) on raw RGB24 (for clips <= 450 frames so wall time stays bounded)
    if T <= 450:
        xz_p = os.path.join(td, f"{tag}_raw.rgb.xz")
        xz_dec_p = os.path.join(td, f"{tag}_raw_xz_dec.rgb")
        enc_s, enc_rss = _run_timed_cmd(["bash", "-c", f"xz -6 -T0 -c '{raw_path}' > '{xz_p}'"])
        dec_s, dec_rss = _run_timed_cmd(["bash", "-c", f"xz -d -c '{xz_p}' > '{xz_dec_p}'"])
        h = hashlib.sha256()
        with open(xz_dec_p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        exact = (h.hexdigest() == ref_sha)
        assert exact, f"xz not bit-exact on {tag}!"
        os.remove(xz_dec_p)
        sz = os.stat(xz_p).st_size
        out["lzma2_raw"] = {
            "bytes": sz, "kb": round(sz / 1024.0, 2), "bit_exact": exact,
            "enc_fps": round(T / max(1e-6, enc_s), 1), "enc_rss_mb": enc_rss,
            "dec_fps": round(T / max(1e-6, dec_s), 1), "dec_rss_mb": dec_rss,
        }

    os.remove(raw_path)
    return out


def _encode_lossy_with_telemetry(
    clip_path: str, ref_rgb: np.ndarray, codec: str, crf: int, out_path: str, gop: int = 0, threads: int = 8
) -> Tuple[dict, np.ndarray]:
    T = ref_rgb.shape[0]
    gop_args = ["-g", str(gop), "-keyint_min", str(gop)] if gop > 0 else []
    if codec == "libx264":
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", str(threads), "-i", clip_path,
            "-c:v", "libx264", "-preset", "veryslow", "-crf", str(crf), *gop_args,
            "-threads", str(threads), "-pix_fmt", "yuv420p", out_path,
        ]
    elif codec == "libx265":
        x265p = f"log-level=error:pools={threads}" + (f":keyint={gop}:min-keyint={gop}" if gop > 0 else "")
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", str(threads), "-i", clip_path,
            "-c:v", "libx265", "-preset", "slow", "-crf", str(crf),
            "-x265-params", x265p, "-pix_fmt", "yuv420p", out_path,
        ]
    elif codec == "libsvtav1":
        svtp = f"lp={threads}" + (f":keyint={gop}" if gop > 0 else "")
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", str(threads), "-i", clip_path,
            "-c:v", "libsvtav1", "-preset", "4", "-crf", str(crf),
            "-svtav1-params", svtp, "-pix_fmt", "yuv420p", out_path,
        ]
    else:
        raise ValueError(codec)

    enc_s, enc_rss = _run_timed_cmd(cmd)
    dec_fps, dec_rss = _decode_ffmpeg_rgb_telemetry(out_path, T)
    dec_fr, _, _ = mp6.read_video_rgb(out_path)
    sz = os.stat(out_path).st_size
    rec = {
        "codec": codec,
        "crf": crf,
        "gop": gop,
        "bytes": sz,
        "kb": round(sz / 1024.0, 2),
        "psnr": round(mp6.compute_psnr(ref_rgb, dec_fr), 2),
        "ssim": round(mp6.compute_ssim(ref_rgb, dec_fr), 4),
        "enc_s": round(enc_s, 2),
        "enc_fps": round(T / max(1e-6, enc_s), 1),
        "enc_rss_mb": enc_rss,
        "dec_fps": dec_fps,
        "dec_rss_mb": dec_rss,
    }
    return rec, dec_fr


def _search_matched_bitrate(
    clip_path: str, ref_rgb: np.ndarray, codec: str, target_bytes: int, td: str, tag: str
) -> Tuple[dict, np.ndarray]:
    lo, hi = (4, 51) if codec in ("libx264", "libx265") else (4, 63)
    best_rec = None
    best_dec = None
    best_diff = 1 << 60
    ext = "mp4" if codec in ("libx264", "libx265") else "mkv"
    for _ in range(6):
        mid = (lo + hi) // 2
        out_p = os.path.join(td, f"{tag}_{codec}_br_c{mid}.{ext}")
        rec, dec = _encode_lossy_with_telemetry(clip_path, ref_rgb, codec, mid, out_p, gop=0, threads=8)
        diff = abs(rec["bytes"] - target_bytes)
        if diff < best_diff:
            best_diff = diff
            best_rec = rec
            best_dec = dec
        if diff <= target_bytes * 0.05 or lo >= hi:
            break
        if rec["bytes"] > target_bytes:
            lo = mid + 1
        else:
            hi = mid - 1
    assert best_rec is not None and best_dec is not None
    return best_rec, best_dec


def _search_matched_quality(
    clip_path: str, ref_rgb: np.ndarray, codec: str, target_psnr: float, td: str, tag: str
) -> dict:
    lo, hi = (1, 51) if codec in ("libx264", "libx265") else (4, 63)
    ext = "mp4" if codec in ("libx264", "libx265") else "mkv"
    if target_psnr >= 90.0:
        out_p = os.path.join(td, f"{tag}_{codec}_mq_c{lo}.{ext}")
        rec, _ = _encode_lossy_with_telemetry(clip_path, ref_rgb, codec, lo, out_p, gop=0, threads=8)
        rec["reached_target"] = rec["psnr"] >= target_psnr - 0.15
        return rec
    best_ge = None
    best_any = None
    for _ in range(6):
        mid = (lo + hi) // 2
        out_p = os.path.join(td, f"{tag}_{codec}_mq_c{mid}.{ext}")
        rec, _ = _encode_lossy_with_telemetry(clip_path, ref_rgb, codec, mid, out_p, gop=0, threads=8)
        if best_any is None or rec["psnr"] > best_any["psnr"]:
            best_any = rec
        if rec["psnr"] >= target_psnr - 0.15:
            if best_ge is None or rec["bytes"] < best_ge["bytes"]:
                best_ge = rec
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break
    chosen = dict(best_ge if best_ge is not None else best_any)
    chosen["reached_target"] = best_ge is not None
    return chosen


def make_4panel_visual(
    title: str,
    panels: List[Tuple[str, str, np.ndarray]],
    crop_box: Tuple[int, int, int, int],
    save_paths: List[str],
    is_screen: bool = True,
) -> None:
    font_title = ImageFont.truetype(SANS_BOLD, 18)
    font_hdr = ImageFont.truetype(SANS_BOLD, 13)
    font_sub = ImageFont.truetype(MONO_FONT, 11)

    H, W, _ = panels[0][2].shape
    disp_w = min(400, W)
    disp_h = int(round(H * (disp_w / float(W))))
    x0, y0, x1, y1 = crop_box
    cw, ch = x1 - x0, y1 - y0
    zoom_w = disp_w
    zoom_h = int(round(ch * (zoom_w / float(cw))))

    pad = 16
    top_hdr = 44
    panel_hdr = 46
    zoom_hdr = 22
    total_w = pad * 5 + disp_w * 4
    total_h = top_hdr + panel_hdr + disp_h + 10 + zoom_hdr + zoom_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), title, fill=(15, 23, 42), font=font_title)

    for idx, (label, stats, img_rgb) in enumerate(panels):
        px = pad + idx * (disp_w + pad)
        py = top_hdr
        accent = (16, 120, 75) if idx == 1 else ((30, 64, 175) if idx == 0 else (71, 85, 105))
        draw.rectangle([px, py, px + disp_w, py + panel_hdr - 4], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        draw.rectangle([px, py, px + 5, py + panel_hdr - 4], fill=accent)
        draw.text((px + 12, py + 4), label, fill=(15, 23, 42), font=font_hdr)
        draw.text((px + 12, py + 23), stats, fill=(51, 65, 85), font=font_sub)

        im = Image.fromarray(img_rgb)
        im_disp = im.resize((disp_w, disp_h), Image.Resampling.BILINEAR if is_screen else Image.Resampling.BICUBIC)
        im_draw = ImageDraw.Draw(im_disp)
        sx, sy = disp_w / float(W), disp_h / float(H)
        im_draw.rectangle([int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)], outline=(234, 179, 8), width=2)
        canvas.paste(im_disp, (px, py + panel_hdr))
        draw.rectangle([px, py + panel_hdr, px + disp_w, py + panel_hdr + disp_h], outline=(148, 163, 184), width=1)

        zy = py + panel_hdr + disp_h + 10
        draw.text((px + 2, zy + 2), "Zoomed Crop (Nearest-Neighbor)", fill=(71, 85, 105), font=font_sub)
        crop = im.crop((x0, y0, x1, y1)).resize((zoom_w, zoom_h), Image.Resampling.NEAREST)
        canvas.paste(crop, (px, zy + zoom_hdr))
        draw.rectangle([px, zy + zoom_hdr, px + zoom_w, zy + zoom_hdr + zoom_h], outline=(148, 163, 184), width=1)

    for sp in save_paths:
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        canvas.save(sp, format="PNG", optimize=True)


def run_real_os_clip(cid: str, title: str, cpath: str, visual_frame: int, crop_box: Tuple[int, int, int, int], td: str) -> dict:
    ref_rgb, fn, fd = mp6.read_video_rgb(cpath)
    T, H, W, _ = ref_rgb.shape
    raw_bytes = T * H * W * 3
    ref_sha = hashlib.sha256(ref_rgb.tobytes()).hexdigest()

    mp6_path = os.path.join(td, f"{cid}.mp6")
    blob, info = mp6.encode_frames(ref_rgb, fps_num=fn, fps_den=fd, mode="auto", quality=64.0)
    with open(mp6_path, "wb") as f:
        f.write(blob)
    mp6_bytes = os.stat(mp6_path).st_size

    batch_tel = _measure_mp6_cold_decode(mp6_path, T, stream=False)
    stream_tel = _measure_mp6_cold_decode(mp6_path, T, stream=True)
    assert batch_tel["sha256"] == ref_sha, f"Batch decode SHA mismatch on {cid}"
    assert stream_tel["sha256"] == ref_sha, f"Stream decode SHA mismatch on {cid}"

    mp6_dec, mp6_meta = mp6.decode_bytes(blob)
    _, meta_s = mp6.decode_bytes(blob, water_mask=mp6.WATER_LAYER_STRUCTURE)
    _, meta_si = mp6.decode_bytes(blob, water_mask=(mp6.WATER_LAYER_STRUCTURE | mp6.WATER_LAYER_ILLUM))

    lossless = _bench_lossless_suite(cpath, ref_rgb, ref_sha, td, cid, include_aom=True)

    # Lossy YUV420 SVT-AV1 comparators (explicitly labeled lossy — cannot reach bit-exact RGB24)
    av1_g60, dec_av1_g60 = _encode_lossy_with_telemetry(
        cpath, ref_rgb, "libsvtav1", 12, os.path.join(td, f"{cid}_svtav1_c12_g60.mkv"), gop=60, threads=8
    )
    av1_g9999, dec_av1_g9999 = _encode_lossy_with_telemetry(
        cpath, ref_rgb, "libsvtav1", 12, os.path.join(td, f"{cid}_svtav1_c12_g9999.mkv"), gop=9999, threads=8
    )
    x264_g60, dec_x264_g60 = _encode_lossy_with_telemetry(
        cpath, ref_rgb, "libx264", 12, os.path.join(td, f"{cid}_x264_c12_g60.mp4"), gop=60, threads=8
    )

    # Generate 4-panel visual proof directly from this exact run
    vf = min(visual_frame, T - 1)
    panels = [
        ("Original (Live X11 RGB24)", f"{W}x{H} RGB24 | Frame {vf+1}/{T}", ref_rgb[vf]),
        (
            f"MP.6 v1.0 ({info['mode']})",
            f"{mp6_bytes/1024:.2f}KB | Bit-Exact Lossless",
            mp6_dec[vf],
        ),
        (
            "SVT-AV1 p4 CRF12 (-g 9999, Lossy)",
            f"{av1_g9999['kb']:.2f}KB | {av1_g9999['psnr']:.2f}dB | SSIM {av1_g9999['ssim']:.4f}",
            dec_av1_g9999[vf],
        ),
        (
            "libx264 veryslow CRF12 (-g 60, Lossy)",
            f"{x264_g60['kb']:.2f}KB | {x264_g60['psnr']:.2f}dB | SSIM {x264_g60['ssim']:.4f}",
            dec_x264_g60[vf],
        ),
    ]
    make_4panel_visual(
        title,
        panels,
        crop_box,
        [os.path.join(ASSETS_DIR, f"{cid}.png"), os.path.join(OUT_DIR, f"{cid}.png")],
        is_screen=True,
    )

    print(
        f"[REAL {cid}] MP.6={mp6_bytes/1024:.2f}KB ({raw_bytes/mp6_bytes:.0f}:1, enc {T/info['encode_s']:.1f}FPS, "
        f"stream dec {stream_tel['dec_fps']:.1f}FPS @ {stream_tel['peak_rss_mb']}MB RSS) | "
        f"FFV1={lossless['ffv1_lossless']['kb']:.1f}KB | "
        f"AV1-LL={lossless['libaom_av1_lossless']['kb']:.1f}KB | "
        f"x264rgb={lossless['libx264rgb_g9999']['kb']:.1f}KB | "
        f"zstd-l31={lossless['zstd_long31_19']['kb']:.1f}KB | "
        f"SVT-AV1(lossy g9999)={av1_g9999['kb']:.1f}KB@{av1_g9999['psnr']:.1f}dB",
        flush=True,
    )

    return {
        "title": title,
        "width": W, "height": H, "n_frames": T,
        "raw_mb": round(raw_bytes / (1024.0 * 1024.0), 1),
        "mp6": {
            "mode": info["mode"],
            "bytes": mp6_bytes,
            "kb": round(mp6_bytes / 1024.0, 2),
            "ratio_vs_raw": round(raw_bytes / float(mp6_bytes), 1),
            "bit_exact_lossless": True,
            "enc_s": round(info["encode_s"], 2),
            "enc_fps": round(T / max(1e-6, info["encode_s"]), 1),
            "batch_dec_fps": batch_tel["dec_fps"],
            "batch_peak_rss_mb": batch_tel["peak_rss_mb"],
            "stream_dec_fps": stream_tel["dec_fps"],
            "stream_peak_rss_mb": stream_tel["peak_rss_mb"],
            "water_mask_proof": {
                "full_bytes": mp6_bytes,
                "structure_bit0_bytes": mp6.HEADER_SIZE + meta_s["wire_stats"]["hydrated_wire_bytes"],
                "structure_bit0_reduction_x": meta_s["wire_stats"]["wire_reduction_x"],
                "structure_plus_illum_bytes": mp6.HEADER_SIZE + meta_si["wire_stats"]["hydrated_wire_bytes"],
                "structure_plus_illum_reduction_x": meta_si["wire_stats"]["wire_reduction_x"],
            },
        },
        "lossless_comparators": lossless,
        "lossy_comparators": {
            "libsvtav1_crf12_g60": av1_g60,
            "libsvtav1_crf12_g9999": av1_g9999,
            "libx264_crf12_g60": x264_g60,
        },
    }


SYNTH_CLIPS = [
    {
        "id": "clip1_ide",
        "title": "Synthetic Clip 1: IDE + Terminal Scroll & Tab Return (960x544, 120f)",
        "path": os.path.join(REPO_DIR, "clips", "clip1_real_ide_scroll.y4m"),
        "mp6_quality": 64.0,
        "visual_frame": 56,
        "crop_box": (230, 72, 550, 232),
        "is_screen": True,
    },
    {
        "id": "clip2_agent",
        "title": "Synthetic Clip 2: Agent Ops Dashboard + Modal & Tab Return (960x544, 120f)",
        "path": os.path.join(REPO_DIR, "clips", "clip2_real_browser_agent.y4m"),
        "mp6_quality": 64.0,
        "visual_frame": 58,
        "crop_box": (240, 140, 580, 310),
        "is_screen": True,
    },
    {
        "id": "clip3_cam",
        "title": "Synthetic Clip 3: Static Cam + Cloud Illumination Sweep (640x368, 120f)",
        "path": os.path.join(REPO_DIR, "clips", "clip3_static_cam_illum.y4m"),
        "mp6_quality": 64.0,
        "visual_frame": 54,
        "crop_box": (180, 210, 420, 330),
        "is_screen": False,
    },
    {
        "id": "clip4_foreman",
        "title": "Public Clip 4: Xiph Foreman Handheld Natural Video (352x288, 60f) — Honest Boundary",
        "path": os.path.join(REPO_DIR, "clips", "clip4_natural_foreman.y4m"),
        "mp6_quality": 40.0,
        "visual_frame": 28,
        "crop_box": (110, 56, 238, 152),
        "is_screen": False,
    },
]


def run_synthetic_clip(cspec: dict, td: str) -> dict:
    cid = cspec["id"]
    cpath = cspec["path"]
    ref_rgb, fn, fd = mp6.read_video_rgb(cpath)
    T, H, W, _ = ref_rgb.shape
    raw_bytes = T * H * W * 3
    ref_sha = hashlib.sha256(ref_rgb.tobytes()).hexdigest()

    mp6_path = os.path.join(td, f"{cid}.mp6")
    blob, info = mp6.encode_frames(ref_rgb, fps_num=fn, fps_den=fd, mode="auto", quality=cspec["mp6_quality"])
    with open(mp6_path, "wb") as f:
        f.write(blob)
    mp6_bytes = os.stat(mp6_path).st_size

    batch_tel = _measure_mp6_cold_decode(mp6_path, T, stream=False)
    stream_tel = _measure_mp6_cold_decode(mp6_path, T, stream=True)
    assert batch_tel["sha256"] == stream_tel["sha256"]

    mp6_dec, mp6_meta = mp6.decode_bytes(blob)
    _, meta_s = mp6.decode_bytes(blob, water_mask=mp6.WATER_LAYER_STRUCTURE)
    _, meta_si = mp6.decode_bytes(blob, water_mask=(mp6.WATER_LAYER_STRUCTURE | mp6.WATER_LAYER_ILLUM))

    mp6_psnr = round(mp6.compute_psnr(ref_rgb, mp6_dec), 2)
    mp6_ssim = round(mp6.compute_ssim(ref_rgb, mp6_dec), 4)
    bit_exact = bool(np.array_equal(ref_rgb, mp6_dec))

    lossless = _bench_lossless_suite(cpath, ref_rgb, ref_sha, td, cid, include_aom=True) if cspec["is_screen"] else {}

    matched_br = {}
    matched_q = {}
    dec_vis: Dict[str, np.ndarray] = {}
    for codec in ("libsvtav1", "libx265", "libx264"):
        br, dec_f = _search_matched_bitrate(cpath, ref_rgb, codec, mp6_bytes, td, f"{cid}_{codec}")
        mq = _search_matched_quality(cpath, ref_rgb, codec, mp6_psnr, td, f"{cid}_{codec}")
        mq["mp6_size_win_x"] = round(mq["bytes"] / float(mp6_bytes), 2)
        matched_br[codec] = br
        matched_q[codec] = mq
        dec_vis[codec] = dec_f

    vf = min(cspec["visual_frame"], T - 1)
    mp6_stat = (
        f"{mp6_bytes/1024:.2f}KB | Bit-Exact Lossless"
        if bit_exact else f"{mp6_bytes/1024:.2f}KB | {mp6_psnr:.2f}dB | SSIM {mp6_ssim:.4f}"
    )
    panels = [
        ("Original (Ground Truth)", f"{W}x{H} RGB24 | Frame {vf+1}/{T}", ref_rgb[vf]),
        (f"MP.6 v1.0 ({info['mode']})", mp6_stat, mp6_dec[vf]),
        (
            f"SVT-AV1 p4 (crf {matched_br['libsvtav1']['crf']})",
            f"{matched_br['libsvtav1']['kb']:.2f}KB | {matched_br['libsvtav1']['psnr']:.2f}dB | SSIM {matched_br['libsvtav1']['ssim']:.4f}",
            dec_vis["libsvtav1"][vf],
        ),
        (
            f"libx265 slow (crf {matched_br['libx265']['crf']})",
            f"{matched_br['libx265']['kb']:.2f}KB | {matched_br['libx265']['psnr']:.2f}dB | SSIM {matched_br['libx265']['ssim']:.4f}",
            dec_vis["libx265"][vf],
        ),
    ]
    make_4panel_visual(
        cspec["title"] + " — Matched-Bitrate Visual Proof",
        panels,
        cspec["crop_box"],
        [os.path.join(ASSETS_DIR, f"{cid}.png"), os.path.join(OUT_DIR, f"{cid}.png")],
        is_screen=cspec["is_screen"],
    )

    print(
        f"[SYNTH {cid}] MP.6 ({info['mode']})={mp6_bytes/1024:.2f}KB enc={T/info['encode_s']:.1f}FPS "
        f"stream={stream_tel['dec_fps']:.1f}FPS@{stream_tel['peak_rss_mb']}MB | "
        f"SVT-AV1={matched_q['libsvtav1']['kb']:.1f}KB ({matched_q['libsvtav1']['mp6_size_win_x']}x) | "
        f"x265={matched_q['libx265']['kb']:.1f}KB ({matched_q['libx265']['mp6_size_win_x']}x)",
        flush=True,
    )

    return {
        "title": cspec["title"],
        "width": W, "height": H, "n_frames": T,
        "raw_mb": round(raw_bytes / (1024.0 * 1024.0), 1),
        "mp6": {
            "mode": info["mode"],
            "bytes": mp6_bytes,
            "kb": round(mp6_bytes / 1024.0, 2),
            "ratio_vs_raw": round(raw_bytes / float(mp6_bytes), 1),
            "psnr": mp6_psnr,
            "ssim": mp6_ssim,
            "bit_exact_lossless": bit_exact,
            "enc_s": round(info["encode_s"], 2),
            "enc_fps": round(T / max(1e-6, info["encode_s"]), 1),
            "batch_dec_fps": batch_tel["dec_fps"],
            "batch_peak_rss_mb": batch_tel["peak_rss_mb"],
            "stream_dec_fps": stream_tel["dec_fps"],
            "stream_peak_rss_mb": stream_tel["peak_rss_mb"],
            "water_mask_proof": {
                "full_bytes": mp6_bytes,
                "structure_bit0_bytes": mp6.HEADER_SIZE + meta_s["wire_stats"]["hydrated_wire_bytes"],
                "structure_bit0_reduction_x": meta_s["wire_stats"]["wire_reduction_x"],
                "structure_plus_illum_bytes": mp6.HEADER_SIZE + meta_si["wire_stats"]["hydrated_wire_bytes"],
                "structure_plus_illum_reduction_x": meta_si["wire_stats"]["wire_reduction_x"],
            },
        },
        "lossless_comparators": lossless,
        "matched_quality": matched_q,
        "matched_bitrate": matched_br,
    }


def run_long_horizon_scaling(td: str) -> dict:
    """Synthetic alternating IDE + Agent tab-cycle scaling test (4s, 15s, 30s, 60s = 1,800f)."""
    f1, _, _ = mp6.read_video_rgb(os.path.join(REPO_DIR, "clips", "clip1_real_ide_scroll.y4m"))
    f2, _, _ = mp6.read_video_rgb(os.path.join(REPO_DIR, "clips", "clip2_real_browser_agent.y4m"))
    cycle = np.concatenate([f1, f2], axis=0)  # (240, 544, 960, 3)
    horizons = [(4, 120), (15, 450), (30, 900), (60, 1800)]
    rows = []
    for secs, n_f in horizons:
        reps = (n_f + len(cycle) - 1) // len(cycle)
        seq = np.concatenate([cycle] * reps, axis=0)[:n_f]
        raw_bytes = int(seq.nbytes)
        ref_sha = hashlib.sha256(seq.tobytes()).hexdigest()
        y4m_p = os.path.join(td, f"long_{secs}s.y4m")
        mp6.write_video_y4m(seq, y4m_p, fps_num=30, fps_den=1)
        mp6_p = os.path.join(td, f"long_{secs}s.mp6")

        blob, info = mp6.encode_frames(seq, fps_num=30, fps_den=1, mode="soaking_tessera", quality=64.0)
        with open(mp6_p, "wb") as f:
            f.write(blob)
        mp6_bytes = os.stat(mp6_p).st_size

        stream_tel = _measure_mp6_cold_decode(mp6_p, n_f, stream=True)
        assert stream_tel["sha256"] == ref_sha
        batch_tel = _measure_mp6_cold_decode(mp6_p, n_f, stream=False)
        assert batch_tel["sha256"] == ref_sha

        # Lossless comparators on exact same RGB24 frames (via lossless FFV1 source or raw)
        # Note: y4m is yuv420p, so read_video_rgb(y4m_p) gives the exact RGB24 tensor that ffmpeg reads!
        # Since seq came from y4m clips, writing raw RGB directly guarantees identical input for lossless codecs!
        raw_p = os.path.join(td, f"long_{secs}s_raw.rgb")
        with open(raw_p, "wb") as f:
            f.write(np.ascontiguousarray(seq, dtype=np.uint8).tobytes())

        # zstd --long=31 -19 on raw RGB24
        zst_p = os.path.join(td, f"long_{secs}s.rgb.zst")
        zst_enc_s, _ = _run_timed_cmd(["zstd", "--long=31", "-19", "-T0", "-q", "-f", raw_p, "-o", zst_p])
        zst_sz = os.stat(zst_p).st_size

        # FFV1 lossless on raw RGB24
        ffv1_p = os.path.join(td, f"long_{secs}s_ffv1.mkv")
        _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "960x544", "-r", "30", "-i", raw_p,
            "-c:v", "ffv1", "-level", "3", "-g", "9999", "-coder", "1", "-context", "1",
            "-pix_fmt", "bgr0", ffv1_p,
        ])
        ffv1_sz = os.stat(ffv1_p).st_size

        # libx264rgb lossless -g 9999 on raw RGB24
        x264r_p = os.path.join(td, f"long_{secs}s_x264rgb.mkv")
        _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "960x544", "-r", "30", "-i", raw_p,
            "-c:v", "libx264rgb", "-crf", "0", "-preset", "veryslow", "-g", "9999", x264r_p,
        ])
        x264r_sz = os.stat(x264r_p).st_size
        os.remove(raw_p)

        # Lossy SVT-AV1 CRF12 (-g 60 & -g 9999) + libx264 CRF12 (-g 60 & -g 9999)
        av1_60_p = os.path.join(td, f"long_{secs}s_av1_g60.mkv")
        _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", "-threads", "8", "-i", y4m_p,
            "-c:v", "libsvtav1", "-preset", "4", "-crf", "12",
            "-svtav1-params", "lp=8:keyint=60", "-pix_fmt", "yuv420p", av1_60_p,
        ])
        av1_9999_p = os.path.join(td, f"long_{secs}s_av1_g9999.mkv")
        _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", "-threads", "8", "-i", y4m_p,
            "-c:v", "libsvtav1", "-preset", "4", "-crf", "12",
            "-svtav1-params", "lp=8:keyint=9999", "-pix_fmt", "yuv420p", av1_9999_p,
        ])
        x264_60_p = os.path.join(td, f"long_{secs}s_x264_g60.mp4")
        _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", "-threads", "8", "-i", y4m_p,
            "-c:v", "libx264", "-preset", "veryslow", "-crf", "12",
            "-g", "60", "-keyint_min", "60", "-threads", "8", "-pix_fmt", "yuv420p", x264_60_p,
        ])
        x264_9999_p = os.path.join(td, f"long_{secs}s_x264_g9999.mp4")
        _run_timed_cmd([
            "ffmpeg", "-y", "-v", "error", "-threads", "8", "-i", y4m_p,
            "-c:v", "libx264", "-preset", "veryslow", "-crf", "12",
            "-g", "9999", "-threads", "8", "-pix_fmt", "yuv420p", x264_9999_p,
        ])

        row = {
            "seconds": secs,
            "frames": n_f,
            "raw_mb": round(raw_bytes / (1024.0 * 1024.0), 1),
            "mp6_kb": round(mp6_bytes / 1024.0, 2),
            "mp6_vs_raw_x": round(raw_bytes / float(mp6_bytes), 1),
            "mp6_enc_fps": round(n_f / max(1e-6, info["encode_s"]), 1),
            "mp6_batch_dec_fps": batch_tel["dec_fps"],
            "mp6_batch_rss_mb": batch_tel["peak_rss_mb"],
            "mp6_stream_dec_fps": stream_tel["dec_fps"],
            "mp6_stream_rss_mb": stream_tel["peak_rss_mb"],
            "ffv1_lossless_kb": round(ffv1_sz / 1024.0, 2),
            "x264rgb_lossless_g9999_kb": round(x264r_sz / 1024.0, 2),
            "zstd_long31_19_kb": round(zst_sz / 1024.0, 2),
            "zstd_enc_fps": round(n_f / max(1e-6, zst_enc_s), 1),
            "svtav1_crf12_g60_kb": round(os.stat(av1_60_p).st_size / 1024.0, 2),
            "svtav1_crf12_g9999_kb": round(os.stat(av1_9999_p).st_size / 1024.0, 2),
            "x264_crf12_g60_kb": round(os.stat(x264_60_p).st_size / 1024.0, 2),
            "x264_crf12_g9999_kb": round(os.stat(x264_9999_p).st_size / 1024.0, 2),
        }
        rows.append(row)
        print(
            f"[LONG {secs:2d}s | {n_f:4d}f] MP.6={row['mp6_kb']:.2f}KB "
            f"(batch {row['mp6_batch_rss_mb']}MB -> stream {row['mp6_stream_rss_mb']}MB @ {row['mp6_stream_dec_fps']}FPS) | "
            f"FFV1={row['ffv1_lossless_kb']:.1f}KB | x264rgb={row['x264rgb_lossless_g9999_kb']:.1f}KB | "
            f"zstd-l31={row['zstd_long31_19_kb']:.1f}KB | SVT-AV1(g9999)={row['svtav1_crf12_g9999_kb']:.1f}KB",
            flush=True,
        )

    return {
        "description": "Synthetic alternating IDE + Agent Dashboard tab-cycle stress test (960x544 @ 30fps); demonstrates O(novelty) dictionary reuse on repeated screens.",
        "horizons": rows,
    }


def _get_toolchain_info() -> dict:
    ffv = subprocess.check_output(["ffmpeg", "-version"]).decode("utf-8", errors="replace").splitlines()
    zstv = subprocess.check_output(["zstd", "--version"]).decode("utf-8", errors="replace").strip()
    return {
        "ffmpeg_version_line": ffv[0] if ffv else "",
        "ffmpeg_build_config": ffv[2] if len(ffv) > 2 else "",
        "zstd_version": zstv,
        "exact_cli_flags": {
            "ffv1_lossless": "ffmpeg -i <in> -c:v ffv1 -level 3 -g 9999 -coder 1 -context 1 -pix_fmt bgr0 <out.mkv>",
            "libaom_av1_lossless": "ffmpeg -i <in> -c:v libaom-av1 -aom-params lossless=1 -cpu-used 6 -row-mt 1 -tiles 2x2 -g 9999 -pix_fmt gbrp <out.mkv>",
            "libx264rgb_lossless_g9999": "ffmpeg -i <in> -c:v libx264rgb -crf 0 -preset veryslow -g 9999 <out.mkv>",
            "libx264rgb_lossless_g60": "ffmpeg -i <in> -c:v libx264rgb -crf 0 -preset veryslow -g 60 -keyint_min 60 <out.mkv>",
            "zstd_long31_19": "zstd --long=31 -19 -T0 <raw.rgb> -o <out.rgb.zst>",
            "lzma2_raw": "xz -6 -T0 -c <raw.rgb> > <out.rgb.xz>",
            "libsvtav1_lossy": "ffmpeg -i <in> -c:v libsvtav1 -preset 4 -crf <crf> -svtav1-params lp=8[:keyint=<gop>] -pix_fmt yuv420p <out.mkv>",
            "libx265_lossy": "ffmpeg -i <in> -c:v libx265 -preset slow -crf <crf> -x265-params log-level=error:pools=8 -pix_fmt yuv420p <out.mp4>",
            "libx264_lossy": "ffmpeg -i <in> -c:v libx264 -preset veryslow -crf <crf> [-g <gop>] -pix_fmt yuv420p <out.mp4>",
        },
    }


def run_benchmark() -> dict:
    t0 = time.perf_counter()
    os.makedirs(ASSETS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    results: Dict[str, object] = {
        "codec_version": "MP.6 v1.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "toolchain": _get_toolchain_info(),
        "real_os_clips": {},
        "synthetic_clips": {},
    }

    with tempfile.TemporaryDirectory(prefix="mp6_hardened_bench_") as td:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_scroll = ex.submit(
                run_real_os_clip,
                "real_os_scroll",
                "Real OS Capture 1: Live X11 GTK3 IDE Continuous Scroll (100% Novel, Non-Repeating, 960x544, 120f)",
                os.path.join(REPO_DIR, "clips", "real_os_scroll.mkv"),
                55,
                (220, 90, 560, 260),
                td,
            )
            f_tabs = ex.submit(
                run_real_os_clip,
                "real_os_tabs_30s",
                "Real OS Capture 2: Live X11 Multi-Tab Developer Workflow (30s, 900f, Revisits + Live Updates)",
                os.path.join(REPO_DIR, "clips", "real_os_tabs_30s.mkv"),
                240,
                (220, 90, 560, 260),
                td,
            )
            f_synth = [ex.submit(run_synthetic_clip, cspec, td) for cspec in SYNTH_CLIPS]
            f_long = ex.submit(run_long_horizon_scaling, td)

            results["real_os_clips"]["real_os_scroll"] = f_scroll.result()
            results["real_os_clips"]["real_os_tabs_30s"] = f_tabs.result()
            for cspec, fut in zip(SYNTH_CLIPS, f_synth):
                results["synthetic_clips"][cspec["id"]] = fut.result()
            results["long_horizon_scaling"] = f_long.result()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res_path = os.path.join(REPO_DIR, "results_v1.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL HARDENED BENCHMARKS DONE in {results['elapsed_s']:.1f}s -> {res_path}", flush=True)
    return results


if __name__ == "__main__":
    run_benchmark()
