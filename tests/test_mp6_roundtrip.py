#!/usr/bin/env python3
"""
Standalone Cold Round-Trip, Determinism, Integrity, Area-Conservation,
and Selective Layer Hydration Test Suite for MP.6 v1.0.
Runs cleanly in a cold checkout without external clip files.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
import mp6


def _make_screen_clip(T: int = 16, H: int = 192, W: int = 320) -> np.ndarray:
    """Deterministic multi-pane scrolling UI clip with blinking cursor and tab return."""
    frames = np.full((T, H, W, 3), 24, dtype=np.uint8)
    # Fixed left sidebar
    frames[:, :, :64] = (30, 36, 48)
    for row in range(16, H - 16, 16):
        frames[:, row:row + 4, 10:52] = (140, 160, 190)
    # Scrolling editor pane
    buf_h = H + 64
    code_buf = np.full((buf_h, W - 64, 3), 18, dtype=np.uint8)
    for row in range(0, buf_h, 12):
        w_line = 40 + ((row * 37) % 160)
        code_buf[row:row + 3, 12:12 + w_line] = (120 + (row % 80), 200, 160)
    for t in range(T):
        scroll = (t * 4) if t < 10 else ((15 - t) * 4)
        frames[t, :, 64:] = code_buf[scroll:scroll + H]
        if t % 2 == 0:
            frames[t, 20:32, 80:84] = (240, 240, 255)
    return frames


def _make_static_cam_clip(T: int = 24, H: int = 160, W: int = 224) -> np.ndarray:
    """Deterministic textured static-camera scene with smooth illumination drift + moving object."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.empty((H, W, 3), dtype=np.float32)
    pat = 24.0 * np.sin(xx * 0.14) * np.cos(yy * 0.11) + rng.normal(0.0, 10.0, size=(H, W))
    base[:, :, 0] = np.clip(125.0 + pat, 10, 245)
    base[:, :, 1] = np.clip(118.0 + pat * 0.9, 10, 245)
    base[:, :, 2] = np.clip(110.0 + pat * 0.8, 10, 245)
    frames = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        gain = 0.85 + 0.25 * np.sin(2.0 * np.pi * t / float(T))
        img = np.clip(base * gain, 0, 255).astype(np.uint8)
        rx = 16 + t * 5
        img[96:124, rx:min(W, rx + 28)] = (210, 80, 55)
        frames[t] = img
    return frames


def _make_handheld_clip(T: int = 16, H: int = 128, W: int = 160) -> np.ndarray:
    """Deterministic moving-camera textured scene (routes to block_dct track)."""
    rng = np.random.default_rng(7)
    big = rng.integers(30, 220, size=(H + 64, W + 64, 3), dtype=np.uint8)
    # Mild spatial smoothing via 3x3 box average
    big_f = big.astype(np.float32)
    sm = (big_f[:-2, :-2] + big_f[:-2, 1:-1] + big_f[:-2, 2:] +
          big_f[1:-1, :-2] + big_f[1:-1, 1:-1] + big_f[1:-1, 2:] +
          big_f[2:, :-2] + big_f[2:, 1:-1] + big_f[2:, 2:]) / 9.0
    sm_u8 = np.clip(np.rint(sm), 0, 255).astype(np.uint8)
    frames = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        dx = t * 3
        dy = t * 2
        frames[t] = sm_u8[dy:dy + H, dx:dx + W]
    return frames


def test_native_c_rans_exact_roundtrip():
    rng = np.random.default_rng(1234)
    cases = [
        b"",
        b"\x00" * 4096,
        b"A",
        bytes([0] * 3000 + [1] * 800 + [2] * 150 + [3] * 50),
        rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes(),
        rng.choice([0, 1, 2, 7, 255], size=20000, p=[0.72, 0.15, 0.08, 0.04, 0.01]).astype(np.uint8).tobytes(),
    ]
    for raw in cases:
        enc = mp6.rans_compress(raw)
        dec = mp6.rans_decompress(enc)
        assert dec == raw
    skew = bytes([0] * 3000 + [1] * 800 + [2] * 150 + [3] * 50)
    assert len(mp6.rans_compress(skew)) < len(skew) * 0.25


def test_64byte_taste_header_and_tamper_rejection():
    sub_frames = _make_screen_clip(T=12)
    blob, info = mp6.encode_frames(sub_frames, 30, 1, mode="soaking_tessera", quality=55.0)
    assert len(blob) > 64
    assert blob[:4] == b"MP6\x02"

    meta = mp6.inspect_taste_header(blob[:64])
    assert meta["mode"] == "soaking_tessera"
    assert meta["width"] == sub_frames.shape[2]
    assert meta["height"] == sub_frames.shape[1]
    assert meta["n_frames"] == 12
    assert meta["total_bytes"] == len(blob)
    assert meta["taste_vector"]["psnr_est_db"] > 35.0
    assert meta["taste_vector"]["compression_ratio"] > 20.0

    # 1-bit header flip -> CRC32 rejection
    bad_hdr = bytearray(blob)
    bad_hdr[12] ^= 0x01
    with pytest.raises(ValueError, match="CRC32"):
        mp6.inspect_taste_header(bytes(bad_hdr[:64]))

    # 1-bit payload flip -> CRC32 rejection
    bad_pay = bytearray(blob)
    bad_pay[-17] ^= 0x80
    with pytest.raises(ValueError, match="CRC32"):
        mp6.decode_bytes(bytes(bad_pay))

    # Truncated payload -> rejection
    with pytest.raises(ValueError):
        mp6.decode_bytes(blob[:-10])


@pytest.mark.parametrize("mode_name,maker,min_psnr,expect_lossless", [
    ("soaking_tessera", _make_screen_clip, 90.0, True),
    ("soaking_world_sponge", _make_static_cam_clip, 34.0, False),
    ("block_dct", _make_handheld_clip, 24.0, False),
])
def test_cold_roundtrip_all_tracks(mode_name, maker, min_psnr, expect_lossless):
    sub = maker()
    ref_sha = hashlib.sha256(sub.tobytes()).hexdigest()
    blob, info = mp6.encode_frames(sub, 30, 1, mode=mode_name, quality=55.0)
    assert info["mode"] == mode_name

    with tempfile.TemporaryDirectory(prefix="mp6_test_") as td:
        mp6_path = os.path.join(td, "sample.mp6")
        with open(mp6_path, "wb") as f:
            f.write(blob)
        assert os.stat(mp6_path).st_size == len(blob)

        # Fresh subprocess CLI info probe
        out_info = subprocess.check_output(
            [sys.executable, os.path.join(REPO_DIR, "mp6.py"), "info", mp6_path]
        ).decode("utf-8")
        parsed = json.loads(out_info)
        assert parsed["mode"] == mode_name
        assert parsed["total_bytes"] == os.stat(mp6_path).st_size

        # Fresh cold subprocess decode + SHA-256 verification
        code = (
            "import hashlib, json, sys; sys.path.insert(0, sys.argv[1]); import mp6; "
            "b = open(sys.argv[2], 'rb').read(); d, m = mp6.decode_bytes(b); "
            "print(json.dumps({'sha': hashlib.sha256(d.tobytes()).hexdigest(), 'shape': list(d.shape), 'area': bool(m['flags']['area_conserved'])}))"
        )
        cold = json.loads(subprocess.check_output([sys.executable, "-c", code, REPO_DIR, mp6_path]).decode("utf-8"))
        assert tuple(cold["shape"]) == sub.shape

        # Determinism check
        dec1, meta1 = mp6.decode_bytes(blob)
        dec2, _ = mp6.decode_bytes(blob)
        assert np.array_equal(dec1, dec2)
        assert hashlib.sha256(dec1.tobytes()).hexdigest() == cold["sha"]

        psnr = mp6.compute_psnr(sub, dec1)
        assert psnr >= min_psnr, f"{mode_name} PSNR {psnr:.2f} < {min_psnr}"

        if expect_lossless:
            assert np.array_equal(sub, dec1), "Screen track must be bit-exact lossless"
            assert cold["sha"] == ref_sha
            assert cold["area"] is True
            assert meta1["flags"]["area_conserved"] is True
            assert meta1["flags"]["fluid_soak"] is True

        # Selective water_mask hydration wire savings
        if mode_name in ("soaking_tessera", "soaking_world_sponge"):
            dec_s, meta_s = mp6.decode_bytes(blob, water_mask=mp6.WATER_LAYER_STRUCTURE)
            assert dec_s.shape == sub.shape
            assert meta_s["wire_stats"]["hydrated_wire_bytes"] < meta1["wire_stats"]["hydrated_wire_bytes"]
            assert meta_s["wire_stats"]["skipped_wire_bytes"] > 0
            assert meta_s["wire_stats"]["wire_reduction_x"] > 1.2


@pytest.mark.parametrize("mode_name,maker", [
    ("soaking_tessera", _make_screen_clip),
    ("soaking_world_sponge", _make_static_cam_clip),
    ("block_dct", _make_handheld_clip),
])
def test_decode_stream_exact_parity(mode_name, maker):
    """Verify O(1) frame-by-frame decode_stream() matches decode_bytes() bit-for-bit."""
    sub = maker()
    blob, _ = mp6.encode_frames(sub, 30, 1, mode=mode_name, quality=55.0)
    batch_frames, _ = mp6.decode_bytes(blob)

    streamed_list = []
    for frame in mp6.decode_stream(blob):
        assert frame.shape == (sub.shape[1], sub.shape[2], 3)
        assert frame.dtype == np.uint8
        streamed_list.append(frame)
    streamed = np.stack(streamed_list, axis=0)
    assert np.array_equal(batch_frames, streamed), f"decode_stream mismatch on {mode_name}"

    if mode_name == "soaking_tessera":
        assert np.array_equal(sub, streamed), "decode_stream must be bit-exact lossless on soaking_tessera"
        # Also verify Bit-0 selective water_mask parity
        batch_s, _ = mp6.decode_bytes(blob, water_mask=mp6.WATER_LAYER_STRUCTURE)
        stream_s = np.stack(list(mp6.decode_stream(blob, water_mask=mp6.WATER_LAYER_STRUCTURE)), axis=0)
        assert np.array_equal(batch_s, stream_s)


def test_zero_read_http_range_water_mask():
    """
    Prove that read_layers_from_stream() with water_mask=WATER_LAYER_STRUCTURE uses the
    byte-indexed Section Directory to fetch ONLY structure/metadata ranges over localhost HTTP
    Range requests, never transferring skipped pixel payloads over TCP.
    """
    import http.server
    import threading
    import urllib.request

    sub = _make_screen_clip(T=16, H=256, W=384)
    # Add realistic per-row color variety so pixel payload dominates over structure metadata
    rng = np.random.default_rng(99)
    patch = rng.integers(30, 220, size=(256, 320, 3), dtype=np.uint8)
    for t in range(16):
        sub[t, :, 64:] = np.roll(patch, -t * 3, axis=0)
    blob, _ = mp6.encode_frames(sub, 30, 1, mode="soaking_tessera", quality=55.0)

    server_stats = {"bytes_sent": 0, "requests": 0}

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            server_stats["requests"] += 1
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[6:].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(blob) - 1
                chunk = blob[start:end + 1]
                server_stats["bytes_sent"] += len(chunk)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                server_stats["bytes_sent"] += len(blob)
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        def log_message(self, fmt, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    class _HTTPRangeStream:
        def __init__(self, url: str):
            self.url = url
            self.pos = 0

        def seek(self, offset: int):
            self.pos = int(offset)

        def read(self, n: int) -> bytes:
            if n <= 0:
                return b""
            req = urllib.request.Request(
                self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = resp.read()
            self.pos += len(data)
            return data

    try:
        stream = _HTTPRangeStream(f"http://127.0.0.1:{port}/clip.mp6")
        meta, secs, wstats = mp6.read_layers_from_stream(stream, water_mask=mp6.WATER_LAYER_STRUCTURE)
        assert meta["mode"] == "soaking_tessera"
        # Verify exact match with in-memory unpack
        _, payload = mp6.unpack_mp6_v2(blob)
        ref_secs, _ = mp6.unpack_sections_layered(payload, water_mask=mp6.WATER_LAYER_STRUCTURE)
        assert len(secs) == len(ref_secs)
        for a, b in zip(secs, ref_secs):
            assert a == b
        # Pixel sections were skipped (None) and NEVER transferred over TCP
        assert any(s is None for s in secs)
        assert server_stats["bytes_sent"] == wstats["physical_bytes_read"]
        assert server_stats["bytes_sent"] < len(blob) * 0.5
        assert wstats["physical_reduction_x"] > 2.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_malformed_truncated_and_oversized_inputs():
    """Verify clean ValueError rejection (zero crashes/OOB) on malformed, truncated, and DoS inputs."""
    import struct
    import zlib

    # 1. Truncated & invalid headers
    with pytest.raises(ValueError):
        mp6.inspect_taste_header(b"MP6\x02" + b"\x00" * 10)
    with pytest.raises(ValueError):
        mp6.inspect_taste_header(b"BAD!" + b"\x00" * 60)

    def _make_hdr(mode_id, W, H, T, fps_den=1, payload_len=16):
        h0 = struct.pack(
            mp6.HEADER_FMT, mp6.MAGIC, 2, mode_id, 0, 0,
            W, H, T, 30, fps_den, 8, 0,
            payload_len, 0, 0, *(0.0,) * 8
        )
        hcrc = zlib.crc32(h0[:28] + h0[32:64]) & 0xFFFFFFFF
        return struct.pack(
            mp6.HEADER_FMT, mp6.MAGIC, 2, mode_id, 0, 0,
            W, H, T, 30, fps_den, 8, 0,
            payload_len, 0, hcrc, *(0.0,) * 8
        )

    # Invalid mode, zero dims, oversized dims, fps_den=0 -> all raise ValueError cleanly
    with pytest.raises(ValueError):
        mp6.inspect_taste_header(_make_hdr(99, 64, 64, 1))
    with pytest.raises(ValueError):
        mp6.inspect_taste_header(_make_hdr(mp6.MODE_SOAKING_TESSERA, 0, 64, 1))
    with pytest.raises(ValueError):
        mp6.inspect_taste_header(_make_hdr(mp6.MODE_SOAKING_TESSERA, 32000, 32000, 1))
    with pytest.raises(ValueError):
        mp6.inspect_taste_header(_make_hdr(mp6.MODE_SOAKING_TESSERA, 64, 64, 1, fps_den=0))

    # 2. Truncated / OOB mode-3 section directory
    with pytest.raises(ValueError):
        mp6.unpack_sections_layered(struct.pack("<BH", 3, 5) + b"\x00" * 10)
    bad_dir = struct.pack("<BH", 3, 1) + struct.pack("<BBII", 1, 0, 9999, 100)
    with pytest.raises(ValueError):
        mp6.unpack_sections_layered(bad_dir)

    # 3. Hostile / fuzzed C rANS buffers (exercises mp6_rans_decode under ASan/UBSan)
    with pytest.raises(ValueError):
        mp6.rans_decompress(b"\x01\x02")
    with pytest.raises(ValueError):
        mp6.rans_decompress(struct.pack("<IH", 0xFFFFFFFF, 1) + b"\x00" * 16)
    # Duplicate symbol entries summing to 4096 -> must be rejected cleanly
    dup_sym = struct.pack("<IH", 16, 2) + struct.pack("<BH", 0, 2048) + struct.pack("<BH", 0, 2048) + b"\x00" * 8
    with pytest.raises(ValueError):
        mp6.rans_decompress(dup_sym)
    # active > 256 -> rejected cleanly
    too_many = struct.pack("<IH", 16, 300) + b"\x00" * 1024
    with pytest.raises(ValueError):
        mp6.rans_decompress(too_many)
    # Wrong sum_f -> rejected cleanly
    bad_sum = struct.pack("<IH", 16, 1) + struct.pack("<BH", 7, 1234) + b"\x00" * 8
    with pytest.raises(ValueError):
        mp6.rans_decompress(bad_sum)


def test_psnr_inf_and_gaussian_ssim():
    """Verify bit-exact PSNR returns float('inf') (never 99.0 sentinel) and 11x11 Gaussian SSIM == 1.0."""
    import math
    sub = _make_screen_clip(T=4, H=64, W=96)
    p = mp6.compute_psnr(sub, sub)
    assert math.isinf(p) and p > 0
    s = mp6.compute_ssim(sub, sub)
    assert s == pytest.approx(1.0, abs=1e-6)
    # Slightly perturbed frame -> finite PSNR and SSIM < 1.0
    noisy = sub.copy()
    noisy[:, ::4, ::4, :] ^= 8
    p2 = mp6.compute_psnr(sub, noisy)
    s2 = mp6.compute_ssim(sub, noisy)
    assert math.isfinite(p2) and 10.0 < p2 < 60.0
    assert 0.5 < s2 < 1.0
