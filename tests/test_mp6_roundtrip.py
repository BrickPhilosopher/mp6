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
    """Deterministic moving-camera textured scene (routes to neural track)."""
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
    ("neural", _make_handheld_clip, 24.0, False),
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
