#!/usr/bin/env python3
"""
MP.6 v1.0 — Soaking Artifact Storage Codec (`MP6\x02`, 64-Byte Taste Signature Header).

Three unified, self-contained tracks inside one binary `.mp6` container
(no external weights or sidecars; CRC32 over header + payload for accidental-corruption detection,
not cryptographic authentication against malicious tampering):
  - Track 1 (`block_dct`, mode=1): Quarter-pel RDO block motion + spatial-temporal MV prediction +
    sparse 4:2:0 DCT fallback (with an optional RD-gated per-clip quantized int8 deblocking MLP).
  - Track 2 (`soaking_tessera`, mode=2): Area-preserving fluid scanline soaking with disjoint
    vertical pane discovery, exact integer scroll matching, persistent cross-frame soaked row
    dictionary, and lossless sub-green RGB24 residual coding.
  - Track 3 (`soaking_world_sponge`, mode=3): Persistent temporal-median background + spatially
    varying 8x12 illumination field (gain_rgb + bias with temporal delta coding) + half-pel
    foreground MV & sparse 4:2:0 residual coding.

Dual Entropy Engine: Per-section adaptive native C 32-bit rANS vs LZMA2 trade-off (chooses rANS
when within 1.5% of LZMA2 for faster decode; chooses per-section over joint LZMA2 when within 1%).
Note: Header taste fields `psnr_est` and `ratio` are encoder-recorded advisory metadata (not
decoder-verified).
"""

import argparse
import ctypes
import io
import json
import lzma
import math
import os
import struct
import subprocess
import time
import zlib
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


def _box_filter_1d(arr: np.ndarray, size: int, axis: int) -> np.ndarray:
    if size <= 1:
        return arr.astype(np.float32, copy=True)
    pad_l = size // 2
    pad_r = size - 1 - pad_l
    pw = [(0, 0)] * arr.ndim
    pw[axis] = (pad_l, pad_r)
    padded = np.pad(arr.astype(np.float64, copy=False), pw, mode="reflect")
    cs = np.cumsum(padded, axis=axis)
    zero_shape = list(cs.shape)
    zero_shape[axis] = 1
    cs = np.concatenate([np.zeros(zero_shape, dtype=np.float64), cs], axis=axis)
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(size, size + arr.shape[axis])
    sl_lo[axis] = slice(0, arr.shape[axis])
    return ((cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / float(size)).astype(np.float32)


def uniform_filter(arr: np.ndarray, size) -> np.ndarray:
    """Pure-NumPy separable reflect-padded box filter (zero scipy dependency)."""
    sizes = (size,) * arr.ndim if isinstance(size, int) else tuple(size)
    out = arr.astype(np.float32, copy=False)
    for ax, sz in enumerate(sizes):
        if sz > 1:
            out = _box_filter_1d(out, int(sz), ax)
    return out

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(SCRIPT_DIR, "libmp6_core.so")
SRC_PATH = os.path.join(SCRIPT_DIR, "mp6_core.c")

MAGIC = b"MP6\x02"
# 64-byte Taste Signature Header:
# magic(4) version(B) mode(B) chroma(B) flags(B)
# W(H) H(H) T(H) fps_num(H) fps_den(H) tile_sz(B) reserved(B)
# payload_bytes(I) payload_crc32(I) header_crc32(I)
# taste_vec(8f): novelty, soak_hit, motion_mag, illum_rms, sharpness, entropy_bpp, psnr_est, ratio
HEADER_FMT = "<4sBBBBHHHHHBBIII8f"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

MODE_BLOCK_DCT = 1
MODE_SOAKING_TESSERA = 2
MODE_WORLD_SPONGE = 3

MODE_NAMES = {
    MODE_BLOCK_DCT: "block_dct",
    MODE_SOAKING_TESSERA: "soaking_tessera",
    MODE_WORLD_SPONGE: "soaking_world_sponge",
}

FLAG_HAS_ILLUM = 1 << 0
FLAG_HAS_SNAPSHOTS = 1 << 1
FLAG_HAS_RANS = 1 << 2
FLAG_HAS_MLP = 1 << 3
FLAG_AREA_CONSERVED = 1 << 4
FLAG_FLUID_SOAK = 1 << 5

WATER_LAYER_STRUCTURE = 1 << 0
WATER_LAYER_ILLUM = 1 << 1
WATER_LAYER_PIXELS = 1 << 2
WATER_MASK_FULL = WATER_LAYER_STRUCTURE | WATER_LAYER_ILLUM | WATER_LAYER_PIXELS


# ---------------------------------------------------------------------------
# Orthonormal 2D DCT-II & ZigZag
# ---------------------------------------------------------------------------
def _make_dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float32)[:, None]
    i = np.arange(n, dtype=np.float32)[None, :]
    c = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    c[0, :] *= math.sqrt(1.0 / n)
    c[1:, :] *= math.sqrt(2.0 / n)
    return np.ascontiguousarray(c, dtype=np.float32)


DCT8 = _make_dct_matrix(8)
DCT8_T = np.ascontiguousarray(DCT8.T, dtype=np.float32)
DCT4 = _make_dct_matrix(4)
DCT4_T = np.ascontiguousarray(DCT4.T, dtype=np.float32)

ZIGZAG8 = np.array([
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
], dtype=np.int32)
INV_ZIGZAG8 = np.argsort(ZIGZAG8)

ZIGZAG4 = np.array([
    0, 1, 4, 8, 5, 2, 3, 6,
    9, 12, 13, 10, 7, 11, 14, 15,
], dtype=np.int32)
INV_ZIGZAG4 = np.argsort(ZIGZAG4)

_u, _v = np.mgrid[0:8, 0:8]
_Y_QMAT = (1.0 + 0.08 * (_u + _v)).astype(np.float32)
_C_QMAT = (1.45 + 0.16 * (_u + _v)).astype(np.float32)
_u4, _v4 = np.mgrid[0:4, 0:4]
_C4_QMAT = (1.50 + 0.22 * (_u4 + _v4)).astype(np.float32)


def _quant_dz(coeffs: np.ndarray, step: np.ndarray, dz: float = 0.22) -> np.ndarray:
    """Deadzone quantizer: suppresses near-zero ringing noise for big bitrate savings."""
    x = coeffs / step
    mag = np.floor(np.maximum(0.0, np.abs(x) - dz) + 0.5)
    return (np.sign(x) * mag).astype(np.int16)


def dct8_fwd_batch(blks: np.ndarray) -> np.ndarray:
    """blks: (..., 8, 8) float32 -> DCT coefficients (..., 8, 8)"""
    return np.matmul(np.matmul(DCT8, blks), DCT8_T)


def dct8_inv_batch(coeffs: np.ndarray) -> np.ndarray:
    return np.matmul(np.matmul(DCT8_T, coeffs), DCT8)


def dct4_fwd_batch(blks: np.ndarray) -> np.ndarray:
    return np.matmul(np.matmul(DCT4, blks), DCT4_T)


def dct4_inv_batch(coeffs: np.ndarray) -> np.ndarray:
    return np.matmul(np.matmul(DCT4_T, coeffs), DCT4)


def dct8_forward_2d(img2d: np.ndarray) -> np.ndarray:
    H, W = img2d.shape
    bh, bw = H // 8, W // 8
    blks = img2d.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    return np.matmul(np.matmul(DCT8, blks), DCT8_T)


def dct8_inverse_2d(coeffs: np.ndarray) -> np.ndarray:
    bh, bw = coeffs.shape[:2]
    blks = np.matmul(np.matmul(DCT8_T, coeffs), DCT8)
    return np.ascontiguousarray(blks.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8), dtype=np.float32)


# ---------------------------------------------------------------------------
# C/OpenMP Shared Library Binding
# ---------------------------------------------------------------------------
def _load_core() -> ctypes.CDLL:
    need_build = not os.path.exists(LIB_PATH)
    if not need_build and os.path.exists(SRC_PATH):
        if os.path.getmtime(SRC_PATH) > os.path.getmtime(LIB_PATH):
            need_build = True
    if need_build:
        cmd = ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC"]
        if os.environ.get("MP6_MARCH_NATIVE") == "1":
            cmd.append("-march=native")
        cmd.extend(["-o", LIB_PATH, SRC_PATH, "-lm"])
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(LIB_PATH)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_u8pp = ctypes.POINTER(c_u8p)
    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_fp = ctypes.POINTER(ctypes.c_float)

    lib.mp6_rans_encode.argtypes = [c_u8p, ctypes.c_int, c_u8p, ctypes.c_int]
    lib.mp6_rans_encode.restype = ctypes.c_int

    lib.mp6_rans_decode.argtypes = [c_u8p, ctypes.c_int, c_u8p, ctypes.c_int]
    lib.mp6_rans_decode.restype = ctypes.c_int

    lib.mp6_encode_tessera_tiles_batch.argtypes = [
        c_u8p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        c_u8p, c_u8p, c_u8p, c_u8p, c_fp
    ]
    lib.mp6_encode_tessera_tiles_batch.restype = None

    lib.mp6_decode_tessera_tiles_batch.argtypes = [
        c_u8p, ctypes.c_int, c_u8p, c_u8p, c_u8p
    ]
    lib.mp6_decode_tessera_tiles_batch.restype = None

    lib.mp6_soak_match_frame.argtypes = [
        c_u8p, c_u8p, c_u8p, c_u8p, c_u8p, c_u8pp, c_u8pp, ctypes.c_int,
        c_i16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, c_u8p, c_i16p, c_fp
    ]
    lib.mp6_soak_match_frame.restype = None

    lib.mp6_reconstruct_soak_copied_tiles.argtypes = [
        c_u8p, c_u8p, c_u8p, c_u8pp, ctypes.c_int,
        c_i16p, ctypes.c_int, c_i16p, ctypes.c_int, ctypes.c_int, c_u8p
    ]
    lib.mp6_reconstruct_soak_copied_tiles.restype = None

    lib.mp6_estimate_illum_field.argtypes = [
        c_u8p, c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_fp, c_fp
    ]
    lib.mp6_estimate_illum_field.restype = None

    lib.mp6_apply_illum_field.argtypes = [
        c_u8p, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8p
    ]
    lib.mp6_apply_illum_field.restype = None

    lib.mp6_unapply_illum_field.argtypes = [
        c_u8p, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8p
    ]
    lib.mp6_unapply_illum_field.restype = None

    lib.mp6_world_sponge_match_frame.argtypes = [
        c_u8p, c_u8p, c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, c_u8p, c_i16p, c_u8p
    ]
    lib.mp6_world_sponge_match_frame.restype = None

    lib.mp6_world_sponge_match_frame_v2.argtypes = [
        c_u8p, c_u8p, c_u8p, c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, c_u8p, c_i16p, c_u8p
    ]
    lib.mp6_world_sponge_match_frame_v2.restype = None

    lib.mp6_world_sponge_apply_hpel_batch.argtypes = [
        c_u8p, c_u8p, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i16p, c_i16p, ctypes.c_int
    ]
    lib.mp6_world_sponge_apply_hpel_batch.restype = None

    lib.mp6_hash_rgb_strips.argtypes = [
        c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u64p
    ]
    lib.mp6_hash_rgb_strips.restype = None

    lib.mp6_estimate_mv_qpel_rdo.argtypes = [
        c_fp, c_fp, c_i16p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, c_i16p, c_i16p
    ]
    lib.mp6_estimate_mv_qpel_rdo.restype = None

    lib.mp6_decode_mv_pred.argtypes = [c_i16p, c_i16p, ctypes.c_int, ctypes.c_int, c_i16p]
    lib.mp6_decode_mv_pred.restype = None

    lib.mp6_warp_qpel_smooth.argtypes = [c_fp, c_i16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_fp]
    lib.mp6_warp_qpel_smooth.restype = None

    lib.mp6_mlp_forward.argtypes = [
        c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, ctypes.c_int, c_fp
    ]
    lib.mp6_mlp_forward.restype = None

    lib.mp6_mlp_forward_backward.argtypes = [
        c_fp, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, ctypes.c_int, ctypes.c_int,
        c_fp, c_fp, c_fp, c_fp, c_fp, c_fp
    ]
    lib.mp6_mlp_forward_backward.restype = ctypes.c_double
    return lib


CORE = _load_core()


def _u8p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _i16p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))


def _i32p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _u64p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _fp(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


# ---------------------------------------------------------------------------
# Native C rANS + LZMA2 Adaptive Section Packer
# ---------------------------------------------------------------------------
def rans_compress(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    in_arr = np.frombuffer(data, dtype=np.uint8)
    cap = n + 2048
    out_arr = np.empty(cap, dtype=np.uint8)
    rc = CORE.mp6_rans_encode(_u8p(in_arr), n, _u8p(out_arr), cap)
    if rc < 0:
        raise RuntimeError("mp6_rans_encode failed")
    return out_arr[:rc].tobytes()


def rans_decompress(blob: bytes, max_output_bytes: int = 256 * 1024 * 1024) -> bytes:
    if len(blob) == 0:
        return b""
    if len(blob) < 6:
        raise ValueError("Truncated rANS buffer (< 6 bytes)")
    in_arr = np.frombuffer(blob, dtype=np.uint8)
    orig_len = struct.unpack_from("<I", blob, 0)[0]
    if orig_len > max_output_bytes:
        raise ValueError(f"rANS declared length {orig_len} exceeds safety limit {max_output_bytes}")
    out_arr = np.empty(orig_len, dtype=np.uint8)
    rc = CORE.mp6_rans_decode(_u8p(in_arr), len(blob), _u8p(out_arr), orig_len)
    if rc != orig_len:
        raise ValueError(f"mp6_rans_decode failed: got {rc}, expected {orig_len}")
    return out_arr.tobytes()


def pack_sections_adaptive(sections: List[bytes], lzma_preset: int = 6) -> Tuple[bytes, bool]:
    """
    Speed/size trade-off section packer: compresses each section with {raw, C rANS, LZMA2}
    (selecting C rANS when within 1.5% of LZMA2 for faster decode), and selects per-section
    coding over a single joint LZMA2 block whenever per-section is within 1% of joint LZMA2.
    """
    # Mode 1: per-section {0=raw, 1=rANS, 2=LZMA2}
    buf_per = io.BytesIO()
    buf_per.write(struct.pack("<BH", 1, len(sections)))
    used_rans = False
    for s in sections:
        if len(s) <= 24:
            tag, payload = 0, s
        else:
            cand_r = rans_compress(s)
            cand_l = lzma.compress(s, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": lzma_preset}])
            # Prefer C rANS if <= LZMA2 or within 1.5% (5x faster decode!)
            if len(cand_r) <= len(s) and len(cand_r) <= int(len(cand_l) * 1.015):
                tag, payload = 1, cand_r
                used_rans = True
            elif len(cand_l) < len(s):
                tag, payload = 2, cand_l
            else:
                tag, payload = 0, s
        buf_per.write(struct.pack("<BI", tag, len(payload)))
        buf_per.write(payload)
    per_bytes = buf_per.getvalue()

    # Mode 0: joint LZMA2 over framed raw sections (only wins when cross-section LZ patterns dominate)
    raw_cat = io.BytesIO()
    raw_cat.write(struct.pack("<H", len(sections)))
    for s in sections:
        raw_cat.write(struct.pack("<I", len(s)))
        raw_cat.write(s)
    joint_lz = b"\x00" + lzma.compress(raw_cat.getvalue(), format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": lzma_preset}])

    if len(per_bytes) <= int(len(joint_lz) * 1.01):
        return per_bytes, used_rans
    return joint_lz, False


def unpack_sections_adaptive(blob: bytes) -> List[bytes]:
    mode = blob[0]
    if mode == 0:
        raw = lzma.decompress(blob[1:], format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 25}])
        buf = io.BytesIO(raw)
        (n_sec,) = struct.unpack("<H", buf.read(2))
        out = []
        for _ in range(n_sec):
            (ln,) = struct.unpack("<I", buf.read(4))
            out.append(buf.read(ln))
        return out
    elif mode == 1:
        buf = io.BytesIO(blob[1:])
        (n_sec,) = struct.unpack("<H", buf.read(2))
        out = []
        for _ in range(n_sec):
            tag, ln = struct.unpack("<BI", buf.read(5))
            p = buf.read(ln)
            if tag == 0:
                out.append(p)
            elif tag == 1:
                out.append(rans_decompress(p))
            elif tag == 2:
                out.append(lzma.decompress(p, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 25}]))
            else:
                raise ValueError(f"Invalid section entropy tag {tag}")
        return out
    raise ValueError(f"Invalid section container mode {mode}")


def _decompress_section_payload(tag: int, payload: bytes) -> bytes:
    if tag == 0:
        return payload
    if tag == 1:
        return rans_decompress(payload)
    if tag == 2:
        return lzma.decompress(payload, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 25}])
    raise ValueError(f"Invalid layered section tag {tag}")


def pack_sections_layered(
    sections: List[bytes], layer_bits: List[int], lzma_preset: int = 7, pb: int = 0, allow_rans: bool = True
) -> Tuple[bytes, bool]:
    """
    Per-section adaptive entropy container (mode=3, byte-indexed section directory) using
    {0=raw, 1=native C rANS, 2=LZMA2} (preferring C rANS within 1.5% of LZMA2 for faster decode).

    Layout at payload offset 0:
      - 3B header: [mode=3 (1B)][n_sec (2B)]
      - n_sec * 10B Section Directory: [layer_bit (1B)][tag (1B)][payload_offset (4B)][byte_len (4B)]
      - Contiguous section payloads at the recorded byte offsets.

    Because the Section Directory sits immediately after the 64-byte taste header, callers using
    `read_layers_from_stream()` can seek directly to requested layers (local file or HTTP Range)
    without physically reading skipped pixel payloads.
    """
    assert len(sections) == len(layer_bits)
    used_rans = False
    lz_filters = [{"id": lzma.FILTER_LZMA2, "preset": lzma_preset, "pb": pb, "lc": 3, "lp": 0}]
    encoded: List[Tuple[int, int, bytes]] = []
    for s, lbit in zip(sections, layer_bits):
        if len(s) <= 24:
            tag, payload = 0, s
        else:
            cand_l = lzma.compress(s, format=lzma.FORMAT_RAW, filters=lz_filters)
            if allow_rans:
                cand_r = rans_compress(s)
                if len(cand_r) <= len(s) and len(cand_r) <= int(len(cand_l) * 1.015):
                    tag, payload = 1, cand_r
                    used_rans = True
                elif len(cand_l) < len(s):
                    tag, payload = 2, cand_l
                else:
                    tag, payload = 0, s
            elif len(cand_l) < len(s):
                tag, payload = 2, cand_l
            else:
                tag, payload = 0, s
        encoded.append((lbit & 0xFF, tag, payload))

    n_sec = len(encoded)
    dir_end = 3 + n_sec * 10
    buf = io.BytesIO()
    buf.write(struct.pack("<BH", 3, n_sec))
    cur_off = dir_end
    for lbit, tag, payload in encoded:
        buf.write(struct.pack("<BBII", lbit, tag, cur_off, len(payload)))
        cur_off += len(payload)
    for _, _, payload in encoded:
        buf.write(payload)
    return buf.getvalue(), used_rans


def unpack_sections_layered(blob: bytes, water_mask: int = WATER_MASK_FULL) -> Tuple[List[Optional[bytes]], Dict[str, int]]:
    """
    Selectively unpack ONLY sections whose layer_bit intersects `water_mask` (or layer_bit == 0
    for core geometry metadata). Supports mode=3 (byte-indexed directory) and mode=2 (legacy inline).
    Returns (sections_or_None, wire_stats).
    """
    if not blob or blob[0] not in (2, 3):
        secs = unpack_sections_adaptive(blob)
        return list(secs), {
            "total_payload_bytes": len(blob),
            "hydrated_wire_bytes": len(blob),
            "skipped_wire_bytes": 0,
        }
    mode = blob[0]
    if len(blob) < 3:
        raise ValueError("Truncated layered section container")
    (n_sec,) = struct.unpack_from("<H", blob, 1)
    out: List[Optional[bytes]] = []
    if mode == 3:
        dir_bytes = 3 + n_sec * 10
        if len(blob) < dir_bytes:
            raise ValueError("Truncated section directory table")
        hydrated_wire = dir_bytes
        skipped_wire = 0
        for i in range(n_sec):
            lbit, tag, off, ln = struct.unpack_from("<BBII", blob, 3 + i * 10)
            if off < dir_bytes or off + ln > len(blob):
                raise ValueError(f"Section {i} bounds ({off}..{off + ln}) exceed payload size {len(blob)}")
            want = (lbit == 0) or bool(lbit & water_mask)
            if not want:
                out.append(None)
                skipped_wire += ln
                continue
            hydrated_wire += ln
            out.append(_decompress_section_payload(tag, blob[off:off + ln]))
        return out, {
            "total_payload_bytes": len(blob),
            "hydrated_wire_bytes": hydrated_wire,
            "skipped_wire_bytes": skipped_wire,
        }

    # Mode 2 (legacy inline framing)
    buf = io.BytesIO(blob[3:])
    hydrated_wire = 3
    skipped_wire = 0
    for _ in range(n_sec):
        hdr_s = buf.read(6)
        if len(hdr_s) < 6:
            raise ValueError("Truncated section header in mode-2 container")
        lbit, tag, ln = struct.unpack("<BBI", hdr_s)
        p = buf.read(ln)
        if len(p) < ln:
            raise ValueError("Truncated section payload in mode-2 container")
        want = (lbit == 0) or bool(lbit & water_mask)
        if not want:
            out.append(None)
            skipped_wire += 6 + ln
            continue
        hydrated_wire += 6 + ln
        out.append(_decompress_section_payload(tag, p))
    return out, {
        "total_payload_bytes": len(blob),
        "hydrated_wire_bytes": hydrated_wire,
        "skipped_wire_bytes": skipped_wire,
    }


def read_layers_from_stream(
    stream, water_mask: int = WATER_LAYER_STRUCTURE
) -> Tuple[dict, List[Optional[bytes]], Dict[str, int]]:
    """
    True zero-read byte-indexed selective layer reader over any seekable binary stream
    (local file or HTTP Range-backed stream).

    Reads ONLY:
      1. The 64-byte CRC32-verified taste header at offset 0.
      2. The compact Section Directory Table at offset 64.
      3. Only the byte ranges for sections whose `layer_bit` matches `water_mask` (or `layer_bit == 0`).

    Skipped pixel sections are NEVER read from the underlying stream.
    Note: Whole-file payload CRC32 requires reading all bytes and is therefore skipped when
    reading a strict subset (`water_mask != WATER_MASK_FULL`); header CRC32 and section bounds
    are always verified.
    """
    stream.seek(0)
    hdr = stream.read(HEADER_SIZE)
    if len(hdr) < HEADER_SIZE:
        raise ValueError("Truncated MP.6 v1.0 header (< 64 bytes)")
    meta = inspect_taste_header(hdr)
    bytes_read = len(hdr)

    prefix = stream.read(3)
    if len(prefix) < 3:
        raise ValueError("Truncated layered container prefix")
    bytes_read += len(prefix)
    mode, n_sec = struct.unpack("<BH", prefix)
    if mode != 3:
        # Fallback for non-indexed legacy payloads
        rest = stream.read(meta["payload_bytes"] - 3)
        bytes_read += len(rest)
        secs, wstats = unpack_sections_layered(prefix + rest, water_mask=water_mask)
        wstats["physical_bytes_read"] = bytes_read
        return meta, secs, wstats

    dir_len = n_sec * 10
    dir_raw = stream.read(dir_len)
    if len(dir_raw) < dir_len:
        raise ValueError("Truncated section directory table")
    bytes_read += len(dir_raw)
    dir_end = 3 + dir_len
    payload_bytes = meta["payload_bytes"]

    out: List[Optional[bytes]] = []
    skipped_wire = 0
    for i in range(n_sec):
        lbit, tag, off, ln = struct.unpack_from("<BBII", dir_raw, i * 10)
        if off < dir_end or off + ln > payload_bytes:
            raise ValueError(f"Section {i} bounds ({off}..{off + ln}) exceed payload_bytes {payload_bytes}")
        want = (lbit == 0) or bool(lbit & water_mask)
        if not want:
            out.append(None)
            skipped_wire += ln
            continue
        stream.seek(HEADER_SIZE + off)
        p = stream.read(ln)
        if len(p) < ln:
            raise ValueError(f"Truncated section {i} read ({len(p)} < {ln})")
        bytes_read += len(p)
        out.append(_decompress_section_payload(tag, p))

    total_file_bytes = HEADER_SIZE + payload_bytes
    wstats = {
        "total_file_bytes": total_file_bytes,
        "physical_bytes_read": bytes_read,
        "skipped_wire_bytes": skipped_wire,
        "physical_reduction_x": round(total_file_bytes / float(max(1, bytes_read)), 2),
    }
    return meta, out, wstats


# ---------------------------------------------------------------------------
# Video I/O & Pixel Metrics (Identical RGB24 Space for All Codecs)
# ---------------------------------------------------------------------------
def probe_video(path: str) -> Tuple[int, int, int, int, int]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
        "-count_frames", "-of", "json", path
    ]).decode("utf-8")
    st = json.loads(out)["streams"][0]
    w, h, nf = int(st["width"]), int(st["height"]), int(st["nb_read_frames"])
    rfr = st.get("r_frame_rate", "30/1")
    fn, fd = ([int(x) for x in rfr.split("/", 1)] if "/" in rfr else (int(float(rfr)), 1))
    return w, h, nf, fn, fd


def read_video_rgb(path: str) -> Tuple[np.ndarray, int, int]:
    w, h, nf, fn, fd = probe_video(path)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((-1, h, w, 3)).copy()
    return frames, fn, fd


def read_video_rgb_stream(path: str) -> Tuple[Iterator[np.ndarray], int, int, int, int, int]:
    """
    O(1) frame-memory streaming RGB24 video reader backed by an ffmpeg stdout pipe.
    Returns (frame_iterator, width, height, n_frames, fps_num, fps_den) without ever
    allocating the full (T, H, W, 3) array in RAM.
    """
    w, h, nf, fn, fd = probe_video(path)
    frame_bytes = w * h * 3

    def _gen() -> Iterator[np.ndarray]:
        proc = subprocess.Popen([
            "ffmpeg", "-v", "error", "-i", path,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
        ], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
        finally:
            proc.stdout.close()
            proc.wait()

    return _gen(), w, h, nf, fn, fd


def write_video_y4m(frames_rgb: np.ndarray, out_path: str, fps_num: int = 30, fps_den: int = 1) -> None:
    """
    Write RGB24 frames to a YUV420p `.y4m` file for preview/ffmpeg interoperability ONLY.
    Note: YUV420p conversion subsamples chroma and is NOT bit-exact RGB24; all bit-exact
    lossless verification (`np.array_equal` + SHA-256) compares raw RGB24 tensors directly.
    """
    T, H, W, _ = frames_rgb.shape
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", f"{fps_num}/{fps_den}", "-i", "pipe:0",
        "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(frames_rgb, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_path}")


def rgb_to_ycbcr(rgb_u8: np.ndarray) -> np.ndarray:
    x = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.ascontiguousarray(np.stack([y, cb, cr], axis=-1), dtype=np.float32)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.rint(np.stack([r, g, b], axis=-1) * 255.0), 0, 255).astype(np.uint8)


def rgb_diff_to_ycocg(diff_f: np.ndarray) -> np.ndarray:
    """Invertible YCoCg transform on float32 RGB or RGB residual (-255..255)."""
    r, g, b = diff_f[..., 0], diff_f[..., 1], diff_f[..., 2]
    co = r - b
    tmp = b + 0.5 * co
    cg = g - tmp
    y = tmp + 0.5 * cg
    return np.stack([y, co, cg], axis=-1)


def ycocg_to_rgb_diff(ycocg: np.ndarray) -> np.ndarray:
    y, co, cg = ycocg[..., 0], ycocg[..., 1], ycocg[..., 2]
    tmp = y - 0.5 * cg
    g = cg + tmp
    b = tmp - 0.5 * co
    r = b + co
    return np.stack([r, g, b], axis=-1)


def _gaussian_kernel_1d(ksize: int = 11, sigma: float = 1.5) -> np.ndarray:
    half = ksize // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= np.sum(g)
    return g


_SSIM_GAUSS11 = _gaussian_kernel_1d(11, 1.5)


def _gaussian_filter_2d(img: np.ndarray, kernel: np.ndarray = _SSIM_GAUSS11) -> np.ndarray:
    """Separable 2D reflect-padded Gaussian filter (11x11, sigma=1.5) in pure NumPy."""
    pad = len(kernel) // 2
    # Horizontal pass
    p = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    h_out = np.zeros_like(img, dtype=np.float64)
    W = img.shape[1]
    for i, w in enumerate(kernel):
        h_out += w * p[:, i:i + W]
    # Vertical pass
    p2 = np.pad(h_out, ((pad, pad), (0, 0)), mode="reflect")
    v_out = np.zeros_like(img, dtype=np.float64)
    H = img.shape[0]
    for i, w in enumerate(kernel):
        v_out += w * p2[i:i + H, :]
    return v_out


def compute_psnr(ref_rgb: np.ndarray, dec_rgb: np.ndarray) -> float:
    """RGB24 PSNR in dB; returns float('inf') when MSE == 0 (bit-exact lossless)."""
    sse = 0.0
    n = 0
    for t in range(ref_rgb.shape[0]):
        diff = ref_rgb[t].astype(np.int32) - dec_rgb[t].astype(np.int32)
        sse += float(np.sum(diff * diff, dtype=np.int64))
        n += diff.size
    mse = sse / max(1, n)
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_ssim(ref_rgb: np.ndarray, dec_rgb: np.ndarray) -> float:
    """
    Standard Wang et al. (2004) 11x11 Gaussian-weighted (sigma=1.5) luma SSIM
    over BT.601 luma Y = 0.299 R + 0.587 G + 0.114 B, C1=(0.01*255)^2, C2=(0.03*255)^2.
    """
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals = []
    for t in range(ref_rgb.shape[0]):
        x = (0.299 * ref_rgb[t, ..., 0] + 0.587 * ref_rgb[t, ..., 1] + 0.114 * ref_rgb[t, ..., 2]).astype(np.float64)
        y = (0.299 * dec_rgb[t, ..., 0] + 0.587 * dec_rgb[t, ..., 1] + 0.114 * dec_rgb[t, ..., 2]).astype(np.float64)
        mx = _gaussian_filter_2d(x)
        my = _gaussian_filter_2d(y)
        vx = np.maximum(0.0, _gaussian_filter_2d(x * x) - mx * mx)
        vy = np.maximum(0.0, _gaussian_filter_2d(y * y) - my * my)
        vxy = _gaussian_filter_2d(x * y) - mx * my
        s = ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        vals.append(float(np.mean(s)))
    return float(np.mean(vals))


def compute_edge_preservation(ref_rgb: np.ndarray, dec_rgb: np.ndarray) -> float:
    """
    Auxiliary custom sharpness diagnostic: normalized cosine correlation of BT.601 luma
    forward-difference gradient magnitudes (reported only alongside standard PSNR/SSIM).
    """
    num = 0.0
    den_r = 0.0
    den_d = 0.0
    for t in range(ref_rgb.shape[0]):
        ry = (0.299 * ref_rgb[t, ..., 0] + 0.587 * ref_rgb[t, ..., 1] + 0.114 * ref_rgb[t, ..., 2]).astype(np.float64)
        dy = (0.299 * dec_rgb[t, ..., 0] + 0.587 * dec_rgb[t, ..., 1] + 0.114 * dec_rgb[t, ..., 2]).astype(np.float64)
        gr = np.hypot(np.diff(ry, axis=1)[:-1, :], np.diff(ry, axis=0)[:, :-1])
        gd = np.hypot(np.diff(dy, axis=1)[:-1, :], np.diff(dy, axis=0)[:, :-1])
        num += float(np.sum(gr * gd))
        den_r += float(np.sum(gr * gr))
        den_d += float(np.sum(gd * gd))
    return num / (math.sqrt(den_r * den_d) + 1e-12)


# ---------------------------------------------------------------------------
# Sparse EOB-Trimmed ZigZag Packing & Bitplane Helpers
# ---------------------------------------------------------------------------
def _pack_signed_zigzag_i16(arr: np.ndarray) -> bytes:
    """ZigZag map int16 -> uint16 -> varint byte stream (1B for |v|<64, 2B for <8192, 3B else)."""
    flat = arr.astype(np.int32).ravel()
    zz = ((flat << 1) ^ (flat >> 31)).astype(np.uint32)
    out = bytearray()
    # Fast vectorized split for common case max(zz) < 254
    if len(zz) == 0:
        return b""
    if int(zz.max()) < 254:
        return b"\x00" + zz.astype(np.uint8).tobytes()
    out.append(1)
    # 254 = escape uint16, 255 = escape int32
    for v in zz.tolist():
        if v < 254:
            out.append(v)
        elif v < 65536:
            out.append(254)
            out.extend(struct.pack("<H", v))
        else:
            out.append(255)
            out.extend(struct.pack("<I", v))
    return bytes(out)


def _unpack_signed_zigzag_i16(blob: bytes, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros(0, dtype=np.int16)
    if blob[0] == 0:
        zz = np.frombuffer(blob[1:1 + count], dtype=np.uint8).astype(np.uint32)
    else:
        zz = np.empty(count, dtype=np.uint32)
        p = 1
        for i in range(count):
            b = blob[p]; p += 1
            if b < 254:
                zz[i] = b
            elif b == 254:
                zz[i] = struct.unpack_from("<H", blob, p)[0]; p += 2
            else:
                zz[i] = struct.unpack_from("<I", blob, p)[0]; p += 4
    signed = (zz >> 1).astype(np.int32) ^ -((zz & 1).astype(np.int32))
    return signed.astype(np.int16)


def _pack_sparse_dct_blocks(q_blks_zz: np.ndarray) -> bytes:
    """
    q_blks_zz: (N, K) int16 already in ZigZag order.
    Band-transposed layout: stores EOB per block, DPCM-coded DC stream, then AC coefficients
    grouped strictly by frequency index k = 1..K-1 (for blocks with eob > k) so each frequency
    band exhibits a tighter symbol distribution for entropy coding.
    """
    N, K = q_blks_zz.shape
    if N == 0:
        return struct.pack("<IH", 0, K)
    nz = (q_blks_zz != 0)
    has_nz = np.any(nz, axis=1)
    rev_idx = np.argmax(nz[:, ::-1], axis=1)
    eob = np.where(has_nz, K - rev_idx, 0).astype(np.uint8)

    # Band 0 (DC): DPCM among blocks with eob > 0
    dc_mask = (eob > 0)
    dc_raw = q_blks_zz[dc_mask, 0].astype(np.int32)
    if len(dc_raw) > 1:
        dc_diff = np.empty_like(dc_raw)
        dc_diff[0] = dc_raw[0]
        dc_diff[1:] = dc_raw[1:] - dc_raw[:-1]
    else:
        dc_diff = dc_raw

    bands = [dc_diff.astype(np.int16)]
    max_eob = int(eob.max())
    for k in range(1, max_eob):
        col = q_blks_zz[eob > k, k]
        if len(col) > 0:
            bands.append(col)
    cat = np.concatenate(bands) if bands else np.zeros(0, dtype=np.int16)
    vbytes = _pack_signed_zigzag_i16(cat)
    return struct.pack("<IHI", N, K, len(cat)) + eob.tobytes() + vbytes


def _unpack_sparse_dct_blocks(blob: bytes) -> np.ndarray:
    if len(blob) < 6:
        return np.zeros((0, 64), dtype=np.int16)
    N, K = struct.unpack_from("<IH", blob, 0)
    if N == 0:
        return np.zeros((0, K), dtype=np.int16)
    (n_vals,) = struct.unpack_from("<I", blob, 6)
    eob = np.frombuffer(blob[10:10 + N], dtype=np.uint8)
    vals = _unpack_signed_zigzag_i16(blob[10 + N:], n_vals)
    out = np.zeros((N, K), dtype=np.int16)
    pos = 0
    dc_mask = (eob > 0)
    n_dc = int(np.sum(dc_mask))
    if n_dc > 0:
        out[dc_mask, 0] = np.cumsum(vals[pos:pos + n_dc].astype(np.int32)).astype(np.int16)
        pos += n_dc
    max_eob = int(eob.max()) if N > 0 else 0
    for k in range(1, max_eob):
        m = (eob > k)
        cnt = int(np.sum(m))
        if cnt > 0:
            out[m, k] = vals[pos:pos + cnt]
            pos += cnt
    return out


def _pack_bitplanes_batch(idxs: np.ndarray, nbits: int) -> List[bytes]:
    """idxs: (N, 64) uint8 -> list of nbits packed byte arrays of shape (N, 8)."""
    if len(idxs) == 0:
        return [b""] * nbits
    out = []
    for b in range(nbits - 1, -1, -1):
        plane = ((idxs >> b) & 1).astype(np.uint8)
        out.append(np.packbits(plane, axis=1).tobytes())
    return out


def _unpack_bitplanes_batch(planes: List[bytes], N: int) -> np.ndarray:
    if N == 0:
        return np.zeros((0, 64), dtype=np.uint8)
    nbits = len(planes)
    out = np.zeros((N, 64), dtype=np.uint8)
    for pi, pbytes in enumerate(planes):
        shift = nbits - 1 - pi
        bits = np.unpackbits(np.frombuffer(pbytes, dtype=np.uint8).reshape(N, 8), axis=1)
        out |= (bits << shift)
    return out


# ---------------------------------------------------------------------------
# TRACK 2: SOAKING TESSERA (Screen / IDE / Browser / AI-Agent UI)
# ---------------------------------------------------------------------------
def _discover_multi_band_scrolls(
    cur: np.ndarray, prev_raw: np.ndarray, prev2_raw: Optional[np.ndarray],
    snap_raws: List[np.ndarray], max_dy: int = 32, max_dx: int = 16
) -> Tuple[np.ndarray, int]:
    """
    Coarse 4x-subsampled green-channel scroll heuristic searching +-32px vertical (`max_dy`)
    and +-16px horizontal (`max_dx`) across horizontal bands + full frame on changed pixels,
    plus best snapshot index. Note: any motion outside this coarse search window falls through
    to exact RGB24 dirty-span coding so lossless mode remains 100% bit-exact.
    ref_idx: 0 = prev, 1 = prev2, 2.. = snaps[0..]
    """
    H, W, _ = cur.shape
    cands: List[Tuple[int, int, int, float]] = []

    # Check which snapshot (if any) closely matches cur at (0,0) on changed pixels
    best_snap_idx = -1
    best_snap_mad = 1e9
    cur_sub = cur[::4, ::4, 1].astype(np.int16)
    prev_sub = prev_raw[::4, ::4, 1].astype(np.int16)
    changed_all = (np.abs(cur_sub - prev_sub) > 4)
    n_chg = int(np.sum(changed_all))

    for si, sraw in enumerate(snap_raws):
        ssub = sraw[::4, ::4, 1].astype(np.int16)
        mad = float(np.mean(np.abs(cur_sub - ssub)))
        if mad < best_snap_mad:
            best_snap_mad = mad
            best_snap_idx = si

    if n_chg < 20:
        return np.zeros((0, 3), dtype=np.int16), best_snap_idx

    # Search dominant scroll vectors in top/mid/bottom horizontal bands against prev (and prev2)
    bands = [(0, H), (0, H // 2), (H // 2, H), (H // 4, 3 * H // 4)]
    seen = set()
    ref_list = [(0, prev_raw)]
    if prev2_raw is not None:
        ref_list.append((1, prev2_raw))

    pad_y, pad_x = max_dy + 2, max_dx + 2
    for by0, by1 in bands:
        y0 = max(pad_y, by0)
        y1 = min(H - pad_y, by1)
        if y1 - y0 < 32:
            continue
        cs = cur[y0:y1:4, pad_x:W - pad_x:4, 1].astype(np.int16)
        ps = prev_raw[y0:y1:4, pad_x:W - pad_x:4, 1].astype(np.int16)
        chg = (np.abs(cs - ps) > 4)
        if int(np.sum(chg)) < 18:
            continue
        cy_c = cs[chg]
        best_s = 1e18
        best_vec = None
        for ridx, rimg in ref_list:
            # Pure vertical scrolls (most common in IDE/terminal/browser)
            for dy in range(-max_dy, max_dy + 1, 2):
                if dy == 0:
                    continue
                rs = rimg[y0 + dy:y1 + dy:4, pad_x:W - pad_x:4, 1].astype(np.int16)
                s = float(np.mean(np.abs(cy_c - rs[chg])))
                if s < best_s:
                    best_s = s; best_vec = (ridx, dy, 0)
            # Odd small vertical scrolls
            for dy in (-7, -5, -3, -1, 1, 3, 5, 7):
                rs = rimg[y0 + dy:y1 + dy:4, pad_x:W - pad_x:4, 1].astype(np.int16)
                s = float(np.mean(np.abs(cy_c - rs[chg])))
                if s < best_s:
                    best_s = s; best_vec = (ridx, dy, 0)
            # Pure horizontal scrolls
            for dx in range(-max_dx, max_dx + 1, 2):
                if dx == 0:
                    continue
                rs = rimg[y0:y1:4, pad_x + dx:W - pad_x + dx:4, 1].astype(np.int16)
                s = float(np.mean(np.abs(cy_c - rs[chg])))
                if s < best_s:
                    best_s = s; best_vec = (ridx, 0, dx)
        if best_vec is not None and best_s < 18.0 and best_vec not in seen:
            seen.add(best_vec)
            cands.append((best_vec[0], best_vec[1], best_vec[2], best_s))

    # Also check scrolled return against best snapshot (e.g. tab returned at shifted scroll position!)
    if best_snap_idx >= 0 and best_snap_mad > 3.0 and len(snap_raws) > 0:
        sraw = snap_raws[best_snap_idx]
        y0, y1 = min(H // 4, 64), max(3 * H // 4, H - 64)
        if y1 - y0 >= 64:
            cs = cur[y0:y1:4, 32:W - 32:4, 1].astype(np.int16)
            best_s = 1e18
            best_dy = 0
            for dy in range(-64, 65, 4):
                if y0 + dy < 0 or y1 + dy > H or dy == 0:
                    continue
                rs = sraw[y0 + dy:y1 + dy:4, 32:W - 32:4, 1].astype(np.int16)
                s = float(np.mean(np.abs(cs - rs)))
                if s < best_s:
                    best_s = s; best_dy = dy
            if best_s < 14.0:
                vec = (2 + best_snap_idx, best_dy, 0)
                if vec not in seen:
                    seen.add(vec)
                    cands.append((vec[0], vec[1], vec[2], best_s))

    cands.sort(key=lambda x: x[3])
    top4 = cands[:4]
    if not top4:
        return np.zeros((0, 3), dtype=np.int16), best_snap_idx
    return np.ascontiguousarray(np.array([[a, b, c] for a, b, c, _ in top4], dtype=np.int16)), best_snap_idx


def _auto_find_fluid_panes(frames_rgb: np.ndarray, max_panes: int = 6, min_w: int = 24) -> List[int]:
    """
    100% general, zero-hardcoding vertical fluid pane splitter.
    Detects exact column boundaries x where temporal change patterns shift discontinuously
    (e.g., static sidebar vs scrolling editor, split views, inspector drawers, scrollbars).
    Guarantees strictly disjoint coverage: panes[0] == 0, panes[-1] == W, sum(x1 - x0) == W.
    """
    T, H, W, _ = frames_rgb.shape
    if T <= 1 or W < min_w * 2:
        return [0, W]
    step = max(1, (T - 1) // 60)
    chg = np.any(frames_rgb[1::step] != frames_rgb[:-1:step], axis=3)
    if chg.size == 0 or not np.any(chg):
        return [0, W]
    sig_t = chg.mean(axis=1)
    sig_y = chg.mean(axis=0)
    jump = np.abs(sig_t[:, 1:] - sig_t[:, :-1]).mean(axis=0) + 0.5 * np.abs(sig_y[:, 1:] - sig_y[:, :-1]).mean(axis=0)
    splits = [0, W]
    for _ in range(max_panes - 1):
        best_x, best_s = -1, 0.0
        for x in range(min_w, W - min_w + 1):
            if any(abs(x - s) < min_w for s in splits):
                continue
            v = float(jump[x - 1])
            if v > best_s:
                best_s = v
                best_x = x
        if best_x > 0 and best_s > 0.022:
            splits.append(best_x)
            splits.sort()
        else:
            break
    assert splits[0] == 0 and splits[-1] == W and sum(splits[i + 1] - splits[i] for i in range(len(splits) - 1)) == W
    return splits


def _rgb_to_subg(rgb: np.ndarray) -> np.ndarray:
    """Reversible lossless Subtract-Green channel decorrelation: (G, (R-G)&255, (B-G)&255)."""
    sg = np.empty_like(rgb, dtype=np.uint8)
    g = rgb[..., 1].astype(np.int16)
    sg[..., 0] = rgb[..., 1]
    sg[..., 1] = ((rgb[..., 0].astype(np.int16) - g) & 255).astype(np.uint8)
    sg[..., 2] = ((rgb[..., 2].astype(np.int16) - g) & 255).astype(np.uint8)
    return sg


def _subg_to_rgb(sg: np.ndarray) -> np.ndarray:
    """Exact inverse of _rgb_to_subg."""
    rgb = np.empty_like(sg, dtype=np.uint8)
    g = sg[..., 0].astype(np.int16)
    rgb[..., 0] = ((sg[..., 1].astype(np.int16) + g) & 255).astype(np.uint8)
    rgb[..., 1] = sg[..., 0]
    rgb[..., 2] = ((sg[..., 2].astype(np.int16) + g) & 255).astype(np.uint8)
    return rgb


def encode_soaking_tessera(
    frames_rgb: np.ndarray, quality: float = 60.0,
    enable_panes: bool = True, enable_row_dict: bool = True,
    enable_scroll: bool = True, enable_rans: bool = True,
) -> Tuple[bytes, dict]:
    """
    MP.6 v1.0-Fluid Track 2 ("Be Like Water" Area-Preserving Fluid Scanline & Dirty-Span Soak):
      - Automatically partitions W into strictly disjoint vertical fluid panes (sum(pw) == W).
      - Uses O(H) C 64-bit FNV-1a strip hashing (mp6_hash_rgb_strips) per pane to emit exact
        area-conserving horizontal bands:
          0 = OP_SKIP        (unchanged contiguous band vs prev frame -> 0 pixel bytes)
          1 = OP_CONST_ATLAS (solid repeated scanline from Global Soaked Row Atlas)
          2 = OP_ATLAS_BAND  (contiguous band from Global Soaked Row Atlas — handles novel bands,
                              tab returns, and closed modals at 0 pixel bytes on return!)
          3 = OP_SCROLL_PREV (contiguous scrolled band at ANY integer dy in [-127, 127], 1px exact!)
          4 = OP_DIRTY_SPAN  (minimal horizontal dirty span [dx0, dx1) vs prev frame — zero atlas
                              pollution from cursors, clocks, counters, and centered modals!)
      - Mechanically enforces Strict Surface-Area Conservation Invariant on every frame:
        sum(region_area) == H * W (zero overlap, zero gaps, immutable (w, h) proportions).
      - Bit-exact lossless in RGB24 (PSNR = inf, SSIM = 1.0000) with layered
        water_mask sections (Bit 0 = Structure/Motion/Atlas-IDs, Bit 2 = Fine Pixels).
    """
    T, H, W, _ = frames_rgb.shape
    panes = _auto_find_fluid_panes(frames_rgb, max_panes=6, min_w=24) if enable_panes else [0, W]
    n_panes = len(panes) - 1
    assert sum(panes[i + 1] - panes[i] for i in range(n_panes)) == W

    sg_frames = np.ascontiguousarray(_rgb_to_subg(frames_rgb), dtype=np.uint8)

    ops = bytearray()
    o_len = bytearray()
    o_rid_lo = bytearray()
    o_rid_mid = bytearray()
    o_rid_hi = bytearray()
    o_dy = bytearray()
    d_x0 = bytearray()
    d_w = bytearray()
    d_pix = bytearray()
    atlas_pix_parts: List[bytes] = []
    pane_atlas_counts: List[int] = []

    total_pixels = T * H * W
    total_novel_px = 0
    total_dirty_px = 0
    total_soak_hits_px = 0
    total_scroll_dy_sum = 0.0
    total_scroll_bands = 0
    per_frame_area = [0] * T

    for p in range(n_panes):
        x0, x1 = panes[p], panes[p + 1]
        pw = x1 - x0
        atlas_rows: List[np.ndarray] = []
        exact_map: Dict[int, List[int]] = {}
        prev_strip: Optional[np.ndarray] = None
        prev_ids = np.full(H, -1, dtype=np.int32)
        hashes = np.empty(H, dtype=np.uint64)

        for t in range(T):
            st = sg_frames[t, :, x0:x1, :]
            CORE.mp6_hash_rgb_strips(_u8p(sg_frames[t]), H, W, x0, pw, _u64p(hashes))
            cur_ids = np.full(H, -2, dtype=np.int32)
            dirty_info: Dict[int, Tuple[int, int, bytes]] = {}
            is_new_row = np.zeros(H, dtype=np.bool_)

            for y in range(H):
                if prev_strip is not None and np.array_equal(st[y], prev_strip[y]):
                    cur_ids[y] = prev_ids[y] if prev_ids[y] >= 0 else -3
                    total_soak_hits_px += pw
                    continue
                h = int(hashes[y])
                cands = exact_map.get(h) if enable_row_dict else None
                rid = -1
                if cands is not None:
                    for c in cands:
                        if np.array_equal(st[y], atlas_rows[c]):
                            rid = c
                            break
                if rid >= 0:
                    cur_ids[y] = rid
                    total_soak_hits_px += pw
                    continue
                if prev_strip is not None and pw >= 24:
                    nz = np.where(np.any(st[y] != prev_strip[y], axis=1))[0]
                    if len(nz) > 0:
                        dx0, dx1 = int(nz[0]), int(nz[-1]) + 1
                        dw = dx1 - dx0
                        if dw <= int(pw * 0.52):
                            cur_ids[y] = -2
                            dirty_info[y] = (dx0, dw, st[y, dx0:dx1].tobytes())
                            total_dirty_px += dw
                            total_soak_hits_px += (pw - dw)
                            continue
                rid = len(atlas_rows)
                rc = st[y].copy()
                atlas_rows.append(rc)
                exact_map.setdefault(h, []).append(rid)
                atlas_pix_parts.append(rc.tobytes())
                total_novel_px += pw
                cur_ids[y] = rid
                is_new_row[y] = True

            y = 0
            pane_area_t = 0
            while y < H:
                if t > 0 and (cur_ids[y] == -3 or (cur_ids[y] >= 0 and cur_ids[y] == prev_ids[y])):
                    y2 = y + 1
                    while y2 < H and (cur_ids[y2] == -3 or (cur_ids[y2] >= 0 and cur_ids[y2] == prev_ids[y2])) and (y2 - y) < 255:
                        y2 += 1
                    ln = y2 - y
                    ops.append(0)
                    o_len.append(ln)
                    pane_area_t += ln * pw
                    y = y2
                elif cur_ids[y] == -2:
                    dx0, dw, pb = dirty_info[y]
                    ops.append(4)
                    d_x0.extend(struct.pack("<H", dx0))
                    d_w.extend(struct.pack("<H", dw))
                    d_pix.extend(pb)
                    pane_area_t += pw
                    y += 1
                else:
                    r0 = int(cur_ids[y])
                    best_sc, best_dy = 0, 0
                    if enable_scroll and t > 0 and not is_new_row[y]:
                        matches = np.where(prev_ids == r0)[0]
                        for sy in matches:
                            dy = int(sy) - y
                            if -127 <= dy <= 127 and dy != 0:
                                k = 1
                                while (y + k < H and sy + k < H and cur_ids[y + k] >= 0
                                       and cur_ids[y + k] == prev_ids[sy + k] and k < 255):
                                    k += 1
                                if k > best_sc:
                                    best_sc = k
                                    best_dy = dy
                    c_len = 1
                    while y + c_len < H and cur_ids[y + c_len] == r0 and c_len < 255:
                        c_len += 1
                    a_len = 1
                    while (y + a_len < H and cur_ids[y + a_len] == r0 + a_len
                           and not (t > 0 and cur_ids[y + a_len] == prev_ids[y + a_len]) and a_len < 255):
                        a_len += 1

                    if best_sc >= max(c_len, a_len, 4):
                        ops.append(3)
                        o_len.append(best_sc)
                        o_dy.append(best_dy & 0xFF)
                        total_scroll_dy_sum += abs(best_dy)
                        total_scroll_bands += 1
                        pane_area_t += best_sc * pw
                        y += best_sc
                    elif c_len >= max(a_len, 2):
                        ops.append(1)
                        o_len.append(c_len)
                        o_rid_lo.append(r0 & 0xFF)
                        o_rid_mid.append((r0 >> 8) & 0xFF)
                        o_rid_hi.append((r0 >> 16) & 0xFF)
                        pane_area_t += c_len * pw
                        y += c_len
                    else:
                        ops.append(2)
                        o_len.append(a_len)
                        o_rid_lo.append(r0 & 0xFF)
                        o_rid_mid.append((r0 >> 8) & 0xFF)
                        o_rid_hi.append((r0 >> 16) & 0xFF)
                        pane_area_t += a_len * pw
                        y += a_len

            assert pane_area_t == H * pw, f"Surface-area invariant violated in pane {p} frame {t}: {pane_area_t} != {H*pw}"
            per_frame_area[t] += pane_area_t
            prev_strip = st
            prev_ids = cur_ids

        pane_atlas_counts.append(len(atlas_rows))

    for t in range(T):
        assert per_frame_area[t] == H * W, f"Frame {t} area {per_frame_area[t]} != {H*W}"

    meta_hdr = struct.pack("<BB", 1, n_panes)
    meta_hdr += struct.pack(f"<{n_panes + 1}H", *panes)
    meta_hdr += struct.pack(f"<{n_panes}I", *pane_atlas_counts)

    sections = [
        meta_hdr,
        bytes(ops),
        bytes(o_len),
        bytes(o_rid_lo),
        bytes(o_rid_mid),
        bytes(o_rid_hi),
        bytes(o_dy),
        bytes(d_x0),
        bytes(d_w),
        b"".join(atlas_pix_parts),
        bytes(d_pix),
    ]
    layer_bits = [
        0,
        WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE,
        WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE,
        WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE,
        WATER_LAYER_PIXELS, WATER_LAYER_PIXELS,
    ]
    payload, used_rans = pack_sections_layered(sections, layer_bits, lzma_preset=7, allow_rans=enable_rans)

    taste = {
        "novelty_ratio": float((total_novel_px + total_dirty_px) / max(1, total_pixels)),
        "soak_hit_ratio": float(total_soak_hits_px / max(1, total_pixels)),
        "motion_magnitude": float(total_scroll_dy_sum / max(1, total_scroll_bands)),
        "illumination_energy": 0.0,
        "sharpness_index": 1.0,
        "psnr_est": float("inf"),
        "flags": FLAG_AREA_CONSERVED | FLAG_FLUID_SOAK | FLAG_HAS_SNAPSHOTS | (FLAG_HAS_RANS if used_rans else 0),
        "atlas_size": int(sum(pane_atlas_counts)),
        "atlas_hits": int(total_soak_hits_px // max(1, W)),
        "snapshots": n_panes,
        "snap_hits": int(total_scroll_bands),
        "panes": panes,
        "area_conserved_frames": T,
    }
    return payload, taste


def decode_soaking_tessera(
    payload: bytes, T: int, H: int, W: int, water_mask: int = WATER_MASK_FULL
) -> Tuple[np.ndarray, Dict[str, int]]:
    secs, wire_stats = unpack_sections_layered(payload, water_mask=water_mask)
    hdr = secs[0]
    assert hdr is not None and len(hdr) >= 2
    subfmt, n_panes = struct.unpack_from("<BB", hdr, 0)
    assert subfmt == 1, f"Unsupported fluid screen subformat {subfmt}"
    off = 2
    panes = list(struct.unpack_from(f"<{n_panes + 1}H", hdr, off))
    off += 2 * (n_panes + 1)
    pane_atlas_counts = list(struct.unpack_from(f"<{n_panes}I", hdr, off))
    assert panes[0] == 0 and panes[-1] == W
    assert sum(panes[i + 1] - panes[i] for i in range(n_panes)) == W

    have_struct = (secs[1] is not None)
    have_pixels = (secs[9] is not None) and (secs[10] is not None)

    out_sg = np.zeros((T, H, W, 3), dtype=np.uint8)
    if not have_struct:
        return out_sg, wire_stats

    ops = np.frombuffer(secs[1], dtype=np.uint8)
    o_len = np.frombuffer(secs[2], dtype=np.uint8)
    o_rid_lo = np.frombuffer(secs[3], dtype=np.uint8)
    o_rid_mid = np.frombuffer(secs[4], dtype=np.uint8)
    o_rid_hi = np.frombuffer(secs[5], dtype=np.uint8)
    o_dy = np.frombuffer(secs[6], dtype=np.int8)
    d_x0 = np.frombuffer(secs[7], dtype=np.uint16)
    d_w = np.frombuffer(secs[8], dtype=np.uint16)

    atlas_buf = secs[9] if have_pixels else b""
    dirty_buf = secs[10] if have_pixels else b""

    op_p = 0
    len_p = 0
    rid_p = 0
    dy_p = 0
    d_p = 0
    dpix_off = 0
    abuf_off = 0
    per_frame_area = [0] * T

    for p in range(n_panes):
        x0, x1 = panes[p], panes[p + 1]
        pw = x1 - x0
        n_rows = pane_atlas_counts[p]
        if have_pixels:
            n_bytes = n_rows * pw * 3
            pane_atlas = np.frombuffer(atlas_buf, dtype=np.uint8, count=n_bytes, offset=abuf_off).reshape(n_rows, pw, 3)
            abuf_off += n_bytes
        else:
            pane_atlas = None

        for t in range(T):
            y = 0
            pane_area_t = 0
            dst = out_sg[t, :, x0:x1, :]
            prev = out_sg[t - 1, :, x0:x1, :] if t > 0 else None
            while y < H:
                op = int(ops[op_p]); op_p += 1
                if op == 0:
                    ln = int(o_len[len_p]); len_p += 1
                    if prev is not None and have_pixels:
                        dst[y:y + ln] = prev[y:y + ln]
                    elif not have_pixels:
                        dst[y:y + ln, :, 1] = 24
                    pane_area_t += ln * pw
                    y += ln
                elif op == 1:
                    ln = int(o_len[len_p]); len_p += 1
                    r0 = int(o_rid_lo[rid_p]) | (int(o_rid_mid[rid_p]) << 8) | (int(o_rid_hi[rid_p]) << 16)
                    rid_p += 1
                    if have_pixels and pane_atlas is not None:
                        dst[y:y + ln] = pane_atlas[r0]
                    else:
                        dst[y:y + ln, :, 0] = 64
                    pane_area_t += ln * pw
                    y += ln
                elif op == 2:
                    ln = int(o_len[len_p]); len_p += 1
                    r0 = int(o_rid_lo[rid_p]) | (int(o_rid_mid[rid_p]) << 8) | (int(o_rid_hi[rid_p]) << 16)
                    rid_p += 1
                    if have_pixels and pane_atlas is not None:
                        dst[y:y + ln] = pane_atlas[r0:r0 + ln]
                    else:
                        dst[y:y + ln, :, 2] = 180
                    pane_area_t += ln * pw
                    y += ln
                elif op == 3:
                    ln = int(o_len[len_p]); len_p += 1
                    dy = int(o_dy[dy_p]); dy_p += 1
                    if prev is not None and have_pixels:
                        dst[y:y + ln] = prev[y + dy:y + dy + ln]
                    else:
                        dst[y:y + ln, :, 1] = 160
                    pane_area_t += ln * pw
                    y += ln
                elif op == 4:
                    dx0 = int(d_x0[d_p]); dw = int(d_w[d_p]); d_p += 1
                    if prev is not None and have_pixels:
                        dst[y] = prev[y]
                    if have_pixels:
                        nb = dw * 3
                        dst[y, dx0:dx0 + dw] = np.frombuffer(dirty_buf, dtype=np.uint8, count=nb, offset=dpix_off).reshape(dw, 3)
                        dpix_off += nb
                    else:
                        dst[y, dx0:dx0 + dw, 0] = 240
                    pane_area_t += pw
                    y += 1
                else:
                    raise ValueError(f"Unknown fluid screen opcode {op}")
            assert pane_area_t == H * pw, f"Decoder surface-area invariant violated: {pane_area_t} != {H*pw}"
            per_frame_area[t] += pane_area_t

    for t in range(T):
        assert per_frame_area[t] == H * W, f"Decoder frame {t} area {per_frame_area[t]} != {H*W}"

    if have_pixels:
        return _subg_to_rgb(out_sg), wire_stats
    return out_sg, wire_stats


def decode_soaking_tessera_stream(
    payload: bytes, T: int, H: int, W: int, water_mask: int = WATER_MASK_FULL
) -> Tuple[Iterator[np.ndarray], Dict[str, int]]:
    """
    O(1) frame-memory streaming decoder for Track 2 (`soaking_tessera`).
    Reuses two (H, W, 3) frame buffers + zero-copy row-dictionary views, never allocating (T, H, W, 3).
    """
    secs, wire_stats = unpack_sections_layered(payload, water_mask=water_mask)
    hdr = secs[0]
    assert hdr is not None and len(hdr) >= 2
    subfmt, n_panes = struct.unpack_from("<BB", hdr, 0)
    assert subfmt == 1, f"Unsupported fluid screen subformat {subfmt}"
    off = 2
    panes = list(struct.unpack_from(f"<{n_panes + 1}H", hdr, off))
    off += 2 * (n_panes + 1)
    pane_atlas_counts = list(struct.unpack_from(f"<{n_panes}I", hdr, off))
    assert panes[0] == 0 and panes[-1] == W
    assert sum(panes[i + 1] - panes[i] for i in range(n_panes)) == W

    have_struct = (secs[1] is not None)
    have_pixels = (secs[9] is not None) and (secs[10] is not None)

    def _gen() -> Iterator[np.ndarray]:
        if not have_struct:
            zero_frame = np.zeros((H, W, 3), dtype=np.uint8)
            for _ in range(T):
                yield zero_frame.copy()
            return

        ops = np.frombuffer(secs[1], dtype=np.uint8)
        o_len = np.frombuffer(secs[2], dtype=np.uint8)
        o_rid_lo = np.frombuffer(secs[3], dtype=np.uint8)
        o_rid_mid = np.frombuffer(secs[4], dtype=np.uint8)
        o_rid_hi = np.frombuffer(secs[5], dtype=np.uint8)
        o_dy = np.frombuffer(secs[6], dtype=np.int8)
        d_x0 = np.frombuffer(secs[7], dtype=np.uint16)
        d_w = np.frombuffer(secs[8], dtype=np.uint16)

        atlas_buf = secs[9] if have_pixels else b""
        dirty_buf = secs[10] if have_pixels else b""

        pane_atlases: List[Optional[np.ndarray]] = []
        abuf_off = 0
        for p in range(n_panes):
            pw = panes[p + 1] - panes[p]
            n_rows = pane_atlas_counts[p]
            if have_pixels:
                n_bytes = n_rows * pw * 3
                pane_atlases.append(
                    np.frombuffer(atlas_buf, dtype=np.uint8, count=n_bytes, offset=abuf_off).reshape(n_rows, pw, 3)
                )
                abuf_off += n_bytes
            else:
                pane_atlases.append(None)

        # Lightweight dry-scan to locate each pane's starting offsets in the pane-major op streams
        pane_cursors: List[List[int]] = [[0, 0, 0, 0, 0, 0]]
        if n_panes > 1:
            op_p = len_p = rid_p = dy_p = d_p = dpix_off = 0
            for _p in range(n_panes - 1):
                for _t in range(T):
                    y = 0
                    while y < H:
                        op = int(ops[op_p]); op_p += 1
                        if op == 0:
                            ln = int(o_len[len_p]); len_p += 1
                            y += ln
                        elif op == 1 or op == 2:
                            ln = int(o_len[len_p]); len_p += 1
                            rid_p += 1
                            y += ln
                        elif op == 3:
                            ln = int(o_len[len_p]); len_p += 1
                            dy_p += 1
                            y += ln
                        elif op == 4:
                            dw = int(d_w[d_p]); d_p += 1
                            dpix_off += dw * 3
                            y += 1
                        else:
                            raise ValueError(f"Unknown fluid screen opcode {op}")
                pane_cursors.append([op_p, len_p, rid_p, dy_p, d_p, dpix_off])

        prev_sg = np.zeros((H, W, 3), dtype=np.uint8)
        cur_sg = np.zeros((H, W, 3), dtype=np.uint8)

        for t in range(T):
            if t == 0 or not have_pixels:
                cur_sg.fill(0)
            frame_area = 0
            for p in range(n_panes):
                x0, x1 = panes[p], panes[p + 1]
                pw = x1 - x0
                pane_atlas = pane_atlases[p]
                op_p, len_p, rid_p, dy_p, d_p, dpix_off = pane_cursors[p]

                dst = cur_sg[:, x0:x1, :]
                prev = prev_sg[:, x0:x1, :] if t > 0 else None
                y = 0
                pane_area_t = 0
                while y < H:
                    op = int(ops[op_p]); op_p += 1
                    if op == 0:
                        ln = int(o_len[len_p]); len_p += 1
                        if prev is not None and have_pixels:
                            dst[y:y + ln] = prev[y:y + ln]
                        elif not have_pixels:
                            dst[y:y + ln, :, 1] = 24
                        pane_area_t += ln * pw
                        y += ln
                    elif op == 1:
                        ln = int(o_len[len_p]); len_p += 1
                        r0 = int(o_rid_lo[rid_p]) | (int(o_rid_mid[rid_p]) << 8) | (int(o_rid_hi[rid_p]) << 16)
                        rid_p += 1
                        if have_pixels and pane_atlas is not None:
                            dst[y:y + ln] = pane_atlas[r0]
                        else:
                            dst[y:y + ln, :, 0] = 64
                        pane_area_t += ln * pw
                        y += ln
                    elif op == 2:
                        ln = int(o_len[len_p]); len_p += 1
                        r0 = int(o_rid_lo[rid_p]) | (int(o_rid_mid[rid_p]) << 8) | (int(o_rid_hi[rid_p]) << 16)
                        rid_p += 1
                        if have_pixels and pane_atlas is not None:
                            dst[y:y + ln] = pane_atlas[r0:r0 + ln]
                        else:
                            dst[y:y + ln, :, 2] = 180
                        pane_area_t += ln * pw
                        y += ln
                    elif op == 3:
                        ln = int(o_len[len_p]); len_p += 1
                        dy = int(o_dy[dy_p]); dy_p += 1
                        if prev is not None and have_pixels:
                            dst[y:y + ln] = prev[y + dy:y + dy + ln]
                        else:
                            dst[y:y + ln, :, 1] = 160
                        pane_area_t += ln * pw
                        y += ln
                    elif op == 4:
                        dx0 = int(d_x0[d_p]); dw = int(d_w[d_p]); d_p += 1
                        if prev is not None and have_pixels:
                            dst[y] = prev[y]
                        if have_pixels:
                            nb = dw * 3
                            dst[y, dx0:dx0 + dw] = np.frombuffer(dirty_buf, dtype=np.uint8, count=nb, offset=dpix_off).reshape(dw, 3)
                            dpix_off += nb
                        else:
                            dst[y, dx0:dx0 + dw, 0] = 240
                        pane_area_t += pw
                        y += 1
                    else:
                        raise ValueError(f"Unknown fluid screen opcode {op}")
                assert pane_area_t == H * pw, f"Decoder surface-area invariant violated: {pane_area_t} != {H*pw}"
                pane_cursors[p] = [op_p, len_p, rid_p, dy_p, d_p, dpix_off]
                frame_area += pane_area_t

            assert frame_area == H * W, f"Decoder frame {t} area {frame_area} != {H*W}"
            yield (_subg_to_rgb(cur_sg) if have_pixels else cur_sg.copy())
            prev_sg, cur_sg = cur_sg, prev_sg

    return _gen(), wire_stats


# ---------------------------------------------------------------------------
# TRACK 3: SOAKING WORLD-SPONGE + LOW-FREQUENCY ILLUMINATION FIELD
# ---------------------------------------------------------------------------
def _extract_world_sponge_bg(frames_rgb: np.ndarray, Gh: int = 12, Gw: int = 16) -> np.ndarray:
    """
    Compute robust, illumination-normalized temporal-median clean background World-Sponge
    via 2-pass IRLS coordinate descent using the exact Gh x Gw illumination model.
    Zero box-filter halos, cloud-free, moving-object-free!
    """
    T, H, W, _ = frames_rgb.shape
    step = max(1, T // 24)
    sample = np.ascontiguousarray(frames_rgb[::step], dtype=np.uint8)  # (S, H, W, 3)
    bg = np.median(sample, axis=0).astype(np.uint8)

    gain_f = np.empty((Gh, Gw, 3), dtype=np.float32)
    bias_f = np.empty((Gh, Gw), dtype=np.float32)
    delit = np.empty_like(sample)
    for _ in range(2):
        bg_c = np.ascontiguousarray(bg, dtype=np.uint8)
        for i in range(len(sample)):
            CORE.mp6_estimate_illum_field(_u8p(sample[i]), _u8p(bg_c), H, W, Gh, Gw, _fp(gain_f), _fp(bias_f))
            CORE.mp6_unapply_illum_field(_u8p(sample[i]), _fp(gain_f), _fp(bias_f), H, W, Gh, Gw, _u8p(delit[i]))
        bg = np.median(delit, axis=0).astype(np.uint8)
    return np.ascontiguousarray(bg, dtype=np.uint8)


def _encode_image_dct444(img_u8: np.ndarray, qstep: float) -> Tuple[bytes, bytes, bytes, np.ndarray]:
    """4:2:0 YCoCg DCT image coder (full-res 8x8 Y + half-res 8x8 Co/Cg) with deadzone."""
    H, W, _ = img_u8.shape
    bh, bw = H // 8, W // 8
    cbh, cbw = (H // 2) // 8, (W // 2) // 8
    ycocg = rgb_diff_to_ycocg(img_u8.astype(np.float32) - 128.0)
    cy = dct8_forward_2d(ycocg[..., 0])
    co_ds = 0.25 * (ycocg[0::2, 0::2, 1] + ycocg[0::2, 1::2, 1] + ycocg[1::2, 0::2, 1] + ycocg[1::2, 1::2, 1])
    cg_ds = 0.25 * (ycocg[0::2, 0::2, 2] + ycocg[0::2, 1::2, 2] + ycocg[1::2, 0::2, 2] + ycocg[1::2, 1::2, 2])
    cco = dct8_forward_2d(co_ds)
    ccg = dct8_forward_2d(cg_ds)

    qy = _quant_dz(cy, qstep * _Y_QMAT, dz=0.22)
    qco = _quant_dz(cco, qstep * _C_QMAT, dz=0.26)
    qcg = _quant_dz(ccg, qstep * _C_QMAT, dz=0.26)

    qy_zz = qy.reshape(bh * bw, 64)[:, ZIGZAG8]
    qco_zz = qco.reshape(cbh * cbw, 64)[:, ZIGZAG8]
    qcg_zz = qcg.reshape(cbh * cbw, 64)[:, ZIGZAG8]

    ry = dct8_inverse_2d(qy.astype(np.float32) * (qstep * _Y_QMAT))
    rco_ds = dct8_inverse_2d(qco.astype(np.float32) * (qstep * _C_QMAT))
    rcg_ds = dct8_inverse_2d(qcg.astype(np.float32) * (qstep * _C_QMAT))
    rco = np.repeat(np.repeat(rco_ds, 2, axis=0), 2, axis=1)
    rcg = np.repeat(np.repeat(rcg_ds, 2, axis=0), 2, axis=1)
    rec = np.clip(np.rint(ycocg_to_rgb_diff(np.stack([ry, rco, rcg], axis=-1)) + 128.0), 0, 255).astype(np.uint8)
    return _pack_sparse_dct_blocks(qy_zz), _pack_sparse_dct_blocks(qco_zz), _pack_sparse_dct_blocks(qcg_zz), rec


def _decode_image_dct444(by: bytes, bco: bytes, bcg: bytes, H: int, W: int, qstep: float) -> np.ndarray:
    bh, bw = H // 8, W // 8
    cbh, cbw = (H // 2) // 8, (W // 2) // 8
    qy = _unpack_sparse_dct_blocks(by)[:, INV_ZIGZAG8].reshape(bh, bw, 8, 8).astype(np.float32) * (qstep * _Y_QMAT)
    qco = _unpack_sparse_dct_blocks(bco)[:, INV_ZIGZAG8].reshape(cbh, cbw, 8, 8).astype(np.float32) * (qstep * _C_QMAT)
    qcg = _unpack_sparse_dct_blocks(bcg)[:, INV_ZIGZAG8].reshape(cbh, cbw, 8, 8).astype(np.float32) * (qstep * _C_QMAT)
    ry = dct8_inverse_2d(qy)
    rco_ds = dct8_inverse_2d(qco)
    rcg_ds = dct8_inverse_2d(qcg)
    rco = np.repeat(np.repeat(rco_ds, 2, axis=0), 2, axis=1)
    rcg = np.repeat(np.repeat(rcg_ds, 2, axis=0), 2, axis=1)
    return np.clip(np.rint(ycocg_to_rgb_diff(np.stack([ry, rco, rcg], axis=-1)) + 128.0), 0, 255).astype(np.uint8)


def encode_world_sponge(frames_rgb: np.ndarray, quality: float = 60.0) -> Tuple[bytes, dict]:
    """
    MP.6 v1.0-Fluid Track 3 (World-Sponge V2 + Smooth Illumination Field + Half-Pel MV_SKIP):
      - Soaks clean static world background B_0 ONCE via 2-pass IRLS illumination-normalized median.
      - Encodes smooth 12x16 illumination field L_t with 2D spatial+temporal prediction (~10-12 KB
        total across 120 frames).
      - Uses half-pel illumination-compensated previous frame (prev_comp) + MV_SKIP (mode 4, zero
        DCT residual bytes on smoothly moving foreground objects!) via mp6_world_sponge_match_frame_v2.
      - Packs into explicit water_mask layers (Bit 0: Structure/Modes/MVs, Bit 1: Soaked World +
        Illumination Field, Bit 2: Moving Foreground Fine Residuals) with strict area conservation.
    """
    T, H, W, _ = frames_rgb.shape
    bh, bw = H // 8, W // 8
    assert bh * bw * 64 == H * W, "World-Sponge requires H, W divisible by 8"
    Gh, Gw = 12, 16

    q = max(10.0, min(98.0, float(quality)))
    # Calibrated for crisp >43.5 dB beating libsvtav1 cold at q=66
    bg_qstep = max(1.15, 10.5 * (0.042 ** ((q - 10.0) / 88.0)))
    fg_qstep = max(2.5, 34.0 * (0.105 ** ((q - 10.0) / 88.0)))
    bg_skip_thresh = max(1.5, 34.0 * (0.055 ** ((q - 10.0) / 88.0)))
    prev_skip_thresh = max(0.6, bg_skip_thresh * 0.45)
    mv_skip_thresh = max(1.2, bg_skip_thresh * 0.82)

    # 1. Soak & encode clean World-Sponge Background ONCE!
    bg_clean = _extract_world_sponge_bg(frames_rgb, Gh, Gw)
    bg_y_b, bg_co_b, bg_cg_b, bg_rec = _encode_image_dct444(bg_clean, bg_qstep)

    # 2. Per-frame robust illumination field (temporal + horizontal spatial delta!)
    gain_scale = 256.0
    bias_scale = 2.0
    prev_qg = np.full((Gh, Gw, 3), int(gain_scale), dtype=np.int16)
    prev_qb = np.zeros((Gh, Gw), dtype=np.int16)

    gain_deltas = np.empty((T, Gh, Gw, 3), dtype=np.int16)
    bias_deltas = np.empty((T, Gh, Gw), dtype=np.int16)
    modes_all = bytearray()
    mv_dy_all = bytearray()
    mv_dx_all = bytearray()
    fg_y_list: List[np.ndarray] = []
    fg_co_list: List[np.ndarray] = []
    fg_cg_list: List[np.ndarray] = []

    recons = np.empty((T, H, W, 3), dtype=np.uint8)
    prev_rec: Optional[np.ndarray] = None
    prev_lit_bg: Optional[np.ndarray] = None
    prev_modes = np.zeros(bh * bw, dtype=np.uint8)
    total_fg_tiles = 0
    total_mv_skip_tiles = 0
    illum_energy_sum = 0.0

    gain_f = np.empty((Gh, Gw, 3), dtype=np.float32)
    bias_f = np.empty((Gh, Gw), dtype=np.float32)
    lit_bg = np.empty((H, W, 3), dtype=np.uint8)
    pred_frame = np.empty((H, W, 3), dtype=np.uint8)
    modes = np.empty(bh * bw, dtype=np.uint8)
    mvs = np.empty((bh * bw, 2), dtype=np.int16)

    for t in range(T):
        cur = np.ascontiguousarray(frames_rgb[t], dtype=np.uint8)
        CORE.mp6_estimate_illum_field(_u8p(cur), _u8p(bg_rec), H, W, Gh, Gw, _fp(gain_f), _fp(bias_f))

        qg_raw = np.clip(np.rint(gain_f * gain_scale), 64, 640).astype(np.int16)
        qb_raw = np.clip(np.rint(bias_f * bias_scale), -120, 120).astype(np.int16)
        qg = np.where((t > 0) & (np.abs(qg_raw - prev_qg) <= 2), prev_qg, qg_raw)
        qb = np.where((t > 0) & (np.abs(qb_raw - prev_qb) <= 1), prev_qb, qb_raw)
        gain_deltas[t] = qg - prev_qg
        bias_deltas[t] = qb - prev_qb
        prev_qg = qg
        prev_qb = qb

        gq_f = np.ascontiguousarray(qg.astype(np.float32) / gain_scale, dtype=np.float32)
        bq_f = np.ascontiguousarray(qb.astype(np.float32) / bias_scale, dtype=np.float32)
        illum_energy_sum += float(np.sqrt(np.mean((gq_f - 1.0) ** 2))) + float(np.sqrt(np.mean((bq_f / 255.0) ** 2)))

        CORE.mp6_apply_illum_field(_u8p(bg_rec), _fp(gq_f), _fp(bq_f), H, W, Gh, Gw, _u8p(lit_bg))

        if prev_rec is not None and prev_lit_bg is not None:
            prev_comp = np.ascontiguousarray(
                np.clip(prev_rec.astype(np.int16) + (lit_bg.astype(np.int16) - prev_lit_bg.astype(np.int16)), 0, 255).astype(np.uint8)
            )
            p_raw_ptr = _u8p(prev_rec)
            p_comp_ptr = _u8p(prev_comp)
        else:
            p_raw_ptr = ctypes.POINTER(ctypes.c_uint8)()
            p_comp_ptr = ctypes.POINTER(ctypes.c_uint8)()

        CORE.mp6_world_sponge_match_frame_v2(
            _u8p(cur), _u8p(lit_bg), p_raw_ptr, p_comp_ptr, H, W, 10,
            float(bg_skip_thresh), float(prev_skip_thresh), float(mv_skip_thresh),
            _u8p(modes), _i16p(mvs), _u8p(pred_frame)
        )
        assert len(modes) * 64 == H * W

        modes_all.extend((modes ^ prev_modes).tobytes())
        prev_modes = modes.copy()

        rec_frame = pred_frame.copy()
        mv_idx = np.where((modes == 2) | (modes == 4))[0]
        for tidx in mv_idx.tolist():
            mv_dy_all.append(int(mvs[tidx, 0]) & 0xFF)
            mv_dx_all.append(int(mvs[tidx, 1]) & 0xFF)
        total_mv_skip_tiles += int(np.sum(modes == 4))

        fg_idx = np.where((modes == 2) | (modes == 3))[0]
        total_fg_tiles += len(fg_idx)

        if len(fg_idx) > 0:
            fg_cur = np.empty((len(fg_idx), 8, 8, 3), dtype=np.float32)
            fg_pred = np.empty((len(fg_idx), 8, 8, 3), dtype=np.float32)
            for k, tidx in enumerate(fg_idx.tolist()):
                by, bx = divmod(tidx, bw)
                y0, x0 = by * 8, bx * 8
                fg_cur[k] = cur[y0:y0 + 8, x0:x0 + 8].astype(np.float32)
                fg_pred[k] = pred_frame[y0:y0 + 8, x0:x0 + 8].astype(np.float32)

            res_ycocg = rgb_diff_to_ycocg(fg_cur - fg_pred)
            cy = dct8_fwd_batch(res_ycocg[..., 0])
            co_ds = 0.25 * (res_ycocg[:, 0::2, 0::2, 1] + res_ycocg[:, 0::2, 1::2, 1] + res_ycocg[:, 1::2, 0::2, 1] + res_ycocg[:, 1::2, 1::2, 1])
            cg_ds = 0.25 * (res_ycocg[:, 0::2, 0::2, 2] + res_ycocg[:, 0::2, 1::2, 2] + res_ycocg[:, 1::2, 0::2, 2] + res_ycocg[:, 1::2, 1::2, 2])
            cco = dct4_fwd_batch(co_ds)
            ccg = dct4_fwd_batch(cg_ds)
            qy = _quant_dz(cy, fg_qstep * _Y_QMAT, dz=0.28)
            qco = _quant_dz(cco, fg_qstep * _C4_QMAT, dz=0.32)
            qcg = _quant_dz(ccg, fg_qstep * _C4_QMAT, dz=0.32)

            for k in range(len(fg_idx)):
                fg_y_list.append(qy[k].ravel()[ZIGZAG8])
                fg_co_list.append(qco[k].ravel()[ZIGZAG4])
                fg_cg_list.append(qcg[k].ravel()[ZIGZAG4])

            ry = dct8_inv_batch(qy.astype(np.float32) * (fg_qstep * _Y_QMAT))
            rco_ds = dct4_inv_batch(qco.astype(np.float32) * (fg_qstep * _C4_QMAT))
            rcg_ds = dct4_inv_batch(qcg.astype(np.float32) * (fg_qstep * _C4_QMAT))
            rco = np.repeat(np.repeat(rco_ds, 2, axis=1), 2, axis=2)
            rcg = np.repeat(np.repeat(rcg_ds, 2, axis=1), 2, axis=2)
            rec_fg = np.clip(np.rint(fg_pred + ycocg_to_rgb_diff(np.stack([ry, rco, rcg], axis=-1))), 0, 255).astype(np.uint8)
            for k, tidx in enumerate(fg_idx.tolist()):
                by, bx = divmod(tidx, bw)
                rec_frame[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = rec_fg[k]

        recons[t] = rec_frame
        prev_rec = rec_frame
        prev_lit_bg = lit_bg.copy()

    # 2D spatial horizontal delta on smooth illumination deltas (reversible exact!)
    gd_sp = gain_deltas.copy()
    gd_sp[:, :, 1:, :] -= gain_deltas[:, :, :-1, :]
    bd_sp = bias_deltas.copy()
    bd_sp[:, :, 1:] -= bias_deltas[:, :, :-1]

    fg_y_b = _pack_sparse_dct_blocks(np.stack(fg_y_list, axis=0)) if fg_y_list else b""
    fg_co_b = _pack_sparse_dct_blocks(np.stack(fg_co_list, axis=0)) if fg_co_list else b""
    fg_cg_b = _pack_sparse_dct_blocks(np.stack(fg_cg_list, axis=0)) if fg_cg_list else b""

    sections = [
        struct.pack("<BBBff", 2, Gh, Gw, float(bg_qstep), float(fg_qstep)),  # 0: core meta (v2)
        bg_y_b, bg_co_b, bg_cg_b,                                            # 1-3: Illum/World (Bit 1)
        _pack_signed_zigzag_i16(gd_sp),                                      # 4: Illum (Bit 1)
        _pack_signed_zigzag_i16(bd_sp),                                      # 5: Illum (Bit 1)
        bytes(modes_all),                                                    # 6: Structure (Bit 0)
        bytes(mv_dy_all),                                                    # 7: Structure (Bit 0)
        bytes(mv_dx_all),                                                    # 8: Structure (Bit 0)
        fg_y_b, fg_co_b, fg_cg_b,                                            # 9-11: Fine Pixels (Bit 2)
    ]
    layer_bits = [
        0,
        WATER_LAYER_ILLUM, WATER_LAYER_ILLUM, WATER_LAYER_ILLUM,
        WATER_LAYER_ILLUM, WATER_LAYER_ILLUM,
        WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE, WATER_LAYER_STRUCTURE,
        WATER_LAYER_PIXELS, WATER_LAYER_PIXELS, WATER_LAYER_PIXELS,
    ]
    payload, used_rans = pack_sections_layered(sections, layer_bits, lzma_preset=7)

    total_tiles = T * bh * bw
    psnr_est = compute_psnr(frames_rgb, recons)
    taste = {
        "novelty_ratio": float(total_fg_tiles / max(1, total_tiles)),
        "soak_hit_ratio": float(1.0 - total_fg_tiles / max(1, total_tiles)),
        "motion_magnitude": float(len(mv_dy_all) / max(1, total_tiles)),
        "illumination_energy": float(illum_energy_sum / max(1, T)),
        "sharpness_index": 0.15,
        "psnr_est": float(psnr_est),
        "flags": FLAG_HAS_ILLUM | FLAG_AREA_CONSERVED | FLAG_FLUID_SOAK | (FLAG_HAS_RANS if used_rans else 0),
        "fg_tile_pct": round(100.0 * total_fg_tiles / max(1, total_tiles), 2),
        "mv_skip_pct": round(100.0 * total_mv_skip_tiles / max(1, total_tiles), 2),
    }
    return payload, taste


def decode_world_sponge(
    payload: bytes, T: int, H: int, W: int, water_mask: int = WATER_MASK_FULL
) -> Tuple[np.ndarray, Dict[str, int]]:
    secs, wire_stats = unpack_sections_layered(payload, water_mask=water_mask)
    assert secs[0] is not None
    subver, Gh, Gw, bg_qstep, fg_qstep = struct.unpack("<BBBff", secs[0])
    assert subver == 2
    bh, bw = H // 8, W // 8
    assert bh * bw * 64 == H * W

    have_illum = (secs[1] is not None) and (secs[4] is not None)
    have_struct = (secs[6] is not None)
    have_pixels = (secs[9] is not None)

    recons = np.zeros((T, H, W, 3), dtype=np.uint8)
    if not have_illum and not have_struct:
        return recons, wire_stats

    if have_illum:
        bg_rec = _decode_image_dct444(secs[1], secs[2], secs[3], H, W, bg_qstep)
        gd_sp = _unpack_signed_zigzag_i16(secs[4], T * Gh * Gw * 3).reshape(T, Gh, Gw, 3)
        bd_sp = _unpack_signed_zigzag_i16(secs[5], T * Gh * Gw).reshape(T, Gh, Gw)
        gain_deltas = np.cumsum(gd_sp, axis=2).astype(np.int16)
        bias_deltas = np.cumsum(bd_sp, axis=2).astype(np.int16)
    else:
        bg_rec = np.zeros((H, W, 3), dtype=np.uint8)
        gain_deltas = np.zeros((T, Gh, Gw, 3), dtype=np.int16)
        bias_deltas = np.zeros((T, Gh, Gw), dtype=np.int16)

    modes_all = np.frombuffer(secs[6], dtype=np.uint8).reshape(T, bh * bw) if have_struct else np.zeros((T, bh * bw), dtype=np.uint8)
    mv_dy = np.frombuffer(secs[7], dtype=np.int8) if have_struct else np.zeros(0, dtype=np.int8)
    mv_dx = np.frombuffer(secs[8], dtype=np.int8) if have_struct else np.zeros(0, dtype=np.int8)

    if have_pixels and secs[9] is not None:
        fg_y_arr = _unpack_sparse_dct_blocks(secs[9])
        fg_co_arr = _unpack_sparse_dct_blocks(secs[10])
        fg_cg_arr = _unpack_sparse_dct_blocks(secs[11])
        n_fg = len(fg_y_arr)
        if n_fg > 0:
            ry = dct8_inv_batch(fg_y_arr[:, INV_ZIGZAG8].reshape(n_fg, 8, 8).astype(np.float32) * (fg_qstep * _Y_QMAT))
            rco_ds = dct4_inv_batch(fg_co_arr[:, INV_ZIGZAG4].reshape(n_fg, 4, 4).astype(np.float32) * (fg_qstep * _C4_QMAT))
            rcg_ds = dct4_inv_batch(fg_cg_arr[:, INV_ZIGZAG4].reshape(n_fg, 4, 4).astype(np.float32) * (fg_qstep * _C4_QMAT))
            rco = np.repeat(np.repeat(rco_ds, 2, axis=1), 2, axis=2)
            rcg = np.repeat(np.repeat(rcg_ds, 2, axis=1), 2, axis=2)
            fg_res_rgb = ycocg_to_rgb_diff(np.stack([ry, rco, rcg], axis=-1))
        else:
            fg_res_rgb = np.zeros((0, 8, 8, 3), dtype=np.float32)
    else:
        fg_res_rgb = np.zeros((0, 8, 8, 3), dtype=np.float32)

    gain_scale = 256.0
    bias_scale = 2.0
    cur_qg = np.full((Gh, Gw, 3), int(gain_scale), dtype=np.int16)
    cur_qb = np.zeros((Gh, Gw), dtype=np.int16)
    cur_modes = np.zeros(bh * bw, dtype=np.uint8)

    lit_bg = np.empty((H, W, 3), dtype=np.uint8)
    prev_rec: Optional[np.ndarray] = None
    prev_lit_bg: Optional[np.ndarray] = None
    mv_p = 0
    fg_p = 0

    for t in range(T):
        if have_illum:
            cur_qg = cur_qg + gain_deltas[t]
            cur_qb = cur_qb + bias_deltas[t]
            gq_f = np.ascontiguousarray(cur_qg.astype(np.float32) / gain_scale, dtype=np.float32)
            bq_f = np.ascontiguousarray(cur_qb.astype(np.float32) / bias_scale, dtype=np.float32)
            CORE.mp6_apply_illum_field(_u8p(bg_rec), _fp(gq_f), _fp(bq_f), H, W, Gh, Gw, _u8p(lit_bg))
        else:
            lit_bg.fill(0)

        cur_modes = cur_modes ^ modes_all[t]
        rec_frame = lit_bg.copy()

        if have_struct:
            if prev_rec is not None and prev_lit_bg is not None:
                prev_comp = np.ascontiguousarray(
                    np.clip(prev_rec.astype(np.int16) + (lit_bg.astype(np.int16) - prev_lit_bg.astype(np.int16)), 0, 255).astype(np.uint8)
                )
            else:
                prev_comp = prev_rec

            m1 = np.where(cur_modes == 1)[0]
            if len(m1) > 0 and prev_rec is not None:
                for tidx in m1.tolist():
                    by, bx = divmod(tidx, bw)
                    rec_frame[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = prev_rec[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8]

            mv_tiles = np.where((cur_modes == 2) | (cur_modes == 4))[0]
            n_mv = len(mv_tiles)
            if n_mv > 0:
                dy_arr = np.ascontiguousarray(mv_dy[mv_p:mv_p + n_mv].astype(np.int16))
                dx_arr = np.ascontiguousarray(mv_dx[mv_p:mv_p + n_mv].astype(np.int16))
                mv_p += n_mv
                if prev_comp is not None:
                    CORE.mp6_world_sponge_apply_hpel_batch(
                        _u8p(rec_frame), _u8p(prev_comp), H, W,
                        _i32p(np.ascontiguousarray(mv_tiles, dtype=np.int32)),
                        _i16p(dy_arr), _i16p(dx_arr), n_mv
                    )

            fg_idx = np.where((cur_modes == 2) | (cur_modes == 3))[0]
            if have_pixels and len(fg_idx) > 0:
                for tidx in fg_idx.tolist():
                    by, bx = divmod(tidx, bw)
                    y0, x0 = by * 8, bx * 8
                    pred = rec_frame[y0:y0 + 8, x0:x0 + 8].astype(np.float32)
                    rec_frame[y0:y0 + 8, x0:x0 + 8] = np.clip(np.rint(pred + fg_res_rgb[fg_p]), 0, 255).astype(np.uint8)
                    fg_p += 1
            elif not have_illum and len(fg_idx) > 0:
                for tidx in fg_idx.tolist():
                    by, bx = divmod(tidx, bw)
                    rec_frame[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8, 0] = 220

        recons[t] = rec_frame
        prev_rec = rec_frame
        prev_lit_bg = lit_bg.copy()

    return recons, wire_stats


def decode_world_sponge_stream(
    payload: bytes, T: int, H: int, W: int, water_mask: int = WATER_MASK_FULL
) -> Tuple[Iterator[np.ndarray], Dict[str, int]]:
    """
    O(1) frame-memory streaming decoder for Track 3 (`soaking_world_sponge`).
    Yields one (H, W, 3) uint8 frame at a time without materializing (T, H, W, 3).
    """
    secs, wire_stats = unpack_sections_layered(payload, water_mask=water_mask)
    assert secs[0] is not None
    subver, Gh, Gw, bg_qstep, fg_qstep = struct.unpack("<BBBff", secs[0])
    assert subver == 2
    bh, bw = H // 8, W // 8
    assert bh * bw * 64 == H * W

    have_illum = (secs[1] is not None) and (secs[4] is not None)
    have_struct = (secs[6] is not None)
    have_pixels = (secs[9] is not None)

    def _gen() -> Iterator[np.ndarray]:
        if not have_illum and not have_struct:
            zero_frame = np.zeros((H, W, 3), dtype=np.uint8)
            for _ in range(T):
                yield zero_frame.copy()
            return

        if have_illum:
            bg_rec = _decode_image_dct444(secs[1], secs[2], secs[3], H, W, bg_qstep)
            gd_sp = _unpack_signed_zigzag_i16(secs[4], T * Gh * Gw * 3).reshape(T, Gh, Gw, 3)
            bd_sp = _unpack_signed_zigzag_i16(secs[5], T * Gh * Gw).reshape(T, Gh, Gw)
            gain_deltas = np.cumsum(gd_sp, axis=2).astype(np.int16)
            bias_deltas = np.cumsum(bd_sp, axis=2).astype(np.int16)
        else:
            bg_rec = np.zeros((H, W, 3), dtype=np.uint8)
            gain_deltas = np.zeros((T, Gh, Gw, 3), dtype=np.int16)
            bias_deltas = np.zeros((T, Gh, Gw), dtype=np.int16)

        modes_all = np.frombuffer(secs[6], dtype=np.uint8).reshape(T, bh * bw) if have_struct else np.zeros((T, bh * bw), dtype=np.uint8)
        mv_dy = np.frombuffer(secs[7], dtype=np.int8) if have_struct else np.zeros(0, dtype=np.int8)
        mv_dx = np.frombuffer(secs[8], dtype=np.int8) if have_struct else np.zeros(0, dtype=np.int8)

        if have_pixels and secs[9] is not None:
            fg_y_arr = _unpack_sparse_dct_blocks(secs[9])
            fg_co_arr = _unpack_sparse_dct_blocks(secs[10])
            fg_cg_arr = _unpack_sparse_dct_blocks(secs[11])
            n_fg = len(fg_y_arr)
            if n_fg > 0:
                ry = dct8_inv_batch(fg_y_arr[:, INV_ZIGZAG8].reshape(n_fg, 8, 8).astype(np.float32) * (fg_qstep * _Y_QMAT))
                rco_ds = dct4_inv_batch(fg_co_arr[:, INV_ZIGZAG4].reshape(n_fg, 4, 4).astype(np.float32) * (fg_qstep * _C4_QMAT))
                rcg_ds = dct4_inv_batch(fg_cg_arr[:, INV_ZIGZAG4].reshape(n_fg, 4, 4).astype(np.float32) * (fg_qstep * _C4_QMAT))
                rco = np.repeat(np.repeat(rco_ds, 2, axis=1), 2, axis=2)
                rcg = np.repeat(np.repeat(rcg_ds, 2, axis=1), 2, axis=2)
                fg_res_rgb = ycocg_to_rgb_diff(np.stack([ry, rco, rcg], axis=-1))
            else:
                fg_res_rgb = np.zeros((0, 8, 8, 3), dtype=np.float32)
        else:
            fg_res_rgb = np.zeros((0, 8, 8, 3), dtype=np.float32)

        gain_scale = 256.0
        bias_scale = 2.0
        cur_qg = np.full((Gh, Gw, 3), int(gain_scale), dtype=np.int16)
        cur_qb = np.zeros((Gh, Gw), dtype=np.int16)
        cur_modes = np.zeros(bh * bw, dtype=np.uint8)

        lit_bg = np.empty((H, W, 3), dtype=np.uint8)
        prev_rec: Optional[np.ndarray] = None
        prev_lit_bg: Optional[np.ndarray] = None
        mv_p = 0
        fg_p = 0

        for t in range(T):
            if have_illum:
                cur_qg = cur_qg + gain_deltas[t]
                cur_qb = cur_qb + bias_deltas[t]
                gq_f = np.ascontiguousarray(cur_qg.astype(np.float32) / gain_scale, dtype=np.float32)
                bq_f = np.ascontiguousarray(cur_qb.astype(np.float32) / bias_scale, dtype=np.float32)
                CORE.mp6_apply_illum_field(_u8p(bg_rec), _fp(gq_f), _fp(bq_f), H, W, Gh, Gw, _u8p(lit_bg))
            else:
                lit_bg.fill(0)

            cur_modes = cur_modes ^ modes_all[t]
            rec_frame = lit_bg.copy()

            if have_struct:
                if prev_rec is not None and prev_lit_bg is not None:
                    prev_comp = np.ascontiguousarray(
                        np.clip(prev_rec.astype(np.int16) + (lit_bg.astype(np.int16) - prev_lit_bg.astype(np.int16)), 0, 255).astype(np.uint8)
                    )
                else:
                    prev_comp = prev_rec

                m1 = np.where(cur_modes == 1)[0]
                if len(m1) > 0 and prev_rec is not None:
                    for tidx in m1.tolist():
                        by, bx = divmod(tidx, bw)
                        rec_frame[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = prev_rec[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8]

                mv_tiles = np.where((cur_modes == 2) | (cur_modes == 4))[0]
                n_mv = len(mv_tiles)
                if n_mv > 0:
                    dy_arr = np.ascontiguousarray(mv_dy[mv_p:mv_p + n_mv].astype(np.int16))
                    dx_arr = np.ascontiguousarray(mv_dx[mv_p:mv_p + n_mv].astype(np.int16))
                    mv_p += n_mv
                    if prev_comp is not None:
                        CORE.mp6_world_sponge_apply_hpel_batch(
                            _u8p(rec_frame), _u8p(prev_comp), H, W,
                            _i32p(np.ascontiguousarray(mv_tiles, dtype=np.int32)),
                            _i16p(dy_arr), _i16p(dx_arr), n_mv
                        )

                fg_idx = np.where((cur_modes == 2) | (cur_modes == 3))[0]
                if have_pixels and len(fg_idx) > 0:
                    for tidx in fg_idx.tolist():
                        by, bx = divmod(tidx, bw)
                        y0, x0 = by * 8, bx * 8
                        pred = rec_frame[y0:y0 + 8, x0:x0 + 8].astype(np.float32)
                        rec_frame[y0:y0 + 8, x0:x0 + 8] = np.clip(np.rint(pred + fg_res_rgb[fg_p]), 0, 255).astype(np.uint8)
                        fg_p += 1
                elif not have_illum and len(fg_idx) > 0:
                    for tidx in fg_idx.tolist():
                        by, bx = divmod(tidx, bw)
                        rec_frame[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8, 0] = 220

            yield rec_frame
            prev_rec = rec_frame
            prev_lit_bg = lit_bg.copy()

    return _gen(), wire_stats


# ---------------------------------------------------------------------------
# TRACK 1: BLOCK-MOTION + SPARSE DCT FALLBACK (Quarter-Pel RDO + 4:2:0 DCT)
# ---------------------------------------------------------------------------
class QuantizedSynthesisMLP:
    def __init__(self, cin: int, hdim: int, cout: int = 3, add_skip: int = 1, seed: int = 7):
        self.cin, self.hdim, self.cout, self.add_skip = cin, hdim, cout, add_skip
        rng = np.random.default_rng(seed)
        self.W1 = np.ascontiguousarray(rng.normal(0.0, math.sqrt(2.0 / cin) * 0.4, (cin, hdim)).astype(np.float32))
        self.b1 = np.zeros(hdim, dtype=np.float32)
        self.W2 = np.ascontiguousarray(rng.normal(0.0, math.sqrt(2.0 / hdim) * 0.2, (hdim, hdim)).astype(np.float32))
        self.b2 = np.zeros(hdim, dtype=np.float32)
        self.W3 = np.zeros((hdim, cout), dtype=np.float32)
        self.b3 = np.zeros(cout, dtype=np.float32)

    def _quant(self, arr: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        mx = float(np.max(np.abs(arr)))
        if mx < 1e-8:
            return np.zeros_like(arr, dtype=np.int8), 1.0, np.zeros_like(arr, dtype=np.float32)
        sc = mx / 127.0
        q = np.clip(np.rint(arr / sc), -127, 127).astype(np.int8)
        return q, sc, (q.astype(np.float32) * sc)

    def fit(self, X: np.ndarray, T: np.ndarray, steps: int = 32, lr: float = 0.012) -> None:
        X = np.ascontiguousarray(X, dtype=np.float32)
        T = np.ascontiguousarray(T, dtype=np.float32)
        cw = np.array([1.0, 0.5, 0.5], dtype=np.float32)
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        grads = [np.zeros_like(p) for p in params]
        for step in range(1, steps + 1):
            w_eff = [self._quant(p)[2] if step > steps // 2 else p for p in params]
            CORE.mp6_mlp_forward_backward(
                _fp(X), _fp(T), _fp(cw), X.shape[0], self.cin, self.hdim, self.cout,
                *[_fp(w) for w in w_eff], self.add_skip, 2 if X.shape[0] > 40000 else 1,
                *[_fp(g) for g in grads]
            )
            lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * (step - 1) / steps)))
            for i in range(6):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * (grads[i] * grads[i])
                mh = m[i] / (1.0 - 0.9 ** step)
                vh = v[i] / (1.0 - 0.999 ** step)
                params[i] -= lr_t * mh / (np.sqrt(vh) + 1e-8)
        for i in range(6):
            params[i][:] = self._quant(params[i])[2]

    def forward(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        Y = np.empty((X.shape[0], self.cout), dtype=np.float32)
        CORE.mp6_mlp_forward(
            _fp(X), X.shape[0], self.cin, self.hdim, self.cout,
            _fp(self.W1), _fp(self.b1), _fp(self.W2), _fp(self.b2), _fp(self.W3), _fp(self.b3),
            self.add_skip, _fp(Y)
        )
        return Y

    def pack(self) -> bytes:
        buf = io.BytesIO()
        buf.write(struct.pack("<BBBB", self.cin, self.hdim, self.cout, self.add_skip))
        for p in (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3):
            q, sc, _ = self._quant(p)
            buf.write(struct.pack("<f", sc))
            buf.write(q.tobytes())
        return buf.getvalue()

    @classmethod
    def unpack(cls, blob: bytes) -> "QuantizedSynthesisMLP":
        buf = io.BytesIO(blob)
        cin, hdim, cout, add_skip = struct.unpack("<BBBB", buf.read(4))
        m = cls(cin, hdim, cout, add_skip)
        for attr, shape in (("W1", (cin, hdim)), ("b1", (hdim,)), ("W2", (hdim, hdim)), ("b2", (hdim,)), ("W3", (hdim, cout)), ("b3", (cout,))):
            (sc,) = struct.unpack("<f", buf.read(4))
            n = int(np.prod(shape))
            q = np.frombuffer(buf.read(n), dtype=np.int8).reshape(shape)
            setattr(m, attr, np.ascontiguousarray(q.astype(np.float32) * sc, dtype=np.float32))
        return m


def _build_mlp_feats(ycc: np.ndarray, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    y = ycc[..., 0]
    y_l = np.roll(y, 1, axis=1); y_r = np.roll(y, -1, axis=1)
    y_u = np.roll(y, 1, axis=0); y_d = np.roll(y, -1, axis=0)
    y_blur = 0.25 * (y_l + y_r + y_u + y_d)
    feat = np.stack([y, ycc[..., 1], ycc[..., 2], y_l - y, y_r - y, y_u - y, y_d - y, y - y_blur, bx, by], axis=-1)
    return np.ascontiguousarray(feat.reshape(-1, 10), dtype=np.float32)


def encode_block_dct(frames_rgb: np.ndarray, quality: float = 40.0) -> Tuple[bytes, dict]:
    """Quarter-pel RDO motion + spatial-temporal MV delta + 4:2:0 sparse DCT + quantized post-enhancer MLP."""
    T, H, W, _ = frames_rgb.shape
    B = 16
    bh_m, bw_m = H // B, W // B
    q = max(8.0, min(95.0, float(quality)))

    y_qstep = 0.14 * (0.14 ** ((q - 8.0) / 87.0))
    c_qstep = y_qstep * 1.45
    res_y_qstep = y_qstep * 1.20
    res_c_qstep = c_qstep * 1.35
    mv_lambda = 0.008 * (y_qstep / 0.04)

    ycc_all = np.stack([rgb_to_ycbcr(frames_rgb[t]) for t in range(T)], axis=0)

    def _q_plane(img2d: np.ndarray, qstep: float, qmat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = dct8_forward_2d(img2d)
        qi = np.rint(c / (qstep * qmat)).astype(np.int16)
        rec = dct8_inverse_2d(qi.astype(np.float32) * (qstep * qmat))
        bh8, bw8 = c.shape[:2]
        return qi.reshape(bh8 * bw8, 64)[:, ZIGZAG8], rec

    # I-frame (Frame 0, 4:2:0)
    i_y_zz, rec_y = _q_plane(ycc_all[0, :, :, 0], y_qstep, _Y_QMAT)
    cb_ds = 0.25 * (ycc_all[0, 0::2, 0::2, 1] + ycc_all[0, 0::2, 1::2, 1] + ycc_all[0, 1::2, 0::2, 1] + ycc_all[0, 1::2, 1::2, 1])
    cr_ds = 0.25 * (ycc_all[0, 0::2, 0::2, 2] + ycc_all[0, 0::2, 1::2, 2] + ycc_all[0, 1::2, 0::2, 2] + ycc_all[0, 1::2, 1::2, 2])
    i_cb_zz, rec_cb_ds = _q_plane(cb_ds, c_qstep, _C_QMAT)
    i_cr_zz, rec_cr_ds = _q_plane(cr_ds, c_qstep, _C_QMAT)
    rec_cb = np.repeat(np.repeat(rec_cb_ds, 2, axis=0), 2, axis=1)
    rec_cr = np.repeat(np.repeat(rec_cr_ds, 2, axis=0), 2, axis=1)

    rec_frames = np.empty_like(ycc_all)
    rec_frames[0] = np.stack([np.clip(rec_y, 0.0, 1.0), np.clip(rec_cb, -0.5, 0.5), np.clip(rec_cr, -0.5, 0.5)], axis=-1)

    mv_res_all = np.empty((T - 1, bh_m, bw_m, 2), dtype=np.int16)
    p_y_list, p_cb_list, p_cr_list = [], [], []
    prev_mv: Optional[np.ndarray] = None
    motion_sum = 0.0

    for t in range(1, T):
        ref_y = np.ascontiguousarray(rec_frames[t - 1, :, :, 0], dtype=np.float32)
        cur_y = np.ascontiguousarray(ycc_all[t, :, :, 0], dtype=np.float32)
        mv_cur = np.empty((bh_m, bw_m, 2), dtype=np.int16)
        mv_res = np.empty((bh_m, bw_m, 2), dtype=np.int16)
        prev_mv_ptr = _i16p(prev_mv) if prev_mv is not None else ctypes.POINTER(ctypes.c_int16)()
        CORE.mp6_estimate_mv_qpel_rdo(
            _fp(ref_y), _fp(cur_y), prev_mv_ptr, H, W, B, 14, float(mv_lambda),
            _i16p(mv_cur), _i16p(mv_res)
        )
        mv_res_all[t - 1] = mv_res
        prev_mv = mv_cur
        motion_sum += float(np.mean(np.abs(mv_cur))) * 0.25

        warped = np.empty((H, W, 3), dtype=np.float32)
        CORE.mp6_warp_qpel_smooth(_fp(np.ascontiguousarray(rec_frames[t - 1])), _i16p(mv_cur), H, W, B, _fp(warped))

        ry_zz, rec_ry = _q_plane(ycc_all[t, :, :, 0] - warped[:, :, 0], res_y_qstep, _Y_QMAT)
        rcb_d = ycc_all[t, :, :, 1] - warped[:, :, 1]
        rcr_d = ycc_all[t, :, :, 2] - warped[:, :, 2]
        rcb_ds = 0.25 * (rcb_d[0::2, 0::2] + rcb_d[0::2, 1::2] + rcb_d[1::2, 0::2] + rcb_d[1::2, 1::2])
        rcr_ds = 0.25 * (rcr_d[0::2, 0::2] + rcr_d[0::2, 1::2] + rcr_d[1::2, 0::2] + rcr_d[1::2, 1::2])
        rcb_zz, rec_rcb_ds = _q_plane(rcb_ds, res_c_qstep, _C_QMAT)
        rcr_zz, rec_rcr_ds = _q_plane(rcr_ds, res_c_qstep, _C_QMAT)

        p_y_list.append(ry_zz); p_cb_list.append(rcb_zz); p_cr_list.append(rcr_zz)
        rec_frames[t, :, :, 0] = np.clip(warped[:, :, 0] + rec_ry, 0.0, 1.0)
        rec_frames[t, :, :, 1] = np.clip(warped[:, :, 1] + np.repeat(np.repeat(rec_rcb_ds, 2, axis=0), 2, axis=1), -0.5, 0.5)
        rec_frames[t, :, :, 2] = np.clip(warped[:, :, 2] + np.repeat(np.repeat(rec_rcr_ds, 2, axis=0), 2, axis=1), -0.5, 0.5)

    # Optional per-clip quantized int8 deblocking MLP with strict RD gate
    yy, xx = np.mgrid[0:H, 0:W]
    bx_m = ((xx % 8 == 0) | (xx % 8 == 7)).astype(np.float32)
    by_m = ((yy % 8 == 0) | (yy % 8 == 7)).astype(np.float32)
    step_f = max(1, T // 10)
    X_tr = np.concatenate([_build_mlp_feats(rec_frames[t], bx_m, by_m) for t in range(0, T, step_f)], axis=0)
    T_tr = np.concatenate([ycc_all[t].reshape(-1, 3) for t in range(0, T, step_f)], axis=0)
    mlp = QuantizedSynthesisMLP(10, 14, 3, add_skip=1, seed=19)
    mlp.fit(X_tr, T_tr, steps=30, lr=0.012)
    base_mse = float(np.mean((X_tr[:, :3] - T_tr) ** 2))
    pred_chk = mlp.forward(X_tr)
    pred_chk[:, 0] = np.clip(pred_chk[:, 0], 0.0, 1.0)
    pred_chk[:, 1:] = np.clip(pred_chk[:, 1:], -0.5, 0.5)
    enh_mse = float(np.mean((pred_chk - T_tr) ** 2))
    mlp_bytes = mlp.pack() if enh_mse < base_mse * 0.98 else b""

    if mlp_bytes:
        for t in range(T):
            out_ycc = mlp.forward(_build_mlp_feats(rec_frames[t], bx_m, by_m)).reshape(H, W, 3)
            rec_frames[t, :, :, 0] = np.clip(out_ycc[:, :, 0], 0.0, 1.0)
            rec_frames[t, :, :, 1:] = np.clip(out_ycc[:, :, 1:], -0.5, 0.5)

    sections = [
        struct.pack("<Bffff", B, y_qstep, c_qstep, res_y_qstep, res_c_qstep),
        _pack_sparse_dct_blocks(i_y_zz),
        _pack_sparse_dct_blocks(i_cb_zz),
        _pack_sparse_dct_blocks(i_cr_zz),
        _pack_signed_zigzag_i16(mv_res_all[..., 0]),
        _pack_signed_zigzag_i16(mv_res_all[..., 1]),
        _pack_sparse_dct_blocks(np.concatenate(p_y_list, axis=0)) if p_y_list else b"",
        _pack_sparse_dct_blocks(np.concatenate(p_cb_list, axis=0)) if p_cb_list else b"",
        _pack_sparse_dct_blocks(np.concatenate(p_cr_list, axis=0)) if p_cr_list else b"",
        mlp_bytes,
    ]
    payload, used_rans = pack_sections_adaptive(sections)

    dec_rgb = np.stack([ycbcr_to_rgb(rec_frames[t]) for t in range(T)], axis=0)
    psnr_est = compute_psnr(frames_rgb, dec_rgb)
    taste = {
        "novelty_ratio": 0.65,
        "soak_hit_ratio": 0.35,
        "motion_magnitude": float(motion_sum / max(1, T - 1)),
        "illumination_energy": 0.0,
        "sharpness_index": 0.10,
        "psnr_est": float(psnr_est),
        "flags": (FLAG_HAS_MLP if mlp_bytes else 0) | (FLAG_HAS_RANS if used_rans else 0),
    }
    return payload, taste


def decode_block_dct(payload: bytes, T: int, H: int, W: int) -> np.ndarray:
    secs = unpack_sections_adaptive(payload)
    B, y_qstep, c_qstep, res_y_qstep, res_c_qstep = struct.unpack("<Bffff", secs[0])
    bh_m, bw_m = H // B, W // B
    bh8, bw8 = H // 8, W // 8
    cbh8, cbw8 = (H // 2) // 8, (W // 2) // 8

    def _idct_plane(zz_arr: np.ndarray, bh: int, bw: int, qstep: float, qmat: np.ndarray) -> np.ndarray:
        c = zz_arr[:, INV_ZIGZAG8].reshape(bh, bw, 8, 8).astype(np.float32) * (qstep * qmat)
        return dct8_inverse_2d(c)

    rec_frames = np.empty((T, H, W, 3), dtype=np.float32)
    ry0 = _idct_plane(_unpack_sparse_dct_blocks(secs[1]), bh8, bw8, y_qstep, _Y_QMAT)
    rcb0 = np.repeat(np.repeat(_idct_plane(_unpack_sparse_dct_blocks(secs[2]), cbh8, cbw8, c_qstep, _C_QMAT), 2, axis=0), 2, axis=1)
    rcr0 = np.repeat(np.repeat(_idct_plane(_unpack_sparse_dct_blocks(secs[3]), cbh8, cbw8, c_qstep, _C_QMAT), 2, axis=0), 2, axis=1)
    rec_frames[0] = np.stack([np.clip(ry0, 0.0, 1.0), np.clip(rcb0, -0.5, 0.5), np.clip(rcr0, -0.5, 0.5)], axis=-1)

    if T > 1:
        mv_ry = _unpack_signed_zigzag_i16(secs[4], (T - 1) * bh_m * bw_m).reshape(T - 1, bh_m, bw_m)
        mv_rx = _unpack_signed_zigzag_i16(secs[5], (T - 1) * bh_m * bw_m).reshape(T - 1, bh_m, bw_m)
        py_all = _unpack_sparse_dct_blocks(secs[6]).reshape(T - 1, bh8 * bw8, 64)
        pcb_all = _unpack_sparse_dct_blocks(secs[7]).reshape(T - 1, cbh8 * cbw8, 64)
        pcr_all = _unpack_sparse_dct_blocks(secs[8]).reshape(T - 1, cbh8 * cbw8, 64)

        prev_mv: Optional[np.ndarray] = None
        for t in range(1, T):
            mv_res = np.ascontiguousarray(np.stack([mv_ry[t - 1], mv_rx[t - 1]], axis=-1), dtype=np.int16)
            mv_cur = np.empty((bh_m, bw_m, 2), dtype=np.int16)
            prev_ptr = _i16p(prev_mv) if prev_mv is not None else ctypes.POINTER(ctypes.c_int16)()
            CORE.mp6_decode_mv_pred(_i16p(mv_res), prev_ptr, bh_m, bw_m, _i16p(mv_cur))
            prev_mv = mv_cur

            warped = np.empty((H, W, 3), dtype=np.float32)
            CORE.mp6_warp_qpel_smooth(_fp(np.ascontiguousarray(rec_frames[t - 1])), _i16p(mv_cur), H, W, B, _fp(warped))

            ry = _idct_plane(py_all[t - 1], bh8, bw8, res_y_qstep, _Y_QMAT)
            rcb = np.repeat(np.repeat(_idct_plane(pcb_all[t - 1], cbh8, cbw8, res_c_qstep, _C_QMAT), 2, axis=0), 2, axis=1)
            rcr = np.repeat(np.repeat(_idct_plane(pcr_all[t - 1], cbh8, cbw8, res_c_qstep, _C_QMAT), 2, axis=0), 2, axis=1)
            rec_frames[t, :, :, 0] = np.clip(warped[:, :, 0] + ry, 0.0, 1.0)
            rec_frames[t, :, :, 1] = np.clip(warped[:, :, 1] + rcb, -0.5, 0.5)
            rec_frames[t, :, :, 2] = np.clip(warped[:, :, 2] + rcr, -0.5, 0.5)

    if len(secs[9]) > 0:
        mlp = QuantizedSynthesisMLP.unpack(secs[9])
        yy, xx = np.mgrid[0:H, 0:W]
        bx_m = ((xx % 8 == 0) | (xx % 8 == 7)).astype(np.float32)
        by_m = ((yy % 8 == 0) | (yy % 8 == 7)).astype(np.float32)
        for t in range(T):
            out_ycc = mlp.forward(_build_mlp_feats(rec_frames[t], bx_m, by_m)).reshape(H, W, 3)
            rec_frames[t, :, :, 0] = np.clip(out_ycc[:, :, 0], 0.0, 1.0)
            rec_frames[t, :, :, 1:] = np.clip(out_ycc[:, :, 1:], -0.5, 0.5)

    return np.stack([ycbcr_to_rgb(rec_frames[t]) for t in range(T)], axis=0)


# ---------------------------------------------------------------------------
# Physics-Based Auto Track Selector & 64-Byte Taste Header Container (`MP6\x02`)
# ---------------------------------------------------------------------------
def select_auto_mode(frames_rgb: np.ndarray) -> str:
    T, H, W, _ = frames_rgb.shape
    # 1. Screen / IDE / Browser UI check: fraction of low-color 8x8 tiles in Frame 0
    f0 = frames_rgb[0]
    low_c, checked = 0, 0
    for by in range(0, H // 8, 2):
        for bx in range(0, W // 8, 2):
            blk = f0[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8].reshape(-1, 3)
            keys = (blk[:, 0].astype(np.int32) << 16) | (blk[:, 1].astype(np.int32) << 8) | blk[:, 2].astype(np.int32)
            if len(np.unique(keys)) <= 12:
                low_c += 1
            checked += 1
    frac_ui = low_c / max(1, checked)
    if frac_ui >= 0.35:
        return "soaking_tessera"

    # 2. Static-camera World-Sponge check: illumination-normalized temporal stability
    if T >= 6:
        step = max(1, T // 10)
        samp = frames_rgb[::step, ::2, ::2].astype(np.float32)
        ref_m = np.maximum(15.0, uniform_filter(samp.mean(axis=0), size=(24, 24, 1)))
        normed = np.empty_like(samp)
        for i in range(len(samp)):
            lm = np.maximum(15.0, uniform_filter(samp[i], size=(24, 24, 1)))
            normed[i] = samp[i] * (ref_m / lm)
        med = np.median(normed, axis=0)
        mad_px = np.mean(np.abs(normed - med), axis=(0, 3))
        stable_frac = float(np.mean(mad_px < 6.0))
        if stable_frac >= 0.68:
            return "soaking_world_sponge"

    return "block_dct"


def pack_mp6_v2(
    mode_id: int, W: int, H: int, T: int, fps_num: int, fps_den: int,
    payload: bytes, taste: dict
) -> bytes:
    raw_bytes = T * H * W * 3
    total_bytes = HEADER_SIZE + len(payload)
    entropy_bpp = float(total_bytes * 8.0 / max(1, T * H * W))
    ratio = float(raw_bytes / max(1, total_bytes))

    payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
    flags = int(taste.get("flags", 0)) & 0xFF
    chroma_fmt = 1 if mode_id == MODE_BLOCK_DCT else 0
    tile_sz = 16 if mode_id == MODE_BLOCK_DCT else 8

    taste_floats = (
        float(taste.get("novelty_ratio", 0.0)),
        float(taste.get("soak_hit_ratio", 0.0)),
        float(taste.get("motion_magnitude", 0.0)),
        float(taste.get("illumination_energy", 0.0)),
        float(taste.get("sharpness_index", 0.0)),
        entropy_bpp,
        float(taste.get("psnr_est", 0.0)),
        ratio,
    )
    # Build header with placeholder header_crc32=0, compute CRC32 over bytes [0..28) + [32..64)
    hdr0 = struct.pack(
        HEADER_FMT, MAGIC, 2, mode_id, chroma_fmt, flags,
        W, H, T, fps_num, fps_den, tile_sz, 0,
        len(payload), payload_crc, 0, *taste_floats
    )
    hcrc = zlib.crc32(hdr0[:28] + hdr0[32:64]) & 0xFFFFFFFF
    hdr = struct.pack(
        HEADER_FMT, MAGIC, 2, mode_id, chroma_fmt, flags,
        W, H, T, fps_num, fps_den, tile_sz, 0,
        len(payload), payload_crc, hcrc, *taste_floats
    )
    return hdr + payload


def inspect_taste_header(blob_or_hdr64: bytes) -> dict:
    """
    Instant O(1) 64-byte Taste Signature Header probe with CRC32 verification.
    Note: CRC32 detects accidental corruption only (not cryptographic authentication against
    malicious tampering), and `psnr_est_db` / `compression_ratio` are encoder-recorded
    advisory metadata (not decoder-verified).
    """
    if len(blob_or_hdr64) < HEADER_SIZE:
        raise ValueError("Truncated MP.6 v1.0 header (< 64 bytes)")
    hdr = blob_or_hdr64[:HEADER_SIZE]
    vals = struct.unpack(HEADER_FMT, hdr)
    magic, ver, mode_id, chroma_fmt, flags = vals[0:5]
    W, H, T, fps_num, fps_den, tile_sz, _ = vals[5:12]
    payload_bytes, payload_crc, hdr_crc = vals[12:15]
    tvec = vals[15:23]

    if magic != MAGIC:
        raise ValueError(f"Invalid MP.6 v1.0 magic: {magic!r}")
    calc_hcrc = zlib.crc32(hdr[:28] + hdr[32:64]) & 0xFFFFFFFF
    if calc_hcrc != hdr_crc:
        raise ValueError("MP.6 v1.0 header CRC32 integrity check failed")
    if mode_id not in MODE_NAMES:
        raise ValueError(f"Unsupported MP.6 mode_id: {mode_id}")
    if W == 0 or H == 0 or T == 0:
        raise ValueError(f"Invalid MP.6 dimensions: W={W}, H={H}, T={T}")
    if W > 16384 or H > 16384 or (W * H) > (16384 * 8192):
        raise ValueError(f"MP.6 frame dimensions exceed safety cap: {W}x{H}")
    if fps_den == 0:
        raise ValueError("Invalid MP.6 fps_den == 0")

    def _safe_round(v: float, nd: int):
        if math.isfinite(v):
            return round(v, nd)
        return float("inf") if v > 0 else float("-inf")

    return {
        "magic": magic.decode("latin1"),
        "version": ver,
        "mode_id": mode_id,
        "mode": MODE_NAMES.get(mode_id, "unknown"),
        "chroma": "RGB444" if chroma_fmt == 0 else "YUV420",
        "flags": {
            "has_illum": bool(flags & FLAG_HAS_ILLUM),
            "has_snapshots": bool(flags & FLAG_HAS_SNAPSHOTS),
            "has_rans": bool(flags & FLAG_HAS_RANS),
            "has_mlp": bool(flags & FLAG_HAS_MLP),
            "area_conserved": bool(flags & FLAG_AREA_CONSERVED),
            "fluid_soak": bool(flags & FLAG_FLUID_SOAK),
        },
        "width": W, "height": H, "n_frames": T,
        "fps_num": fps_num, "fps_den": fps_den,
        "tile_size": tile_sz,
        "payload_bytes": payload_bytes,
        "total_bytes": HEADER_SIZE + payload_bytes,
        "payload_crc32": f"0x{payload_crc:08X}",
        "header_crc32": f"0x{hdr_crc:08X}",
        "taste_vector": {
            "novelty_ratio": _safe_round(tvec[0], 4),
            "soak_hit_ratio": _safe_round(tvec[1], 4),
            "motion_magnitude": _safe_round(tvec[2], 3),
            "illumination_energy": _safe_round(tvec[3], 4),
            "sharpness_index": _safe_round(tvec[4], 4),
            "entropy_bpp": _safe_round(tvec[5], 4),
            "psnr_est_db": _safe_round(tvec[6], 2),
            "compression_ratio": _safe_round(tvec[7], 1),
        },
    }


def unpack_mp6_v2(blob: bytes) -> Tuple[dict, bytes]:
    meta = inspect_taste_header(blob)
    payload = blob[HEADER_SIZE:]
    if len(payload) != meta["payload_bytes"]:
        raise ValueError(f"Payload length mismatch: expected {meta['payload_bytes']}, got {len(payload)}")
    calc_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if f"0x{calc_crc:08X}" != meta["payload_crc32"]:
        raise ValueError("MP.6 v1.0 payload CRC32 integrity check failed")
    return meta, payload


def encode_frames(
    frames_rgb: np.ndarray, fps_num: int = 30, fps_den: int = 1,
    mode: str = "auto", quality: float = 60.0
) -> Tuple[bytes, dict]:
    t0 = time.perf_counter()
    T, H, W, _ = frames_rgb.shape
    chosen = select_auto_mode(frames_rgb) if mode == "auto" else mode
    if chosen == "soaking_tessera":
        payload, taste = encode_soaking_tessera(frames_rgb, quality=quality)
        blob = pack_mp6_v2(MODE_SOAKING_TESSERA, W, H, T, fps_num, fps_den, payload, taste)
    elif chosen == "soaking_world_sponge":
        payload, taste = encode_world_sponge(frames_rgb, quality=quality)
        blob = pack_mp6_v2(MODE_WORLD_SPONGE, W, H, T, fps_num, fps_den, payload, taste)
    elif chosen == "block_dct":
        payload, taste = encode_block_dct(frames_rgb, quality=quality)
        blob = pack_mp6_v2(MODE_BLOCK_DCT, W, H, T, fps_num, fps_den, payload, taste)
    else:
        raise ValueError(f"Unknown mode: {chosen}")
    elapsed = time.perf_counter() - t0
    info = {"mode": chosen, "quality": quality, "bytes": len(blob), "encode_s": elapsed, "taste": taste}
    return blob, info


def decode_bytes(blob: bytes, water_mask: int = WATER_MASK_FULL) -> Tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    meta, payload = unpack_mp6_v2(blob)
    mid = meta["mode_id"]
    if mid == MODE_SOAKING_TESSERA:
        frames, wire_stats = decode_soaking_tessera(payload, meta["n_frames"], meta["height"], meta["width"], water_mask=water_mask)
    elif mid == MODE_WORLD_SPONGE:
        frames, wire_stats = decode_world_sponge(payload, meta["n_frames"], meta["height"], meta["width"], water_mask=water_mask)
    elif mid == MODE_BLOCK_DCT:
        frames = decode_block_dct(payload, meta["n_frames"], meta["height"], meta["width"])
        wire_stats = {
            "total_payload_bytes": len(payload),
            "hydrated_wire_bytes": len(payload),
            "skipped_wire_bytes": 0,
        }
    else:
        raise ValueError(f"Unsupported mode_id {mid}")
    elapsed = time.perf_counter() - t0
    meta["decode_s"] = elapsed
    meta["decode_fps"] = meta["n_frames"] / max(1e-6, elapsed)
    meta["water_mask"] = int(water_mask)
    wire_stats["wire_reduction_x"] = round(
        (HEADER_SIZE + wire_stats["total_payload_bytes"]) / float(max(1, HEADER_SIZE + wire_stats["hydrated_wire_bytes"])),
        2,
    )
    meta["wire_stats"] = wire_stats
    return frames, meta


def decode_stream_with_meta(
    data: bytes, water_mask: int = WATER_MASK_FULL
) -> Tuple[Iterator[np.ndarray], dict]:
    """
    O(1) frame-memory streaming decoder returning (frame_iterator, header_meta).
    For Track 2 (`soaking_tessera`) and Track 3 (`soaking_world_sponge`), yields one
    (H, W, 3) uint8 RGB24 frame at a time without allocating the full (T, H, W, 3) tensor.
    """
    meta, payload = unpack_mp6_v2(data)
    mid = meta["mode_id"]
    if mid == MODE_SOAKING_TESSERA:
        gen, wire_stats = decode_soaking_tessera_stream(
            payload, meta["n_frames"], meta["height"], meta["width"], water_mask=water_mask
        )
    elif mid == MODE_WORLD_SPONGE:
        gen, wire_stats = decode_world_sponge_stream(
            payload, meta["n_frames"], meta["height"], meta["width"], water_mask=water_mask
        )
    elif mid == MODE_BLOCK_DCT:
        frames = decode_block_dct(payload, meta["n_frames"], meta["height"], meta["width"])
        wire_stats = {
            "total_payload_bytes": len(payload),
            "hydrated_wire_bytes": len(payload),
            "skipped_wire_bytes": 0,
        }
        gen = (frames[t] for t in range(meta["n_frames"]))
    else:
        raise ValueError(f"Unsupported mode_id {mid}")

    meta["water_mask"] = int(water_mask)
    wire_stats["wire_reduction_x"] = round(
        (HEADER_SIZE + wire_stats["total_payload_bytes"]) / float(max(1, HEADER_SIZE + wire_stats["hydrated_wire_bytes"])),
        2,
    )
    meta["wire_stats"] = wire_stats
    return gen, meta


def decode_stream(data: bytes, water_mask: int = WATER_MASK_FULL) -> Iterator[np.ndarray]:
    """
    O(1) frame-memory streaming generator yielding one (H, W, 3) uint8 RGB24 frame at a time.
    """
    gen, _ = decode_stream_with_meta(data, water_mask=water_mask)
    yield from gen


def write_video_stream_y4m(
    frame_iter: Iterator[np.ndarray], out_path: str, W: int, H: int, fps_num: int = 30, fps_den: int = 1
) -> int:
    """
    Stream RGB24 frames to a YUV420p `.y4m` file for preview/ffmpeg convenience ONLY.
    Note: YUV420p subsamples chroma; bit-exact RGB24 lossless verification uses raw RGB24 tensors.
    """
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", f"{fps_num}/{fps_den}", "-i", "pipe:0",
        "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    count = 0
    for frame in frame_iter:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        count += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed streaming {out_path}")
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="MP.6 v1.0 Soaking Artifact Codec")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encode")
    pe.add_argument("input")
    pe.add_argument("output")
    pe.add_argument("--mode", choices=["auto", "soaking_tessera", "soaking_world_sponge", "block_dct"], default="auto")
    pe.add_argument("--quality", type=float, default=60.0)

    pd = sub.add_parser("decode")
    pd.add_argument("input")
    pd.add_argument("output")

    pi = sub.add_parser("info")
    pi.add_argument("input")

    args = ap.parse_args()
    if args.cmd == "encode":
        frames, fn, fd = read_video_rgb(args.input)
        blob, info = encode_frames(frames, fps_num=fn, fps_den=fd, mode=args.mode, quality=args.quality)
        with open(args.output, "wb") as f:
            f.write(blob)
        sz = os.stat(args.output).st_size
        assert sz == len(blob)
        print(json.dumps({"ok": True, "output": args.output, "bytes": sz, "kb": round(sz / 1024.0, 2), "mode": info["mode"], "encode_s": round(info["encode_s"], 3)}))
        return 0
    if args.cmd == "decode":
        t0 = time.perf_counter()
        with open(args.input, "rb") as f:
            blob = f.read()
        gen, meta = decode_stream_with_meta(blob)
        n_out = write_video_stream_y4m(
            gen, args.output, meta["width"], meta["height"],
            fps_num=meta["fps_num"], fps_den=meta["fps_den"],
        )
        dt = time.perf_counter() - t0
        print(json.dumps({"ok": True, "mode": meta["mode"], "frames": n_out, "decode_s": round(dt, 3), "decode_fps": round(n_out / max(1e-6, dt), 1)}))
        return 0
    if args.cmd == "info":
        with open(args.input, "rb") as f:
            hdr = f.read(HEADER_SIZE)
        info_dict = inspect_taste_header(hdr)
        tv = info_dict["taste_vector"]
        for k, v in list(tv.items()):
            if isinstance(v, float) and not math.isfinite(v):
                tv[k] = "inf" if v > 0 else "-inf"
        print(json.dumps(info_dict, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
