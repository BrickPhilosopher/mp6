# MP.6 v1.0

A standalone, single-file video and screen-session artifact container (`.mp6`) combining area-preserving fluid scanline soaking, a persistent cross-frame row dictionary, static-camera background/illumination factoring, a 64-byte CRC32-verified taste header, and selective layer hydration (`water_mask`).

License: **GNU AGPLv3** ([LICENSE](LICENSE)).

---

## Where MP.6 v1.0 Wins vs Where SVT-AV1 Still Wins

MP.6 v1.0 is built for screen recordings, IDE/terminal/agent UI workflows, and static-camera streams with changing illumination. General handheld moving-camera natural video remains firmly SVT-AV1 territory; we keep `clip4_foreman` in the benchmark suite unhidden so the boundary is explicit.

| Workload | Representative Clip | Winner | Exact Measured Result (RGB24 Space, Standalone Disk Bytes) |
|---|---|---|---|
| **Long-horizon IDE + Agent UI sessions (60s, 1,800f)** | `long_60s` (960x544 @ 30fps, 2.69 GB raw) | **MP.6 v1.0** | **372.05 KB bit-exact RGB24 lossless (∞ dB, 7,402:1)** — **12.13x** smaller than streaming SVT-AV1 CRF12 `-g 60` (4,512.83 KB), **9.96x** smaller than unconstrained SVT-AV1 CRF12 `-g 9999` (3,703.81 KB), and **43.48x** smaller than lossless 4:4:4 `libx264rgb -g 9999` (16,175.48 KB) |
| **Short screen/IDE/agent UI clips (4s, 120f)** | `clip1_ide`, `clip2_agent` (960x544) | **MP.6 v1.0** | **213.93 KB / 125.85 KB bit-exact RGB24 lossless** — **6.01x / 6.71x** smaller than lossless 4:4:4 `libx264rgb`, **1.92x / 2.32x** smaller than raw RGB+LZMA2, **52.94x / 89.74x** smaller than PNG+LZMA2, and **1.49x / 1.27x** smaller than lossy SVT-AV1 p4 at lowest CRF |
| **Static camera + illumination drift + moving object** | `clip3_cam` (640x368, 120f) | **MP.6 v1.0** | **208.24 KB @ 43.32 dB / SSIM 0.9945** (101.9 FPS cold subprocess decode / 223 FPS in-process) — **1.03x** smaller than SVT-AV1 p4 (215.44 KB), **2.62x** smaller than `libx265` slow (545.34 KB), **2.53x** smaller than `libx264` veryslow (526.79 KB) |
| **Selective AI / structural layer read (`water_mask`)** | `clip1_ide`, `clip2_agent`, `clip3_cam` | **MP.6 v1.0** | Hydrate Bit-0 structure/motion/dictionary IDs from the same `.mp6` file using **9.99x–17.85x fewer wire bytes** (7.05–20.85 KB) without decoding full RGB pixel payloads |
| **Handheld moving-camera natural video** | `clip4_foreman` (352x288, 60f) | **SVT-AV1** | SVT-AV1 p4 wins decisively (**24.7 KB @ 31.99 dB** vs MP.6 `neural` track **225.4 KB @ 32.00 dB**, **0.11x**) |

---

## Prior Art & What MP.6 Adds

Prior art in screen and desktop coding includes VNC/RDP dirty-rectangle updates and AV1 Screen Content Coding (intra-block copy, palette mode). MP.6 v1.0 combines automatic disjoint vertical pane partitioning, exact 1-pixel integer scanline scroll matching across arbitrary `dy`, a persistent cross-frame soaked row dictionary that pays near-zero marginal bytes on tab returns and closed modals (`O(novelty)` rather than `O(T)`), strict per-frame surface-area conservation (`sum(region_area) == H * W`), and layered `water_mask` decoding inside one standalone CRC32-verified `.mp6` file.

---

## Architecture

MP.6 v1.0 (`MP6\x02` container) embeds a fixed **64-byte CRC32-verified taste header** at offset 0 (instant metadata probe without reading payload bytes) plus a CRC32-verified payload routed across three tracks:

1. **Track 2 (`soaking_tessera` — Screen / IDE / Agent UI):**
   - Disjoint vertical pane discovery (`sum(pw) == W`) with C/OpenMP 64-bit FNV-1a strip hashing (`mp6_core.c`).
   - Five area-conserving opcodes (`OP_SKIP`, `OP_CONST_ATLAS`, `OP_ATLAS_BAND`, `OP_SCROLL_PREV`, `OP_DIRTY_SPAN`) over lossless `sub-green` RGB channels, compressed per section with adaptive native C 32-bit rANS or LZMA2.
   - Mechanically asserts `sum(region_area) == H * W` on every frame in both encoder and decoder.
2. **Track 3 (`soaking_world_sponge` — Static Camera + Lighting Drift):**
   - Persistent temporal-median background + low-frequency 8x12 RGB gain/bias illumination field + half-pel motion-compensated foreground residual blocks.
3. **Track 1 (`neural` — General Moving-Camera Fallback):**
   - Quarter-pel RDO block motion + spatial-temporal MV prediction + sparse 4:2:0 DCT coefficients (`area_conserved: false`; block-based rather than area-conserved soaking). Kept in-tree for completeness; SVT-AV1 outperforms this track on handheld natural video.

---

## Benchmarks (Exact Standalone Disk Bytes, Identical RGB24 Space)

All numbers below are measured on an 8/16-core x86_64 CPU against `libsvtav1` (`-preset 4`), `libx265` (`-preset slow`), `libx264` (`-preset veryslow`), `libx264rgb` (`-crf 0 -preset veryslow`, bit-exact 4:4:4 RGB24), and PNG/LZMA2 baselines. Every `.mp6` file size is exact `os.stat(path).st_size` with zero sidecars or external weights.

### 1. 4-Clip Matched-Quality Benchmark

| Clip | Mode | MP.6 Size | vs Raw | MP.6 PSNR / SSIM | Enc / Cold Dec FPS | SVT-AV1 p4 MQ (Win) | `libx265` slow MQ (Win) | `libx264` veryslow MQ (Win) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `clip1_ide` (960x544, 120f) | `soaking_tessera` | **213.93 KB** | 858:1 | ∞ (bit-exact) / 1.0000 | 23.3 / 58.5–87 | 319.4 KB @ 55.88 dB (**1.49x**) | 776.0 KB @ 64.86 dB (**3.63x**) | 514.2 KB @ 61.91 dB (**2.40x**) |
| `clip2_agent` (960x544, 120f) | `soaking_tessera` | **125.85 KB** | 1,459:1 | ∞ (bit-exact) / 1.0000 | 25.2 / 50.3–69 | 159.4 KB @ 57.97 dB (**1.27x**) | 609.5 KB @ 65.34 dB (**4.84x**) | 382.5 KB @ 61.46 dB (**3.04x**) |
| `clip3_cam` (640x368, 120f) | `soaking_world_sponge` | **208.24 KB** | 398:1 | 43.32 dB / 0.9945 | 55.1 / 101.9–223 | 215.4 KB @ 43.28 dB (**1.03x**) | 545.3 KB @ 43.27 dB (**2.62x**) | 526.8 KB @ 43.32 dB (**2.53x**) |
| `clip4_foreman` (352x288, 60f) | `neural` | **225.38 KB** | 79:1 | 32.00 dB / 0.9183 | 19.9 / 68.7–142 | 24.7 KB @ 31.99 dB (**0.11x**) | 42.8 KB @ 32.19 dB (**0.19x**) | 46.8 KB @ 31.86 dB (**0.21x**) |

*Note: Cold decode FPS shows single-subprocess cold decode (left) and in-process decode (right). On `clip1_ide` and `clip2_agent`, `libsvtav1` / `libx265` / `libx264` (YUV420) could not reach bit-exact RGB24 even at their lowest CRF (`crf 4` / `crf 1`); Table 2 below compares true bit-exact 4:4:4 RGB lossless encoders.*

### 2. Bit-Exact RGB24 Lossless Comparison (Zero 4:2:0 Chroma Skew)

| Clip (179.3 MB raw RGB24) | MP.6 v1.0 Lossless | `libx264rgb` 4:4:4 (`-crf 0 -preset veryslow`) | Raw RGB + LZMA2 | PNG + LZMA2 | Per-Frame PNG |
|---|---:|---:|---:|---:|---:|
| `clip1_ide` | **213.93 KB** (SHA-256 exact) | 1,285.12 KB (**6.01x larger**) | 411.70 KB (**1.92x**) | 11,325.14 KB (**52.94x**) | 17,517.86 KB (**81.88x**) |
| `clip2_agent` | **125.85 KB** (SHA-256 exact) | 844.16 KB (**6.71x larger**) | 292.59 KB (**2.32x**) | 11,293.38 KB (**89.74x**) | 15,503.58 KB (**123.19x**) |

### 3. Long-Horizon Scaling (`-g 60` Streaming GOP AND Unconstrained `-g 9999` Infinite GOP)

Alternating IDE + Agent Dashboard tab-cycling workflow (960x544 @ 30fps). MP.6 is bit-exact RGB24 lossless (SHA-256 verified) at every horizon.

| Horizon | Frames | Raw RGB | MP.6 Lossless (Cold Dec FPS) | vs Raw | SVT-AV1 CRF12 `-g 60` | SVT-AV1 CRF12 `-g 9999` | `libx264` CRF12 `-g 60` | `libx264` CRF12 `-g 9999` | `libx264rgb` Lossless `-g 9999` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4s | 120 | 179.3 MB | **213.93 KB** (57.4 FPS) | 858:1 | 374.3 KB (**1.75x**) | 292.5 KB (**1.37x**) | 434.7 KB (**2.03x**) | 292.7 KB (**1.37x**) | 1,285.1 KB (**6.01x**) |
| 15s | 450 | 672.4 MB | **365.82 KB** (60.5 FPS) | 1,882:1 | 1,152.1 KB (**3.15x**) | 953.3 KB (**2.61x**) | 1,585.3 KB (**4.33x**) | 1,110.7 KB (**3.04x**) | 4,060.9 KB (**11.10x**) |
| 30s | 900 | 1,344.7 MB | **368.21 KB** (110.9 FPS) | 3,740:1 | 2,235.3 KB (**6.07x**) | 1,879.5 KB (**5.10x**) | 3,048.8 KB (**8.28x**) | 2,193.5 KB (**5.96x**) | 8,057.5 KB (**21.88x**) |
| 60s | 1,800 | 2,689.5 MB | **372.05 KB** (60.8 FPS) | **7,402:1** | 4,512.8 KB (**12.13x**) | 3,703.8 KB (**9.96x**) | 6,168.0 KB (**16.58x**) | 4,322.8 KB (**11.62x**) | 16,175.5 KB (**43.48x**) |

- **Steady-state marginal growth (15s → 60s):** MP.6 = **141.9 B/s** vs SVT-AV1 `-g 60` = **76,475.8 B/s** (**538.9x** flatter), SVT-AV1 `-g 9999` = **62,589.4 B/s** (**441.0x** flatter), and `libx264rgb -g 9999` = **275,674.8 B/s** (**1,942.6x** flatter).
- **Decoder RAM transparency:** On `clip1_ide` (120f, 179.3 MB raw RGB), cold batch decode `VmHWM` is **789.0 MB** (`clip2_agent`: **784.8 MB**; `clip3_cam`: **194.2 MB**; `clip4_foreman`: **189.9 MB**). The current Python reference `decode_bytes()` materializes the full `(T, H, W, 3)` NumPy tensor in RAM (`long_60s` 1,800f = 2,689.5 MB raw output tensor, 10.89 GB peak batch RSS); the standalone compressed `.mp6` artifact itself is 372.05 KB. Frame-by-frame streaming decode is a straightforward extension when bounded memory is required.

### 4. Dual-Use Selective Layer Hydration (`water_mask`)

| Clip | Full `.mp6` Payload | Bit 0 Only (Structure / Motion / Dictionary IDs) | Wire Reduction | Bit 0+1 (Structure + Illumination) | Wire Reduction |
|---|---:|---:|---:|---:|---:|
| `clip1_ide` | 213.93 KB | **14.06 KB** | **15.21x** | 14.06 KB | 15.21x |
| `clip2_agent` | 125.85 KB | **7.05 KB** | **17.85x** | 7.05 KB | 17.85x |
| `clip3_cam` | 208.24 KB | **20.85 KB** | **9.99x** | 150.49 KB | 1.38x |
| `clip4_foreman` | 225.38 KB | 225.38 KB | 1.00x | 225.38 KB | 1.00x |

---

## Visual Proofs (Matched-Bitrate 4-Panel Comparisons)

*`clip1_ide.png` (195.8 KB bit-exact lossless) and `clip2_agent.png` (126.1 KB bit-exact lossless) are rendered directly from the clean-room `generate_clips_v1.py` included in this repository.*

### Clip 1 — Linux IDE + Terminal Scroll & Tab Return
![Clip 1 IDE visual comparison](assets/clip1_ide.png)

### Clip 2 — Agent Operations Dashboard + Modal & Tab Return
![Clip 2 Agent Dashboard visual comparison](assets/clip2_agent.png)

### Clip 3 — Static Camera + Passing Cloud Illumination Sweep
![Clip 3 Static Cam visual comparison](assets/clip3_cam.png)

### Clip 4 — Xiph Foreman Handheld Natural Video (Honest Scope Boundary)
![Clip 4 Foreman honest boundary comparison](assets/clip4_foreman.png)

---

## Build, Verify & Reproduce

### Prerequisites
- Linux x86_64 or arm64 with `gcc` (OpenMP), `python3` (>=3.10), and `ffmpeg` (with `libsvtav1`, `libx265`, `libx264`, `libx264rgb` for running benchmarks).
- Python packages: `pip install -r requirements.txt` (`numpy`, `Pillow`, `pytest`).

### 1. Build Native C Core & Run Standalone Cold Tests
```bash
make
pytest -q tests/
```
`tests/test_mp6_roundtrip.py` runs completely cold with zero pre-generated clips and verifies:
- Native C 32-bit rANS exact round-trip
- 64-byte taste header probe and CRC32 1-bit flip rejection (header + payload + truncation)
- Cold fresh-process CLI `info` and decode across all three tracks (`soaking_tessera`, `soaking_world_sponge`, `neural`)
- Bit-exact RGB24 SHA-256 match and strict per-frame surface-area conservation (`sum(region_area) == H * W`) on `soaking_tessera`
- Measured `water_mask` wire-byte reduction on selective hydration

### 2. CLI Usage
```bash
# Encode a video to standalone .mp6 (auto-selects track)
python3 mp6.py encode input.y4m output.mp6

# Inspect the 64-byte CRC32-verified taste header without decoding pixels
python3 mp6.py info output.mp6

# Decode back to video
python3 mp6.py decode output.mp6 decoded.y4m
```

### 3. Reproduce Full 4-Clip + Long-Horizon Benchmarks
```bash
python3 generate_clips_v1.py
python3 bench_v1.py
```
