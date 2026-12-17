In the name of the Father, and of the Son, and of the Holy Spirit, Amen.

![MP.6 — He Who Has Eyes to See](assets/mp6_social_preview_1280x640.png)

# He Who Has Eyes to See

**MP.6 v1.0 — Standalone Fluid Soaking Screen & Static-Camera Artifact Codec**

A standalone, single-file screen-session and static-camera artifact container (`.mp6`) combining disjoint vertical pane partitioning, exact integer scanline scroll matching, a persistent cross-frame soaked row dictionary, static-camera background/illumination factoring, a 64-byte CRC32-verified taste header, a byte-indexed Section Directory for zero-read selective layer fetching (`read_layers_from_stream()` / `water_mask`), and an `O(1)` frame-memory streaming decoder (`decode_stream()`).

**Scope Boundary (Up Front):** MP.6 v1.0 is specialized for desktop/IDE/terminal/agent-UI screen recordings and static-camera streams. On handheld moving-camera natural video (`clip4_foreman`), SVT-AV1 wins by **~9x** (`0.11x` vs SVT-AV1, `0.19x` vs `libx265`, `0.21x` vs `libx264`). We keep `clip4_foreman` unhidden in Table 3 so the domain boundary is explicit.

License: **GNU AGPLv3** ([LICENSE](LICENSE)) — commercial licensing available; perpetual royalty-free closed-source exception granted to **Blackfrost-AI** ([LICENSE-EXCEPTION.md](LICENSE-EXCEPTION.md)).

---

## Headline Summary (Real OS Captures + Bit-Exact Lossless Comparators)

All real-OS captures below were recorded live from a real Linux X11 desktop (`Xvfb` + `metacity` + GTK3/Pango/FreeType rendering real `mp6_core.c` and `mp6.py` source buffers via `ffmpeg -f x11grab`, reproducible via [`capture_real_os_clips.py`](capture_real_os_clips.py)). Every lossless comparator is verified bit-exact in identical RGB24 pixel space (`SHA-256` match against raw RGB24 ground truth).

| Workload | Clip | MP.6 v1.0 Bit-Exact Lossless | vs `FFV1` Lossless | vs `libaom-av1` Lossless | vs `libx264rgb` Lossless (`-g 9999`) | vs `zstd --long=31 -19` (Raw RGB) | Streaming Decode (`decode_stream()`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Real OS Continuous Scroll (100% Novel, Non-Repeating)** | `real_os_scroll` (960x544, 120f / 4s, 179.3 MB raw) | **109.35 KB** (1,679:1) | 6638.10 KB (**60.71x**) | 1936.44 KB (**17.71x**) | 4760.49 KB (**43.54x**) | 204.41 KB (**1.87x**) | **390.5 FPS @ 57.7 MB RSS** |
| **Real OS Multi-Tab Workflow (Revisits + Live Updates)** | `real_os_tabs_30s` (960x544, 900f / 30s, 1,344.7 MB raw) | **229.17 KB** (6,009:1) | 50,482.06 KB (**220.28x**) | 3,215.41 KB (**14.03x**) | 2,033.56 KB (**8.87x**) | 604.26 KB (**2.64x**) | **525.8 FPS @ 82.5 MB RSS** |
| **60s Synthetic Tab-Cycle Stress Test (RAM Proof)** | `long_60s` (960x544, 1,800f / 60s, 2,689.5 MB raw) | **359.67 KB** (7,657:1) | 152,552.43 KB (**424.15x**) | — | 16,702.25 KB (**46.44x**) | 1,361.10 KB (**3.78x**) | **574.0 FPS @ 92.1 MB RSS** (vs 9,923.2 MB batch) |
| **Handheld Moving-Camera Natural Video (Honest Boundary)** | `clip4_foreman` (352x288, 60f) | 225.68 KB @ 32.00 dB (`block_dct`) | — | — | — | — | **SVT-AV1 wins (24.68 KB @ 31.99 dB, 0.11x)** |

---

## Prior Art & Architecture

Prior art spans four well-established families: **VNC/RDP** dirty-rectangle updates, **AV1 Screen Content Coding** (intra-block copy, palette mode), **FFV1** archival lossless video coding, and **long-window LZ / `zstd --long=31`** dictionary compression over raw frame buffers. MP.6 v1.0 combines automatic disjoint vertical pane partitioning, exact 1-pixel integer scanline scroll matching across arbitrary `dy`, a persistent cross-frame soaked row dictionary over sub-green RGB24 scanlines, a speed/size trade-off entropy engine (choosing native C 32-bit rANS when within 1.5% of LZMA2 for faster decode; per-section over joint LZMA2 within 1%), a byte-indexed Section Directory for zero-read selective layer fetching (`read_layers_from_stream()`), and `O(1)` streaming decode (`decode_stream()`) inside one standalone `.mp6` container.

Container tracks inside `MP6\x02` (64-byte CRC32 header + byte-indexed Section Directory + payload):
1. **Track 2 (`soaking_tessera` — Screen / IDE / Desktop UI, Bit-Exact RGB24 Lossless):** Automatic disjoint vertical panes (`sum(pw) == W`) via C/OpenMP 64-bit FNV-1a strip hashing (`mp6_core.c`), five scanline opcodes (`OP_SKIP`, `OP_CONST_ATLAS`, `OP_ATLAS_BAND`, `OP_SCROLL_PREV`, `OP_DIRTY_SPAN`) over reversible sub-green RGB24, unit-tested per-frame area invariant (`sum(region_area) == H * W`), and `O(1)` frame-memory `decode_stream()`. Note: coarse scroll discovery (`_discover_multi_band_scrolls`) searches ±32px vertical / ±16px horizontal on a 4x-subsampled green channel; any motion outside that window falls through to exact RGB24 dirty-span coding so lossless mode stays 100% bit-exact.
2. **Track 3 (`soaking_world_sponge` — Static Camera + Lighting Drift):** Persistent temporal-median background + 8x12 RGB gain/bias illumination field + half-pel motion-compensated foreground residual blocks. Supports `decode_stream()` and `read_layers_from_stream()`.
3. **Track 1 (`block_dct` — Moving-Camera Block-Motion + DCT Fallback):** Quarter-pel RDO block motion + spatial-temporal MV prediction + sparse 4:2:0 DCT coefficients (with an optional RD-gated per-clip quantized int8 deblocking MLP). Kept in-tree as a self-contained fallback; SVT-AV1 outperforms this track by ~9x on handheld natural video.

**Integrity & Metadata Notes:**
- CRC32 over header + payload detects accidental bit flips and truncation; it is **not** cryptographic authentication against malicious tampering.
- Header taste fields (`psnr_est_db`, `compression_ratio`) are encoder-recorded advisory metadata (not decoder-verified).
- `write_video_y4m()` / `write_video_stream_y4m()` convert to `yuv420p` for preview/FFmpeg convenience ONLY; all bit-exact lossless verification (`np.array_equal` + SHA-256) compares raw RGB24 tensors directly.
- Quality metrics: `compute_psnr()` returns `float('inf')` when `MSE == 0` (exact lossless); `compute_ssim()` implements standard Wang et al. (2004) 11x11 Gaussian-weighted (`sigma=1.5`) BT.601 luma SSIM; `compute_edge_preservation()` is an auxiliary normalized gradient-correlation check reported only alongside PSNR/SSIM.

---

## Table 1 — Lossless vs Lossless (Bit-Exact RGB24, SHA-256 Verified)

Every entry in Table 1 decodes back to the exact bit-identical RGB24 pixel stream (`SHA-256` verified). Encode FPS, cold decode FPS (back to raw RGB24), and peak decode RSS (`VmHWM`) are measured directly per process.

### 1A. Real OS Capture — 100% Novel Continuous Scroll (`real_os_scroll`, 960x544, 120f / 4.0s, 179.3 MB Raw, Zero Loops)

| Codec / Mode | Disk Size | Ratio vs MP.6 | Enc FPS | Cold Dec FPS | Peak Dec RSS |
|---|---:|---:|---:|---:|---:|
| **MP.6 v1.0 (`soaking_tessera`, `decode_stream`)** | **109.35 KB** | **1.00x** | 15.2 | **390.5** | **57.7 MB** |
| MP.6 v1.0 (`soaking_tessera`, batch `decode_bytes`) | 109.35 KB | 1.00x | 15.2 | 155.2 | 706.8 MB |
| `zstd --long=31 -19` (raw RGB24) | 204.41 KB | **1.87x** | 229.4 | 1221.7 | 181.4 MB |
| `xz -6` / LZMA2 (raw RGB24) | 302.91 KB | **2.77x** | 175.2 | 1291.1 | 10.2 MB |
| `libaom-av1` (`lossless=1`, `gbrp`, `-g 9999`) | 1,936.44 KB | **17.71x** | 45.2 | 1099.1 | 134.0 MB |
| `libx264rgb` (`-crf 0 -preset veryslow -g 9999`) | 4,760.49 KB | **43.54x** | 97.6 | 810.0 | 184.4 MB |
| `libx264rgb` (`-crf 0 -preset veryslow -g 60`) | 4,982.81 KB | **45.57x** | 99.9 | 816.2 | 186.8 MB |
| `FFV1` (`-level 3 -g 9999 -coder 1 -context 1`) | 6,638.10 KB | **60.71x** | 259.3 | 233.7 | 172.6 MB |

### 1B. Real OS Capture — Multi-Tab Developer Workflow (`real_os_tabs_30s`, 960x544, 900f / 30.0s, 1,344.7 MB Raw, Revisits + Live Updates)

| Codec / Mode | Disk Size | Ratio vs MP.6 | Enc FPS | Cold Dec FPS | Peak Dec RSS |
|---|---:|---:|---:|---:|---:|
| **MP.6 v1.0 (`soaking_tessera`, `decode_stream`)** | **229.17 KB** | **1.00x** | 30.8 | **525.8** | **82.5 MB** |
| MP.6 v1.0 (`soaking_tessera`, batch `decode_bytes`) | 229.17 KB | 1.00x | 30.8 | 128.3 | 4988.7 MB |
| `zstd --long=31 -19` (raw RGB24) | 604.26 KB | **2.64x** | 192.7 | 1898.5 | 1348.3 MB |
| `libaom-av1` (`lossless=1`, `gbrp`, `-g 9999`) | 3,215.41 KB | **14.03x** | 75.2 | 3540.8 | 136.4 MB |
| `libx264rgb` (`-crf 0 -preset veryslow -g 9999`) | 2,033.56 KB | **8.87x** | 357.9 | 2708.6 | 203.9 MB |
| `libx264rgb` (`-crf 0 -preset veryslow -g 60`) | 3,535.89 KB | **15.43x** | 360.9 | 2347.6 | 205.7 MB |
| `FFV1` (`-level 3 -g 9999 -coder 1 -context 1`) | 50,482.06 KB | **220.28x** | 261.2 | 271.3 | 168.8 MB |

### 1C. Synthetic Screen Stress Suite (`generate_clips_v1.py`, Bit-Exact RGB24 Lossless)

| Clip (179.3 MB Raw RGB24) | MP.6 v1.0 Lossless (Enc / Stream Dec / RSS) | `zstd --long=31 -19` | `xz -6` (LZMA2) | `libaom-av1` Lossless | `libx264rgb -g 9999` | `FFV1` Lossless |
|---|---:|---:|---:|---:|---:|---:|
| `clip1_ide` (960x544, 120f) | **215.63 KB** (17.8 / 511.0 FPS / 45.9 MB) | 351.96 KB (**1.63x**) | 911.55 KB (**4.23x**) | 1,506.56 KB (**6.99x**) | 1,336.36 KB (**6.20x**) | 10,819.81 KB (**50.18x**) |
| `clip2_agent` (960x544, 120f) | **126.12 KB** (33.2 / 566.1 FPS / 44.6 MB) | 252.20 KB (**2.00x**) | 665.64 KB (**5.28x**) | 909.67 KB (**7.21x**) | 860.99 KB (**6.83x**) | 9,048.63 KB (**71.74x**) |

### 1D. Real-OS Component Ablation (`real_os_scroll` — 100% Novel, Non-Repeating)

Measured directly on the live X11 capture `real_os_scroll.mkv` (179.3 MB raw RGB24) turning on one subsystem at a time so every mechanism proves its rent:

| Stage | Disk Size | Ratio vs Raw | Delta vs Previous Stage |
|---|---:|---:|---:|
| 0. Uncompressed RGB24 | **183,600.00 KB** | 1.0:1 | baseline |
| 1. Raw RGB24 + `xz -6` (LZMA2) | **302.91 KB** | 606.1:1 | 606.12x smaller |
| 2. Raw RGB24 + `zstd --long=31 -19` | **204.41 KB** | 898.2:1 | 1.48x smaller |
| 3. Sub-green RGB24 + LZMA2 (channel decorrelation alone) | **153.79 KB** | 1,193.8:1 | 1.33x smaller |
| 4. + Track 2 temporal skip & dirty spans (single pane, no dict/scroll) | **127.28 KB** | 1,442.5:1 | 1.21x smaller |
| 5. + Disjoint vertical pane split (`sum(pw) == W`) | **132.17 KB** | 1,389.2:1 | 1.04x larger |
| 6. + Persistent cross-frame soaked row dictionary (LZMA2) | **109.16 KB** | 1,682.0:1 | 1.21x smaller |
| 7. + Exact 1px integer scanline scroll matching (LZMA2) | **109.38 KB** | 1,678.6:1 | 1.00x larger |
| 8. Full MP.6 v1.0 (+ adaptive native C 32-bit rANS + Section Directory) | **109.35 KB** | 1,679.1:1 | 1.00x smaller |

---

## Table 2 — Bit-Exact Lossless MP.6 vs Lossy YUV420 Comparators (Not Matched Quality)

*Explicit fidelity disclosure:* MP.6 delivers **bit-exact RGB24 lossless (`PSNR = inf`, `SHA-256` match)** on every screen clip below, whereas `libsvtav1`, `libx265`, and `libx264` operate in **lossy YUV420** (chroma-subsampled, 40–65 dB) and cannot achieve bit-exact RGB24. They are reported separately here for reference against common web/streaming codecs.

| Clip | MP.6 v1.0 (∞ dB Bit-Exact RGB24) | `libsvtav1` p4 Lossy YUV420 (PSNR / Enc / Dec FPS) | `libx264` veryslow Lossy YUV420 (PSNR / Enc / Dec FPS) |
|---|---:|---:|---:|
| `real_os_scroll` (100% novel, 4s) | **109.35 KB** | CRF12 `-g 9999`: 131.54 KB @ 40.19 dB (**1.20x**; 34/1691 FPS)<br>CRF12 `-g 60`: 218.30 KB @ 40.18 dB (**2.00x**) | CRF12 `-g 60`: 1,435.94 KB @ 39.69 dB (**13.13x**; 67/844 FPS) |
| `real_os_tabs_30s` (multi-tab, 30s) | **229.17 KB** | CRF12 `-g 9999`: 487.59 KB @ 41.51 dB (**2.13x**; 70/4834 FPS)<br>CRF12 `-g 60`: 1,176.72 KB @ 41.50 dB (**5.13x**) | CRF12 `-g 60`: 2,212.36 KB @ 41.30 dB (**9.65x**; 216/3632 FPS) |
| `clip1_ide` (synthetic, 4s) | **215.63 KB** | CRF4: 321.31 KB @ 55.29 dB (**1.49x**; 47/1768 FPS) | CRF1: 575.23 KB @ 62.12 dB (**2.67x**; 144/1084 FPS) |
| `clip2_agent` (synthetic, 4s) | **126.12 KB** | CRF4: 160.45 KB @ 58.07 dB (**1.27x**; 32/1227 FPS) | CRF1: 417.38 KB @ 61.28 dB (**3.31x**; 177/1379 FPS) |

---

## Table 3 — Lossy vs Lossy (Matched RGB24 PSNR: Static Camera & Natural Video Boundary)

On `clip3_cam` (synthetic static camera + illumination sweep) and `clip4_foreman` (public Xiph CIF handheld natural video), all four codecs are lossy and matched to the same RGB24 PSNR.

| Clip | Track | MP.6 v1.0 (Enc / Stream Dec / RSS) | `libsvtav1` p4 (Enc / Dec FPS) | `libx265` slow (Enc / Dec FPS) | `libx264` veryslow (Enc / Dec FPS) |
|---|---|---:|---:|---:|---:|
| `clip3_cam` | `soaking_world_sponge` | **222.35 KB** @ 43.75 dB (35.0 / 153.1 FPS / 96.1 MB) | 220.30 KB @ 43.77 dB (**0.99x**; 55/2407 FPS) | 492.60 KB @ 44.20 dB (**2.22x**; 65/1047 FPS) | 512.00 KB @ 44.01 dB (**2.30x**; 114/1948 FPS) |
| `clip4_foreman` | `block_dct` | **225.68 KB** @ 32.00 dB (24.0 / 65.3 FPS / 163.5 MB) | 24.68 KB @ 31.99 dB (**0.11x**; 41/1611 FPS) | 42.76 KB @ 32.19 dB (**0.19x**; 131/716 FPS) | 46.55 KB @ 31.86 dB (**0.21x**; 221/1670 FPS) |

---

## 4. Long-Horizon Synthetic Tab-Cycle Scaling & `O(1)` Streaming RAM Proof

Synthetic alternating IDE + Agent Dashboard tab-cycle stress test (960x544 @ 30fps; explicitly measures persistent dictionary reuse when tabs repeat over 4s–60s). MP.6 is bit-exact RGB24 lossless (`SHA-256` verified) at every horizon.

| Horizon | Frames | Raw RGB | MP.6 Lossless | Stream Dec (`decode_stream`) | Batch `decode_bytes` RSS | `zstd --long=31 -19` | `libx264rgb -g 9999` | `FFV1` Lossless | Lossy SVT-AV1 CRF12 `-g 60` / `-g 9999` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4s | 120 | 179.3 MB | **215.59 KB** (852:1) | **470.3 FPS @ 46.7 MB** | 696.5 MB | 351.96 KB (**1.63x**) | 1,336.36 KB (**6.20x**) | 10,819.81 KB (**50.19x**) | 387.4 / 297.0 KB |
| 15s | 450 | 672.4 MB | **356.81 KB** (1,930:1) | **567.6 FPS @ 52.0 MB** | 2,512.5 MB | 700.47 KB (**1.96x**) | 4,188.89 KB (**11.74x**) | 37,978.53 KB (**106.44x**) | 1,179.6 / 967.2 KB |
| 30s | 900 | 1,344.7 MB | **361.35 KB** (3,811:1) | **573.5 FPS @ 65.0 MB** | 4,983.4 MB | 920.52 KB (**2.55x**) | 8,315.10 KB (**23.01x**) | 76,139.55 KB (**210.71x**) | 2,289.6 / 1,910.6 KB |
| 60s | 1,800 | 2,689.5 MB | **359.67 KB** (7,657:1) | **574.0 FPS @ 92.1 MB** | 9,923.2 MB | 1,361.10 KB (**3.78x**) | 16,702.25 KB (**46.44x**) | 152,552.43 KB (**424.15x**) | 4,621.4 / 3,763.9 KB |

- **`O(1)` Streaming Memory Drop (`long_60s`, 1,800 frames = 2.69 GB raw RGB24):** `decode_stream()` peaks at **92.1 MB** (`VmHWM`) vs **9,923.2 MB** for batch `decode_bytes()` — a **107.7x** peak RAM reduction while producing bit-identical SHA-256 RGB24 frames.

---

## 5. True Zero-Read Selective Structural / Metadata Layer Fetch (`water_mask`)

Immediately after the 64-byte taste header, mode-3 `.mp6` files store a compact **Byte-Indexed Section Directory** (`[layer_bit, tag, byte_offset, byte_len]` per section). Calling `read_layers_from_stream(stream, water_mask=WATER_LAYER_STRUCTURE)` seeks directly to structure/metadata byte ranges (pane geometry, scanline opcodes, scroll deltas, dirty-rect coordinates, row-dictionary IDs) and **never physically reads skipped pixel payloads** from disk or over HTTP `Range:` requests (verified by `test_zero_read_http_range_water_mask` over a live localhost TCP server). This is a selective metadata/structure read — **not** full RGB pixel decoding. All 6 clips are shown transparently:

| Clip | Track | Full `.mp6` File | Bit 0 Physical Bytes Read (Header + Dir + Structure) | Physical Reduction | Bit 0+1 Physical Bytes Read | Physical Reduction |
|---|---|---:|---:|---:|---:|---:|
| `real_os_scroll` | `soaking_tessera` | 109.35 KB | **23.59 KB** | **4.64x** | 23.59 KB | 4.64x |
| `real_os_tabs_30s` | `soaking_tessera` | 229.17 KB | **59.69 KB** | **3.84x** | 59.69 KB | 3.84x |
| `clip1_ide` | `soaking_tessera` | 215.63 KB | **13.46 KB** | **16.02x** | 13.46 KB | 16.02x |
| `clip2_agent` | `soaking_tessera` | 126.12 KB | **7.11 KB** | **17.73x** | 7.11 KB | 17.73x |
| `clip3_cam` | `soaking_world_sponge` | 222.35 KB | **19.79 KB** | **11.24x** | 169.00 KB | 1.32x |
| `clip4_foreman` | `block_dct` | 225.68 KB | **225.68 KB** | **1.00x** | 225.68 KB | 1.00x |

---

## Visual Proofs (Synced Directly From Exact Final Benchmark Run)

Every PNG below is generated directly by `bench_v1.py` from the exact `.mp6` and comparator encodes reported above (exact caption parity with the tables).

### Real OS Capture 1 — Live X11 GTK3 IDE Continuous Scroll (100% Novel: 109.35 KB Bit-Exact Lossless)
![Real OS Scroll visual comparison](assets/real_os_scroll.png)

### Real OS Capture 2 — Live X11 Multi-Tab Developer Workflow (30s / 900f: 229.17 KB Bit-Exact Lossless)
![Real OS Multi-Tab visual comparison](assets/real_os_tabs_30s.png)

### Synthetic Clip 1 — IDE + Terminal Scroll & Tab Return (215.63 KB Bit-Exact Lossless)
![Clip 1 IDE visual comparison](assets/clip1_ide.png)

### Synthetic Clip 2 — Agent Operations Dashboard + Modal & Tab Return (126.12 KB Bit-Exact Lossless)
![Clip 2 Agent Dashboard visual comparison](assets/clip2_agent.png)

### Synthetic Clip 3 — Static Camera + Passing Cloud Illumination Sweep (222.35 KB @ 43.75 dB)
![Clip 3 Static Cam visual comparison](assets/clip3_cam.png)

### Public Clip 4 — Xiph Foreman Handheld Natural Video (225.68 KB @ 32.00 dB — Honest Boundary)
![Clip 4 Foreman honest boundary comparison](assets/clip4_foreman.png)

---

## Reproducibility, Toolchain, Memory-Safety Proof & Exact CLI Flags

- **Benchmark CPU / OS:** `AMD Ryzen 7 9800X3D 8-Core Processor` (16 logical threads), `Linux Mint 22.3` (kernel `7.0.0-44-generic`)
- **Compiler & Portable Build Flags:** `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` with default portable `-O3 -fopenmp -shared -fPIC -lm` (opt-in `MP6_MARCH_NATIVE=1` for host tuning)
- **Python / NumPy:** Python `3.12.3`, NumPy `1.26.4`
- **C-Core Memory-Safety Proof (ASan + UBSan):** `gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fopenmp (11/11 pytest PASS, 0 ASan/UBSan errors)` (tested across full round-trips plus truncated, malformed-header, oversized-dimension, and fuzzed rANS inputs)
- **FFmpeg:** `ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers`
- **Zstd:** `*** Zstandard CLI (64-bit) v1.5.5, by Yann Collet ***`
- **FFmpeg Build Configuration:**
```text
configuration: --prefix=/usr --extra-version=3ubuntu5 --toolchain=hardened --libdir=/usr/lib/x86_64-linux-gnu --incdir=/usr/include/x86_64-linux-gnu --arch=amd64 --enable-gpl --disable-stripping --disable-omx --enable-gnutls --enable-libaom --enable-libass --enable-libbs2b --enable-libcaca --enable-libcdio --enable-libcodec2 --enable-libdav1d --enable-libflite --enable-libfontconfig --enable-libfreetype --enable-libfribidi --enable-libglslang --enable-libgme --enable-libgsm --enable-libharfbuzz --enable-libmp3lame --enable-libmysofa --enable-libopenjpeg --enable-libopenmpt --enable-libopus --enable-librubberband --enable-libshine --enable-libsnappy --enable-libsoxr --enable-libspeex --enable-libtheora --enable-libtwolame --enable-libvidstab --enable-libvorbis --enable-libvpx --enable-libwebp --enable-libx265 --enable-libxml2 --enable-libxvid --enable-libzimg --enable-openal --enable-opencl --enable-opengl --disable-sndio --enable-libvpl --disable-libmfx --enable-libdc1394 --enable-libdrm --enable-libiec61883 --enable-chromaprint --enable-frei0r --enable-ladspa --enable-libbluray --enable-libjack --enable-libpulse --enable-librabbitmq --enable-librist --enable-libsrt --enable-libssh --enable-libsvtav1 --enable-libx264 --enable-libzmq --enable-libzvbi --enable-lv2 --enable-sdl2 --enable-libplacebo --enable-librav1e --enable-pocketsphinx --enable-librsvg --enable-libjxl --enable-shared
```
- **Exact Comparator CLI Commands:**
```bash
# ffv1_lossless
ffmpeg -i <in> -c:v ffv1 -level 3 -g 9999 -coder 1 -context 1 -pix_fmt bgr0 <out.mkv>
# libaom_av1_lossless
ffmpeg -i <in> -c:v libaom-av1 -aom-params lossless=1 -cpu-used 6 -row-mt 1 -tiles 2x2 -g 9999 -pix_fmt gbrp <out.mkv>
# libx264rgb_lossless_g9999
ffmpeg -i <in> -c:v libx264rgb -crf 0 -preset veryslow -g 9999 <out.mkv>
# libx264rgb_lossless_g60
ffmpeg -i <in> -c:v libx264rgb -crf 0 -preset veryslow -g 60 -keyint_min 60 <out.mkv>
# zstd_long31_19
zstd --long=31 -19 -T0 <raw.rgb> -o <out.rgb.zst>
# lzma2_raw
xz -6 -T0 -c <raw.rgb> > <out.rgb.xz>
# libsvtav1_lossy
ffmpeg -i <in> -c:v libsvtav1 -preset 4 -crf <crf> -svtav1-params lp=8[:keyint=<gop>] -pix_fmt yuv420p <out.mkv>
# libx265_lossy
ffmpeg -i <in> -c:v libx265 -preset slow -crf <crf> -x265-params log-level=error:pools=8 -pix_fmt yuv420p <out.mp4>
# libx264_lossy
ffmpeg -i <in> -c:v libx264 -preset veryslow -crf <crf> [-g <gop>] -pix_fmt yuv420p <out.mp4>
```

### Build Native C Core & Run Standalone Cold Tests
```bash
make                     # portable -O3 -fopenmp (or: make MP6_MARCH_NATIVE=1)
pip install -r requirements.txt
pytest -q tests/
```
`tests/test_mp6_roundtrip.py` runs completely cold with zero pre-generated clips and verifies:
- Native C 32-bit rANS exact round-trip + hostile/fuzzed rANS rejection
- 64-byte taste header probe and CRC32 1-bit flip rejection (header + payload + truncation + oversized-dimension DoS guards)
- Cold fresh-process CLI `info` and decode across all three tracks (`soaking_tessera`, `soaking_world_sponge`, `block_dct`)
- Bit-exact RGB24 SHA-256 parity between batch `decode_bytes()` and `O(1)` streaming `decode_stream()`
- True zero-read physical TCP byte reduction via `read_layers_from_stream()` over a live localhost HTTP `Range:` server
- Exact `PSNR == inf` on lossless match and standard 11x11 Gaussian luma SSIM (`sigma=1.5`, BT.601)
- Per-frame surface-area invariant (`sum(region_area) == H * W`) on `soaking_tessera`

### CLI & Streaming Python API
```bash
# Encode a video to standalone .mp6 (auto-selects track)
python3 mp6.py encode input.mkv output.mp6

# Inspect the 64-byte CRC32-verified taste header without decoding pixels
python3 mp6.py info output.mp6

# Stream-decode frame-by-frame with O(1) frame memory
python3 mp6.py decode output.mp6 decoded.y4m
```
```python
import mp6

# O(1) frame-memory streaming decode (raw RGB24 frames)
blob = open('output.mp6', 'rb').read()
for frame_rgb in mp6.decode_stream(blob):
    ...  # one (H, W, 3) uint8 RGB24 frame at a time

# True zero-read structural metadata fetch (never reads pixel sections from disk/HTTP)
with open('output.mp6', 'rb') as f:
    meta, sections, stats = mp6.read_layers_from_stream(f, water_mask=mp6.WATER_LAYER_STRUCTURE)
```

### Reproduce Real OS Captures + Full Hardened Benchmarks
```bash
python3 capture_real_os_clips.py   # requires Xvfb, metacity, GTK3 (PyGObject), ffmpeg
python3 generate_clips_v1.py       # synthetic stress suite + Xiph foreman
python3 bench_v1.py
```

Christ is risen.
