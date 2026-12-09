# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)

Resoa-V1 (**RV1**) is an open-source, clean-room wavelet-conditioned neural video codec designed to avoid contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC) while integrating **16.0× lower neural decoder GPU memory**, **real-time 4K end-to-end decoding (`31.4 ms` / `31.9 fps` P-frame; `28.8 ms` / `34.7 fps` I-frame w/ full PQC+STC on Apple M3 Max)**, **zero-transcode SFU spatial layer dropping**, **native NIST FIPS-203/204 post-quantum security (`0.000%` selective encryption overhead)**, and **Wet-Paper Syndrome-Trellis cryptographic provenance** into a single binary `.rv1` bitstream.

---

## Self-Review Benchmark vs. Leading Codecs (v1.2 — Where RV1 Is Strong vs. Weak Today)

> **Methodology & Self-Review Disclosure:** All five codecs marked **Measured** were run head-to-head on the exact same strictly held-out real Xiph/SVT camera sequences (`in_to_tree_1080p`, `pedestrian_area_1080p`, 16 frames @ `1024×576`, GOP 32) on a single Apple M3 Max (OpenSSL 3.6.3, FFmpeg + `libvmaf`). Literature baselines (`VVenC`, `DCVC-DC`) are explicitly marked **Cited Reference** and are *not* mixed with local measurements.

### A. Measured 5-Codec Real-Video Comparison (Held-Out Xiph Footage, `results.json`)

| Codec | Source | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | BD-Rate vs. SVT-AV1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit) | Measured | `0.0374 – 0.1411` | `33.34 – 36.22` | `0.9726 – 0.9845` | `87.2 – 98.1` | `0.0%` (anchor) |
| **VP9** (`libvpx-vp9`, `cpu-used 4`) | Measured | `0.0521 – 0.2943` | `33.59 – 37.05` | `0.9694 – 0.9848` | `88.8 – 97.9` | `+26.0%` |
| **x265 / HEVC** (`medium`, 10-bit) | Measured | `0.0194 – 0.1259` | `30.39 – 35.45` | `0.9412 – 0.9809` | `65.8 – 96.5` | `+34.9%` |
| **x264 / H.264** (`medium`) | Measured | `0.0225 – 0.1293` | `29.88 – 35.41` | `0.9340 – 0.9800` | `58.4 – 95.8` | `+49.0%` |
| **Resoa-V1 v1.2** (`.rv1` + PQC + STC) | Measured | `0.1484 – 0.8075` | `28.07 – 30.35` | `0.9160 – 0.9529` | `37.3 – 63.0` | `N/A` (non-overlapping w/ AV1; **`3.97×–5.72×`** BPP vs. AV1) |

### B. Architectural Capability Matrix (Strengths & Weaknesses vs. Leading Standards & Neural Codecs)

| Capability | H.264 / x264 | HEVC / x265 | AV1 / SVT-AV1 | VVC / VVenC *(cited)* | DCVC-DC *(cited)* | **Resoa-V1 v1.2 (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rate-Distortion Efficiency Today** | Mature | Strong | Very Strong | Best-in-class | Competitive w/ VVC | **Improved (`3.97×–5.72×` BPP vs. AV1)**; still trails mature hybrids (24-min single-GPU train on 6 clips) |
| **Avoids Block/DCT/CABAC Patents** | No | No | Partial (pool friction) | No | Partial (neural) | **Strong** (0 blocks, 0 DCT, 0 CABAC; Apache-2.0 + Patent Covenant)* |
| **4K/8K Neural Decoder Peak VRAM** | N/A (ASIC) | N/A (ASIC) | N/A (ASIC) | N/A | Multi-GB pixel-space | **Strong** — Empirically measured **16.0× lower** (`66.7 MB` @ 4K, `267.0 MB` @ 8K vs. `1,068 MB` / `4,271 MB` actual pixel-NN) |
| **Real-Time 4K Full E2E Decode** | ASIC 60+ fps | ASIC 60+ fps | ASIC 60+ fps | Slow SW | High-end GPU | **Strong (30+ fps)** — **`31.36 ms` (`31.9 fps`)** @ 4K P-frame; **`28.81 ms` (`34.7 fps`)** @ 4K I-frame w/ `ML-KEM-768` + `ML-DSA-65` STC; **`15.11 ms` (`66.2 fps`)** @ 1080p P-frame |
| **Zero-Transcode SFU Layer Drop** | External SVC | SHVC only | Limited SVC | SHVC only | No | **Strong** — Instant `35.2%–70.3%` byte drop (`-0.32` to `-1.05 dB` full-res upscaled across all frames) |
| **Native Post-Quantum Encryption** | External only | External only | External only | External only | No | **Strong** — Real OpenSSL 3.6.3 `ML-KEM-768` (`0.028 ms` encaps / `0.084 ms` decaps) + **`+0.000%`** rANS overhead (`7,560 B` vs. `7,560 B`) |
| **In-Bitstream Frame Provenance** | No | No | No | No | No | **Strong** — Real `ML-DSA-65` (`3,309 B`, `0.604 ms` sign / `0.090 ms` verify) via Wet-Paper Viterbi STC (`0.0%` BER, `0.204 dB` ΔPSNR on real 1080p frames; `3.63 ms` C++ extract+verify at 4K) |

*\*Design intent; not a formal legal freedom-to-operate opinion.*

### What Changed in v1.2 (v1.1 → v1.2 Empirical Deltas)
- **Full End-to-End 4K Decode (`< 33.3 ms` threshold broken):**
  - 4K P-frame: `92.63 ms` (`10.8 fps`) → **`31.36 ms` (`31.9 fps`)** (**2.95× faster**).
  - 4K I-frame (full `ML-KEM-768` + `3,309 B` `ML-DSA-65` STC): `295.31 ms` (`3.4 fps`) → **`28.81 ms` (`34.7 fps`)** (**10.25× faster**).
  - Powered by 8-stripe multi-threaded C++17 rANS with fused checkerboard gather/scatter, fused C++ sign masking & reference addition, native C++ `h=7` STC extraction (`199.4 ms` → `3.63 ms` at 4K), row-major 8-thread fused 2-level inverse lifting DWT + BT.709 color conversion (`20.2 ms` → `9.43 ms`, `2.98e-7` parity vs. PyTorch), refcount-safe DPB buffer pooling, FP16 MPS inference, and async CPU/GPU pipeline overlap.
- **Held-Out Real Camera Compression (`< 10×` BPP vs. SVT-AV1 threshold broken across all 4 points):**
  - BPP vs. SVT-AV1: `7.88×–17.11×` (`0.295–2.413 bpp`) → **`3.97×–5.72×`** (`0.1484–0.8075 bpp`).
  - Quality on unseen Xiph clips: `25.85–27.84 dB` (`17.2–33.4 VMAF`) → **`28.07–30.35 dB`** (`37.3–63.0 VMAF`, `0.9160–0.9529 MS-SSIM`), overlapping `x264` (`29.88 dB` / `0.9340 MS-SSIM`) and matching `x265` `crf=37` in MS-SSIM.
  - Powered by 6-clip real Xiph 1080p training (24.0 min total on M3 Max MPS), depthwise-separable 5×5 checkerboard context (`78.7k` params), zero-extra-bit 3-way Level-1 detail prediction (`intra` / `inter_static` / `inter_flow_warp`), and fixed disjoint NAL version/flag bit layout.
- **Remaining Honest Weakness:** RV1 v1.2 still requires `3.97×–5.72×` higher BPP than SVT-AV1 at lower PSNR (`30.35 dB` vs. `33.34–36.22 dB`) because it was trained for 24 minutes on 6 clips with a `123.7k`-parameter decoder. Reaching AV1/DCVC-class BD-Rate requires multi-GPU training on Vimeo-90K / BVI-DVC / UVG 4K plus learned multi-reference temporal context.

---

## Preprint, Specification & Verified Artifacts

- **Typeset Preprint PDF:** [paper/RV1_Paper_Preprint.pdf](paper/RV1_Paper_Preprint.pdf)
- **LaTeX Source (IEEE DCC / arXiv):** [paper/rv1_dcc2027.tex](paper/rv1_dcc2027.tex)
- **arXiv Upload Bundle & Metadata:** [paper/rv1_arxiv_submission.tar.gz](paper/rv1_arxiv_submission.tar.gz) · [paper/arxiv_metadata.txt](paper/arxiv_metadata.txt)
- **Formal Bitstream & Math Spec:** [SPEC.md](SPEC.md)
- **Measured Empirical Results:** [paper/benchmarks/results.json](paper/benchmarks/results.json) · [checkpoints/train_summary.json](checkpoints/train_summary.json)

---

## Quick Start

### 1. Build Native C++17 Multi-Threaded 14-bit rANS + OpenSSL 3.5+ Post-Quantum Library
```bash
clang++ -O3 -std=c++17 -pthread -shared -fPIC \
  -I$(brew --prefix openssl@3)/include \
  -L$(brew --prefix openssl@3)/lib \
  -Wl,-rpath,$(brew --prefix openssl@3)/lib \
  runtime/cpp/rv1_core_native.cpp -lcrypto \
  -o runtime/cpp/librv1_native.dylib
```

### 2. Run Verification Suite
```bash
python3 tests/test_core.py
python3 tests/test_native_and_bitstream.py
```

### 3. Train & Reproduce All Empirical Benchmarks
```bash
# Train unified 4-point schedule on real video folder (e.g. Xiph / UVG / BVI-DVC)
python3 python/rv1_train.py --video-dir data/train_video --out-dir checkpoints

# Run empirical benchmarks (RV1 vs SVT-AV1, x265, VP9, x264 + MPS peak VRAM + full E2E .rv1 decode timing)
python3 paper/benchmarks/run_all.py --test-video-dir data/test_video --device mps
python3 paper/benchmarks/benchmark_extra_codecs.py
python3 paper/benchmarks/make_figures.py
```

---

## Citation

```bibtex
@software{cox2026rv1,
  author    = {Joe Cox},
  title     = {Resoa-V1 (RV1): A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.2.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
