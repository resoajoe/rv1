# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)

Resoa-V1 (**RV1**) is an open-source, clean-room wavelet-conditioned neural video codec designed to avoid contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC) while integrating **16× lower neural decoder GPU memory**, **zero-transcode SFU spatial layer dropping**, **native NIST FIPS-203/204 post-quantum security (`0.000%` selective encryption overhead)**, and **Wet-Paper Syndrome-Trellis cryptographic provenance** into a single binary `.rv1` bitstream.

---

## Self-Review Benchmark vs. Leading Codecs (Where RV1 Is Strong vs. Weak Today)

> **Methodology & Self-Review Disclosure:** All five codecs marked **Measured (this repo)** were run head-to-head on the exact same held-out real Xiph/SVT camera sequences (`in_to_tree_1080p`, `pedestrian_area_1080p`, 16 frames @ `1024×576`, GOP 32) on a single Apple M3 Max (OpenSSL 3.6.3, FFmpeg + `libvmaf`). Literature baselines (`VVenC`, `DCVC-DC`) are explicitly marked **Cited Reference** and are *not* mixed with local measurements.

### A. Measured 5-Codec Real-Video Comparison (Held-Out Xiph Footage, `results.json`)

| Codec | Source | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | BD-Rate vs. SVT-AV1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit) | Measured | `0.0374 – 0.1411` | `33.34 – 36.22` | `0.9726 – 0.9845` | `87.2 – 98.1` | `0.0%` (anchor) |
| **x265 / HEVC** (`medium`, 10-bit) | Measured | `0.0194 – 0.1259` | `30.39 – 35.45` | `0.9412 – 0.9809` | `65.8 – 96.5` | `+34.9%` |
| **x264 / H.264** (`medium`) | Measured | `0.0225 – 0.1293` | `29.88 – 35.41` | `0.9340 – 0.9800` | `58.4 – 95.8` | `+57.2%` |
| **VP9** (`libvpx-vp9`, `cpu-used 4`) | Measured | `0.0521 – 0.2943` | `33.59 – 37.05` | `0.9694 – 0.9848` | `88.8 – 97.9` | `+55.1%` |
| **Resoa-V1 v1.1** (`.rv1` + PQC + STC) | Measured | `0.2946 – 2.4131` | `25.85 – 27.84` | `0.8705 – 0.9145` | `17.2 – 33.4` | `N/A` (non-overlapping; `7.88×–17.11×` BPP vs. AV1) |

### B. Architectural Capability Matrix (Strengths & Weaknesses vs. Leading Standards & Neural Codecs)

| Capability | H.264 / x264 | HEVC / x265 | AV1 / SVT-AV1 | VVC / VVenC *(cited)* | DCVC-DC *(cited)* | **Resoa-V1 v1.1 (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rate-Distortion Efficiency Today** | Mature | Strong | Very Strong | Best-in-class | Competitive w/ VVC | **Weak today** (`7.88×–17.11×` BPP vs. AV1; 6-min single-GPU train) |
| **Avoids Block/DCT/CABAC Patents** | No | No | Partial (pool friction) | No | Partial (neural) | **Strong** (0 blocks, 0 DCT, 0 CABAC; Apache-2.0 + Patent Covenant)* |
| **4K/8K Neural Decoder Peak VRAM** | N/A (ASIC) | N/A (ASIC) | N/A (ASIC) | N/A | Multi-GB pixel-space | **Strong** — Empirically measured **16.0× lower** (`66.7 MB` @ 4K, `267.0 MB` @ 8K vs. `1,068 MB` / `4,271 MB` actual pixel-NN) |
| **Zero-Transcode SFU Layer Drop** | External SVC | SHVC only | Limited SVC | SHVC only | No | **Strong** — Instant `62.5%–92.4%` byte drop (`-0.31` to `-0.78 dB` full-res upscaled across all frames) |
| **Native Post-Quantum Encryption** | External only | External only | External only | External only | No | **Strong** — Real OpenSSL 3.6.3 `ML-KEM-768` (`0.029 ms` encaps / `0.084 ms` decaps) + **+0.000%** rANS overhead (`5,977 B` vs. `5,977 B`) |
| **In-Bitstream Frame Provenance** | No | No | No | No | No | **Strong** — Real `ML-DSA-65` (`3,309 B`, `0.635 ms` sign / `0.092 ms` verify) via Wet-Paper Viterbi STC (`0.0%` BER, `0.204 dB` ΔPSNR on real 1080p frames) |
| **Real-Time 4K Full E2E Decode** | ASIC 60+ fps | ASIC 60+ fps | ASIC 60+ fps | Slow SW | High-end GPU | **Weak today** — `92.6 ms` (`10.8 fps`) @ 4K P-frame (`5.67 ms` GPU synth, bottlenecked by `62.0 ms` single-threaded CPU rANS + host↔GPU transfers) |

*\*Design intent; not a formal legal freedom-to-operate opinion.*

### Summary of Honest Strengths & Weaknesses (v1.1)
- **Where RV1 is genuinely strong today:** Security/cryptographic architecture (`ML-KEM-768` + `0.000%`-overhead format-compliant cipher), zero-BER Wet-Paper Viterbi STC provenance (`ML-DSA-65` inside real camera frames at `0.204 dB` ΔPSNR), empirically verified **16.0×** neural decoder VRAM reduction (`66.7 MB` @ 4K, `267.0 MB` @ 8K on Apple M3 Max MPS), and zero-transcode SFU spatial truncation (`62.5%–92.4%` byte savings).
- **Where RV1 is weak today (and why):**
  1. **Compression ratio (`7.88×–17.11×` higher BPP than SVT-AV1 on unseen real camera video):** Trained for ~6 minutes on 3 Xiph 1080p clips with a 123.7k-param decoder and unwarped Level-1 detail differencing (`q_curr - q_ref` hurts panning scenes like `in_to_tree`). Reaching DCVC-class R-D requires motion-warped detail prediction and multi-GPU training on Vimeo-90K / BVI-DVC / UVG 4K.
  2. **End-to-end 4K decode speed (`92.6 ms` P-frame / `10.8 fps`, `295.3 ms` I-frame w/ STC):** While neural synthesis takes only `5.67 ms` at 4K, single-threaded CPU rANS (`62.0 ms`) and Python-loop STC extraction (`199.4 ms` on keyframes) dominate wall-clock time. Porting rANS to multi-stream SIMD/WebGPU and STC syndrome multiplication to C++ removes that bottleneck.

---

## Preprint, Specification & Verified Artifacts

- **Typeset Preprint PDF:** [paper/RV1_Paper_Preprint.pdf](paper/RV1_Paper_Preprint.pdf)
- **LaTeX Source (IEEE DCC / arXiv):** [paper/rv1_dcc2027.tex](paper/rv1_dcc2027.tex)
- **arXiv Upload Bundle & Metadata:** [paper/rv1_arxiv_submission.tar.gz](paper/rv1_arxiv_submission.tar.gz) · [paper/arxiv_metadata.txt](paper/arxiv_metadata.txt)
- **Formal Bitstream & Math Spec:** [SPEC.md](SPEC.md)
- **Measured Empirical Results:** [paper/benchmarks/results.json](paper/benchmarks/results.json) · [checkpoints/train_summary.json](checkpoints/train_summary.json)

---

## Quick Start

### 1. Build Native C++17 14-bit rANS + OpenSSL 3.5+ Post-Quantum Library
```bash
clang++ -O3 -std=c++17 -shared -fPIC \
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
python3 paper/benchmarks/run_all.py --test-video-dir data/test_video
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
  version   = {v1.1.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
