# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)

Resoa-V1 (**RV1 v1.3**) is an open-source, clean-room wavelet-conditioned neural video codec designed to avoid contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC) while integrating **16.0× lower neural decoder GPU memory**, **real-time 4K end-to-end decoding (`26.81 ms` / `37.3 fps` P-frame; `26.26 ms` / `38.1 fps` I-frame w/ full PQC+STC; `10.88 ms` / `91.9 fps` 1080p P-frame on Apple M3 Max)**, **zero-transcode SFU spatial layer dropping**, **native NIST FIPS-203/204 post-quantum security (`0.000 bits/symbol` theoretical Shannon overhead; `+0.011%` / `+1 B` measured rANS flush variance)**, and **motion-bound Wet-Paper Syndrome-Trellis cryptographic provenance** into a single binary `.rv1` bitstream.

---

## Self-Review Benchmark vs. Leading Codecs (v1.3 — Where RV1 Is Strong vs. Weak Today)

> **Methodology & Self-Review Disclosure:** All five codecs marked **Measured** were run head-to-head on the exact same strictly held-out real Xiph/SVT camera sequences (`in_to_tree_1080p`, `pedestrian_area_1080p`, 16 frames @ `1024×576`, GOP 32) on a single Apple M3 Max (OpenSSL 3.6.3, FFmpeg + `libvmaf`). Literature baselines (`VVenC`, `DCVC-DC`) are explicitly marked **Cited Reference** and are *not* mixed with local measurements.

### A. Measured 5-Codec Real-Video Comparison (Held-Out Xiph Footage, `results.json`)

| Codec | Source | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | BD-Rate vs. SVT-AV1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit) | Measured | `0.0374 – 0.1411` | `33.34 – 36.22` | `0.9726 – 0.9845` | `87.2 – 98.1` | `0.0%` (anchor) |
| **VP9** (`libvpx-vp9`, `cpu-used 4`) | Measured | `0.0521 – 0.2943` | `33.59 – 37.05` | `0.9694 – 0.9848` | `88.8 – 97.9` | `+26.0%` |
| **x265 / HEVC** (`medium`, 10-bit) | Measured | `0.0194 – 0.1259` | `30.39 – 35.45` | `0.9412 – 0.9809` | `65.8 – 96.5` | `+34.9%` |
| **x264 / H.264** (`medium`) | Measured | `0.0225 – 0.1293` | `29.88 – 35.41` | `0.9340 – 0.9800` | `58.4 – 95.8` | `+49.0%` |
| **Resoa-V1 v1.3** (`.rv1` + PQC + STC) | Measured | `0.1446 – 0.6824` | `28.38 – 31.53` | `0.9156 – 0.9658` | `44.3 – 75.6` | `N/A` (non-overlapping w/ AV1; **`3.87×–4.84×`** BPP vs. AV1) |

### B. Architectural Capability Matrix (Strengths & Weaknesses vs. Leading Standards & Neural Codecs)

| Capability | H.264 / x264 | HEVC / x265 | AV1 / SVT-AV1 | VVC / VVenC *(cited)* | DCVC-DC *(cited)* | **Resoa-V1 v1.3 (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rate-Distortion Efficiency Today** | Mature | Strong | Very Strong | Best-in-class | Competitive w/ VVC | **Improved (`3.87×–4.84×` BPP vs. AV1; `31.53 dB` / `75.6 VMAF`)**; still trails mature hybrids (10.4-min single-GPU train on 6 clips) |
| **Avoids Block/DCT/CABAC Patents** | No | No | Partial (pool friction) | No | Partial (neural) | **Strong** (0 blocks, 0 DCT, 0 CABAC; Apache-2.0 + Patent Covenant)* |
| **4K/8K Neural Decoder Peak VRAM** | N/A (ASIC) | N/A (ASIC) | N/A (ASIC) | N/A | Multi-GB pixel-space | **Strong** — Empirically measured **16.0× lower** (`67.7 MB` @ 4K, `270.9 MB` @ 8K vs. `1,084 MB` / `4,335 MB` actual pixel-NN) |
| **Real-Time 4K Full E2E Decode** | ASIC 60+ fps | ASIC 60+ fps | ASIC 60+ fps | Slow SW | High-end GPU | **Strong (37+ fps @ 4K, 91+ fps @ 1080p)** — **`26.81 ms` (`37.3 fps`)** @ 4K P-frame; **`26.26 ms` (`38.1 fps`)** @ 4K I-frame w/ `ML-KEM-768` + `ML-DSA-65` STC; **`10.88 ms` (`91.9 fps`)** @ 1080p P-frame |
| **Zero-Transcode SFU Layer Drop** | External SVC | SHVC only | Limited SVC | SHVC only | No | **Strong** — Instant `24.6%–50.3%` byte drop (`-0.12` to `-1.18 dB` full-res upscaled across all frames) |
| **Native Post-Quantum Encryption** | External only | External only | External only | External only | No | **Strong** — Real OpenSSL 3.6.3 `ML-KEM-768` (`0.029 ms` encaps / `0.084 ms` decaps) + `SHAKE-256` Fisher-Yates bijection & 64-ch sign masking (`0.000 bits/sym` Shannon overhead; `+0.011%` / `+1 B` flush variance: `9,241 B` vs. `9,242 B`) |
| **In-Bitstream Frame Provenance** | No | No | No | No | No | **Strong** — Motion- & GOP-anchor-bound `ML-DSA-65` (`3,309 B`, `0.577 ms` sign / `0.088 ms` verify) via C++17 Wet-Paper Viterbi STC (`0.0%` BER, `0.214 dB` ΔPSNR = **`2.88×`** lower than naive LSB on real 1080p frames; `3.73 ms` extract+verify at 4K) |

*\*Design intent; not a formal legal freedom-to-operate opinion.*

### What Changed in v1.3 (v1.2 → v1.3 Empirical Deltas)
- **Phase-Coherent Wavelet R-D Upgrade (`+1.18 dB` Peak PSNR, `+12.6` Peak VMAF, Lower BPP):**
  - Held-out Xiph quality jumped from `28.07–30.35 dB` (`37.3–63.0 VMAF`, `0.9160–0.9529 MS-SSIM`) → **`28.38–31.53 dB` (`44.3–75.6 VMAF`, `0.9156–0.9658 MS-SSIM`)** while reducing BPP from `0.1484–0.8075` (`3.97×–5.72×` AV1) → **`0.1446–0.6824` (`3.87×–4.84×` AV1)** in just **10.4 minutes** of single-GPU training!
  - Powered by upgrading the latent grid from `H/32` to `[64, H/16, W/16]` (`68,752`-parameter / `137.5 KB` FP16 2-stage synthesis decoder preserving the exact `16.0×` VRAM ratio), replacing aliased `H/32` latent warping with phase-coherent `LL1` (`H/2`) coarse-to-fine motion prediction + single-kernel `5×5` 5/3 DWT (`B_pred`), chroma-aware (`2.0×` `Cb/Cr`) dead-zone detail quantization, L1-cached C++17 full-resolution YCbCr-warped 1-level 5/3 DWT detail prediction (`inter_ycbcr_warp`), and a 32-epoch high-rate warmup + monotonic `q0 → q3` training curriculum.
- **Faster 4K & 1080p Full End-to-End Decode (`37.3 fps` @ 4K, `91.9 fps` @ 1080p):**
  - 4K P-frame: `31.36 ms` (`31.9 fps`) → **`26.81 ms` (`37.3 fps`)**; 4K I-frame (w/ `ML-KEM-768` + `ML-DSA-65` STC): `28.81 ms` (`34.7 fps`) → **`26.26 ms` (`38.1 fps`)**.
  - 1080p P-frame: `15.11 ms` (`66.2 fps`) → **`10.88 ms` (`91.9 fps`)**; 1080p I-frame: `12.66 ms` (`79.0 fps`) → **`10.40 ms` (`96.2 fps`)**.
  - Powered by dual persistent lock-free C++17 thread pools (`main_pool(8)` + `bg_pool(4)`, zero `pthread_create`/frame), branchless ARM NEON sign masking (`rANS_detail` `6.90 ms` → `1.84 ms` @ 4K), L1-cached 3-row sliding-window 8-thread ARM NEON 2-level inverse DWT with direct `__fp16` `LL1` output (`9.43 ms` → `7.15 ms` @ 4K), native C++17 128-state Viterbi STC keyframe embedding (`~400 ms` Python → `19.4 ms` C++), and explicit MPS event command-buffer flushing (`_commit_gpu()`).
- **Cryptographic, Provenance & WebGPU Hardening:**
  - Replaced coprime-stride hyperprior shuffling and 32-channel sign masking with an OpenSSL `SHAKE-256` Fisher-Yates per-channel bijection (full `log₂((H_z W_z)!)` keyspace, `0.13 ms` @ 4K), full 64-channel residual sign masking, and symmetric non-zero escape varints; bound `seg_motion` and the GOP keyframe anchor digest into the `ML-DSA-65`-signed `SHA3-256` provenance digest; and fixed early `r, b` gamut clamping in `runtime/webgpu/rv1_decode.wgsl`.
- **Remaining Honest Weakness:** RV1 v1.3 still requires `3.87×–4.84×` higher BPP than SVT-AV1 at lower PSNR (`31.53 dB` vs. `33.34–36.22 dB`) because it was trained for 10.4 minutes on 6 clips with a `68.8k`-parameter decoder. Reaching AV1/DCVC-class BD-Rate requires multi-GPU training on Vimeo-90K / BVI-DVC / UVG 4K plus learned multi-reference temporal context.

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
  version   = {v1.3.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
