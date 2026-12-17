# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)
[![WebGPU Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2B%20WASM%20SIMD-00b894.svg)](https://resoajoe.github.io/rv1/)

Resoa-V1 (**RV1 v2.0**) is an open-source, clean-room wavelet-conditioned, **unified continuous variable-rate** neural video codec designed to steer clear of contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC; *design intent, not a formal legal opinion*) while integrating **16.0× lower neural decoder GPU memory**, **4-group multi-offset `H/8` warping & feature-domain conditional coding**, **native NIST FIPS-202/203/204 post-quantum security (`SHAKE-256` + `ML-KEM-768` + `ML-DSA-65`)**, **full-GOP per-frame Wet-Paper Syndrome-Trellis cryptographic provenance**, **zero-transcode SFU spatial layer dropping**, **10-bit `BT.2020-PQ` HDR container signaling**, and a **full-stack WebGPU Compute (`24` WGSL kernels) + freestanding WebAssembly SIMD (`rv1_wasm_simd.wasm`) browser player** into one binary `.rv1` stream.

---

## Kill-Line Scorecard & Physical Hardware Status (v2.0 — Multi-Offset Feature-Domain + Physical Jetson AGX Orin Readout)

> **Methodology & Physical Orin Disclosure:** We report **exact log-rate interpolated Equal-Quality BPP Ratios and BD-Rate** across **4 strictly held-out 1080p camera clips × full 32-frame GOPs (`128` frames/point)** over a **wide `5.61 dB` PSNR overlap (`29.54–35.15 dB`)** using a **single committed checkpoint** ([`checkpoints/rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt)) trained with 16-frame dyadic GOP rollout, exponential `lambda_t` hierarchical QP, and MS-SSIM perceptual fine-tuning on strictly disjoint Xiph HD/4K camera clips. All 4K decode numbers use **true native `3840×2160` 4K UHD camera footage** (`Netflix_Aerial`, `Netflix_BarScene`, `0×` upscaling). **Physical NVIDIA Jetson AGX Orin 64 GB (MAXN, PyTorch 2.8.0 CUDA FP16, TensorRT 10.16) hardware testing was executed on both `v1.6.0` and `v1.7.0`** ([`paper/benchmarks/results_jetson_orin_4k.json`](paper/benchmarks/results_jetson_orin_4k.json)): native 4K P-frame decode dropped **`65.73 ms` (`v1.6.0`) → `56.05 ms` PyTorch / `55.89 ms` entropy-safe TRT (`17.9 fps`, `v1.7.0`)** — a real `-9.8 ms` speedup, **still FAIL vs. the `33.33 ms` kill line** (with `33.39 ms` in 3-wavefront base rANS+context, `10.49 ms` synthesis, `10.57 ms` iDWT), while 4K FP16 VRAM (`63.94 MB`, `16.02×` vs. pixel-NN), 1080p decode (`26.14–27.41 ms` / `37.4 fps`), and `24/24` unit tests all passed. **`v2.0`** integrates the entropy-safe TensorRT interoperability fix ([`python/rv1_trt.py`](python/rv1_trt.py)), adds **4-group multi-offset `H/8` warping**, **feature-domain conditional synthesis/analysis (`tcm_enc_fuse` + `tcm_synth_fuse`)**, and **spatial `H/16` prior fusion (`prior_spatial`)** with zero added rANS wavefronts, cutting equal-quality bitrate vs. SVT-AV1 from **`9.74×` (`v1.5`) → `5.59×` (`v1.6`) → `4.81×` (`v1.7`) → `4.29×` (`v1.8`) → `4.06×` (`v2.0`)**.

| Question | `v1.7.0` Measured | **`v2.0` Measured (PR #8)** | Kill Line / Verdict |
| :--- | :---: | :---: | :--- |
| **Bits vs. SVT-AV1 at EQUAL RGB-PSNR** | `4.81×` (`+379.9%`, `5.15 dB` overlap) | **`4.06×`** (`+304.7%`, **`5.61 dB` overlap** on 4 clips × 32f) | **PASS** (down to **`3.03×`** @ `35.15 dB`; well under `10×` kill line) |
| **Bits vs. SVT-AV1 at EQUAL VMAF / MS-SSIM** | `4.43×` VMAF · `3.57×` MS-SSIM | **`3.75×` Equal-VMAF** (`+268.3%`) · **`3.07×` Equal-MS-SSIM** | **`2.85×` vs. x265 · `3.01×` vs. VP9 · `2.46×` vs. x264** (`2.00×` MS-SSIM) |
| **Native 4K (`3840×2160`) P-frame (Apple M3 Max)** | `27.97 ms` P1 (`29.10 ms` I) | **`28.94 ms` (`34.5 fps`) P1 · `28.33 ms` (`35.3 fps`) I** | **PASS on M3 Max (`< 33.3 ms`)** (`1080p`: **`15.40 ms` / `64.9 fps`**) |
| **Native 4K (`3840×2160`) on Physical Jetson AGX Orin** | **`56.05 ms` PyTorch / `55.89 ms` safe TRT (`17.9 fps`)** | **Entropy-safe TRT fix merged** (Orin `v2.0` re-run pending) | **FAIL on Orin `v1.7.0` (`55.89 ms` > `33.33 ms`)**; `1080p`: `26.14 ms` (`37.4 fps`) |
| **Decoder Peak FP16 GPU Memory (M3 Max & Orin)** | `63.75 MB` M3 / `63.94 MB` Orin @ 4K | **`63.75 MB` @ 4K · `255.0 MB` @ 8K** (`16.0×` vs. Pixel-NN; Orin verified **`16.02×`**) | **Verified on both Apple Silicon & Jetson Orin** |
| **Browser WebGPU + WASM SIMD (`512×512` GOP)** | `21.27 ms`/frame (`47.0 fps`, `2` DPB slots) | **`22.34 ms`/frame (`44.8 fps`)**, `24` WGSL kernels, `5/5` STC verified, `0` warnings | In-browser WASM `ML-KEM-768` + `ML-DSA-65` verified |
| **Encryption Overhead & PRNG Audit** | `0 B` (`+0.000%`), pure `SHAKE-256` | **`+1 B` (`+0.007%`, `15,161 B` vs `15,162 B`) · Pure `SHAKE-256`** (`0` `SplitMix64`) | `35.94 dB → 11.99 dB` wrong-key, `0` parse errors |
| **Reproducibility & Unit Tests** | Committed checkpoint, `24/24` pass | **Committed [`rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt) (`12.4 MiB`)**, `24/24` pass | Reproducible out-of-the-box |

---

## Measured 5-Codec Real-Video Comparison (v2.0 — 4 Held-Out Clips × 32 Frames, `results.json`)

| Codec | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | Equal-PSNR BPP vs. AV1 | BD-Rate vs. SVT-AV1 (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit, CRF `58–24`) | `0.0279 – 0.3740` | `29.41 – 36.43` | `0.9386 – 0.9889` | `67.6 – 99.1` | `1.00×` (anchor) | `0.0%` |
| **VP9** (`libvpx-vp9`, `cpu-used 4`, CRF `57–23`) | `0.0441 – 0.5431` | `29.30 – 37.36` | `0.9396 – 0.9895` | `69.3 – 98.9` | `1.30×` | `+30.4%` |
| **x265 / HEVC** (`medium`, 10-bit, CRF `40–22`) | `0.0211 – 0.2676` | `27.30 – 34.83` | `0.9028 – 0.9847` | `51.1 – 97.9` | `1.45×` | `+45.3%` |
| **x264 / H.264** (`medium`, CRF `40–22`) | `0.0259 – 0.2875` | `26.59 – 34.85` | `0.8840 – 0.9849` | `44.5 – 98.1` | `1.68×` | `+68.5%` |
| **Resoa-V1 v2.0** (`68.7k` synth + 4-grp offset + PQC + 128/128 STC) | `0.1634 – 0.7208` | `29.54 – 35.15` | `0.9559 – 0.9878` | `71.5 – 97.9` | **`4.06×`** | **`+304.7%`** (`+268.3%` VMAF) |

---

## Preprint, Interactive WebGPU Demo & Verified Artifacts

- **Live Browser WebGPU + WASM SIMD Player (GitHub Pages):** https://resoajoe.github.io/rv1/ ([docs/index.html](docs/index.html))
- **Committed Unified Checkpoint (Reproducible):** [checkpoints/rv1_v17_unified.pt](checkpoints/rv1_v17_unified.pt)
- **Physical Jetson AGX Orin Readout & Profiler:** [paper/benchmarks/results_jetson_orin_4k.json](paper/benchmarks/results_jetson_orin_4k.json) · [scripts/profile_decode_4k.py](scripts/profile_decode_4k.py) · [scripts/run_jetson_orin_4k_benchmark.sh](scripts/run_jetson_orin_4k_benchmark.sh)
- **Typeset Preprint PDF:** [paper/RV1_Paper_Preprint.pdf](paper/RV1_Paper_Preprint.pdf)
- **Formal Bitstream & Cipher Spec:** [SPEC.md](SPEC.md)
- **Measured Empirical Results:** [paper/benchmarks/results.json](paper/benchmarks/results.json)

---

## Quick Start

### 1. Build Native C++17 Multi-Threaded 14-bit rANS + OpenSSL 3.5+ Post-Quantum Library
```bash
# macOS (Apple Silicon + Homebrew OpenSSL 3.5+)
clang++ -O3 -mcpu=native -std=c++17 -pthread -shared -fPIC \
  -I$(brew --prefix openssl@3)/include \
  -L$(brew --prefix openssl@3)/lib \
  -Wl,-rpath,$(brew --prefix openssl@3)/lib \
  runtime/cpp/rv1_core_native.cpp -lcrypto \
  -o runtime/cpp/librv1_native.dylib
```

### 2. Encode, Inspect, Strip (SFU) & Decode Multi-Frame `.rv1` Video Streams via CLI
```bash
python3 python/rv1_cli.py keygen --out-dir keys/
python3 python/rv1_cli.py encode data/test_video/in_to_tree_1080p.mkv -o clip.rv1 \
  --max-frames 32 -q 2.0 --preset balanced \
  --kem-pk keys/mlkem768_pub.key --dsa-sk keys/mldsa65_sec.key --dsa-pk keys/mldsa65_pub.key
python3 python/rv1_cli.py inspect clip.rv1
python3 python/rv1_cli.py sfu-strip clip.rv1 -o clip_sfu.rv1
python3 python/rv1_cli.py decode clip.rv1 -o recon.mp4 --kem-sk keys/mlkem768_sec.key --require-verified
```

### 3. Reproduce Unit Tests, 5-Codec Benchmarks & Jetson AGX Orin 4K Kill-Line Run
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 paper/benchmarks/run_all.py --device mps
python3 paper/benchmarks/make_figures.py

# On physical NVIDIA Jetson AGX Orin (Linux aarch64 CUDA, MAXN mode):
bash scripts/run_jetson_orin_4k_benchmark.sh          # PyTorch FP16 CUDA
bash scripts/run_jetson_orin_4k_benchmark.sh --trt    # TensorRT FP16 CUDA
python3 scripts/profile_decode_4k.py                  # Per-stage CPU/GPU profiler
```

---

## Citation

```bibtex
@software{cox2026rv1,
  author    = {Joe Cox},
  title     = {Resoa-V1 (RV1): A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v2.0.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
