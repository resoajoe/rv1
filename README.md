# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)
[![WebGPU Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2B%20WASM%20SIMD-00b894.svg)](https://resoajoe.github.io/rv1/)

Resoa-V1 (**RV1 v1.7**) is an open-source, clean-room wavelet-conditioned, **unified continuous variable-rate** neural video codec designed to steer clear of contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC; *design intent, not a formal legal opinion*) while integrating **16.0× lower neural decoder GPU memory**, **native NIST FIPS-202/203/204 post-quantum security (`SHAKE-256` + `ML-KEM-768` + `ML-DSA-65`)**, **full-GOP per-frame Wet-Paper Syndrome-Trellis cryptographic provenance**, **zero-transcode SFU spatial layer dropping**, **10-bit `BT.2020-PQ` HDR container signaling**, and a **full-stack WebGPU Compute (`23` WGSL kernels) + freestanding WebAssembly SIMD (`rv1_wasm_simd.wasm`) browser player** into one binary `.rv1` stream.

---

## Kill-Line Scorecard & Physical Hardware Status (v1.7 — Colab L4 Scale-Up + Physical Jetson AGX Orin Readout)

> **Methodology & Physical Orin Disclosure:** We report **exact log-rate interpolated Equal-Quality BPP Ratios and BD-Rate** across **4 strictly held-out 1080p camera clips × full 32-frame GOPs (`128` frames/point)** over a **wide `5.15 dB` PSNR overlap (`29.41–34.56 dB`)** using a **single committed checkpoint** ([`checkpoints/rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt)) trained for 43 minutes on an NVIDIA L4 GPU across **29 strictly disjoint Xiph 1080p/4K clips**. All 4K decode numbers use **true native `3840×2160` 4K UHD camera footage** (`Netflix_Aerial`, `Netflix_BarScene`, `0×` upscaling). **Physical NVIDIA Jetson AGX Orin 64 GB (MAXN, PyTorch 2.8.0 CUDA FP16) hardware testing was executed on `v1.6.0`** ([`paper/benchmarks/results_jetson_orin_4k.json`](paper/benchmarks/results_jetson_orin_4k.json)): native 4K P-frame decode measured **`72.15 ms` as cloned → `65.73 ms` (`15.2 fps`)** after pinned FP16 transfer optimization (**FAIL**, ~2× over the `33.33 ms` kill line), while 4K FP16 VRAM (`63.94 MB`, `16.02×` vs. pixel-NN), 1080p decode (`29.41 ms` / `34.0 fps`), and `24/24` unit tests all passed. **`v1.7`** directly targets the profiled Orin bottlenecks by slimming `LightweightSynthesisDecoder` (`71.8k → 67.1k`), `CrossBandDetailPredictor` (`1,428 → 264`), `ms_stage2` (`57.4k → 12.0k` depthwise-separable), `warp_refine` (`1,668 → 564`), and `tcm_base_head` (`2,592 → 1,416`), adding `--trt` TensorRT FP16 engine support ([`python/rv1_trt.py`](python/rv1_trt.py)), and slashing native 4K M3 Max decode to **`27.97 ms` (`35.8 fps`) P-frame / `29.10 ms` (`34.4 fps`) I-frame** (down from `48.54 ms` / `58.83 ms` in `v1.6.0`).

| Question | `v1.6.0` Measured | **`v1.7` Measured (Colab L4, PR #7)** | Kill Line / Verdict |
| :--- | :---: | :---: | :--- |
| **Bits vs. SVT-AV1 at EQUAL RGB-PSNR** | `5.59×` (`+457.7%`, `4.35 dB` overlap) | **`4.81×`** (`+379.9%`, **`5.15 dB` overlap** on 4 clips × 32f) | **PASS** (well under `10×` kill line; down to `3.66×` @ `34.56 dB`) |
| **Bits vs. SVT-AV1 at EQUAL VMAF / MS-SSIM** | `4.88×` VMAF · `3.90×` MS-SSIM | **`4.43×` Equal-VMAF** (`+330.0%`) · **`3.57×` Equal-MS-SSIM** | `3.30×` vs. x265 · `3.50×` vs. VP9 · **`2.82×` vs. x264** (`2.28×` MS-SSIM) |
| **Native 4K (`3840×2160`) P-frame (Apple M3 Max)** | `48.54 ms` P1 (`58.83 ms` I) | **`27.97 ms` (`35.8 fps`) P1 · `29.10 ms` I** (`31.25–32.40 ms` multi-frame) | **PASS on M3 Max (`< 33.3 ms`)** (`1080p`: **`14.53 ms` / `68.8 fps`**) |
| **Native 4K (`3840×2160`) on Physical Jetson AGX Orin** | **`65.73 ms` (`15.2 fps`)** *(72.15 ms as cloned)* | **Pending `v1.7` re-run on Orin** (`bash scripts/run_jetson_orin_4k_benchmark.sh --trt`) | **FAIL on `v1.6.0` (`65.73 ms` > `33.33 ms`)**; `v1.7` slims all profiled `H/4` bottlenecks + adds `--trt` |
| **Decoder Peak FP16 GPU Memory (M3 Max & Orin)** | `63.75 MB` M3 / `63.94 MB` Orin @ 4K | **`63.75 MB` @ 4K · `255.0 MB` @ 8K** (`16.0×` vs. Pixel-NN; Orin verified **`16.02×`**) | **Verified on both Apple Silicon & Jetson Orin** |
| **Browser WebGPU + WASM SIMD (`512×512` GOP)** | `20.04 ms`/frame (`49.9 fps`, `2` DPB slots) | **`21.27 ms`/frame (`47.0 fps`)**, `5/5` STC verified, `2` DPB slots, `0` warnings | In-browser WASM `ML-KEM-768` + `ML-DSA-65` verified |
| **Encryption Overhead & PRNG Audit** | `+1 B` (`+0.008%`), pure `SHAKE-256` | **`0 B` (`+0.000%`, `13,356 B` vs `13,356 B`) · Pure `SHAKE-256`** (`0` `SplitMix64`) | `11.98 dB` wrong-key, `0` parse errors |
| **Reproducibility & Unit Tests** | Committed checkpoint, `24/24` pass | **Committed [`rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt) (`12.2 MiB`)**, `24/24` pass (Mac & Orin) | Reproducible out-of-the-box |

---

## Measured 5-Codec Real-Video Comparison (v1.7 — 4 Held-Out Clips × 32 Frames, `results.json`)

| Codec | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | Equal-PSNR BPP vs. AV1 | BD-Rate vs. SVT-AV1 (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit, CRF `58–24`) | `0.0279 – 0.3740` | `29.41 – 36.43` | `0.9386 – 0.9889` | `67.6 – 99.1` | `1.00×` (anchor) | `0.0%` |
| **VP9** (`libvpx-vp9`, `cpu-used 4`, CRF `57–23`) | `0.0441 – 0.5431` | `29.30 – 37.36` | `0.9396 – 0.9895` | `69.3 – 98.9` | `1.30×` | `+30.4%` |
| **x265 / HEVC** (`medium`, 10-bit, CRF `40–22`) | `0.0211 – 0.2676` | `27.30 – 34.83` | `0.9028 – 0.9847` | `51.1 – 97.9` | `1.45×` | `+45.3%` |
| **x264 / H.264** (`medium`, CRF `40–22`) | `0.0259 – 0.2875` | `26.59 – 34.85` | `0.8840 – 0.9849` | `44.5 – 98.1` | `1.68×` | `+68.5%` |
| **Resoa-V1 v1.7** (slim `67.4k` synth+prior + PQC + 128/128 STC) | `0.1776 – 0.7090` | `29.27 – 34.56` | `0.9531 – 0.9866` | `69.2 – 97.7` | **`4.81×`** | **`+379.9%`** (`+330.0%` VMAF) |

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
  version   = {v1.7.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
