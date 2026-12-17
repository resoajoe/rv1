# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)
[![WebGPU Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2B%20WASM%20SIMD-00b894.svg)](https://resoajoe.github.io/rv1/)

Resoa-V1 (**RV1 v2.1**) is an open-source, clean-room wavelet-conditioned, **unified continuous variable-rate** neural video codec designed to steer clear of contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC; *design intent, not a formal legal opinion*) while integrating **16.0× lower neural decoder GPU memory**, **4-group multi-offset `H/8` warping & feature-domain conditional coding**, **deterministic FP32 cross-GPU entropy interoperability**, **native NIST FIPS-202/203/204 post-quantum security (`SHAKE-256` + `ML-KEM-768` + `ML-DSA-65`)**, **full-GOP per-frame Wet-Paper Syndrome-Trellis cryptographic provenance**, **zero-transcode SFU spatial layer dropping**, **10-bit `BT.2020-PQ` HDR container signaling**, and a **full-stack WebGPU Compute (`24` WGSL kernels) + freestanding WebAssembly SIMD (`rv1_wasm_simd.wasm`) browser player** into one binary `.rv1` stream.

---

## Kill-Line Scorecard & Physical Hardware Status (v2.1 — 208-Clip FineVideo+Xiph + Asymmetric Encoder + Deterministic FP32 Entropy Interop)

> **Methodology & Physical Orin Disclosure:** We report **exact log-rate interpolated Equal-Quality BPP Ratios and BD-Rate** across **4 strictly held-out 1080p camera clips × full 32-frame GOPs (`128` frames/point)** over a **wide `5.48 dB` PSNR overlap (`29.74–35.22 dB`)** using a **single committed checkpoint** ([`checkpoints/rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt)) trained across **208 strictly disjoint real HD/4K clips (`180` HuggingFace `FineVideo` + `28` Xiph HD/4K, warm-started from `68` Xiph scenes)** with asymmetric encoder-only scale-up (`0.00 ms` decode cost). All 4K decode numbers use **true native `3840×2160` 4K UHD camera footage** (`Netflix_Aerial`, `Netflix_BarScene`, `0×` upscaling). **Physical NVIDIA Jetson AGX Orin 64 GB (MAXN, PyTorch 2.8.0 CUDA FP16, TensorRT 10.16) hardware testing was executed on `v1.6.0` and `v1.7.0`** ([`paper/benchmarks/results_jetson_orin_4k.json`](paper/benchmarks/results_jetson_orin_4k.json)): native 4K P-frame decode dropped **`65.73 ms` (`v1.6.0`) → `56.05 ms` PyTorch / `55.89 ms` entropy-safe TRT (`17.9 fps`, `v1.7.0`, FAIL vs. `33.33 ms`)**, while 4K FP16 VRAM (`63.94 MB`, `16.02×` vs. pixel-NN), 1080p decode (`26.14–27.41 ms` / `37.4 fps`), and `24/24` unit tests passed. **`v2.1`** exports entropy-path weights (`hyper.h_s`, `context.*`, `motion.ms_stage1`) in exact `float32` (jumping headless Chrome WebGPU parity from `23.73 → 33.54 dB` at `52.2 fps`), adds the 4kChat live-encoder benchmark ([`scripts/benchmark_live_encoder.py`](scripts/benchmark_live_encoder.py)), and cuts equal-quality bitrate vs. SVT-AV1 from **`9.74×` (`v1.5`) → `5.59×` (`v1.6`) → `4.81×` (`v1.7`) → `4.06×` (`v2.0`) → `3.60×` (`v2.1`)**, breaking **under `2×` vs. H.264 (`x264`)** on both VMAF (`1.99×`) and MS-SSIM (`1.82×`).

| Question | `v2.0.0` Measured | **`v2.1` Measured (PR #9)** | Kill Line / Verdict |
| :--- | :---: | :---: | :--- |
| **Bits vs. SVT-AV1 at EQUAL RGB-PSNR** | `4.06×` (`+304.7%`, `5.61 dB` overlap) | **`3.60×`** (`+258.9%`, **`5.48 dB` overlap** on 4 clips × 32f) | **PASS** (down to **`2.78×`** @ `35.22 dB`; well under `10×` kill line) |
| **Bits vs. SVT-AV1 at EQUAL VMAF / MS-SSIM** | `3.75×` VMAF · `3.07×` MS-SSIM | **`3.28×` Equal-VMAF** (`+225.3%`) · **`2.80×` Equal-MS-SSIM** | **`2.55×` vs. x265 · `2.69×` vs. VP9 · `2.21×` vs. x264** (**`1.99×`** VMAF / **`1.82×`** MS-SSIM) |
| **Native 4K (`3840×2160`) P-frame (Apple M3 Max)** | `28.94 ms` P1 (`28.33 ms` I) | **`31.22 ms` (`32.0 fps`) P1 · `29.36 ms` (`34.1 fps`) I** | **PASS on M3 Max (`< 33.3 ms`)** (`1080p`: **`15.22 ms` / `65.7 fps`**) |
| **Native 4K (`3840×2160`) on Physical Jetson AGX Orin** | `55.89 ms` safe TRT (`v1.7.0`) | **Entropy-safe TRT fix merged** (Orin `v2.1` re-run pending) | **FAIL on Orin `v1.7.0` (`55.89 ms` > `33.33 ms`)**; `1080p`: `26.14 ms` (`37.4 fps`) |
| **Decoder Peak FP16 GPU Memory (M3 Max & Orin)** | `63.75 MB` M3 / `63.94 MB` Orin @ 4K | **`63.75 MB` @ 4K · `255.0 MB` @ 8K** (`16.0×` vs. Pixel-NN; Orin verified **`16.02×`**) | **Verified on both Apple Silicon & Jetson Orin** |
| **Browser WebGPU + WASM SIMD (`512×512` GOP)** | `22.34 ms`/frame (`44.8 fps`) | **`19.15 ms`/frame (`52.2 fps`)**, **`33.54 dB`**, `5/5` STC, `0` warnings | Bit-exact FP32 entropy interop verified |
| **Encryption Overhead & PRNG Audit** | `+1 B` (`+0.007%`), pure `SHAKE-256` | **`+1 B` (`+0.007%`, `15,343 B` vs `15,344 B`) · Pure `SHAKE-256`** (`0` `SplitMix64`) | `36.23 dB → 11.83 dB` wrong-key, `0` parse errors |
| **Reproducibility & Unit Tests** | Committed checkpoint, `24/24` pass | **Committed [`rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt)**, `24/24` pass | Reproducible out-of-the-box |

---

## Measured 5-Codec Real-Video Comparison (v2.1 — 4 Held-Out Clips × 32 Frames, `results.json`)

| Codec | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | Equal-PSNR BPP vs. AV1 | BD-Rate vs. SVT-AV1 (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit, CRF `58–24`) | `0.0279 – 0.3740` | `29.41 – 36.43` | `0.9386 – 0.9889` | `67.6 – 99.1` | `1.00×` (anchor) | `0.0%` |
| **VP9** (`libvpx-vp9`, `cpu-used 4`, CRF `57–23`) | `0.0441 – 0.5431` | `29.30 – 37.36` | `0.9396 – 0.9895` | `69.3 – 98.9` | `1.30×` | `+30.4%` |
| **x265 / HEVC** (`medium`, 10-bit, CRF `40–22`) | `0.0211 – 0.2676` | `27.30 – 34.83` | `0.9028 – 0.9847` | `51.1 – 97.9` | `1.45×` | `+45.3%` |
| **x264 / H.264** (`medium`, CRF `40–22`) | `0.0259 – 0.2875` | `26.59 – 34.85` | `0.8840 – 0.9849` | `44.5 – 98.1` | `1.68×` | `+68.5%` |
| **Resoa-V1 v2.1** (`68.7k` synth + 208-clip FineVideo + PQC + 128/128 STC) | `0.1525 – 0.6783` | `29.74 – 35.22` | `0.9574 – 0.9874` | `73.3 – 98.0` | **`3.60×`** | **`+258.9%`** (`+225.3%` VMAF) |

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
  version   = {v2.1.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
