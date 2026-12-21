# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)
[![WebGPU Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2B%20WASM%20SIMD-00b894.svg)](https://resoajoe.github.io/rv1/)

Resoa-V1 (**RV1 v3.0**) is an open-source, clean-room wavelet-conditioned, **unified continuous variable-rate** neural video codec designed to steer clear of contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC; *design intent, not a formal legal opinion*) while integrating **Low-Delay P (`dt=1`) causal reference coding (`<= 1` DPB slot)**, **temporal-conditioned Wavefront-1 (`wf1_temp_head`) + `H/32` hyperprior refinement (`hs_mid`) + nonlinear `H/4` post-synthesis fusion (`post_fuse`)**, **16.0× lower neural decoder GPU memory**, **deterministic FP32 cross-GPU entropy interoperability**, **native NIST FIPS-202/203/204 post-quantum security (`SHAKE-256` + `ML-KEM-768` + `ML-DSA-65`)**, **full-GOP per-frame Wet-Paper Syndrome-Trellis cryptographic provenance**, **zero-transcode SFU spatial layer dropping**, **10-bit `BT.2020-PQ` HDR container signaling**, and a **full-stack WebGPU Compute (`24` WGSL kernels) + freestanding WebAssembly SIMD (`rv1_wasm_simd.wasm`) browser player** into one binary `.rv1` stream.

---

## Kill-Line Scorecard & Physical Hardware Status (v3.0 — LDP `dt=1` + Temporal WF1 + 378-Clip FineVideo+Xiph)

> **Methodology & Physical Orin Disclosure:** We report **exact log-rate interpolated Equal-Quality BPP Ratios and BD-Rate** across **4 strictly held-out 1080p camera clips × full 32-frame GOPs (`128` frames/point)** over a **wide `5.64 dB` PSNR overlap (`30.20–35.84 dB`)** using a **single committed checkpoint** ([`checkpoints/rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt)) trained on an NVIDIA L4 GPU across **378 strictly disjoint real HD/4K clips (`350` HuggingFace `FineVideo` + `28` Xiph HD/4K)**. All 4K decode numbers use **true native `3840×2160` 4K UHD camera footage** (`Netflix_Aerial`, `Netflix_BarScene`, `0×` upscaling). **Physical NVIDIA Jetson AGX Orin 64 GB (MAXN, PyTorch 2.8.0 CUDA FP16, TensorRT 10.16) hardware testing has been executed on `v1.7.0`, `v2.0.0`, and `v2.1.0`** ([`paper/benchmarks/results_jetson_orin_4k.json`](paper/benchmarks/results_jetson_orin_4k.json)): native 4K P-frame decode measured **`55.89 ms` (`v1.7.0`) → `58.95 ms` (`v2.0.0`) → `59.11 ms` (`v2.1.0`)** with 3 entropy-safe TensorRT engines (`60.32 ms` PyTorch, FAIL vs. `33.33 ms`), while 4K FP16 VRAM (`63.94 MB`, `16.02×` vs. pixel-NN), 1080p P-frame decode (`29.36–29.59 ms`), `24/24` unit tests, `8/8` provenance verification, and bit-exact PyTorch/TRT cross-decode (`34.94 dB` I / `34.08 dB` P across all 4 combos) all passed; the CUDA live-encoder baseline on Orin measured `76.99 ms` (`13.0 fps`) 720p P / `133.95 ms` (`7.5 fps`) 1080p P / `478.34 ms` (`2.1 fps`) 4K P. **`v3.0`** eliminates high-cost `dt=8/16` GOP anchors via strictly causal **Low-Delay P (`dt=1`, `<= 1` DPB slot)**, adds temporal-conditioned WF1 context (`wf1_temp_head`), `H/32` hyperprior refinement (`hs_mid`), and nonlinear `H/4` post-synthesis fusion (`post_fuse`), cutting equal-quality bitrate vs. SVT-AV1 from **`9.74×` (`v1.5`) → `5.59×` (`v1.6`) → `4.81×` (`v1.7`) → `4.06×` (`v2.0`) → `3.60×` (`v2.1`) → `3.24×` (`v3.0`)** — breaking **under `3×` vs. SVT-AV1 on equal-VMAF (`2.96×`)** and reaching **`2.08×` equal-PSNR / `1.83×` equal-VMAF / `1.59×` equal-MS-SSIM vs. H.264 (`x264`)**!

| Question | `v2.1.0` Measured | **`v3.0` Measured (PR #10)** | Kill Line / Verdict |
| :--- | :---: | :---: | :--- |
| **Bits vs. SVT-AV1 at EQUAL RGB-PSNR** | `3.60×` (`+258.9%`, `5.48 dB` overlap) | **`3.24×`** (`+223.4%`, **`5.64 dB` overlap** on 4 clips × 32f) | **PASS** (down to **`2.46×`** @ `35.84 dB`; well under `10×` kill line) |
| **Bits vs. SVT-AV1 at EQUAL VMAF / MS-SSIM** | `3.28×` VMAF · `2.80×` MS-SSIM | **`2.96×` Equal-VMAF** (`+222.5%`) · **`2.34×` Equal-MS-SSIM** | **`2.38×` vs. x265 · `2.50×` vs. VP9 · `2.08×` vs. x264** (**`1.83×`** VMAF / **`1.59×`** MS-SSIM) |
| **Native 4K (`3840×2160`) P-frame (Apple M3 Max)** | `31.22 ms` P1 (`29.36 ms` I) | **`44.09 ms` (`22.7 fps`) P1 · `32.55 ms` (`30.7 fps`) I** | `1080p`: **`19.37 ms` (`51.6 fps`)** P / `12.90 ms` I (`BarScene` 4K: **`0.3035 bpp @ 37.72 dB`**) |
| **Native 4K (`3840×2160`) on Physical Jetson AGX Orin** | `59.11 ms` safe TRT (`v2.1.0`) | **`v2.1.0` verified: `59.11 ms` TRT / `60.32 ms` PyTorch** (`v3.0` pending) | **FAIL on Orin (`59.11 ms` > `33.33 ms`)**; `1080p`: `29.36 ms`, `24/24` tests, `8/8` STC, exact TRT parity |
| **Decoder Peak FP16 GPU Memory (M3 Max & Orin)** | `63.75 MB` M3 / `63.94 MB` Orin @ 4K | **`63.75 MB` @ 4K · `255.0 MB` @ 8K** (`16.0×` vs. Pixel-NN; **`<= 1` DPB slot**) | **Verified on both Apple Silicon & Jetson Orin (`16.02×`)** |
| **Browser WebGPU + WASM SIMD (`512×512` GOP)** | `19.15 ms`/frame (`52.2 fps`), `33.54 dB` | **`23.76 ms`/frame (`42.1 fps`)**, **`33.66 dB`**, **`1` DPB slot**, `5/5` STC, `0` warnings | Bit-exact FP32 entropy interop verified |
| **Encryption Overhead & PRNG Audit** | `+1 B` (`+0.007%`), pure `SHAKE-256` | **`-1 B` (`-0.006%`, `15,661 B` vs `15,660 B`) · Pure `SHAKE-256`** (`0` `SplitMix64`) | `36.31 dB → 11.59 dB` wrong-key, `0` parse errors |
| **Reproducibility & Unit Tests** | Committed checkpoint, `24/24` pass | **Committed [`rv1_v17_unified.pt`](checkpoints/rv1_v17_unified.pt)**, `24/24` pass | Reproducible out-of-the-box |

---

## Measured 5-Codec Real-Video Comparison (v3.0 — 4 Held-Out Clips × 32 Frames, `results.json`)

| Codec | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | Equal-PSNR BPP vs. AV1 | BD-Rate vs. SVT-AV1 (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit, CRF `58–24`) | `0.0279 – 0.3740` | `29.41 – 36.43` | `0.9386 – 0.9889` | `67.6 – 99.1` | `1.00×` (anchor) | `0.0%` |
| **VP9** (`libvpx-vp9`, `cpu-used 4`, CRF `57–23`) | `0.0441 – 0.5431` | `29.30 – 37.36` | `0.9396 – 0.9895` | `69.3 – 98.9` | `1.30×` | `+30.4%` |
| **x265 / HEVC** (`medium`, 10-bit, CRF `40–22`) | `0.0211 – 0.2676` | `27.30 – 34.83` | `0.9028 – 0.9847` | `51.1 – 97.9` | `1.45×` | `+45.3%` |
| **x264 / H.264** (`medium`, CRF `40–22`) | `0.0259 – 0.2875` | `26.59 – 34.85` | `0.8840 – 0.9849` | `44.5 – 98.1` | `1.68×` | `+68.5%` |
| **Resoa-V1 v3.0** (`68.7k` synth + LDP `dt=1` + 378-clip FineVideo + PQC + 128/128 STC) | `0.1573 – 0.7476` | `30.20 – 35.84` | `0.9638 – 0.9892` | `76.8 – 98.6` | **`3.24×`** (`2.96×` VMAF) | **`+223.4%`** (`+222.5%` VMAF) |

---

## Project Outcomes, Tradeoffs & Lessons Learned (`v1.0 → v3.0`)

`v3.0` represents the completed research milestone for the ultra-lightweight (`68.7k`-param `H/16` wavelet-base + scalar Level-1 detail) Resoa-V1 design. Across 11 days and 10 releases, we cut equal-quality bitrate **3.0×** vs. SVT-AV1 (`9.74× → 3.24×` PSNR; **`2.96×` VMAF**; **`1.59×` MS-SSIM / `1.83×` VMAF vs. x264**), verified `16.0×` lower GPU memory on two physical hardware architectures, shipped a live WebGPU + WASM SIMD browser decoder, and ran three follow-up ablations to map the architecture's exact Pareto frontier.

### What Genuinely Held Up (Strengths)
- **16.0× Lower Decoder GPU VRAM + 1 DPB Slot:** Empirically measured at `63.75 MB` (Apple M3 Max) and `63.94 MB` (physical Jetson AGX Orin) at 4K (`255.0 MB` at 8K) vs. `1,020 MB` / `4,080 MB` for a matched pixel-space neural baseline, with `<= 1` active DPB slot under `LDP dt=1`.
- **~0-Bit Native Post-Quantum Encryption:** Real OpenSSL 3.5+ NIST FIPS-203 `ML-KEM-768` + pure FIPS-202 `SHAKE-256` Fisher-Yates selective encryption adds `-1 B` to `0 B` (`~0.00%`) bitrate overhead while collapsing wrong-key decodes from `36.31 dB → 11.59 dB` with `0` syntax errors.
- **Per-Frame Cryptographic Provenance (`128/128` Verified):** Wet-Paper Viterbi STC (`h=7`, `0.000%` BER) embeds `3,309 B` `ML-DSA-65` keyframe signatures and `32 B` P-frame Merkle tags at `2.32–2.46×` lower distortion than naive LSB, detecting mid-GOP tampering across Python, C++, and Chrome.
- **Zero-Transcode SFU Layer Dropping & Full-Stack Browser Playback:** SFU relays strip Segment 3 without decryption or inference; Chrome WebGPU (`24` WGSL kernels) + freestanding WASM SIMD decodes multi-frame `.rv1` GOPs at `42.1 fps` (`33.66 dB`, `1` DPB slot, `0` warnings) with deterministic FP32 entropy interop across Apple Metal-3 and Jetson TensorRT.

### Honest Limitations & Physical Jetson AGX Orin Hardware Readout
- **Not Competitive on Pure Compression:** `v3.0` still requires `3.24×` SVT-AV1's bits (`2.96×` VMAF) and `2.08×` H.264/`x264`'s bits (`1.83×` VMAF, `1.59×` MS-SSIM) on 4 unseen Xiph 1080p clips × 32 frames (not yet full UVG / HEVC Class B 600-frame suites).
- **4K30 Kill Line Missed on Edge Hardware:** Physical Jetson AGX Orin 64 GB (`MAXN`, PyTorch 2.8.0 CUDA FP16, TensorRT 10.16) measured `55.89 ms` (`v1.7.0`) → `58.95 ms` (`v2.0.0`) → **`59.11 ms` (`v2.1.0`, 3 entropy-safe TRT engines; `60.32 ms` PyTorch, FAIL vs. `33.33 ms`)** because `~60%` of 4K frame time is CPU↔GPU rANS wavefront synchronization. `1080p` is real-time (`19.37 ms` / `51.6 fps` on M3 Max; `29.36 ms` / `34.1 fps` on Orin), `24/24` unit tests and `8/8` provenance pass on Orin, and all 4 PyTorch/TRT encode/decode combinations match bit-for-bit (`34.94 dB` I / `34.08 dB` P).
- **Live Encoding Is Not Real-Time:** Single-run Orin CUDA live-encoder baseline (`scripts/benchmark_live_encoder.py`) measured `76.99 ms` (`13.0 fps`) 720p P / `133.95 ms` (`7.5 fps`) 1080p P / `478.34 ms` (`2.1 fps`) 4K P, with no ASIC encoder equivalent to NVENC/VideoToolbox.
- **Patent Hygiene Is Design Intent, Not Legal Clearance:** Avoiding block-hybrid primitives (QTBT, DCT/DST, FIR motion filters, loop filters, CABAC) is an engineering design goal; commercial deployment still requires formal FTO review of learned-compression patents.

### Documented Pareto-Frontier Ablations (Why We Stopped at `v3.0` on `main`)
Three post-`v3.0` multi-hour GPU experiments empirically confirmed that the `68.7k`-param `H/16` wavelet-base + scalar Level-1 detail design has reached its Pareto frontier (`~3.2×` AV1 / `~1.8×` x264 VMAF):

| Experiment (4 Held-Out Clips × 32f) | Equal-PSNR vs. AV1 | Equal-VMAF vs. AV1 | Equal-VMAF / SSIM vs. x264 | 4K M3 Decode | Outcome |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v3.0.0` (`main`, released)** | `3.24×` | `2.96×` | `1.83×` / `1.59×` | **`44.09 ms`** | **Best overall balance (kept on `main`)** |
| `v4.0-deep` (628 clips + 6 deeper ctx blocks) | **`3.17×`** | `2.87×` | `1.79×` / **`1.56×`** | `51.26 ms` | Diminishing returns (`-2.2%` BPP for `+7.2 ms`) |
| `v4.0-arch` (`128ch` / 5-WF / `148k` dec, from scratch) | `5.29×` | `4.71×` | `~2.4×` | `57.86 ms` | `48ch` TCM hit `-65.4%` BD-Rate, but `128ch`/5-WF + no intra curriculum regressed R-D & cut VRAM edge (`16× → 10.7×`) |
| `v3.1` (`H/32` motion ctx + e2e SFU MS-SSIM) | `3.28×` | **`2.86×`** | **`1.78×`** / `1.70×` | `48.41 ms` | Best Equal-VMAF, slight PSNR/SSIM/speed trade |

**Key lesson:** Crossing `< 1.0×` vs. `x264` outright is no longer a hyperparameter or context-depth problem — it requires a fundamentally different **multi-scale `H/2–H/16` DCVC-FM-class neural codec (`10M+` params, `Vimeo-90k` 64k-clip multi-GPU training)**, which trades away RV1's `137 KB` decoder and `16×` VRAM advantage.

### Where RV1 Fits vs. Where It Does Not
- **Do NOT use RV1 as a drop-in replacement** for hardware H.264/HEVC/AV1 in bandwidth-constrained or live 4K video calling today.
- **DO leverage RV1's proven standalone primitives & reference stack:**
  1. Per-GOP **post-quantum E2EE framing (`ML-KEM-768` + `SHAKE-256` KDF)** over standard WebRTC/RTP payloads.
  2. Per-frame **cryptographic provenance (`ML-DSA-65` keyframe signatures + `32 B` Merkle chains)** for tamper-evident calls, journalism, and archival streams.
  3. Reproducible **open-source research baseline** for wavelet-conditioned neural codecs, WebGPU Compute + WASM SIMD browser decoding, and deterministic FP32 cross-GPU entropy interop.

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
  version   = {v3.0.1},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
