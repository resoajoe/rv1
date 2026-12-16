# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)
[![WebGPU Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2B%20WASM%20SIMD-00b894.svg)](https://resoajoe.github.io/rv1/)

Resoa-V1 (**RV1 v1.6**) is an open-source, clean-room wavelet-conditioned, **unified continuous variable-rate** neural video codec designed to steer clear of contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC; *design intent, not a formal legal opinion*) while integrating **16.0× lower neural decoder GPU memory**, **native NIST FIPS-202/203/204 post-quantum security (`SHAKE-256` + `ML-KEM-768` + `ML-DSA-65`)**, **full-GOP per-frame Wet-Paper Syndrome-Trellis cryptographic provenance**, **zero-transcode SFU spatial layer dropping**, **10-bit `BT.2020-PQ` HDR container signaling**, and a **full-stack WebGPU Compute (`23` WGSL kernels) + freestanding WebAssembly SIMD (`rv1_wasm_simd.wasm`) browser player (`20.04 ms`/frame = `49.9 fps` on Apple Metal-3)** into one binary `.rv1` stream.

---

## Kill-Line Scorecard & Honest Status (v1.6 — Directly Addressing the v1.5 Review)

> **Correction & Methodology Disclosure:** Earlier READMEs (through v1.5) cited an unequal-quality BPP ratio (`~3.0×`), which flattered RV1 by comparing points at different PSNR levels; at **equal quality**, v1.5 needed **`~9.7×`** AV1's bits across a `< 0.5 dB` overlap on 2 clips × 16 frames. Starting in **v1.6**, we retire unequal-quality ratios everywhere and report **exact log-rate interpolated Equal-Quality BPP Ratios and BD-Rate** across **4 strictly held-out 1080p camera clips × full 32-frame GOPs (`128` frames/point)** over a **wide `4.35 dB` PSNR overlap (`29.41–33.76 dB`)** using a **single committed checkpoint** ([`checkpoints/rv1_v16_unified.pt`](checkpoints/rv1_v16_unified.pt)). We also switch 4K decode timing from upscaled 1080p to **true native `3840×2160` 4K UHD camera footage** (`Netflix_Aerial`, `Netflix_BarScene`, `0×` upscaling).

| Question | v1.5 Measured (2 clips × 16f, upscaled 4K) | **v1.6 Measured (4 clips × 32f, native 4K)** | Kill Line / Status |
| :--- | :---: | :---: | :--- |
| **Bits needed vs. SVT-AV1 at EQUAL RGB-PSNR** | `~9.74×` (`+874.0%` BD-Rate, `0.42 dB` overlap) | **`5.59×`** (`4.68×–6.94×`, `+457.7%` BD-Rate, **`4.35 dB` overlap**) | **Under `10×` kill line** (not yet competitive with AV1) |
| **Bits needed vs. SVT-AV1 at EQUAL VMAF / MS-SSIM** | `+710.6%` MS-SSIM BD-Rate | **`4.88×` Equal-VMAF** (`+374.9%`) · **`3.90×` Equal-MS-SSIM** (`+288.0%`) | `28.6`-pt VMAF overlap (`67.7–96.3`) |
| **Native 4K (`3840×2160`) P-frame decode (Apple M3 Max)** | `32.27 ms` *(upscaled 1080p)* | **`37.83 ms` (`26.4 fps`, BarScene) · `38.63 ms` (`25.9 fps`, Aerial)** *(Frame-1 post-I: `48.54 ms`)* | **Over `33.3 ms` on native 4K** (`+4.5–5.3 ms`; real native 4K texture + `SHAKE-256` + `DCVC-TCM`) |
| **Native 4K (`3840×2160`) decode on NVIDIA Jetson AGX Orin** | Not run yet | **Not run yet on physical Orin hardware** | **Pending Orin run** — turnkey CUDA runner included: [`scripts/run_jetson_orin_4k_benchmark.sh`](scripts/run_jetson_orin_4k_benchmark.sh) |
| **Browser WebGPU + WASM SIMD decode (`512×512` GOP)** | `867.1 ms` (JS fallback) | **`20.04 ms`/frame (`49.9 fps`, `43.3×` faster, `2` DPB slots)** | Full in-browser WASM `ML-KEM-768` + `ML-DSA-65` verified |
| **Decoder peak GPU memory (FP16, M3 Max)** | `69.73 MB` @ 4K (`16.0×` vs. Pixel-NN) | **`63.75 MB` @ 4K, `255.0 MB` @ 8K** (`16.0×` vs. `1,020` / `4,080 MB` Pixel-NN) | Holds empirically (`16.0×`) |
| **Encryption overhead & wrong-key degradation** | `-1 B` (`-0.009%`), `SplitMix64` flagged | **`+1 B` (`+0.008%`, `12,509 B` vs `12,510 B`) · Pure `SHAKE-256`** (`11.60 dB` wrong-key, `0` errors) | **Fixed:** `0` `SplitMix64` calls across C++/Py/WASM/JS |
| **Reference-frame multi-thread DPB race & Reproducibility** | Open race; checkpoint gitignored | **Barrier-synchronized race fix** (32-run deterministic test) · **Checkpoint committed in Git** | **Fixed:** [`checkpoints/rv1_v16_unified.pt`](checkpoints/rv1_v16_unified.pt) (`12.5 MiB`) |

---

## Measured 5-Codec Real-Video Comparison (v1.6 — 4 Held-Out Clips × 32 Frames, `results.json`)

> All five codecs were run head-to-head on the exact same **4 strictly held-out 1080p Xiph/SVT camera sequences** (`in_to_tree_1080p`, `pedestrian_area_1080p`, `riverbed_1080p`, `west_wind_easy_1080p` — 100% disjoint from the 18-clip training set) for a **full 32-frame closed GOP** (`T=32, gop_size=32`, `128` frames per rate point @ `1024×576`) on Apple M3 Max (OpenSSL 3.6.3, FFmpeg + `libvmaf`). All five RV1 operating points decode from **one unified committed checkpoint** (`checkpoints/rv1_v16_unified.pt`) with live per-frame Merkle + `ML-DSA-65` STC verification (`128/128` frames verified at every rate point).

| Codec | Actual BPP Range | RGB-PSNR (dB) | MS-SSIM | VMAF | Equal-PSNR BPP vs. AV1 | BD-Rate vs. SVT-AV1 (PSNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVT-AV1 v4.3.0** (`preset 6`, 10-bit, CRF `58–24`) | `0.0279 – 0.3740` | `29.41 – 36.43` | `0.9386 – 0.9889` | `67.6 – 99.1` | `1.00×` (anchor) | `0.0%` |
| **VP9** (`libvpx-vp9`, `cpu-used 4`, CRF `57–23`) | `0.0441 – 0.5431` | `29.30 – 37.36` | `0.9396 – 0.9895` | `69.3 – 98.9` | `1.30×` | `+30.4%` |
| **x265 / HEVC** (`medium`, 10-bit, CRF `40–22`) | `0.0211 – 0.2676` | `27.30 – 34.83` | `0.9028 – 0.9847` | `51.1 – 97.9` | `1.45×` | `+45.3%` |
| **x264 / H.264** (`medium`, CRF `40–22`) | `0.0259 – 0.2875` | `26.59 – 34.85` | `0.8840 – 0.9849` | `44.5 – 98.1` | `1.68×` | `+68.5%` |
| **Resoa-V1 v1.6** (1 unified model + PQC + 128/128 STC) | `0.1771 – 0.6848` | `29.10 – 33.76` | `0.9507 – 0.9849` | `67.7 – 96.3` | **`5.59×`** (`4.68×–6.94×`)* | **`+457.7%`** (`+374.9%` VMAF / `+288.0%` MS-SSIM) |

*\*At equal RGB-PSNR over the `4.35 dB` overlap band (`29.41–33.76 dB`), RV1 v1.6 needs `5.59×` SVT-AV1's bits, `3.96×` VP9's bits, `3.76×` x265's bits, and `3.16×` x264's bits. At equal perceptual quality vs. SVT-AV1, RV1 v1.6 needs `4.88×` at equal VMAF (`67.7–96.3`) and `3.90×` at equal MS-SSIM (`0.9507–0.9849`).*

### What Changed in v1.6 (v1.5 → v1.6 Engineering & Audit Summary)
- **Nearly Halved Equal-Quality Bitrate Gap vs. SVT-AV1 (`~9.74×` → `5.59×` Equal-PSNR; `+710.6%` → `+288.0%` MS-SSIM BD-Rate):**
  - Added **DCVC-TCM Temporal Contextual Memory** (`f_hat` 24-ch $H/8$ synthesis activations warped across causal GOP references with **0 extra synthesis decoder parameters**, keeping `LightweightSynthesisDecoder` at `71,824` params), encoder-only **Semidefinite Latent RDO** (`optimize_latents_rdo`), and expanded single-GPU training from 12 → **18 lossless Xiph 1080p sequences** (`17.4` min on M3 Max).
  - Committed the trained unified checkpoint directly to Git ([`checkpoints/rv1_v16_unified.pt`](checkpoints/rv1_v16_unified.pt), `12.5 MiB`) so anyone can reproduce every number without retraining.
- **Closed Both Open Bugs from the v1.5 Review:**
  - **Multi-Threaded Reference-Frame DPB Stripe Race (`runtime/cpp/rv1_core_native.cpp`):** Separated the in-place `q_detail` DPB update from the 8-thread 3-row sliding-window iDWT loop via a thread-pool barrier; verified bit-identical across 32 consecutive multi-threaded runs (`test_v16_no_splitmix_and_dpb_stripe_race_determinism`).
  - **Eliminated `SplitMix64` 100% Across All 4 Runtimes:** Replaced all non-cryptographic `SplitMix64` mixers in C++, Python, WebAssembly SIMD, and JavaScript with pure NIST FIPS-202 `SHAKE-256` XOF keystreams (`|RV1_Z_FY_V16|`, `|RV1_SIGN_V16|`, `|RV1_TILE_V16|`, `|RV1_STC_COPRIME|`).
- **Full-Stack WebGPU Compute (`23` WGSL Shaders) + Freestanding WASM SIMD Browser Player (`20.04 ms`/frame = `49.9 fps`):**
  - Compiled freestanding [`runtime/webgpu/rv1_wasm_simd.wasm`](runtime/webgpu/rv1_wasm_simd.wasm) (`126.4 KB`) executing `ML-KEM-768` decaps, `ML-DSA-65` public-key signature verification (`1.44 ms` in WASM!), pure `SHAKE-256`, 14-bit rANS, and Wet-Paper Viterbi STC in-browser, paired with `23` WGSL compute shaders, HTTP `206` Range streaming, `O(1)` GOP seeking, `≤ 3`-slot Ring-Buffer DPB eviction (`maxDpbSlotsUsed = 2`), and **10-bit `BT.2020-PQ` HDR** signaling.
- **Honest Remaining Gaps:**
  - RV1 v1.6 is still **`5.59×` less bit-efficient than SVT-AV1** at equal PSNR (`4.88×` at equal VMAF), trained in 17.4 minutes on 18 clips with a `73.3k`-param synthesis stack.
  - On **true native `3840×2160` 4K UHD camera footage** (replacing v1.5's upscaled 1080p), steady-state P-frame decode on Apple M3 Max is **`37.83–38.63 ms` (`25.9–26.4 fps`)**, ~`4.5–5.3 ms` over the `33.3 ms` real-time kill line, and **physical NVIDIA Jetson AGX Orin testing has not been run yet** (ready to execute via `scripts/run_jetson_orin_4k_benchmark.sh`).

---

## Preprint, Interactive WebGPU Demo & Verified Artifacts

- **Live Browser WebGPU + WASM SIMD Player (GitHub Pages):** https://resoajoe.github.io/rv1/ ([docs/index.html](docs/index.html))
- **Committed Unified Checkpoint (Reproducible):** [checkpoints/rv1_v16_unified.pt](checkpoints/rv1_v16_unified.pt)
- **Typeset Preprint PDF:** [paper/RV1_Paper_Preprint.pdf](paper/RV1_Paper_Preprint.pdf)
- **LaTeX Source (IEEE DCC / arXiv):** [paper/rv1_dcc2027.tex](paper/rv1_dcc2027.tex)
- **arXiv Upload Bundle & Metadata:** [paper/rv1_arxiv_submission.tar.gz](paper/rv1_arxiv_submission.tar.gz) · [paper/arxiv_metadata.txt](paper/arxiv_metadata.txt)
- **Formal Bitstream & Cipher Spec:** [SPEC.md](SPEC.md)
- **Measured Empirical Results:** [paper/benchmarks/results.json](paper/benchmarks/results.json) · [checkpoints/train_summary.json](checkpoints/train_summary.json)

---

## Quick Start

### 1. Build Native C++17 Multi-Threaded 14-bit rANS + OpenSSL 3.5+ Post-Quantum Library
```bash
# macOS (Apple Silicon + Homebrew OpenSSL 3.5+)
clang++ -O3 -std=c++17 -pthread -shared -fPIC \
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
python3 paper/benchmarks/benchmark_extra_codecs.py
python3 paper/benchmarks/make_figures.py

# On physical NVIDIA Jetson AGX Orin (Linux aarch64 CUDA):
bash scripts/run_jetson_orin_4k_benchmark.sh
```

---

## Citation

```bibtex
@software{cox2026rv1,
  author    = {Joe Cox},
  title     = {Resoa-V1 (RV1): A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.6.0},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
