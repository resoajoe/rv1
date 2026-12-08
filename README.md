# Resoa-V1 (RV1)

**A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming**

[![License: Apache-2.0 + Patent Grant](https://img.shields.io/badge/License-Apache%202.0%20%2B%20Patent%20Grant-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963985.svg)](https://doi.org/10.5281/zenodo.24963985)

Resoa-V1 (**RV1**) is an open-source, clean-room neural video codec engineered to avoid contested block-hybrid codec primitives (QTBT block splits, DCT/DST, sub-pixel FIR interpolation filters, loop filters, CABAC) while bringing three first-class capabilities into a single 4K/8K bitstream:

1. **16.0× Lower 4K/8K Activation VRAM + Zero-Transcode SFU Scaling:** A deterministic 2-level LeGall 5/3 lifting wavelet front-end isolates neural synthesis (`123,728` parameters; `247.5 KB` FP16) strictly to the `H/4 × W/4` base band (`173.8 MB` FP16 activations at 4K, `695.3 MB` at 8K vs. `2.78 GB` / `11.12 GB` for pixel-space neural decoders). Truncating Segment 3 at an SFU downgrades 8K→4K or 4K→1080p instantly (`58.0%–73.0%` bitrate reduction) with zero decryption or GPU decode.
2. **Native Post-Quantum Security (0.000% Selective Encryption Overhead):** NIST FIPS-203 **ML-KEM-768** key exchange (`0.031 ms` encaps / `0.086 ms` decaps via OpenSSL 3.6.3) paired with a measure-preserving, format-compliant selective cipher (`+0.000%` rANS bitrate overhead, `0` parser errors on wrong-key decode, collapsing visual fidelity from `30.26 dB / 0.9542 MS-SSIM` to `6.18 dB / 0.0952 MS-SSIM`).
3. **Wet-Paper Syndrome-Trellis Frame Provenance:** LL1-conditioned Viterbi Syndrome-Trellis Codes (`h = 7, w = 10`) embed full `3,309`-byte NIST FIPS-204 **ML-DSA-65** cryptographic signatures (`0.533 ms` sign / `0.092 ms` verify) directly inside quantized Level-1 wavelet detail coefficients at `0.000%` BER, requiring zero wet/dry mask side information and incurring `1.87×` lower PSNR degradation than naive LSB (`0.370 dB` vs. `0.692 dB` at `1.59 Mbps @ 4K60`).

---

## Preprint & Specification

- **Typeset Preprint PDF:** [paper/RV1_Paper_Preprint.pdf](paper/RV1_Paper_Preprint.pdf)
- **LaTeX Source (IEEE DCC / arXiv):** [paper/rv1_dcc2027.tex](paper/rv1_dcc2027.tex)
- **Standalone Abstract:** [paper/ABSTRACT.md](paper/ABSTRACT.md)
- **Formal Bitstream & Math Spec:** [SPEC.md](SPEC.md)
- **Measured Results JSON:** [paper/benchmarks/results.json](paper/benchmarks/results.json)

---

## Measured Benchmark Highlights (Apple M3 Max, OpenSSL 3.6.3, SVT-AV1 v4.3.0)

| Metric | Measured Result |
| :--- | :--- |
| Synthesis Decoder Size | `123,728` parameters (`247,456` bytes FP16) |
| 1080p / 4K / 8K FP16 Activation VRAM | `46.0 MB` / `173.8 MB` / `695.3 MB` (**16.0×** reduction vs. pixel-space NN) |
| M3 Max MPS GPU Decode Latency | `5.47 ms` (182.9 fps) @ 1080p · `19.06 ms` (52.5 fps) @ 4K · `77.44 ms` (12.9 fps) @ 8K |
| FIPS-203 `ML-KEM-768` Latency | `0.031 ms` encaps · `0.086 ms` decaps (`3.32e-5` bpp @ 4K GOP-32) |
| FIPS-204 `ML-DSA-65` Latency | `0.533 ms` sign · `0.092 ms` verify (`3,309` B signature) |
| Selective Encryption rANS Overhead | **+0.000%** (`14,073 B` plaintext vs. `14,073 B` encrypted) |
| Wrong-Key Format-Compliant Decode | `0` parse errors · `6.18 dB` PSNR · `0.0952` MS-SSIM (vs. `30.26 dB` / `0.9542` auth) |
| 4K Wet-Paper STC (`3,309 B` ML-DSA-65) | `0.000%` BER · `2.64` bits/flip · `0.370 dB` ΔPSNR (vs. `0.692 dB` naive LSB) |
| Zero-Transcode SFU Layer Drop | **58.0%–73.0%** instant bitrate savings (no entropy/GPU decode) |

> **Honest Tradeoff Note:** The initial reference checkpoints trained in ~10 minutes on a single M3 Max (`0.303–0.814 bpp`, `30.47–31.44 dB` PSNR, `0.9398–0.9557` MS-SSIM) trail mature production SVT-AV1 v4.3.0 in raw compression ratio. Closing that gap requires inter-frame prediction on Level-1 detail subbands and multi-GPU training on Vimeo-90K / BVI-DVC / UVG 4K via `python/rv1_train.py --video-dir`.

---

## Repository Layout

```text
rv1/
├── LICENSE                         # Apache-2.0 + Defensive Patent Non-Assertion Covenant
├── SPEC.md                         # Formal mathematical & binary .rv1 NAL wire specification
├── CONTRIBUTING.md                 # Clean-room patent hygiene & test checklist
├── python/
│   ├── rv1_core.py                 # 2-Level Lifting DWT, 123.7k-param Decoder, Motion, Checkerboard, PQC Cipher
│   ├── rv1_stc.py                  # Filler et al. Wet-Paper Viterbi STC (h=7) + LL1 texture priority + LSB baseline
│   ├── rv1_native.py               # Python ctypes bindings to native C++17 rANS + OpenSSL 3.6+ PQC library
│   ├── rv1_bitstream.py            # End-to-end .rv1 binary NAL encoder, decoder, and SFU layer dropper
│   ├── rv1_dataset.py              # Reproducible natural-spectrum video generator + external UVG/MP4 loader
│   ├── rv1_train.py                # 4-point R-D multi-hop Closed-GOP trainer (MPS / CUDA / CPU)
│   └── export_webgpu.py            # Exports trained decoder weights to packed FP16/FP32 binary buffers
├── runtime/
│   ├── cpp/
│   │   ├── CMakeLists.txt          # Native OpenSSL 3.5+ / liboqs + Emscripten WASM build
│   │   └── rv1_core_native.cpp     # 32-bit O(1)-LUT rANS, sparse detail rANS, ML-KEM-768, ML-DSA-65
│   └── webgpu/
│       ├── rv1_decode.wgsl         # 2-pass depthwise/pointwise + PixelShuffle + exact separable inverse DWT
│       └── rv1_player.js           # WebGPU compute pipeline harness
├── tests/
│   ├── test_core.py                # DWT invertibility, param budget, GOP pyramid, cipher & STC tests
│   └── test_native_and_bitstream.py# Real FIPS-203/204, rANS bit-exactness, .rv1 NAL, SFU drop & wrong-key tests
└── paper/
    ├── ABSTRACT.md                 # Standalone publication abstract
    ├── rv1_dcc2027.tex             # IEEE DCC / arXiv LaTeX manuscript
    ├── rv1_paper.html              # Print-CSS academic layout source
    ├── RV1_Paper_Preprint.pdf      # Rendered publication preprint PDF
    ├── figures/                    # Generated Matplotlib & visual audit figures
    └── benchmarks/
        ├── run_all.py              # Reproducible 6-experiment benchmark suite (SVT-AV1, x265, VMAF)
        ├── make_figures.py         # Figure generator reading results.json
        └── results.json            # Exact measured benchmark outputs
```

---

## Quick Start

### 1. Build Native C++17 rANS + Post-Quantum Library (OpenSSL 3.5+)
```bash
clang++ -O3 -std=c++17 -shared -fPIC \
  -I$(brew --prefix openssl@3)/include \
  -L$(brew --prefix openssl@3)/lib \
  -Wl,-rpath,$(brew --prefix openssl@3)/lib \
  runtime/cpp/rv1_core_native.cpp -lcrypto \
  -o runtime/cpp/librv1_native.dylib
```

### 2. Run Full Verification Suite
```bash
python3 tests/test_core.py
python3 tests/test_native_and_bitstream.py
```

### 3. Train Checkpoints & Reproduce All Paper Results + Figures
```bash
# Train on reproducible natural-spectrum corpus (or pass --video-dir /path/to/uvg4k)
python3 python/rv1_train.py --out-dir checkpoints

# Run all 6 real-bitstream benchmarks & ablations (requires ffmpeg with libsvtav1, libx265, libvmaf)
python3 paper/benchmarks/run_all.py
python3 paper/benchmarks/make_figures.py

# Export WebGPU FP16 decoder weights (247 KB)
python3 python/export_webgpu.py --checkpoint checkpoints/rv1_q3_high.pt
```

---

## Citation

```bibtex
@software{cox2026rv1,
  author    = {Joe Cox},
  title     = {Resoa-V1 (RV1): A Wavelet-Conditioned, Post-Quantum-Native Neural Video Codec with Wet-Paper Syndrome-Trellis Provenance for 4K/8K Streaming},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.1},
  doi       = {10.5281/zenodo.24963985},
  url       = {https://doi.org/10.5281/zenodo.24963985}
}
```
