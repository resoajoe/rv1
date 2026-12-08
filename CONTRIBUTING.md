# Contributing to Resoa-V1 (RV1)

Thank you for your interest in Resoa-V1 (RV1). Because RV1 is an open-source, patent-unencumbered video codec project, all contributions follow two strict engineering rules:

## 1. Clean-Room Patent Hygiene
- **Do not** submit code implementing patented hybrid-codec primitives (DCT/DST block transforms, QTBT/MTT block partitioning, angular intra-prediction modes, multi-tap sub-pixel FIR motion interpolation filters, deblocking/SAO/ALF loop filters, or CABAC).
- All classical DSP and entropy coding primitives must rely strictly on expired or public-domain prior art (e.g., LeGall 5/3 lifting wavelets, bilinear sampling, 32-bit rANS) or openly licensed neural layers.
- By submitting a pull request, you agree that your contribution is licensed under the Apache License, Version 2.0, including the Additional Patent Non-Assertion Covenant in [LICENSE](LICENSE).

## 2. Verification Requirements
Before opening a pull request, ensure all unit and integration tests pass:

```bash
python3 tests/test_core.py
python3 tests/test_native_and_bitstream.py
```

If you modify `runtime/cpp/rv1_core_native.cpp`, rebuild `librv1_native` and re-run the native PQC & rANS round-trip tests. If you modify `python/rv1_core.py` or `runtime/webgpu/rv1_decode.wgsl`, verify `< 1e-6` numerical parity between PyTorch and WGSL inverse lifting DWT.
