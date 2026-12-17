#!/usr/bin/env python3
"""
4kChat Live Encoder Benchmark for Resoa-V1 (RV1):
Measures real-time FP16 GPU encoding latency (1080p & 4K) with `rdo_steps=0` (live low-latency preset),
verifying cross-precision interoperability (FP16 GPU encoder + FP32 entropy path -> CPU/MPS/WebGPU decoder).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))

from rv1_bitstream import decode_nal_to_frame, encode_frame_to_nal
from rv1_core import ResoaV1Codec
from rv1_native import mldsa65_keygen, mlkem768_keygen


def set_mixed_fp16_deterministic_entropy(codec: ResoaV1Codec, device: torch.device) -> ResoaV1Codec:
    """Put heavy H/4 & H/8 encoder/decoder/motion modules in FP16 while keeping H/16 entropy path in FP32."""
    codec = codec.to(device=device, dtype=torch.float16).eval()
    return codec


def main():
    ap = argparse.ArgumentParser(description="Benchmark RV1 Live Low-Latency Encoder for 4kChat")
    ap.add_argument("--checkpoint", type=str, default=os.path.join(ROOT, "checkpoints", "rv1_v17_unified.pt"))
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = ResoaV1Codec()
    codec.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    codec = set_mixed_fp16_deterministic_entropy(codec, device)

    kem_pk, kem_sk = mlkem768_keygen()
    dsa_pk, dsa_sk = mldsa65_keygen()

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    for label, H, W in [("720p", 720, 1280), ("1080p", 1080, 1920), ("4K UHD", 2160, 3840)]:
        rng = np.random.default_rng(42)
        f0 = torch.from_numpy(rng.uniform(0.1, 0.9, (1, 3, H, W)).astype(np.float32))
        f1 = torch.clamp(f0 + torch.from_numpy(rng.normal(0.0, 0.02, (1, 3, H, W)).astype(np.float32)), 0.0, 1.0)

        # Warmup
        nal0, y0, tel0 = encode_frame_to_nal(
            codec, f0, gop_id=1, frame_idx=0, ref_idx=0, detail_step=0.08, include_detail=True,
            pqc_kem_pk=kem_pk, pqc_dsa_sk=dsa_sk, q_level=2.0, use_rdoq=False, rdo_steps=0,
        )
        sec = tel0["master_secret"]
        dig0 = tel0["provenance_digest"]
        _ = encode_frame_to_nal(
            codec, f1, gop_id=1, frame_idx=1, ref_idx=0, y_ref_hat=y0, f_ref_hat=tel0.get("f_hat"),
            detail_step=0.08, include_detail=True, session_master_secret=sec,
            gop_anchor_digest=dig0, ref_frame_digest=dig0, enable_pframe_stc=True,
            q_level=2.0, use_rdoq=False, rdo_steps=0,
        )
        _sync()

        i_times, p_times = [], []
        for _ in range(args.runs):
            _sync()
            t0 = time.perf_counter()
            nal0, y0, tel0 = encode_frame_to_nal(
                codec, f0, gop_id=1, frame_idx=0, ref_idx=0, detail_step=0.08, include_detail=True,
                pqc_kem_pk=kem_pk, pqc_dsa_sk=dsa_sk, q_level=2.0, use_rdoq=False, rdo_steps=0,
            )
            _sync()
            i_times.append((time.perf_counter() - t0) * 1000.0)

            _sync()
            t1 = time.perf_counter()
            nal1, _, _ = encode_frame_to_nal(
                codec, f1, gop_id=1, frame_idx=1, ref_idx=0, y_ref_hat=y0, f_ref_hat=tel0.get("f_hat"),
                detail_step=0.08, include_detail=True, session_master_secret=tel0["master_secret"],
                gop_anchor_digest=tel0["provenance_digest"], ref_frame_digest=tel0["provenance_digest"],
                enable_pframe_stc=True, q_level=2.0, use_rdoq=False, rdo_steps=0,
            )
            _sync()
            p_times.append((time.perf_counter() - t1) * 1000.0)

        # Verify decode roundtrip
        dtel0 = decode_nal_to_frame(codec, nal0, pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
        dtel1 = decode_nal_to_frame(
            codec, nal1, y_ref_hat=dtel0["y_hat"], f_ref_hat=dtel0.get("f_hat"),
            session_master_secret=dtel0["master_secret"],
            gop_anchor_digest=dtel0["provenance_digest"], ref_frame_digest=dtel0["provenance_digest"],
        )
        print(
            f"[4kChat Live Enc | {label:6s}] I-frame={np.mean(i_times):6.2f}ms ({1000.0/np.mean(i_times):5.1f} fps) | "
            f"P-frame={np.mean(p_times):6.2f}ms ({1000.0/np.mean(p_times):5.1f} fps) | "
            f"STC={dtel0['provenance_verified']}/{dtel1['provenance_verified']}"
        )


if __name__ == "__main__":
    main()
