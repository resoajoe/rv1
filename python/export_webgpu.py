"""Export trained Resoa-V1 v1.4 synthesis decoder & client entropy weights to packed WebGPU buffers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rv1_core import LightweightSynthesisDecoder, ResoaV1Codec


ENTROPY_FP32_PREFIXES = (
    "hyper.h_s.",
    "hyper.hs_mid.",
    "context.",
    "motion.ms_stage1.",
    "motion.v_log_scale",
    "motion.v_ctx_head.",
    "z_mean",
    "z_log_scale",
    "log_gain_dec",
    "log_gain_v_dec",
)


def _pack_named_tensors(
    items: Iterable[Tuple[str, torch.Tensor]],
    out_bin_path: str,
    out_manifest_path: str,
    dtype: str = "float16",
    fmt_name: str = "rv1_webgpu_weights_v1",
    entropy_fp32: bool = False,
) -> Dict[str, Any]:
    tensors: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    offset = 0
    total_params = 0

    for name, param in items:
        t_dtype = "float32" if (entropy_fp32 and name.startswith(ENTROPY_FP32_PREFIXES)) else dtype
        np_dtype = np.float16 if t_dtype == "float16" else np.float32
        arr = np.ascontiguousarray(param.detach().cpu().numpy().astype(np_dtype))
        total_params += int(arr.size)
        raw_exact = arr.tobytes()
        pad = (4 - (len(raw_exact) % 4)) % 4
        raw = raw_exact + (b"\x00" * pad if pad else b"")
        tensors.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": t_dtype,
                "byteOffset": offset,
                "byteLength": len(raw_exact),
            }
        )
        chunks.append(raw)
        offset += len(raw)

    os.makedirs(os.path.dirname(os.path.abspath(out_bin_path)), exist_ok=True)
    with open(out_bin_path, "wb") as f:
        for ch in chunks:
            f.write(ch)

    manifest = {
        "format": fmt_name,
        "dtype": dtype,
        "totalParameters": total_params,
        "totalBytes": offset,
        "tensors": tensors,
    }
    with open(out_manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def export_decoder_to_webgpu(
    decoder: LightweightSynthesisDecoder,
    out_bin_path: str,
    out_manifest_path: str,
    dtype: str = "float16",
) -> Dict[str, Any]:
    """Pack synthesis decoder weights into 4-byte-aligned binary buffer + JSON manifest."""
    return _pack_named_tensors(
        decoder.state_dict().items(), out_bin_path, out_manifest_path, dtype=dtype, fmt_name="rv1_webgpu_weights_v1"
    )


def export_full_client_to_webgpu(
    codec: ResoaV1Codec,
    out_bin_path: str,
    out_manifest_path: str,
    dtype: str = "float16",
) -> Dict[str, Any]:
    """Pack all client-side entropy, motion-decode, variable-rate gain & synthesis weights for browser .rv1 decoding."""
    client_prefixes = (
        "decoder.",
        "detail_predictor.",
        "post_fuse.",
        "hyper.h_s.",
        "hyper.hs_mid.",
        "context.",
        "motion.ms_stage1.",
        "motion.ms_stage2.",
        "motion.warp_refine.",
        "motion.tcm_ent_proj.",
        "motion.tcm_offset_head.",
        "motion.tcm_base_head.",
        "motion.v_log_scale",
        "motion.v_ctx_head.",
        "z_mean",
        "z_log_scale",
        "log_gain_dec",
        "log_gain_v_dec",
    )
    selected = [(k, v) for k, v in codec.state_dict().items() if k.startswith(client_prefixes)]
    return _pack_named_tensors(
        selected, out_bin_path, out_manifest_path, dtype=dtype, fmt_name="rv1_webgpu_client_v16", entropy_fp32=True
    )


def main():
    parser = argparse.ArgumentParser(description="Export RV1 v1.4 weights for WebGPU")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to ResoaV1Codec .pt checkpoint")
    parser.add_argument("--out-dir", type=str, default="runtime/webgpu/weights")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    args = parser.parse_args()

    codec = ResoaV1Codec()
    if args.checkpoint and os.path.exists(args.checkpoint):
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        codec.load_state_dict(state["model"] if "model" in state else state)

    out_bin = os.path.join(args.out_dir, f"rv1_decoder_{args.dtype}.bin")
    out_json = os.path.join(args.out_dir, f"rv1_decoder_{args.dtype}.json")
    manifest = export_decoder_to_webgpu(codec.decoder, out_bin, out_json, dtype=args.dtype)

    cli_bin = os.path.join(args.out_dir, f"rv1_client_{args.dtype}.bin")
    cli_json = os.path.join(args.out_dir, f"rv1_client_{args.dtype}.json")
    cli_manifest = export_full_client_to_webgpu(codec, cli_bin, cli_json, dtype=args.dtype)
    print(
        f"Exported {manifest['totalParameters']:,} synthesis decoder params ({manifest['totalBytes']:,} B) -> {out_bin}\n"
        f"Exported {cli_manifest['totalParameters']:,} full client params ({cli_manifest['totalBytes']:,} B) -> {cli_bin}"
    )


if __name__ == "__main__":
    main()
