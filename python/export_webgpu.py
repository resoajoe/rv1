"""Export trained Resoa-V1 LightweightSynthesisDecoder weights to packed WebGPU binary buffers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rv1_core import LightweightSynthesisDecoder, ResoaV1Codec


def export_decoder_to_webgpu(
    decoder: LightweightSynthesisDecoder,
    out_bin_path: str,
    out_manifest_path: str,
    dtype: str = "float16",
) -> Dict[str, Any]:
    """Pack synthesis decoder weights into 4-byte-aligned binary buffer + JSON manifest."""
    np_dtype = np.float16 if dtype == "float16" else np.float32
    tensors: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    offset = 0

    for name, param in decoder.state_dict().items():
        arr = np.ascontiguousarray(param.detach().cpu().numpy().astype(np_dtype))
        raw = arr.tobytes()
        # Pad to 4-byte boundary for WebGPU GPUBuffer alignment
        pad = (4 - (len(raw) % 4)) % 4
        if pad:
            raw += b"\x00" * pad
        tensors.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": dtype,
                "byteOffset": offset,
                "byteLength": len(arr.tobytes()),
            }
        )
        chunks.append(raw)
        offset += len(raw)

    os.makedirs(os.path.dirname(os.path.abspath(out_bin_path)), exist_ok=True)
    with open(out_bin_path, "wb") as f:
        for ch in chunks:
            f.write(ch)

    manifest = {
        "format": "rv1_webgpu_weights_v1",
        "dtype": dtype,
        "totalParameters": int(sum(p.numel() for p in decoder.parameters())),
        "totalBytes": offset,
        "tensors": tensors,
    }
    with open(out_manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Export RV1 synthesis decoder weights for WebGPU")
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
    print(
        f"Exported {manifest['totalParameters']:,} decoder params "
        f"({manifest['totalBytes']:,} bytes, {args.dtype}) -> {out_bin}"
    )


if __name__ == "__main__":
    main()
