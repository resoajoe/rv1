"""
Generate self-contained WebGPU browser demo assets in docs/ from the trained unified RV1 v1.4 checkpoint.

Produces:
  - docs/webgpu/{rv1_decode.wgsl, rv1_bitstream_web.js, rv1_player.js, rv1_client_float16.bin, rv1_client_float16.json}
  - docs/assets/demo_frame.rv1  (real held-out Xiph camera frame encoded as v1.4 NAL w/ ML-KEM-768 + ML-DSA-65 STC)
  - docs/assets/demo_orig.png   (ground-truth RGB reference for live browser PSNR & split comparison)
  - docs/assets/demo_meta.json  (authorized master_secret hex, SHA3-256 digest, ML-DSA-65 signature & public key)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "python"))

from export_webgpu import export_decoder_to_webgpu, export_full_client_to_webgpu
from rv1_bitstream import decode_nal_to_frame, encode_frame_to_nal, strip_detail_layer_sfu
from rv1_core import ResoaV1Codec
from rv1_dataset import generate_natural_clip
from rv1_native import mldsa65_keygen, mlkem768_keygen


def load_demo_frame(test_video_dir: str, height: int = 576, width: int = 1024) -> tuple[np.ndarray, str]:
    videos = sorted(glob.glob(os.path.join(test_video_dir, "*.mkv")))
    if videos:
        # Pick in_to_tree_1080p.mkv (rich foliage + castle detail) if present
        chosen = next((p for p in videos if "in_to_tree" in os.path.basename(p)), videos[0])
        cap = cv2.VideoCapture(chosen)
        ok, bgr = cap.read()
        cap.release()
        if ok:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if (rgb.shape[0], rgb.shape[1]) != (height, width):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, os.path.basename(chosen)
    return generate_natural_clip(1, height, width, seed=2027)[0], "synthetic_fallback"


def main():
    parser = argparse.ArgumentParser(description="Build standalone WebGPU .rv1 browser demo bundle in docs/")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(ROOT_DIR, "checkpoints", "rv1_q3_high.pt"))
    parser.add_argument("--test-video-dir", type=str, default=os.path.join(ROOT_DIR, "data", "test_video"))
    parser.add_argument("--docs-dir", type=str, default=os.path.join(ROOT_DIR, "docs"))
    parser.add_argument("--q-level", type=float, default=2.70)
    parser.add_argument("--detail-step", type=float, default=0.055)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = ResoaV1Codec()
    codec.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    # Round-trip weights through FP16 so exported FP16 browser weights match encoder entropy tables bit-for-bit!
    codec = codec.half().float().eval()

    webgpu_dst = os.path.join(args.docs_dir, "webgpu")
    assets_dst = os.path.join(args.docs_dir, "assets")
    os.makedirs(webgpu_dst, exist_ok=True)
    os.makedirs(assets_dst, exist_ok=True)

    # 1. Export FP16 weights to runtime/webgpu/weights and docs/webgpu
    rt_weights = os.path.join(ROOT_DIR, "runtime", "webgpu", "weights")
    os.makedirs(rt_weights, exist_ok=True)
    export_decoder_to_webgpu(
        codec.decoder,
        os.path.join(rt_weights, "rv1_decoder_float16.bin"),
        os.path.join(rt_weights, "rv1_decoder_float16.json"),
        dtype="float16",
    )
    cli_manifest = export_full_client_to_webgpu(
        codec,
        os.path.join(rt_weights, "rv1_client_float16.bin"),
        os.path.join(rt_weights, "rv1_client_float16.json"),
        dtype="float16",
    )

    for fname in ("rv1_decode.wgsl", "rv1_bitstream_web.js", "rv1_player.js"):
        shutil.copy2(os.path.join(ROOT_DIR, "runtime", "webgpu", fname), os.path.join(webgpu_dst, fname))
    for wname in ("rv1_client_float16.bin", "rv1_client_float16.json", "rv1_decoder_float16.bin", "rv1_decoder_float16.json"):
        shutil.copy2(os.path.join(rt_weights, wname), os.path.join(webgpu_dst, wname))

    # 2. Encode real held-out Xiph camera frame into binary .rv1 v1.4 packet with ML-KEM-768 + ML-DSA-65 STC
    frame_chw, source_name = load_demo_frame(args.test_video_dir, height=576, width=1024)
    frame_t = torch.from_numpy(frame_chw).unsqueeze(0)
    kem_pk, kem_sk = mlkem768_keygen()
    dsa_pk, dsa_sk = mldsa65_keygen()

    nal, _, tel = encode_frame_to_nal(
        codec,
        frame_t,
        gop_id=1,
        frame_idx=0,
        detail_step=args.detail_step,
        include_detail=True,
        pqc_kem_pk=kem_pk,
        pqc_dsa_sk=dsa_sk,
        q_level=args.q_level,
    )
    dec = decode_nal_to_frame(codec, nal, pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
    assert dec["provenance_verified"] is True, "Demo NAL provenance verification failed!"
    nal_sfu = strip_detail_layer_sfu(nal)

    rec_np = dec["rgb_hat"][0].numpy()
    mse = float(np.mean((frame_chw.astype(np.float64) - rec_np.astype(np.float64)) ** 2))
    psnr_db = 10.0 * np.log10(1.0 / max(mse, 1e-12))

    nal_path = os.path.join(assets_dst, "demo_frame.rv1")
    with open(nal_path, "wb") as f:
        f.write(nal)

    orig_bgr = cv2.cvtColor(np.clip(np.rint(frame_chw.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(assets_dst, "demo_orig.png"), orig_bgr)

    meta = {
        "version": "1.4.0",
        "sourceClip": source_name,
        "width": 1024,
        "height": 576,
        "qLevel": round(float(dec["q_level"]), 4),
        "detailStep": args.detail_step,
        "nalBytes": len(nal),
        "sfuBaseBytes": len(nal_sfu),
        "bpp": round((len(nal) * 8.0) / (1024 * 576), 4),
        "sfuBpp": round((len(nal_sfu) * 8.0) / (1024 * 576), 4),
        "pythonPsnrDb": round(float(psnr_db), 2),
        "decoderSynthesisParams": 71824,
        "clientTotalParams": cli_manifest["totalParameters"],
        "masterSecretHex": tel["master_secret"].hex(),
        "provenanceDigestHex": tel["provenance_digest"].hex(),
        "mldsa65SignatureHex": dec["stc_payload"].hex(),
        "mldsa65PublicKeyHex": dsa_pk.hex(),
        "segments": {
            "headerAndKemBytes": tel["header_bytes"],
            "hyperpriorBytes": tel["seg_hyper_bytes"],
            "scCharmWf1Wf2Bytes": tel["seg_anchor_bytes"],
            "scCharmWf3Bytes": tel["seg_non_anchor_bytes"],
            "detail2dRansBytes": tel["seg_detail_bytes"],
        },
    }
    meta_path = os.path.join(assets_dst, "demo_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[RV1 WebGPU Demo] Built {nal_path} ({len(nal):,} B = {meta['bpp']:.4f} bpp, "
        f"SFU={len(nal_sfu):,} B, PSNR={meta['pythonPsnrDb']:.2f} dB, STC=VERIFIED)"
    )


if __name__ == "__main__":
    main()
