"""
Generate self-contained Multi-Frame WebGPU browser demo assets in docs/ from the trained unified RV1 v1.5 checkpoint.

Produces:
  - docs/webgpu/{rv1_decode.wgsl, rv1_bitstream_web.js, rv1_player.js, rv1_client_float16.bin, rv1_client_float16.json}
  - docs/assets/demo_clip.rv1   (8-frame real held-out Xiph camera video clip muxed as seekable `RV1V` container
                                 with keyframe ML-KEM-768 + ML-DSA-65 [3,309 B] & P-frame 32-byte Merkle STC tags)
  - docs/assets/demo_frame.rv1  (Frame-0 standalone `.rv1` NAL for single-frame compatibility)
  - docs/assets/demo_orig.png   (Frame-0 ground-truth RGB reference for live browser PSNR & reference toggle)
  - docs/assets/demo_meta.json  (stream telemetry, cryptographic verification metadata, and per-frame GOP stats)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "python"))

from export_webgpu import export_decoder_to_webgpu, export_full_client_to_webgpu
from rv1_bitstream import (
    FRAME_INTRA,
    decode_nal_to_frame,
    decode_rv1_container,
    encode_video_to_rv1_container,
    strip_container_detail_sfu,
    strip_detail_layer_sfu,
    unpack_rv1_container,
)
from rv1_core import ResoaV1Codec
from rv1_dataset import generate_natural_clip
from rv1_native import mldsa65_keygen, mlkem768_keygen


def load_demo_clip(
    test_video_dir: str, num_frames: int = 8, stride: int = 2, height: int = 576, width: int = 1024
) -> tuple[np.ndarray, str]:
    videos = sorted(glob.glob(os.path.join(test_video_dir, "*.mkv")))
    if videos:
        chosen = next((p for p in videos if "in_to_tree" in os.path.basename(p)), videos[0])
        cap = cv2.VideoCapture(chosen)
        raw_frames = []
        need_raw = (num_frames - 1) * stride + 1
        while len(raw_frames) < need_raw:
            ok, bgr = cap.read()
            if not ok:
                break
            raw_frames.append(bgr)
        cap.release()
        sampled = raw_frames[::stride][:num_frames]
        if len(sampled) == num_frames:
            out = []
            for bgr in sampled:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if (rgb.shape[0], rgb.shape[1]) != (height, width):
                    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                out.append(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
            return np.stack(out, axis=0), os.path.basename(chosen)
    return generate_natural_clip(num_frames, height, width, seed=2027), "synthetic_fallback"


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def main():
    parser = argparse.ArgumentParser(description="Build standalone Multi-Frame WebGPU .rv1 browser demo in docs/")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(ROOT_DIR, "checkpoints", "rv1_v17_unified.pt"))
    parser.add_argument("--test-video-dir", type=str, default=os.path.join(ROOT_DIR, "data", "test_video"))
    parser.add_argument("--docs-dir", type=str, default=os.path.join(ROOT_DIR, "docs"))
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--q-level", type=float, default=2.35)
    parser.add_argument("--detail-step", type=float, default=0.064)
    parser.add_argument("--rdo-steps", type=int, default=2)
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(ROOT_DIR, "checkpoints", "rv1_v15_unified.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(ROOT_DIR, "checkpoints", "rv1_q3_high.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    codec = ResoaV1Codec()
    codec.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)
    # Keep entropy-path weights in exact FP32 for cross-GPU deterministic rANS interop; round-trip recon path to FP16
    codec = codec.float().eval()
    for mod in (
        codec.decoder,
        codec.post_fuse,
        codec.detail_predictor,
        codec.motion.ms_stage2,
        codec.motion.warp_refine,
        codec.motion.tcm_base_head,
        codec.motion.tcm_offset_head,
    ):
        mod.half().float()

    webgpu_dst = os.path.join(args.docs_dir, "webgpu")
    assets_dst = os.path.join(args.docs_dir, "assets")
    os.makedirs(webgpu_dst, exist_ok=True)
    os.makedirs(assets_dst, exist_ok=True)

    # 1. Export FP16 weights to runtime/webgpu/weights and docs/webgpu
    rt_weights = os.path.join(ROOT_DIR, "runtime", "webgpu", "weights")
    os.makedirs(rt_weights, exist_ok=True)
    dec_manifest = export_decoder_to_webgpu(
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

    for fname in ("rv1_decode.wgsl", "rv1_bitstream_web.js", "rv1_player.js", "rv1_wasm_simd.wasm"):
        src_p = os.path.join(ROOT_DIR, "runtime", "webgpu", fname)
        if os.path.exists(src_p):
            shutil.copy2(src_p, os.path.join(webgpu_dst, fname))
    for wname in ("rv1_client_float16.bin", "rv1_client_float16.json", "rv1_decoder_float16.bin", "rv1_decoder_float16.json"):
        shutil.copy2(os.path.join(rt_weights, wname), os.path.join(webgpu_dst, wname))

    # 2. Encode real held-out 8-frame Xiph camera sequence into seekable RV1V v1.5 container
    H, W = 576, 1024
    clip_tchw, source_name = load_demo_clip(args.test_video_dir, num_frames=args.num_frames, stride=2, height=H, width=W)
    T = clip_tchw.shape[0]
    kem_pk, kem_sk = mlkem768_keygen()
    dsa_pk, dsa_sk = mldsa65_keygen()

    clip_bytes, tels = encode_video_to_rv1_container(
        codec,
        clip_tchw,
        q_base=args.q_level,
        detail_step_base=args.detail_step,
        gop_size=32,
        fps_num=12,
        fps_den=1,
        pqc_kem_pk=kem_pk,
        pqc_dsa_sk=dsa_sk,
        pqc_dsa_pk=dsa_pk,
        enable_pframe_stc=True,
        use_rdoq=True,
        rdo_steps=args.rdo_steps,
        metadata={"encoder": "RV1-v1.6.0", "clip": source_name},
    )

    dec_clip = decode_rv1_container(codec, clip_bytes, pqc_kem_sk=kem_sk)
    for rep in dec_clip["reports"]:
        assert rep["provenance_verified"] is True, f"Demo clip frame {rep['index']} failed STC verification!"

    sfu_clip_bytes = strip_container_detail_sfu(clip_bytes, leaf_only=False)
    dec_sfu = decode_rv1_container(codec, sfu_clip_bytes, pqc_kem_sk=kem_sk)

    parsed_clip = unpack_rv1_container(clip_bytes)
    nal0 = parsed_clip["frames"][0]["nal_bytes"]
    dec0 = decode_nal_to_frame(codec, nal0, pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
    nal0_sfu = strip_detail_layer_sfu(nal0)

    frame_psnrs = [round(_psnr(clip_tchw[t], dec_clip["frames_tchw"][t]), 2) for t in range(T)]
    sfu_frame_psnrs = [round(_psnr(clip_tchw[t], dec_sfu["frames_tchw"][t]), 2) for t in range(T)]

    clip_path = os.path.join(assets_dst, "demo_clip.rv1")
    with open(clip_path, "wb") as f:
        f.write(clip_bytes)

    nal0_path = os.path.join(assets_dst, "demo_frame.rv1")
    with open(nal0_path, "wb") as f:
        f.write(nal0)

    orig_bgr = cv2.cvtColor(np.clip(np.rint(clip_tchw[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(assets_dst, "demo_orig.png"), orig_bgr)

    i_bytes = [r["bytes"] for r in dec_clip["reports"] if r["frame_type"] == FRAME_INTRA]
    p_bytes = [r["bytes"] for r in dec_clip["reports"] if r["frame_type"] != FRAME_INTRA]
    ip_ratio = float(np.mean(i_bytes)) / max(1.0, float(np.mean(p_bytes))) if p_bytes else 1.0
    det_prior_params = sum(p.numel() for p in codec.detail_predictor.parameters())

    gop_secrets_hex = {}
    gop_digests_hex = {}
    gop_sigs_hex = {}
    for entry, tel in zip(parsed_clip["frames"], tels):
        if entry["frame_type"] == FRAME_INTRA or entry["frame_idx"] == 0:
            gid_str = str(entry["gop_id"])
            if tel.get("master_secret") is not None:
                gop_secrets_hex[gid_str] = tel["master_secret"].hex()
            if tel.get("provenance_digest") is not None:
                gop_digests_hex[gid_str] = tel["provenance_digest"].hex()
            dec_kf = decode_nal_to_frame(codec, entry["nal_bytes"], pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
            if dec_kf.get("stc_payload") is not None:
                gop_sigs_hex[gid_str] = dec_kf["stc_payload"].hex()

    meta = {
        "version": "1.6.0",
        "sourceClip": source_name,
        "width": W,
        "height": H,
        "numFrames": T,
        "fps": 12,
        "qLevel": round(float(args.q_level), 4),
        "detailStep": args.detail_step,
        "clipBytes": len(clip_bytes),
        "sfuClipBytes": len(sfu_clip_bytes),
        "clipBpp": round((len(clip_bytes) * 8.0) / (T * W * H), 4),
        "sfuClipBpp": round((len(sfu_clip_bytes) * 8.0) / (T * W * H), 4),
        "iToPSizeRatio": round(ip_ratio, 2),
        "nalBytes": len(nal0),
        "sfuBaseBytes": len(nal0_sfu),
        "bpp": round((len(nal0) * 8.0) / (W * H), 4),
        "sfuBpp": round((len(nal0_sfu) * 8.0) / (W * H), 4),
        "pythonPsnrDb": frame_psnrs[0],
        "pythonClipPsnrDb": round(float(np.mean(frame_psnrs)), 2),
        "pythonSfuClipPsnrDb": round(float(np.mean(sfu_frame_psnrs)), 2),
        "framePsnrsDb": frame_psnrs,
        "sfuFramePsnrsDb": sfu_frame_psnrs,
        "decoderSynthesisParams": dec_manifest["totalParameters"],
        "detailPredictorParams": det_prior_params,
        "clientTotalParams": cli_manifest["totalParameters"],
        "masterSecretHex": tels[0]["master_secret"].hex(),
        "mlkem768SecretKeyHex": kem_sk.hex(),
        "provenanceDigestHex": tels[0]["provenance_digest"].hex(),
        "mldsa65SignatureHex": dec0["stc_payload"].hex(),
        "mldsa65PublicKeyHex": dsa_pk.hex(),
        "gopMasterSecretsHex": gop_secrets_hex,
        "gopProvenanceDigestsHex": gop_digests_hex,
        "gopSignaturesHex": gop_sigs_hex,
        "segments": {
            "headerAndKemBytes": tels[0]["header_bytes"],
            "hyperpriorBytes": tels[0]["seg_hyper_bytes"],
            "scCharmWf1Wf2Bytes": tels[0]["seg_anchor_bytes"],
            "scCharmWf3Bytes": tels[0]["seg_non_anchor_bytes"],
            "detail2dRansBytes": tels[0]["seg_detail_bytes"],
        },
    }
    meta_path = os.path.join(assets_dst, "demo_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[RV1 v1.6 WebGPU+WASM Demo] Built {clip_path} ({T} frames, {len(clip_bytes):,} B = {meta['clipBpp']:.4f} bpp, "
        f"I/P ratio={ip_ratio:.2f}x, SFU={len(sfu_clip_bytes):,} B, "
        f"Clip PSNR={meta['pythonClipPsnrDb']:.2f} dB, SFU PSNR={meta['pythonSfuClipPsnrDb']:.2f} dB, "
        f"Merkle+ML-DSA-65 STC={T}/{T} VERIFIED)"
    )


if __name__ == "__main__":
    main()
