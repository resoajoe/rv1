#!/usr/bin/env python3
"""
Resoa-V1 (RV1) v1.5 Command-Line Encoder, Decoder, Inspector, and Zero-Transcode SFU Tool.

Subcommands:
  - keygen   : Generate NIST FIPS-203 ML-KEM-768 and FIPS-204 ML-DSA-65 keypairs.
  - encode   : Encode an .mp4/.mkv/.y4m video into a seekable `RV1V` (.rv1) stream container.
  - decode   : Decode an `.rv1` stream container (or single NAL) to .mp4/.png and verify STC provenance.
  - inspect  : Display container metadata, O(1) GOP/frame index table, BPP, and I/P compression stats.
  - sfu-strip: Zero-transcode drop Segment 3 (all frames or `--leaf-only`) in < 1 ms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rv1_bitstream import (
    FRAME_ANCHOR_P,
    FRAME_INTRA,
    decode_rv1_container,
    encode_video_to_rv1_container,
    strip_container_detail_sfu,
    unpack_rv1_container,
)
from rv1_core import ResoaV1Codec, compute_gop_hop_depth, is_gop_reference_frame, validate_gop_size
from rv1_native import mldsa65_keygen, mlkem768_keygen


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _q_to_detail_step(q_level: float) -> float:
    q = max(0.0, min(3.0, float(q_level)))
    # Smooth log-linear fit to DEFAULT_RD_SCHEDULE: 0.175 (q=0) -> 0.052 (q=3)
    return 0.175 * ((0.052 / 0.175) ** (q / 3.0))


def _resolve_checkpoint_path(ckpt_path: Optional[str]) -> Optional[str]:
    if ckpt_path is not None:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Specified RV1 checkpoint does not exist: {ckpt_path}")
        return ckpt_path
    ckpt_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")
    for fname in ("rv1_v15_unified.pt", "rv1_v14_unified.pt", "rv1_q3_high.pt", "rv1_q2_medhigh.pt"):
        candidate = os.path.join(ckpt_dir, fname)
        if os.path.isfile(candidate):
            return candidate
    return None


def _load_codec(ckpt_path: Optional[str], device: torch.device, allow_untrained: bool = False) -> ResoaV1Codec:
    resolved = _resolve_checkpoint_path(ckpt_path)
    if resolved is None:
        if not allow_untrained:
            raise FileNotFoundError(
                "No trained RV1 checkpoint found in checkpoints/ (expected rv1_v15_unified.pt). "
                "Train a model with python/rv1_train.py, pass --checkpoint PATH, or pass --allow-untrained for deterministic smoke tests."
            )
        torch.manual_seed(0)
        codec = ResoaV1Codec()
    else:
        codec = ResoaV1Codec()
        state = torch.load(resolved, map_location="cpu", weights_only=True)
        codec.load_state_dict(state["model"] if "model" in state else state)
    codec.to(device).eval()
    return codec


def _read_video_frames(
    path: str, max_frames: int, resize_wh: Optional[Tuple[int, int]] = None
) -> Tuple[np.ndarray, int, int]:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_num = int(round(fps * 1000)) if fps and fps > 1.0 else 30000
    fps_den = 1000
    if abs(fps - round(fps)) < 1e-2 and fps >= 1.0:
        fps_num, fps_den = int(round(fps)), 1

    frames: List[np.ndarray] = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if resize_wh is not None and (rgb.shape[1], rgb.shape[0]) != resize_wh:
            rgb = cv2.resize(rgb, resize_wh, interpolation=cv2.INTER_AREA)
        frames.append(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to read video frames from {path}")
    return np.stack(frames, axis=0), fps_num, fps_den


def _write_video_mp4(frames_tchw: np.ndarray, out_path: str, fps: float) -> None:
    T, _, H, W = frames_tchw.shape
    if out_path.lower().endswith(".png"):
        bgr = cv2.cvtColor(np.clip(np.rint(frames_tchw[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr)
        return
    u8_rgb = np.ascontiguousarray(np.clip(np.rint(frames_tchw.transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8))
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.3f}",
        "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(u8_rgb.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with status {rc}")


def cmd_keygen(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    kem_pk, kem_sk = mlkem768_keygen()
    dsa_pk, dsa_sk = mldsa65_keygen()
    paths = {
        "mlkem768_pub.key": kem_pk,
        "mlkem768_sec.key": kem_sk,
        "mldsa65_pub.key": dsa_pk,
        "mldsa65_sec.key": dsa_sk,
    }
    for fname, data in paths.items():
        fpath = os.path.join(args.out_dir, fname)
        with open(fpath, "wb") as f:
            f.write(data)
        print(f"Wrote {fpath} ({len(data):,} bytes)")


def cmd_encode(args: argparse.Namespace) -> None:
    validate_gop_size(args.gop)
    device = _select_device(args.device)
    codec = _load_codec(args.checkpoint, device, allow_untrained=args.allow_untrained)

    resize_wh = None
    if args.resize:
        w_s, h_s = args.resize.lower().split("x")
        resize_wh = (int(w_s), int(h_s))

    clips, fps_num, fps_den = _read_video_frames(args.input, args.max_frames, resize_wh=resize_wh)
    T, _, H, W = clips.shape

    kem_pk = open(args.kem_pk, "rb").read() if args.kem_pk else None
    dsa_sk = open(args.dsa_sk, "rb").read() if args.dsa_sk else None
    dsa_pk = open(args.dsa_pk, "rb").read() if args.dsa_pk else None

    if args.ephemeral_pqc and kem_pk is None:
        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()
        if args.save_ephemeral_sk:
            with open(args.save_ephemeral_sk, "wb") as f:
                f.write(kem_sk)

    d_step = args.detail_step if args.detail_step is not None else _q_to_detail_step(args.q)
    t0 = time.perf_counter()
    container_bytes, _ = encode_video_to_rv1_container(
        codec,
        clips,
        q_base=args.q,
        detail_step_base=d_step,
        gop_size=args.gop,
        fps_num=fps_num,
        fps_den=fps_den,
        pqc_kem_pk=kem_pk,
        pqc_dsa_sk=dsa_sk,
        pqc_dsa_pk=dsa_pk,
        enable_pframe_stc=not args.no_pframe_stc,
        use_rdoq=not args.no_rdoq,
        metadata={"encoder": "RV1-v1.5", "q_base": round(args.q, 3)},
    )
    dt = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(container_bytes)

    bpp = (len(container_bytes) * 8.0) / (T * H * W)
    kbps = (len(container_bytes) * 8.0 / 1000.0) / (T / (fps_num / max(1, fps_den)))
    print(
        f"[RV1 Encode] {T} frames @ {W}x{H} -> {args.output} ({len(container_bytes):,} B | "
        f"{bpp:.4f} bpp | {kbps:.1f} kbps | {dt:.2f}s)"
    )


def cmd_decode(args: argparse.Namespace) -> None:
    device = _select_device(args.device)
    codec = _load_codec(args.checkpoint, device, allow_untrained=args.allow_untrained)

    stream_bytes = open(args.input, "rb").read()
    kem_sk = open(args.kem_sk, "rb").read() if args.kem_sk else None
    dsa_pk = open(args.dsa_pk, "rb").read() if args.dsa_pk else None

    t0 = time.perf_counter()
    res = decode_rv1_container(codec, stream_bytes, pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
    dt = time.perf_counter() - t0

    info = res["container"]
    reports = res["reports"]
    verified = sum(1 for r in reports if r["provenance_verified"] is True)
    failed = sum(1 for r in reports if r["provenance_verified"] is False)
    if args.output:
        _write_video_mp4(res["frames_tchw"], args.output, info["fps"])

    print(
        f"[RV1 Decode] {info['num_frames']} frames @ {info['width']}x{info['height']} ({info['fps']:.2f} fps) "
        f"in {dt*1000.0:.1f} ms ({info['num_frames']/max(dt,1e-6):.1f} fps) | "
        f"STC Provenance Verified: {verified}/{len(reports)} (Failed: {failed})"
    )
    if failed > 0:
        sys.exit(2)


def cmd_inspect(args: argparse.Namespace) -> None:
    raw = open(args.input, "rb").read()
    info = unpack_rv1_container(raw)
    W, H, T = info["width"], info["height"], info["num_frames"]
    bpp = (len(raw) * 8.0) / max(1, T * H * W)
    print(f"File           : {args.input} ({len(raw):,} bytes)")
    print(f"Format         : {'RV1V Multi-Frame Stream Container' if info['is_container'] else 'RV1 Single-Frame Raw NAL'}")
    print(f"Geometry & FPS : {W}x{H} @ {info['fps']:.3f} fps | Frames={T} | GOP={info['gop_size']} | Base Q={info['default_q']:.2f}")
    print(f"Total Stream   : {bpp:.4f} bpp | Embedded ML-DSA-65 PubKey: {len(info['pqc_dsa_pk']) if info['pqc_dsa_pk'] else 0} B")
    if info["metadata"]:
        print(f"Metadata       : {json.dumps(info['metadata'])}")
    print("-" * 78)
    print(f"{'Idx':>4} {'GOP':>4} {'Frm':>4} {'Ref':>4} {'Hop':>3} {'Type':<9} {'Q':>5} {'Bytes':>9} {'BPP':>8} {'STC':>6}")
    print("-" * 78)
    i_bytes, p_bytes = [], []
    for f in info["frames"]:
        ft = f["frame_type"]
        is_ref = is_gop_reference_frame(f["frame_idx"], info["gop_size"])
        tname = "INTRA-I" if ft == FRAME_INTRA else ("ANCHOR-P" if ft == FRAME_ANCHOR_P else ("REF-P" if is_ref else "LEAF-P"))
        hop = 0 if ft == FRAME_INTRA else compute_gop_hop_depth(f["frame_idx"], info["gop_size"])
        fbpp = (f["length"] * 8.0) / max(1, W * H)
        if ft == FRAME_INTRA:
            i_bytes.append(f["length"])
        else:
            p_bytes.append(f["length"])
        print(
            f"{f['index']:4d} {f['gop_id']:4d} {f['frame_idx']:4d} {f['ref_idx']:4d} {hop:3d} "
            f"{tname:<9} {f['q_level']:5.2f} {f['length']:9,d} {fbpp:8.4f} {f['stc_payload_len']:5d}B"
        )
    if i_bytes and p_bytes:
        ratio = float(np.mean(i_bytes)) / max(1.0, float(np.mean(p_bytes)))
        print("-" * 78)
        print(f"Avg I-frame: {np.mean(i_bytes):,.0f} B | Avg P-frame: {np.mean(p_bytes):,.0f} B | I/P Size Ratio: {ratio:.2f}x")


def cmd_sfu_strip(args: argparse.Namespace) -> None:
    raw = open(args.input, "rb").read()
    t0 = time.perf_counter()
    stripped = strip_container_detail_sfu(raw, leaf_only=args.leaf_only)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    with open(args.output, "wb") as f:
        f.write(stripped)
    saved = (1.0 - len(stripped) / max(1, len(raw))) * 100.0
    print(
        f"[RV1 Zero-Transcode SFU] {len(raw):,} B -> {len(stripped):,} B (-{saved:.1f}% bytes) "
        f"in {dt_ms:.3f} ms -> {args.output}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Resoa-V1 (RV1) v1.5 Video Codec CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("keygen", help="Generate ML-KEM-768 and ML-DSA-65 post-quantum keypairs")
    pk.add_argument("--out-dir", type=str, default="keys")
    pk.set_defaults(func=cmd_keygen)

    pe = sub.add_parser("encode", help="Encode video to seekable .rv1 container")
    pe.add_argument("input", type=str)
    pe.add_argument("-o", "--output", type=str, required=True)
    pe.add_argument("-q", type=float, default=2.0, help="Continuous quality in [0.0, 3.0]")
    pe.add_argument("--detail-step", type=float, default=None)
    pe.add_argument("--gop", type=int, default=32)
    pe.add_argument("--max-frames", type=int, default=32)
    pe.add_argument("--resize", type=str, default=None, help="Optional WxH resize, e.g. 1024x576")
    pe.add_argument("--checkpoint", type=str, default=None)
    pe.add_argument("--allow-untrained", action="store_true", help="Allow deterministic untrained weights for smoke tests")
    pe.add_argument("--device", type=str, default="auto")
    pe.add_argument("--kem-pk", type=str, default=None)
    pe.add_argument("--dsa-sk", type=str, default=None)
    pe.add_argument("--dsa-pk", type=str, default=None)
    pe.add_argument("--ephemeral-pqc", action="store_true", help="Generate ephemeral PQC session & embed ML-DSA-65 pubkey")
    pe.add_argument("--save-ephemeral-sk", type=str, default=None)
    pe.add_argument("--no-pframe-stc", action="store_true")
    pe.add_argument("--no-rdoq", action="store_true")
    pe.set_defaults(func=cmd_encode)

    pd = sub.add_parser("decode", help="Decode .rv1 container or NAL and verify STC provenance")
    pd.add_argument("input", type=str)
    pd.add_argument("-o", "--output", type=str, default=None)
    pd.add_argument("--checkpoint", type=str, default=None)
    pd.add_argument("--allow-untrained", action="store_true", help="Allow deterministic untrained weights for smoke tests")
    pd.add_argument("--device", type=str, default="auto")
    pd.add_argument("--kem-sk", type=str, default=None)
    pd.add_argument("--dsa-pk", type=str, default=None)
    pd.set_defaults(func=cmd_decode)

    pi = sub.add_parser("inspect", help="Inspect .rv1 container frame table and bitrate stats")
    pi.add_argument("input", type=str)
    pi.set_defaults(func=cmd_inspect)

    ps = sub.add_parser("sfu-strip", help="Zero-transcode SFU detail layer drop on .rv1 container")
    ps.add_argument("input", type=str)
    ps.add_argument("-o", "--output", type=str, required=True)
    ps.add_argument("--leaf-only", action="store_true", help="Drop Segment 3 only on non-reference hop-4 leaf P-frames")
    ps.set_defaults(func=cmd_sfu_strip)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
