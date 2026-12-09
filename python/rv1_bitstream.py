"""
Resoa-V1 (RV1) v1.3 Binary NAL Bitstream Encoder, Decoder, and Zero-Transcode SFU Layer Dropper.

v1.3 Architectural, Speed & Cryptographic Upgrades:
  - H/16 latent bottleneck [96, H/16, W/16] + phase-coherent LL1 wavelet motion prediction
  - Persistent C++17 worker pools + GPU-quantized uint8 scale-index checkerboard rANS
  - Fused C++17 full-channel residual sign masking + SHAKE-256 Fisher-Yates hyperprior cipher
  - Motion-bound & GOP-anchor-chained ML-DSA-65 provenance digest + C++17 Viterbi STC (h=7)
  - Chroma-aware (2.0x Cb/Cr) & continuous full-res YCbCr-warped 1-level DWT detail prediction
  - L1-cached 3-row sliding-window ARM NEON 2-level inverse lifting DWT + BT.709 RGB
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import struct
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from rv1_core import (
    ResoaV1Codec,
    decrypt_hyperprior_symbols,
    derive_gop_subkeys,
    encrypt_hyperprior_symbols,
    pad_to_multiple,
    quantize_detail_subbands,
    rgb_to_ycbcr,
    sigmas_to_scale_indices_torch,
)
from rv1_native import (
    inv_dwt_2level_v13_mt,
    mldsa65_sign,
    mldsa65_verify,
    mlkem768_decaps,
    mlkem768_encaps,
    predict_detail_from_ycbcr_ref_mt,
    rans_decode_checkerboard_idx_mt,
    rans_decode_gaussian_mt,
    rans_decode_sparse_mt,
    rans_encode_checkerboard_idx_mt,
    rans_encode_gaussian_mt,
    rans_encode_sparse_mt,
)
from rv1_stc import embed_wet_paper_stc_subbands, extract_wet_paper_stc_subbands

_DETAIL_BG_POOL = ThreadPoolExecutor(max_workers=1)

RV1_MAGIC = b"RV1\x00"
RV1_VERSION = 2  # v1.3 wire version stored in flags bits[7:6]
CHROMA_DETAIL_SCALE = 2.0

FLAG_PQC_HDR = 1 << 0
FLAG_HAS_MOTION = 1 << 1
FLAG_HAS_DETAIL = 1 << 2
FLAG_HAS_STC = 1 << 3
FLAG_DETAIL_INTER = 1 << 4
FLAG_DETAIL_FLOW_WARP = 1 << 5

FRAME_INTRA = 0
FRAME_ANCHOR_P = 1
FRAME_INTER_P = 2

NAL_HDR_FMT = "<4sBBHHHHHHf"  # 22 bytes
NAL_HDR_SIZE = struct.calcsize(NAL_HDR_FMT)
PQC_HDR_SIZE = 1088 + 12  # ML-KEM-768 ciphertext (1088B) + 12B nonce
OFFSET_TBL_FMT = "<5I"  # 20 bytes: hyper, motion, anchor, non_anchor, detail
OFFSET_TBL_SIZE = struct.calcsize(OFFSET_TBL_FMT)


def _compute_provenance_digest(
    gop_id: int,
    frame_idx: int,
    ref_idx: int,
    width: int,
    height: int,
    seg_hyper: bytes,
    seg_motion: bytes,
    seg_anchor: bytes,
    seg_non_anchor: bytes,
    gop_anchor_digest: Optional[bytes] = None,
) -> bytes:
    """
    v1.3 Cryptographically bound provenance digest:
    Authenticates header geometry, GOP anchor chain digest, hyperprior, P-frame motion stream (seg_motion),
    and both checkerboard base residual streams, while remaining invariant under SFU Segment 3 truncation.
    """
    anchor_link = gop_anchor_digest if (gop_anchor_digest is not None and len(gop_anchor_digest) == 32) else (b"\x00" * 32)
    h = hashlib.sha3_256()
    h.update(b"RV1_PROVENANCE_V1_3|")
    h.update(struct.pack("<HHHHH", gop_id, frame_idx, ref_idx, width, height))
    h.update(anchor_link)
    h.update(seg_hyper)
    h.update(seg_motion)
    h.update(seg_anchor)
    h.update(seg_non_anchor)
    return h.digest()


def _quantize_continuous_detail_np(
    detail_9: np.ndarray, step: float, chroma_scale: float = CHROMA_DETAIL_SCALE, deadzone: float = 0.55
) -> np.ndarray:
    """Fast vectorized dead-zone quantization of [9, H/2, W/2] detail or prediction residual."""
    scales = np.array(
        [
            step, step * chroma_scale, step * chroma_scale,
            step, step * chroma_scale, step * chroma_scale,
            step * 1.35, step * 1.35 * chroma_scale, step * 1.35 * chroma_scale,
        ],
        dtype=np.float32,
    )[:, None, None]
    w = detail_9 / scales
    q = np.rint(w)
    q[np.abs(w) < deadzone] = 0.0
    return q.astype(np.int32)


@torch.no_grad()
def encode_frame_to_nal(
    codec: ResoaV1Codec,
    rgb_frame: torch.Tensor,
    gop_id: int = 0,
    frame_idx: int = 0,
    ref_idx: int = 0,
    y_ref_hat: Optional[torch.Tensor] = None,
    q_detail_ref: Optional[np.ndarray] = None,
    ycbcr_ref_hat: Optional[np.ndarray] = None,
    detail_step: float = 0.04,
    include_detail: bool = True,
    pqc_kem_pk: Optional[bytes] = None,
    session_master_secret: Optional[bytes] = None,
    pqc_dsa_sk: Optional[bytes] = None,
    stc_payload_override: Optional[bytes] = None,
    gop_anchor_digest: Optional[bytes] = None,
) -> Tuple[bytes, torch.Tensor, Dict[str, Any]]:
    """
    Encode a single RGB frame [1, 3, H, W] in [0, 1] into a binary RV1 v1.3 NAL packet.
    Returns `(nal_bytes, ll1_hat_ref, telemetry)` (`y_ref_hat` accepts `ll1_hat` [1, 3, H_p/2, W_p/2]).
    """
    codec.eval()
    param = next(codec.parameters())
    device, dtype = param.device, param.dtype
    rgb = rgb_frame.to(device=device, dtype=dtype)
    ycbcr_raw = rgb_to_ycbcr(rgb)
    ycbcr, orig_hw = pad_to_multiple(ycbcr_raw, 128)
    orig_h, orig_w = orig_hw
    pad_h, pad_w = ycbcr.shape[-2], ycbcr.shape[-1]

    # 1. PQC key setup (bits 7..6 = 2-bit RV1 version; bits 5..0 = NAL flags)
    flags = (RV1_VERSION & 0x03) << 6
    pqc_header = b""
    master_secret = session_master_secret
    if pqc_kem_pk is not None:
        ct, ss = mlkem768_encaps(pqc_kem_pk)
        nonce = os.urandom(12)
        pqc_header = ct + nonce
        master_secret = ss
        flags |= FLAG_PQC_HDR

    subkeys = derive_gop_subkeys(master_secret, gop_id) if master_secret is not None else None
    sign_key = subkeys["k_enc"] if subkeys is not None else None
    frame_nonce = (gop_id << 32) | frame_idx

    # 2. 2-Level Lifting DWT
    LL1, LH1, HL1, HH1 = codec.dwt(ycbcr)
    LL2, LH2, HL2, HH2 = codec.dwt(LL1)
    b_t = torch.cat([LL2, LH2, HL2, HH2], dim=1)

    # 3. Phase-Coherent LL1 Wavelet Motion Inter-Prediction or Neutral Intra Prior
    seg_motion = b""
    flow_half: Optional[torch.Tensor] = None
    if y_ref_hat is None:
        frame_type = FRAME_INTRA
        b_pred = codec.motion.neutral_base_prior(b_t.shape, device, dtype)
    else:
        frame_type = FRAME_ANCHOR_P if (frame_idx % 8 == 0) else FRAME_INTER_P
        flags |= FLAG_HAS_MOTION
        ll1_ref_d = y_ref_hat.to(device=device, dtype=dtype)
        v_t = codec.motion.encode(LL1, ll1_ref_d)
        v_int = torch.round(v_t.float()).to(torch.int32).cpu().numpy()[0]
        v_sigma = torch.exp(torch.clamp(codec.motion.v_log_scale.float(), min=-2.2, max=3.6))
        v_sigma_np = v_sigma.expand_as(v_t).cpu().numpy()[0]
        seg_motion = rans_encode_gaussian_mt(v_int, v_sigma_np, num_stripes=4)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=dtype)
        b_pred, flow_half, _ = codec.motion.decode(v_hat, ll1_ref_d, codec.dwt)

    # 4. Analysis on Zero-Centered Wavelet Residual + Fisher-Yates Encrypted Hyperprior
    r_t = codec.encoder(b_t - b_pred)
    z_t = codec.hyper.encode(r_t)
    z_int = torch.round(z_t.float()).to(torch.int32).cpu().numpy()[0]
    z_sigma = torch.exp(torch.clamp(codec.z_log_scale.float(), min=-2.2, max=3.6)).expand_as(z_t).cpu().numpy()[0]
    z_int_wire = encrypt_hyperprior_symbols(z_int, subkeys["k_enc"], frame_idx) if subkeys else z_int
    seg_hyper = rans_encode_gaussian_mt(z_int_wire, z_sigma, num_stripes=4)

    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=dtype)
    phi = codec.hyper.decode(z_hat)

    # 5. 2-Pass Checkerboard Quantization + GPU uint8 Scale Indices + Fused C++ Full-Channel Sign Masking
    anchor_mask, non_anchor_mask = codec.context.get_checkerboard_mask(r_t.shape, device, dtype)

    mu1, sigma1 = codec.context.predict_anchors(phi)
    r_bar_1 = torch.round((r_t - mu1).float()).to(dtype)
    r_hat_1 = (r_bar_1 + mu1) * anchor_mask

    mu2, sigma2 = codec.context.predict_non_anchors(r_hat_1, phi)
    r_bar_2 = torch.round((r_t - mu2).float()).to(dtype)
    r_hat = r_hat_1 + (r_bar_2 + mu2) * non_anchor_mask

    r_bar_full = (r_bar_1 * anchor_mask + r_bar_2 * non_anchor_mask).float().to(torch.int32).cpu().numpy()[0]
    sidx1_np = sigmas_to_scale_indices_torch(sigma1)[0].cpu().numpy()
    sidx2_np = sigmas_to_scale_indices_torch(sigma2)[0].cpu().numpy()

    seg_anchor = rans_encode_checkerboard_idx_mt(
        r_bar_full, sidx1_np, 0, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
    )
    seg_non_anchor = rans_encode_checkerboard_idx_mt(
        r_bar_full, sidx2_np, 1, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
    )

    frame_digest = _compute_provenance_digest(
        gop_id, frame_idx, ref_idx, orig_w, orig_h,
        seg_hyper, seg_motion, seg_anchor, seg_non_anchor, gop_anchor_digest,
    )

    # 6. Chroma-Aware Level-1 Detail + 3-Way Adaptive Intra / Static-Inter / Full-Res YCbCr-Warp + C++ STC
    seg_detail = b""
    stc_stats: Dict[str, float] = {}
    stc_payload_len = 0
    q_detail_out: Optional[np.ndarray] = None
    pred_detail_used: Optional[np.ndarray] = None
    detail_mode = "none"

    if include_detail and detail_step > 0.0:
        flags |= FLAG_HAS_DETAIL
        lh1_np = LH1.float().cpu().numpy()[0]
        hl1_np = HL1.float().cpu().numpy()[0]
        hh1_np = HH1.float().cpu().numpy()[0]
        qLH1, qHL1, qHH1 = quantize_detail_subbands(
            LH1.float(), HL1.float(), HH1.float(), detail_step, chroma_scale=CHROMA_DETAIL_SCALE
        )
        qlh1_np = qLH1.to(torch.int32).cpu().numpy()[0]
        qhl1_np = qHL1.to(torch.int32).cpu().numpy()[0]
        qhh1_np = qHH1.to(torch.int32).cpu().numpy()[0]

        payload_to_embed: Optional[bytes] = None
        if stc_payload_override is not None:
            payload_to_embed = stc_payload_override
        elif pqc_dsa_sk is not None and subkeys is not None:
            payload_to_embed = mldsa65_sign(pqc_dsa_sk, frame_digest)

        c_vec_np = np.array([1.0, CHROMA_DETAIL_SCALE, CHROMA_DETAIL_SCALE], dtype=np.float32)[:, None, None]
        if payload_to_embed is not None and subkeys is not None:
            total_bits_needed = (len(payload_to_embed) + 2) * 8
            if total_bits_needed * 2 <= qlh1_np.size + qhl1_np.size:
                qlh1_np, qhl1_np, stc_stats = embed_wet_paper_stc_subbands(
                    lh1_np / c_vec_np,
                    hl1_np / c_vec_np,
                    qlh1_np,
                    qhl1_np,
                    detail_step,
                    payload_to_embed,
                    subkeys["k_steg"],
                )
                flags |= FLAG_HAS_STC
                stc_payload_len = len(payload_to_embed)

        detail_cat = np.concatenate([qlh1_np, qhl1_np, qhh1_np], axis=0)
        q_detail_out = detail_cat.copy()
        best_wire = detail_cat
        best_cost = int(np.count_nonzero(detail_cat))
        detail_mode = "intra"

        # Evaluate inter-frame detail modes when no STC signature is embedded in this frame
        if stc_payload_len == 0:
            if q_detail_ref is not None and q_detail_ref.shape == detail_cat.shape:
                static_diff = detail_cat - q_detail_ref
                static_cost = int(np.count_nonzero(static_diff))
                if static_cost < best_cost:
                    best_wire = static_diff
                    best_cost = static_cost
                    detail_mode = "inter_static"

            if ycbcr_ref_hat is not None and flow_half is not None and ycbcr_ref_hat.shape == (3, pad_h, pad_w):
                flow_np = flow_half.float().cpu().numpy()[0]
                pred_9 = predict_detail_from_ycbcr_ref_mt(ycbcr_ref_hat, flow_np, pad_h, pad_w, reuse_buffers=False)
                raw_9 = np.concatenate([lh1_np, hl1_np, hh1_np], axis=0)
                q_res = _quantize_continuous_detail_np(raw_9 - pred_9, detail_step, CHROMA_DETAIL_SCALE)
                warp_cost = int(np.count_nonzero(q_res))
                if warp_cost < best_cost:
                    best_wire = q_res
                    best_cost = warp_cost
                    detail_mode = "inter_ycbcr_warp"
                    pred_detail_used = pred_9
                    q_detail_out = q_res.copy()

        if detail_mode == "inter_static":
            flags |= FLAG_DETAIL_INTER
        elif detail_mode == "inter_ycbcr_warp":
            flags |= FLAG_DETAIL_INTER | FLAG_DETAIL_FLOW_WARP

        seg_detail = rans_encode_sparse_mt(
            best_wire, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
        )

    # 7. Reconstruct exact decoder-identical LL1_hat & YCbCr_hat DPB state via C++ NEON iDWT
    b_hat = b_pred + codec.decoder(r_hat)
    b_hat_np = b_hat.float().cpu().numpy()[0]
    _, _, ll1_np, ycbcr_rec_np = inv_dwt_2level_v13_mt(
        b_hat_np,
        q_detail_out if include_detail else None,
        pred_detail_used,
        float(detail_step),
        CHROMA_DETAIL_SCALE,
        pad_h,
        pad_w,
        orig_h,
        orig_w,
        need_half_rgb=False,
        need_ll1=True,
        need_ycbcr_padded=True,
        reuse_buffers=False,
    )
    ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(dtype=dtype).to(device=device)
    q_dpb = q_detail_out

    # 8. Assemble NAL Unit
    header = struct.pack(
        NAL_HDR_FMT,
        RV1_MAGIC,
        flags,
        frame_type,
        gop_id,
        frame_idx,
        ref_idx,
        orig_w,
        orig_h,
        stc_payload_len,
        float(detail_step),
    )
    offsets = struct.pack(
        OFFSET_TBL_FMT,
        len(seg_hyper),
        len(seg_motion),
        len(seg_anchor),
        len(seg_non_anchor),
        len(seg_detail),
    )
    nal_bytes = header + pqc_header + offsets + seg_hyper + seg_motion + seg_anchor + seg_non_anchor + seg_detail

    telemetry = {
        "total_bytes": len(nal_bytes),
        "header_bytes": NAL_HDR_SIZE + len(pqc_header) + OFFSET_TBL_SIZE,
        "seg_hyper_bytes": len(seg_hyper),
        "seg_motion_bytes": len(seg_motion),
        "seg_anchor_bytes": len(seg_anchor),
        "seg_non_anchor_bytes": len(seg_non_anchor),
        "seg_detail_bytes": len(seg_detail),
        "detail_mode": detail_mode,
        "master_secret": master_secret,
        "provenance_digest": frame_digest,
        "stc_stats": stc_stats,
        "stc_payload_len": stc_payload_len,
        "q_detail_hat": q_dpb,
        "ycbcr_hat": ycbcr_rec_np,
    }
    return nal_bytes, ll1_hat_t, telemetry


def strip_detail_layer_sfu(nal_bytes: bytes) -> bytes:
    """Zero-transcode SFU 2x spatial downscale: drops Segment 3 with zero decode/crypto/GPU work."""
    magic, flags, frame_type, gop_id, frame_idx, ref_idx, orig_w, orig_h, stc_len, d_step = struct.unpack_from(
        NAL_HDR_FMT, nal_bytes, 0
    )
    assert magic == RV1_MAGIC, "Invalid RV1 NAL magic"
    pos = NAL_HDR_SIZE
    pqc_hdr = b""
    if flags & FLAG_PQC_HDR:
        pqc_hdr = nal_bytes[pos : pos + PQC_HDR_SIZE]
        pos += PQC_HDR_SIZE
    len_hyper, len_motion, len_anchor, len_non_anchor, _ = struct.unpack_from(OFFSET_TBL_FMT, nal_bytes, pos)
    pos += OFFSET_TBL_SIZE
    keep_payload = nal_bytes[pos : pos + len_hyper + len_motion + len_anchor + len_non_anchor]

    new_flags = flags & ~(FLAG_HAS_DETAIL | FLAG_HAS_STC | FLAG_DETAIL_INTER | FLAG_DETAIL_FLOW_WARP)
    new_hdr = struct.pack(
        NAL_HDR_FMT, magic, new_flags, frame_type, gop_id, frame_idx, ref_idx, orig_w, orig_h, 0, d_step
    )
    new_offsets = struct.pack(OFFSET_TBL_FMT, len_hyper, len_motion, len_anchor, len_non_anchor, 0)
    return new_hdr + pqc_hdr + new_offsets + keep_payload


@torch.no_grad()
def decode_nal_to_frame(
    codec: ResoaV1Codec,
    nal_bytes: bytes,
    y_ref_hat: Optional[torch.Tensor] = None,
    q_detail_ref: Optional[np.ndarray] = None,
    ycbcr_ref_hat: Optional[np.ndarray] = None,
    pqc_kem_sk: Optional[bytes] = None,
    session_master_secret: Optional[bytes] = None,
    pqc_dsa_pk: Optional[bytes] = None,
    gop_anchor_digest: Optional[bytes] = None,
    need_ycbcr_ref: bool = False,
) -> Dict[str, Any]:
    """
    Decode binary RV1 v1.3 NAL unit (supports FP16/FP32 GPU inference, persistent C++17 worker pools,
    GPU uint8 scale-index checkerboard rANS, and L1-cached ARM NEON 2-level inverse lifting DWT).
    """
    t_total_0 = time.perf_counter()
    codec.eval()
    param = next(codec.parameters())
    device, dtype = param.device, param.dtype

    def _sync():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    def _commit_gpu():
        if device.type == "mps":
            eid = torch._C._mps_acquireEvent(False)
            torch._C._mps_recordEvent(eid)
            torch._C._mps_releaseEvent(eid)

    magic, flags, frame_type, gop_id, frame_idx, ref_idx, orig_w, orig_h, stc_len, detail_step = struct.unpack_from(
        NAL_HDR_FMT, nal_bytes, 0
    )
    if magic != RV1_MAGIC:
        raise ValueError("Invalid RV1 NAL magic")

    t_pqc_0 = time.perf_counter()
    pos = NAL_HDR_SIZE
    master_secret = session_master_secret
    if flags & FLAG_PQC_HDR:
        ct = nal_bytes[pos : pos + 1088]
        pos += PQC_HDR_SIZE
        if pqc_kem_sk is not None:
            master_secret = mlkem768_decaps(pqc_kem_sk, ct)

    len_hyper, len_motion, len_anchor, len_non_anchor, len_detail = struct.unpack_from(OFFSET_TBL_FMT, nal_bytes, pos)
    pos += OFFSET_TBL_SIZE

    seg_hyper = nal_bytes[pos : pos + len_hyper]; pos += len_hyper
    seg_motion = nal_bytes[pos : pos + len_motion]; pos += len_motion
    seg_anchor = nal_bytes[pos : pos + len_anchor]; pos += len_anchor
    seg_non_anchor = nal_bytes[pos : pos + len_non_anchor]; pos += len_non_anchor
    seg_detail = nal_bytes[pos : pos + len_detail]; pos += len_detail

    subkeys = derive_gop_subkeys(master_secret, gop_id) if master_secret is not None else None
    sign_key = subkeys["k_enc"] if subkeys is not None else None
    frame_nonce = (gop_id << 32) | frame_idx
    t_pqc_ms = (time.perf_counter() - t_pqc_0) * 1000.0

    pad_h = ((orig_h + 127) // 128) * 128
    pad_w = ((orig_w + 127) // 128) * 128
    z_shape = (codec.hyper_ch, pad_h // 64, pad_w // 64)
    y_shape = (codec.latent_ch, pad_h // 16, pad_w // 16)
    v_shape = (codec.motion_ch, pad_h // 32, pad_w // 32)
    b_shape = (1, 12, pad_h // 4, pad_w // 4)

    frame_digest = _compute_provenance_digest(
        gop_id, frame_idx, ref_idx, orig_w, orig_h,
        seg_hyper, seg_motion, seg_anchor, seg_non_anchor, gop_anchor_digest,
    )

    # Launch Detail sparse rANS (+ STC verification when present) IMMEDIATELY on background CPU pool
    # so it overlaps 100% with GPU hyperprior, motion warp, checkerboard context, and synthesis!
    detail_future = None
    has_detail_stream = bool((flags & FLAG_HAS_DETAIL) and len_detail > 0)
    is_flow_warped_detail = bool(flags & FLAG_DETAIL_FLOW_WARP)

    if has_detail_stream:
        _add_ref = (
            q_detail_ref
            if (
                (flags & FLAG_DETAIL_INTER)
                and not is_flow_warped_detail
                and q_detail_ref is not None
                and q_detail_ref.shape == (9, pad_h // 2, pad_w // 2)
            )
            else None
        )
        _k_steg = subkeys["k_steg"] if subkeys is not None else None

        def _bg_sparse_and_stc():
            t0 = time.perf_counter()
            dw = rans_decode_sparse_mt(
                seg_detail,
                (9, pad_h // 2, pad_w // 2),
                sign_key=sign_key,
                frame_nonce=frame_nonce,
                add_ref=_add_ref,
            )
            t_rd = (time.perf_counter() - t0) * 1000.0
            t_st = 0.0
            sp, pv = None, None
            if (flags & FLAG_HAS_STC) and stc_len > 0 and _k_steg is not None:
                ts0 = time.perf_counter()
                sp = extract_wet_paper_stc_subbands(dw[0:3], dw[3:6], _k_steg, stc_len)
                if pqc_dsa_pk is not None and len(sp) == 3309:
                    pv = mldsa65_verify(pqc_dsa_pk, frame_digest, sp)
                t_st = (time.perf_counter() - ts0) * 1000.0
            return dw, t_rd, sp, pv, t_st

        detail_future = _DETAIL_BG_POOL.submit(_bg_sparse_and_stc)

    # 1. Decode Hyperprior + Motion + Overlapped GPU/CPU 2-Pass Checkerboard
    t_rans_base_0 = time.perf_counter()
    z_cache = getattr(codec, "_eval_z_sigma_cache", None)
    z_key = (z_shape, codec.z_log_scale._version)
    if z_cache is not None and z_cache[0] == z_key:
        z_sigma_full = z_cache[1]
    else:
        z_sigma = torch.exp(torch.clamp(codec.z_log_scale.float(), min=-2.2, max=3.6)).cpu().numpy()[0]
        z_sigma_full = np.broadcast_to(z_sigma, z_shape).copy()
        codec._eval_z_sigma_cache = (z_key, z_sigma_full)

    z_int_wire = rans_decode_gaussian_mt(seg_hyper, z_sigma_full)
    z_int = decrypt_hyperprior_symbols(z_int_wire, subkeys["k_enc"], frame_idx) if subkeys else z_int_wire
    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=dtype)

    has_motion = bool((flags & FLAG_HAS_MOTION) and y_ref_hat is not None and len_motion > 0)
    v_hat: Optional[torch.Tensor] = None
    if has_motion:
        v_cache = getattr(codec, "_eval_v_sigma_cache", None)
        v_key = (v_shape, codec.motion.v_log_scale._version)
        if v_cache is not None and v_cache[0] == v_key:
            v_sigma_full = v_cache[1]
        else:
            v_sigma = torch.exp(torch.clamp(codec.motion.v_log_scale.float(), min=-2.2, max=3.6)).cpu().numpy()[0]
            v_sigma_full = np.broadcast_to(v_sigma, v_shape).copy()
            codec._eval_v_sigma_cache = (v_key, v_sigma_full)
        v_int = rans_decode_gaussian_mt(seg_motion, v_sigma_full)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=dtype)

    anchor_mask, non_anchor_mask = codec.context.get_checkerboard_mask((1, *y_shape), device, dtype)
    np_r_dtype = np.float16 if dtype == torch.float16 else np.int32
    rbar_cache = getattr(codec, "_eval_rbar_cache", None)
    if rbar_cache is None:
        rbar_cache = {}
        codec._eval_rbar_cache = rbar_cache
    r_bar_buf = rbar_cache.get((y_shape, np_r_dtype))
    if r_bar_buf is None:
        r_bar_buf = np.zeros(y_shape, dtype=np_r_dtype)
        if len(rbar_cache) < 8:
            rbar_cache[(y_shape, np_r_dtype)] = r_bar_buf

    # Queue hyperprior + Pass-1 anchor prediction first so CPU Pass-1 rANS overlaps with GPU motion.decode!
    phi = codec.hyper.decode(z_hat)
    mu1, sigma1 = codec.context.predict_anchors(phi)
    sidx1_np = sigmas_to_scale_indices_torch(sigma1)[0].cpu().numpy()

    flow_half: Optional[torch.Tensor] = None
    if has_motion and v_hat is not None and y_ref_hat is not None:
        y_ref_dev = y_ref_hat if (y_ref_hat.device == device and y_ref_hat.dtype == dtype) else y_ref_hat.to(device=device, dtype=dtype)
        b_pred, flow_half, _ = codec.motion.decode(v_hat, y_ref_dev, codec.dwt)
        _commit_gpu()
    else:
        b_pred = codec.motion.neutral_base_prior(b_shape, device, dtype)

    # Pass 1: CPU 8-thread checkerboard rANS runs concurrently while GPU executes motion.decode!
    rans_decode_checkerboard_idx_mt(
        seg_anchor, sidx1_np, 0, r_bar_buf, sign_key=sign_key, frame_nonce=frame_nonce
    )
    warp_pred_future = None
    if has_detail_stream and is_flow_warped_detail and ycbcr_ref_hat is not None and flow_half is not None:
        flow_np = flow_half[0].cpu().numpy()
        warp_pred_future = _DETAIL_BG_POOL.submit(
            predict_detail_from_ycbcr_ref_mt, ycbcr_ref_hat, flow_np, pad_h, pad_w
        )
    r1_t = torch.from_numpy(r_bar_buf).unsqueeze(0).to(device=device, dtype=dtype)
    r_hat_1 = (r1_t + mu1) * anchor_mask

    # Pass 2: GPU uint8 scale indices -> C++ persistent pool rANS + fused 64-channel sign unmasking (direct FP16!)
    mu2, sigma2 = codec.context.predict_non_anchors(r_hat_1, phi)
    sidx2_gpu = sigmas_to_scale_indices_torch(sigma2)[0]
    sidx2_np = sidx2_gpu.cpu().numpy()

    rans_decode_checkerboard_idx_mt(
        seg_non_anchor, sidx2_np, 1, r_bar_buf, sign_key=sign_key, frame_nonce=frame_nonce
    )
    r2_t = torch.from_numpy(r_bar_buf).unsqueeze(0).to(device=device, dtype=dtype)
    r_hat = r_hat_1 + (r2_t + mu2) * non_anchor_mask
    _sync()
    t_rans_base_ms = (time.perf_counter() - t_rans_base_0) * 1000.0

    # 2. Lightweight Synthesis (GPU, 68.8k params) overlapped with bg_pool(4) YCbCr-warped detail predictor
    t_synth_0 = time.perf_counter()
    b_hat = b_pred + codec.decoder(r_hat)
    _sync()
    t_synth_ms = (time.perf_counter() - t_synth_0) * 1000.0

    # 3. Collect Overlapped Detail rANS (+ Optional YCbCr-Warped Detail Predictor & STC Verify)
    t_rans_detail_ms = 0.0
    t_stc_ms = 0.0
    stc_payload: Optional[bytes] = None
    provenance_verified: Optional[bool] = None
    q_detail_hat: Optional[np.ndarray] = None
    pred_detail_9: Optional[np.ndarray] = None

    if detail_future is not None:
        q_detail_hat, t_rans_detail_ms, stc_payload, provenance_verified, t_stc_ms = detail_future.result()
    if warp_pred_future is not None:
        tw0 = time.perf_counter()
        pred_detail_9 = warp_pred_future.result()
        t_rans_detail_ms += (time.perf_counter() - tw0) * 1000.0

    # 4. L1-Cached 3-Row Sliding-Window ARM NEON 2-Level Inverse DWT + BT.709 RGB
    t_idwt_0 = time.perf_counter()
    b_hat_np = b_hat.float().cpu().numpy()[0]
    use_ll1_f16 = (dtype == torch.float16)
    rgb_np, half_np, ll1_np, ycbcr_rec_np = inv_dwt_2level_v13_mt(
        b_hat_np,
        q_detail_hat,
        pred_detail_9,
        float(detail_step),
        CHROMA_DETAIL_SCALE,
        pad_h,
        pad_w,
        orig_h,
        orig_w,
        need_half_rgb=True,
        need_ll1=True,
        need_ycbcr_padded=need_ycbcr_ref,
        ll1_f16=use_ll1_f16,
    )
    rgb_hat = torch.from_numpy(rgb_np).unsqueeze(0)
    half_rgb = torch.from_numpy(half_np).unsqueeze(0)
    if use_ll1_f16:
        ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(device=device)
    else:
        ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(dtype=dtype, device=device)
    q_dpb = q_detail_hat

    t_idwt_ms = (time.perf_counter() - t_idwt_0) * 1000.0
    t_total_ms = (time.perf_counter() - t_total_0) * 1000.0

    return {
        "rgb_hat": rgb_hat.float(),
        "half_res_rgb": half_rgb.float(),
        "y_hat": ll1_hat_t,
        "ll1_hat": ll1_hat_t,
        "q_detail_hat": q_dpb,
        "ycbcr_hat": ycbcr_rec_np,
        "master_secret": master_secret,
        "provenance_digest": frame_digest,
        "stc_payload": stc_payload,
        "provenance_verified": provenance_verified,
        "has_detail": bool(flags & FLAG_HAS_DETAIL),
        "gop_id": gop_id,
        "frame_idx": frame_idx,
        "timings_ms": {
            "pqc_kem_kdf_ms": round(t_pqc_ms, 3),
            "rans_and_context_base_ms": round(t_rans_base_ms, 3),
            "neural_synthesis_ms": round(t_synth_ms, 3),
            "rans_detail_ms": round(t_rans_detail_ms, 3),
            "stc_and_mldsa65_ms": round(t_stc_ms, 3),
            "inverse_dwt_and_color_ms": round(t_idwt_ms, 3),
            "total_end_to_end_ms": round(t_total_ms, 3),
        },
    }
