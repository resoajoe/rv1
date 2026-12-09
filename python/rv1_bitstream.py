"""
Resoa-V1 (RV1) Binary NAL Bitstream Encoder, Decoder, and Zero-Transcode SFU Layer Dropper.

Implements the exact wire layout specified in SPEC.md Section 3:
  [20B NAL Header] [optional 1100B PQC Header] [20B Offset Table]
  [Seg 0: Hyperprior rANS] [Seg 1m: Motion rANS]
  [Seg 1a: Anchor Base rANS] [Seg 1b: Non-Anchor Base rANS]
  [Seg 3: Level-1 Detail Sparse rANS + Wet-Paper STC Provenance]
"""

from __future__ import annotations

import hashlib
import os
import struct
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from rv1_core import (
    ResoaV1Codec,
    _sign_mask_bits,
    decrypt_hyperprior_symbols,
    dequantize_detail_subbands,
    derive_gop_subkeys,
    encrypt_hyperprior_symbols,
    pad_to_multiple,
    quantize_detail_subbands,
    rgb_to_ycbcr,
    unpad_frame,
    xor_sign_dc_residuals,
    ycbcr_to_rgb,
)
from rv1_native import (
    mldsa65_sign,
    mldsa65_verify,
    mlkem768_decaps,
    mlkem768_encaps,
    rans_decode_gaussian,
    rans_decode_sparse,
    rans_encode_gaussian,
    rans_encode_sparse,
)
from rv1_stc import embed_wet_paper_stc_subbands, extract_wet_paper_stc_subbands

RV1_MAGIC = b"RV1\x00"
RV1_VERSION = 1

FLAG_PQC_HDR = 1 << 0
FLAG_HAS_MOTION = 1 << 1
FLAG_HAS_DETAIL = 1 << 2
FLAG_HAS_STC = 1 << 3
FLAG_DETAIL_INTER = 1 << 4

FRAME_INTRA = 0
FRAME_ANCHOR_P = 1
FRAME_INTER_P = 2

NAL_HDR_FMT = "<4sBBHHHHHHf"  # 20 bytes
NAL_HDR_SIZE = struct.calcsize(NAL_HDR_FMT)
PQC_HDR_SIZE = 1088 + 12  # ML-KEM-768 ciphertext (1088B) + 12B nonce
OFFSET_TBL_FMT = "<5I"  # 20 bytes: hyper, motion, anchor, non_anchor, detail
OFFSET_TBL_SIZE = struct.calcsize(OFFSET_TBL_FMT)


def _compute_provenance_digest(
    gop_id: int, frame_idx: int, width: int, height: int, seg_hyper: bytes, seg_anchor: bytes, seg_non_anchor: bytes
) -> bytes:
    h = hashlib.sha3_256()
    h.update(b"RV1_PROVENANCE_V1|")
    h.update(struct.pack("<HHHH", gop_id, frame_idx, width, height))
    h.update(seg_hyper)
    h.update(seg_anchor)
    h.update(seg_non_anchor)
    return h.digest()


@torch.no_grad()
def encode_frame_to_nal(
    codec: ResoaV1Codec,
    rgb_frame: torch.Tensor,
    gop_id: int = 0,
    frame_idx: int = 0,
    ref_idx: int = 0,
    y_ref_hat: Optional[torch.Tensor] = None,
    q_detail_ref: Optional[np.ndarray] = None,
    detail_step: float = 0.025,
    include_detail: bool = True,
    pqc_kem_pk: Optional[bytes] = None,
    session_master_secret: Optional[bytes] = None,
    pqc_dsa_sk: Optional[bytes] = None,
    stc_payload_override: Optional[bytes] = None,
) -> Tuple[bytes, torch.Tensor, Dict[str, Any]]:
    """
    Encode a single RGB frame [1, 3, H, W] in [0, 1] into a real RV1 binary NAL packet.

    Returns:
        nal_bytes: complete binary RV1 NAL unit
        y_hat: reconstructed base latent [1, C, H/32, W/32] for causal P-frame referencing
        telemetry: dict of segment sizes, STC stats, and derived master_secret (if KEM encaps ran)
    """
    codec.eval()
    device = next(codec.parameters()).device
    rgb = rgb_frame.to(device)
    ycbcr_raw = rgb_to_ycbcr(rgb)
    ycbcr, orig_hw = pad_to_multiple(ycbcr_raw, 128)
    orig_h, orig_w = orig_hw

    # 1. PQC key setup
    flags = (RV1_VERSION << 4)
    pqc_header = b""
    master_secret = session_master_secret
    if pqc_kem_pk is not None:
        ct, ss = mlkem768_encaps(pqc_kem_pk)
        nonce = os.urandom(12)
        pqc_header = ct + nonce
        master_secret = ss
        flags |= FLAG_PQC_HDR

    subkeys = derive_gop_subkeys(master_secret, gop_id) if master_secret is not None else None

    # 2. 2-Level Lifting DWT
    LL1, LH1, HL1, HH1 = codec.dwt(ycbcr)
    LL2, LH2, HL2, HH2 = codec.dwt(LL1)
    b_t = torch.cat([LL2, LH2, HL2, HH2], dim=1)

    # 3. Analysis + Optional Quantized Motion
    y_t = codec.encoder(b_t)
    seg_motion = b""
    if y_ref_hat is None:
        frame_type = FRAME_INTRA
        y_pred = torch.zeros_like(y_t)
    else:
        frame_type = FRAME_ANCHOR_P if (frame_idx % 8 == 0) else FRAME_INTER_P
        flags |= FLAG_HAS_MOTION
        v_t = codec.motion.encode(y_t, y_ref_hat.to(device))
        v_int = torch.round(v_t).to(torch.int32).cpu().numpy()[0]
        v_sigma = torch.exp(torch.clamp(codec.motion.v_log_scale, min=-2.2, max=3.6))
        v_sigma_np = v_sigma.expand_as(v_t).cpu().numpy()[0]
        seg_motion = rans_encode_gaussian(v_int, v_sigma_np)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=y_t.dtype)
        y_pred, _, _ = codec.motion.decode(v_hat, y_ref_hat.to(device))

    r_t = y_t - y_pred

    # 4. Hyperprior + Format-Compliant Encryption on z_hat
    z_t = codec.hyper.encode(r_t)
    z_int = torch.round(z_t).to(torch.int32).cpu().numpy()[0]  # [hyper_ch, H/128, W/128]
    z_sigma = torch.exp(torch.clamp(codec.z_log_scale, min=-2.2, max=3.6)).expand_as(z_t).cpu().numpy()[0]
    z_int_wire = encrypt_hyperprior_symbols(z_int, subkeys["k_enc"], frame_idx) if subkeys else z_int
    seg_hyper = rans_encode_gaussian(z_int_wire, z_sigma)

    # Reconstruct exact phi from unencrypted z_int (matching authorized decoder)
    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=y_t.dtype)
    phi = codec.hyper.decode(z_hat)

    # 5. 2-Pass Checkerboard Quantization + DC Sign Masking + rANS
    anchor_mask, non_anchor_mask = codec.context.get_checkerboard_mask(r_t.shape, device)
    am_np = (anchor_mask[0, 0].cpu().numpy() > 0.5)
    nm_np = ~am_np

    mu1, sigma1 = codec.context.predict_anchors(phi)
    r_bar_1 = torch.round(r_t - mu1)
    r_hat_1 = r_bar_1 + mu1
    mu2, sigma2 = codec.context.predict_non_anchors(r_hat_1, phi)
    r_bar_2 = torch.round(r_t - mu2)
    r_hat = r_hat_1 * anchor_mask + (r_bar_2 + mu2) * non_anchor_mask

    # Combine centered residuals [C, H/32, W/32] and apply format-compliant DC sign mask
    r_bar_full = (r_bar_1 * anchor_mask + r_bar_2 * non_anchor_mask).to(torch.int32).cpu().numpy()[0]
    r_bar_wire = xor_sign_dc_residuals(r_bar_full, subkeys["k_enc"], frame_idx, 32) if subkeys else r_bar_full

    s1_np = sigma1.cpu().numpy()[0]
    s2_np = sigma2.cpu().numpy()[0]
    seg_anchor = rans_encode_gaussian(r_bar_wire[:, am_np], s1_np[:, am_np])
    seg_non_anchor = rans_encode_gaussian(r_bar_wire[:, nm_np], s2_np[:, nm_np])

    # 6. Level-1 Detail Layer + Optional Wet-Paper Viterbi STC (ML-DSA-65 Provenance)
    seg_detail = b""
    stc_stats: Dict[str, float] = {}
    stc_payload_len = 0
    q_detail_out: Optional[np.ndarray] = None
    if include_detail and detail_step > 0.0:
        flags |= FLAG_HAS_DETAIL
        qLH1, qHL1, qHH1 = quantize_detail_subbands(LH1, HL1, HH1, detail_step)
        qlh1_np = qLH1.to(torch.int32).cpu().numpy()[0]
        qhl1_np = qHL1.to(torch.int32).cpu().numpy()[0]
        qhh1_np = qHH1.to(torch.int32).cpu().numpy()[0]

        payload_to_embed: Optional[bytes] = None
        if stc_payload_override is not None:
            payload_to_embed = stc_payload_override
        elif pqc_dsa_sk is not None and subkeys is not None:
            digest = _compute_provenance_digest(
                gop_id, frame_idx, orig_w, orig_h, seg_hyper, seg_anchor, seg_non_anchor
            )
            payload_to_embed = mldsa65_sign(pqc_dsa_sk, digest)

        if payload_to_embed is not None and subkeys is not None:
            total_bits_needed = (len(payload_to_embed) + 2) * 8
            if total_bits_needed * 2 <= qlh1_np.size + qhl1_np.size:
                qlh1_np, qhl1_np, stc_stats = embed_wet_paper_stc_subbands(
                    LH1.cpu().numpy()[0],
                    HL1.cpu().numpy()[0],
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
        if q_detail_ref is not None and q_detail_ref.shape == detail_cat.shape:
            # Inter-frame temporal detail residual (huge bitrate savings on P-frames!)
            flags |= FLAG_DETAIL_INTER
            detail_wire = detail_cat - q_detail_ref
        else:
            detail_wire = detail_cat
        if subkeys is not None:
            d_signs = _sign_mask_bits(subkeys["k_enc"], b"|DETAILSIGN|", frame_idx, detail_wire.size).reshape(
                detail_wire.shape
            )
            detail_wire = detail_wire * d_signs
        seg_detail = rans_encode_sparse(detail_wire)

    # 7. Assemble NAL Unit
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

    y_hat = y_pred + r_hat
    telemetry = {
        "total_bytes": len(nal_bytes),
        "header_bytes": NAL_HDR_SIZE + len(pqc_header) + OFFSET_TBL_SIZE,
        "seg_hyper_bytes": len(seg_hyper),
        "seg_motion_bytes": len(seg_motion),
        "seg_anchor_bytes": len(seg_anchor),
        "seg_non_anchor_bytes": len(seg_non_anchor),
        "seg_detail_bytes": len(seg_detail),
        "master_secret": master_secret,
        "stc_stats": stc_stats,
        "stc_payload_len": stc_payload_len,
        "q_detail_hat": q_detail_out,
    }
    return nal_bytes, y_hat, telemetry


def strip_detail_layer_sfu(nal_bytes: bytes) -> bytes:
    """
    Zero-transcode SFU 2x spatial downscale (e.g., 8K -> 4K or 4K -> 1080p):
    truncates Segment 3 without running rANS, PQC decryption, or GPU compute.
    """
    magic, flags, frame_type, gop_id, frame_idx, ref_idx, orig_w, orig_h, stc_len, d_step = struct.unpack_from(
        NAL_HDR_FMT, nal_bytes, 0
    )
    assert magic == RV1_MAGIC, "Invalid RV1 NAL magic"
    pos = NAL_HDR_SIZE
    pqc_hdr = b""
    if flags & FLAG_PQC_HDR:
        pqc_hdr = nal_bytes[pos : pos + PQC_HDR_SIZE]
        pos += PQC_HDR_SIZE
    len_hyper, len_motion, len_anchor, len_non_anchor, len_detail = struct.unpack_from(
        OFFSET_TBL_FMT, nal_bytes, pos
    )
    pos += OFFSET_TBL_SIZE
    keep_payload = nal_bytes[pos : pos + len_hyper + len_motion + len_anchor + len_non_anchor]

    new_flags = flags & ~(FLAG_HAS_DETAIL | FLAG_HAS_STC | FLAG_DETAIL_INTER)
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
    pqc_kem_sk: Optional[bytes] = None,
    session_master_secret: Optional[bytes] = None,
    pqc_dsa_pk: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Decode a binary RV1 NAL unit back into an RGB frame [1, 3, H, W] (or base half-res if Segment 3 dropped).
    Records exact per-stage wall-clock timings (`timings_ms`) across PQC, rANS, neural synthesis, STC, and iDWT.
    """
    t_total_0 = time.perf_counter()
    codec.eval()
    device = next(codec.parameters()).device

    def _sync():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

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

    len_hyper, len_motion, len_anchor, len_non_anchor, len_detail = struct.unpack_from(
        OFFSET_TBL_FMT, nal_bytes, pos
    )
    pos += OFFSET_TBL_SIZE

    seg_hyper = nal_bytes[pos : pos + len_hyper]; pos += len_hyper
    seg_motion = nal_bytes[pos : pos + len_motion]; pos += len_motion
    seg_anchor = nal_bytes[pos : pos + len_anchor]; pos += len_anchor
    seg_non_anchor = nal_bytes[pos : pos + len_non_anchor]; pos += len_non_anchor
    seg_detail = nal_bytes[pos : pos + len_detail]; pos += len_detail

    subkeys = derive_gop_subkeys(master_secret, gop_id) if master_secret is not None else None
    t_pqc_ms = (time.perf_counter() - t_pqc_0) * 1000.0

    pad_h = ((orig_h + 127) // 128) * 128
    pad_w = ((orig_w + 127) // 128) * 128
    z_shape = (codec.hyper_ch, pad_h // 128, pad_w // 128)
    y_shape = (codec.latent_ch, pad_h // 32, pad_w // 32)
    v_shape = (codec.motion_ch, pad_h // 64, pad_w // 64)

    # 1. Decode Hyperprior + Motion + 2-Pass Checkerboard rANS
    t_rans_base_0 = time.perf_counter()
    z_sigma = torch.exp(torch.clamp(codec.z_log_scale, min=-2.2, max=3.6)).cpu().numpy()[0]
    z_sigma_full = np.broadcast_to(z_sigma, z_shape).copy()
    z_int_wire = rans_decode_gaussian(seg_hyper, z_sigma_full)
    z_int = decrypt_hyperprior_symbols(z_int_wire, subkeys["k_enc"], frame_idx) if subkeys else z_int_wire
    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=torch.float32)
    phi = codec.hyper.decode(z_hat)

    if (flags & FLAG_HAS_MOTION) and y_ref_hat is not None and len_motion > 0:
        v_sigma = torch.exp(torch.clamp(codec.motion.v_log_scale, min=-2.2, max=3.6)).cpu().numpy()[0]
        v_sigma_full = np.broadcast_to(v_sigma, v_shape).copy()
        v_int = rans_decode_gaussian(seg_motion, v_sigma_full)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=torch.float32)
        y_pred, _, _ = codec.motion.decode(v_hat, y_ref_hat.to(device))
    else:
        y_pred = torch.zeros((1, *y_shape), device=device, dtype=torch.float32)

    anchor_mask, non_anchor_mask = codec.context.get_checkerboard_mask((1, *y_shape), device)
    am_np = anchor_mask[0, 0].cpu().numpy() > 0.5
    nm_np = ~am_np

    mu1, sigma1 = codec.context.predict_anchors(phi)
    s1_np = sigma1.cpu().numpy()[0]
    r_bar_anchor_wire = rans_decode_gaussian(seg_anchor, s1_np[:, am_np])

    r_bar_wire_tmp = np.zeros(y_shape, dtype=np.int32)
    r_bar_wire_tmp[:, am_np] = r_bar_anchor_wire
    r_bar_anchor_clear = (
        xor_sign_dc_residuals(r_bar_wire_tmp, subkeys["k_enc"], frame_idx, 32) if subkeys else r_bar_wire_tmp
    )

    r_bar_1_t = torch.from_numpy(r_bar_anchor_clear).unsqueeze(0).to(device=device, dtype=torch.float32)
    r_hat_1 = (r_bar_1_t + mu1) * anchor_mask

    mu2, sigma2 = codec.context.predict_non_anchors(r_hat_1, phi)
    s2_np = sigma2.cpu().numpy()[0]
    r_bar_non_anchor_wire = rans_decode_gaussian(seg_non_anchor, s2_np[:, nm_np])

    r_bar_wire_full = r_bar_wire_tmp.copy()
    r_bar_wire_full[:, nm_np] = r_bar_non_anchor_wire
    r_bar_clear = xor_sign_dc_residuals(r_bar_wire_full, subkeys["k_enc"], frame_idx, 32) if subkeys else r_bar_wire_full

    r_bar_2_t = torch.from_numpy(r_bar_clear).unsqueeze(0).to(device=device, dtype=torch.float32)
    r_hat = r_hat_1 + (r_bar_2_t + mu2) * non_anchor_mask
    _sync()
    t_rans_base_ms = (time.perf_counter() - t_rans_base_0) * 1000.0

    # 4. Lightweight Synthesis
    t_synth_0 = time.perf_counter()
    y_hat = y_pred + r_hat
    b_hat = codec.decoder(y_hat)
    _sync()
    t_synth_ms = (time.perf_counter() - t_synth_0) * 1000.0

    # 5. Optional Level-1 Detail Layer + Wet-Paper STC Provenance Verification
    t_rans_detail_ms = 0.0
    t_stc_ms = 0.0
    stc_payload: Optional[bytes] = None
    provenance_verified: Optional[bool] = None
    q_detail_hat: Optional[np.ndarray] = None

    if (flags & FLAG_HAS_DETAIL) and len_detail > 0:
        t_rd_0 = time.perf_counter()
        detail_wire = rans_decode_sparse(seg_detail, (9, pad_h // 2, pad_w // 2))
        if subkeys is not None:
            d_signs = _sign_mask_bits(subkeys["k_enc"], b"|DETAILSIGN|", frame_idx, detail_wire.size).reshape(
                detail_wire.shape
            )
            detail_wire = detail_wire * d_signs
        if (flags & FLAG_DETAIL_INTER) and q_detail_ref is not None and q_detail_ref.shape == detail_wire.shape:
            detail_cat = detail_wire + q_detail_ref
        else:
            detail_cat = detail_wire
        q_detail_hat = detail_cat
        qlh1_np, qhl1_np, qhh1_np = detail_cat[0:3], detail_cat[3:6], detail_cat[6:9]
        t_rans_detail_ms = (time.perf_counter() - t_rd_0) * 1000.0

        if (flags & FLAG_HAS_STC) and stc_len > 0 and subkeys is not None:
            t_s_0 = time.perf_counter()
            stc_payload = extract_wet_paper_stc_subbands(qlh1_np, qhl1_np, subkeys["k_steg"], stc_len)
            if pqc_dsa_pk is not None and len(stc_payload) == 3309:
                digest = _compute_provenance_digest(
                    gop_id, frame_idx, orig_w, orig_h, seg_hyper, seg_anchor, seg_non_anchor
                )
                provenance_verified = mldsa65_verify(pqc_dsa_pk, digest, stc_payload)
            t_stc_ms = (time.perf_counter() - t_s_0) * 1000.0

        qLH1 = torch.from_numpy(qlh1_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        qHL1 = torch.from_numpy(qhl1_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        qHH1 = torch.from_numpy(qhh1_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        LH1_h, HL1_h, HH1_h = dequantize_detail_subbands(qLH1, qHL1, qHH1, detail_step)
    else:
        LH1_h = HL1_h = HH1_h = None

    # 6. 2-Level Inverse Lifting DWT + Color Transform
    t_idwt_0 = time.perf_counter()
    LL2_h, LH2_h, HL2_h, HH2_h = b_hat.chunk(4, dim=1)
    LL1_h = codec.dwt.inverse(LL2_h, LH2_h, HL2_h, HH2_h)
    half_rgb = torch.clamp(ycbcr_to_rgb(LL1_h)[..., : (orig_h + 1) // 2, : (orig_w + 1) // 2], 0.0, 1.0)
    if LH1_h is None:
        LH1_h = torch.zeros_like(LL1_h)
        HL1_h = torch.zeros_like(LL1_h)
        HH1_h = torch.zeros_like(LL1_h)
    ycbcr_hat = codec.dwt.inverse(LL1_h, LH1_h, HL1_h, HH1_h)
    rgb_hat = torch.clamp(ycbcr_to_rgb(unpad_frame(ycbcr_hat, (orig_h, orig_w))), 0.0, 1.0)
    _sync()
    t_idwt_ms = (time.perf_counter() - t_idwt_0) * 1000.0
    t_total_ms = (time.perf_counter() - t_total_0) * 1000.0

    return {
        "rgb_hat": rgb_hat,
        "half_res_rgb": half_rgb,
        "y_hat": y_hat,
        "q_detail_hat": q_detail_hat,
        "master_secret": master_secret,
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
