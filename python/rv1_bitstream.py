"""
Resoa-V1 (RV1) v1.4 Binary NAL Bitstream Encoder, Decoder, and Zero-Transcode SFU Layer Dropper.

v1.4 Upgrades:
  - 96-channel H/16 latent + 3-Wavefront SC-ChARM spatial-channel context coding
  - Phase-coherent 2-scale LL1 motion + H/16 temporal entropy context conditioning
  - Continuous 64-level variable-rate quality index (`q_u6` in [0..63] => q in [0.0, 3.0]) packed
    into `frame_type` bits[7:2] (0 extra header bytes; 1 unified 143.6 KB FP16 decoder model!)
  - 4:2:0 Wavelet Luma Level-1 Detail + C++17 8x8 Zero-Tile & Orientation-Aware 4-Context 14-bit rANS
  - Motion- & quality-bound GOP-anchor-chained ML-DSA-65 provenance digest + C++17 Viterbi STC (h=7)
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
    log_sigmas_to_scale_indices_torch,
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
    rans_decode_detail_2d_mt,
    rans_decode_gaussian_idx_mt,
    rans_decode_gaussian_mt,
    rans_encode_checkerboard_idx_mt,
    rans_encode_detail_2d_mt,
    rans_encode_gaussian_mt,
)
from rv1_stc import embed_wet_paper_stc_subbands, extract_wet_paper_stc_subbands

_DETAIL_BG_POOL = ThreadPoolExecutor(max_workers=1)

RV1_MAGIC = b"RV1\x00"
RV1_VERSION = 3  # v1.4 wire version stored in flags bits[7:6]
CHROMA_DETAIL_SCALE = 2.0
DETAIL_CHANNELS_V14 = 3  # 4:2:0 wavelet luma detail: (LH1_Y, HL1_Y, HH1_Y)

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
OFFSET_TBL_FMT = "<5I"  # 20 bytes: hyper, motion, anchor(wf1+wf2), non_anchor(wf3), detail
OFFSET_TBL_SIZE = struct.calcsize(OFFSET_TBL_FMT)
WF3_NONCE_TAG = 0x3333333333333333


def pack_frame_type_and_q(frame_type: int, q_level: float) -> Tuple[int, float]:
    """Pack 2-bit frame_type and 6-bit variable-rate quality q_u6 in [0..63] (q = q_u6 / 21.0 in [0.0, 3.0])."""
    q_u6 = int(round(max(0.0, min(3.0, float(q_level))) * 21.0))
    q_u6 = max(0, min(63, q_u6))
    packed = (int(frame_type) & 0x03) | (q_u6 << 2)
    return packed, float(q_u6) / 21.0


def unpack_frame_type_and_q(packed_byte: int) -> Tuple[int, float]:
    return int(packed_byte & 0x03), float((packed_byte >> 2) & 0x3F) / 21.0


def _compute_provenance_digest(
    gop_id: int,
    frame_idx: int,
    ref_idx: int,
    width: int,
    height: int,
    frame_type_and_q: int,
    seg_hyper: bytes,
    seg_motion: bytes,
    seg_anchor: bytes,
    seg_non_anchor: bytes,
    gop_anchor_digest: Optional[bytes] = None,
) -> bytes:
    """
    v1.4 Cryptographically bound provenance digest:
    Authenticates header geometry, packed variable-rate quality index, GOP anchor chain digest,
    hyperprior, P-frame motion stream (seg_motion), and all 3 SC-ChARM base residual wavefronts,
    while remaining 100% invariant under SFU Segment 3 truncation.
    """
    anchor_link = gop_anchor_digest if (gop_anchor_digest is not None and len(gop_anchor_digest) == 32) else (b"\x00" * 32)
    h = hashlib.sha3_256()
    h.update(b"RV1_PROVENANCE_V1_4|")
    h.update(struct.pack("<HHHHHB", gop_id, frame_idx, ref_idx, width, height, frame_type_and_q))
    h.update(anchor_link)
    h.update(seg_hyper)
    h.update(seg_motion)
    h.update(seg_anchor)
    h.update(seg_non_anchor)
    return h.digest()


def _quantize_continuous_luma_detail_np(detail_3: np.ndarray, step: float, deadzone: float = 0.55) -> np.ndarray:
    """Fast vectorized dead-zone quantization of [3, H/2, W/2] luma detail residual (LH1_Y, HL1_Y, HH1_Y)."""
    scales = np.array([step, step, step * 1.35], dtype=np.float32)[:, None, None]
    w = detail_3 / scales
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
    detail_step: float = 0.08,
    include_detail: bool = True,
    pqc_kem_pk: Optional[bytes] = None,
    session_master_secret: Optional[bytes] = None,
    pqc_dsa_sk: Optional[bytes] = None,
    stc_payload_override: Optional[bytes] = None,
    gop_anchor_digest: Optional[bytes] = None,
    q_level: Optional[float] = None,
) -> Tuple[bytes, torch.Tensor, Dict[str, Any]]:
    """
    Encode a single RGB frame [1, 3, H, W] in [0, 1] into a binary RV1 v1.4 NAL packet.
    Supports continuous variable-rate quality `q_level` in [0.0, 3.0] from a single unified checkpoint.
    """
    codec.eval()
    param = next(codec.parameters())
    device, dtype = param.device, param.dtype
    rgb = rgb_frame.to(device=device, dtype=dtype)
    ycbcr_raw = rgb_to_ycbcr(rgb)
    ycbcr, orig_hw = pad_to_multiple(ycbcr_raw, 128)
    orig_h, orig_w = orig_hw
    pad_h, pad_w = ycbcr.shape[-2], ycbcr.shape[-1]

    raw_ft = FRAME_INTRA if y_ref_hat is None else (FRAME_ANCHOR_P if (frame_idx % 8 == 0) else FRAME_INTER_P)
    req_q = codec.default_q_level if q_level is None else float(q_level)
    ft_and_q, q_quant = pack_frame_type_and_q(raw_ft, req_q)

    g_enc, g_dec = codec.get_rate_gains(q_quant)
    gv_enc, gv_dec = codec.get_motion_gains(q_quant)
    g_enc = g_enc.to(device=device, dtype=dtype)
    g_dec = g_dec.to(device=device, dtype=dtype)
    gv_enc = gv_enc.to(device=device, dtype=dtype)
    gv_dec = gv_dec.to(device=device, dtype=dtype)

    # 1. PQC key setup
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

    # 3. Phase-Coherent 2-Scale LL1 Wavelet Motion + Temporal Entropy Context
    seg_motion = b""
    flow_half: Optional[torch.Tensor] = None
    if y_ref_hat is None:
        b_pred = codec.motion.neutral_base_prior(b_t.shape, device, dtype)
        alpha = torch.zeros_like(b_t)
        temp_ent_ctx = None
    else:
        flags |= FLAG_HAS_MOTION
        ll1_ref_d = y_ref_hat.to(device=device, dtype=dtype)
        v_scaled = codec.motion.encode(LL1, ll1_ref_d) * gv_enc
        v_int = torch.round(v_scaled.float()).to(torch.int32).cpu().numpy()[0]
        v_sigma = torch.exp(torch.clamp(codec.motion.v_log_scale.float(), min=-2.2, max=3.6))
        v_sigma_np = v_sigma.expand_as(v_scaled).cpu().numpy()[0]
        seg_motion = rans_encode_gaussian_mt(v_int, v_sigma_np, num_stripes=4)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=dtype) * gv_dec
        b_pred, flow_half, _, alpha, temp_ent_ctx = codec.motion.decode_with_context(v_hat, ll1_ref_d)

    # 4. Conditional Analysis + Centered Fisher-Yates Encrypted Hyperprior
    x_cond = torch.cat([b_t - b_pred, b_t * (1.0 - alpha), b_pred], dim=1)
    r_scaled = codec.encoder(x_cond) * g_enc

    z_mean_d = codec.z_mean.to(device=device, dtype=dtype)
    z_centered = codec.hyper.encode(r_scaled) - z_mean_d
    z_int = torch.round(z_centered.float()).to(torch.int32).cpu().numpy()[0]
    z_sigma = torch.exp(torch.clamp(codec.z_log_scale.float(), min=-2.2, max=3.6)).expand_as(z_centered).cpu().numpy()[0]
    z_int_wire = encrypt_hyperprior_symbols(z_int, subkeys["k_enc"], frame_idx) if subkeys else z_int
    seg_hyper = rans_encode_gaussian_mt(z_int_wire, z_sigma, num_stripes=4)

    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=dtype) + z_mean_d
    phi = codec.hyper.decode(z_hat)
    psi = codec.context.fuse_prior(phi, temp_ent_ctx)

    # 5. 3-Wavefront SC-ChARM Spatial-Channel Quantization & Fused 8-Stripe rANS
    hc = codec.latent_ch // 2
    r_a = r_scaled[:, :hc]
    r_b = r_scaled[:, hc:]
    even_mask, odd_mask = codec.context.get_checkerboard_mask(r_a.shape, device, dtype)

    # Wavefront 1: Slice A Even (conditioned on phi)
    mu_a1, sidx_wf1_t = codec.context.predict_wf1_idx(phi)
    rbar_a1 = torch.round((r_a - mu_a1).float())
    ra_even_masked = (rbar_a1.to(dtype) + mu_a1) * even_mask

    # Wavefront 2: Slice A Odd + Slice B Even
    mu_a2, mu_b1, sidx_wf2_t = codec.context.predict_wf2_idx(ra_even_masked, psi)
    rbar_a2 = torch.round((r_a - mu_a2).float())
    rbar_b1 = torch.round((r_b - mu_b1).float())
    ra_full_hat = ra_even_masked + (rbar_a2.to(dtype) + mu_a2) * odd_mask
    rb_even_masked = (rbar_b1.to(dtype) + mu_b1) * even_mask

    # Wavefront 3: Slice B Odd
    mu_b2, sidx_wf3_t = codec.context.predict_wf3_idx(ra_full_hat, rb_even_masked, psi)
    rbar_b2 = torch.round((r_b - mu_b2).float())
    rb_full_hat = rb_even_masked + (rbar_b2.to(dtype) + mu_b2) * odd_mask

    r_hat_scaled = torch.cat([ra_full_hat, rb_full_hat], dim=1)

    rbar_a_full = (rbar_a1 * even_mask.float() + rbar_a2 * odd_mask.float()).to(torch.int32).cpu().numpy()[0]
    rbar_b_full = (rbar_b1 * even_mask.float() + rbar_b2 * odd_mask.float()).to(torch.int32).cpu().numpy()[0]
    rbar_96 = np.concatenate([rbar_a_full, rbar_b_full], axis=0)

    sidx_wf1 = sidx_wf1_t[0].cpu().numpy()
    sidx_wf2 = sidx_wf2_t[0].cpu().numpy()
    sidx_wf3 = sidx_wf3_t[0].cpu().numpy()

    wf1_bytes = rans_encode_checkerboard_idx_mt(
        rbar_a_full, sidx_wf1, 0, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
    )
    wf2_bytes = rans_encode_checkerboard_idx_mt(
        rbar_96, sidx_wf2, 2, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
    )
    wf3_bytes = rans_encode_checkerboard_idx_mt(
        rbar_b_full, sidx_wf3, 1, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce ^ WF3_NONCE_TAG
    )

    seg_anchor = struct.pack("<I", len(wf1_bytes)) + wf1_bytes + wf2_bytes
    seg_non_anchor = wf3_bytes

    frame_digest = _compute_provenance_digest(
        gop_id, frame_idx, ref_idx, orig_w, orig_h, ft_and_q,
        seg_hyper, seg_motion, seg_anchor, seg_non_anchor, gop_anchor_digest,
    )

    # 6. 4:2:0 Luma Level-1 Detail + 3-Way Adaptive Intra / Static-Inter / Y-Warp + C++17 Viterbi STC
    seg_detail = b""
    stc_stats: Dict[str, float] = {}
    stc_payload_len = 0
    q_detail_out: Optional[np.ndarray] = None
    pred_detail_used: Optional[np.ndarray] = None
    detail_mode = "none"

    if include_detail and detail_step > 0.0:
        flags |= FLAG_HAS_DETAIL
        lh1_y_np = LH1[:, 0:1].float().cpu().numpy()[0]
        hl1_y_np = HL1[:, 0:1].float().cpu().numpy()[0]
        hh1_y_np = HH1[:, 0:1].float().cpu().numpy()[0]
        qLH1, qHL1, qHH1 = quantize_detail_subbands(
            LH1.float(), HL1.float(), HH1.float(), detail_step, luma_only_420=True
        )
        qlh1_np = qLH1.to(torch.int32).cpu().numpy()[0]
        qhl1_np = qHL1.to(torch.int32).cpu().numpy()[0]
        qhh1_np = qHH1.to(torch.int32).cpu().numpy()[0]

        payload_to_embed: Optional[bytes] = None
        if stc_payload_override is not None:
            payload_to_embed = stc_payload_override
        elif pqc_dsa_sk is not None and subkeys is not None:
            payload_to_embed = mldsa65_sign(pqc_dsa_sk, frame_digest)

        if payload_to_embed is not None and subkeys is not None:
            total_bits_needed = (len(payload_to_embed) + 2) * 8
            if total_bits_needed * 2 <= qlh1_np.size + qhl1_np.size:
                qlh1_np, qhl1_np, stc_stats = embed_wet_paper_stc_subbands(
                    lh1_y_np,
                    hl1_y_np,
                    qlh1_np,
                    qhl1_np,
                    detail_step,
                    payload_to_embed,
                    subkeys["k_steg"],
                )
                flags |= FLAG_HAS_STC
                stc_payload_len = len(payload_to_embed)

        detail_cat = np.concatenate([qlh1_np, qhl1_np, qhh1_np], axis=0)  # [3, H/2, W/2]
        q_detail_out = detail_cat.copy()
        best_wire = detail_cat
        best_cost = int(np.count_nonzero(detail_cat))
        detail_mode = "intra"

        if stc_payload_len == 0:
            if q_detail_ref is not None and q_detail_ref.shape == detail_cat.shape:
                static_diff = detail_cat - q_detail_ref
                static_cost = int(np.count_nonzero(static_diff))
                if static_cost < best_cost:
                    best_wire = static_diff
                    best_cost = static_cost
                    detail_mode = "inter_static"

            if ycbcr_ref_hat is not None and flow_half is not None and ycbcr_ref_hat.shape == (3, pad_h, pad_w):
                flow_np = flow_half[0].cpu().numpy()
                pred_3 = predict_detail_from_ycbcr_ref_mt(
                    ycbcr_ref_hat, flow_np, pad_h, pad_w, reuse_buffers=False, detail_channels=DETAIL_CHANNELS_V14
                )
                raw_3 = np.concatenate([lh1_y_np, hl1_y_np, hh1_y_np], axis=0)
                q_res = _quantize_continuous_luma_detail_np(raw_3 - pred_3, detail_step)
                warp_cost = int(np.count_nonzero(q_res))
                if warp_cost < best_cost:
                    best_wire = q_res
                    best_cost = warp_cost
                    detail_mode = "inter_ycbcr_warp"
                    pred_detail_used = pred_3
                    q_detail_out = q_res.copy()

        if detail_mode == "inter_static":
            flags |= FLAG_DETAIL_INTER
        elif detail_mode == "inter_ycbcr_warp":
            flags |= FLAG_DETAIL_INTER | FLAG_DETAIL_FLOW_WARP

        seg_detail = rans_encode_detail_2d_mt(
            best_wire, num_stripes=4, sign_key=sign_key, frame_nonce=frame_nonce
        )

    # 7. Reconstruct exact decoder-identical LL1_hat & YCbCr_hat DPB state via C++ NEON iDWT
    b_hat = b_pred + codec.decoder(r_hat_scaled * g_dec)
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
        detail_channels=DETAIL_CHANNELS_V14,
    )
    ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(dtype=dtype).to(device=device)
    q_dpb = q_detail_out

    # 8. Assemble NAL Unit
    header = struct.pack(
        NAL_HDR_FMT,
        RV1_MAGIC,
        flags,
        ft_and_q,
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
        "q_level": q_quant,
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
    magic, flags, ft_and_q, gop_id, frame_idx, ref_idx, orig_w, orig_h, stc_len, d_step = struct.unpack_from(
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
        NAL_HDR_FMT, magic, new_flags, ft_and_q, gop_id, frame_idx, ref_idx, orig_w, orig_h, 0, d_step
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
    need_ll1_ref: bool = True,
) -> Dict[str, Any]:
    """
    Decode binary RV1 v1.4 NAL unit with continuous variable-rate gain decoding, 3-wavefront SC-ChARM,
    async 4:2:0 2D-context detail rANS, and L1-cached ARM NEON 2-level inverse lifting DWT.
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

    magic, flags, ft_and_q, gop_id, frame_idx, ref_idx, orig_w, orig_h, stc_len, detail_step = struct.unpack_from(
        NAL_HDR_FMT, nal_bytes, 0
    )
    if magic != RV1_MAGIC:
        raise ValueError("Invalid RV1 NAL magic")
    frame_type, q_level = unpack_frame_type_and_q(ft_and_q)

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
    hc = codec.latent_ch // 2
    z_shape = (codec.hyper_ch, pad_h // 64, pad_w // 64)
    y_shape = (codec.latent_ch, pad_h // 16, pad_w // 16)
    v_shape = (codec.motion_ch, pad_h // 32, pad_w // 32)
    b_shape = (1, 12, pad_h // 4, pad_w // 4)
    det_ch = int(seg_detail[1]) if (len_detail >= 2 and seg_detail[0] == 0xD2) else DETAIL_CHANNELS_V14
    det_shape = (det_ch, pad_h // 2, pad_w // 2)

    frame_digest = _compute_provenance_digest(
        gop_id, frame_idx, ref_idx, orig_w, orig_h, ft_and_q,
        seg_hyper, seg_motion, seg_anchor, seg_non_anchor, gop_anchor_digest,
    )

    # Launch async 2D-context detail rANS (+ STC verification when present) IMMEDIATELY on bg_pool(4)!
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
                and q_detail_ref.shape == det_shape
            )
            else None
        )
        _k_steg = subkeys["k_steg"] if subkeys is not None else None

        def _bg_detail_and_stc():
            t0 = time.perf_counter()
            dw = rans_decode_detail_2d_mt(
                seg_detail,
                det_shape,
                sign_key=sign_key,
                frame_nonce=frame_nonce,
                add_ref=_add_ref,
            )
            t_rd = (time.perf_counter() - t0) * 1000.0
            t_st = 0.0
            sp, pv = None, None
            if (flags & FLAG_HAS_STC) and stc_len > 0 and _k_steg is not None:
                ts0 = time.perf_counter()
                c_band = 1 if det_ch == 3 else 3
                sp = extract_wet_paper_stc_subbands(dw[0:c_band], dw[c_band : 2 * c_band], _k_steg, stc_len)
                if pqc_dsa_pk is not None and len(sp) == 3309:
                    pv = mldsa65_verify(pqc_dsa_pk, frame_digest, sp)
                t_st = (time.perf_counter() - ts0) * 1000.0
            return dw, t_rd, sp, pv, t_st

        detail_future = _DETAIL_BG_POOL.submit(_bg_detail_and_stc)

    # 1. Decode Hyperprior + Motion + 3-Wavefront SC-ChARM Base Latents
    t_rans_base_0 = time.perf_counter()
    g_cache = getattr(codec, "_eval_gain_cache", None)
    if g_cache is None:
        g_cache = {}
        codec._eval_gain_cache = g_cache
    g_key = (round(q_level, 5), str(device), dtype, codec.log_gain_dec._version, codec.log_gain_v_dec._version)
    g_pair = g_cache.get(g_key)
    if g_pair is None:
        _, g_dec = codec.get_rate_gains(q_level)
        _, gv_dec = codec.get_motion_gains(q_level)
        g_pair = (g_dec.to(device=device, dtype=dtype), gv_dec.to(device=device, dtype=dtype))
        if len(g_cache) < 128:
            g_cache[g_key] = g_pair
    g_dec, gv_dec = g_pair

    z_cache = getattr(codec, "_eval_z_sidx_cache", None)
    z_key = (z_shape, codec.z_log_scale._version)
    if z_cache is not None and z_cache[0] == z_key:
        z_sidx_full = z_cache[1]
    else:
        z_sidx = log_sigmas_to_scale_indices_torch(codec.z_log_scale).cpu().numpy()[0]
        z_sidx_full = np.broadcast_to(z_sidx, z_shape).copy()
        codec._eval_z_sidx_cache = (z_key, z_sidx_full)

    z_int_wire = rans_decode_gaussian_idx_mt(seg_hyper, z_sidx_full)
    z_int = decrypt_hyperprior_symbols(z_int_wire, subkeys["k_enc"], frame_idx) if subkeys else z_int_wire
    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=dtype) + codec.z_mean.to(device=device, dtype=dtype)

    has_motion = bool((flags & FLAG_HAS_MOTION) and y_ref_hat is not None and len_motion > 0)
    v_hat: Optional[torch.Tensor] = None
    if has_motion and y_ref_hat is not None:
        v_cache = getattr(codec, "_eval_v_sidx_cache", None)
        v_key = (v_shape, codec.motion.v_log_scale._version)
        if v_cache is not None and v_cache[0] == v_key:
            v_sidx_full = v_cache[1]
        else:
            v_sidx = log_sigmas_to_scale_indices_torch(codec.motion.v_log_scale).cpu().numpy()[0]
            v_sidx_full = np.broadcast_to(v_sidx, v_shape).copy()
            codec._eval_v_sidx_cache = (v_key, v_sidx_full)
        v_int = rans_decode_gaussian_idx_mt(seg_motion, v_sidx_full)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=dtype) * gv_dec

    even_mask, odd_mask = codec.context.get_checkerboard_mask((1, hc, pad_h // 16, pad_w // 16), device, dtype)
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

    len_wf1 = struct.unpack_from("<I", seg_anchor, 0)[0]
    wf1_bytes = seg_anchor[4 : 4 + len_wf1]
    wf2_bytes = seg_anchor[4 + len_wf1 :]
    wf3_bytes = seg_non_anchor

    # Wavefront 1: Queue lightweight motion.decode_stage1 (<0.3 ms) + psi BEFORE sidx_wf1 readback,
    # and overlap heavy H/2 LL1 warp (decode_stage2) on GPU during CPU WF2 rANS!
    phi = codec.hyper.decode(z_hat)
    mu_a1, sidx_wf1_t = codec.context.predict_wf1_idx(phi)
    mot_h16: Optional[torch.Tensor] = None
    y_ref_dev: Optional[torch.Tensor] = None
    if has_motion and v_hat is not None and y_ref_hat is not None:
        y_ref_dev = y_ref_hat if (y_ref_hat.device == device and y_ref_hat.dtype == dtype) else y_ref_hat.to(device=device, dtype=dtype)
        mot_h16, temp_ent_ctx = codec.motion.decode_stage1(v_hat)
        psi = codec.context.fuse_prior(phi, temp_ent_ctx)
        b_pred = None
    else:
        psi = codec.context.fuse_prior(phi, None)
        b_pred = codec.motion.neutral_base_prior(b_shape, device, dtype)
    sidx_wf1 = sidx_wf1_t[0].cpu().numpy()

    rans_decode_checkerboard_idx_mt(
        wf1_bytes, sidx_wf1, 0, r_bar_buf[:hc], sign_key=sign_key, frame_nonce=frame_nonce
    )
    ra1_t = torch.from_numpy(r_bar_buf[:hc]).unsqueeze(0).to(device=device, dtype=dtype)
    ra_even_masked = (ra1_t + mu_a1) * even_mask

    # Wavefront 2: Compute sidx_wf2 + lightweight flow_half (no H/2 grid_sample yet!)
    mu_a2, mu_b1, sidx_wf2_t = codec.context.predict_wf2_idx(ra_even_masked, psi)
    flow_half: Optional[torch.Tensor] = None
    mot_alpha: Optional[torch.Tensor] = None
    if mot_h16 is not None and y_ref_dev is not None:
        flow_half, mot_alpha = codec.motion.decode_flow_and_alpha(mot_h16, y_ref_dev.shape[-2:])
    sidx_wf2 = sidx_wf2_t[0].cpu().numpy()

    warp_pred_future = None
    if has_detail_stream and is_flow_warped_detail and ycbcr_ref_hat is not None and flow_half is not None:
        flow_np = flow_half[0].cpu().numpy()
        warp_pred_future = _DETAIL_BG_POOL.submit(
            predict_detail_from_ycbcr_ref_mt, ycbcr_ref_hat, flow_np, pad_h, pad_w, True, det_ch
        )

    rans_decode_checkerboard_idx_mt(
        wf2_bytes, sidx_wf2, 2, r_bar_buf, sign_key=sign_key, frame_nonce=frame_nonce
    )
    wf2_t = torch.from_numpy(r_bar_buf).unsqueeze(0).to(device=device, dtype=dtype)
    ra_full_hat = ra_even_masked + (wf2_t[:, :hc] + mu_a2) * odd_mask
    rb_even_masked = (wf2_t[:, hc:] + mu_b1) * even_mask

    # Wavefront 3: Compute sidx_wf3 FIRST, then run heavy H/2 warp_and_dwt_base on GPU during CPU WF3 rANS!
    mu_b2, sidx_wf3_t = codec.context.predict_wf3_idx(ra_full_hat, rb_even_masked, psi)
    sidx_wf3 = sidx_wf3_t[0].cpu().numpy()

    if y_ref_dev is not None and flow_half is not None and mot_alpha is not None:
        b_pred, _ = codec.motion.warp_and_dwt_base(y_ref_dev, flow_half, mot_alpha)
        _commit_gpu()

    rans_decode_checkerboard_idx_mt(
        wf3_bytes, sidx_wf3, 1, r_bar_buf[hc:], sign_key=sign_key, frame_nonce=frame_nonce ^ WF3_NONCE_TAG
    )
    rb2_t = torch.from_numpy(r_bar_buf[hc:]).unsqueeze(0).to(device=device, dtype=dtype)
    rb_full_hat = rb_even_masked + (rb2_t + mu_b2) * odd_mask
    r_hat_unscaled = torch.cat([ra_full_hat, rb_full_hat], dim=1) * g_dec
    _commit_gpu()
    t_rans_base_ms = (time.perf_counter() - t_rans_base_0) * 1000.0

    # 2. Lightweight Synthesis (GPU, 71.8k params) — single GPU->CPU readback at b_hat!
    t_synth_0 = time.perf_counter()
    b_hat = b_pred + codec.decoder(r_hat_unscaled)
    b_hat_np = b_hat.float().cpu().numpy()[0]
    t_synth_ms = (time.perf_counter() - t_synth_0) * 1000.0

    # 3. Collect Overlapped Detail rANS (+ Optional Y-Warped Detail Predictor & STC Verify)
    t_rans_detail_ms = 0.0
    t_stc_ms = 0.0
    stc_payload: Optional[bytes] = None
    provenance_verified: Optional[bool] = None
    q_detail_hat: Optional[np.ndarray] = None
    pred_detail: Optional[np.ndarray] = None

    if detail_future is not None:
        q_detail_hat, t_rans_detail_ms, stc_payload, provenance_verified, t_stc_ms = detail_future.result()
    if warp_pred_future is not None:
        tw0 = time.perf_counter()
        pred_detail = warp_pred_future.result()
        t_rans_detail_ms += (time.perf_counter() - tw0) * 1000.0

    # 4. L1-Cached 3-Row Sliding-Window ARM NEON 2-Level Inverse DWT + BT.709 RGB
    t_idwt_0 = time.perf_counter()
    use_ll1_f16 = (dtype == torch.float16)
    rgb_np, half_np, ll1_np, ycbcr_rec_np = inv_dwt_2level_v13_mt(
        b_hat_np,
        q_detail_hat,
        pred_detail,
        float(detail_step),
        CHROMA_DETAIL_SCALE,
        pad_h,
        pad_w,
        orig_h,
        orig_w,
        need_half_rgb=True,
        need_ll1=need_ll1_ref,
        need_ycbcr_padded=need_ycbcr_ref,
        ll1_f16=use_ll1_f16,
        detail_channels=det_ch,
    )
    rgb_hat = torch.from_numpy(rgb_np).unsqueeze(0)
    half_rgb = torch.from_numpy(half_np).unsqueeze(0)
    ll1_hat_t = None
    if need_ll1_ref and ll1_np is not None:
        if use_ll1_f16:
            ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(device=device)
        else:
            ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(dtype=dtype, device=device)

    t_idwt_ms = (time.perf_counter() - t_idwt_0) * 1000.0
    t_total_ms = (time.perf_counter() - t_total_0) * 1000.0

    return {
        "rgb_hat": rgb_hat.float(),
        "half_res_rgb": half_rgb.float(),
        "y_hat": ll1_hat_t,
        "ll1_hat": ll1_hat_t,
        "q_detail_hat": q_detail_hat,
        "ycbcr_hat": ycbcr_rec_np,
        "q_level": q_level,
        "frame_type": frame_type,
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
