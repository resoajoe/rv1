"""
Resoa-V1 (RV1) v1.5 Binary NAL Bitstream, Bayesian RDOQ, Per-Frame Merkle STC,
Seekable Multi-Frame RV1V Video Container, and Zero-Transcode SFU Layer Dropper.

v1.5 Upgrades:
  - Closed-form Encoder-Only Bayesian RDOQ across SC-ChARM wavefronts, motion `v`, and hyperprior `z`
  - 8x8 Zero-Tile RDO Gate on 4:2:0 Level-1 luma detail subbands (`0xD2` format-compatible)
  - 1,428-param CrossBandDetailPredictor (`b_hat -> LH1_Y, HL1_Y, HH1_Y` prior) active in both
    full decoding and zero-transcode SFU Segment-3 drops
  - Full-GOP Per-Frame Provenance: Keyframe FIPS-204 ML-DSA-65 (3,309 B) + P-Frame Causal-DAG
    32-byte SHAKE-256 Merkle Authenticator embedded via Wet-Paper Viterbi STC (h=7) across all 4 detail modes
  - Seekable Multi-Frame `RV1V` Stream Container with O(1) GOP/Frame Index Table
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import json
import math
import os
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from rv1_core import (
    ResoaV1Codec,
    decrypt_hyperprior_symbols,
    derive_gop_subkeys,
    encrypt_hyperprior_symbols,
    get_gop_frame_qp,
    get_gop_reference,
    is_gop_reference_frame,
    log_sigmas_to_scale_indices_torch,
    pad_to_multiple,
    q_level_to_lambda,
    rdoq_gaussian_quantize,
    rgb_to_ycbcr,
    scale_indices_to_sigmas_torch,
    unpad_frame,
    validate_gop_size,
    ycbcr_to_rgb,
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
    rans_encode_checkerboard_idx_mt,
    rans_encode_detail_2d_mt,
    rans_encode_gaussian_mt,
)
from rv1_stc import embed_wet_paper_stc_subbands, extract_wet_paper_stc_subbands

_DETAIL_BG_POOL = ThreadPoolExecutor(max_workers=1)

RV1_MAGIC = b"RV1\x00"
RV1_CONTAINER_MAGIC = b"RV1V"
RV1_CONTAINER_VERSION = 1
RV1_VERSION = 3  # Wire NAL version stored in flags bits[7:6]
CHROMA_DETAIL_SCALE = 2.0
DETAIL_CHANNELS_V14 = 3  # 4:2:0 wavelet luma detail: (LH1_Y, HL1_Y, HH1_Y)
PFRAME_MERKLE_TAG_LEN = 32
MLDSA65_SIG_LEN = 3309

FLAG_PQC_HDR = 1 << 0
FLAG_HAS_MOTION = 1 << 1
FLAG_HAS_DETAIL = 1 << 2
FLAG_HAS_STC = 1 << 3
FLAG_DETAIL_INTER = 1 << 4
FLAG_DETAIL_FLOW_WARP = 1 << 5

CONTAINER_FLAG_PQC_ENCRYPTED = 1 << 0
CONTAINER_FLAG_HAS_DSA_PUBKEY = 1 << 1
CONTAINER_FLAG_MERKLE_STC = 1 << 2
CONTAINER_FLAG_10BIT_HDR = 1 << 3
CONTAINER_FLAG_BT2020_PQ = 1 << 4

FRAME_INTRA = 0
FRAME_ANCHOR_P = 1
FRAME_INTER_P = 2

NAL_HDR_FMT = "<4sBBHHHHHHf"  # 22 bytes
NAL_HDR_SIZE = struct.calcsize(NAL_HDR_FMT)
PQC_HDR_SIZE = 1088 + 12  # ML-KEM-768 ciphertext (1088B) + 12B nonce
OFFSET_TBL_FMT = "<5I"  # 20 bytes: hyper, motion, anchor(wf1+wf2), non_anchor(wf3), detail
OFFSET_TBL_SIZE = struct.calcsize(OFFSET_TBL_FMT)
WF3_NONCE_TAG = 0x3333333333333333

# RV1V Container Header (28 bytes) + Index Entry (16 bytes)
CONTAINER_HDR_FMT = "<4sBBHHHHHI B3s HH"
CONTAINER_HDR_SIZE = struct.calcsize(CONTAINER_HDR_FMT)
CONTAINER_IDX_FMT = "<IIHHBBH"
CONTAINER_IDX_SIZE = struct.calcsize(CONTAINER_IDX_FMT)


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
    Cryptographically bound provenance digest:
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


def compute_pframe_merkle_tag(
    k_auth: bytes,
    gop_anchor_digest: bytes,
    ref_frame_digest: Optional[bytes],
    frame_digest: bytes,
) -> bytes:
    """
    v1.5 32-byte (256-bit) Post-Quantum Causal-DAG Merkle Authenticator for P-frames.
    Binds the P-frame digest to both the ML-DSA-65-signed GOP keyframe anchor digest AND
    its immediate causal GOP reference frame's digest, catching frame drops, reordering,
    cross-GOP splicing, or 1-bit base/stego tampering.
    """
    anchor = gop_anchor_digest if (gop_anchor_digest and len(gop_anchor_digest) == 32) else (b"\x00" * 32)
    ref_d = ref_frame_digest if (ref_frame_digest and len(ref_frame_digest) == 32) else anchor
    payload = b"RV1_MERKLE_DAG_V1_5|" + k_auth + anchor + ref_d + frame_digest
    return hashlib.shake_256(payload).digest(PFRAME_MERKLE_TAG_LEN)


def _derive_frame_steg_key(k_steg_base: bytes, frame_idx: int) -> bytes:
    """Frame-unique steganographic coprime cover key (Frame 0 preserves v1.4 base k_steg compatibility)."""
    if frame_idx == 0:
        return k_steg_base
    return hashlib.shake_256(k_steg_base + b"|F|" + int(frame_idx).to_bytes(4, "little")).digest(32)


def _quantize_continuous_luma_detail_np(detail_3: np.ndarray, step: float, deadzone: float = 0.55) -> np.ndarray:
    """Fast vectorized dead-zone quantization of [3, H/2, W/2] luma detail residual (LH1_Y, HL1_Y, HH1_Y)."""
    scales = np.array([step, step, step * 1.35], dtype=np.float32)[:, None, None]
    w = detail_3 / scales
    q = np.rint(w)
    q[np.abs(w) < deadzone] = 0.0
    return q.astype(np.int32)


def _quantize_rdoq_luma_detail_np(
    res_3: np.ndarray,
    step: float,
    q_level: float,
    use_rdoq: bool = True,
    preserve_stc_cover: bool = False,
) -> np.ndarray:
    """
    v1.5 Rate-Adaptive Dead-Zone + Vectorized 8x8 Zero-Tile RDO Gate for 4:2:0 Level-1 Detail.
    Prunes isolated noisy 8x8 camera-grain tiles whose 0xD2 tile-open + rANS bit cost exceeds
    Lambda(q) * biorthogonal wavelet energy gain, requiring zero decoder changes.
    """
    if not use_rdoq:
        return _quantize_continuous_luma_detail_np(res_3, step, deadzone=0.55)

    # Smoothly widen dead-zone at low rates and tighten at high rates
    qn = max(0.0, min(3.0, float(q_level)))
    dz = 0.68 - 0.045 * qn  # 0.68 at q=0.0 -> 0.545 at q=3.0
    scales = np.array([step, step, step * 1.35], dtype=np.float32)[:, None, None]
    w = res_3 / scales
    q = np.rint(w)
    q[np.abs(w) < dz] = 0.0
    q_i32 = q.astype(np.int32)

    C, H2, W2 = q_i32.shape
    if (H2 & 7) != 0 or (W2 & 7) != 0:
        return q_i32

    # Vectorized 8x8 tile RDO check: J(keep) = est_bits + lambda_w * err_keep vs J(zero) = 0.15 + lambda_w * err_zero
    th, tw = H2 // 8, W2 // 8
    qt = q_i32.reshape(C, th, 8, tw, 8)
    rt = res_3.reshape(C, th, 8, tw, 8)
    st = scales.reshape(C, 1, 1, 1, 1)

    nz = np.count_nonzero(qt, axis=(2, 4))  # [C, th, tw]
    # Biorthogonal LeGall 5/3 synthesis energy weights: LH1/HL1 ~ 0.5, HH1 ~ 0.25
    # Scale effective detail Lagrangian as (0.052 / step)^2 when finer high-rate detail_step < 0.052 is requested
    band_energy_w = np.array([0.52, 0.52, 0.28], dtype=np.float32)[:, None, None]
    step_boost = max(1.0, (0.052 / max(float(step), 1e-4)) ** 2) if qn >= 2.8 else 1.0
    lmbda_d = q_level_to_lambda(qn) * step_boost * (255.0 ** 2) * 0.26 * band_energy_w

    rec_err = rt - qt.astype(np.float32) * st
    sse_zero = np.sum(rt * rt, axis=(2, 4))
    sse_keep = np.sum(rec_err * rec_err, axis=(2, 4))
    mse_saved = np.maximum(sse_zero - sse_keep, 0.0)

    # Opening a non-zero 8x8 tile in 0xD2 costs ~5.5 bits tile header/context + ~3.4 bits per nonzero symbol
    est_bits = 5.5 + 3.4 * nz.astype(np.float32)
    prune_mask = (nz > 0) & (est_bits > lmbda_d * mse_saved)

    if preserve_stc_cover:
        # On 3,309-byte ML-DSA-65 keyframes, only prune single-spike tiles on LH1/HL1 so dry cover stays abundant
        prune_mask[0] &= (nz[0] <= 1)
        prune_mask[1] &= (nz[1] <= 1)

    if np.any(prune_mask):
        keep_mask = (~prune_mask)[:, :, None, :, None]
        qt = np.where(keep_mask, qt, 0)
        q_i32 = qt.reshape(C, H2, W2)

    return q_i32


def _dequantize_luma_detail_np(q_3: np.ndarray, step: float) -> np.ndarray:
    scales = np.array([step, step, step * 1.35], dtype=np.float32)[:, None, None]
    return q_3.astype(np.float32) * scales


def _estimate_detail_wire_cost(q_3: np.ndarray) -> float:
    """Fast proxy of 0xD2 8x8 tile + symbol entropy cost for 4-way detail mode selection."""
    C, H2, W2 = q_3.shape
    nz_syms = int(np.count_nonzero(q_3))
    if (H2 & 7) == 0 and (W2 & 7) == 0:
        qt = q_3.reshape(C, H2 // 8, 8, W2 // 8, 8)
        nz_tiles = int(np.count_nonzero(np.any(qt != 0, axis=(2, 4))))
        return 1.65 * nz_tiles + 1.0 * nz_syms
    return float(nz_syms)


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
    ref_frame_digest: Optional[bytes] = None,
    enable_pframe_stc: bool = False,
    q_level: Optional[float] = None,
    use_rdoq: bool = True,
    f_ref_hat: Optional[torch.Tensor] = None,
    rdo_steps: int = 0,
    color_space: str = "bt709",
) -> Tuple[bytes, torch.Tensor, Dict[str, Any]]:
    """
    Encode a single RGB frame [1, 3, H, W] in [0, 1] into a binary RV1 v1.6 NAL packet.
    Supports continuous variable-rate quality `q_level` in [0.0, 3.0], DCVC-TCM temporal feature
    propagation (`f_ref_hat`), encoder-only Semidefinite Latent RDO (`rdo_steps`), Bayesian RDOQ,
    CrossBandDetailPredictor, BT.709 / 10-bit BT.2020-PQ HDR, and full-GOP Merkle + ML-DSA-65 STC.
    """
    codec.eval()
    param = next(codec.parameters())
    device, dtype = param.device, param.dtype
    rgb = rgb_frame.to(device=device, dtype=dtype)
    ycbcr_raw = rgb_to_ycbcr(rgb, color_space=color_space)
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

    # 3. Phase-Coherent 2-Scale LL1 Wavelet Motion + Deblur Refiner + Temporal Entropy Context
    seg_motion = b""
    flow_half: Optional[torch.Tensor] = None
    f_warp_h8_enc: Optional[torch.Tensor] = None
    if y_ref_hat is None:
        b_pred = codec.motion.neutral_base_prior(b_t.shape, device, dtype)
        alpha = torch.zeros_like(b_t)
        temp_ent_ctx = None
    else:
        flags |= FLAG_HAS_MOTION
        ll1_ref_d = y_ref_hat.to(device=device, dtype=dtype)
        v_scaled = codec.motion.encode(LL1, ll1_ref_d) * gv_enc
        v_sidx_t = log_sigmas_to_scale_indices_torch(codec.motion.v_log_scale)
        v_sig_q = scale_indices_to_sigmas_torch(v_sidx_t)
        if use_rdoq:
            v_q = rdoq_gaussian_quantize(v_scaled, v_sig_q, gv_dec, q_quant, kappa=0.14)
        else:
            v_q = torch.round(v_scaled.float())
        v_int = v_q.to(torch.int32).cpu().numpy()[0]
        v_sigma = torch.exp(torch.clamp(codec.motion.v_log_scale.float(), min=-2.2, max=3.6))
        v_sigma_np = v_sigma.expand_as(v_scaled).cpu().numpy()[0]
        seg_motion = rans_encode_gaussian_mt(v_int, v_sigma_np, num_stripes=4)
        v_hat = torch.from_numpy(v_int).unsqueeze(0).to(device=device, dtype=dtype) * gv_dec
        f_ref_d = f_ref_hat.to(device=device, dtype=dtype) if f_ref_hat is not None else None
        b_pred, flow_half, _, alpha, temp_ent_ctx = codec.motion.decode_with_context(
            v_hat, ll1_ref_d, f_ref_hat=f_ref_d
        )
        f_warp_h8_enc = getattr(codec.motion, "_last_f_warp_h8", None)

    # 4. Feature-Domain Conditional Analysis + Optional Semidefinite Latent RDO + Centered Encrypted Hyperprior
    x_cond = torch.cat([b_t - b_pred, b_t * (1.0 - alpha), b_pred], dim=1)
    r_scaled = codec.encoder(x_cond, f_warp_h8=f_warp_h8_enc) * g_enc

    z_mean_d = codec.z_mean.to(device=device, dtype=dtype)
    z_centered = codec.hyper.encode(r_scaled) - z_mean_d
    if rdo_steps > 0:
        d_gt_luma = torch.cat([LH1[:, 0:1], HL1[:, 0:1], HH1[:, 0:1]], dim=1)
        r_scaled, z_centered = codec.optimize_latents_rdo(
            rgb_target=rgb,
            d_gt_luma=d_gt_luma,
            orig_hw=orig_hw,
            r_init=r_scaled,
            z_init=z_centered,
            b_pred=b_pred,
            temp_ent_ctx=temp_ent_ctx,
            g_dec=g_dec,
            q_level=q_quant,
            detail_step=detail_step,
            include_detail=include_detail,
            steps=rdo_steps,
            color_space=color_space,
            f_warp_h8=f_warp_h8_enc,
        )
    z_sidx_t = log_sigmas_to_scale_indices_torch(codec.z_log_scale)
    z_sig_q = scale_indices_to_sigmas_torch(z_sidx_t)
    if use_rdoq:
        z_q = rdoq_gaussian_quantize(z_centered, z_sig_q, None, q_quant, kappa=0.065)
    else:
        z_q = torch.round(z_centered.float())
    z_int = z_q.to(torch.int32).cpu().numpy()[0]
    z_sigma = torch.exp(torch.clamp(codec.z_log_scale.float(), min=-2.2, max=3.6)).expand_as(z_centered).cpu().numpy()[0]
    z_int_wire = encrypt_hyperprior_symbols(z_int, subkeys["k_enc"], frame_idx) if subkeys else z_int
    seg_hyper = rans_encode_gaussian_mt(z_int_wire, z_sigma, num_stripes=4)

    z_hat = torch.from_numpy(z_int).unsqueeze(0).to(device=device, dtype=dtype) + z_mean_d
    phi = codec.hyper.decode(z_hat)
    psi = codec.context.fuse_prior(phi, temp_ent_ctx)

    # 5. v4.0 5-Wavefront 4-Group SC-ChARM-4G Spatial-Channel RDOQ & Fused 8-Stripe rANS
    gc = codec.latent_ch // 4
    g0, g1, g2, g3 = r_scaled.chunk(4, dim=1)
    even_mask, odd_mask = codec.context.get_checkerboard_mask(g0.shape, device, dtype)

    def _q_wf(diff: torch.Tensor, sidx_t: torch.Tensor, g_slice: torch.Tensor) -> torch.Tensor:
        if use_rdoq:
            return rdoq_gaussian_quantize(diff, scale_indices_to_sigmas_torch(sidx_t), g_slice, q_quant, kappa=0.24)
        return torch.round(diff.float())

    # WF1 (12.5%): G0_even
    mu0e, sidx_wf1_t = codec.context.predict_wf1_idx(phi, psi)
    rb0e = _q_wf(g0 - mu0e, sidx_wf1_t, g_dec[:, 0:gc])
    g0_even = (rb0e.to(dtype) + mu0e) * even_mask

    # WF2 (25%): G0_odd + G1_even
    mu0o, mu1e, sidx_wf2_t = codec.context.predict_wf2_idx(g0_even, psi)
    rb0o = _q_wf(g0 - mu0o, sidx_wf2_t[:, :gc], g_dec[:, 0:gc])
    rb1e = _q_wf(g1 - mu1e, sidx_wf2_t[:, gc:], g_dec[:, gc : 2 * gc])
    g0_full = g0_even + (rb0o.to(dtype) + mu0o) * odd_mask
    g1_even = (rb1e.to(dtype) + mu1e) * even_mask
    ch_acc = codec.context.ch_proj0(g0_full)

    # WF3 (25%): G1_odd + G2_even
    mu1o, mu2e, sidx_wf3_t = codec.context.predict_wf3_idx(g1_even, ch_acc, psi)
    rb1o = _q_wf(g1 - mu1o, sidx_wf3_t[:, :gc], g_dec[:, gc : 2 * gc])
    rb2e = _q_wf(g2 - mu2e, sidx_wf3_t[:, gc:], g_dec[:, 2 * gc : 3 * gc])
    g1_full = g1_even + (rb1o.to(dtype) + mu1o) * odd_mask
    g2_even = (rb2e.to(dtype) + mu2e) * even_mask
    ch_acc = ch_acc + codec.context.ch_proj1(g1_full)

    # WF4 (25%): G2_odd + G3_even
    mu2o, mu3e, sidx_wf4_t = codec.context.predict_wf4_idx(g2_even, ch_acc, psi)
    rb2o = _q_wf(g2 - mu2o, sidx_wf4_t[:, :gc], g_dec[:, 2 * gc : 3 * gc])
    rb3e = _q_wf(g3 - mu3e, sidx_wf4_t[:, gc:], g_dec[:, 3 * gc : 4 * gc])
    g2_full = g2_even + (rb2o.to(dtype) + mu2o) * odd_mask
    g3_even = (rb3e.to(dtype) + mu3e) * even_mask
    ch_acc = ch_acc + codec.context.ch_proj2(g2_full)

    # WF5 (12.5%): G3_odd
    mu3o, sidx_wf5_t = codec.context.predict_wf5_idx(g3_even, ch_acc, psi)
    rb3o = _q_wf(g3 - mu3o, sidx_wf5_t, g_dec[:, 3 * gc : 4 * gc])
    g3_full = g3_even + (rb3o.to(dtype) + mu3o) * odd_mask

    r_hat_scaled = torch.cat([g0_full, g1_full, g2_full, g3_full], dim=1)

    em_f, om_f = even_mask.float(), odd_mask.float()
    rbar_g0 = (rb0e * em_f + rb0o * om_f).to(torch.int32).cpu().numpy()[0]
    rbar_g1 = (rb1e * em_f + rb1o * om_f).to(torch.int32).cpu().numpy()[0]
    rbar_g2 = (rb2e * em_f + rb2o * om_f).to(torch.int32).cpu().numpy()[0]
    rbar_g3 = (rb3e * em_f + rb3o * om_f).to(torch.int32).cpu().numpy()[0]

    wf1_bytes = rans_encode_checkerboard_idx_mt(
        rbar_g0, sidx_wf1_t[0].cpu().numpy(), 0, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
    )
    wf2_bytes = rans_encode_checkerboard_idx_mt(
        np.concatenate([rbar_g0, rbar_g1], axis=0), sidx_wf2_t[0].cpu().numpy(), 2, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce
    )
    wf3_bytes = rans_encode_checkerboard_idx_mt(
        np.concatenate([rbar_g1, rbar_g2], axis=0), sidx_wf3_t[0].cpu().numpy(), 2, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce ^ 0x11111111
    )
    wf4_bytes = rans_encode_checkerboard_idx_mt(
        np.concatenate([rbar_g2, rbar_g3], axis=0), sidx_wf4_t[0].cpu().numpy(), 2, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce ^ 0x22222222
    )
    wf5_bytes = rans_encode_checkerboard_idx_mt(
        rbar_g3, sidx_wf5_t[0].cpu().numpy(), 1, num_stripes=8, sign_key=sign_key, frame_nonce=frame_nonce ^ WF3_NONCE_TAG
    )

    seg_anchor = struct.pack("<IIII", len(wf1_bytes), len(wf2_bytes), len(wf3_bytes), len(wf4_bytes)) + wf1_bytes + wf2_bytes + wf3_bytes + wf4_bytes
    seg_non_anchor = wf5_bytes

    frame_digest = _compute_provenance_digest(
        gop_id, frame_idx, ref_idx, orig_w, orig_h, ft_and_q,
        seg_hyper, seg_motion, seg_anchor, seg_non_anchor, gop_anchor_digest,
    )

    # 6. Reconstruct Base `b_hat`, TCM Feature State `f_hat` & CrossBandDetailPredictor Prior `d_base_pred`
    dec_out, f_hat_e = codec.decoder.forward_with_tcm(
        r_hat_scaled * g_dec, tcm_ch=codec.motion.tcm_ch, f_warp_h8=f_warp_h8_enc
    )
    b_hat_raw = b_pred + dec_out
    b_hat = b_hat_raw + codec.post_fuse(torch.cat([b_hat_raw, b_pred], dim=1))
    b_hat_np = b_hat.float().cpu().numpy()[0]
    d_base_pred_np = codec.detail_predictor(b_hat).float().cpu().numpy()[0]  # [3, H/2, W/2]

    # 7. 4:2:0 Luma Level-1 Detail + 4-Way Adaptive Prior/Inter/Warp + Full-GOP Merkle/ML-DSA-65 STC
    seg_detail = b""
    stc_stats: Dict[str, float] = {}
    stc_payload_len = 0
    q_detail_for_idwt: Optional[np.ndarray] = None
    pred_detail_used: Optional[np.ndarray] = d_base_pred_np
    q_dpb: Optional[np.ndarray] = None
    detail_mode = "sfu_base_prior"

    if include_detail and detail_step > 0.0:
        flags |= FLAG_HAS_DETAIL
        lh1_y_np = LH1[:, 0:1].float().cpu().numpy()[0]
        hl1_y_np = HL1[:, 0:1].float().cpu().numpy()[0]
        hh1_y_np = HH1[:, 0:1].float().cpu().numpy()[0]
        raw_3 = np.concatenate([lh1_y_np, hl1_y_np, hh1_y_np], axis=0)

        payload_to_embed: Optional[bytes] = None
        if stc_payload_override is not None:
            payload_to_embed = stc_payload_override
        elif pqc_dsa_sk is not None and subkeys is not None:
            payload_to_embed = mldsa65_sign(pqc_dsa_sk, frame_digest)
        elif enable_pframe_stc and raw_ft != FRAME_INTRA and subkeys is not None and gop_anchor_digest is not None:
            payload_to_embed = compute_pframe_merkle_tag(
                subkeys["k_auth"], gop_anchor_digest, ref_frame_digest, frame_digest
            )

        need_large_cover = payload_to_embed is not None and len(payload_to_embed) > 256

        # Mode (0, 0): Cross-band neural base prior residual (`d_base_pred`)
        res_base = raw_3 - d_base_pred_np
        best_wire = _quantize_rdoq_luma_detail_np(
            res_base, detail_step, q_quant, use_rdoq=use_rdoq, preserve_stc_cover=need_large_cover
        )
        best_cost = _estimate_detail_wire_cost(best_wire)
        best_res_for_stc = res_base
        pred_detail_used = d_base_pred_np
        detail_mode = "intra_base_prior"

        # Mode (1, 0): Static inter delta against previous frame's full quantized subband
        if not need_large_cover and q_detail_ref is not None and q_detail_ref.shape == raw_3.shape:
            ref_cont = _dequantize_luma_detail_np(q_detail_ref, detail_step)
            res_static = raw_3 - ref_cont
            static_diff = _quantize_rdoq_luma_detail_np(
                res_static, detail_step, q_quant, use_rdoq=use_rdoq, preserve_stc_cover=False
            )
            static_cost = _estimate_detail_wire_cost(static_diff)
            if static_cost < best_cost:
                best_wire = static_diff
                best_cost = static_cost
                best_res_for_stc = res_static
                pred_detail_used = None
                detail_mode = "inter_static"

        # Modes (1, 1) & (0, 1): Flow-warped YCbCr detail predictor & fused base+warp predictor
        if not need_large_cover and ycbcr_ref_hat is not None and flow_half is not None and ycbcr_ref_hat.shape == (3, pad_h, pad_w):
            flow_np = flow_half[0].float().cpu().numpy()
            warp_pred_3 = predict_detail_from_ycbcr_ref_mt(
                ycbcr_ref_hat, flow_np, pad_h, pad_w, reuse_buffers=False, detail_channels=DETAIL_CHANNELS_V14
            )
            res_warp = raw_3 - warp_pred_3
            q_warp = _quantize_rdoq_luma_detail_np(
                res_warp, detail_step, q_quant, use_rdoq=use_rdoq, preserve_stc_cover=False
            )
            warp_cost = _estimate_detail_wire_cost(q_warp)
            if warp_cost < best_cost:
                best_wire = q_warp
                best_cost = warp_cost
                best_res_for_stc = res_warp
                pred_detail_used = warp_pred_3
                detail_mode = "inter_ycbcr_warp"

            fused_pred_3 = 0.35 * d_base_pred_np + 0.65 * warp_pred_3
            res_fused = raw_3 - fused_pred_3
            q_fused = _quantize_rdoq_luma_detail_np(
                res_fused, detail_step, q_quant, use_rdoq=use_rdoq, preserve_stc_cover=False
            )
            fused_cost = _estimate_detail_wire_cost(q_fused)
            if fused_cost < best_cost:
                best_wire = q_fused
                best_cost = fused_cost
                best_res_for_stc = res_fused
                pred_detail_used = fused_pred_3
                detail_mode = "inter_fused_prior_warp"

        # Embed Wet-Paper Viterbi STC (h=7) directly into `best_wire` (works across ALL 4 detail modes!)
        if payload_to_embed is not None and subkeys is not None:
            total_bits_needed = (len(payload_to_embed) + 2) * 8
            if total_bits_needed * 2 <= best_wire[0:1].size + best_wire[1:2].size:
                k_steg_f = _derive_frame_steg_key(subkeys["k_steg"], frame_idx)
                qlh_s, qhl_s, stc_stats = embed_wet_paper_stc_subbands(
                    best_res_for_stc[0:1],
                    best_res_for_stc[1:2],
                    best_wire[0:1],
                    best_wire[1:2],
                    detail_step,
                    payload_to_embed,
                    k_steg_f,
                )
                best_wire = np.concatenate([qlh_s, qhl_s, best_wire[2:3]], axis=0)
                flags |= FLAG_HAS_STC
                stc_payload_len = len(payload_to_embed)

        if detail_mode == "inter_static":
            flags |= FLAG_DETAIL_INTER
            assert q_detail_ref is not None
            q_detail_for_idwt = (best_wire + q_detail_ref).astype(np.int32, copy=True)
        elif detail_mode == "inter_ycbcr_warp":
            flags |= FLAG_DETAIL_INTER | FLAG_DETAIL_FLOW_WARP
            q_detail_for_idwt = best_wire.astype(np.int32, copy=True)
        elif detail_mode == "inter_fused_prior_warp":
            flags |= FLAG_DETAIL_FLOW_WARP
            q_detail_for_idwt = best_wire.astype(np.int32, copy=True)
        else:
            q_detail_for_idwt = best_wire.astype(np.int32, copy=True)

        seg_detail = rans_encode_detail_2d_mt(
            best_wire, num_stripes=4, sign_key=sign_key, frame_nonce=frame_nonce
        )

    # 8. Reconstruct exact decoder-identical LL1_hat, YCbCr_hat & in-place C++ q_dpb via NEON iDWT
    _, _, ll1_np, ycbcr_rec_np = inv_dwt_2level_v13_mt(
        b_hat_np,
        q_detail_for_idwt if include_detail else None,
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
    if include_detail and q_detail_for_idwt is not None:
        q_dpb = q_detail_for_idwt
    ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(dtype=dtype).to(device=device)

    # 9. Assemble NAL Unit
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
        "f_hat": f_hat_e,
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


_PINNED_XFER_CACHE: Dict[Tuple[Tuple[int, ...], torch.dtype], torch.Tensor] = {}


def _gpu_to_f32_numpy(t: torch.Tensor) -> np.ndarray:
    """Device tensor -> fresh CPU float32 ndarray (uses cached pinned FP16 staging on CUDA)."""
    if t.device.type != "cuda" or t.dtype != torch.float16:
        return t.float().cpu().numpy()
    key = (tuple(t.shape), t.dtype)
    buf = _PINNED_XFER_CACHE.get(key)
    if buf is None:
        buf = torch.empty(t.shape, dtype=t.dtype).pin_memory()
        if len(_PINNED_XFER_CACHE) < 8:
            _PINNED_XFER_CACHE[key] = buf
    buf.copy_(t)
    return buf.float().numpy()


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
    ref_frame_digest: Optional[bytes] = None,
    need_ycbcr_ref: bool = False,
    need_ll1_ref: bool = True,
    need_half_rgb: bool = True,
    f_ref_hat: Optional[torch.Tensor] = None,
    color_space: str = "bt709",
    use_gpu_idwt: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Decode binary RV1 v1.5 NAL unit with continuous variable-rate gain decoding, 3-wavefront SC-ChARM,
    CrossBandDetailPredictor, async 4:2:0 2D-context detail rANS, full-GOP ML-DSA-65 + Merkle STC
    verification, and L1-cached ARM NEON 2-level inverse lifting DWT.
    """
    t_total_0 = time.perf_counter()
    codec.eval()
    param = next(codec.parameters())
    device, dtype = param.device, param.dtype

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

    detail_future = None
    has_detail_stream = bool((flags & FLAG_HAS_DETAIL) and len_detail > 0)
    is_detail_inter = bool(flags & FLAG_DETAIL_INTER)
    is_flow_warped_detail = bool(flags & FLAG_DETAIL_FLOW_WARP)
    # Modes needing CrossBandDetailPredictor: SFU drop, intra_base_prior (0,0), and inter_fused_prior_warp (0,1)
    needs_base_detail_prior = (not has_detail_stream) or (not is_detail_inter)

    if has_detail_stream:
        has_stc_stream = bool((flags & FLAG_HAS_STC) and stc_len > 0)
        # If no STC is embedded on an inter_static frame, C++ can add q_detail_ref directly inside stripe threads!
        _fast_add_ref = (
            q_detail_ref
            if (
                is_detail_inter
                and not is_flow_warped_detail
                and not has_stc_stream
                and q_detail_ref is not None
                and q_detail_ref.shape == det_shape
            )
            else None
        )
        _k_steg = _derive_frame_steg_key(subkeys["k_steg"], frame_idx) if subkeys is not None else None
        _k_auth = subkeys["k_auth"] if subkeys is not None else None

        def _bg_detail_and_stc():
            t0 = time.perf_counter()
            dw = rans_decode_detail_2d_mt(
                seg_detail,
                det_shape,
                sign_key=sign_key,
                frame_nonce=frame_nonce,
                add_ref=_fast_add_ref,
            )
            t_rd = (time.perf_counter() - t0) * 1000.0
            t_st = 0.0
            sp, pv = None, None
            if has_stc_stream and _k_steg is not None:
                ts0 = time.perf_counter()
                c_band = 1 if det_ch == 3 else 3
                sp = extract_wet_paper_stc_subbands(dw[0:c_band], dw[c_band : 2 * c_band], _k_steg, stc_len)
                if stc_len == MLDSA65_SIG_LEN and pqc_dsa_pk is not None and len(sp) == MLDSA65_SIG_LEN:
                    pv = mldsa65_verify(pqc_dsa_pk, frame_digest, sp)
                elif stc_len == PFRAME_MERKLE_TAG_LEN and _k_auth is not None and gop_anchor_digest is not None:
                    expected_tag = compute_pframe_merkle_tag(
                        _k_auth, gop_anchor_digest, ref_frame_digest, frame_digest
                    )
                    pv = hmac.compare_digest(sp, expected_tag)
                t_st = (time.perf_counter() - ts0) * 1000.0

                if (
                    is_detail_inter
                    and not is_flow_warped_detail
                    and _fast_add_ref is None
                    and q_detail_ref is not None
                    and q_detail_ref.shape == det_shape
                ):
                    dw = dw + q_detail_ref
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

    gc = codec.latent_ch // 4
    l1, l2, l3, l4 = struct.unpack_from("<IIII", seg_anchor, 0)
    p0 = 16
    wf1_bytes = seg_anchor[p0 : p0 + l1]
    wf2_bytes = seg_anchor[p0 + l1 : p0 + l1 + l2]
    wf3_bytes = seg_anchor[p0 + l1 + l2 : p0 + l1 + l2 + l3]
    wf4_bytes = seg_anchor[p0 + l1 + l2 + l3 : p0 + l1 + l2 + l3 + l4]
    wf5_bytes = seg_non_anchor

    # Wavefront 1 (v4.0): compute psi = fuse_prior(phi, temp_ent_ctx) FIRST so WF1 gets full temporal-spatial context!
    phi = codec.hyper.decode(z_hat)

    mot_h16: Optional[torch.Tensor] = None
    y_ref_dev: Optional[torch.Tensor] = None
    flow_half: Optional[torch.Tensor] = None
    mot_alpha: Optional[torch.Tensor] = None
    mot_ctx: Optional[torch.Tensor] = None
    f_warp_h8: Optional[torch.Tensor] = None
    need_warp_detail = bool(has_detail_stream and is_flow_warped_detail and ycbcr_ref_hat is not None)
    is_fused_detail_mode = bool(has_detail_stream and (not is_detail_inter) and is_flow_warped_detail)
    flow_f32_t: Optional[torch.Tensor] = None

    if has_motion and v_hat is not None and y_ref_hat is not None:
        y_ref_dev = y_ref_hat if (y_ref_hat.device == device and y_ref_hat.dtype == dtype) else y_ref_hat.to(device=device, dtype=dtype)
        mot_h16, temp_ent_ctx = codec.motion.decode_stage1(v_hat)
        flow_half, mot_alpha, mot_ctx = codec.motion.decode_flow_and_alpha(mot_h16, y_ref_dev.shape[-2:])
        f_ref_dev = (
            None
            if f_ref_hat is None
            else (f_ref_hat if (f_ref_hat.device == device and f_ref_hat.dtype == dtype) else f_ref_hat.to(device=device, dtype=dtype))
        )
        temp_ent_ctx, f_warp_h8 = codec.motion.apply_tcm_context(temp_ent_ctx, flow_half, f_ref_dev, h16=mot_h16)
        psi = codec.context.fuse_prior(phi, temp_ent_ctx)
        if need_warp_detail and flow_half is not None:
            flow_f32_t = flow_half[0].float()
        b_pred = None
    else:
        psi = codec.context.fuse_prior(phi, None)
        b_pred = codec.motion.neutral_base_prior(b_shape, device, dtype)

    # WF1: G0_even (12.5%)
    mu0e, sidx_wf1_t = codec.context.predict_wf1_idx(phi, psi)
    sidx_wf1 = sidx_wf1_t[0].cpu().numpy()
    _commit_gpu()
    rans_decode_checkerboard_idx_mt(wf1_bytes, sidx_wf1, 0, r_bar_buf[0:gc], sign_key=sign_key, frame_nonce=frame_nonce)
    g0_even = (torch.from_numpy(r_bar_buf[0:gc]).unsqueeze(0).to(device=device, dtype=dtype) + mu0e) * even_mask

    # WF2: G0_odd + G1_even (25%) — overlap warp_and_dwt_base with WF2 rANS!
    mu0o, mu1e, sidx_wf2_t = codec.context.predict_wf2_idx(g0_even, psi)
    sidx_wf2 = sidx_wf2_t[0].cpu().numpy()

    warp_pred_future = None
    if need_warp_detail and flow_f32_t is not None:
        flow_np = flow_f32_t.cpu().numpy()

        def _bg_warp_detail():
            wp = predict_detail_from_ycbcr_ref_mt(ycbcr_ref_hat, flow_np, pad_h, pad_w, True, det_ch)
            if is_fused_detail_mode:
                wp *= np.float32(0.65)
            return wp

        warp_pred_future = _DETAIL_BG_POOL.submit(_bg_warp_detail)

    if y_ref_dev is not None and flow_half is not None and mot_alpha is not None:
        b_pred, _ = codec.motion.warp_and_dwt_base(y_ref_dev, flow_half, mot_alpha, mot_ctx, f_warp_h8)
        _commit_gpu()

    rans_decode_checkerboard_idx_mt(wf2_bytes, sidx_wf2, 2, r_bar_buf[0 : 2 * gc], sign_key=sign_key, frame_nonce=frame_nonce)
    wf2_t = torch.from_numpy(r_bar_buf[0 : 2 * gc]).unsqueeze(0).to(device=device, dtype=dtype)
    g0_full = g0_even + (wf2_t[:, :gc] + mu0o) * odd_mask
    g1_even = (wf2_t[:, gc:] + mu1e) * even_mask
    ch_acc = codec.context.ch_proj0(g0_full)

    # WF3: G1_odd + G2_even (25%)
    mu1o, mu2e, sidx_wf3_t = codec.context.predict_wf3_idx(g1_even, ch_acc, psi)
    sidx_wf3 = sidx_wf3_t[0].cpu().numpy()
    rans_decode_checkerboard_idx_mt(wf3_bytes, sidx_wf3, 2, r_bar_buf[gc : 3 * gc], sign_key=sign_key, frame_nonce=frame_nonce ^ 0x11111111)
    wf3_t = torch.from_numpy(r_bar_buf[gc : 3 * gc]).unsqueeze(0).to(device=device, dtype=dtype)
    g1_full = g1_even + (wf3_t[:, :gc] + mu1o) * odd_mask
    g2_even = (wf3_t[:, gc:] + mu2e) * even_mask
    ch_acc = ch_acc + codec.context.ch_proj1(g1_full)

    # WF4: G2_odd + G3_even (25%)
    mu2o, mu3e, sidx_wf4_t = codec.context.predict_wf4_idx(g2_even, ch_acc, psi)
    sidx_wf4 = sidx_wf4_t[0].cpu().numpy()
    rans_decode_checkerboard_idx_mt(wf4_bytes, sidx_wf4, 2, r_bar_buf[2 * gc : 4 * gc], sign_key=sign_key, frame_nonce=frame_nonce ^ 0x22222222)
    wf4_t = torch.from_numpy(r_bar_buf[2 * gc : 4 * gc]).unsqueeze(0).to(device=device, dtype=dtype)
    g2_full = g2_even + (wf4_t[:, :gc] + mu2o) * odd_mask
    g3_even = (wf4_t[:, gc:] + mu3e) * even_mask
    ch_acc = ch_acc + codec.context.ch_proj2(g2_full)

    # WF5: G3_odd (12.5%)
    mu3o, sidx_wf5_t = codec.context.predict_wf5_idx(g3_even, ch_acc, psi)
    sidx_wf5 = sidx_wf5_t[0].cpu().numpy()
    rans_decode_checkerboard_idx_mt(wf5_bytes, sidx_wf5, 1, r_bar_buf[3 * gc : 4 * gc], sign_key=sign_key, frame_nonce=frame_nonce ^ WF3_NONCE_TAG)
    g3_full = g3_even + (torch.from_numpy(r_bar_buf[3 * gc : 4 * gc]).unsqueeze(0).to(device=device, dtype=dtype) + mu3o) * odd_mask
    r_hat_unscaled = torch.cat([g0_full, g1_full, g2_full, g3_full], dim=1) * g_dec
    _commit_gpu()
    t_rans_base_ms = (time.perf_counter() - t_rans_base_0) * 1000.0

    # 2. Lightweight Synthesis + Conditional TCM H/8 State + CrossBandDetailPredictor
    # On CUDA/MPS with 4:2:0 detail (`det_ch == 3`), keep b_hat & d_base_t resident on GPU for GPU-iDWT (zero copy!)
    # Default to L1-cached 8-thread C++ NEON iDWT (4.0 ms @ 4K on M3 Max); opt-in GPU-iDWT via use_gpu_idwt=True
    gpu_idwt_active = bool(use_gpu_idwt and device.type in ("cuda", "mps") and det_ch == 3)
    t_synth_0 = time.perf_counter()
    if need_ll1_ref:
        dec_out, f_hat_t = codec.decoder.forward_with_tcm(
            r_hat_unscaled, tcm_ch=codec.motion.tcm_ch, f_warp_h8=f_warp_h8
        )
    else:
        dec_out = codec.decoder(r_hat_unscaled, f_warp_h8=f_warp_h8)
        f_hat_t = None
    b_hat_raw = b_pred + dec_out
    b_hat = b_hat_raw + codec.post_fuse(torch.cat([b_hat_raw, b_pred], dim=1))
    d_base_t: Optional[torch.Tensor] = None
    d_base_pred_np: Optional[np.ndarray] = None
    b_hat_np: Optional[np.ndarray] = None
    if needs_base_detail_prior:
        d_base_t = codec.detail_predictor(b_hat)
        if is_fused_detail_mode:
            d_base_t = d_base_t * 0.35
        if not gpu_idwt_active:
            bd_cat = _gpu_to_f32_numpy(torch.cat([b_hat, d_base_t.reshape(1, 12, pad_h // 4, pad_w // 4)], dim=1))[0]
            b_hat_np = bd_cat[:12]
            d_base_pred_np = bd_cat[12:].reshape(3, pad_h // 2, pad_w // 2)
    elif not gpu_idwt_active:
        b_hat_np = _gpu_to_f32_numpy(b_hat)[0]
    if gpu_idwt_active:
        _commit_gpu()
    t_synth_ms = (time.perf_counter() - t_synth_0) * 1000.0

    # 3. Collect Overlapped Detail rANS (+ Optional Y-Warped / Base-Prior Predictor & STC Verify)
    t_rans_detail_ms = 0.0
    t_stc_ms = 0.0
    stc_payload: Optional[bytes] = None
    provenance_verified: Optional[bool] = None
    q_detail_hat: Optional[np.ndarray] = None
    pred_detail: Optional[np.ndarray] = d_base_pred_np if not has_detail_stream else None

    if detail_future is not None:
        q_detail_hat, t_rans_detail_ms, stc_payload, provenance_verified, t_stc_ms = detail_future.result()

    warp_pred_np: Optional[np.ndarray] = None
    if warp_pred_future is not None:
        tw0 = time.perf_counter()
        warp_pred_np = warp_pred_future.result()
        t_rans_detail_ms += (time.perf_counter() - tw0) * 1000.0

    # 4. 2-Level Inverse LeGall 5/3 DWT + BT.709 / BT.2020-NCL RGB (GPU-Resident on CUDA/MPS, NEON C++ on CPU)
    t_idwt_0 = time.perf_counter()
    if gpu_idwt_active:
        d_luma_gpu: Optional[torch.Tensor] = None
        pred_gpu: Optional[torch.Tensor] = None
        if not has_detail_stream:
            d_luma_gpu = d_base_t
        else:
            if is_detail_inter and is_flow_warped_detail and warp_pred_np is not None:
                pred_gpu = torch.from_numpy(warp_pred_np).unsqueeze(0).to(device=device, dtype=dtype)
            elif is_fused_detail_mode:
                if d_base_t is not None and warp_pred_np is not None:
                    pred_gpu = d_base_t + torch.from_numpy(warp_pred_np).unsqueeze(0).to(device=device, dtype=dtype)
                else:
                    pred_gpu = (
                        torch.from_numpy(warp_pred_np).unsqueeze(0).to(device=device, dtype=dtype)
                        if warp_pred_np is not None
                        else d_base_t
                    )
            elif not is_detail_inter:
                pred_gpu = d_base_t

            scales_t = torch.tensor(
                [float(detail_step), float(detail_step), float(detail_step) * 1.35],
                device=device,
                dtype=dtype,
            ).view(1, 3, 1, 1)
            if q_detail_hat is not None:
                q_det_t = torch.from_numpy(q_detail_hat).unsqueeze(0).to(device=device, dtype=dtype)
                d_luma_gpu = q_det_t * scales_t
                if pred_gpu is not None:
                    d_luma_gpu = d_luma_gpu + pred_gpu
            else:
                d_luma_gpu = pred_gpu

        rgb_hat, half_rgb, ll1_hat_full, ycbcr_full_t = codec.dwt.inverse_2level_gpu(
            b_hat,
            d_luma_gpu,
            (orig_h, orig_w),
            color_space=color_space,
            need_half_rgb=need_half_rgb,
            need_ycbcr_padded=need_ycbcr_ref,
        )

        # Compute reference DPB tensors ONLY on reference frames (0 cost on 50% non-referenced leaf P-frames!)
        if need_ll1_ref and has_detail_stream and q_detail_hat is not None and pred_gpu is not None:
            v_q = pred_gpu.float() / scales_t.float()
            add_q = torch.where(v_q >= 0.0, v_q + 0.5, v_q - 0.5).to(torch.int32).cpu().numpy()[0]
            q_detail_dpb = q_detail_hat + add_q
        else:
            q_detail_dpb = q_detail_hat

        ycbcr_rec_np = _gpu_to_f32_numpy(ycbcr_full_t)[0] if (need_ycbcr_ref and ycbcr_full_t is not None) else None
        ll1_hat_t = ll1_hat_full if need_ll1_ref else None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
    else:
        if has_detail_stream:
            if is_detail_inter and is_flow_warped_detail:
                pred_detail = warp_pred_np
            elif is_fused_detail_mode:
                if d_base_pred_np is not None and warp_pred_np is not None:
                    np.add(d_base_pred_np, warp_pred_np, out=d_base_pred_np)
                    pred_detail = d_base_pred_np
                else:
                    pred_detail = warp_pred_np if warp_pred_np is not None else d_base_pred_np
            elif not is_detail_inter:
                pred_detail = d_base_pred_np
            else:
                pred_detail = None

        if need_ll1_ref and (not need_ycbcr_ref) and has_detail_stream and q_detail_hat is not None and pred_detail is not None:
            scales = np.array([detail_step, detail_step, detail_step * 1.35], dtype=np.float32)[:, None, None]
            v = pred_detail / scales
            q_detail_dpb = q_detail_hat + np.where(v >= 0.0, v + 0.5, v - 0.5).astype(np.int32)
        else:
            q_detail_dpb = q_detail_hat

        use_ll1_f16 = (dtype == torch.float16)
        is_bt2020 = (color_space == "bt2020")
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
            need_half_rgb=need_half_rgb and (not is_bt2020),
            need_ll1=need_ll1_ref or (need_half_rgb and is_bt2020),
            need_ycbcr_padded=need_ycbcr_ref or is_bt2020,
            ll1_f16=use_ll1_f16 and (not (need_half_rgb and is_bt2020)),
            detail_channels=det_ch,
        )
        if is_bt2020 and ycbcr_rec_np is not None:
            yc_crop = torch.from_numpy(ycbcr_rec_np[:, :orig_h, :orig_w]).unsqueeze(0).float()
            rgb_hat = torch.clamp(ycbcr_to_rgb(yc_crop, color_space="bt2020"), 0.0, 1.0)
            if need_half_rgb and ll1_np is not None:
                ll1_crop = torch.from_numpy(ll1_np[:, : (orig_h + 1) // 2, : (orig_w + 1) // 2]).unsqueeze(0).float()
                half_rgb = torch.clamp(ycbcr_to_rgb(ll1_crop, color_space="bt2020"), 0.0, 1.0)
            else:
                half_rgb = None
            if not need_ycbcr_ref:
                ycbcr_rec_np = None
        else:
            rgb_hat = torch.from_numpy(rgb_np).unsqueeze(0)
            half_rgb = torch.from_numpy(half_np).unsqueeze(0).float() if half_np is not None else None
        ll1_hat_t = None
        if need_ll1_ref and ll1_np is not None:
            if use_ll1_f16 and ll1_np.dtype == np.float16:
                ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(device=device)
            else:
                ll1_hat_t = torch.from_numpy(ll1_np).unsqueeze(0).to(dtype=dtype, device=device)

    t_idwt_ms = (time.perf_counter() - t_idwt_0) * 1000.0
    t_total_ms = (time.perf_counter() - t_total_0) * 1000.0

    return {
        "rgb_hat": rgb_hat.float(),
        "half_res_rgb": half_rgb,
        "y_hat": ll1_hat_t,
        "ll1_hat": ll1_hat_t,
        "f_hat": f_hat_t if need_ll1_ref else None,
        "q_detail_hat": q_detail_dpb,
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
        "ref_idx": ref_idx,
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


# =====================================================================
# SEEKABLE MULTI-FRAME RV1V STREAM CONTAINER & ZERO-TRANSCODE SFU MUXER
# =====================================================================
def pack_rv1_container(
    nals: Sequence[bytes],
    width: int,
    height: int,
    fps_num: int = 30,
    fps_den: int = 1,
    gop_size: int = 32,
    default_q: float = 2.0,
    pqc_dsa_pk: Optional[bytes] = None,
    metadata: Optional[Dict[str, Any]] = None,
    bit_depth: int = 8,
    color_space: str = "bt709",
) -> bytes:
    """
    Mux a causal sequence of binary `RV1\\x00` NAL units into a seekable `RV1V` v1.6 stream container
    with an O(1) Frame Index Table, optional embedded FIPS-204 ML-DSA-65 verification public key,
    and 8/10-bit SDR/HDR (`BT.2020-PQ`) color signaling.
    """
    gop_size = validate_gop_size(gop_size)
    if bit_depth not in (8, 10):
        raise ValueError(f"bit_depth must be 8 or 10, got {bit_depth}")
    if color_space not in ("bt709", "bt2020"):
        raise ValueError(f"color_space must be 'bt709' or 'bt2020', got {color_space}")
    dsa_bytes = pqc_dsa_pk if pqc_dsa_pk is not None else b""
    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8") if metadata else b""

    cflags = 0
    if dsa_bytes:
        cflags |= CONTAINER_FLAG_HAS_DSA_PUBKEY
    if bit_depth == 10:
        cflags |= CONTAINER_FLAG_10BIT_HDR
    if color_space == "bt2020":
        cflags |= CONTAINER_FLAG_BT2020_PQ
    for nal in nals:
        _, f_flags, ft_q, _, _, _, _, _, stc_len, _ = struct.unpack_from(NAL_HDR_FMT, nal, 0)
        if f_flags & FLAG_PQC_HDR:
            cflags |= CONTAINER_FLAG_PQC_ENCRYPTED
        if (f_flags & FLAG_HAS_STC) and stc_len == PFRAME_MERKLE_TAG_LEN:
            cflags |= CONTAINER_FLAG_MERKLE_STC

    _, q_quant = pack_frame_type_and_q(0, default_q)
    q_u6 = int(round(q_quant * 21.0))

    hdr = struct.pack(
        CONTAINER_HDR_FMT,
        RV1_CONTAINER_MAGIC,
        RV1_CONTAINER_VERSION,
        cflags,
        int(gop_size),
        int(width),
        int(height),
        int(fps_num),
        int(fps_den),
        len(nals),
        q_u6,
        b"\x00\x00\x00",
        len(dsa_bytes),
        len(meta_bytes),
    )

    payload_base = CONTAINER_HDR_SIZE + len(dsa_bytes) + len(meta_bytes) + len(nals) * CONTAINER_IDX_SIZE
    idx_chunks: List[bytes] = []
    cur_off = payload_base
    for nal in nals:
        magic, f_flags, ft_q, gid, fidx, ridx, _, _, _, _ = struct.unpack_from(NAL_HDR_FMT, nal, 0)
        if magic != RV1_MAGIC:
            raise ValueError("All container frames must be valid RV1 NAL units")
        ft, fq = unpack_frame_type_and_q(ft_q)
        idx_chunks.append(
            struct.pack(
                CONTAINER_IDX_FMT,
                cur_off,
                len(nal),
                gid,
                fidx,
                ridx & 0xFF,
                ((f_flags & 0x3F) << 2) | (ft & 0x03),
                int(round(fq * 1000.0)),
            )
        )
        cur_off += len(nal)

    return hdr + dsa_bytes + meta_bytes + b"".join(idx_chunks) + b"".join(nals)


def unpack_rv1_container(stream_bytes: bytes) -> Dict[str, Any]:
    """
    Parse either a seekable `RV1V` multi-frame stream container OR a standalone `RV1\\x00` single-frame NAL.
    """
    if len(stream_bytes) >= 4 and stream_bytes[:4] == RV1_MAGIC:
        magic, f_flags, ft_q, gid, fidx, ridx, w, h, stc_len, d_step = struct.unpack_from(NAL_HDR_FMT, stream_bytes, 0)
        ft, fq = unpack_frame_type_and_q(ft_q)
        return {
            "is_container": False,
            "version": 1,
            "container_flags": 0,
            "gop_size": 32,
            "width": w,
            "height": h,
            "fps_num": 30,
            "fps_den": 1,
            "fps": 30.0,
            "num_frames": 1,
            "default_q": fq,
            "bit_depth": 8,
            "color_space": "bt709",
            "pqc_dsa_pk": None,
            "metadata": {},
            "frames": [
                {
                    "index": 0,
                    "offset": 0,
                    "length": len(stream_bytes),
                    "gop_id": gid,
                    "frame_idx": fidx,
                    "ref_idx": ridx,
                    "frame_type": ft,
                    "flags": f_flags,
                    "q_level": fq,
                    "stc_payload_len": stc_len,
                    "detail_step": d_step,
                    "nal_bytes": stream_bytes,
                }
            ],
        }

    if len(stream_bytes) < CONTAINER_HDR_SIZE or stream_bytes[:4] != RV1_CONTAINER_MAGIC:
        raise ValueError("Invalid RV1 container or NAL magic")

    (
        _magic,
        ver,
        cflags,
        gop_size,
        width,
        height,
        fps_num,
        fps_den,
        num_frames,
        q_u6,
        _res,
        dsa_len,
        meta_len,
    ) = struct.unpack_from(CONTAINER_HDR_FMT, stream_bytes, 0)

    pos = CONTAINER_HDR_SIZE
    dsa_pk = stream_bytes[pos : pos + dsa_len] if dsa_len > 0 else None
    pos += dsa_len
    meta = json.loads(stream_bytes[pos : pos + meta_len].decode("utf-8")) if meta_len > 0 else {}
    pos += meta_len

    frames: List[Dict[str, Any]] = []
    for i in range(num_frames):
        off, length, gid, fidx, ridx, flg_ft, q_milli = struct.unpack_from(CONTAINER_IDX_FMT, stream_bytes, pos)
        pos += CONTAINER_IDX_SIZE
        nal = stream_bytes[off : off + length]
        _, f_flags, ft_q, _, _, ref_u16, _, _, stc_len, d_step = struct.unpack_from(NAL_HDR_FMT, nal, 0)
        ft, fq = unpack_frame_type_and_q(ft_q)
        frames.append(
            {
                "index": i,
                "offset": off,
                "length": length,
                "gop_id": gid,
                "frame_idx": fidx,
                "ref_idx": ref_u16,
                "frame_type": ft,
                "flags": f_flags,
                "q_level": fq,
                "q_milli": q_milli,
                "stc_payload_len": stc_len,
                "detail_step": d_step,
                "nal_bytes": nal,
            }
        )

    return {
        "is_container": True,
        "version": ver,
        "container_flags": cflags,
        "gop_size": gop_size,
        "width": width,
        "height": height,
        "fps_num": fps_num,
        "fps_den": max(1, fps_den),
        "fps": float(fps_num) / float(max(1, fps_den)),
        "num_frames": num_frames,
        "default_q": float(q_u6) / 21.0,
        "bit_depth": 10 if (cflags & CONTAINER_FLAG_10BIT_HDR) else 8,
        "color_space": "bt2020" if (cflags & CONTAINER_FLAG_BT2020_PQ) else "bt709",
        "pqc_dsa_pk": dsa_pk,
        "metadata": meta,
        "frames": frames,
    }


def strip_container_detail_sfu(stream_bytes: bytes, leaf_only: bool = False) -> bytes:
    """
    Zero-transcode SFU bandwidth adaptation across an entire `RV1V` stream container (or single NAL).
    Drops Segment 3 from all frames (or only non-reference hop-4 leaf P-frames when `leaf_only=True`)
    with zero decryption, zero neural inference, and automatic Frame Index Table offset rewriting.
    """
    if len(stream_bytes) >= 4 and stream_bytes[:4] == RV1_MAGIC:
        return strip_detail_layer_sfu(stream_bytes)

    parsed = unpack_rv1_container(stream_bytes)
    gop_sz = parsed["gop_size"]
    referenced_keys = {
        (fr["gop_id"], fr["ref_idx"])
        for fr in parsed["frames"]
        if fr["frame_type"] != FRAME_INTRA
    }
    out_nals: List[bytes] = []
    for f in parsed["frames"]:
        is_ref = (f["gop_id"], f["frame_idx"] % gop_sz) in referenced_keys
        if leaf_only and is_ref:
            out_nals.append(f["nal_bytes"])
        else:
            out_nals.append(strip_detail_layer_sfu(f["nal_bytes"]))

    return pack_rv1_container(
        out_nals,
        width=parsed["width"],
        height=parsed["height"],
        fps_num=parsed["fps_num"],
        fps_den=parsed["fps_den"],
        gop_size=gop_sz,
        default_q=parsed["default_q"],
        pqc_dsa_pk=parsed["pqc_dsa_pk"],
        metadata=parsed["metadata"],
        bit_depth=parsed["bit_depth"],
        color_space=parsed["color_space"],
    )


@torch.no_grad()
def encode_video_to_rv1_container(
    codec: ResoaV1Codec,
    frames_tchw: np.ndarray,
    q_base: float = 2.0,
    detail_step_base: float = 0.078,
    gop_size: int = 32,
    fps_num: int = 30,
    fps_den: int = 1,
    pqc_kem_pk: Optional[bytes] = None,
    pqc_dsa_sk: Optional[bytes] = None,
    pqc_dsa_pk: Optional[bytes] = None,
    enable_pframe_stc: bool = True,
    use_rdoq: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
    rdo_steps: int = 0,
    bit_depth: int = 8,
    color_space: str = "bt709",
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """Encode a `[T, 3, H, W]` float32 `[0, 1]` clip into a seekable `RV1V` container with TCM, Latent RDO & Merkle STC."""
    gop_size = validate_gop_size(gop_size)
    T, _, H, W = frames_tchw.shape
    nals: List[bytes] = []
    telemetries: List[Dict[str, Any]] = []

    y_refs: Dict[int, torch.Tensor] = {}
    f_refs: Dict[int, Optional[torch.Tensor]] = {}
    qd_refs: Dict[int, Optional[np.ndarray]] = {}
    yc_refs: Dict[int, Optional[np.ndarray]] = {}
    dig_refs: Dict[int, bytes] = {}
    session_secret: Optional[bytes] = None
    anchor_dig: Optional[bytes] = None
    cur_gop_id = 0

    for g_idx in range(T):
        local_idx = g_idx % gop_size
        if local_idx == 0:
            cur_gop_id += 1
            y_refs.clear()
            f_refs.clear()
            qd_refs.clear()
            yc_refs.clear()
            dig_refs.clear()
            session_secret = None
            anchor_dig = None

        ref_idx = get_gop_reference(local_idx, gop_size=gop_size)
        is_ref = is_gop_reference_frame(local_idx, gop_size=gop_size)
        q_eff, d_eff = get_gop_frame_qp(q_base, detail_step_base, local_idx, gop_size=gop_size)
        ft = torch.from_numpy(frames_tchw[g_idx]).unsqueeze(0)

        nal, y_hat_e, tel = encode_frame_to_nal(
            codec,
            ft,
            gop_id=cur_gop_id,
            frame_idx=local_idx,
            ref_idx=0 if ref_idx is None else ref_idx,
            y_ref_hat=None if ref_idx is None else y_refs[ref_idx],
            q_detail_ref=None if ref_idx is None else qd_refs[ref_idx],
            ycbcr_ref_hat=None if ref_idx is None else yc_refs[ref_idx],
            detail_step=d_eff,
            include_detail=True,
            pqc_kem_pk=pqc_kem_pk if local_idx == 0 else None,
            session_master_secret=None if local_idx == 0 else session_secret,
            pqc_dsa_sk=pqc_dsa_sk if local_idx == 0 else None,
            gop_anchor_digest=None if local_idx == 0 else anchor_dig,
            ref_frame_digest=None if ref_idx is None else dig_refs.get(ref_idx),
            enable_pframe_stc=enable_pframe_stc,
            q_level=q_eff,
            use_rdoq=use_rdoq,
            f_ref_hat=None if ref_idx is None else f_refs.get(ref_idx),
            rdo_steps=rdo_steps,
            color_space=color_space,
        )
        if local_idx == 0:
            session_secret = tel["master_secret"]
            anchor_dig = tel["provenance_digest"]
        if is_ref:
            y_refs[local_idx] = y_hat_e
            f_refs[local_idx] = tel["f_hat"]
            qd_refs[local_idx] = tel["q_detail_hat"]
            yc_refs[local_idx] = tel["ycbcr_hat"]
            dig_refs[local_idx] = tel["provenance_digest"]

        nals.append(nal)
        telemetries.append(tel)

    stream = pack_rv1_container(
        nals,
        width=W,
        height=H,
        fps_num=fps_num,
        fps_den=fps_den,
        gop_size=gop_size,
        default_q=q_base,
        pqc_dsa_pk=pqc_dsa_pk,
        metadata=metadata,
        bit_depth=bit_depth,
        color_space=color_space,
    )
    return stream, telemetries


@torch.no_grad()
def decode_rv1_container_iter(
    codec: ResoaV1Codec,
    stream_bytes: bytes,
    pqc_kem_sk: Optional[bytes] = None,
    pqc_dsa_pk: Optional[bytes] = None,
    session_master_secret_override: Optional[bytes] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
):
    """
    O(1)-Seeking Streaming Ring-Buffer Generator for `RV1V` containers:
    - Automatically seeks back to the enclosing GOP keyframe of `start_frame` using the O(1) Frame Index Table,
      skips decoding disposable leaf frames prior to `start_frame`, and evicts DPB slots as soon as their last
      dependent child frame in the GOP has been decoded (constant bounded DPB memory).
    """
    info = unpack_rv1_container(stream_bytes)
    dsa_pk = pqc_dsa_pk if pqc_dsa_pk is not None else info["pqc_dsa_pk"]
    gop_sz = info["gop_size"]
    color_space = info.get("color_space", "bt709")
    total_f = len(info["frames"])
    stop_f = total_f if end_frame is None else min(total_f, max(0, int(end_frame)))
    start_f = max(0, min(int(start_frame), stop_f))

    # Seek backward to enclosing keyframe of start_f via O(1) index scan
    seek_kf = start_f
    while seek_kf > 0:
        ef = info["frames"][seek_kf]
        if ef["frame_type"] == FRAME_INTRA or ef["frame_idx"] == 0:
            break
        seek_kf -= 1

    # Precompute last consumer frame_idx inside a GOP so dead DPB anchors get evicted immediately!
    last_consumer: Dict[int, int] = {}
    for l_idx in range(1, gop_sz):
        r = get_gop_reference(l_idx, gop_size=gop_sz)
        if r is not None:
            last_consumer[r] = max(last_consumer.get(r, r), l_idx)

    y_refs: Dict[int, torch.Tensor] = {}
    f_refs: Dict[int, Optional[torch.Tensor]] = {}
    qd_refs: Dict[int, Optional[np.ndarray]] = {}
    yc_refs: Dict[int, Optional[np.ndarray]] = {}
    dig_refs: Dict[int, bytes] = {}
    dec_secret: Optional[bytes] = None
    anchor_dig: Optional[bytes] = None
    last_gop_id: Optional[int] = None

    for idx in range(seek_kf, stop_f):
        entry = info["frames"][idx]
        fidx = entry["frame_idx"]
        is_intra = (entry["frame_type"] == FRAME_INTRA) or (fidx == 0)
        is_ref = is_gop_reference_frame(fidx, gop_size=gop_sz)

        # Fast-seek skip: before start_f, non-reference leaf frames never need to be decoded at all!
        if idx < start_f and (not is_intra) and (not is_ref):
            continue

        nal = entry["nal_bytes"]
        gid = entry["gop_id"]
        ridx = entry["ref_idx"]

        if is_intra or gid != last_gop_id:
            y_refs.clear()
            f_refs.clear()
            qd_refs.clear()
            yc_refs.clear()
            dig_refs.clear()
            dec_secret = session_master_secret_override
            anchor_dig = None
            last_gop_id = gid

        use_kem_sk = None if session_master_secret_override is not None else (pqc_kem_sk if is_intra else None)

        dec = decode_nal_to_frame(
            codec,
            nal,
            y_ref_hat=None if is_intra else y_refs.get(ridx),
            q_detail_ref=None if is_intra else qd_refs.get(ridx),
            ycbcr_ref_hat=None if is_intra else yc_refs.get(ridx),
            pqc_kem_sk=use_kem_sk,
            session_master_secret=session_master_secret_override if session_master_secret_override is not None else (None if is_intra else dec_secret),
            pqc_dsa_pk=dsa_pk if is_intra else None,
            gop_anchor_digest=None if is_intra else anchor_dig,
            ref_frame_digest=None if is_intra else dig_refs.get(ridx),
            need_ycbcr_ref=is_ref,
            need_ll1_ref=is_ref,
            need_half_rgb=False,
            f_ref_hat=None if is_intra else f_refs.get(ridx),
            color_space=color_space,
        )
        if is_intra:
            if session_master_secret_override is None:
                dec_secret = dec["master_secret"]
            anchor_dig = dec["provenance_digest"]
        if is_ref:
            if dec["y_hat"] is not None:
                y_refs[fidx] = dec["y_hat"]
            f_refs[fidx] = dec["f_hat"]
            qd_refs[fidx] = dec["q_detail_hat"]
            yc_refs[fidx] = dec["ycbcr_hat"]
            dig_refs[fidx] = dec["provenance_digest"]

        # Ring-buffer DPB eviction: free any anchor slot whose last GOP consumer <= fidx!
        for held_k in list(y_refs.keys()):
            if last_consumer.get(held_k, -1) <= fidx:
                y_refs.pop(held_k, None)
                f_refs.pop(held_k, None)
                qd_refs.pop(held_k, None)
                yc_refs.pop(held_k, None)
                dig_refs.pop(held_k, None)

        if idx >= start_f:
            report = {
                "index": entry["index"],
                "gop_id": gid,
                "frame_idx": fidx,
                "ref_idx": ridx,
                "frame_type": dec["frame_type"],
                "q_level": round(dec["q_level"], 3),
                "bytes": entry["length"],
                "has_detail": dec["has_detail"],
                "stc_bytes": len(dec["stc_payload"]) if dec["stc_payload"] is not None else 0,
                "provenance_verified": dec["provenance_verified"],
                "timings_ms": dec["timings_ms"],
                "dpb_active_slots": len(y_refs),
            }
            yield info, dec["rgb_hat"][0].cpu().numpy(), report


@torch.no_grad()
def decode_rv1_container(
    codec: ResoaV1Codec,
    stream_bytes: bytes,
    pqc_kem_sk: Optional[bytes] = None,
    pqc_dsa_pk: Optional[bytes] = None,
    session_master_secret_override: Optional[bytes] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> Dict[str, Any]:
    """Decode an `RV1V` stream container (or frame sub-range via O(1) GOP seeking) and verify STC provenance."""
    info = unpack_rv1_container(stream_bytes)
    decoded_frames: List[np.ndarray] = []
    frame_reports: List[Dict[str, Any]] = []
    for _, rgb_f, rep in decode_rv1_container_iter(
        codec,
        stream_bytes,
        pqc_kem_sk=pqc_kem_sk,
        pqc_dsa_pk=pqc_dsa_pk,
        session_master_secret_override=session_master_secret_override,
        start_frame=start_frame,
        end_frame=end_frame,
    ):
        decoded_frames.append(rgb_f)
        frame_reports.append(rep)

    frames_arr = np.stack(decoded_frames, axis=0) if decoded_frames else np.zeros((0, 3, info["height"], info["width"]), dtype=np.float32)
    return {
        "container": info,
        "frames_tchw": frames_arr,
        "reports": frame_reports,
    }
