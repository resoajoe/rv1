"""Python ctypes bindings to RV1 native C++ rANS + NIST FIPS-203/204 PQC library."""

from __future__ import annotations

import ctypes
import math
import os
import sys
from typing import Tuple

import numpy as np

_LIB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "cpp", "librv1_native.dylib"
)
if not os.path.exists(_LIB_PATH):
    _so = _LIB_PATH.replace(".dylib", ".so")
    if os.path.exists(_so):
        _LIB_PATH = _so

_lib = ctypes.CDLL(_LIB_PATH)

_lib.rv1_init_tables.argtypes = []
_lib.rv1_init_tables.restype = None

_lib.rv1_get_scale_grid.argtypes = [ctypes.POINTER(ctypes.c_double)]
_lib.rv1_get_scale_grid.restype = None

_lib.rv1_rans_encode_gaussian.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_gaussian.restype = ctypes.c_int32

_lib.rv1_rans_decode_gaussian.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_gaussian.restype = ctypes.c_int32

_lib.rv1_rans_encode_sparse.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_sparse.restype = ctypes.c_int32

_lib.rv1_rans_decode_sparse.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_sparse.restype = ctypes.c_int32

_lib.rv1_rans_encode_gaussian_mt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_gaussian_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_gaussian_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_gaussian_mt.restype = ctypes.c_int32

_lib.rv1_rans_encode_sparse_mt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_sparse_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_sparse_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_sparse_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_checkerboard_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_checkerboard_mt.restype = ctypes.c_int32

_lib.rv1_stc_extract_h7.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint8),
]
_lib.rv1_stc_extract_h7.restype = ctypes.c_int32

_lib.rv1_stc_gather_lsb_fast.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
]
_lib.rv1_stc_gather_lsb_fast.restype = ctypes.c_int32

_lib.rv1_inv_dwt_2level_ycbcr_to_rgb_mt.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_float,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
]
_lib.rv1_inv_dwt_2level_ycbcr_to_rgb_mt.restype = ctypes.c_int32

_lib.rv1_rans_encode_gaussian_idx_mt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_gaussian_idx_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_gaussian_idx_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_gaussian_idx_mt.restype = ctypes.c_int32

_lib.rv1_rans_encode_checkerboard_idx_mt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_checkerboard_idx_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_checkerboard_idx_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_checkerboard_idx_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_checkerboard_idx_f16_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint16),
]
_lib.rv1_rans_decode_checkerboard_idx_f16_mt.restype = ctypes.c_int32

_lib.rv1_hyperprior_encrypt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_hyperprior_encrypt.restype = ctypes.c_int32

_lib.rv1_hyperprior_decrypt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_hyperprior_decrypt.restype = ctypes.c_int32

_lib.rv1_stc_embed_viterbi_h7.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_double),
]
_lib.rv1_stc_embed_viterbi_h7.restype = ctypes.c_int32

_lib.rv1_inv_dwt_2level_v13_mt.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int32,
]
_lib.rv1_inv_dwt_2level_v13_mt.restype = ctypes.c_int32

_lib.rv1_predict_detail_from_ycbcr_ref_mt.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float),
]
_lib.rv1_predict_detail_from_ycbcr_ref_mt.restype = ctypes.c_int32

_lib.rv1_rans_encode_detail_2d_mt.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
]
_lib.rv1_rans_encode_detail_2d_mt.restype = ctypes.c_int32

_lib.rv1_rans_decode_detail_2d_mt.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_rans_decode_detail_2d_mt.restype = ctypes.c_int32

_lib.rv1_mlkem768_keygen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.rv1_mlkem768_keygen.restype = ctypes.c_int32

_lib.rv1_mlkem768_encaps.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_lib.rv1_mlkem768_encaps.restype = ctypes.c_int32

_lib.rv1_mlkem768_decaps.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_lib.rv1_mlkem768_decaps.restype = ctypes.c_int32

_lib.rv1_mldsa65_keygen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.rv1_mldsa65_keygen.restype = ctypes.c_int32

_lib.rv1_mldsa65_sign.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_int32),
]
_lib.rv1_mldsa65_sign.restype = ctypes.c_int32

_lib.rv1_mldsa65_verify.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_int32,
]
_lib.rv1_mldsa65_verify.restype = ctypes.c_int32

_lib.rv1_init_tables()

_SCALE_MIN = 0.11
_SCALE_MAX = 40.0
_LOG_MIN = math.log(_SCALE_MIN)
_LOG_SPAN = math.log(_SCALE_MAX) - _LOG_MIN


def sigmas_to_scale_indices(sigmas: np.ndarray) -> np.ndarray:
    """Map continuous float sigma array to deterministic [0..63] rANS table indices."""
    clipped = np.clip(sigmas.astype(np.float64), _SCALE_MIN, _SCALE_MAX)
    idx = np.rint((np.log(clipped) - _LOG_MIN) / _LOG_SPAN * 63.0)
    return np.clip(idx, 0, 63).astype(np.uint8)


def rans_encode_gaussian(symbols: np.ndarray, sigmas: np.ndarray) -> bytes:
    syms = np.ascontiguousarray(symbols.reshape(-1), dtype=np.int32)
    sidx = np.ascontiguousarray(sigmas_to_scale_indices(sigmas.reshape(-1)), dtype=np.uint8)
    n = int(syms.size)
    cap = max(4 * n + 1024, 4096)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rv1_rans_encode_gaussian(
        syms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written < 0:
        raise RuntimeError("rv1_rans_encode_gaussian buffer overflow")
    return out[:written].tobytes()


def rans_decode_gaussian(data: bytes, sigmas: np.ndarray) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    sidx = np.ascontiguousarray(sigmas_to_scale_indices(sigmas.reshape(-1)), dtype=np.uint8)
    n = int(sidx.size)
    out = np.empty(n, dtype=np.int32)
    rc = _lib.rv1_rans_decode_gaussian(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        sidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_gaussian failed")
    return out.reshape(sigmas.shape)


def rans_encode_sparse(symbols: np.ndarray) -> bytes:
    syms = np.ascontiguousarray(symbols.reshape(-1), dtype=np.int32)
    n = int(syms.size)
    cap = max(4 * n + 4096, 8192)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rv1_rans_encode_sparse(
        syms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written < 0:
        raise RuntimeError("rv1_rans_encode_sparse buffer overflow")
    return out[:written].tobytes()


def rans_decode_sparse(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    n = int(np.prod(shape))
    out = np.empty(n, dtype=np.int32)
    rc = _lib.rv1_rans_decode_sparse(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_sparse failed")
    return out.reshape(shape)


def rans_encode_gaussian_mt(symbols: np.ndarray, sigmas: np.ndarray, num_stripes: int = 8) -> bytes:
    syms = np.ascontiguousarray(symbols.reshape(-1), dtype=np.int32)
    sigs = np.ascontiguousarray(sigmas.reshape(-1), dtype=np.float32)
    n = int(syms.size)
    cap = max(4 * n + 8192, 16384)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rv1_rans_encode_gaussian_mt(
        syms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sigs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n,
        num_stripes,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written < 0:
        raise RuntimeError("rv1_rans_encode_gaussian_mt overflow")
    return out[:written].tobytes()


def rans_decode_gaussian_mt(data: bytes, sigmas: np.ndarray) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    sigs = np.ascontiguousarray(sigmas.reshape(-1), dtype=np.float32)
    n = int(sigs.size)
    out = np.empty(n, dtype=np.int32)
    rc = _lib.rv1_rans_decode_gaussian_mt(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        sigs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_gaussian_mt failed")
    return out.reshape(sigmas.shape)


def rans_decode_gaussian_idx_mt(data: bytes, sidx: np.ndarray) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    idx = np.ascontiguousarray(sidx.reshape(-1), dtype=np.uint8)
    n = int(idx.size)
    out = np.empty(n, dtype=np.int32)
    rc = _lib.rv1_rans_decode_gaussian_idx_mt(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_gaussian_idx_mt failed")
    return out.reshape(sidx.shape)


def rans_encode_sparse_mt(
    symbols: np.ndarray, num_stripes: int = 8, sign_key: bytes = None, frame_nonce: int = 0
) -> bytes:
    syms = np.ascontiguousarray(symbols.reshape(-1), dtype=np.int32)
    n = int(syms.size)
    cap = max(4 * n + 16384, 32768)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rv1_rans_encode_sparse_mt(
        syms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n,
        num_stripes,
        sign_key,
        ctypes.c_uint64(frame_nonce),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written < 0:
        raise RuntimeError("rv1_rans_encode_sparse_mt overflow")
    return out[:written].tobytes()


def rans_decode_sparse_mt(
    data: bytes,
    shape: Tuple[int, ...],
    sign_key: bytes = None,
    frame_nonce: int = 0,
    add_ref: np.ndarray = None,
    out_buf: np.ndarray = None,
    reuse_buffers: bool = True,
) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    n = int(np.prod(shape))
    if out_buf is not None and out_buf.size == n:
        out = out_buf.reshape(-1)
    elif reuse_buffers:
        # Refcount-safe DPB buffer pool: reuse only slots with ZERO external references/views
        # (eliminates 75MB/frame page faults while guaranteeing zero GOP reference aliasing).
        slots = _REUSABLE_DETAIL_CACHE.get(n)
        if slots is None:
            slots = []
            _REUSABLE_DETAIL_CACHE[n] = slots
        out = None
        ref_addr = add_ref.ctypes.data if add_ref is not None else 0
        for idx in range(len(slots)):
            if sys.getrefcount(slots[idx]) == 2 and slots[idx].ctypes.data != ref_addr:
                out = slots[idx]
                break
        if out is None:
            out = np.empty(n, dtype=np.int32)
            if len(slots) < 8:
                slots.append(out)
    else:
        out = np.empty(n, dtype=np.int32)
    ref_ptr = None
    if add_ref is not None:
        ref_c = np.ascontiguousarray(add_ref.reshape(-1), dtype=np.int32)
        ref_ptr = ref_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    rc = _lib.rv1_rans_decode_sparse_mt(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        n,
        sign_key,
        ctypes.c_uint64(frame_nonce),
        ref_ptr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_sparse_mt failed")
    return out.reshape(shape)


def rans_decode_checkerboard_mt(
    data: bytes, sigma_chw: np.ndarray, parity: int, out_chw: np.ndarray
) -> None:
    buf = np.frombuffer(data, dtype=np.uint8)
    sigs = np.ascontiguousarray(sigma_chw, dtype=np.float32)
    C, H, W = sigs.shape
    rc = _lib.rv1_rans_decode_checkerboard_mt(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        sigs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(C),
        int(H),
        int(W),
        int(parity),
        out_chw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_checkerboard_mt failed")


def stc_extract_h7_native(stego_bits: np.ndarray, num_msg_bits: int, w: int, h_cols: Tuple[int, ...]) -> np.ndarray:
    sb = np.ascontiguousarray(stego_bits, dtype=np.uint8)
    cols = np.array(h_cols, dtype=np.uint32)
    out = np.empty(num_msg_bits, dtype=np.uint8)
    _lib.rv1_stc_extract_h7(
        sb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_msg_bits),
        int(w),
        cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out


def stc_gather_lsb_native(coeffs_flat: np.ndarray, r0: int, r1: int, use_n: int) -> np.ndarray:
    cf = np.ascontiguousarray(coeffs_flat, dtype=np.int32)
    out = np.empty(use_n, dtype=np.uint8)
    rc = _lib.rv1_stc_gather_lsb_fast(
        cf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(cf.size),
        ctypes.c_uint64(r0),
        ctypes.c_uint64(r1),
        int(use_n),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    if rc != 0:
        raise RuntimeError("rv1_stc_gather_lsb_fast failed")
    return out


_REUSABLE_RGB_CACHE: dict = {}
_REUSABLE_DETAIL_CACHE: dict = {}
_REUSABLE_PRED_CACHE: dict = {}
_REUSABLE_YCBCR_CACHE: dict = {}
_REUSABLE_LL1_CACHE: dict = {}
_REUSABLE_LL1_F16_CACHE: dict = {}


def _get_pool_slot(cache: dict, key, shape: Tuple[int, ...], dtype, max_slots: int = 8) -> np.ndarray:
    slots = cache.get(key)
    if slots is None:
        slots = []
        cache[key] = slots
    for idx in range(len(slots)):
        if sys.getrefcount(slots[idx]) == 2:
            return slots[idx]
    arr = np.empty(shape, dtype=dtype)
    if len(slots) < max_slots:
        slots.append(arr)
    return arr


def rans_encode_checkerboard_idx_mt(
    sym_chw: np.ndarray,
    sidx_chw: np.ndarray,
    parity: int,
    num_stripes: int = 8,
    sign_key: bytes = None,
    frame_nonce: int = 0,
) -> bytes:
    syms = np.ascontiguousarray(sym_chw, dtype=np.int32)
    sidx = np.ascontiguousarray(sidx_chw, dtype=np.uint8)
    C, H, W = syms.shape
    half_n = C * H * (W // 2)
    cap = max(4 * half_n + 8192, 16384)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rv1_rans_encode_checkerboard_idx_mt(
        syms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(C),
        int(H),
        int(W),
        int(parity),
        int(num_stripes),
        sign_key,
        ctypes.c_uint64(frame_nonce),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written < 0:
        raise RuntimeError("rv1_rans_encode_checkerboard_idx_mt overflow")
    return out[:written].tobytes()


def rans_decode_checkerboard_idx_mt(
    data: bytes,
    sidx_chw: np.ndarray,
    parity: int,
    out_chw: np.ndarray,
    sign_key: bytes = None,
    frame_nonce: int = 0,
) -> None:
    buf = np.frombuffer(data, dtype=np.uint8)
    sidx = np.ascontiguousarray(sidx_chw, dtype=np.uint8)
    C, H, W = sidx.shape
    if out_chw.dtype == np.float16:
        rc = _lib.rv1_rans_decode_checkerboard_idx_f16_mt(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(buf.size),
            sidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(C),
            int(H),
            int(W),
            int(parity),
            sign_key,
            ctypes.c_uint64(frame_nonce),
            out_chw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
    else:
        rc = _lib.rv1_rans_decode_checkerboard_idx_mt(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(buf.size),
            sidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(C),
            int(H),
            int(W),
            int(parity),
            sign_key,
            ctypes.c_uint64(frame_nonce),
            out_chw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_checkerboard_idx_mt failed")


def hyperprior_encrypt_native(z_int: np.ndarray, k_enc: bytes, frame_id: int) -> np.ndarray:
    zc = np.ascontiguousarray(z_int, dtype=np.int32)
    C, H, W = zc.shape
    out = np.empty_like(zc)
    rc = _lib.rv1_hyperprior_encrypt(
        zc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(C),
        int(H * W),
        k_enc,
        ctypes.c_uint64(frame_id),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_hyperprior_encrypt failed")
    return out


def hyperprior_decrypt_native(z_enc: np.ndarray, k_enc: bytes, frame_id: int) -> np.ndarray:
    zc = np.ascontiguousarray(z_enc, dtype=np.int32)
    C, H, W = zc.shape
    out = np.empty_like(zc)
    rc = _lib.rv1_hyperprior_decrypt(
        zc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(C),
        int(H * W),
        k_enc,
        ctypes.c_uint64(frame_id),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_hyperprior_decrypt failed")
    return out


def stc_embed_viterbi_h7_native(
    cover_bits: np.ndarray,
    costs: np.ndarray,
    msg_bits: np.ndarray,
    w: int,
    h_cols: Tuple[int, ...],
) -> Tuple[np.ndarray, float]:
    M = int(msg_bits.shape[0])
    N = M * w
    cb = np.ascontiguousarray(cover_bits[:N], dtype=np.uint8)
    cs = np.ascontiguousarray(costs[:N], dtype=np.float32)
    mb = np.ascontiguousarray(msg_bits, dtype=np.uint8)
    cols = np.ascontiguousarray(np.array(h_cols, dtype=np.uint32))
    out = np.empty(N, dtype=np.uint8)
    total_cost = ctypes.c_double(0.0)
    rc = _lib.rv1_stc_embed_viterbi_h7(
        cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        M,
        int(w),
        cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(total_cost),
    )
    if rc != 0:
        raise RuntimeError("rv1_stc_embed_viterbi_h7 failed")
    return out, float(total_cost.value)


def rans_encode_detail_2d_mt(
    symbols_chw: np.ndarray,
    num_stripes: int = 4,
    sign_key: bytes = None,
    frame_nonce: int = 0,
) -> bytes:
    syms = np.ascontiguousarray(symbols_chw, dtype=np.int32)
    C, H, W = syms.shape
    cap = max(4 * int(syms.size) + 16384, 32768)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rv1_rans_encode_detail_2d_mt(
        syms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(C),
        int(H),
        int(W),
        int(num_stripes),
        sign_key,
        ctypes.c_uint64(frame_nonce),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written < 0:
        raise RuntimeError("rv1_rans_encode_detail_2d_mt overflow")
    return out[:written].tobytes()


def rans_decode_detail_2d_mt(
    data: bytes,
    shape: Tuple[int, int, int],
    sign_key: bytes = None,
    frame_nonce: int = 0,
    add_ref: np.ndarray = None,
    reuse_buffers: bool = True,
) -> np.ndarray:
    if len(data) > 0 and data[0] != 0xD2:
        return rans_decode_sparse_mt(
            data, shape, sign_key=sign_key, frame_nonce=frame_nonce, add_ref=add_ref, reuse_buffers=reuse_buffers
        )
    buf = np.frombuffer(data, dtype=np.uint8)
    C, H, W = shape
    n = int(C * H * W)
    if reuse_buffers:
        slots = _REUSABLE_DETAIL_CACHE.get(n)
        if slots is None:
            slots = []
            _REUSABLE_DETAIL_CACHE[n] = slots
        out = None
        ref_addr = add_ref.ctypes.data if add_ref is not None else 0
        for idx in range(len(slots)):
            if sys.getrefcount(slots[idx]) == 2 and slots[idx].ctypes.data != ref_addr:
                out = slots[idx]
                break
        if out is None:
            out = np.empty(n, dtype=np.int32)
            if len(slots) < 8:
                slots.append(out)
    else:
        out = np.empty(n, dtype=np.int32)
    ref_ptr = None
    if add_ref is not None:
        ref_c = np.ascontiguousarray(add_ref.reshape(-1), dtype=np.int32)
        ref_ptr = ref_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    rc = _lib.rv1_rans_decode_detail_2d_mt(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.size),
        int(C),
        int(H),
        int(W),
        sign_key,
        ctypes.c_uint64(frame_nonce),
        ref_ptr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError("rv1_rans_decode_detail_2d_mt failed")
    return out.reshape(shape)


def predict_detail_from_ycbcr_ref_mt(
    ycbcr_ref_3: np.ndarray,
    flow_half_2: np.ndarray,
    pad_h: int,
    pad_w: int,
    reuse_buffers: bool = True,
    detail_channels: int = 9,
) -> np.ndarray:
    yc = np.ascontiguousarray(ycbcr_ref_3, dtype=np.float32)
    fl_f32_ptr = None
    fl_f16_ptr = None
    if flow_half_2.dtype == np.float16:
        fl = np.ascontiguousarray(flow_half_2, dtype=np.float16)
        fl_f16_ptr = fl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    else:
        fl = np.ascontiguousarray(flow_half_2, dtype=np.float32)
        fl_f32_ptr = fl.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    shape = (detail_channels, pad_h // 2, pad_w // 2)
    out = _get_pool_slot(_REUSABLE_PRED_CACHE, (detail_channels, pad_h, pad_w), shape, np.float32) if reuse_buffers else np.empty(shape, dtype=np.float32)
    rc = _lib.rv1_predict_detail_from_ycbcr_ref_mt(
        yc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fl_f32_ptr,
        fl_f16_ptr,
        int(pad_h),
        int(pad_w),
        int(detail_channels),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError("rv1_predict_detail_from_ycbcr_ref_mt failed")
    return out


def inv_dwt_2level_v13_mt(
    b_hat_12: np.ndarray,
    q_detail_9: np.ndarray,
    pred_detail_9: np.ndarray,
    detail_step: float,
    chroma_step_scale: float,
    pad_h: int,
    pad_w: int,
    orig_h: int,
    orig_w: int,
    need_half_rgb: bool = False,
    need_ll1: bool = True,
    need_ycbcr_padded: bool = False,
    reuse_buffers: bool = True,
    ll1_f16: bool = False,
    detail_channels: int = None,
):
    b_c = np.ascontiguousarray(b_hat_12, dtype=np.float32)
    det_ch = detail_channels
    if det_ch is None:
        if q_detail_9 is not None:
            det_ch = int(q_detail_9.shape[0])
        elif pred_detail_9 is not None:
            det_ch = int(pred_detail_9.shape[0])
        else:
            det_ch = 9
    q_ptr = None
    if q_detail_9 is not None:
        q_c = np.ascontiguousarray(q_detail_9, dtype=np.int32)
        q_ptr = q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    p_ptr = None
    if pred_detail_9 is not None:
        p_c = np.ascontiguousarray(pred_detail_9, dtype=np.float32)
        p_ptr = p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    key = (orig_h, orig_w)
    if reuse_buffers:
        slots = _REUSABLE_RGB_CACHE.get(key)
        if slots is None:
            slots = []
            _REUSABLE_RGB_CACHE[key] = slots
        out_rgb, out_half = None, None
        for idx in range(len(slots)):
            if sys.getrefcount(slots[idx][0]) == 2 and sys.getrefcount(slots[idx][1]) == 2:
                out_rgb, out_half = slots[idx]
                break
        if out_rgb is None:
            out_rgb = np.empty((3, orig_h, orig_w), dtype=np.float32)
            out_half = np.empty((3, (orig_h + 1) // 2, (orig_w + 1) // 2), dtype=np.float32)
            if len(slots) < 8:
                slots.append((out_rgb, out_half))
    else:
        out_rgb = np.empty((3, orig_h, orig_w), dtype=np.float32)
        out_half = np.empty((3, (orig_h + 1) // 2, (orig_w + 1) // 2), dtype=np.float32)

    half_ptr = out_half.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_half_rgb else None
    out_ll1 = None
    ll1_ptr = None
    ll1_f16_ptr = None
    if need_ll1:
        ll1_shape = (3, pad_h // 2, pad_w // 2)
        if ll1_f16:
            out_ll1 = (
                _get_pool_slot(_REUSABLE_LL1_F16_CACHE, (pad_h, pad_w), ll1_shape, np.float16)
                if reuse_buffers
                else np.empty(ll1_shape, dtype=np.float16)
            )
            ll1_f16_ptr = out_ll1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        else:
            out_ll1 = (
                _get_pool_slot(_REUSABLE_LL1_CACHE, (pad_h, pad_w), ll1_shape, np.float32)
                if reuse_buffers
                else np.empty(ll1_shape, dtype=np.float32)
            )
            ll1_ptr = out_ll1.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    out_ycbcr = None
    ycbcr_ptr = None
    if need_ycbcr_padded:
        y_shape = (3, pad_h, pad_w)
        out_ycbcr = _get_pool_slot(_REUSABLE_YCBCR_CACHE, (pad_h, pad_w), y_shape, np.float32) if reuse_buffers else np.empty(y_shape, dtype=np.float32)
        ycbcr_ptr = out_ycbcr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    rc = _lib.rv1_inv_dwt_2level_v13_mt(
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_ptr,
        p_ptr,
        ctypes.c_float(detail_step),
        ctypes.c_float(chroma_step_scale),
        int(pad_h),
        int(pad_w),
        int(orig_h),
        int(orig_w),
        out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        half_ptr,
        ll1_ptr,
        ycbcr_ptr,
        ll1_f16_ptr,
        int(det_ch),
    )
    if rc != 0:
        raise RuntimeError("rv1_inv_dwt_2level_v13_mt failed")
    return out_rgb, (out_half if need_half_rgb else None), out_ll1, out_ycbcr


def inv_dwt_2level_ycbcr_to_rgb_mt(
    b_hat_12: np.ndarray,
    q_detail_9: np.ndarray,
    detail_step: float,
    pad_h: int,
    pad_w: int,
    orig_h: int,
    orig_w: int,
    reuse_buffers: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    b_c = np.ascontiguousarray(b_hat_12, dtype=np.float32)
    q_ptr = None
    if q_detail_9 is not None:
        q_c = np.ascontiguousarray(q_detail_9, dtype=np.int32)
        q_ptr = q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    key = (orig_h, orig_w)
    if reuse_buffers:
        slots = _REUSABLE_RGB_CACHE.get(key)
        if slots is None:
            slots = []
            _REUSABLE_RGB_CACHE[key] = slots
        out_rgb = None
        out_half = None
        for idx in range(len(slots)):
            if sys.getrefcount(slots[idx][0]) == 2 and sys.getrefcount(slots[idx][1]) == 2:
                out_rgb, out_half = slots[idx]
                break
        if out_rgb is None:
            out_rgb = np.empty((3, orig_h, orig_w), dtype=np.float32)
            out_half = np.empty((3, (orig_h + 1) // 2, (orig_w + 1) // 2), dtype=np.float32)
            if len(slots) < 8:
                slots.append((out_rgb, out_half))
    else:
        out_rgb = np.empty((3, orig_h, orig_w), dtype=np.float32)
        out_half = np.empty((3, (orig_h + 1) // 2, (orig_w + 1) // 2), dtype=np.float32)
    rc = _lib.rv1_inv_dwt_2level_ycbcr_to_rgb_mt(
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_ptr,
        ctypes.c_float(detail_step),
        int(pad_h),
        int(pad_w),
        int(orig_h),
        int(orig_w),
        out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_half.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError("rv1_inv_dwt_2level_ycbcr_to_rgb_mt failed")
    return out_rgb, out_half


# --- NIST FIPS-203 ML-KEM-768 ---
def mlkem768_keygen() -> Tuple[bytes, bytes]:
    pk = ctypes.create_string_buffer(1184)
    sk = ctypes.create_string_buffer(2400)
    if _lib.rv1_mlkem768_keygen(pk, sk) != 0:
        raise RuntimeError("ML-KEM-768 keygen failed")
    return pk.raw, sk.raw


def mlkem768_encaps(pk: bytes) -> Tuple[bytes, bytes]:
    assert len(pk) == 1184
    ct = ctypes.create_string_buffer(1088)
    ss = ctypes.create_string_buffer(32)
    if _lib.rv1_mlkem768_encaps(pk, ct, ss) != 0:
        raise RuntimeError("ML-KEM-768 encaps failed")
    return ct.raw, ss.raw


def mlkem768_decaps(sk: bytes, ct: bytes) -> bytes:
    assert len(sk) == 2400 and len(ct) == 1088
    ss = ctypes.create_string_buffer(32)
    if _lib.rv1_mlkem768_decaps(sk, ct, ss) != 0:
        raise RuntimeError("ML-KEM-768 decaps failed")
    return ss.raw


# --- NIST FIPS-204 ML-DSA-65 ---
def mldsa65_keygen() -> Tuple[bytes, bytes]:
    pk = ctypes.create_string_buffer(1952)
    sk = ctypes.create_string_buffer(4032)
    if _lib.rv1_mldsa65_keygen(pk, sk) != 0:
        raise RuntimeError("ML-DSA-65 keygen failed")
    return pk.raw, sk.raw


def mldsa65_sign(sk: bytes, msg: bytes) -> bytes:
    assert len(sk) == 4032
    sig = ctypes.create_string_buffer(3309)
    slen = ctypes.c_int32(0)
    if _lib.rv1_mldsa65_sign(sk, msg, len(msg), sig, ctypes.byref(slen)) != 0:
        raise RuntimeError("ML-DSA-65 sign failed")
    return sig.raw[: slen.value]


def mldsa65_verify(pk: bytes, msg: bytes, sig: bytes) -> bool:
    assert len(pk) == 1952
    return _lib.rv1_mldsa65_verify(pk, msg, len(msg), sig, len(sig)) == 1
