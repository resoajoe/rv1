"""Python ctypes bindings to RV1 native C++ rANS + NIST FIPS-203/204 PQC library."""

from __future__ import annotations

import ctypes
import math
import os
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
