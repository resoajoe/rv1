#!/usr/bin/env python3
"""
Zero-Dependency Single-TU WebAssembly SIMD Builder (`clang --target=wasm32 -msimd128 -O3` -> `.wasm`).

Compiles freestanding C (`runtime/wasm/rv1_wasm_simd.c`) with Apple/LLVM `clang --target=wasm32`
and statically resolves WebAssembly Linking v2 data segments, BSS allocations, and 5-byte padded
LEB128 / 4-byte I32 code & data relocations into a standalone `.wasm` module (`rv1_wasm_simd.wasm`)
requiring zero external linker (`wasm-ld` / `emcc`) installation.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import tempfile
from typing import Dict, List, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# WebAssembly Linking v2 constants
WASM_SEGMENT_INFO = 5
WASM_SYMBOL_TABLE = 8

SYMTAB_FUNCTION = 0
SYMTAB_DATA = 1
SYMTAB_GLOBAL = 2
SYMTAB_SECTION = 3
SYMTAB_EVENT = 4
SYMTAB_TABLE = 5

WASM_SYM_UNDEFINED = 0x10
WASM_SYM_EXPLICIT_NAME = 0x40

R_WASM_FUNCTION_INDEX_LEB = 0
R_WASM_TABLE_INDEX_SLEB = 1
R_WASM_TABLE_INDEX_I32 = 2
R_WASM_MEMORY_ADDR_LEB = 3
R_WASM_MEMORY_ADDR_SLEB = 4
R_WASM_MEMORY_ADDR_I32 = 5
R_WASM_TYPE_INDEX_LEB = 6
R_WASM_GLOBAL_INDEX_LEB = 7
R_WASM_GLOBAL_INDEX_I32 = 13


def read_uleb(buf: bytes, pos: int) -> Tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return res, pos
        shift += 7


def read_sleb(buf: bytes, pos: int) -> Tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if shift < 64 and (b & 0x40):
                res |= -(1 << shift)
            return res, pos


def write_uleb(val: int) -> bytes:
    assert val >= 0
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def write_sleb(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if (val == 0 and (b & 0x40) == 0) or (val == -1 and (b & 0x40) != 0):
            out.append(b)
            break
        out.append(b | 0x80)
    return bytes(out)


def write_uleb_5(val: int) -> bytes:
    out = bytearray(5)
    for i in range(5):
        b = val & 0x7F
        val >>= 7
        out[i] = (b | 0x80) if i < 4 else b
    return bytes(out)


def write_sleb_5(val: int) -> bytes:
    out = bytearray(5)
    for i in range(5):
        b = val & 0x7F
        val >>= 7
        out[i] = (b | 0x80) if i < 4 else b
    return bytes(out)


def _align_up(x: int, align: int) -> int:
    return (x + align - 1) & ~(align - 1)


def link_single_wasm_object(obj_bytes: bytes, stack_top: int = 262144) -> Tuple[bytes, int]:
    """Resolve data segments and relocations in a single-TU Wasm `.o` file; returns `(wasm_bytes, heap_base)`."""
    if obj_bytes[:8] != b"\x00asm\x01\x00\x00\x00":
        raise ValueError("Invalid WebAssembly object header")

    sections: List[Tuple[int, str, bytes]] = []
    pos = 8
    while pos < len(obj_bytes):
        sid = obj_bytes[pos]
        pos += 1
        slen, pos = read_uleb(obj_bytes, pos)
        payload = obj_bytes[pos : pos + slen]
        pos += slen
        cname = ""
        if sid == 0:
            nlen, q = read_uleb(payload, 0)
            cname = payload[q : q + nlen].decode("utf-8", errors="replace")
        sections.append((sid, cname, payload))

    # 1. Parse existing Data segments (Section 11) to discover raw data blobs
    data_blobs: List[bytes] = []
    for sid, _, payload in sections:
        if sid == 11:
            cnt, p = read_uleb(payload, 0)
            for _ in range(cnt):
                mode, p = read_uleb(payload, p)
                if mode == 0:
                    assert payload[p] == 0x41  # i32.const
                    p += 1
                    _old_off, p = read_sleb(payload, p)
                    assert payload[p] == 0x0B  # end
                    p += 1
                elif mode == 2:
                    _mem_idx, p = read_uleb(payload, p)
                    assert payload[p] == 0x41
                    p += 1
                    _old_off, p = read_sleb(payload, p)
                    assert payload[p] == 0x0B
                    p += 1
                else:
                    raise ValueError(f"Unsupported passive Wasm data segment mode={mode}")
                dlen, p = read_uleb(payload, p)
                data_blobs.append(payload[p : p + dlen])
                p += dlen

    # 2. Parse `linking` custom section (segment alignments & symbol table)
    seg_aligns: List[int] = [16] * len(data_blobs)
    symbols: List[Dict[str, int]] = []
    for sid, cname, payload in sections:
        if sid == 0 and cname == "linking":
            nlen, p = read_uleb(payload, 0)
            p += nlen
            ver, p = read_uleb(payload, p)
            if ver != 2:
                raise ValueError(f"Unsupported Wasm linking metadata version {ver}")
            while p < len(payload):
                sub_type = payload[p]
                p += 1
                sub_len, p = read_uleb(payload, p)
                sub_end = p + sub_len
                if sub_type == WASM_SEGMENT_INFO:
                    scnt, q = read_uleb(payload, p)
                    for idx in range(scnt):
                        sn_len, q = read_uleb(payload, q)
                        q += sn_len
                        align_p2, q = read_uleb(payload, q)
                        _sflags, q = read_uleb(payload, q)
                        if idx < len(seg_aligns):
                            seg_aligns[idx] = max(4, 1 << align_p2)
                elif sub_type == WASM_SYMBOL_TABLE:
                    scnt, q = read_uleb(payload, p)
                    for _ in range(scnt):
                        kind = payload[q]
                        q += 1
                        flags, q = read_uleb(payload, q)
                        is_undef = bool(flags & WASM_SYM_UNDEFINED)
                        has_exp_name = bool(flags & WASM_SYM_EXPLICIT_NAME)
                        info: Dict[str, int] = {"kind": kind, "flags": flags}
                        if kind in (SYMTAB_FUNCTION, SYMTAB_GLOBAL, SYMTAB_EVENT, SYMTAB_TABLE):
                            elem_idx, q = read_uleb(payload, q)
                            info["index"] = elem_idx
                            if (not is_undef) or has_exp_name:
                                nl, q = read_uleb(payload, q)
                                q += nl
                        elif kind == SYMTAB_DATA:
                            nl, q = read_uleb(payload, q)
                            q += nl
                            if not is_undef:
                                seg_i, q = read_uleb(payload, q)
                                off_i, q = read_uleb(payload, q)
                                sz_i, q = read_uleb(payload, q)
                                info["segment"] = seg_i
                                info["offset"] = off_i
                                info["size"] = sz_i
                            else:
                                info["segment"] = -1
                                info["offset"] = 0
                                info["size"] = 0
                        elif kind == SYMTAB_SECTION:
                            sec_i, q = read_uleb(payload, q)
                            info["section"] = sec_i
                        else:
                            raise ValueError(f"Unknown Wasm symbol kind {kind}")
                        symbols.append(info)
                p = sub_end

    # 3. Assign sequential memory addresses above `stack_top` to all Data segments
    cur_addr = _align_up(stack_top, 16)
    seg_addrs: List[int] = []
    for idx, blob in enumerate(data_blobs):
        cur_addr = _align_up(cur_addr, seg_aligns[idx])
        seg_addrs.append(cur_addr)
        cur_addr += max(len(blob), 1)
    heap_base = _align_up(cur_addr, 16)

    # Resolve symbol absolute values
    sym_values: List[int] = []
    for sym in symbols:
        k = sym["kind"]
        if k == SYMTAB_DATA:
            seg_i = sym.get("segment", -1)
            if seg_i < 0:
                raise ValueError("Undefined external data symbol in freestanding Wasm object")
            sym_values.append(seg_addrs[seg_i] + sym["offset"])
        elif k in (SYMTAB_FUNCTION, SYMTAB_GLOBAL, SYMTAB_EVENT, SYMTAB_TABLE):
            sym_values.append(sym["index"])
        else:
            sym_values.append(0)

    # 4. Collect relocations keyed by target section index in `sections`
    # First map non-custom/all section order index (Wasm object section indices count EVERY section 0..N-1)
    mut_payloads: List[bytearray] = [bytearray(s[2]) for s in sections]

    for sid, cname, payload in sections:
        if sid == 0 and cname.startswith("reloc."):
            nlen, p = read_uleb(payload, 0)
            p += nlen
            target_sec_idx, p = read_uleb(payload, p)
            rcnt, p = read_uleb(payload, p)
            target_buf = mut_payloads[target_sec_idx]
            for _ in range(rcnt):
                rtype = payload[p]
                p += 1
                roff, p = read_uleb(payload, p)
                rsym, p = read_uleb(payload, p)
                addend = 0
                if rtype in (R_WASM_MEMORY_ADDR_LEB, R_WASM_MEMORY_ADDR_SLEB, R_WASM_MEMORY_ADDR_I32):
                    addend, p = read_sleb(payload, p)
                val = sym_values[rsym] + addend
                if rtype in (
                    R_WASM_FUNCTION_INDEX_LEB,
                    R_WASM_MEMORY_ADDR_LEB,
                    R_WASM_TYPE_INDEX_LEB,
                    R_WASM_GLOBAL_INDEX_LEB,
                ):
                    target_buf[roff : roff + 5] = write_uleb_5(val)
                elif rtype in (R_WASM_MEMORY_ADDR_SLEB, R_WASM_TABLE_INDEX_SLEB):
                    target_buf[roff : roff + 5] = write_sleb_5(val)
                elif rtype in (R_WASM_MEMORY_ADDR_I32, R_WASM_TABLE_INDEX_I32, R_WASM_GLOBAL_INDEX_I32):
                    struct.pack_into("<I", target_buf, roff, val & 0xFFFFFFFF)
                else:
                    raise ValueError(f"Unsupported Wasm relocation type {rtype}")

    # 5. Rebuild Section 11 (Data) using patched data blobs + assigned `seg_addrs`
    new_data_sec: bytes = b""
    for idx, (sid, _, _) in enumerate(sections):
        if sid == 11:
            patched_sec11 = bytes(mut_payloads[idx])
            patched_blobs: List[bytes] = []
            cnt, p = read_uleb(patched_sec11, 0)
            for _ in range(cnt):
                mode, p = read_uleb(patched_sec11, p)
                if mode == 2:
                    _, p = read_uleb(patched_sec11, p)
                p += 1  # 0x41
                _, p = read_sleb(patched_sec11, p)
                p += 1  # 0x0B
                dlen, p = read_uleb(patched_sec11, p)
                patched_blobs.append(patched_sec11[p : p + dlen])
                p += dlen

            parts = [write_uleb(len(patched_blobs))]
            for b_i, blob in enumerate(patched_blobs):
                # Emit standard active data segment (mode 0, i32.const addr, end, len, bytes)
                parts.append(b"\x00\x41" + write_sleb(seg_addrs[b_i]) + b"\x0b" + write_uleb(len(blob)) + blob)
            new_data_sec = b"".join(parts)

    # 6. Assemble final standalone `.wasm` binary (stripping linking, reloc.*, and optional data-count if unchanged)
    out = bytearray(b"\x00asm\x01\x00\x00\x00")
    for idx, (sid, cname, _) in enumerate(sections):
        if sid == 0 and (cname == "linking" or cname.startswith("reloc.")):
            continue
        sec_bytes = new_data_sec if sid == 11 else bytes(mut_payloads[idx])
        out.append(sid)
        out.extend(write_uleb(len(sec_bytes)))
        out.extend(sec_bytes)

    return bytes(out), heap_base


def build_wasm_module(c_path: str, out_wasm_path: str, stack_top: int = 262144) -> Tuple[int, int]:
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
        obj_path = tf.name
    try:
        subprocess.check_call(
            [
                "clang",
                "--target=wasm32",
                "-msimd128",
                "-O3",
                "-nostdlib",
                "-fno-builtin",
                "-Wno-unused-function",
                "-c",
                c_path,
                "-o",
                obj_path,
            ]
        )
        with open(obj_path, "rb") as f:
            obj_bytes = f.read()
        wasm_bytes, heap_base = link_single_wasm_object(obj_bytes, stack_top=stack_top)
        os.makedirs(os.path.dirname(os.path.abspath(out_wasm_path)), exist_ok=True)
        with open(out_wasm_path, "wb") as f:
            f.write(wasm_bytes)
        return len(wasm_bytes), heap_base
    finally:
        if os.path.exists(obj_path):
            os.remove(obj_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build freestanding RV1 v1.6 WebAssembly SIMD module")
    parser.add_argument(
        "--src",
        type=str,
        default=os.path.join(ROOT_DIR, "runtime", "wasm", "rv1_wasm_simd.c"),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_wasm_simd.wasm"),
    )
    args = parser.parse_args()
    n_bytes, heap_base = build_wasm_module(args.src, args.out)
    print(f"[RV1 WASM SIMD] Built {args.out} ({n_bytes:,} B, heap_base={heap_base:,} B)")


if __name__ == "__main__":
    main()
