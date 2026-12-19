/**
 * Resoa-V1 (RV1) v1.4 Browser Bitstream Parser, 14-Bit rANS Entropy Decoder,
 * FIPS-202 SHA3-256 / SHAKE-256 Fisher-Yates Selective Decryption,
 * 3-Wavefront SC-ChARM Client Context Evaluator, and Wet-Paper STC (h=7) Extractor.
 *
 * Zero external dependencies — pure TypedArray ES Module matching runtime/cpp/rv1_core_native.cpp bit-for-bit.
 */

// =====================================================================
// 1. PURE JS FIPS-202 KECCAK-f[1600] (SHA3-256 & SHAKE-256)
// =====================================================================
const KECCAK_RC = [
  0x0000000000000001n, 0x0000000000008082n, 0x800000000000808an, 0x8000000080008000n,
  0x000000000000808bn, 0x0000000080000001n, 0x8000000080008081n, 0x8000000000008009n,
  0x000000000000008an, 0x0000000000000088n, 0x0000000080008009n, 0x000000008000000an,
  0x000000008000808bn, 0x800000000000008bn, 0x8000000000008089n, 0x8000000000008003n,
  0x8000000000008002n, 0x8000000000000080n, 0x000000000000800an, 0x800000008000000an,
  0x8000000080008081n, 0x8000000000008080n, 0x0000000080000001n, 0x8000000080008008n,
];

const KECCAK_ROTC = [
  1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
  27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAK_PILN = [
  10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
  15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

const MASK64 = 0xffffffffffffffffn;

function rotl64(x, n) {
  const s = BigInt(n);
  return ((x << s) | (x >> (64n - s))) & MASK64;
}

function keccakF1600(stBytes) {
  const dv = new DataView(stBytes.buffer, stBytes.byteOffset, 200);
  const st = new BigUint64Array(25);
  for (let i = 0; i < 25; i++) st[i] = dv.getBigUint64(i * 8, true);
  const bc = new BigUint64Array(5);

  for (let round = 0; round < 24; round++) {
    for (let i = 0; i < 5; i++) {
      bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
    }
    for (let i = 0; i < 5; i++) {
      const t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
      for (let j = 0; j < 25; j += 5) st[j + i] = (st[j + i] ^ t) & MASK64;
    }
    let t = st[1];
    for (let i = 0; i < 24; i++) {
      const j = KECCAK_PILN[i];
      const tmp = st[j];
      st[j] = rotl64(t, KECCAK_ROTC[i]);
      t = tmp;
    }
    for (let j = 0; j < 25; j += 5) {
      for (let i = 0; i < 5; i++) bc[i] = st[j + i];
      for (let i = 0; i < 5; i++) {
        st[j + i] = (st[j + i] ^ ((~bc[(i + 1) % 5] & MASK64) & bc[(i + 2) % 5])) & MASK64;
      }
    }
    st[0] = (st[0] ^ KECCAK_RC[round]) & MASK64;
  }
  for (let i = 0; i < 25; i++) dv.setBigUint64(i * 8, st[i], true);
}

function keccakSponge(inputBytes, rateBytes, domainPad, outLen) {
  const st = new Uint8Array(200);
  let pt = 0;
  for (let i = 0; i < inputBytes.length; i++) {
    st[pt++] ^= inputBytes[i];
    if (pt === rateBytes) {
      keccakF1600(st);
      pt = 0;
    }
  }
  st[pt] ^= domainPad;
  st[rateBytes - 1] ^= 0x80;
  keccakF1600(st);

  const out = new Uint8Array(outLen);
  let outPos = 0;
  while (outPos < outLen) {
    const take = Math.min(rateBytes, outLen - outPos);
    out.set(st.subarray(0, take), outPos);
    outPos += take;
    if (outPos < outLen) keccakF1600(st);
  }
  return out;
}

export function sha3_256(bytes) {
  return keccakSponge(bytes, 136, 0x06, 32);
}

export function shake256(bytes, outLen) {
  return keccakSponge(bytes, 136, 0x1f, outLen);
}

export function bytesToHex(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i++) s += bytes[i].toString(16).padStart(2, "0");
  return s;
}

export function hexToBytes(hex) {
  const clean = hex.trim().replace(/^0x/i, "");
  const out = new Uint8Array(clean.length >> 1);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16) || 0;
  }
  return out;
}

function concatBytes(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

const ASCII_ENC = new TextEncoder();

// =====================================================================
// 2. RV1 v1.4 BINARY NAL PARSER, SFU LAYER DROP & PROVENANCE DIGEST
// =====================================================================
export const FLAG_PQC_HDR = 1 << 0;
export const FLAG_HAS_MOTION = 1 << 1;
export const FLAG_HAS_DETAIL = 1 << 2;
export const FLAG_HAS_STC = 1 << 3;
export const FLAG_DETAIL_INTER = 1 << 4;
export const FLAG_DETAIL_FLOW_WARP = 1 << 5;
const NAL_HDR_SIZE = 22;
const PQC_HDR_SIZE = 1100;
const OFFSET_TBL_SIZE = 20;
const WF3_NONCE_TAG = 0x3333333333333333n;

export function parseRv1Nal(uint8) {
  if (uint8.length < NAL_HDR_SIZE + OFFSET_TBL_SIZE) {
    throw new Error("NAL too short for RV1 v1.4 header");
  }
  if (uint8[0] !== 0x52 || uint8[1] !== 0x56 || uint8[2] !== 0x31 || uint8[3] !== 0x00) {
    throw new Error("Invalid RV1 magic header (expected 'RV1\\0')");
  }
  const dv = new DataView(uint8.buffer, uint8.byteOffset, uint8.byteLength);
  const flags = dv.getUint8(4);
  const ftAndQ = dv.getUint8(5);
  const wireVersion = (flags >> 6) & 0x03;
  const frameType = ftAndQ & 0x03;
  const qLevel = ((ftAndQ >> 2) & 0x3f) / 21.0;

  const gopId = dv.getUint16(6, true);
  const frameIdx = dv.getUint16(8, true);
  const refIdx = dv.getUint16(10, true);
  const width = dv.getUint16(12, true);
  const height = dv.getUint16(14, true);
  const stcPayloadLen = dv.getUint16(16, true);
  const detailStep = dv.getFloat32(18, true);

  let pos = NAL_HDR_SIZE;
  let pqcHeader = new Uint8Array(0);
  if (flags & FLAG_PQC_HDR) {
    pqcHeader = uint8.subarray(pos, pos + PQC_HDR_SIZE);
    pos += PQC_HDR_SIZE;
  }

  const lenHyper = dv.getUint32(pos, true);
  const lenMotion = dv.getUint32(pos + 4, true);
  const lenAnchor = dv.getUint32(pos + 8, true);
  const lenNonAnchor = dv.getUint32(pos + 12, true);
  const lenDetail = dv.getUint32(pos + 16, true);
  pos += OFFSET_TBL_SIZE;

  const segHyper = uint8.subarray(pos, pos + lenHyper); pos += lenHyper;
  const segMotion = uint8.subarray(pos, pos + lenMotion); pos += lenMotion;
  const segAnchor = uint8.subarray(pos, pos + lenAnchor); pos += lenAnchor;
  const segNonAnchor = uint8.subarray(pos, pos + lenNonAnchor); pos += lenNonAnchor;
  const segDetail = uint8.subarray(pos, pos + lenDetail);

  const padH = Math.ceil(height / 128) * 128;
  const padW = Math.ceil(width / 128) * 128;

  return {
    totalBytes: uint8.length,
    wireVersion,
    flags,
    ftAndQ,
    frameType,
    qLevel,
    gopId,
    frameIdx,
    refIdx,
    width,
    height,
    padW,
    padH,
    stcPayloadLen,
    detailStep,
    hasPqcHdr: Boolean(flags & FLAG_PQC_HDR),
    hasMotion: Boolean(flags & FLAG_HAS_MOTION),
    hasDetail: Boolean(flags & FLAG_HAS_DETAIL) && lenDetail > 0,
    hasStc: Boolean(flags & FLAG_HAS_STC) && stcPayloadLen > 0,
    pqcHeader,
    segHyper,
    segMotion,
    segAnchor,
    segNonAnchor,
    segDetail,
  };
}

export function stripDetailLayerSfu(uint8) {
  const p = parseRv1Nal(uint8);
  if (!p.hasDetail) return uint8.slice();
  const baseCutoff =
    NAL_HDR_SIZE +
    p.pqcHeader.length +
    OFFSET_TBL_SIZE +
    p.segHyper.length +
    p.segMotion.length +
    p.segAnchor.length +
    p.segNonAnchor.length;
  const out = uint8.slice(0, baseCutoff);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  out[4] = p.flags & ~(FLAG_HAS_DETAIL | FLAG_HAS_STC | FLAG_DETAIL_INTER | FLAG_DETAIL_FLOW_WARP);
  dv.setUint16(16, 0, true); // stc_payload_len = 0
  const offTblPos = NAL_HDR_SIZE + p.pqcHeader.length;
  dv.setUint32(offTblPos + 16, 0, true); // len_detail = 0
  return out;
}

export function computeProvenanceDigest(parsed, gopAnchorDigest = null) {
  const prefix = ASCII_ENC.encode("RV1_PROVENANCE_V1_4|");
  const geom = new Uint8Array(11);
  const dv = new DataView(geom.buffer);
  dv.setUint16(0, parsed.gopId, true);
  dv.setUint16(2, parsed.frameIdx, true);
  dv.setUint16(4, parsed.refIdx, true);
  dv.setUint16(6, parsed.width, true);
  dv.setUint16(8, parsed.height, true);
  dv.setUint8(10, parsed.ftAndQ);
  const anchor = gopAnchorDigest && gopAnchorDigest.length === 32 ? gopAnchorDigest : new Uint8Array(32);
  return sha3_256(
    concatBytes(prefix, geom, anchor, parsed.segHyper, parsed.segMotion, parsed.segAnchor, parsed.segNonAnchor)
  );
}

export function deriveGopSubkeys(masterSecretBytes, gopId) {
  const gopBe = new Uint8Array(4);
  new DataView(gopBe.buffer).setUint32(0, gopId >>> 0, false);
  const kdf = (label) =>
    shake256(concatBytes(masterSecretBytes, ASCII_ENC.encode("|RV1|" + label), gopBe), 32);
  return {
    kEnc: kdf("ENC"),
    kSteg: kdf("STEG"),
    kAuth: kdf("AUTH"),
  };
}

export function deriveFrameStegKey(kStegBase, frameIdx) {
  if (frameIdx === 0) return kStegBase;
  const fLe = new Uint8Array(4);
  new DataView(fLe.buffer).setUint32(0, frameIdx >>> 0, true);
  return shake256(concatBytes(kStegBase, ASCII_ENC.encode("|F|"), fLe), 32);
}

export function computePframeMerkleTag(kAuth, gopAnchorDigest, refFrameDigest, frameDigest) {
  const anchor = gopAnchorDigest && gopAnchorDigest.length === 32 ? gopAnchorDigest : new Uint8Array(32);
  const refD = refFrameDigest && refFrameDigest.length === 32 ? refFrameDigest : anchor;
  return shake256(
    concatBytes(ASCII_ENC.encode("RV1_MERKLE_DAG_V1_5|"), kAuth, anchor, refD, frameDigest),
    32
  );
}

const _GOP_REFERENCED_CACHE = new Map();
const _GOP_LAST_NEEDED_CACHE = new Map();

export const CONTAINER_FLAG_PQC_ENCRYPTED = 1 << 0;
export const CONTAINER_FLAG_HAS_DSA_PUBKEY = 1 << 1;
export const CONTAINER_FLAG_MERKLE_STC = 1 << 2;
export const CONTAINER_FLAG_10BIT_HDR = 1 << 3;
export const CONTAINER_FLAG_BT2020_PQ = 1 << 4;

// =====================================================================
// 2b. WEBASSEMBLY SIMD RUNTIME (FIPS-203 ML-KEM-768, FIPS-204 ML-DSA-65, 14-BIT rANS & STC)
// =====================================================================
export class Rv1WasmRuntime {
  constructor(instance, mem, tblPtr, arenaStart) {
    this.instance = instance;
    this.exports = instance.exports;
    this.mem = mem;
    this.tblPtr = tblPtr;
    this.arenaStart = arenaStart;
    this.top = arenaStart;
  }

  static async load(wasmSource = null) {
    let wasmBytes = null;
    if (wasmSource instanceof Uint8Array || wasmSource instanceof ArrayBuffer) {
      wasmBytes = wasmSource;
    } else {
      const targetUrl = wasmSource || new URL("./rv1_wasm_simd.wasm", import.meta.url);
      const urlStr = typeof targetUrl === "string" ? targetUrl : targetUrl.href;
      if (urlStr.startsWith("file://")) {
        const fsMod = await import("node:fs/promises");
        const urlMod = await import("node:url");
        wasmBytes = await fsMod.readFile(urlMod.fileURLToPath(urlStr));
      } else if (typeof fetch === "function") {
        const resp = await fetch(urlStr);
        if (!resp.ok) throw new Error(`Failed to fetch WASM SIMD module (${resp.status}): ${urlStr}`);
        wasmBytes = await resp.arrayBuffer();
      } else {
        const fsMod = await import("node:fs/promises");
        wasmBytes = await fsMod.readFile(urlStr);
      }
    }

    const mem = new WebAssembly.Memory({ initial: 512 }); // 32 MB initial arena (auto-grows for 4K/8K)
    const { instance } = await WebAssembly.instantiate(wasmBytes, {
      env: {
        __linear_memory: mem,
        __stack_pointer: new WebAssembly.Global({ value: "i32", mutable: true }, 262144),
        __indirect_function_table: new WebAssembly.Table({ initial: 0, element: "anyfunc" }),
      },
    });
    const ex = instance.exports;
    const tblBytes = ex.rv1_wasm_tables_bytes() >>> 0;
    const tblPtr = 524288; // Safely above 256KB stack + linked static data segments
    const arenaStart = (tblPtr + tblBytes + 63) & ~63;
    ex.rv1_wasm_init(tblPtr);
    return new Rv1WasmRuntime(instance, mem, tblPtr, arenaStart);
  }

  _reset() {
    this.top = this.arenaStart;
  }

  _alloc(byteLen) {
    const aligned = (this.top + 15) & ~15;
    const nextTop = aligned + Math.max(16, byteLen);
    const curBytes = this.mem.buffer.byteLength;
    if (nextTop > curBytes) {
      const extraPages = Math.ceil((nextTop - curBytes) / 65536) + 16;
      this.mem.grow(extraPages);
    }
    this.top = nextTop;
    return aligned;
  }

  _putU8(arr) {
    const p = this._alloc(arr.length);
    new Uint8Array(this.mem.buffer).set(arr, p);
    return p;
  }

  mlkem768Decaps(dkBytes, ctBytes) {
    if (!dkBytes || dkBytes.length !== 2400) throw new Error("ML-KEM-768 secret key must be 2,400 bytes");
    if (!ctBytes || ctBytes.length !== 1088) throw new Error("ML-KEM-768 ciphertext must be 1,088 bytes");
    this._reset();
    const dkP = this._putU8(dkBytes);
    const ctP = this._putU8(ctBytes);
    const ssP = this._alloc(32);
    const rc = this.exports.rv1_wasm_mlkem768_decaps(dkP, ctP, ssP);
    if (rc !== 0) throw new Error("WASM ML-KEM-768 decapsulation failed");
    return new Uint8Array(this.mem.buffer.slice(ssP, ssP + 32));
  }

  mlkem768EncapsDet(ekBytes, m32Bytes) {
    if (!ekBytes || ekBytes.length !== 1184) throw new Error("ML-KEM-768 public key must be 1,184 bytes");
    if (!m32Bytes || m32Bytes.length !== 32) throw new Error("ML-KEM-768 seed m must be 32 bytes");
    this._reset();
    const ekP = this._putU8(ekBytes);
    const mP = this._putU8(m32Bytes);
    const ctP = this._alloc(1088);
    const ssP = this._alloc(32);
    const rc = this.exports.rv1_wasm_mlkem768_encaps_det(ekP, mP, ctP, ssP);
    if (rc !== 0) throw new Error("WASM ML-KEM-768 encapsulation failed");
    return {
      ciphertext: new Uint8Array(this.mem.buffer.slice(ctP, ctP + 1088)),
      sharedSecret: new Uint8Array(this.mem.buffer.slice(ssP, ssP + 32)),
    };
  }

  mldsa65Verify(pkBytes, msgBytes, sigBytes) {
    if (!pkBytes || pkBytes.length !== 1952 || !sigBytes || sigBytes.length !== 3309 || !msgBytes) {
      return false;
    }
    this._reset();
    const pkP = this._putU8(pkBytes);
    const msgP = this._putU8(msgBytes);
    const sigP = this._putU8(sigBytes);
    return this.exports.rv1_wasm_mldsa65_verify(pkP, msgP, msgBytes.length, sigP, sigBytes.length) === 1;
  }

  decryptHyperprior(zEncI32, C, hw, key32, frameId) {
    this._reset();
    const count = C * hw;
    const zInP = this._alloc(count * 4);
    const zOutP = this._alloc(count * 4);
    const permP = this._alloc(hw * 4);
    const keyP = this._putU8(key32);
    new Int32Array(this.mem.buffer, zInP, count).set(zEncI32);
    this.exports.rv1_wasm_decrypt_hyperprior(zInP, C, hw, keyP, frameId >>> 0, zOutP, permP);
    return new Int32Array(this.mem.buffer.slice(zOutP, zOutP + count * 4));
  }

  ransDecodeGaussianIdxMt(inBuf, scaleIndices, count) {
    this._reset();
    const inP = this._putU8(inBuf);
    const idxP = this._putU8(scaleIndices);
    const outP = this._alloc(count * 4);
    const rc = this.exports.rv1_wasm_rans_decode_gaussian_mt(inP, inBuf.length, idxP, count, outP);
    if (rc !== 0) throw new Error("WASM Gaussian rANS decode failed");
    return new Int32Array(this.mem.buffer.slice(outP, outP + count * 4));
  }

  ransDecodeCheckerboardFloat32(inBuf, sidxChw, C, H, W, parity, signKey, frameNonceBig, outF32 = null, outChOffset = 0) {
    this._reset();
    const halfCount = C * H * (W >> 1);
    const totalOut = (outChOffset + C) * H * W;
    const inP = this._putU8(inBuf);
    const sidxP = this._putU8(sidxChw);
    const keyP = signKey ? this._putU8(signKey) : 0;
    const outP = this._alloc(totalOut * 4);
    if (outF32) {
      new Float32Array(this.mem.buffer, outP, Math.min(totalOut, outF32.length)).set(
        outF32.subarray(0, Math.min(totalOut, outF32.length))
      );
    }
    const scIdxP = this._alloc(halfCount);
    const scOutP = this._alloc(halfCount * 4);
    const nonceLo = Number(frameNonceBig & 0xffffffffn) >>> 0;
    const nonceHi = Number((frameNonceBig >> 32n) & 0xffffffffn) >>> 0;
    const rc = this.exports.rv1_wasm_rans_decode_checkerboard_mt(
      inP, inBuf.length, sidxP, C, H, W, parity,
      keyP, signKey ? 1 : 0, nonceLo, nonceHi,
      outP, outChOffset, scIdxP, scOutP
    );
    if (rc !== 0) throw new Error("WASM Checkerboard rANS decode failed");
    if (outF32) {
      const startEl = outChOffset * H * W;
      const sliceLen = C * H * W;
      outF32.set(new Float32Array(this.mem.buffer, outP + startEl * 4, sliceLen), startEl);
      return outF32;
    }
    return new Float32Array(this.mem.buffer.slice(outP, outP + C * H * W * 4));
  }

  ransDecodeDetail2dMt(inBuf, C, H, W, signKey, frameNonceBig) {
    this._reset();
    const total = C * H * W;
    const cap = Math.max(total * 2, 65536);
    const inP = this._putU8(inBuf);
    const keyP = signKey ? this._putU8(signKey) : 0;
    const outP = this._alloc(total * 4);
    const scI32P = this._alloc(cap * 4);
    const lutP = this._alloc(16384);
    const nonceLo = Number(frameNonceBig & 0xffffffffn) >>> 0;
    const nonceHi = Number((frameNonceBig >> 32n) & 0xffffffffn) >>> 0;
    const rc = this.exports.rv1_wasm_rans_decode_detail_2d_mt(
      inP, inBuf.length, C, H, W,
      keyP, signKey ? 1 : 0, nonceLo, nonceHi,
      outP, scI32P, cap, lutP
    );
    if (rc !== 0) throw new Error("WASM 0xD2 Detail 2D-rANS decode failed");
    return new Int32Array(this.mem.buffer.slice(outP, outP + total * 4));
  }

  extractWetPaperStcSubbands(qDetailChw, halfH, halfW, kSteg, payloadByteLen) {
    this._reset();
    const useCount = Math.min(qDetailChw.length, 2 * halfH * halfW);
    const qP = this._alloc(useCount * 4);
    new Int32Array(this.mem.buffer, qP, useCount).set(qDetailChw.subarray(0, useCount));
    const keyP = this._putU8(kSteg);
    const outP = this._alloc(payloadByteLen);
    const actualLen = this.exports.rv1_wasm_stc_extract_subbands(qP, halfH, halfW, keyP, payloadByteLen, outP);
    if (actualLen < 0) throw new Error("WASM Wet-Paper STC extraction failed (insufficient cover)");
    return new Uint8Array(this.mem.buffer.slice(outP, outP + actualLen));
  }
}

export function validateGopSize(gopSize = 32) {
  const gs = Number(gopSize) | 0;
  if (gs < 1 || gs > 256) {
    throw new Error(`gopSize must be in [1, 256], got ${gopSize}`);
  }
  return gs;
}

export function getGopReference(frameIdx, gopSize = 32) {
  const gs = validateGopSize(gopSize);
  const localIdx = frameIdx % gs;
  if (localIdx === 0) return null;
  // v3.0 strictly causal Low-Delay P (LDP) dt=1 reference graph (<= 1 DPB slot)
  return localIdx - 1;
}

export function getGopReferencedIndices(gopSize = 32) {
  const gs = validateGopSize(gopSize);
  let cached = _GOP_REFERENCED_CACHE.get(gs);
  if (!cached) {
    cached = new Set();
    for (let idx = 1; idx < gs; idx++) {
      const r = getGopReference(idx, gs);
      if (r !== null) cached.add(r);
    }
    _GOP_REFERENCED_CACHE.set(gs, cached);
  }
  return cached;
}

export function isGopReferenceFrame(frameIdx, gopSize = 32) {
  const gs = validateGopSize(gopSize);
  return getGopReferencedIndices(gs).has(frameIdx % gs);
}

export function getGopLastNeededMap(gopSize = 32) {
  const gs = validateGopSize(gopSize);
  let cached = _GOP_LAST_NEEDED_CACHE.get(gs);
  if (!cached) {
    cached = new Map();
    for (let u = 1; u < gs; u++) {
      const r = getGopReference(u, gs);
      if (r !== null) {
        const prev = cached.get(r) ?? -1;
        if (u > prev) cached.set(r, u);
      }
    }
    _GOP_LAST_NEEDED_CACHE.set(gs, cached);
  }
  return cached;
}

export function computeGopHopDepth(frameIdx, gopSize = 32) {
  const gs = validateGopSize(gopSize);
  let hops = 0;
  let cur = frameIdx % gs;
  while (cur !== 0) {
    const ref = getGopReference(cur, gs);
    if (ref === null || ref >= cur) break;
    cur = ref;
    hops++;
  }
  return hops;
}

const CONTAINER_HDR_SIZE = 28;
const CONTAINER_IDX_SIZE = 16;

export function unpackRv1Container(uint8) {
  if (uint8.length >= 4 && uint8[0] === 0x52 && uint8[1] === 0x56 && uint8[2] === 0x31 && uint8[3] === 0x00) {
    const p = parseRv1Nal(uint8);
    return {
      isContainer: false,
      version: 1,
      containerFlags: 0,
      gopSize: 32,
      width: p.width,
      height: p.height,
      fpsNum: 30,
      fpsDen: 1,
      fps: 30.0,
      numFrames: 1,
      defaultQ: p.qLevel,
      bitDepth: 8,
      colorSpace: "bt709",
      is10BitHdr: false,
      isBt2020Pq: false,
      pqcDsaPk: null,
      metadata: {},
      frames: [
        {
          index: 0,
          offset: 0,
          length: uint8.length,
          gopId: p.gopId,
          frameIdx: p.frameIdx,
          refIdx: p.refIdx,
          frameType: p.frameType,
          flags: p.flags,
          qLevel: p.qLevel,
          stcPayloadLen: p.stcPayloadLen,
          detailStep: p.detailStep,
          nalBytes: uint8,
        },
      ],
    };
  }

  if (
    uint8.length < CONTAINER_HDR_SIZE ||
    uint8[0] !== 0x52 ||
    uint8[1] !== 0x56 ||
    uint8[2] !== 0x31 ||
    uint8[3] !== 0x56
  ) {
    throw new Error("Invalid RV1 container or NAL magic (expected 'RV1V' or 'RV1\\0')");
  }

  const dv = new DataView(uint8.buffer, uint8.byteOffset, uint8.byteLength);
  const version = dv.getUint8(4);
  const containerFlags = dv.getUint8(5);
  const gopSize = dv.getUint16(6, true);
  const width = dv.getUint16(8, true);
  const height = dv.getUint16(10, true);
  const fpsNum = dv.getUint16(12, true);
  const fpsDen = Math.max(1, dv.getUint16(14, true));
  const numFrames = dv.getUint32(16, true);
  const qU6 = dv.getUint8(20);
  const dsaLen = dv.getUint16(24, true);
  const metaLen = dv.getUint16(26, true);

  let pos = CONTAINER_HDR_SIZE;
  const pqcDsaPk = dsaLen > 0 ? uint8.slice(pos, pos + dsaLen) : null;
  pos += dsaLen;
  let metadata = {};
  if (metaLen > 0) {
    try {
      metadata = JSON.parse(new TextDecoder().decode(uint8.subarray(pos, pos + metaLen)));
    } catch (_e) {
      metadata = {};
    }
  }
  pos += metaLen;

  const frames = [];
  for (let i = 0; i < numFrames; i++) {
    const off = dv.getUint32(pos, true);
    const len = dv.getUint32(pos + 4, true);
    const gid = dv.getUint16(pos + 8, true);
    const fidx = dv.getUint16(pos + 10, true);
    pos += CONTAINER_IDX_SIZE;

    const nal = uint8.subarray(off, off + len);
    const ndv = new DataView(nal.buffer, nal.byteOffset, nal.byteLength);
    const fFlags = ndv.getUint8(4);
    const ftQ = ndv.getUint8(5);
    const refU16 = ndv.getUint16(10, true);
    const stcLen = ndv.getUint16(16, true);
    const dStep = ndv.getFloat32(18, true);
    frames.push({
      index: i,
      offset: off,
      length: len,
      gopId: gid,
      frameIdx: fidx,
      refIdx: refU16,
      frameType: ftQ & 0x03,
      flags: fFlags,
      qLevel: ((ftQ >> 2) & 0x3f) / 21.0,
      stcPayloadLen: stcLen,
      detailStep: dStep,
      nalBytes: nal,
    });
  }

  return {
    isContainer: true,
    version,
    containerFlags,
    gopSize,
    width,
    height,
    fpsNum,
    fpsDen,
    fps: fpsNum / fpsDen,
    numFrames,
    defaultQ: qU6 / 21.0,
    bitDepth: (containerFlags & CONTAINER_FLAG_10BIT_HDR) ? 10 : 8,
    colorSpace: (containerFlags & (CONTAINER_FLAG_10BIT_HDR | CONTAINER_FLAG_BT2020_PQ)) ? "bt2020" : "bt709",
    is10BitHdr: Boolean(containerFlags & CONTAINER_FLAG_10BIT_HDR),
    isBt2020Pq: Boolean(containerFlags & CONTAINER_FLAG_BT2020_PQ),
    pqcDsaPk,
    metadata,
    frames,
  };
}

export function parseRv1ContainerHeaderAndIndex(prefixUint8) {
  if (
    prefixUint8.length < CONTAINER_HDR_SIZE ||
    prefixUint8[0] !== 0x52 ||
    prefixUint8[1] !== 0x56 ||
    prefixUint8[2] !== 0x31 ||
    prefixUint8[3] !== 0x56
  ) {
    throw new Error("Invalid RV1V container header magic");
  }
  const dv = new DataView(prefixUint8.buffer, prefixUint8.byteOffset, prefixUint8.byteLength);
  const version = dv.getUint8(4);
  const containerFlags = dv.getUint8(5);
  const gopSize = dv.getUint16(6, true);
  const width = dv.getUint16(8, true);
  const height = dv.getUint16(10, true);
  const fpsNum = dv.getUint16(12, true);
  const fpsDen = Math.max(1, dv.getUint16(14, true));
  const numFrames = dv.getUint32(16, true);
  const qU6 = dv.getUint8(20);
  const dsaLen = dv.getUint16(24, true);
  const metaLen = dv.getUint16(26, true);
  const totalPrefixBytes = CONTAINER_HDR_SIZE + dsaLen + metaLen + numFrames * CONTAINER_IDX_SIZE;

  if (prefixUint8.length < totalPrefixBytes) {
    return {
      complete: false,
      totalPrefixBytes,
      version,
      containerFlags,
      gopSize,
      width,
      height,
      fpsNum,
      fpsDen,
      numFrames,
      dsaLen,
      metaLen,
    };
  }

  let pos = CONTAINER_HDR_SIZE;
  const pqcDsaPk = dsaLen > 0 ? prefixUint8.slice(pos, pos + dsaLen) : null;
  pos += dsaLen;
  let metadata = {};
  if (metaLen > 0) {
    try {
      metadata = JSON.parse(new TextDecoder().decode(prefixUint8.subarray(pos, pos + metaLen)));
    } catch (_e) {
      metadata = {};
    }
  }
  pos += metaLen;

  const entries = [];
  for (let i = 0; i < numFrames; i++) {
    const off = dv.getUint32(pos, true);
    const len = dv.getUint32(pos + 4, true);
    const gid = dv.getUint16(pos + 8, true);
    const fidx = dv.getUint16(pos + 10, true);
    const refU8 = dv.getUint8(pos + 12);
    const packedFtFlags = dv.getUint8(pos + 13);
    const qMilli = dv.getUint16(pos + 14, true);
    pos += CONTAINER_IDX_SIZE;
    entries.push({
      index: i,
      offset: off,
      length: len,
      gopId: gid,
      frameIdx: fidx,
      refIdx: refU8,
      frameType: packedFtFlags & 0x03,
      flags: (packedFtFlags >> 2) & 0x3f,
      qLevel: qMilli / 1000.0,
    });
  }

  return {
    complete: true,
    isContainer: true,
    totalPrefixBytes,
    version,
    containerFlags,
    gopSize,
    width,
    height,
    fpsNum,
    fpsDen,
    fps: fpsNum / fpsDen,
    numFrames,
    defaultQ: qU6 / 21.0,
    bitDepth: (containerFlags & CONTAINER_FLAG_10BIT_HDR) ? 10 : 8,
    colorSpace: (containerFlags & (CONTAINER_FLAG_10BIT_HDR | CONTAINER_FLAG_BT2020_PQ)) ? "bt2020" : "bt709",
    is10BitHdr: Boolean(containerFlags & CONTAINER_FLAG_10BIT_HDR),
    isBt2020Pq: Boolean(containerFlags & CONTAINER_FLAG_BT2020_PQ),
    pqcDsaPk,
    metadata,
    entries,
  };
}

export function packRv1ContainerFromParsed(info, nalList) {
  if (!info.isContainer && nalList.length === 1) {
    return nalList[0];
  }
  const dsaBytes = info.pqcDsaPk || new Uint8Array(0);
  const metaStr = info.metadata && Object.keys(info.metadata).length > 0 ? JSON.stringify(info.metadata) : "";
  const metaBytes = metaStr ? ASCII_ENC.encode(metaStr) : new Uint8Array(0);

  let cflags =
    (dsaBytes.length > 0 ? CONTAINER_FLAG_HAS_DSA_PUBKEY : 0) |
    ((info.containerFlags || 0) & (CONTAINER_FLAG_10BIT_HDR | CONTAINER_FLAG_BT2020_PQ));
  for (const nal of nalList) {
    const p = parseRv1Nal(nal);
    if (p.hasPqcHdr) cflags |= 1;
    if (p.hasStc && p.stcPayloadLen === 32) cflags |= 4;
  }

  const hdr = new Uint8Array(CONTAINER_HDR_SIZE);
  hdr[0] = 0x52; hdr[1] = 0x56; hdr[2] = 0x31; hdr[3] = 0x56; // "RV1V"
  const hdv = new DataView(hdr.buffer);
  hdv.setUint8(4, 1);
  hdv.setUint8(5, cflags);
  hdv.setUint16(6, info.gopSize, true);
  hdv.setUint16(8, info.width, true);
  hdv.setUint16(10, info.height, true);
  hdv.setUint16(12, info.fpsNum, true);
  hdv.setUint16(14, info.fpsDen, true);
  hdv.setUint32(16, nalList.length, true);
  hdv.setUint8(20, Math.min(63, Math.max(0, Math.round(info.defaultQ * 21.0))));
  hdv.setUint16(24, dsaBytes.length, true);
  hdv.setUint16(26, metaBytes.length, true);

  const idxTable = new Uint8Array(nalList.length * CONTAINER_IDX_SIZE);
  const idv = new DataView(idxTable.buffer);
  let curOff = CONTAINER_HDR_SIZE + dsaBytes.length + metaBytes.length + idxTable.length;
  for (let i = 0; i < nalList.length; i++) {
    const nal = nalList[i];
    const p = parseRv1Nal(nal);
    const pos = i * CONTAINER_IDX_SIZE;
    idv.setUint32(pos, curOff, true);
    idv.setUint32(pos + 4, nal.length, true);
    idv.setUint16(pos + 8, p.gopId, true);
    idv.setUint16(pos + 10, p.frameIdx, true);
    idv.setUint8(pos + 12, p.refIdx & 0xff);
    idv.setUint8(pos + 13, ((p.flags & 0x3f) << 2) | (p.frameType & 0x03));
    idv.setUint16(pos + 14, Math.round(p.qLevel * 1000.0), true);
    curOff += nal.length;
  }

  return concatBytes(hdr, dsaBytes, metaBytes, idxTable, ...nalList);
}

export function stripContainerDetailSfu(uint8, leafOnly = false) {
  const info = unpackRv1Container(uint8);
  if (!info.isContainer) {
    return stripDetailLayerSfu(uint8);
  }
  const outNals = info.frames.map((f) => {
    if (leafOnly && isGopReferenceFrame(f.frameIdx, info.gopSize)) {
      return f.nalBytes.slice();
    }
    return stripDetailLayerSfu(f.nalBytes);
  });
  return packRv1ContainerFromParsed(info, outNals);
}

// =====================================================================
// 3. PURE FIPS-202 SHAKE-256 FISHER-YATES HYPERPRIOR CIPHER & SIGN UNMASKING
// =====================================================================
export function decryptHyperpriorSymbols(zEnc, C, hw, key32, frameId) {
  const permBytes = hw > 1 ? (hw - 1) * 4 : 0;
  const signBytes = (hw + 7) >> 3;
  const msg = new Uint8Array(52);
  msg.set(key32.subarray(0, 32), 0);
  msg.set(ASCII_ENC.encode("|RV1_Z_FY_V16|"), 32);
  const mdv = new DataView(msg.buffer);
  mdv.setUint32(46, frameId >>> 0, true);

  const zOut = new Int32Array(C * hw);
  const perm = new Int32Array(hw);

  for (let c = 0; c < C; c++) {
    mdv.setUint16(50, c & 0xffff, true);
    const ks = shake256(msg, permBytes + signBytes);
    const kdv = new DataView(ks.buffer, ks.byteOffset, ks.byteLength);

    for (let i = 0; i < hw; i++) perm[i] = i;
    let off = 0;
    for (let i = hw - 1; i > 0; i--) {
      const r = BigInt(kdv.getUint32(off, true));
      off += 4;
      const j = Number((r * BigInt(i + 1)) >> 32n);
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }
    const base = c * hw;
    for (let k = 0; k < hw; k++) {
      const sg = (ks[permBytes + (k >> 3)] >> (k & 7)) & 1 ? -1 : 1;
      zOut[base + perm[k]] = zEnc[base + k] * sg;
    }
  }
  return zOut;
}

function applyStripeSignMask(data, offset, len, key32, nonceBig) {
  if (!key32 || len <= 0) return;
  const msg = new Uint8Array(54);
  msg.set(key32.subarray(0, 32), 0);
  msg.set(ASCII_ENC.encode("|RV1_SIGN_V16|"), 32);
  new DataView(msg.buffer).setBigUint64(46, nonceBig & MASK64, true);

  const nWords = (len + 63) >> 6;
  const ks = shake256(msg, nWords * 8);
  const kdv = new DataView(ks.buffer, ks.byteOffset, ks.byteLength);

  let i = 0;
  let wIdx = 0;
  for (; i + 64 <= len; i += 64, wIdx++) {
    const bits = kdv.getBigUint64(wIdx * 8, true);
    for (let b = 0; b < 64; b++) {
      const v = data[offset + i + b];
      if (v !== 0 && ((bits >> BigInt(b)) & 1n)) data[offset + i + b] = -v;
    }
  }
  if (i < len) {
    const bits = kdv.getBigUint64(wIdx * 8, true);
    for (let b = 0; i + b < len; b++) {
      const v = data[offset + i + b];
      if (v !== 0 && ((bits >> BigInt(b)) & 1n)) data[offset + i + b] = -v;
    }
  }
}

function tileSignMask64(key32, frameNonceBig, c, ty0, tx0) {
  const msg = new Uint8Array(66);
  msg.set(key32.subarray(0, 32), 0);
  msg.set(ASCII_ENC.encode("|RV1_TILE_V16|"), 32);
  const dv = new DataView(msg.buffer);
  dv.setBigUint64(46, frameNonceBig & MASK64, true);
  dv.setUint32(54, c >>> 0, true);
  dv.setUint32(58, ty0 >>> 0, true);
  dv.setUint32(62, tx0 >>> 0, true);
  const out8 = shake256(msg, 8);
  return new DataView(out8.buffer, out8.byteOffset, 8).getBigUint64(0, true);
}

// =====================================================================
// 4. 14-BIT 64-SCALE GAUSSIAN rANS & 8x8 ZERO-TILE 4-CONTEXT DETAIL rANS
// =====================================================================
const RANS_SCALE_BITS = 14;
const RANS_M = 1 << RANS_SCALE_BITS; // 16384
const RANS_L = 1 << 18; // 262144
const MAX_SYM_ABS = 127;
const ESC_SYM = 255;
const ALPHABET_SIZE = 256;
const NUM_SCALES = 64;
const SCALE_MIN = 0.11;
const SCALE_MAX = 40.0;

function erfExact(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  if (ax > 9.0) return sign;
  // Winitzki / Chebyshev rational erf approximation (< 3e-15 relative error)
  if (ax < 3.5) {
    const x2 = ax * ax;
    let term = ax;
    let sum = ax;
    for (let n = 1; n <= 65; n++) {
      term *= -x2 / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-16) break;
    }
    return sign * (2.0 / Math.sqrt(Math.PI)) * sum;
  }
  // Continued fraction erfc(ax) for ax >= 3.5
  let b = ax;
  let c = 1e30;
  let d = 1.0 / b;
  let h = d;
  for (let i = 1; i <= 60; i++) {
    const a = -0.5 * i;
    b = i & 1 ? 1.0 : ax;
    d = b + a * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = b + a / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1.0 / d;
    const del = c * d;
    h *= del;
    if (Math.abs(del - 1.0) < 1e-15) break;
  }
  const erfc = (Math.exp(-ax * ax) / Math.sqrt(Math.PI)) * h;
  return sign * (1.0 - erfc);
}

let G_TABLES = null;

function getGaussianTables() {
  if (G_TABLES) return G_TABLES;
  const logMin = Math.log(SCALE_MIN);
  const logMax = Math.log(SCALE_MAX);
  const invSqrt2 = 0.7071067811865475;

  const freq = new Array(NUM_SCALES);
  const cum = new Array(NUM_SCALES);
  const lut = new Array(NUM_SCALES);

  for (let s = 0; s < NUM_SCALES; s++) {
    const frac = s / (NUM_SCALES - 1);
    const sigma = Math.exp(logMin + frac * (logMax - logMin));
    const rad = Math.min(MAX_SYM_ABS, Math.max(1, Math.ceil(6.0 * sigma)));

    const probs = new Float64Array(ALPHABET_SIZE);
    let sumP = 0.0;
    let activeCount = 0;
    for (let v = -rad; v <= rad; v++) {
      const upper = ((v + 0.5) / sigma) * invSqrt2;
      const lower = ((v - 0.5) / sigma) * invSqrt2;
      let p = 0.5 * (erfExact(upper) - erfExact(lower));
      if (p < 1e-12) p = 1e-12;
      probs[v + MAX_SYM_ABS] = p;
      sumP += p;
      activeCount++;
    }
    const tail = Math.max(1.0 - sumP, 1e-7);
    probs[ESC_SYM] = tail;
    sumP += tail;
    activeCount++;

    const fs = new Uint16Array(ALPHABET_SIZE);
    const cs = new Uint16Array(ALPHABET_SIZE + 1);
    const ls = new Uint8Array(RANS_M);

    let total = 0;
    let maxIdx = MAX_SYM_ABS;
    for (let i = 0; i < ALPHABET_SIZE; i++) {
      if (probs[i] <= 0.0) {
        fs[i] = 0;
      } else {
        // Match C++ std::llround (half away from zero for positive values)
        const f = Math.floor((probs[i] / sumP) * (RANS_M - activeCount) + 0.5) + 1;
        fs[i] = f;
        total += f;
        if (fs[i] > fs[maxIdx]) maxIdx = i;
      }
    }
    while (total > RANS_M) {
      if (fs[maxIdx] > 1) {
        fs[maxIdx]--;
        total--;
      } else {
        for (let i = 0; i < ALPHABET_SIZE && total > RANS_M; i++) {
          if (fs[i] > 1) {
            fs[i]--;
            total--;
          }
        }
      }
    }
    while (total < RANS_M) {
      fs[maxIdx]++;
      total++;
    }

    let c = 0;
    for (let i = 0; i < ALPHABET_SIZE; i++) {
      cs[i] = c;
      for (let k = 0; k < fs[i]; k++) ls[c + k] = i;
      c += fs[i];
    }
    cs[ALPHABET_SIZE] = c;
    freq[s] = fs;
    cum[s] = cs;
    lut[s] = ls;
  }

  G_TABLES = { freq, cum, lut };
  return G_TABLES;
}

export function sigmaToScaleIdx(sigma) {
  if (sigma <= 0.11) return 0;
  if (sigma >= 40.0) return 63;
  const idx = Math.floor((Math.log(Math.fround(sigma)) + 2.207274913) * 10.6848905 + 0.5);
  return idx < 0 ? 0 : idx > 63 ? 63 : idx;
}

function ransDecodeGaussianSingle(inBuf, scaleIndices, scaleOff, count, outSymbols, outOff) {
  const tbl = getGaussianTables();
  if (inBuf.length < 8) throw new Error("rANS chunk < 8 bytes");
  const dv = new DataView(inBuf.buffer, inBuf.byteOffset, inBuf.byteLength);
  const escLen = dv.getUint32(0, true);
  if (8 + escLen > inBuf.length) throw new Error("Malformed rANS escape header");

  let escPos = 4;
  const escEnd = 4 + escLen;
  let ptr = escEnd;
  const bufEnd = inBuf.length;

  let state =
    ((inBuf[ptr] << 24) | (inBuf[ptr + 1] << 16) | (inBuf[ptr + 2] << 8) | inBuf[ptr + 3]) >>> 0;
  ptr += 4;

  for (let i = 0; i < count; i++) {
    let sIdx = scaleIndices[scaleOff + i];
    if (sIdx >= NUM_SCALES) sIdx = NUM_SCALES - 1;

    const cf = state & (RANS_M - 1);
    const sym = tbl.lut[sIdx][cf];
    const f = tbl.freq[sIdx][sym];
    const c = tbl.cum[sIdx][sym];
    state = (Math.imul(f, state >>> RANS_SCALE_BITS) + (cf - c)) >>> 0;

    while (state < RANS_L && ptr < bufEnd) {
      state = ((state << 8) | inBuf[ptr++]) >>> 0;
    }

    if (sym === ESC_SYM) {
      let u = 0;
      let shift = 0;
      while (escPos < escEnd) {
        const b = inBuf[escPos++];
        u = (u | ((b & 0x7f) << shift)) >>> 0;
        if ((b & 0x80) === 0) break;
        shift += 7;
      }
      const mag = ((u >>> 1) + 1) | 0;
      outSymbols[outOff + i] = u & 1 ? -mag : mag;
    } else {
      outSymbols[outOff + i] = sym - MAX_SYM_ABS;
    }
  }
}

export function ransDecodeGaussianIdxMt(inBuf, scaleIndices, count) {
  const numStripes = inBuf[0];
  if (numStripes < 1 || numStripes > 16 || inBuf.length < 1 + 4 * numStripes) {
    throw new Error("Invalid rANS multi-stripe header");
  }
  const dv = new DataView(inBuf.buffer, inBuf.byteOffset, inBuf.byteLength);
  const clens = new Uint32Array(numStripes);
  let pos = 1;
  for (let s = 0; s < numStripes; s++) {
    clens[s] = dv.getUint32(pos, true);
    pos += 4;
  }
  const baseSz = Math.floor(count / numStripes);
  const out = new Int32Array(count);
  for (let s = 0; s < numStripes; s++) {
    const start = s * baseSz;
    const end = s === numStripes - 1 ? count : start + baseSz;
    const chunk = inBuf.subarray(pos, pos + clens[s]);
    pos += clens[s];
    ransDecodeGaussianSingle(chunk, scaleIndices, start, end - start, out, start);
  }
  return out;
}

export function ransDecodeCheckerboardIdxMt(inBuf, sidxChw, C, H, W, parity, signKey, frameNonceBig, outChw, outChOffset = 0) {
  const halfW = W >> 1;
  const halfCount = C * H * halfW;
  const flatIdx = new Uint8Array(halfCount);

  for (let c = 0; c < C; c++) {
    const chPar = parity === 2 ? (c < C >> 1 ? 1 : 0) : parity & 1;
    const ipBase = c * H * W;
    const diBase = c * H * halfW;
    for (let y = 0; y < H; y++) {
      const xOff = (y & 1) ^ chPar;
      const irow = ipBase + y * W;
      const dirow = diBase + y * halfW;
      for (let j = 0; j < halfW; j++) {
        flatIdx[dirow + j] = sidxChw[irow + 2 * j + xOff];
      }
    }
  }

  const flatOut = ransDecodeGaussianIdxMt(inBuf, flatIdx, halfCount);

  for (let c = 0; c < C; c++) {
    const chPar = parity === 2 ? (c < C >> 1 ? 1 : 0) : parity & 1;
    const spOff = c * H * halfW;
    if (signKey) {
      const chNonce =
        (frameNonceBig ^
          ((BigInt(c) * 0x9e3779b97f4a7c15n) & MASK64) ^
          ((BigInt(chPar) * 0xbf58476d1ce4e5b9n) & MASK64)) &
        MASK64;
      applyStripeSignMask(flatOut, spOff, H * halfW, signKey, chNonce);
    }
    const dpBase = (outChOffset + c) * H * W;
    for (let y = 0; y < H; y++) {
      const xOff = (y & 1) ^ chPar;
      const srow = spOff + y * halfW;
      const drow = dpBase + y * W;
      for (let j = 0; j < halfW; j++) {
        outChw[drow + 2 * j + xOff] = flatOut[srow + j];
      }
    }
  }
}

function readSymNonzeroVarint(buf, posObj, end) {
  let u = 0;
  let shift = 0;
  while (posObj.p < end) {
    const b = buf[posObj.p++];
    u = (u | ((b & 0x7f) << shift)) >>> 0;
    if ((b & 0x80) === 0) break;
    shift += 7;
  }
  const mag = ((u >>> 1) + 1) | 0;
  return u & 1 ? -mag : mag;
}

function decodeEmpirical14BitStream(buf, posObj, end, isBinary) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (posObj.p + 4 > end) throw new Error("Truncated empirical 14-bit stream");
  const count = dv.getUint32(posObj.p, true);
  posObj.p += 4;
  const out = new Int32Array(count);
  if (count === 0) return out;

  const nzBins = dv.getUint16(posObj.p, true);
  posObj.p += 2;
  const freq = new Uint16Array(256);
  const cum = new Uint16Array(257);
  const lut = new Uint8Array(RANS_M);

  for (let b = 0; b < nzBins; b++) {
    const s = buf[posObj.p++];
    const f = dv.getUint16(posObj.p, true);
    posObj.p += 2;
    freq[s] = f;
  }
  let c = 0;
  for (let s = 0; s < 256; s++) {
    cum[s] = c;
    for (let k = 0; k < freq[s]; k++) {
      if (c + k < RANS_M) lut[c + k] = s;
    }
    c += freq[s];
  }
  if (c !== RANS_M) throw new Error("Empirical 14-bit rANS CDF total != 16384");

  const escLen = dv.getUint32(posObj.p, true);
  posObj.p += 4;
  const escObj = { p: posObj.p };
  const escEnd = posObj.p + escLen;
  posObj.p += escLen;

  let state =
    ((buf[posObj.p] << 24) |
      (buf[posObj.p + 1] << 16) |
      (buf[posObj.p + 2] << 8) |
      buf[posObj.p + 3]) >>>
    0;
  posObj.p += 4;
  const rlen = dv.getUint32(posObj.p, true);
  posObj.p += 4;
  let rp = posObj.p;
  const rend = posObj.p + rlen;
  posObj.p += rlen;

  for (let i = 0; i < count; i++) {
    const cf = state & (RANS_M - 1);
    const sym = lut[cf];
    const f = freq[sym];
    const cs = cum[sym];
    state = (Math.imul(f, state >>> RANS_SCALE_BITS) + (cf - cs)) >>> 0;
    while (state < RANS_L && rp < rend) {
      state = ((state << 8) | buf[rp++]) >>> 0;
    }
    if (isBinary) {
      out[i] = sym !== 0 ? 1 : 0;
    } else if (sym < 254) {
      out[i] = sym - 127;
    } else {
      out[i] = escObj.p < escEnd ? readSymNonzeroVarint(buf, escObj, escEnd) : 1;
    }
  }
  return out;
}

export function ransDecodeDetail2dMt(inBuf, C, H, W, signKey, frameNonceBig) {
  if (inBuf.length < 7 || inBuf[0] !== 0xd2) {
    throw new Error("Expected v1.4 0xD2 2D-context detail rANS stream");
  }
  const wireC = inBuf[1];
  const numStripes = inBuf[2];
  if (wireC !== C) throw new Error(`Detail channel mismatch: wire=${wireC} vs expected=${C}`);

  const dv = new DataView(inBuf.buffer, inBuf.byteOffset, inBuf.byteLength);
  const clens = new Uint32Array(numStripes);
  let pos = 3;
  for (let s = 0; s < numStripes; s++) {
    clens[s] = dv.getUint32(pos, true);
    pos += 4;
  }

  const th = H >> 3;
  const tw = W >> 3;
  const totalTrows = C * th;
  const plane = H * W;
  const out = new Int32Array(C * plane);

  for (let s = 0; s < numStripes; s++) {
    const tr0 = Math.floor((totalTrows * s) / numStripes);
    const tr1 = Math.floor((totalTrows * (s + 1)) / numStripes);
    const sEnd = pos + clens[s];
    const posObj = { p: pos };
    pos = sEnd;

    const tflags = decodeEmpirical14BitStream(inBuf, posObj, sEnd, true);
    const buckets = [
      decodeEmpirical14BitStream(inBuf, posObj, sEnd, false),
      decodeEmpirical14BitStream(inBuf, posObj, sEnd, false),
      decodeEmpirical14BitStream(inBuf, posObj, sEnd, false),
      decodeEmpirical14BitStream(inBuf, posObj, sEnd, false),
    ];
    const bpos = [0, 0, 0, 0];

    for (let tr = tr0; tr < tr1; tr++) {
      const c = Math.floor(tr / th);
      const ty0 = (tr % th) * 8;
      const bandTrFirst = Math.max(tr0, c * th);
      const bandYMin = (bandTrFirst - c * th) * 8;
      const bandOff = c * plane;
      const wl = c % 3 === 0 ? 2 : 1;
      const wt = c % 3 === 1 ? 2 : 1;

      for (let tx = 0; tx < tw; tx++) {
        const tx0 = tx * 8;
        const tidx = (tr - tr0) * tw + tx;
        if (tflags[tidx] === 0) continue;
        const tmask = signKey ? tileSignMask64(signKey, frameNonceBig, c, ty0, tx0) : 0n;
        for (let dy = 0; dy < 8; dy++) {
          const y = ty0 + dy;
          for (let dx = 0; dx < 8; dx++) {
            const x = tx0 + dx;
            const l = x > 0 ? Math.abs(out[bandOff + y * W + (x - 1)]) : 0;
            const t = y > bandYMin ? Math.abs(out[bandOff + (y - 1) * W + x]) : 0;
            const tl = x > 0 && y > bandYMin ? Math.abs(out[bandOff + (y - 1) * W + (x - 1)]) : 0;
            const e = wl * l + wt * t + tl;
            const ctx = e === 0 ? 0 : e <= 2 ? 1 : e <= 5 ? 2 : 3;
            let v = buckets[ctx][bpos[ctx]++];
            if (v !== 0 && ((tmask >> BigInt(dy * 8 + dx)) & 1n)) v = -v;
            out[bandOff + y * W + x] = v;
          }
        }
      }
    }
  }
  return out;
}

// =====================================================================
// 5. WET-PAPER SYNDROME-TRELLIS CODE (h=7) BLIND SYNDROME EXTRACTOR
// =====================================================================
const STC_H_HAT_H7 = {
  2: [71, 109],
  3: [95, 101, 121],
  4: [81, 95, 107, 121],
  5: [75, 95, 97, 105, 117],
  6: [73, 83, 95, 103, 109, 123],
  7: [69, 77, 93, 107, 111, 115, 121],
  8: [69, 79, 81, 89, 93, 99, 107, 119],
  9: [69, 79, 81, 89, 93, 99, 107, 119, 125],
  10: [69, 75, 77, 83, 91, 95, 101, 109, 115, 123],
};

function gcdBig(a, b) {
  while (b !== 0n) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a;
}

export function extractWetPaperStcSubbands(qDetailChw, halfH, halfW, kSteg, payloadByteLen) {
  const plane = halfH * halfW;
  const totalN = 2 * plane; // qLH1_Y + qHL1_Y
  const M = (payloadByteLen + 2) * 8;
  let w = Math.min(10, Math.max(2, Math.floor(totalN / M)));
  while (w > 2 && !STC_H_HAT_H7[w]) w--;
  const cols = STC_H_HAT_H7[w];
  const useN = M * w;

  const d16 = shake256(concatBytes(kSteg, ASCII_ENC.encode("|RV1_STC_COPRIME|")), 16);
  const sdv = new DataView(d16.buffer, d16.byteOffset, 16);
  const r0 = sdv.getBigUint64(0, true);
  const r1 = sdv.getBigUint64(8, true);
  const modN = BigInt(totalN);
  const start = r0 % modN;
  let stride = (r1 % modN) | 1n;
  while (gcdBig(stride, modN) !== 1n) {
    stride = (stride + 1n) % modN;
    if (stride === 0n) stride = 1n;
  }

  let pos = start;
  let state = 0;
  const outBytes = new Uint8Array(payloadByteLen + 2);
  let bitIdx = 0;

  for (let block = 0; block < M; block++) {
    for (let j = 0; j < w; j++) {
      const idx = Number(pos);
      const v = qDetailChw[idx];
      if ((Math.abs(v) & 1) !== 0) state ^= cols[j];
      pos += stride;
      if (pos >= modN) pos -= modN;
    }
    const msgBit = state & 1;
    state >>>= 1;
    if (msgBit) outBytes[bitIdx >> 3] |= 1 << (bitIdx & 7);
    bitIdx++;
  }
  const hdrLen = outBytes[0] | (outBytes[1] << 8);
  return outBytes.slice(2, 2 + Math.min(hdrLen, payloadByteLen));
}

// =====================================================================
// 6. FP16 CLIENT WEIGHT LOADER & COMPACT TYPEDARRAY TENSOR OPS (H/64 & H/16)
// =====================================================================
export function float16BytesToFloat32(arrayBuffer, byteOffset, numElements) {
  const u16 = new Uint16Array(arrayBuffer, byteOffset, numElements);
  const f32 = new Float32Array(numElements);
  for (let i = 0; i < numElements; i++) {
    const h = u16[i];
    const sign = (h & 0x8000) ? -1.0 : 1.0;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      f32[i] = frac === 0 ? 0.0 : sign * Math.pow(2, -14) * (frac / 1024.0);
    } else if (exp === 31) {
      f32[i] = frac === 0 ? sign * Infinity : NaN;
    } else {
      f32[i] = sign * Math.pow(2, exp - 15) * (1.0 + frac / 1024.0);
    }
  }
  return f32;
}

export function loadClientWeights(binBuffer, manifest) {
  const weights = {};
  for (const t of manifest.tensors) {
    const numEl = t.shape.reduce((a, b) => a * b, 1);
    const data =
      t.dtype === "float16"
        ? float16BytesToFloat32(binBuffer, t.byteOffset, numEl)
        : new Float32Array(binBuffer.slice(t.byteOffset, t.byteOffset + t.byteLength));
    weights[t.name] = { shape: t.shape, data };
  }
  return weights;
}

function geluScalar(x) {
  return 0.5 * x * (1.0 + erfExact(x * 0.7071067811865475));
}

function conv1x1(x, inCh, outCh, H, W, weight, bias, actMode = 0) {
  const hw = H * W;
  const out = new Float32Array(outCh * hw);
  for (let oc = 0; oc < outCh; oc++) {
    const bVal = bias ? bias[oc] : 0.0;
    const outOff = oc * hw;
    const wRow = oc * inCh;
    out.fill(bVal, outOff, outOff + hw);
    for (let ic = 0; ic < inCh; ic++) {
      const w = weight[wRow + ic];
      if (w === 0.0) continue;
      const inOff = ic * hw;
      for (let p = 0; p < hw; p++) {
        out[outOff + p] += x[inOff + p] * w;
      }
    }
    if (actMode === 1) {
      for (let p = 0; p < hw; p++) out[outOff + p] = geluScalar(out[outOff + p]);
    } else if (actMode === 2) {
      for (let p = 0; p < hw; p++) {
        const v = out[outOff + p];
        out[outOff + p] = v >= 0.0 ? v : 0.2 * v;
      }
    }
  }
  return out;
}

function conv3x3Dense(x, inCh, outCh, H, W, weight, bias) {
  const hw = H * W;
  const out = new Float32Array(outCh * hw);
  for (let oc = 0; oc < outCh; oc++) {
    const bVal = bias ? bias[oc] : 0.0;
    const outOff = oc * hw;
    out.fill(bVal, outOff, outOff + hw);
    for (let ic = 0; ic < inCh; ic++) {
      const wBase = (oc * inCh + ic) * 9;
      const w0 = weight[wBase], w1 = weight[wBase + 1], w2 = weight[wBase + 2];
      const w3 = weight[wBase + 3], w4 = weight[wBase + 4], w5 = weight[wBase + 5];
      const w6 = weight[wBase + 6], w7 = weight[wBase + 7], w8 = weight[wBase + 8];
      const inOff = ic * hw;

      // Fast branchless interior [1..H-2] x [1..W-2]
      for (let y = 1; y < H - 1; y++) {
        const rPrev = inOff + (y - 1) * W;
        const rCur = inOff + y * W;
        const rNext = inOff + (y + 1) * W;
        const dRow = outOff + y * W;
        for (let xPos = 1; xPos < W - 1; xPos++) {
          out[dRow + xPos] +=
            x[rPrev + xPos - 1] * w0 + x[rPrev + xPos] * w1 + x[rPrev + xPos + 1] * w2 +
            x[rCur + xPos - 1] * w3 + x[rCur + xPos] * w4 + x[rCur + xPos + 1] * w5 +
            x[rNext + xPos - 1] * w6 + x[rNext + xPos] * w7 + x[rNext + xPos + 1] * w8;
        }
      }

      // Border rows and columns
      for (let y = 0; y < H; y++) {
        const yMin = y > 0 ? -1 : 0;
        const yMax = y + 1 < H ? 1 : 0;
        const isBorderRow = y === 0 || y === H - 1;
        for (let xPos = 0; xPos < W; xPos++) {
          if (!isBorderRow && xPos > 0 && xPos < W - 1) continue;
          const xMin = xPos > 0 ? -1 : 0;
          const xMax = xPos + 1 < W ? 1 : 0;
          let acc = 0.0;
          for (let ky = yMin; ky <= yMax; ky++) {
            const rOff = inOff + (y + ky) * W;
            const kwOff = wBase + (ky + 1) * 3 + 1;
            for (let kx = xMin; kx <= xMax; kx++) {
              acc += x[rOff + (xPos + kx)] * weight[kwOff + kx];
            }
          }
          out[outOff + y * W + xPos] += acc;
        }
      }
    }
  }
  return out;
}

function depthwiseConv(x, ch, H, W, kSize, weight, applyGelu = false) {
  const pad = kSize >> 1;
  const hw = H * W;
  const kk = kSize * kSize;
  const out = new Float32Array(ch * hw);
  for (let c = 0; c < ch; c++) {
    const cOff = c * hw;
    const wOff = c * kk;
    for (let y = 0; y < H; y++) {
      for (let xPos = 0; xPos < W; xPos++) {
        let acc = 0.0;
        for (let ky = -pad; ky <= pad; ky++) {
          const sy = y + ky;
          if (sy < 0 || sy >= H) continue;
          const rOff = cOff + sy * W;
          const kwRow = wOff + (ky + pad) * kSize + pad;
          for (let kx = -pad; kx <= pad; kx++) {
            const sx = xPos + kx;
            if (sx >= 0 && sx < W) acc += x[rOff + sx] * weight[kwRow + kx];
          }
        }
        out[cOff + y * W + xPos] = applyGelu ? geluScalar(acc) : acc;
      }
    }
  }
  return out;
}

function pixelShuffle2x(x, outCh, inH, inW) {
  const outH = inH * 2;
  const outW = inW * 2;
  const inHw = inH * inW;
  const outHw = outH * outW;
  const out = new Float32Array(outCh * outHw);
  for (let oc = 0; oc < outCh; oc++) {
    const dstBase = oc * outHw;
    for (let oy = 0; oy < outH; oy++) {
      const iy = oy >> 1;
      const subY = oy & 1;
      for (let ox = 0; ox < outW; ox++) {
        const ix = ox >> 1;
        const subX = ox & 1;
        const ic = oc * 4 + subY * 2 + subX;
        out[dstBase + oy * outW + ox] = x[ic * inHw + iy * inW + ix];
      }
    }
  }
  return out;
}

function leakyReluInplace(x, slope = 0.2) {
  for (let i = 0; i < x.length; i++) {
    if (x[i] < 0.0) x[i] *= slope;
  }
  return x;
}

function splitMuAndSigma(raw, halfCh, hw) {
  const mu = raw.subarray(0, halfCh * hw);
  const logS = raw.subarray(halfCh * hw, 2 * halfCh * hw);
  const sidx = new Uint8Array(halfCh * hw);
  const cAdd = Math.fround(2.207274913);
  const cMul = Math.fround(10.6848905);
  const cMin = Math.fround(-2.2);
  const cMax = Math.fround(3.6);
  for (let i = 0; i < sidx.length; i++) {
    const ls = Math.min(cMax, Math.max(cMin, Math.fround(logS[i])));
    const scaled = Math.fround(Math.fround(ls + cAdd) * cMul);
    const idx = Math.floor(Math.fround(scaled + 0.5));
    sidx[i] = idx < 0 ? 0 : idx > 63 ? 63 : idx;
  }
  return { mu, sidx };
}

export function interpLogGainDec(bankTensor, qLevel, channels) {
  const q = Math.max(0.0, Math.min(3.0, qLevel));
  const i0 = Math.min(Math.floor(q), 2);
  const i1 = i0 + 1;
  const w = q - i0;
  const out = new Float32Array(channels);
  const d = bankTensor.data;
  for (let c = 0; c < channels; c++) {
    const lg = (1.0 - w) * d[i0 * channels + c] + w * d[i1 * channels + c];
    out[c] = Math.exp(Math.min(2.5, Math.max(-2.5, lg)));
  }
  return out;
}

// =====================================================================
// 7. PHASE-COHERENT MOTION DECODER, FULL CLIENT ENTROPY & MERKLE STC
// =====================================================================
function bilinearUpsampleAlignCorners(src, C, inH, inW, outH, outW, scale = 1.0) {
  const inHw = inH * inW;
  const outHw = outH * outW;
  const out = new Float32Array(C * outHw);
  const rY = outH > 1 ? (inH - 1) / (outH - 1) : 0.0;
  const rX = outW > 1 ? (inW - 1) / (outW - 1) : 0.0;

  for (let oy = 0; oy < outH; oy++) {
    const sy = oy * rY;
    const y0 = Math.floor(sy);
    const y1 = Math.min(inH - 1, y0 + 1);
    const wy = sy - y0;
    const iwy = 1.0 - wy;
    for (let ox = 0; ox < outW; ox++) {
      const sx = ox * rX;
      const x0 = Math.floor(sx);
      const x1 = Math.min(inW - 1, x0 + 1);
      const wx = sx - x0;
      const iwx = 1.0 - wx;
      const w00 = iwx * iwy;
      const w01 = wx * iwy;
      const w10 = iwx * wy;
      const w11 = wx * wy;
      const oIdx = oy * outW + ox;
      const i00 = y0 * inW + x0;
      const i01 = y0 * inW + x1;
      const i10 = y1 * inW + x0;
      const i11 = y1 * inW + x1;
      for (let c = 0; c < C; c++) {
        const cIn = c * inHw;
        out[c * outHw + oIdx] =
          (src[cIn + i00] * w00 + src[cIn + i01] * w01 + src[cIn + i10] * w10 + src[cIn + i11] * w11) * scale;
      }
    }
  }
  return out;
}

function warpLatentBorder(refChw, C, H, W, flow2) {
  const hw = H * W;
  const out = new Float32Array(C * hw);
  const maxX = W - 1;
  const maxY = H - 1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const gx = Math.min(maxX, Math.max(0.0, x + flow2[p]));
      const gy = Math.min(maxY, Math.max(0.0, y + flow2[hw + p]));
      const x0 = Math.floor(gx);
      const y0 = Math.floor(gy);
      const x1 = Math.min(maxX, x0 + 1);
      const y1 = Math.min(maxY, y0 + 1);
      const wx = gx - x0;
      const wy = gy - y0;
      const iwx = 1.0 - wx;
      const iwy = 1.0 - wy;
      const w00 = iwx * iwy;
      const w01 = wx * iwy;
      const w10 = iwx * wy;
      const w11 = wx * wy;
      const i00 = y0 * W + x0;
      const i01 = y0 * W + x1;
      const i10 = y1 * W + x0;
      const i11 = y1 * W + x1;
      for (let c = 0; c < C; c++) {
        const cOff = c * hw;
        out[cOff + p] =
          refChw[cOff + i00] * w00 + refChw[cOff + i01] * w01 + refChw[cOff + i10] * w10 + refChw[cOff + i11] * w11;
      }
    }
  }
  return out;
}

function forwardDwt53Stride2Replicate(ll1Warped, H2, W2) {
  // Exact match to F.conv2d(F.pad(ll1_warped, (2,2,2,2), "replicate"), dwt53_weight, stride=2)
  // Band order: [LL2 (3), LH2 (3), HL2 (3), HH2 (3)] = [low_y*low_x, high_y*low_x, low_y*high_x, high_y*high_x]
  const H4 = H2 >> 1;
  const W4 = W2 >> 1;
  const hw2 = H2 * W2;
  const hw4 = H4 * W4;
  const low = [-0.125, 0.25, 0.75, 0.25, -0.125];
  const high = [0.0, 0.0, -0.5, 1.0, -0.5];

  const hLow = new Float32Array(3 * H2 * W4);
  const hHigh = new Float32Array(3 * H2 * W4);
  const clampIdx = (v, lim) => (v < 0 ? 0 : v >= lim ? lim - 1 : v);

  for (let c = 0; c < 3; c++) {
    const srcOff = c * hw2;
    const dstOff = c * H2 * W4;
    for (let y = 0; y < H2; y++) {
      const rIn = srcOff + y * W2;
      const rOut = dstOff + y * W4;
      for (let x4 = 0; x4 < W4; x4++) {
        let sL = 0.0;
        let sH = 0.0;
        const baseX = 2 * x4 - 2;
        for (let k = 0; k < 5; k++) {
          const val = ll1Warped[rIn + clampIdx(baseX + k, W2)];
          sL += val * low[k];
          sH += val * high[k];
        }
        hLow[rOut + x4] = sL;
        hHigh[rOut + x4] = sH;
      }
    }
  }

  const out = new Float32Array(12 * hw4);
  for (let c = 0; c < 3; c++) {
    const inOff = c * H2 * W4;
    const offLL = (0 + c) * hw4;
    const offLH = (3 + c) * hw4;
    const offHL = (6 + c) * hw4;
    const offHH = (9 + c) * hw4;
    for (let y4 = 0; y4 < H4; y4++) {
      const baseY = 2 * y4 - 2;
      const rDst = y4 * W4;
      for (let x4 = 0; x4 < W4; x4++) {
        let ll = 0.0, lh = 0.0, hl = 0.0, hh = 0.0;
        for (let k = 0; k < 5; k++) {
          const sy = clampIdx(baseY + k, H2);
          const vL = hLow[inOff + sy * W4 + x4];
          const vH = hHigh[inOff + sy * W4 + x4];
          ll += vL * low[k];
          lh += vL * high[k];
          hl += vH * low[k];
          hh += vH * high[k];
        }
        out[offLL + rDst + x4] = ll;
        out[offLH + rDst + x4] = lh;
        out[offHL + rDst + x4] = hl;
        out[offHH + rDst + x4] = hh;
      }
    }
  }
  return out;
}

export function predictDetailFromYcbcrRefJs(ycbcrRef, flowHalf, padH, padW) {
  // Exact match to C++ rv1_predict_detail_from_ycbcr_ref_mt for detail_channels=3 (luma Y plane)
  const h2 = padH >> 1;
  const w2 = padW >> 1;
  const hw2 = h2 * w2;
  const maxX = padW - 1;
  const maxY = padH - 1;
  const fxHalf = flowHalf.subarray(0, hw2);
  const fyHalf = flowHalf.subarray(hw2, 2 * hw2);

  const warpedY = new Float32Array(padH * padW);
  for (let yf = 0; yf < padH; yf++) {
    const yh = Math.min(yf >> 1, h2 - 1);
    const fRow = yh * w2;
    const dstRow = yf * padW;
    for (let xh = 0; xh < w2; xh++) {
      const dfx = 2.0 * fxHalf[fRow + xh];
      const gy = Math.min(maxY, Math.max(0.0, yf + 2.0 * fyHalf[fRow + xh]));
      const y0 = Math.floor(gy);
      const y1 = Math.min(maxY, y0 + 1);
      const wy = gy - y0;
      const iwy = 1.0 - wy;
      const r0 = y0 * padW;
      const r1 = y1 * padW;

      for (let sub = 0; sub < 2; sub++) {
        const xf = 2 * xh + sub;
        const gx = Math.min(maxX, Math.max(0.0, xf + dfx));
        const x0 = Math.floor(gx);
        const x1 = Math.min(maxX, x0 + 1);
        const wx = gx - x0;
        const iwx = 1.0 - wx;
        warpedY[dstRow + xf] =
          ycbcrRef[r0 + x0] * (iwx * iwy) +
          ycbcrRef[r0 + x1] * (wx * iwy) +
          ycbcrRef[r1 + x0] * (iwx * wy) +
          ycbcrRef[r1 + x1] * (wx * wy);
      }
    }
  }

  // Forward 1-level LeGall 5/3 lifting DWT on warpedY -> [LH1_Y, HL1_Y, HH1_Y]
  const sW = new Float32Array(padH * w2);
  const dW = new Float32Array(padH * w2);
  for (let y = 0; y < padH; y++) {
    const rIn = y * padW;
    const rOut = y * w2;
    for (let x = 0; x < w2; x++) {
      const evenCur = warpedY[rIn + 2 * x];
      const oddCur = warpedY[rIn + 2 * x + 1];
      const evenNext = x + 1 < w2 ? warpedY[rIn + 2 * (x + 1)] : evenCur;
      dW[rOut + x] = oddCur - 0.5 * (evenCur + evenNext);
    }
    for (let x = 0; x < w2; x++) {
      const evenCur = warpedY[rIn + 2 * x];
      const dCur = dW[rOut + x];
      const dPrev = x > 0 ? dW[rOut + x - 1] : dCur;
      sW[rOut + x] = evenCur + 0.25 * (dCur + dPrev);
    }
  }

  const out3 = new Float32Array(3 * hw2);
  const lh1 = out3.subarray(0, hw2);
  const hl1 = out3.subarray(hw2, 2 * hw2);
  const hh1 = out3.subarray(2 * hw2, 3 * hw2);

  for (let y = 0; y < h2; y++) {
    const rEv = 2 * y * w2;
    const rOd = (2 * y + 1) * w2;
    const rNextEv = (y + 1 < h2 ? 2 * (y + 1) : 2 * y) * w2;
    const dst = y * w2;
    for (let x = 0; x < w2; x++) {
      lh1[dst + x] = sW[rOd + x] - 0.5 * (sW[rEv + x] + sW[rNextEv + x]);
      hh1[dst + x] = dW[rOd + x] - 0.5 * (dW[rEv + x] + dW[rNextEv + x]);
    }
  }
  for (let y = 0; y < h2; y++) {
    const rEv = 2 * y * w2;
    const dst = y * w2;
    const prevRow = (y > 0 ? y - 1 : 0) * w2;
    for (let x = 0; x < w2; x++) {
      hl1[dst + x] = dW[rEv + x] + 0.25 * (hh1[dst + x] + hh1[prevRow + x]);
    }
  }
  return out3;
}

export function quantizeContinuousLumaDetailJs(detail3, step, qWireOrNull = null) {
  const hw2 = detail3.length / 3;
  const out = new Int32Array(detail3.length);
  const scales = [step, step, step * 1.35];
  if (qWireOrNull) {
    // Exact match to C++ rv1_inv_dwt_2level_v13_mt in-place DPB update: q + trunc((pred/step) +- 0.5)
    for (let c = 0; c < 3; c++) {
      const inv = 1.0 / scales[c];
      const off = c * hw2;
      for (let i = 0; i < hw2; i++) {
        const pOnly = detail3[off + i] - qWireOrNull[off + i] * scales[c];
        const v = pOnly * inv;
        out[off + i] = qWireOrNull[off + i] + Math.trunc(v + (v >= 0.0 ? 0.5 : -0.5));
      }
    }
    return out;
  }
  for (let c = 0; c < 3; c++) {
    const inv = 1.0 / scales[c];
    const off = c * hw2;
    for (let i = 0; i < hw2; i++) {
      const w = detail3[off + i] * inv;
      out[off + i] = Math.trunc(w + (w >= 0.0 ? 0.5 : -0.5));
    }
  }
  return out;
}

function conv3x3DenseStride2Gelu(x, inCh, outCh, inH, inW, weight, bias) {
  const outH = inH >> 1;
  const outW = inW >> 1;
  const inHw = inH * inW;
  const outHw = outH * outW;
  const out = new Float32Array(outCh * outHw);
  for (let oc = 0; oc < outCh; oc++) {
    const bVal = bias ? bias[oc] : 0.0;
    const outOff = oc * outHw;
    out.fill(bVal, outOff, outOff + outHw);
    for (let ic = 0; ic < inCh; ic++) {
      const inOff = ic * inHw;
      const wBase = (oc * inCh + ic) * 9;
      for (let oy = 0; oy < outH; oy++) {
        const by = oy * 2;
        const dstRow = outOff + oy * outW;
        for (let ox = 0; ox < outW; ox++) {
          const bx = ox * 2;
          let acc = 0.0;
          for (let ky = -1; ky <= 1; ky++) {
            const sy = by + ky;
            if (sy < 0 || sy >= inH) continue;
            const rIn = inOff + sy * inW;
            const kwRow = wBase + (ky + 1) * 3 + 1;
            for (let kx = -1; kx <= 1; kx++) {
              const sx = bx + kx;
              if (sx >= 0 && sx < inW) acc += x[rIn + sx] * weight[kwRow + kx];
            }
          }
          out[dstRow + ox] += acc;
        }
      }
    }
    for (let p = 0; p < outHw; p++) out[outOff + p] = geluScalar(out[outOff + p]);
  }
  return out;
}

function downsampleFlow4xTcm(flowHalf, h2, w2) {
  const h8 = h2 >> 2;
  const w8 = w2 >> 2;
  const hw2 = h2 * w2;
  const hw8 = h8 * w8;
  const out = new Float32Array(2 * hw8);
  for (let c = 0; c < 2; c++) {
    const cIn = c * hw2;
    const cOut = c * hw8;
    for (let oy = 0; oy < h8; oy++) {
      const by = oy * 4;
      for (let ox = 0; ox < w8; ox++) {
        const bx = ox * 4;
        let acc = 0.0;
        for (let dy = 0; dy < 4; dy++) {
          const r = cIn + (by + dy) * w2 + bx;
          acc += flowHalf[r] + flowHalf[r + 1] + flowHalf[r + 2] + flowHalf[r + 3];
        }
        out[cOut + oy * w8 + ox] = acc * (1.0 / 64.0);
      }
    }
  }
  return out;
}

export function decodeMotionLatentVHat(segMotion, qLevel, vH, vW, clientWeights, wasm = null) {
  const motionCh = 32;
  const vHw = vH * vW;
  const vLogScale = clientWeights["motion.v_log_scale"].data;
  const vSidx = new Uint8Array(motionCh * vHw);
  for (let c = 0; c < motionCh; c++) {
    const idx = sigmaToScaleIdx(Math.exp(Math.min(3.6, Math.max(-2.2, vLogScale[c]))));
    vSidx.fill(idx, c * vHw, (c + 1) * vHw);
  }
  const gvDec = interpLogGainDec(clientWeights["log_gain_v_dec"], qLevel, motionCh);
  const vHat = new Float32Array(motionCh * vHw);
  if (clientWeights["motion.v_ctx_head.0.weight"]) {
    const dv = new DataView(segMotion.buffer, segMotion.byteOffset, segMotion.byteLength);
    const lenVe = dv.getUint32(0, true);
    const veBytes = segMotion.subarray(4, 4 + lenVe);
    const voBytes = segMotion.subarray(4 + lenVe);
    const vBuf = wasm ? new Float32Array(motionCh * vHw) : new Int32Array(motionCh * vHw);
    if (wasm) {
      wasm.ransDecodeCheckerboardFloat32(veBytes, vSidx, motionCh, vH, vW, 0, null, 0n, vBuf, 0);
    } else {
      ransDecodeCheckerboardIdxMt(veBytes, vSidx, motionCh, vH, vW, 0, null, 0n, vBuf, 0);
    }
    const vEven = new Float32Array(motionCh * vHw);
    for (let c = 0; c < motionCh; c++) {
      const b = c * vHw;
      for (let y = 0; y < vH; y++) for (let x = 0; x < vW; x++) if (((y + x) & 1) === 0) vEven[b + y * vW + x] = vBuf[b + y * vW + x];
    }
    const dw = depthwiseConv(vEven, motionCh, vH, vW, 5, clientWeights["motion.v_ctx_head.0.weight"].data, false);
    const h1 = conv1x1(dw, motionCh, 64, vH, vW, clientWeights["motion.v_ctx_head.1.weight"].data, clientWeights["motion.v_ctx_head.1.bias"].data, 1);
    const raw = conv1x1(h1, 64, motionCh * 2, vH, vW, clientWeights["motion.v_ctx_head.3.weight"].data, clientWeights["motion.v_ctx_head.3.bias"].data, 0);
    const sidxO = new Uint8Array(motionCh * vHw);
    for (let c = 0; c < motionCh; c++) {
      const ls0 = vLogScale[c];
      const b = c * vHw;
      const dlsB = (motionCh + c) * vHw;
      for (let i = 0; i < vHw; i++) {
        const ls = Math.min(3.6, Math.max(-2.2, ls0 + raw[dlsB + i]));
        sidxO[b + i] = sigmaToScaleIdx(Math.exp(ls));
      }
    }
    if (wasm) {
      wasm.ransDecodeCheckerboardFloat32(voBytes, sidxO, motionCh, vH, vW, 1, null, 0n, vBuf, 0);
    } else {
      ransDecodeCheckerboardIdxMt(voBytes, sidxO, motionCh, vH, vW, 1, null, 0n, vBuf, 0);
    }
    for (let c = 0; c < motionCh; c++) {
      const gv = gvDec[c];
      const b = c * vHw;
      for (let y = 0; y < vH; y++) for (let x = 0; x < vW; x++) {
        const p = y * vW + x;
        const val = ((y + x) & 1) === 0 ? vEven[b + p] : vBuf[b + p] + raw[b + p];
        vHat[b + p] = val * gv;
      }
    }
    return vHat;
  }
  const vInt = wasm
    ? wasm.ransDecodeGaussianIdxMt(segMotion, vSidx, motionCh * vHw)
    : ransDecodeGaussianIdxMt(segMotion, vSidx, motionCh * vHw);
  for (let c = 0; c < motionCh; c++) {
    const gv = gvDec[c];
    const off = c * vHw;
    for (let i = 0; i < vHw; i++) vHat[off + i] = vInt[off + i] * gv;
  }
  return vHat;
}

function decodeMotionPframeJs(segMotion, qLevel, padH, padW, ll1Ref, clientWeights, fRefHat = null, wasm = null) {
  const vH = padH >> 5;
  const vW = padW >> 5;
  const yH = padH >> 4;
  const yW = padW >> 4;
  const yHw = yH * yW;
  const h8 = padH >> 3;
  const w8 = padW >> 3;
  const h4 = padH >> 2;
  const w4 = padW >> 2;
  const hw4 = h4 * w4;
  const h2 = padH >> 1;
  const w2 = padW >> 1;

  const vHat = decodeMotionLatentVHat(segMotion, qLevel, vH, vW, clientWeights, wasm);

  // ms_stage1: Conv3x3(32->256) -> PixelShuffle(2) [64, yH, yW] -> GELU -> DepthwiseResBlock(64)
  let h16 = conv3x3Dense(
    vHat, 32, 256, vH, vW,
    clientWeights["motion.ms_stage1.0.weight"].data,
    clientWeights["motion.ms_stage1.0.bias"].data
  );
  h16 = pixelShuffle2x(h16, 64, vH, vW);
  for (let i = 0; i < h16.length; i++) h16[i] = geluScalar(h16[i]);
  h16 = resBlockCpu(
    h16, 64, yH, yW,
    clientWeights["motion.ms_stage1.3.dw.weight"].data,
    clientWeights["motion.ms_stage1.3.pw.weight"].data,
    clientWeights["motion.ms_stage1.3.pw.bias"].data
  );
  const tempEntCtx = new Float32Array(h16.subarray(0, 48 * yHw));

  // ms_stage2: v1.7 depthwise-separable (32 ch) or legacy v1.6 dense 3x3 (48 ch)
  const isV17Ms2 = Boolean(clientWeights["motion.ms_stage2.5.weight"]);
  let raw;
  let ms2OutCh;
  if (isV17Ms2) {
    let h8Feat = conv1x1(
      h16, 64, 128, yH, yW,
      clientWeights["motion.ms_stage2.0.weight"].data,
      clientWeights["motion.ms_stage2.0.bias"].data,
      0
    );
    h8Feat = pixelShuffle2x(h8Feat, 32, yH, yW);
    for (let i = 0; i < h8Feat.length; i++) h8Feat[i] = geluScalar(h8Feat[i]);
    h8Feat = depthwiseConv(h8Feat, 32, h8, w8, 3, clientWeights["motion.ms_stage2.3.weight"].data, true);
    const ms2OutW = clientWeights["motion.ms_stage2.5.weight"];
    ms2OutCh = ms2OutW.shape[0] >> 2;
    raw = conv1x1(h8Feat, 32, ms2OutW.shape[0], h8, w8, ms2OutW.data, clientWeights["motion.ms_stage2.5.bias"].data, 0);
    raw = pixelShuffle2x(raw, ms2OutCh, h8, w8);
  } else {
    let h8Feat = conv1x1(
      h16, 64, 192, yH, yW,
      clientWeights["motion.ms_stage2.0.weight"].data,
      clientWeights["motion.ms_stage2.0.bias"].data,
      0
    );
    h8Feat = pixelShuffle2x(h8Feat, 48, yH, yW);
    for (let i = 0; i < h8Feat.length; i++) h8Feat[i] = geluScalar(h8Feat[i]);

    const ms2OutW = clientWeights["motion.ms_stage2.3.weight"];
    ms2OutCh = ms2OutW.shape[0] >> 2;
    raw = conv3x3Dense(
      h8Feat, 48, ms2OutW.shape[0], h8, w8,
      ms2OutW.data,
      clientWeights["motion.ms_stage2.3.bias"].data
    );
    raw = pixelShuffle2x(raw, ms2OutCh, h8, w8);
  }

  const flowH4 = raw.subarray(0, 2 * hw4);
  const flowHalf = bilinearUpsampleAlignCorners(flowH4, 2, h4, w4, h2, w2, 2.0);
  const alpha = new Float32Array(12 * hw4);
  const hasWarpRefine = Boolean(clientWeights["motion.warp_refine.0.weight"]) && ms2OutCh >= 26;
  for (let i = 0; i < 12 * hw4; i++) {
    const rVal = raw[2 * hw4 + i];
    if (hasWarpRefine) {
      const sig = 1.0 / (1.0 + Math.exp(-(rVal + 2.6)));
      alpha[i] = Math.min(1.0, Math.max(0.0, sig * 1.08 - 0.03));
    } else {
      alpha[i] = 1.0 / (1.0 + Math.exp(-(rVal + 2.5)));
    }
  }

  let fWarpH8 = null;
  const hasTcm = Boolean(fRefHat && clientWeights["motion.tcm_ent_proj.0.weight"] && clientWeights["motion.tcm_base_head.0.weight"]);
  if (hasTcm) {
    const flowH8 = downsampleFlow4xTcm(flowHalf, h2, w2);
    if (clientWeights["motion.tcm_offset_head.0.weight"]) {
      const offMid = conv1x1(
        h16, 64, 32, yH, yW,
        clientWeights["motion.tcm_offset_head.0.weight"].data,
        clientWeights["motion.tcm_offset_head.0.bias"].data,
        1
      );
      const offUp = conv1x1(
        offMid, 32, 48, yH, yW,
        clientWeights["motion.tcm_offset_head.2.weight"].data,
        clientWeights["motion.tcm_offset_head.2.bias"].data,
        0
      );
      const off = pixelShuffle2x(offUp, 12, yH, yW);
      const hw8 = h8 * w8;
      fWarpH8 = new Float32Array(24 * hw8);
      const flowG = new Float32Array(2 * hw8);
      for (let g = 0; g < 4; g++) {
        const dxBase = (g * 2) * hw8;
        const dyBase = (g * 2 + 1) * hw8;
        const gateBase = (8 + g) * hw8;
        for (let i = 0; i < hw8; i++) {
          flowG[i] = flowH8[i] + Math.tanh(off[dxBase + i]) * 4.0;
          flowG[hw8 + i] = flowH8[hw8 + i] + Math.tanh(off[dyBase + i]) * 4.0;
        }
        const fSub = fRefHat.subarray(g * 6 * hw8, (g + 1) * 6 * hw8);
        const wSub = warpLatentBorder(fSub, 6, h8, w8, flowG);
        for (let c = 0; c < 6; c++) {
          const dstOff = (g * 6 + c) * hw8;
          const srcOff = c * hw8;
          for (let i = 0; i < hw8; i++) {
            fWarpH8[dstOff + i] = wSub[srcOff + i] * (1.0 + 0.5 * Math.tanh(off[gateBase + i]));
          }
        }
      }
    } else {
      fWarpH8 = warpLatentBorder(fRefHat, 24, h8, w8, flowH8);
    }
    const tcmMid = conv3x3DenseStride2Gelu(
      fWarpH8, 24, 32, h8, w8,
      clientWeights["motion.tcm_ent_proj.0.weight"].data,
      clientWeights["motion.tcm_ent_proj.0.bias"].data
    );
    const tcmEnt = conv1x1(
      tcmMid, 32, 48, yH, yW,
      clientWeights["motion.tcm_ent_proj.2.weight"].data,
      clientWeights["motion.tcm_ent_proj.2.bias"].data,
      0
    );
    for (let i = 0; i < tempEntCtx.length; i++) tempEntCtx[i] += tcmEnt[i];
  }

  const ll1Warped = warpLatentBorder(ll1Ref, 3, h2, w2, flowHalf);
  const bWarp = forwardDwt53Stride2Replicate(ll1Warped, h2, w2);

  if (hasWarpRefine) {
    const mCtx = raw.subarray(14 * hw4, 26 * hw4);
    const inRef = concatFloat32(bWarp, mCtx);
    let bDelta;
    if (clientWeights["motion.warp_refine.2.weight"]) {
      let wr = conv1x1(
        inRef, 24, 12, h4, w4,
        clientWeights["motion.warp_refine.0.weight"].data,
        clientWeights["motion.warp_refine.0.bias"].data,
        1
      );
      wr = depthwiseConv(wr, 12, h4, w4, 3, clientWeights["motion.warp_refine.2.weight"].data, false);
      bDelta = conv1x1(
        wr, 12, 12, h4, w4,
        clientWeights["motion.warp_refine.3.weight"].data,
        clientWeights["motion.warp_refine.3.bias"].data,
        0
      );
    } else {
      let wr = conv1x1(
        inRef, 24, 24, h4, w4,
        clientWeights["motion.warp_refine.0.weight"].data,
        clientWeights["motion.warp_refine.0.bias"].data,
        1
      );
      wr = resBlockCpu(
        wr, 24, h4, w4,
        clientWeights["motion.warp_refine.2.dw.weight"].data,
        clientWeights["motion.warp_refine.2.pw.weight"].data,
        clientWeights["motion.warp_refine.2.pw.bias"].data
      );
      bDelta = conv1x1(
        wr, 24, 12, h4, w4,
        clientWeights["motion.warp_refine.3.weight"].data,
        clientWeights["motion.warp_refine.3.bias"].data,
        0
      );
    }
    for (let i = 0; i < bWarp.length; i++) bWarp[i] += bDelta[i];
  }

  if (hasTcm && fWarpH8) {
    let tbUp;
    if (clientWeights["motion.tcm_base_head.2.weight"]) {
      const tb = depthwiseConv(fWarpH8, 24, h8, w8, 3, clientWeights["motion.tcm_base_head.0.weight"].data, true);
      tbUp = conv1x1(
        tb, 24, 48, h8, w8,
        clientWeights["motion.tcm_base_head.2.weight"].data,
        clientWeights["motion.tcm_base_head.2.bias"].data,
        0
      );
    } else {
      let tb = conv1x1(
        fWarpH8, 24, 24, h8, w8,
        clientWeights["motion.tcm_base_head.0.weight"].data,
        clientWeights["motion.tcm_base_head.0.bias"].data,
        1
      );
      tb = resBlockCpu(
        tb, 24, h8, w8,
        clientWeights["motion.tcm_base_head.2.dw.weight"].data,
        clientWeights["motion.tcm_base_head.2.pw.weight"].data,
        clientWeights["motion.tcm_base_head.2.pw.bias"].data
      );
      tbUp = conv1x1(
        tb, 24, 48, h8, w8,
        clientWeights["motion.tcm_base_head.3.weight"].data,
        clientWeights["motion.tcm_base_head.3.bias"].data,
        0
      );
    }
    const tbDelta = pixelShuffle2x(tbUp, 12, h8, w8);
    for (let i = 0; i < bWarp.length; i++) bWarp[i] += tbDelta[i];
  }

  const bPred = new Float32Array(12 * hw4);
  for (let i = 0; i < 12 * hw4; i++) {
    bPred[i] = alpha[i] * bWarp[i];
  }
  for (let i = 0; i < hw4; i++) {
    bPred[i] += (1.0 - alpha[i]) * 0.5;
  }
  return { bPred, flowHalf, tempEntCtx, fWarpH8 };
}

export function runCrossBandDetailPredictorCpu(bHat, padH, padW, clientWeights) {
  const h4 = padH >> 2;
  const w4 = padW >> 2;
  if (clientWeights["detail_predictor.dw.weight"]) {
    const df = depthwiseConv(bHat, 12, h4, w4, 3, clientWeights["detail_predictor.dw.weight"].data, true);
    const dUp = conv1x1(
      df, 12, 12, h4, w4,
      clientWeights["detail_predictor.out_proj.weight"].data,
      clientWeights["detail_predictor.out_proj.bias"].data,
      0
    );
    if (clientWeights["detail_predictor.res_in.weight"]) {
      const rc = clientWeights["detail_predictor.res_in.weight"].shape[0];
      let r = conv1x1(bHat, 12, rc, h4, w4, clientWeights["detail_predictor.res_in.weight"].data, clientWeights["detail_predictor.res_in.bias"].data, 1);
      r = resBlockCpu(r, rc, h4, w4, clientWeights["detail_predictor.res1.dw.weight"].data, clientWeights["detail_predictor.res1.pw.weight"].data, clientWeights["detail_predictor.res1.pw.bias"].data);
      r = resBlockCpu(r, rc, h4, w4, clientWeights["detail_predictor.res2.dw.weight"].data, clientWeights["detail_predictor.res2.pw.weight"].data, clientWeights["detail_predictor.res2.pw.bias"].data);
      const rOut = conv1x1(r, rc, 12, h4, w4, clientWeights["detail_predictor.res_out.weight"].data, clientWeights["detail_predictor.res_out.bias"].data, 0);
      for (let i = 0; i < dUp.length; i++) dUp[i] += rOut[i];
    }
    return pixelShuffle2x(dUp, 3, h4, w4);
  }
  if (!clientWeights["detail_predictor.in_proj.weight"]) return null;
  let df = conv1x1(
    bHat, 12, 24, h4, w4,
    clientWeights["detail_predictor.in_proj.weight"].data,
    clientWeights["detail_predictor.in_proj.bias"].data,
    1
  );
  df = resBlockCpu(
    df, 24, h4, w4,
    clientWeights["detail_predictor.res.dw.weight"].data,
    clientWeights["detail_predictor.res.pw.weight"].data,
    clientWeights["detail_predictor.res.pw.bias"].data
  );
  const dUp = conv1x1(
    df, 24, 12, h4, w4,
    clientWeights["detail_predictor.out_proj.weight"].data,
    clientWeights["detail_predictor.out_proj.bias"].data,
    0
  );
  return pixelShuffle2x(dUp, 3, h4, w4);
}

export function decodeRv1EntropyAndStc(uint8Nal, clientWeights, options = {}) {
  const t0 = performance.now();
  const parsed = parseRv1Nal(uint8Nal);

  const masterSecret = options.masterSecretBytes || null;
  const dsaPublicKey = options.dsaPublicKeyBytes || null;
  const expectedStcSignature = options.expectedStcSignatureBytes || null;
  const expectedProvenanceDigest = options.expectedProvenanceDigestBytes || null;
  const gopAnchorDigest = options.gopAnchorDigestBytes || null;
  const refFrameDigest = options.refFrameDigestBytes || null;
  const ll1Ref = options.ll1Ref || null;
  const fRefHat = options.fRefHat || null;
  const qDetailRef = options.qDetailRef || null;
  const ycbcrRef = options.ycbcrRef || null;
  const wasm = options.wasm || null;

  const subkeys = masterSecret ? deriveGopSubkeys(masterSecret, parsed.gopId) : null;
  const signKey = subkeys ? subkeys.kEnc : null;
  const frameNonceBig = (BigInt(parsed.gopId) << 32n) | BigInt(parsed.frameIdx);

  const zH = parsed.padH >> 6;
  const zW = parsed.padW >> 6;
  const zHw = zH * zW;
  const hyperCh = 64;
  const latentCh = 96;
  const hc = 48;
  const yH = parsed.padH >> 4;
  const yW = parsed.padW >> 4;
  const yHw = yH * yW;

  // 1. Hyperprior rANS + Fisher-Yates Decryption
  const zLogScale = clientWeights["z_log_scale"].data;
  const zSidx = new Uint8Array(hyperCh * zHw);
  for (let c = 0; c < hyperCh; c++) {
    const idx = sigmaToScaleIdx(Math.exp(Math.min(3.6, Math.max(-2.2, zLogScale[c]))));
    zSidx.fill(idx, c * zHw, (c + 1) * zHw);
  }
  const zWire = wasm
    ? wasm.ransDecodeGaussianIdxMt(parsed.segHyper, zSidx, hyperCh * zHw)
    : ransDecodeGaussianIdxMt(parsed.segHyper, zSidx, hyperCh * zHw);
  const zInt = subkeys
    ? wasm
      ? wasm.decryptHyperprior(zWire, hyperCh, zHw, subkeys.kEnc, parsed.frameIdx)
      : decryptHyperpriorSymbols(zWire, hyperCh, zHw, subkeys.kEnc, parsed.frameIdx)
    : zWire;

  const zMean = clientWeights["z_mean"].data;
  const zHat = new Float32Array(hyperCh * zHw);
  for (let c = 0; c < hyperCh; c++) {
    const zm = zMean[c];
    const base = c * zHw;
    for (let i = 0; i < zHw; i++) zHat[base + i] = zInt[base + i] + zm;
  }

  // 1b. P-Frame Motion Decode (when hasMotion && ll1Ref available)
  let bPred = null;
  let flowHalf = null;
  let tempEntCtx = null;
  let fWarpH8 = null;
  if (parsed.hasMotion && parsed.segMotion.length > 0) {
    if (!ll1Ref) {
      throw new Error(`P-frame ${parsed.frameIdx} requires causal GOP reference frame ${parsed.refIdx} LL1 buffer`);
    }
    const mot = decodeMotionPframeJs(
      parsed.segMotion,
      parsed.qLevel,
      parsed.padH,
      parsed.padW,
      ll1Ref,
      clientWeights,
      fRefHat,
      wasm
    );
    bPred = mot.bPred;
    flowHalf = mot.flowHalf;
    tempEntCtx = mot.tempEntCtx;
    fWarpH8 = mot.fWarpH8 || null;
  }

  // 2. Hyperprior Synthesis hyper.h_s: [64, H/64, W/64] -> [144, H/16, W/16]
  let h = conv3x3Dense(
    zHat, 64, 256, zH, zW,
    clientWeights["hyper.h_s.0.weight"].data,
    clientWeights["hyper.h_s.0.bias"].data
  );
  h = leakyReluInplace(pixelShuffle2x(h, 64, zH, zW), 0.2);
  if (clientWeights["hyper.hs_mid.dw.weight"]) {
    h = resBlockCpu(
      h, 64, zH * 2, zW * 2,
      clientWeights["hyper.hs_mid.dw.weight"].data,
      clientWeights["hyper.hs_mid.pw.weight"].data,
      clientWeights["hyper.hs_mid.pw.bias"].data
    );
  }
  let phi = conv3x3Dense(
    h, 64, 144 * 4, zH * 2, zW * 2,
    clientWeights["hyper.h_s.3.weight"].data,
    clientWeights["hyper.h_s.3.bias"].data
  );
  phi = pixelShuffle2x(phi, 144, zH * 2, zW * 2);

  // Fuse prior psi = prior_fuse([phi (144), tempEntCtx or zeros(48)]) -> [128, yH, yW]
  const phiPlusCtx = new Float32Array((144 + 48) * yHw);
  phiPlusCtx.set(phi, 0);
  if (tempEntCtx) {
    phiPlusCtx.set(tempEntCtx, 144 * yHw);
  }
  let psi = conv1x1(
    phiPlusCtx, 192, 128, yH, yW,
    clientWeights["context.prior_fuse.0.weight"].data,
    clientWeights["context.prior_fuse.0.bias"].data,
    1
  );
  if (clientWeights["context.prior_spatial.dw.weight"]) {
    psi = resBlockCpu(
      psi, 128, yH, yW,
      clientWeights["context.prior_spatial.dw.weight"].data,
      clientWeights["context.prior_spatial.pw.weight"].data,
      clientWeights["context.prior_spatial.pw.bias"].data
    );
  }

  // 3. 3-Wavefront SC-ChARM Spatial-Channel Context & Fused Checkerboard rANS
  const anchorDv = new DataView(parsed.segAnchor.buffer, parsed.segAnchor.byteOffset, parsed.segAnchor.byteLength);
  const lenWf1 = anchorDv.getUint32(0, true);
  const wf1Bytes = parsed.segAnchor.subarray(4, 4 + lenWf1);
  const wf2Bytes = parsed.segAnchor.subarray(4 + lenWf1);
  const wf3Bytes = parsed.segNonAnchor;

  const rBar96 = wasm ? new Float32Array(latentCh * yHw) : new Int32Array(latentCh * yHw);

  // Wavefront 1: Slice A Even (25%)
  const wf1H = conv1x1(
    phi, 144, 128, yH, yW,
    clientWeights["context.wf1_head.0.weight"].data,
    clientWeights["context.wf1_head.0.bias"].data,
    1
  );
  const wf1Raw = conv1x1(
    wf1H, 128, 96, yH, yW,
    clientWeights["context.wf1_head.2.weight"].data,
    clientWeights["context.wf1_head.2.bias"].data,
    0
  );
  if (clientWeights["context.wf1_temp_head.0.weight"]) {
    const wf1TH = conv1x1(
      psi, 128, 128, yH, yW,
      clientWeights["context.wf1_temp_head.0.weight"].data,
      clientWeights["context.wf1_temp_head.0.bias"].data,
      1
    );
    const wf1TRaw = conv1x1(
      wf1TH, 128, 96, yH, yW,
      clientWeights["context.wf1_temp_head.2.weight"].data,
      clientWeights["context.wf1_temp_head.2.bias"].data,
      0
    );
    for (let i = 0; i < wf1Raw.length; i++) wf1Raw[i] += wf1TRaw[i];
  }
  const { mu: muA1, sidx: sidxWf1 } = splitMuAndSigma(wf1Raw, hc, yHw);
  if (wasm) {
    wasm.ransDecodeCheckerboardFloat32(wf1Bytes, sidxWf1, hc, yH, yW, 0, signKey, frameNonceBig, rBar96, 0);
  } else {
    ransDecodeCheckerboardIdxMt(wf1Bytes, sidxWf1, hc, yH, yW, 0, signKey, frameNonceBig, rBar96, 0);
  }

  const raEvenMasked = new Float32Array(hc * yHw);
  for (let c = 0; c < hc; c++) {
    const base = c * yHw;
    for (let y = 0; y < yH; y++) {
      for (let x = 0; x < yW; x++) {
        if (((y + x) & 1) === 0) {
          const idx = base + y * yW + x;
          raEvenMasked[idx] = rBar96[idx] + muA1[idx];
        }
      }
    }
  }

  // Wavefront 2: Slice A Odd + Slice B Even (50%, single fused parity=2 call!)
  const spADw = depthwiseConv(raEvenMasked, hc, yH, yW, 5, clientWeights["context.spatial_a.0.weight"].data, false);
  const ctxA = conv1x1(
    spADw, hc, 96, yH, yW,
    clientWeights["context.spatial_a.1.weight"].data,
    clientWeights["context.spatial_a.1.bias"].data,
    0
  );
  const crB1Dw = depthwiseConv(raEvenMasked, hc, yH, yW, 3, clientWeights["context.cross_b1.0.weight"].data, false);
  const ctxB1 = conv1x1(
    crB1Dw, hc, 96, yH, yW,
    clientWeights["context.cross_b1.1.weight"].data,
    clientWeights["context.cross_b1.1.bias"].data,
    0
  );

  const inWf2A = concatFloat32(psi, ctxA);
  const hWf2A = conv1x1(
    inWf2A, 224, 128, yH, yW,
    clientWeights["context.wf2_a_head.0.weight"].data,
    clientWeights["context.wf2_a_head.0.bias"].data,
    1
  );
  const rawWf2A = conv1x1(
    hWf2A, 128, 96, yH, yW,
    clientWeights["context.wf2_a_head.2.weight"].data,
    clientWeights["context.wf2_a_head.2.bias"].data,
    0
  );
  const { mu: muA2, sidx: sidxA2 } = splitMuAndSigma(rawWf2A, hc, yHw);

  const inWf2B = concatFloat32(psi, ctxB1);
  const hWf2B = conv1x1(
    inWf2B, 224, 128, yH, yW,
    clientWeights["context.wf2_b_head.0.weight"].data,
    clientWeights["context.wf2_b_head.0.bias"].data,
    1
  );
  const rawWf2B = conv1x1(
    hWf2B, 128, 96, yH, yW,
    clientWeights["context.wf2_b_head.2.weight"].data,
    clientWeights["context.wf2_b_head.2.bias"].data,
    0
  );
  const { mu: muB1, sidx: sidxB1 } = splitMuAndSigma(rawWf2B, hc, yHw);

  const sidxWf2 = concatBytes(sidxA2, sidxB1);
  if (wasm) {
    wasm.ransDecodeCheckerboardFloat32(wf2Bytes, sidxWf2, latentCh, yH, yW, 2, signKey, frameNonceBig, rBar96, 0);
  } else {
    ransDecodeCheckerboardIdxMt(wf2Bytes, sidxWf2, latentCh, yH, yW, 2, signKey, frameNonceBig, rBar96, 0);
  }

  const raFull = new Float32Array(raEvenMasked);
  const rbEvenMasked = new Float32Array(hc * yHw);
  for (let c = 0; c < hc; c++) {
    const baseA = c * yHw;
    const baseB = (hc + c) * yHw;
    for (let y = 0; y < yH; y++) {
      for (let x = 0; x < yW; x++) {
        const pIdx = y * yW + x;
        if (((y + x) & 1) === 1) {
          raFull[baseA + pIdx] = rBar96[baseA + pIdx] + muA2[baseA + pIdx];
        } else {
          rbEvenMasked[baseA + pIdx] = rBar96[baseB + pIdx] + muB1[baseA + pIdx];
        }
      }
    }
  }

  // Wavefront 3: Slice B Odd (25%)
  const spBDw = depthwiseConv(rbEvenMasked, hc, yH, yW, 5, clientWeights["context.spatial_b.0.weight"].data, false);
  const ctxBSp = conv1x1(
    spBDw, hc, 96, yH, yW,
    clientWeights["context.spatial_b.1.weight"].data,
    clientWeights["context.spatial_b.1.bias"].data,
    0
  );
  const crB2Dw = depthwiseConv(raFull, hc, yH, yW, 3, clientWeights["context.cross_b2.0.weight"].data, false);
  const ctxBCh = conv1x1(
    crB2Dw, hc, 96, yH, yW,
    clientWeights["context.cross_b2.1.weight"].data,
    clientWeights["context.cross_b2.1.bias"].data,
    0
  );

  const inWf3 = concatFloat32(psi, ctxBSp, ctxBCh);
  const hWf3 = conv1x1(
    inWf3, 320, 128, yH, yW,
    clientWeights["context.wf3_b_head.0.weight"].data,
    clientWeights["context.wf3_b_head.0.bias"].data,
    1
  );
  const rawWf3 = conv1x1(
    hWf3, 128, 96, yH, yW,
    clientWeights["context.wf3_b_head.2.weight"].data,
    clientWeights["context.wf3_b_head.2.bias"].data,
    0
  );
  const { mu: muB2, sidx: sidxWf3 } = splitMuAndSigma(rawWf3, hc, yHw);
  if (wasm) {
    wasm.ransDecodeCheckerboardFloat32(
      wf3Bytes, sidxWf3, hc, yH, yW, 1, signKey, frameNonceBig ^ WF3_NONCE_TAG, rBar96, hc
    );
  } else {
    ransDecodeCheckerboardIdxMt(wf3Bytes, sidxWf3, hc, yH, yW, 1, signKey, frameNonceBig ^ WF3_NONCE_TAG, rBar96, hc);
  }

  const gDec = interpLogGainDec(clientWeights["log_gain_dec"], parsed.qLevel, latentCh);
  const yHat = new Float32Array(latentCh * yHw);
  for (let c = 0; c < hc; c++) {
    const gA = gDec[c];
    const gB = gDec[hc + c];
    const baseA = c * yHw;
    const baseB = (hc + c) * yHw;
    for (let y = 0; y < yH; y++) {
      for (let x = 0; x < yW; x++) {
        const pIdx = y * yW + x;
        yHat[baseA + pIdx] = raFull[baseA + pIdx] * gA;
        const rbVal = ((y + x) & 1) === 0 ? rbEvenMasked[baseA + pIdx] : rBar96[baseB + pIdx] + muB2[baseA + pIdx];
        yHat[baseB + pIdx] = rbVal * gB;
      }
    }
  }
  const tBaseMs = performance.now() - t0;

  // 4. Segment 3 4:2:0 Luma Detail 2D-Context rANS + Full-GOP ML-DSA-65 / Merkle Wet-Paper STC
  const tDet0 = performance.now();
  const halfH = parsed.padH >> 1;
  const halfW = parsed.padW >> 1;
  let qDetail = null;
  let warpPred3 = null;
  let stcExtracted = null;
  const computedDigest = computeProvenanceDigest(parsed, gopAnchorDigest);
  let provenanceVerified = null;

  const isDetailInter = Boolean(parsed.flags & FLAG_DETAIL_INTER);
  const isFlowWarpedDetail = Boolean(parsed.flags & FLAG_DETAIL_FLOW_WARP);
  const hasDetailPriorWeights = Boolean(clientWeights["detail_predictor.dw.weight"] || clientWeights["detail_predictor.in_proj.weight"]);
  const needsBaseDetailPrior = hasDetailPriorWeights && (!parsed.hasDetail || !isDetailInter);

  if (parsed.hasDetail) {
    qDetail = wasm
      ? wasm.ransDecodeDetail2dMt(parsed.segDetail, 3, halfH, halfW, signKey, frameNonceBig)
      : ransDecodeDetail2dMt(parsed.segDetail, 3, halfH, halfW, signKey, frameNonceBig);
    if (parsed.hasStc && subkeys) {
      const kStegF = deriveFrameStegKey(subkeys.kSteg, parsed.frameIdx);
      stcExtracted = wasm
        ? wasm.extractWetPaperStcSubbands(qDetail, halfH, halfW, kStegF, parsed.stcPayloadLen)
        : extractWetPaperStcSubbands(qDetail, halfH, halfW, kStegF, parsed.stcPayloadLen);
      if (parsed.stcPayloadLen === 32 && gopAnchorDigest) {
        const expectedTag = computePframeMerkleTag(subkeys.kAuth, gopAnchorDigest, refFrameDigest, computedDigest);
        let ok = stcExtracted.length === 32;
        for (let i = 0; ok && i < 32; i++) {
          if (stcExtracted[i] !== expectedTag[i]) ok = false;
        }
        provenanceVerified = ok;
      } else if (wasm && dsaPublicKey && dsaPublicKey.length === 1952 && stcExtracted.length === 3309) {
        let ok = wasm.mldsa65Verify(dsaPublicKey, computedDigest, stcExtracted);
        if (ok && expectedStcSignature) {
          if (stcExtracted.length !== expectedStcSignature.length) ok = false;
          for (let i = 0; ok && i < stcExtracted.length; i++) {
            if (stcExtracted[i] !== expectedStcSignature[i]) ok = false;
          }
        }
        if (ok && expectedProvenanceDigest) {
          if (computedDigest.length !== expectedProvenanceDigest.length) ok = false;
          for (let i = 0; ok && i < computedDigest.length; i++) {
            if (computedDigest[i] !== expectedProvenanceDigest[i]) ok = false;
          }
        }
        provenanceVerified = ok;
      } else if (expectedStcSignature && expectedProvenanceDigest) {
        let sigOk = stcExtracted.length === expectedStcSignature.length;
        for (let i = 0; sigOk && i < stcExtracted.length; i++) {
          if (stcExtracted[i] !== expectedStcSignature[i]) sigOk = false;
        }
        let digOk = computedDigest.length === expectedProvenanceDigest.length;
        for (let i = 0; digOk && i < computedDigest.length; i++) {
          if (computedDigest[i] !== expectedProvenanceDigest[i]) digOk = false;
        }
        provenanceVerified = sigOk && digOk;
      }
    }

    if (isDetailInter && !isFlowWarpedDetail && qDetailRef && qDetailRef.length === qDetail.length) {
      const sumQ = new Int32Array(qDetail.length);
      for (let i = 0; i < qDetail.length; i++) sumQ[i] = qDetail[i] + qDetailRef[i];
      qDetail = sumQ;
    } else if (isFlowWarpedDetail && ycbcrRef && flowHalf) {
      warpPred3 = predictDetailFromYcbcrRefJs(ycbcrRef, flowHalf, parsed.padH, parsed.padW);
    }
  }
  const tDetailMs = performance.now() - tDet0;

  return {
    parsed,
    yHat,
    bPred,
    flowHalf,
    fWarpH8,
    qDetail,
    warpPred3,
    isDetailInter,
    isFlowWarpedDetail,
    needsBaseDetailPrior,
    computedDigest,
    stcExtracted,
    provenanceVerified,
    timings: {
      entropyAndContextMs: tBaseMs,
      detailAndStcMs: tDetailMs,
    },
  };
}

function concatFloat32(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

// =====================================================================
// 8. REFERENCE CPU SYNTHESIS & 2-LEVEL 5/3 INVERSE DWT FALLBACK
// =====================================================================
function resBlockCpu(x, ch, H, W, dwWeight, pwWeight, pwBias) {
  const dw = depthwiseConv(x, ch, H, W, 3, dwWeight, true);
  const pw = conv1x1(dw, ch, ch, H, W, pwWeight, pwBias, 0);
  for (let i = 0; i < x.length; i++) pw[i] += x[i];
  return pw;
}

function invLift1LevelCpu(LL, LH, HL, HH, halfH, halfW) {
  const H = halfH * 2;
  const W = halfW * 2;
  const planeIn = halfH * halfW;
  const planeMid = H * halfW;
  const planeOut = H * W;
  const sW = new Float32Array(3 * planeMid);
  const dW = new Float32Array(3 * planeMid);
  const out = new Float32Array(3 * planeOut);

  const invVert = (low, high, dst) => {
    for (let c = 0; c < 3; c++) {
      const bIn = c * planeIn;
      const bOut = c * planeMid;
      for (let hy = 0; hy < halfH; hy++) {
        const prevY = hy === 0 ? 0 : hy - 1;
        const nextY = Math.min(hy + 1, halfH - 1);
        const prevNextY = nextY === 0 ? 0 : nextY - 1;
        for (let x = 0; x < halfW; x++) {
          const dCur = high[bIn + hy * halfW + x];
          const dPrev = high[bIn + prevY * halfW + x];
          const evenCur = low[bIn + hy * halfW + x] - 0.25 * (dCur + dPrev);
          const dNext = high[bIn + nextY * halfW + x];
          const dNextPrev = high[bIn + prevNextY * halfW + x];
          const evenNext = low[bIn + nextY * halfW + x] - 0.25 * (dNext + dNextPrev);
          dst[bOut + hy * 2 * halfW + x] = evenCur;
          dst[bOut + (hy * 2 + 1) * halfW + x] = dCur + 0.5 * (evenCur + evenNext);
        }
      }
    }
  };

  invVert(LL, LH, sW);
  invVert(HL, HH, dW);

  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < H; y++) {
      const bIn = c * planeMid + y * halfW;
      const bOut = c * planeOut + y * W;
      for (let hx = 0; hx < halfW; hx++) {
        const prevX = hx === 0 ? 0 : hx - 1;
        const nextX = Math.min(hx + 1, halfW - 1);
        const prevNextX = nextX === 0 ? 0 : nextX - 1;
        const dCur = dW[bIn + hx];
        const dPrev = dW[bIn + prevX];
        const evenCur = sW[bIn + hx] - 0.25 * (dCur + dPrev);
        const dNext = dW[bIn + nextX];
        const dNextPrev = dW[bIn + prevNextX];
        const evenNext = sW[bIn + nextX] - 0.25 * (dNext + dNextPrev);
        out[bOut + hx * 2] = evenCur;
        out[bOut + hx * 2 + 1] = dCur + 0.5 * (evenCur + evenNext);
      }
    }
  }
  return out;
}

export function synthesizeAndReconstructCpu(
  yHat,
  qDetail,
  detailStep,
  padH,
  padW,
  origH,
  origW,
  clientWeights,
  extra = {}
) {
  const h16 = padH >> 4;
  const w16 = padW >> 4;
  let h = conv1x1(
    yHat, 96, 96, h16, w16,
    clientWeights["decoder.in_proj.weight"].data,
    clientWeights["decoder.in_proj.bias"].data,
    1
  );
  h = resBlockCpu(h, 96, h16, w16, clientWeights["decoder.res1a.dw.weight"].data, clientWeights["decoder.res1a.pw.weight"].data, clientWeights["decoder.res1a.pw.bias"].data);
  h = resBlockCpu(h, 96, h16, w16, clientWeights["decoder.res1b.dw.weight"].data, clientWeights["decoder.res1b.pw.weight"].data, clientWeights["decoder.res1b.pw.bias"].data);
  h = pixelShuffle2x(
    conv1x1(h, 96, 256, h16, w16, clientWeights["decoder.up1.weight"].data, clientWeights["decoder.up1.bias"].data, 0),
    64, h16, w16
  );

  const fWarpH8 = extra.fWarpH8 || null;
  const h8 = h16 * 2;
  const w8 = w16 * 2;
  if (fWarpH8 && clientWeights["decoder.tcm_synth_fuse.weight"]) {
    const tcmSynth = conv1x1(
      fWarpH8, 24, 64, h8, w8,
      clientWeights["decoder.tcm_synth_fuse.weight"].data,
      clientWeights["decoder.tcm_synth_fuse.bias"].data,
      0
    );
    for (let i = 0; i < h.length; i++) h[i] += tcmSynth[i];
  }
  h = resBlockCpu(h, 64, h8, w8, clientWeights["decoder.res2a.dw.weight"].data, clientWeights["decoder.res2a.pw.weight"].data, clientWeights["decoder.res2a.pw.bias"].data);
  h = resBlockCpu(h, 64, h8, w8, clientWeights["decoder.res2b.dw.weight"].data, clientWeights["decoder.res2b.pw.weight"].data, clientWeights["decoder.res2b.pw.bias"].data);
  if (clientWeights["decoder.res2c.dw.weight"]) {
    h = resBlockCpu(h, 64, h8, w8, clientWeights["decoder.res2c.dw.weight"].data, clientWeights["decoder.res2c.pw.weight"].data, clientWeights["decoder.res2c.pw.bias"].data);
  }
  const fHat = extra.returnRefs ? h.slice(0, 24 * h8 * w8) : null;
  const bHat = pixelShuffle2x(
    conv1x1(h, 64, 48, h8, w8, clientWeights["decoder.up2.weight"].data, clientWeights["decoder.up2.bias"].data, 0),
    12, h8, w8
  );

  const h4 = padH >> 2;
  const w4 = padW >> 2;
  const hw4 = h4 * w4;
  const bPredUsed = extra.bPred ? extra.bPred : (() => {
    const np = new Float32Array(12 * hw4);
    np.fill(0.5, 0, hw4);
    return np;
  })();
  for (let i = 0; i < bHat.length; i++) bHat[i] += bPredUsed[i];
  if (clientWeights["post_fuse.0.weight"]) {
    const pfIn = concatFloat32(bHat, bPredUsed);
    const pf0 = conv1x1(
      pfIn, 24, 16, h4, w4,
      clientWeights["post_fuse.0.weight"].data,
      clientWeights["post_fuse.0.bias"].data,
      1
    );
    const pf1 = depthwiseConv(pf0, 16, h4, w4, 3, clientWeights["post_fuse.2.weight"].data, true);
    const pf2 = conv1x1(
      pf1, 16, 12, h4, w4,
      clientWeights["post_fuse.4.weight"].data,
      clientWeights["post_fuse.4.bias"].data,
      0
    );
    for (let i = 0; i < bHat.length; i++) bHat[i] += pf2[i];
  }

  const ll1 = invLift1LevelCpu(
    bHat.subarray(0, 3 * hw4),
    bHat.subarray(3 * hw4, 6 * hw4),
    bHat.subarray(6 * hw4, 9 * hw4),
    bHat.subarray(9 * hw4, 12 * hw4),
    h4, w4
  );

  const h2 = padH >> 1;
  const w2 = padW >> 1;
  const hw2 = h2 * w2;
  const hasDetailStream = Boolean(qDetail);
  const isDetailInter = Boolean(extra.isDetailInter);
  const isFlowWarpedDetail = Boolean(extra.isFlowWarpedDetail);
  const warpPred3 = extra.warpPred3 || null;
  const needsBasePrior = Boolean(clientWeights["detail_predictor.dw.weight"] || clientWeights["detail_predictor.in_proj.weight"]) && (!hasDetailStream || !isDetailInter);
  const dBasePred = needsBasePrior ? runCrossBandDetailPredictorCpu(bHat, padH, padW, clientWeights) : null;

  let pred3 = null;
  if (!hasDetailStream) {
    pred3 = dBasePred;
  } else if (isDetailInter && isFlowWarpedDetail) {
    pred3 = warpPred3;
  } else if (!isDetailInter && isFlowWarpedDetail) {
    if (dBasePred && warpPred3) {
      pred3 = new Float32Array(3 * hw2);
      for (let i = 0; i < pred3.length; i++) pred3[i] = 0.35 * dBasePred[i] + 0.65 * warpPred3[i];
    } else {
      pred3 = warpPred3 || dBasePred;
    }
  } else if (!isDetailInter) {
    pred3 = dBasePred;
  }

  const lh1 = new Float32Array(3 * hw2);
  const hl1 = new Float32Array(3 * hw2);
  const hh1 = new Float32Array(3 * hw2);
  const lumaRec3 = new Float32Array(3 * hw2);
  const sHH = detailStep * 1.35;
  for (let i = 0; i < hw2; i++) {
    const pLH = pred3 ? pred3[i] : 0.0;
    const pHL = pred3 ? pred3[hw2 + i] : 0.0;
    const pHH = pred3 ? pred3[2 * hw2 + i] : 0.0;
    const qLH = qDetail ? qDetail[i] * detailStep : 0.0;
    const qHL = qDetail ? qDetail[hw2 + i] * detailStep : 0.0;
    const qHH = qDetail ? qDetail[2 * hw2 + i] * sHH : 0.0;
    lh1[i] = pLH + qLH;
    hl1[i] = pHL + qHL;
    hh1[i] = pHH + qHH;
    lumaRec3[i] = lh1[i];
    lumaRec3[hw2 + i] = hl1[i];
    lumaRec3[2 * hw2 + i] = hh1[i];
  }

  const ycbcr = invLift1LevelCpu(ll1, lh1, hl1, hh1, h2, w2);

  const padHw = padH * padW;
  const isBt2020 = extra.colorSpace === "bt2020";
  const is10Bit = extra.bitDepth === 10;
  const toneMapPq = Boolean(extra.toneMapPqHdr);
  const rgba = new Uint8ClampedArray(origH * origW * 4);
  const rgba10 = is10Bit ? new Uint16Array(origH * origW * 4) : null;

  const pqToSdr = (eVal) => {
    const e = Math.min(1.0, Math.max(0.0, eVal));
    const m1 = 2610.0 / 16384.0;
    const m2 = 2523.0 / 32.0;
    const c1 = 3424.0 / 4096.0;
    const c2 = 2413.0 / 128.0;
    const c3 = 2392.0 / 128.0;
    const ep = Math.pow(e + 1e-12, 1.0 / m2);
    const num = Math.max(ep - c1, 0.0);
    const den = Math.max(c2 - c3 * ep, 1e-9);
    const nits = Math.min(1.0, Math.max(0.0, Math.pow(num / den, 1.0 / m1))) * 10000.0;
    return Math.min(1.0, Math.max(0.0, Math.pow(nits / (nits + 203.0), 1.0 / 2.2)));
  };

  for (let y = 0; y < origH; y++) {
    for (let x = 0; x < origW; x++) {
      const idx = y * padW + x;
      const Y = ycbcr[idx];
      const Cb = ycbcr[padHw + idx];
      const Cr = ycbcr[2 * padHw + idx];
      let rRaw, gRaw, bRaw;
      if (isBt2020) {
        rRaw = Y + 1.4746 * Cr;
        bRaw = Y + 1.8814 * Cb;
        gRaw = (Y - 0.2627 * rRaw - 0.0593 * bRaw) / 0.6780;
      } else {
        rRaw = Y + 1.5748 * Cr;
        bRaw = Y + 1.8556 * Cb;
        gRaw = (Y - 0.2126 * rRaw - 0.0722 * bRaw) / 0.7152;
      }
      let rC = Math.min(1.0, Math.max(0.0, rRaw));
      let gC = Math.min(1.0, Math.max(0.0, gRaw));
      let bC = Math.min(1.0, Math.max(0.0, bRaw));
      const dst = (y * origW + x) * 4;
      if (rgba10) {
        rgba10[dst] = Math.round(rC * 1023.0);
        rgba10[dst + 1] = Math.round(gC * 1023.0);
        rgba10[dst + 2] = Math.round(bC * 1023.0);
        rgba10[dst + 3] = 1023;
      }
      if (toneMapPq) {
        rC = pqToSdr(rC);
        gC = pqToSdr(gC);
        bC = pqToSdr(bC);
      }
      rgba[dst] = Math.round(rC * 255.0);
      rgba[dst + 1] = Math.round(gC * 255.0);
      rgba[dst + 2] = Math.round(bC * 255.0);
      rgba[dst + 3] = 255;
    }
  }

  if (extra.returnRefs) {
    let qDetailDpb = qDetail;
    if (hasDetailStream && qDetail && pred3) {
      qDetailDpb = quantizeContinuousLumaDetailJs(lumaRec3, detailStep, qDetail);
    }
    return { rgba, rgba10, ll1, fHat, ycbcr, qDetailDpb };
  }
  return rgba;
}
