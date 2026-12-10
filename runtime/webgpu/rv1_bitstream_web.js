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

// =====================================================================
// 3. SPLITMIX64, FISHER-YATES HYPERPRIOR CIPHER & SIGN UNMASKING
// =====================================================================
function splitmix64Next(stateObj) {
  let z = (stateObj.x + 0x9e3779b97f4a7c15n) & MASK64;
  stateObj.x = z;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return (z ^ (z >> 31n)) & MASK64;
}

export function decryptHyperpriorSymbols(zEnc, C, hw, key32, frameId) {
  const msg = new Uint8Array(48);
  msg.set(key32.subarray(0, 32), 0);
  msg.set(ASCII_ENC.encode("|RV1_Z_FY|"), 32);
  let fid = BigInt(frameId);
  for (let i = 0; i < 6; i++) msg[42 + i] = Number((fid >> BigInt(8 * i)) & 0xffn);

  const seeds = shake256(msg, C * 16);
  const sdv = new DataView(seeds.buffer, seeds.byteOffset, seeds.byteLength);
  const zOut = new Int32Array(C * hw);
  const perm = new Int32Array(hw);
  const sg = new Int8Array(hw);

  for (let c = 0; c < C; c++) {
    const s0 = sdv.getBigUint64(c * 16, true);
    const s1 = sdv.getBigUint64(c * 16 + 8, true);
    const stObj = { x: (s0 ^ ((s1 * 0x9e3779b97f4a7c15n) & MASK64)) & MASK64 };

    for (let i = 0; i < hw; i++) perm[i] = i;
    for (let i = hw - 1; i > 0; i--) {
      const r = splitmix64Next(stObj) & 0xffffffffn;
      const j = Number((r * BigInt(i + 1)) >> 32n);
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }
    let i = 0;
    for (; i + 64 <= hw; i += 64) {
      const bits = splitmix64Next(stObj);
      for (let b = 0; b < 64; b++) sg[i + b] = (bits >> BigInt(b)) & 1n ? -1 : 1;
    }
    if (i < hw) {
      const bits = splitmix64Next(stObj);
      for (let b = 0; i + b < hw; b++) sg[i + b] = (bits >> BigInt(b)) & 1n ? -1 : 1;
    }
    const base = c * hw;
    for (let k = 0; k < hw; k++) {
      zOut[base + perm[k]] = zEnc[base + k] * sg[k];
    }
  }
  return zOut;
}

function applyStripeSignMask(data, offset, len, key32, nonceBig) {
  if (!key32) return;
  const kdv = new DataView(key32.buffer, key32.byteOffset, 16);
  const s0 = kdv.getBigUint64(0, true);
  const s1 = kdv.getBigUint64(8, true);
  const stObj = { x: (s0 ^ ((s1 * 0x9e3779b97f4a7c15n) & MASK64) ^ (nonceBig & MASK64)) & MASK64 };
  let i = 0;
  for (; i + 64 <= len; i += 64) {
    const bits = splitmix64Next(stObj);
    for (let b = 0; b < 64; b++) {
      const v = data[offset + i + b];
      if (v !== 0 && ((bits >> BigInt(b)) & 1n)) data[offset + i + b] = -v;
    }
  }
  if (i < len) {
    const bits = splitmix64Next(stObj);
    for (let b = 0; i + b < len; b++) {
      const v = data[offset + i + b];
      if (v !== 0 && ((bits >> BigInt(b)) & 1n)) data[offset + i + b] = -v;
    }
  }
}

function tileSignMask64(key32, frameNonceBig, c, ty0, tx0) {
  const kdv = new DataView(key32.buffer, key32.byteOffset, 16);
  const s0 = kdv.getBigUint64(0, true);
  const s1 = kdv.getBigUint64(8, true);
  const st =
    (s0 ^
      ((s1 * 0x9e3779b97f4a7c15n) & MASK64) ^
      (frameNonceBig & MASK64) ^
      ((BigInt(c) * 0x517cc1b727220a95n) & MASK64) ^
      ((BigInt(ty0) * 0xbf58476d1ce4e5b9n) & MASK64) ^
      ((BigInt(tx0) * 0x94d049bb133111ebn) & MASK64)) &
    MASK64;
  return splitmix64Next({ x: st });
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

  const seedBytes = shake256(concatBytes(kSteg, ASCII_ENC.encode("|RV1_STC_COPRIME|")), 8);
  const seedBig = new DataView(seedBytes.buffer).getBigUint64(0, false); // big-endian matching Python
  const stObj = { x: seedBig };
  const modN = BigInt(totalN);
  const start = splitmix64Next(stObj) % modN;
  let stride = (splitmix64Next(stObj) % modN) | 1n;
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
  for (let i = 0; i < sidx.length; i++) {
    const ls = Math.min(3.6, Math.max(-2.2, logS[i]));
    const idx = Math.floor((ls + 2.207274913) * 10.6848905 + 0.5);
    sidx[i] = idx < 0 ? 0 : idx > 63 ? 63 : idx;
  }
  return { mu, sidx };
}

function interpLogGainDec(bankTensor, qLevel, channels) {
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
// 7. FULL CLIENT ENTROPY + 3-WAVEFRONT SC-ChARM + WET-PAPER STC DECODE
// =====================================================================
export function decodeRv1EntropyAndStc(uint8Nal, clientWeights, options = {}) {
  const t0 = performance.now();
  const parsed = parseRv1Nal(uint8Nal);
  if (parsed.hasMotion) {
    throw new Error("Standalone browser demo currently decodes intra keyframes (.rv1 I-NAL)");
  }

  const masterSecret = options.masterSecretBytes || null;
  const expectedStcSignature = options.expectedStcSignatureBytes || null;
  const expectedProvenanceDigest = options.expectedProvenanceDigestBytes || null;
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
  const zWire = ransDecodeGaussianIdxMt(parsed.segHyper, zSidx, hyperCh * zHw);
  const zInt = subkeys ? decryptHyperpriorSymbols(zWire, hyperCh, zHw, subkeys.kEnc, parsed.frameIdx) : zWire;

  const zMean = clientWeights["z_mean"].data;
  const zHat = new Float32Array(hyperCh * zHw);
  for (let c = 0; c < hyperCh; c++) {
    const zm = zMean[c];
    const base = c * zHw;
    for (let i = 0; i < zHw; i++) zHat[base + i] = zInt[base + i] + zm;
  }

  // 2. Hyperprior Synthesis hyper.h_s: [64, H/64, W/64] -> [144, H/16, W/16]
  let h = conv3x3Dense(
    zHat, 64, 256, zH, zW,
    clientWeights["hyper.h_s.0.weight"].data,
    clientWeights["hyper.h_s.0.bias"].data
  );
  h = leakyReluInplace(pixelShuffle2x(h, 64, zH, zW), 0.2);
  let phi = conv3x3Dense(
    h, 64, 144 * 4, zH * 2, zW * 2,
    clientWeights["hyper.h_s.3.weight"].data,
    clientWeights["hyper.h_s.3.bias"].data
  );
  phi = pixelShuffle2x(phi, 144, zH * 2, zW * 2);

  // Fuse prior psi = prior_fuse([phi (144), zeros(48)]) -> [128, yH, yW]
  const phiPlusZero = new Float32Array((144 + 48) * yHw);
  phiPlusZero.set(phi, 0);
  const psi = conv1x1(
    phiPlusZero, 192, 128, yH, yW,
    clientWeights["context.prior_fuse.0.weight"].data,
    clientWeights["context.prior_fuse.0.bias"].data,
    1
  );

  // 3. 3-Wavefront SC-ChARM Spatial-Channel Context & Fused Checkerboard rANS
  const anchorDv = new DataView(parsed.segAnchor.buffer, parsed.segAnchor.byteOffset, parsed.segAnchor.byteLength);
  const lenWf1 = anchorDv.getUint32(0, true);
  const wf1Bytes = parsed.segAnchor.subarray(4, 4 + lenWf1);
  const wf2Bytes = parsed.segAnchor.subarray(4 + lenWf1);
  const wf3Bytes = parsed.segNonAnchor;

  const rBar96 = new Int32Array(latentCh * yHw);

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
  const { mu: muA1, sidx: sidxWf1 } = splitMuAndSigma(wf1Raw, hc, yHw);
  ransDecodeCheckerboardIdxMt(wf1Bytes, sidxWf1, hc, yH, yW, 0, signKey, frameNonceBig, rBar96, 0);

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
  ransDecodeCheckerboardIdxMt(wf2Bytes, sidxWf2, latentCh, yH, yW, 2, signKey, frameNonceBig, rBar96, 0);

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
  ransDecodeCheckerboardIdxMt(wf3Bytes, sidxWf3, hc, yH, yW, 1, signKey, frameNonceBig ^ WF3_NONCE_TAG, rBar96, hc);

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

  // 4. Segment 3 4:2:0 Luma Detail 2D-Context rANS + Wet-Paper STC Provenance Verification
  const tDet0 = performance.now();
  const halfH = parsed.padH >> 1;
  const halfW = parsed.padW >> 1;
  let qDetail = null;
  let stcExtracted = null;
  const computedDigest = computeProvenanceDigest(parsed, options.gopAnchorDigestBytes || null);
  let provenanceVerified = null;

  if (parsed.hasDetail) {
    qDetail = ransDecodeDetail2dMt(parsed.segDetail, 3, halfH, halfW, signKey, frameNonceBig);
    if (parsed.hasStc && subkeys) {
      stcExtracted = extractWetPaperStcSubbands(qDetail, halfH, halfW, subkeys.kSteg, parsed.stcPayloadLen);
      if (expectedStcSignature && expectedProvenanceDigest) {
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
  }
  const tDetailMs = performance.now() - tDet0;

  return {
    parsed,
    yHat,
    qDetail,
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

export function synthesizeAndReconstructCpu(yHat, qDetail, detailStep, padH, padW, origH, origW, clientWeights) {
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

  const h8 = h16 * 2;
  const w8 = w16 * 2;
  h = resBlockCpu(h, 64, h8, w8, clientWeights["decoder.res2a.dw.weight"].data, clientWeights["decoder.res2a.pw.weight"].data, clientWeights["decoder.res2a.pw.bias"].data);
  h = resBlockCpu(h, 64, h8, w8, clientWeights["decoder.res2b.dw.weight"].data, clientWeights["decoder.res2b.pw.weight"].data, clientWeights["decoder.res2b.pw.bias"].data);
  h = resBlockCpu(h, 64, h8, w8, clientWeights["decoder.res2c.dw.weight"].data, clientWeights["decoder.res2c.pw.weight"].data, clientWeights["decoder.res2c.pw.bias"].data);
  const bHat = pixelShuffle2x(
    conv1x1(h, 64, 48, h8, w8, clientWeights["decoder.up2.weight"].data, clientWeights["decoder.up2.bias"].data, 0),
    12, h8, w8
  );

  const h4 = padH >> 2;
  const w4 = padW >> 2;
  const hw4 = h4 * w4;
  for (let i = 0; i < hw4; i++) bHat[i] += 0.5; // I-frame neutral_base_prior on LL2_Y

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
  const lh1 = new Float32Array(3 * hw2);
  const hl1 = new Float32Array(3 * hw2);
  const hh1 = new Float32Array(3 * hw2);
  if (qDetail) {
    const sHH = detailStep * 1.35;
    for (let i = 0; i < hw2; i++) {
      lh1[i] = qDetail[i] * detailStep;
      hl1[i] = qDetail[hw2 + i] * detailStep;
      hh1[i] = qDetail[2 * hw2 + i] * sHH;
    }
  }
  const ycbcr = invLift1LevelCpu(ll1, lh1, hl1, hh1, h2, w2);

  const padHw = padH * padW;
  const rgba = new Uint8ClampedArray(origH * origW * 4);
  for (let y = 0; y < origH; y++) {
    for (let x = 0; x < origW; x++) {
      const idx = y * padW + x;
      const Y = ycbcr[idx];
      const Cb = ycbcr[padHw + idx];
      const Cr = ycbcr[2 * padHw + idx];
      const rRaw = Y + 1.5748 * Cr;
      const bRaw = Y + 1.8556 * Cb;
      const gRaw = (Y - 0.2126 * rRaw - 0.0722 * bRaw) / 0.7152;
      const dst = (y * origW + x) * 4;
      rgba[dst] = Math.round(Math.min(1.0, Math.max(0.0, rRaw)) * 255.0);
      rgba[dst + 1] = Math.round(Math.min(1.0, Math.max(0.0, gRaw)) * 255.0);
      rgba[dst + 2] = Math.round(Math.min(1.0, Math.max(0.0, bRaw)) * 255.0);
      rgba[dst + 3] = 255;
    }
  }
  return rgba;
}
