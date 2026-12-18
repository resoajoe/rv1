/**
 * Resoa-V1 (RV1) v1.6 Full-Stack WebGPU Compute + WASM SIMD Streaming Browser Decoder
 *
 * Executes real-time (< 30 ms/frame) end-to-end decoding of seekable `RV1V` multi-frame `.rv1`
 * video containers (8-bit BT.709 SDR & 10-bit BT.2020-PQ HDR) and standalone `RV1\0` NAL packets:
 *   1. Freestanding WebAssembly SIMD (`rv1_wasm_simd.wasm`):
 *      - NIST FIPS-203 ML-KEM-768 decapsulation & NIST FIPS-204 ML-DSA-65 public-key verification
 *        (interoperable bit-for-bit with OpenSSL 3.6+, verifying container-embedded 1,952 B public keys)
 *      - SHAKE-256 Fisher-Yates hyperprior decryption, 14-bit Gaussian/Checkerboard/0xD2-Detail rANS,
 *        and Wet-Paper Viterbi Syndrome-Trellis Code (h=7) blind syndrome extraction
 *   2. Full-Stack WebGPU WGSL Compute Pipeline (`rv1_decode.wgsl`):
 *      - Hyperprior `hyper.h_s`, Phase-Coherent Motion (`ms_stage1`, `ms_stage2`, `warp_refine`),
 *        `v1.6` DCVC-TCM Wavelet Feature Propagation (`tcm_ent_proj`, `tcm_base_head`), and
 *        3-Wavefront Dual-Slice `SC-ChARM` Spatial-Channel Context on GPU
 *      - 71,824-param (143.6 KB FP16) `LightweightSynthesisDecoder` + 1,428-param `CrossBandDetailPredictor`
 *      - Exact 2-Level Separable Inverse LeGall 5/3 Lifting DWT + BT.709 / BT.2020-PQ RGBA8 output
 *      - Pooled GPU workspace buffers + GPU-resident Ring-Buffer DPB (<= 3 active slots for GOP=32)
 *   3. Just-in-Time Streaming Generators (`decodeContainerStream`, `decodeUrlRangeStream`) with
 *      HTTP `Range` O(1) GOP seeking and automatic TypedArray CPU fallback when WebGPU is unavailable.
 */

import {
  CONTAINER_FLAG_10BIT_HDR,
  CONTAINER_FLAG_BT2020_PQ,
  Rv1WasmRuntime,
  bytesToHex,
  computeGopHopDepth,
  computePframeMerkleTag,
  computeProvenanceDigest,
  decodeRv1EntropyAndStc,
  decryptHyperpriorSymbols,
  deriveFrameStegKey,
  deriveGopSubkeys,
  extractWetPaperStcSubbands,
  getGopLastNeededMap,
  hexToBytes,
  interpLogGainDec,
  isGopReferenceFrame,
  loadClientWeights,
  parseRv1ContainerHeaderAndIndex,
  parseRv1Nal,
  quantizeContinuousLumaDetailJs,
  ransDecodeCheckerboardIdxMt,
  ransDecodeDetail2dMt,
  ransDecodeGaussianIdxMt,
  sigmaToScaleIdx,
  stripContainerDetailSfu,
  stripDetailLayerSfu,
  synthesizeAndReconstructCpu,
  unpackRv1Container,
} from "./rv1_bitstream_web.js";

const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const FLAG_DETAIL_INTER = 1 << 4;
const FLAG_DETAIL_FLOW_WARP = 1 << 5;
const WF3_NONCE_TAG = 0x3333333333333333n;

function _toBytes(val) {
  if (!val) return null;
  if (val instanceof Uint8Array) return val;
  if (typeof val === "string") return hexToBytes(val);
  return null;
}

function _bytesEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function _lookupPerGop(mapOrList, gopId, gopOrdinal) {
  if (!mapOrList) return null;
  if (mapOrList instanceof Map) {
    return mapOrList.get(gopId) ?? mapOrList.get(String(gopId)) ?? null;
  }
  if (Array.isArray(mapOrList)) {
    return gopOrdinal < mapOrList.length ? mapOrList[gopOrdinal] : null;
  }
  if (typeof mapOrList === "object" && !(mapOrList instanceof Uint8Array)) {
    return mapOrList[gopId] ?? mapOrList[String(gopId)] ?? null;
  }
  return null;
}

function _f32ToU32Bits(val) {
  const f = new Float32Array(1);
  f[0] = val;
  return new Uint32Array(f.buffer)[0];
}

export class Rv1WebGpuDecoder {
  constructor(device, adapterLabel, pipelines, clientWeights, gpuWeights, wasm = null) {
    this.device = device;
    this.adapterLabel = adapterLabel;
    this.pipelines = pipelines;
    this.clientWeights = clientWeights;
    this.gpuWeights = gpuWeights;
    this.wasm = wasm;
    this._ws = null; // Pooled GPU workspace keyed by `${padH}x${padW}x${origH}x${origW}`
  }

  static async create(wgslUrl, clientWeightsBinUrl, clientManifestUrl, options = {}) {
    const defaultWasmUrl =
      options.wasmUrl !== undefined
        ? options.wasmUrl
        : typeof wgslUrl === "string"
          ? wgslUrl.replace(/[^/]+$/, "rv1_wasm_simd.wasm")
          : null;

    const wasmPromise =
      options.disableWasm || !defaultWasmUrl
        ? Promise.resolve(null)
        : Rv1WasmRuntime.load(defaultWasmUrl).catch((err) => {
            console.warn("[RV1 WASM SIMD] Falling back to pure-JS entropy/PQC:", err);
            return null;
          });

    const [wgslCode, binData, manifest, wasm] = await Promise.all([
      fetch(wgslUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to load WGSL (${r.status})`);
        return r.text();
      }),
      fetch(clientWeightsBinUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to load client weights (${r.status})`);
        return r.arrayBuffer();
      }),
      fetch(clientManifestUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to load weight manifest (${r.status})`);
        return r.json();
      }),
      wasmPromise,
    ]);

    const clientWeights = loadClientWeights(binData, manifest);

    if (!options.forceCpu && typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (adapter) {
          const device = await adapter.requestDevice();
          const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
          const adapterLabel =
            [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "WebGPU Hardware Adapter";

          const shaderModule = device.createShaderModule({ code: wgslCode });
          const mkPipe = (entryPoint) =>
            device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint },
            });

          const pipelines = {
            dw3x3: mkPipe("depthwise_conv3x3_gelu"),
            dwGen: mkPipe("depthwise_conv_general"),
            conv3x3: mkPipe("dense_conv3x3_stride"),
            pw1x1: mkPipe("pointwise_conv1x1_add"),
            pw1x1Cat2: mkPipe("pointwise_conv1x1_concat2"),
            pw1x1Cat3: mkPipe("pointwise_conv1x1_concat3"),
            ps2x: mkPipe("pixel_shuffle_2x"),
            flowUp2x: mkPipe("upsample_flow_2x_align_corners"),
            flowDown4x: mkPipe("downsample_flow_4x_tcm"),
            warpLatent: mkPipe("warp_latent_border"),
            warpLatentMultiGroup: mkPipe("warp_latent_multigroup"),
            fwdDwt53: mkPipe("forward_dwt53_stride2"),
            fuseAlpha: mkPipe("fuse_alpha_bpred"),
            warpYFull: mkPipe("warp_y_plane_fullres"),
            fwdLiftH: mkPipe("forward_lift1_luma_horiz"),
            fwdLiftV: mkPipe("forward_lift1_luma_vert"),
            packSidx: mkPipe("pack_sidx_u32"),
            charmWf1: mkPipe("charm_update_wf1"),
            charmWf2: mkPipe("charm_update_wf2"),
            charmYHat: mkPipe("charm_assemble_yhat"),
            composeDet: mkPipe("compose_luma_detail_and_dpb"),
            idwtV: mkPipe("inverse_lifting_dwt_vertical"),
            idwtH: mkPipe("inverse_lifting_dwt_horizontal"),
            ycbcr2rgba: mkPipe("ycbcr_to_rgba8"),
          };

          const mkStaticBuf = (f32) => {
            const byteLen = Math.max(16, Math.ceil(f32.byteLength / 4) * 4);
            const buf = device.createBuffer({
              size: byteLen,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(buf, 0, f32.buffer, f32.byteOffset, f32.byteLength);
            return buf;
          };

          const gpuWeights = {
            dummy: mkStaticBuf(new Float32Array(16)),
          };
          for (const [name, tensor] of Object.entries(clientWeights)) {
            gpuWeights[name] = mkStaticBuf(tensor.data);
          }
          return new Rv1WebGpuDecoder(device, adapterLabel, pipelines, clientWeights, gpuWeights, wasm);
        }
      } catch (err) {
        console.warn("[RV1 WebGPU] Falling back to TypedArray CPU synthesis:", err);
      }
    }
    return new Rv1WebGpuDecoder(null, "TypedArray CPU Fallback", null, clientWeights, null, wasm);
  }

  _destroyWorkspace() {
    if (!this._ws) return;
    for (const b of this._ws.allBuffers) {
      if (b) b.destroy();
    }
    this._ws = null;
  }

  _createGpuDpbSlot(padH, padW) {
    const dev = this.device;
    const h8 = padH >> 3;
    const w8 = padW >> 3;
    const h2 = padH >> 1;
    const w2 = padW >> 1;
    const mk = (numF32) =>
      dev.createBuffer({
        size: Math.max(16, numF32 * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
    return {
      bufLL1: mk(3 * h2 * w2),
      bufFHat: mk(48 * h8 * w8),
      bufYCbCr: mk(3 * padH * padW),
      bufQDetailDpb: mk(3 * h2 * w2),
      destroy() {
        this.bufLL1.destroy();
        this.bufFHat.destroy();
        this.bufYCbCr.destroy();
        this.bufQDetailDpb.destroy();
      },
    };
  }

  _ensureGpuWorkspace(padH, padW, origH, origW) {
    const key = `${padH}x${padW}x${origH}x${origW}`;
    if (this._ws && this._ws.key === key) return this._ws;
    this._destroyWorkspace();

    const dev = this.device;
    const zH = padH >> 6;
    const zW = padW >> 6;
    const vH = padH >> 5;
    const vW = padW >> 5;
    const yH = padH >> 4;
    const yW = padW >> 4;
    const yHw = yH * yW;
    const h8 = padH >> 3;
    const w8 = padW >> 3;
    const hw8 = h8 * w8;
    const h4 = padH >> 2;
    const w4 = padW >> 2;
    const hw4 = h4 * w4;
    const h2 = padH >> 1;
    const w2 = padW >> 1;
    const hw2 = h2 * w2;

    const allBuffers = [];
    const mkStorage = (numF32, extraUsage = 0) => {
      const b = dev.createBuffer({
        size: Math.max(16, numF32 * 4),
        usage: GPUBufferUsage.STORAGE | extraUsage,
      });
      allBuffers.push(b);
      return b;
    };
    const mkRead = (byteLen) => {
      const aligned = Math.max(16, Math.ceil(byteLen / 4) * 4);
      const b = dev.createBuffer({
        size: aligned,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      allBuffers.push(b);
      return b;
    };

    const zero48 = new Float32Array(48 * yHw);
    const bufZero48 = mkStorage(48 * yHw, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufZero48, 0, zero48);

    const neutralPred = new Float32Array(12 * hw4);
    neutralPred.fill(0.5, 0, hw4);
    const bufNeutralPred = mkStorage(12 * hw4, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufNeutralPred, 0, neutralPred);

    const zeroBand3 = new Float32Array(3 * hw2);
    const bufLH1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    const bufHL1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    const bufHH1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufLH1, 0, zeroBand3);
    dev.queue.writeBuffer(bufHL1, 0, zeroBand3);
    dev.queue.writeBuffer(bufHH1, 0, zeroBand3);

    const MAX_PASSES = 96;
    const uStaging = new Uint32Array((MAX_PASSES * UNIFORM_STRIDE) / 4);
    const uniformBuf = dev.createBuffer({
      size: uStaging.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    allBuffers.push(uniformBuf);

    const sidx1Bytes = Math.ceil((48 * yHw) / 4) * 4;
    const sidx2Bytes = Math.ceil((96 * yHw) / 4) * 4;
    const rgbaByteLen = origH * origW * 4;

    const ws = {
      key,
      allBuffers,
      uStaging,
      uniformBuf,
      sidx1Bytes,
      sidx2Bytes,
      rgbaByteLen,
      // Hyperprior & Motion
      bufZHat: mkStorage(64 * zH * zW, GPUBufferUsage.COPY_DST),
      bufHyperUp1: mkStorage(256 * zH * zW),
      bufHyperH32: mkStorage(64 * vH * vW),
      bufHyperUp2: mkStorage(576 * vH * vW),
      bufPhi: mkStorage(144 * yHw),

      bufVHat: mkStorage(32 * vH * vW, GPUBufferUsage.COPY_DST),
      bufMotUp1: mkStorage(256 * vH * vW),
      bufMotH16: mkStorage(64 * yHw),
      bufMotH16Tmp: mkStorage(64 * yHw),
      bufMotUp2: mkStorage(192 * yHw),
      bufMotH8: mkStorage(48 * hw8),
      bufMotRawUp: mkStorage(104 * hw8),
      bufMotRaw: mkStorage(26 * hw4),
      bufFlowHalf: mkStorage(2 * hw2),
      bufFlowH8: mkStorage(2 * hw8),
      bufFWarpH8: mkStorage(48 * hw8, GPUBufferUsage.COPY_DST),
      bufTcmEntMid: mkStorage(32 * yHw),
      bufTcmBaseA: mkStorage(48 * hw8),
      bufTcmBaseTmp: mkStorage(48 * hw8),
      bufTcmBaseUp: mkStorage(48 * hw8),

      bufLL1Warped: mkStorage(3 * hw2),
      bufBWarp: mkStorage(12 * hw4),
      bufWrA: mkStorage(24 * hw4),
      bufWrTmp: mkStorage(24 * hw4),
      bufBPred: mkStorage(12 * hw4, GPUBufferUsage.COPY_DST),
      bufNeutralPred,

      bufWarpedY: mkStorage(padH * padW),
      bufLiftMid: mkStorage(2 * padH * w2),
      bufWarpPred3: mkStorage(3 * hw2, GPUBufferUsage.COPY_DST),

      // External CPU-ref fallback upload buffers (when decodeNal is called outside container DPB)
      bufExtLL1Ref: mkStorage(3 * hw2, GPUBufferUsage.COPY_DST),
      bufExtFHatRef: mkStorage(48 * hw8, GPUBufferUsage.COPY_DST),
      bufExtYCbCrRef: mkStorage(3 * padH * padW, GPUBufferUsage.COPY_DST),
      bufExtQDetRef: mkStorage(3 * hw2, GPUBufferUsage.COPY_DST),

      // 3-Wavefront SC-ChARM
      bufZero48,
      bufPsi: mkStorage(128 * yHw),
      bufChH128A: mkStorage(128 * yHw),
      bufChH128B: mkStorage(128 * yHw),
      bufWf1Raw: mkStorage(96 * yHw),
      bufWf2ARaw: mkStorage(96 * yHw),
      bufWf2BRaw: mkStorage(96 * yHw),
      bufWf3Raw: mkStorage(96 * yHw),

      bufSidx1: dev.createBuffer({
        size: sidx1Bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
      bufSidx2: dev.createBuffer({
        size: sidx2Bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
      bufSidx3: dev.createBuffer({
        size: sidx1Bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
      bufReadSidx1: mkRead(sidx1Bytes),
      bufReadSidx2: mkRead(sidx2Bytes),
      bufReadSidx3: mkRead(sidx1Bytes),

      bufRBar48: mkStorage(48 * yHw, GPUBufferUsage.COPY_DST),
      bufRBar96: mkStorage(96 * yHw, GPUBufferUsage.COPY_DST),
      bufRaEven: mkStorage(48 * yHw),
      bufDw48A: mkStorage(48 * yHw),
      bufDw48B: mkStorage(48 * yHw),
      bufCtx96A: mkStorage(96 * yHw),
      bufCtx96B: mkStorage(96 * yHw),
      bufRaFullRbEven: mkStorage(96 * yHw),
      bufGDec: mkStorage(128, GPUBufferUsage.COPY_DST),
      bufYHat: mkStorage(128 * yHw, GPUBufferUsage.COPY_DST),

      // Synthesis + Detail Prior + 2-Level 5/3 iDWT + RGBA8
      bufH16A: mkStorage(128 * yHw),
      bufH16Tmp: mkStorage(128 * yHw),
      bufUp1: mkStorage(384 * yHw),
      bufH8A: mkStorage(96 * hw8, GPUBufferUsage.COPY_SRC),
      bufH8Tmp: mkStorage(96 * hw8),
      bufUp2: mkStorage(48 * hw8),
      bufBHat: mkStorage(12 * hw4),

      bufDetF: mkStorage(32 * hw4),
      bufDetTmp: mkStorage(32 * hw4),
      bufDetUp: mkStorage(12 * hw4),
      bufDBasePred3: mkStorage(3 * hw2),
      bufQWireF32: mkStorage(3 * hw2, GPUBufferUsage.COPY_DST),
      bufDetCompose6: mkStorage(6 * hw2, GPUBufferUsage.COPY_SRC),

      bufLH1,
      bufHL1,
      bufHH1,
      bufSw2: mkStorage(3 * h2 * w4),
      bufDw2: mkStorage(3 * h2 * w4),
      bufLL1: mkStorage(3 * hw2, GPUBufferUsage.COPY_SRC),
      bufSw1: mkStorage(3 * padH * w2),
      bufDw1: mkStorage(3 * padH * w2),
      bufYCbCr: mkStorage(3 * padH * padW, GPUBufferUsage.COPY_SRC),

      bufRgba: dev.createBuffer({
        size: rgbaByteLen,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
      bufReadRgba: mkRead(rgbaByteLen),
    };
    ws.allBuffers.push(ws.bufSidx1, ws.bufSidx2, ws.bufSidx3, ws.bufRgba);
    this._ws = ws;
    return ws;
  }

  async decodeNal(uint8Nal, options = {}) {
    const tTotal0 = performance.now();
    const activeNal = options.sfuDropDetail ? stripDetailLayerSfu(uint8Nal) : uint8Nal;
    const wasm = options.wasm !== undefined ? options.wasm : this.wasm;

    if (!this.device) {
      const ent = decodeRv1EntropyAndStc(activeNal, this.clientWeights, { ...options, wasm });
      const { parsed, yHat, bPred, qDetail, warpPred3, isDetailInter, isFlowWarpedDetail } = ent;
      const needRefs = Boolean(options.returnRefs);
      const tSynth0 = performance.now();
      const cpuRes = synthesizeAndReconstructCpu(
        yHat,
        qDetail,
        parsed.detailStep,
        parsed.padH,
        parsed.padW,
        parsed.height,
        parsed.width,
        this.clientWeights,
        {
          bPred,
          warpPred3,
          isDetailInter,
          isFlowWarpedDetail,
          returnRefs: true,
          colorSpace: options.colorSpace || "bt709",
          bitDepth: options.bitDepth || 8,
          toneMapPqHdr: Boolean(options.toneMapPqHdr),
        }
      );
      const synthIdwtMs = performance.now() - tSynth0;
      return {
        backend: wasm ? "CPU TypedArray + WASM SIMD" : "CPU TypedArray Fallback",
        wasmAccelerated: Boolean(wasm),
        adapterLabel: this.adapterLabel,
        rgba: cpuRes.rgba,
        rgba10: cpuRes.rgba10 || null,
        ll1Ref: needRefs ? cpuRes.ll1 : null,
        fRefHat: needRefs ? cpuRes.fHat : null,
        ycbcrRef: needRefs ? cpuRes.ycbcr : null,
        qDetailDpb: needRefs ? cpuRes.qDetailDpb : null,
        width: parsed.width,
        height: parsed.height,
        nalBytes: activeNal.length,
        parsed,
        provenanceVerified: ent.provenanceVerified,
        pqcPublicKeyVerified: Boolean(wasm && options.dsaPublicKeyBytes && ent.stcExtracted?.length === 3309 && ent.provenanceVerified),
        computedDigest: ent.computedDigest,
        computedDigestHex: bytesToHex(ent.computedDigest),
        stcSignatureBytes: ent.stcExtracted ? ent.stcExtracted.length : 0,
        timings: {
          ...ent.timings,
          gpuSynthesisAndIdwtMs: synthIdwtMs,
          totalMs: performance.now() - tTotal0,
        },
      };
    }

    if (this.gpuWeights && this.gpuWeights["context.sp0.0.weight"]) {
      return await this._decodeNalV4WebGpu(activeNal, options, wasm, tTotal0);
    }
    return await this._decodeNalFullWebGpu(activeNal, options, wasm, tTotal0);
  }

  async _decodeNalV4WebGpu(activeNal, options, wasm, tTotal0) {
    const dev = this.device;
    const w = this.gpuWeights;
    const p = this.pipelines;
    const cw = this.clientWeights;

    // 1. Exact IEEE-754 + WASM SIMD 5-Wavefront SC-ChARM-4G Entropy, Motion, PQC & Wet-Paper STC
    const ent = decodeRv1EntropyAndStc(activeNal, cw, {
      masterSecretBytes: _toBytes(options.masterSecretBytes),
      dsaPublicKeyBytes: _toBytes(options.dsaPublicKeyBytes),
      expectedStcSignatureBytes: _toBytes(options.expectedStcSignatureBytes),
      expectedProvenanceDigestBytes: _toBytes(options.expectedProvenanceDigestBytes),
      gopAnchorDigestBytes: _toBytes(options.gopAnchorDigestBytes),
      refFrameDigestBytes: _toBytes(options.refFrameDigestBytes),
      ll1Ref: options.ll1Ref || null,
      fRefHat: options.fRefHat || null,
      qDetailRef: options.qDetailRef || null,
      ycbcrRef: options.ycbcrRef || null,
      wasm,
    });
    const parsed = ent.parsed;
    const padH = parsed.padH, padW = parsed.padW, origH = parsed.height, origW = parsed.width;
    const ws = this._ensureGpuWorkspace(padH, padW, origH, origW);

    const yH = padH >> 4, yW = padW >> 4;
    const h8 = padH >> 3, w8 = padW >> 3, hw8 = h8 * w8;
    const h4 = padH >> 2, w4 = padW >> 2, hw4 = h4 * w4;
    const h2 = padH >> 1, w2 = padW >> 1, hw2 = h2 * w2;
    const decC16 = cw["decoder.in_proj.weight"].shape[0];
    const decC8 = cw["decoder.res2a.dw.weight"].shape[0];
    const tcmCh = cw["motion.tcm_base_head.0.weight"] ? cw["motion.tcm_base_head.0.weight"].shape[0] : 48;
    const detCh = cw["detail_predictor.in_proj.weight"] ? cw["detail_predictor.in_proj.weight"].shape[0] : 32;

    const tGpu0 = performance.now();
    dev.queue.writeBuffer(ws.bufYHat, 0, ent.yHat);
    const isPFrame = Boolean(ent.bPred);
    if (isPFrame) dev.queue.writeBuffer(ws.bufBPred, 0, ent.bPred);
    const hasTcm = Boolean(ent.fWarpH8 && w["decoder.tcm_synth_fuse.weight"]);
    if (hasTcm) dev.queue.writeBuffer(ws.bufFWarpH8, 0, ent.fWarpH8);
    if (ent.qDetail) dev.queue.writeBuffer(ws.bufQWireF32, 0, Float32Array.from(ent.qDetail));
    if (ent.warpPred3) dev.queue.writeBuffer(ws.bufWarpPred3, 0, ent.warpPred3);

    let passIdx = 0;
    const uStaging = ws.uStaging;
    const allocU = (inW, inH, inCh, outCh, addRes = 0, applyGelu = 0, outW = 0, outH = 0) => {
      const idx = passIdx++;
      const off = (idx * UNIFORM_STRIDE) / 4;
      uStaging[off + 0] = inW >>> 0;
      uStaging[off + 1] = inH >>> 0;
      uStaging[off + 2] = inCh >>> 0;
      uStaging[off + 3] = outCh >>> 0;
      uStaging[off + 4] = addRes >>> 0;
      uStaging[off + 5] = applyGelu >>> 0;
      uStaging[off + 6] = outW >>> 0;
      uStaging[off + 7] = outH >>> 0;
      return { buffer: ws.uniformBuf, offset: idx * UNIFORM_STRIDE, size: 32 };
    };
    const addPw = (list, inBuf, wName, bName, outBuf, inW, inH, inCh, outCh, addRes = 0, actMode = 0) => {
      const u = allocU(inW, inH, inCh, outCh, addRes, actMode);
      const bg = dev.createBindGroup({
        layout: p.pw1x1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 3, resource: { buffer: w[bName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.pw1x1, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };
    const addPwCat2 = (list, inBuf1, inCh1, inBuf2, inCh2, in2OffCh, wName, bName, outBuf, inW, inH, outCh, actMode = 0) => {
      const u = allocU(inW, inH, inCh1, outCh, in2OffCh, actMode, inCh2, 0);
      const bg = dev.createBindGroup({
        layout: p.pw1x1Cat2.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf1 } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 3, resource: { buffer: w[bName] } },
          { binding: 4, resource: { buffer: outBuf } },
          { binding: 6, resource: { buffer: inBuf2 } },
        ],
      });
      list.push({ pipe: p.pw1x1Cat2, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };
    const addDw3x3Gelu = (list, inBuf, wName, outBuf, inW, inH, ch) => {
      const u = allocU(inW, inH, ch, ch, 0, 1);
      const bg = dev.createBindGroup({
        layout: p.dw3x3.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.dw3x3, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: ch });
    };
    const addResBlock = (list, bufMain, bufTmp, prefix, inW, inH, ch) => {
      addDw3x3Gelu(list, bufMain, `${prefix}.dw.weight`, bufTmp, inW, inH, ch);
      addPw(list, bufTmp, `${prefix}.pw.weight`, `${prefix}.pw.bias`, bufMain, inW, inH, ch, ch, 1, 0);
    };
    const addPs2x = (list, inBuf, outBuf, inW, inH, outCh, resMode = 0, resBuf = null, actMode = 0) => {
      const u = allocU(inW, inH, outCh * 4, outCh, resMode, actMode);
      const bg = dev.createBindGroup({
        layout: p.ps2x.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 4, resource: { buffer: outBuf } },
          { binding: 6, resource: { buffer: resBuf || w.dummy } },
        ],
      });
      list.push({ pipe: p.ps2x, bg, gx: Math.ceil((inW * 2) / 16), gy: Math.ceil((inH * 2) / 16), gz: outCh });
    };
    const addIdwt = (list, pipe, lowRes, highRes, outBuf, inW, inH, dispW, dispH) => {
      const u = allocU(inW, inH, 3, 3);
      const bg = dev.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: lowRes },
          { binding: 2, resource: highRes },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe, bg, gx: Math.ceil(dispW / 16), gy: Math.ceil(dispH / 16), gz: 3 });
    };

    const subA = [];
    addPw(subA, ws.bufYHat, "decoder.in_proj.weight", "decoder.in_proj.bias", ws.bufH16A, yW, yH, decC16, decC16, 0, 1);
    addResBlock(subA, ws.bufH16A, ws.bufH16Tmp, "decoder.res1a", yW, yH, decC16);
    addResBlock(subA, ws.bufH16A, ws.bufH16Tmp, "decoder.res1b", yW, yH, decC16);
    if (w["decoder.res1c.dw.weight"]) addResBlock(subA, ws.bufH16A, ws.bufH16Tmp, "decoder.res1c", yW, yH, decC16);
    addPw(subA, ws.bufH16A, "decoder.up1.weight", "decoder.up1.bias", ws.bufUp1, yW, yH, decC16, decC8 * 4, 0, 0);
    addPs2x(subA, ws.bufUp1, ws.bufH8A, yW, yH, decC8, 0, null, 0);
    if (hasTcm) addPw(subA, ws.bufFWarpH8, "decoder.tcm_synth_fuse.weight", "decoder.tcm_synth_fuse.bias", ws.bufH8A, w8, h8, tcmCh, decC8, 1, 0);
    addResBlock(subA, ws.bufH8A, ws.bufH8Tmp, "decoder.res2a", w8, h8, decC8);
    addResBlock(subA, ws.bufH8A, ws.bufH8Tmp, "decoder.res2b", w8, h8, decC8);
    addPw(subA, ws.bufH8A, "decoder.up2.weight", "decoder.up2.bias", ws.bufUp2, w8, h8, decC8, 48, 0, 0);
    addPs2x(subA, ws.bufUp2, ws.bufBHat, w8, h8, 12, isPFrame ? 2 : 1, isPFrame ? ws.bufBPred : null, 0);
    if (w["post_fuse.0.weight"]) {
      addPwCat2(subA, ws.bufBHat, 12, isPFrame ? ws.bufBPred : ws.bufNeutralPred, 12, 0, "post_fuse.0.weight", "post_fuse.0.bias", ws.bufWrA, w4, h4, 16, 1);
      addDw3x3Gelu(subA, ws.bufWrA, "post_fuse.2.weight", ws.bufWrTmp, w4, h4, 16);
      addPw(subA, ws.bufWrTmp, "post_fuse.4.weight", "post_fuse.4.bias", ws.bufBHat, w4, h4, 16, 12, 1, 0);
    }

    const hasDetailStream = Boolean(ent.qDetail);
    const runDetailPrior = Boolean(w["detail_predictor.in_proj.weight"] && (!hasDetailStream || !ent.isDetailInter));
    if (runDetailPrior) {
      addPw(subA, ws.bufBHat, "detail_predictor.in_proj.weight", "detail_predictor.in_proj.bias", ws.bufDetF, w4, h4, 12, detCh, 0, 1);
      addResBlock(subA, ws.bufDetF, ws.bufDetTmp, "detail_predictor.res1", w4, h4, detCh);
      addResBlock(subA, ws.bufDetF, ws.bufDetTmp, "detail_predictor.res2", w4, h4, detCh);
      addPw(subA, ws.bufDetF, "detail_predictor.out_proj.weight", "detail_predictor.out_proj.bias", ws.bufDetUp, w4, h4, detCh, 12, 0, 0);
      addPs2x(subA, ws.bufDetUp, ws.bufDBasePred3, w4, h4, 3, 0, null, 0);
    }

    let detComposeMode = 0;
    if (!hasDetailStream) detComposeMode = runDetailPrior ? 2 : 0;
    else if (ent.isDetailInter && ent.isFlowWarpedDetail && ent.warpPred3) detComposeMode = 3;
    else if (!ent.isDetailInter && ent.isFlowWarpedDetail && ent.warpPred3 && runDetailPrior) detComposeMode = 4;
    else if (runDetailPrior) detComposeMode = 2;

    {
      const stepBits = _f32ToU32Bits(parsed.detailStep);
      const u = allocU(hw2, 3, 3, 6, detComposeMode, hasDetailStream ? 1 : 0, stepBits, 0);
      const bg = dev.createBindGroup({
        layout: p.composeDet.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufQWireF32 } },
          { binding: 2, resource: { buffer: runDetailPrior ? ws.bufDBasePred3 : w.dummy } },
          { binding: 4, resource: { buffer: ws.bufDetCompose6 } },
          { binding: 6, resource: { buffer: ent.warpPred3 ? ws.bufWarpPred3 : w.dummy } },
          { binding: 7, resource: { buffer: w.dummy } },
        ],
      });
      subA.push({ pipe: p.composeDet, bg, gx: Math.ceil(hw2 / 64), gy: 3, gz: 1 });
    }

    const subBytes4 = 3 * hw4 * 4;
    addIdwt(subA, p.idwtV, { buffer: ws.bufBHat, offset: 0, size: subBytes4 }, { buffer: ws.bufBHat, offset: subBytes4, size: subBytes4 }, ws.bufSw2, w4, h4, w4, h4);
    addIdwt(subA, p.idwtV, { buffer: ws.bufBHat, offset: 2 * subBytes4, size: subBytes4 }, { buffer: ws.bufBHat, offset: 3 * subBytes4, size: subBytes4 }, ws.bufDw2, w4, h4, w4, h4);
    addIdwt(subA, p.idwtH, { buffer: ws.bufSw2 }, { buffer: ws.bufDw2 }, ws.bufLL1, w4, h2, w4, h2);

    const subB = [];
    addIdwt(subB, p.idwtV, { buffer: ws.bufLL1 }, { buffer: ws.bufLH1 }, ws.bufSw1, w2, h2, w2, h2);
    addIdwt(subB, p.idwtV, { buffer: ws.bufHL1 }, { buffer: ws.bufHH1 }, ws.bufDw1, w2, h2, w2, h2);
    addIdwt(subB, p.idwtH, { buffer: ws.bufSw1 }, { buffer: ws.bufDw1 }, ws.bufYCbCr, w2, padH, w2, padH);
    {
      const u = allocU(padW, padH, 3, 4, options.colorSpace === "bt2020" ? 1 : 0, options.toneMapPqHdr ? 1 : 0, origW, origH);
      const bg = dev.createBindGroup({
        layout: p.ycbcr2rgba.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufYCbCr } },
          { binding: 5, resource: { buffer: ws.bufRgba } },
        ],
      });
      subB.push({ pipe: p.ycbcr2rgba, bg, gx: Math.ceil(origW / 16), gy: Math.ceil(origH / 16), gz: 1 });
    }

    const needRefs = Boolean(options.returnRefs);
    const ll1ByteLen = 3 * hw2 * 4, fHatByteLen = tcmCh * hw8 * 4, ycbcrByteLen = 3 * padH * padW * 4, lumaPlaneBytes = hw2 * 4;
    const tmpLL1 = needRefs ? dev.createBuffer({ size: ll1ByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const tmpFHat = needRefs ? dev.createBuffer({ size: fHatByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const tmpYCbCr = needRefs ? dev.createBuffer({ size: ycbcrByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const tmpQDet = needRefs ? dev.createBuffer({ size: ll1ByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;

    dev.queue.writeBuffer(ws.uniformBuf, 0, uStaging.buffer, 0, passIdx * UNIFORM_STRIDE);
    const enc = dev.createCommandEncoder();
    for (const d of subA) { const ps = enc.beginComputePass(); ps.setPipeline(d.pipe); ps.setBindGroup(0, d.bg); ps.dispatchWorkgroups(d.gx, d.gy, d.gz); ps.end(); }
    enc.copyBufferToBuffer(ws.bufDetCompose6, 0, ws.bufLH1, 0, lumaPlaneBytes);
    enc.copyBufferToBuffer(ws.bufDetCompose6, lumaPlaneBytes, ws.bufHL1, 0, lumaPlaneBytes);
    enc.copyBufferToBuffer(ws.bufDetCompose6, 2 * lumaPlaneBytes, ws.bufHH1, 0, lumaPlaneBytes);
    for (const d of subB) { const ps = enc.beginComputePass(); ps.setPipeline(d.pipe); ps.setBindGroup(0, d.bg); ps.dispatchWorkgroups(d.gx, d.gy, d.gz); ps.end(); }
    enc.copyBufferToBuffer(ws.bufRgba, 0, ws.bufReadRgba, 0, ws.rgbaByteLen);
    if (needRefs) {
      enc.copyBufferToBuffer(ws.bufLL1, 0, tmpLL1, 0, ll1ByteLen);
      enc.copyBufferToBuffer(ws.bufH8A, 0, tmpFHat, 0, fHatByteLen);
      enc.copyBufferToBuffer(ws.bufYCbCr, 0, tmpYCbCr, 0, ycbcrByteLen);
      enc.copyBufferToBuffer(ws.bufDetCompose6, ll1ByteLen, tmpQDet, 0, ll1ByteLen);
    }
    dev.queue.submit([enc.finish()]);

    const maps = [ws.bufReadRgba.mapAsync(GPUMapMode.READ)];
    if (needRefs) maps.push(tmpLL1.mapAsync(GPUMapMode.READ), tmpFHat.mapAsync(GPUMapMode.READ), tmpYCbCr.mapAsync(GPUMapMode.READ), tmpQDet.mapAsync(GPUMapMode.READ));
    await Promise.all(maps);
    const rgba = new Uint8ClampedArray(ws.bufReadRgba.getMappedRange(), 0, ws.rgbaByteLen).slice();
    ws.bufReadRgba.unmap();
    let ll1Ref = null, fRefHat = null, ycbcrRef = null, qDetailDpb = null;
    if (needRefs) {
      ll1Ref = new Float32Array(tmpLL1.getMappedRange()).slice(); tmpLL1.unmap(); tmpLL1.destroy();
      fRefHat = new Float32Array(tmpFHat.getMappedRange()).slice(); tmpFHat.unmap(); tmpFHat.destroy();
      ycbcrRef = new Float32Array(tmpYCbCr.getMappedRange()).slice(); tmpYCbCr.unmap(); tmpYCbCr.destroy();
      const qf = new Float32Array(tmpQDet.getMappedRange()); qDetailDpb = Int32Array.from(qf, (v) => Math.round(v)); tmpQDet.unmap(); tmpQDet.destroy();
    }
    return {
      backend: wasm ? "WebGPU Compute (WGSL) + WASM SIMD" : "WebGPU Compute (WGSL)",
      wasmAccelerated: Boolean(wasm),
      adapterLabel: this.adapterLabel,
      rgba,
      rgba10: null,
      ll1Ref,
      fRefHat,
      ycbcrRef,
      qDetailDpb,
      width: origW,
      height: origH,
      nalBytes: activeNal.length,
      parsed,
      provenanceVerified: ent.provenanceVerified,
      pqcPublicKeyVerified: Boolean(wasm && options.dsaPublicKeyBytes && ent.stcExtracted?.length === 3309 && ent.provenanceVerified),
      computedDigest: ent.computedDigest,
      computedDigestHex: bytesToHex(ent.computedDigest),
      stcSignatureBytes: ent.stcExtracted ? ent.stcExtracted.length : 0,
      timings: {
        ...ent.timings,
        gpuSynthesisAndIdwtMs: performance.now() - tGpu0,
        totalMs: performance.now() - tTotal0,
      },
    };
  }

  async _decodeNalFullWebGpu(activeNal, options, wasm, tTotal0) {
    const tEnt0 = performance.now();
    const parsed = parseRv1Nal(activeNal);
    const dev = this.device;
    const w = this.gpuWeights;
    const p = this.pipelines;
    const cw = this.clientWeights;

    const padH = parsed.padH;
    const padW = parsed.padW;
    const origH = parsed.height;
    const origW = parsed.width;
    const ws = this._ensureGpuWorkspace(padH, padW, origH, origW);

    const zH = padH >> 6;
    const zW = padW >> 6;
    const zHw = zH * zW;
    const vH = padH >> 5;
    const vW = padW >> 5;
    const vHw = vH * vW;
    const yH = padH >> 4;
    const yW = padW >> 4;
    const yHw = yH * yW;
    const h8 = padH >> 3;
    const w8 = padW >> 3;
    const hw8 = h8 * w8;
    const h4 = padH >> 2;
    const w4 = padW >> 2;
    const hw4 = h4 * w4;
    const h2 = padH >> 1;
    const w2 = padW >> 1;
    const hw2 = h2 * w2;
    const hc = 48;
    const latentCh = 96;

    const masterSecret = _toBytes(options.masterSecretBytes);
    const dsaPublicKey = _toBytes(options.dsaPublicKeyBytes);
    const expectedStcSignature = _toBytes(options.expectedStcSignatureBytes);
    const expectedProvenanceDigest = _toBytes(options.expectedProvenanceDigestBytes);
    const gopAnchorDigest = _toBytes(options.gopAnchorDigestBytes);
    const refFrameDigest = _toBytes(options.refFrameDigestBytes);

    const subkeys = masterSecret ? deriveGopSubkeys(masterSecret, parsed.gopId) : null;
    const signKey = subkeys ? subkeys.kEnc : null;
    const frameNonceBig = (BigInt(parsed.gopId) << 32n) | BigInt(parsed.frameIdx);

    // 1. Decode hyperprior z (+ P-frame motion v) in WASM SIMD and upload compact H/64 & H/32 latents
    const zLogScale = cw["z_log_scale"].data;
    const zSidx = new Uint8Array(64 * zHw);
    for (let c = 0; c < 64; c++) {
      const idx = sigmaToScaleIdx(Math.exp(Math.min(3.6, Math.max(-2.2, zLogScale[c]))));
      zSidx.fill(idx, c * zHw, (c + 1) * zHw);
    }
    const zWire = wasm
      ? wasm.ransDecodeGaussianIdxMt(parsed.segHyper, zSidx, 64 * zHw)
      : ransDecodeGaussianIdxMt(parsed.segHyper, zSidx, 64 * zHw);
    const zInt = subkeys
      ? wasm
        ? wasm.decryptHyperprior(zWire, 64, zHw, subkeys.kEnc, parsed.frameIdx)
        : decryptHyperpriorSymbols(zWire, 64, zHw, subkeys.kEnc, parsed.frameIdx)
      : zWire;
    const zMean = cw["z_mean"].data;
    const zHat = new Float32Array(64 * zHw);
    for (let c = 0; c < 64; c++) {
      const zm = zMean[c];
      const base = c * zHw;
      for (let i = 0; i < zHw; i++) zHat[base + i] = zInt[base + i] + zm;
    }
    dev.queue.writeBuffer(ws.bufZHat, 0, zHat);

    const gDec = interpLogGainDec(cw["log_gain_dec"], parsed.qLevel, latentCh);
    dev.queue.writeBuffer(ws.bufGDec, 0, gDec);

    const isPFrame = Boolean(parsed.hasMotion && parsed.segMotion.length > 0);
    const inGpuRefSlot = options.gpuRefSlot || null;
    const outGpuRefSlot = options.outGpuRefSlot || null;

    let refLL1Buf = null;
    let refFHatBuf = null;
    let refYCbCrBuf = null;
    let refQDetBuf = null;

    if (isPFrame) {
      if (inGpuRefSlot) {
        refLL1Buf = inGpuRefSlot.bufLL1;
        refFHatBuf = inGpuRefSlot.bufFHat;
        refYCbCrBuf = inGpuRefSlot.bufYCbCr;
        refQDetBuf = inGpuRefSlot.bufQDetailDpb;
      } else if (options.ll1Ref) {
        dev.queue.writeBuffer(ws.bufExtLL1Ref, 0, options.ll1Ref);
        refLL1Buf = ws.bufExtLL1Ref;
        if (options.fRefHat) {
          dev.queue.writeBuffer(ws.bufExtFHatRef, 0, options.fRefHat);
          refFHatBuf = ws.bufExtFHatRef;
        }
        if (options.ycbcrRef) {
          dev.queue.writeBuffer(ws.bufExtYCbCrRef, 0, options.ycbcrRef);
          refYCbCrBuf = ws.bufExtYCbCrRef;
        }
        if (options.qDetailRef) {
          const qRefF32 = Float32Array.from(options.qDetailRef);
          dev.queue.writeBuffer(ws.bufExtQDetRef, 0, qRefF32);
          refQDetBuf = ws.bufExtQDetRef;
        }
      } else {
        throw new Error(`P-frame ${parsed.frameIdx} requires causal GOP reference frame ${parsed.refIdx}`);
      }

      const vLogScale = cw["motion.v_log_scale"].data;
      const vSidx = new Uint8Array(32 * vHw);
      for (let c = 0; c < 32; c++) {
        const idx = sigmaToScaleIdx(Math.exp(Math.min(3.6, Math.max(-2.2, vLogScale[c]))));
        vSidx.fill(idx, c * vHw, (c + 1) * vHw);
      }
      const vInt = wasm
        ? wasm.ransDecodeGaussianIdxMt(parsed.segMotion, vSidx, 32 * vHw)
        : ransDecodeGaussianIdxMt(parsed.segMotion, vSidx, 32 * vHw);
      const gvDec = interpLogGainDec(cw["log_gain_v_dec"], parsed.qLevel, 32);
      const vHat = new Float32Array(32 * vHw);
      for (let c = 0; c < 32; c++) {
        const gv = gvDec[c];
        const off = c * vHw;
        for (let i = 0; i < vHw; i++) vHat[off + i] = vInt[off + i] * gv;
      }
      dev.queue.writeBuffer(ws.bufVHat, 0, vHat);
    }

    const isDetailInter = Boolean(parsed.flags & FLAG_DETAIL_INTER);
    const isFlowWarpedDetail = Boolean(parsed.flags & FLAG_DETAIL_FLOW_WARP);
    const isV17Ms2 = Boolean(w["motion.ms_stage2.5.weight"]);
    const ms2LastKey = isV17Ms2 ? "motion.ms_stage2.5.weight" : "motion.ms_stage2.3.weight";
    const hasWarpRefine = Boolean(w["motion.warp_refine.0.weight"]) && (cw[ms2LastKey].shape[0] >> 2) >= 26;
    const hasTcm = Boolean(isPFrame && refFHatBuf && w["motion.tcm_ent_proj.0.weight"] && w["motion.tcm_base_head.0.weight"]);

    // Uniform builder helper (resets per submission)
    let passIdx = 0;
    const uStaging = ws.uStaging;
    const allocU = (inW, inH, inCh, outCh, addRes = 0, applyGelu = 0, outW = 0, outH = 0) => {
      const slot = passIdx++;
      const base = (slot * UNIFORM_STRIDE) / 4;
      uStaging[base + 0] = inW;
      uStaging[base + 1] = inH;
      uStaging[base + 2] = inCh;
      uStaging[base + 3] = outCh;
      uStaging[base + 4] = addRes;
      uStaging[base + 5] = applyGelu;
      uStaging[base + 6] = outW;
      uStaging[base + 7] = outH;
      return { buffer: ws.uniformBuf, offset: slot * UNIFORM_STRIDE, size: 32 };
    };

    const addConv3x3 = (list, inBuf, wName, bName, outBuf, inW, inH, inCh, outCh, stride = 1, actMode = 0) => {
      const outW = stride === 2 ? inW >> 1 : inW;
      const outH = stride === 2 ? inH >> 1 : inH;
      const u = allocU(inW, inH, inCh, outCh, stride, actMode, outW, outH);
      const bg = dev.createBindGroup({
        layout: p.conv3x3.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 3, resource: { buffer: w[bName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.conv3x3, bg, gx: Math.ceil(outW / 8), gy: Math.ceil(outH / 8), gz: outCh });
    };

    const addPw = (list, inBuf, wName, bName, outBuf, inW, inH, inCh, outCh, addRes = 0, actMode = 0) => {
      const u = allocU(inW, inH, inCh, outCh, addRes, actMode);
      const bg = dev.createBindGroup({
        layout: p.pw1x1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 3, resource: { buffer: w[bName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.pw1x1, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };

    const addPwCat2 = (list, inBuf1, inCh1, inBuf2, inCh2, auxChOff, wName, bName, outBuf, inW, inH, outCh, actMode = 0) => {
      const u = allocU(inW, inH, inCh1, outCh, 0, actMode, inCh2, auxChOff);
      const bg = dev.createBindGroup({
        layout: p.pw1x1Cat2.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf1 } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 3, resource: { buffer: w[bName] } },
          { binding: 4, resource: { buffer: outBuf } },
          { binding: 6, resource: { buffer: inBuf2 } },
        ],
      });
      list.push({ pipe: p.pw1x1Cat2, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };

    const addPwCat3 = (list, inBuf1, inCh1, inBuf2, inCh2, inBuf3, inCh3, wName, bName, outBuf, inW, inH, outCh, actMode = 0) => {
      const u = allocU(inW, inH, inCh1, outCh, 0, actMode, inCh2, inCh3);
      const bg = dev.createBindGroup({
        layout: p.pw1x1Cat3.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf1 } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 3, resource: { buffer: w[bName] } },
          { binding: 4, resource: { buffer: outBuf } },
          { binding: 6, resource: { buffer: inBuf2 } },
          { binding: 7, resource: { buffer: inBuf3 } },
        ],
      });
      list.push({ pipe: p.pw1x1Cat3, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };

    const addDw3x3Gelu = (list, inBuf, wName, outBuf, inW, inH, ch) => {
      const u = allocU(inW, inH, ch, ch, 0, 1);
      const bg = dev.createBindGroup({
        layout: p.dw3x3.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.dw3x3, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: ch });
    };

    const addDwGen = (list, inBuf, wName, outBuf, inW, inH, ch, kSize, actMode = 0) => {
      const u = allocU(inW, inH, ch, ch, kSize, actMode);
      const bg = dev.createBindGroup({
        layout: p.dwGen.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[wName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.dwGen, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: ch });
    };

    const addResBlock = (list, bufMain, bufTmp, prefix, inW, inH, ch) => {
      addDw3x3Gelu(list, bufMain, `${prefix}.dw.weight`, bufTmp, inW, inH, ch);
      addPw(list, bufTmp, `${prefix}.pw.weight`, `${prefix}.pw.bias`, bufMain, inW, inH, ch, ch, 1, 0);
    };

    const addPs2x = (list, inBuf, outBuf, inW, inH, outCh, resMode = 0, resBuf = null, actMode = 0) => {
      const u = allocU(inW, inH, outCh * 4, outCh, resMode, actMode);
      const bg = dev.createBindGroup({
        layout: p.ps2x.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: resBuf || w.dummy } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.ps2x, bg, gx: Math.ceil((inW * 2) / 16), gy: Math.ceil((inH * 2) / 16), gz: outCh });
    };

    const addPackSidx = (list, rawBuf1, rawBuf2OrNull, outSidxBuf, countOne, numHeads) => {
      const u = allocU(countOne, numHeads, 0, 0);
      const bg = dev.createBindGroup({
        layout: p.packSidx.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: rawBuf1 } },
          { binding: 2, resource: { buffer: rawBuf2OrNull || w.dummy } },
          { binding: 5, resource: { buffer: outSidxBuf } },
        ],
      });
      const nU32 = Math.ceil((countOne * numHeads) / 4);
      list.push({ pipe: p.packSidx, bg, gx: Math.ceil(nU32 / 64), gy: 1, gz: 1 });
    };

    const submitDispatches = (dispatches, copyFn = null) => {
      dev.queue.writeBuffer(ws.uniformBuf, 0, uStaging.buffer, 0, passIdx * UNIFORM_STRIDE);
      const enc = dev.createCommandEncoder();
      for (const d of dispatches) {
        const pass = enc.beginComputePass();
        pass.setPipeline(d.pipe);
        pass.setBindGroup(0, d.bg);
        pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
        pass.end();
      }
      if (copyFn) copyFn(enc);
      dev.queue.submit([enc.finish()]);
      passIdx = 0;
    };

    // =====================================================================
    // GPU SUBMISSION 1: Hyperprior + Motion + TCM + Warp + WF1 Head -> sidxWf1
    // =====================================================================
    const sub1 = [];
    addConv3x3(sub1, ws.bufZHat, "hyper.h_s.0.weight", "hyper.h_s.0.bias", ws.bufHyperUp1, zW, zH, 64, 256, 1, 0);
    addPs2x(sub1, ws.bufHyperUp1, ws.bufHyperH32, zW, zH, 64, 0, null, 2); // LeakyReLU(0.2)
    if (w["hyper.hs_mid.dw.weight"]) {
      addResBlock(sub1, ws.bufHyperH32, ws.bufHyperUp1, "hyper.hs_mid", vW, vH, 64);
    }
    addConv3x3(sub1, ws.bufHyperH32, "hyper.h_s.3.weight", "hyper.h_s.3.bias", ws.bufHyperUp2, vW, vH, 64, 576, 1, 0);
    addPs2x(sub1, ws.bufHyperUp2, ws.bufPhi, vW, vH, 144, 0, null, 0);

    if (isPFrame) {
      addConv3x3(sub1, ws.bufVHat, "motion.ms_stage1.0.weight", "motion.ms_stage1.0.bias", ws.bufMotUp1, vW, vH, 32, 256, 1, 0);
      addPs2x(sub1, ws.bufMotUp1, ws.bufMotH16, vW, vH, 64, 0, null, 1); // GELU
      addResBlock(sub1, ws.bufMotH16, ws.bufMotH16Tmp, "motion.ms_stage1.3", yW, yH, 64);

      const ms2OutCh = cw[ms2LastKey].shape[0] >> 2;
      if (isV17Ms2) {
        addPw(sub1, ws.bufMotH16, "motion.ms_stage2.0.weight", "motion.ms_stage2.0.bias", ws.bufMotUp2, yW, yH, 64, 128, 0, 0);
        addPs2x(sub1, ws.bufMotUp2, ws.bufMotH8, yW, yH, 32, 0, null, 1); // GELU
        addDw3x3Gelu(sub1, ws.bufMotH8, "motion.ms_stage2.3.weight", ws.bufMotRawUp, w8, h8, 32);
        addPw(sub1, ws.bufMotRawUp, "motion.ms_stage2.5.weight", "motion.ms_stage2.5.bias", ws.bufMotH8, w8, h8, 32, ms2OutCh * 4, 0, 0);
        addPs2x(sub1, ws.bufMotH8, ws.bufMotRaw, w8, h8, ms2OutCh, 0, null, 0);
      } else {
        addPw(sub1, ws.bufMotH16, "motion.ms_stage2.0.weight", "motion.ms_stage2.0.bias", ws.bufMotUp2, yW, yH, 64, 192, 0, 0);
        addPs2x(sub1, ws.bufMotUp2, ws.bufMotH8, yW, yH, 48, 0, null, 1); // GELU
        addConv3x3(sub1, ws.bufMotH8, "motion.ms_stage2.3.weight", "motion.ms_stage2.3.bias", ws.bufMotRawUp, w8, h8, 48, ms2OutCh * 4, 1, 0);
        addPs2x(sub1, ws.bufMotRawUp, ws.bufMotRaw, w8, h8, ms2OutCh, 0, null, 0);
      }

      // Upsample H/4 flow -> H/2 flowHalf
      {
        const u = allocU(w4, h4, 2, 2, 0, 0, w2, h2);
        const bg = dev.createBindGroup({
          layout: p.flowUp2x.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: u },
            { binding: 1, resource: { buffer: ws.bufMotRaw } },
            { binding: 4, resource: { buffer: ws.bufFlowHalf } },
          ],
        });
        sub1.push({ pipe: p.flowUp2x, bg, gx: Math.ceil(w2 / 16), gy: Math.ceil(h2 / 16), gz: 2 });
      }

      // v1.6 DCVC-TCM H/8 Reference Feature Warp + H/16 Entropy Context Enrichment
      if (hasTcm) {
        const uDown = allocU(w2, h2, 2, 2, 0, 0, w8, h8);
        const bgDown = dev.createBindGroup({
          layout: p.flowDown4x.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uDown },
            { binding: 1, resource: { buffer: ws.bufFlowHalf } },
            { binding: 4, resource: { buffer: ws.bufFlowH8 } },
          ],
        });
        sub1.push({ pipe: p.flowDown4x, bg: bgDown, gx: Math.ceil(w8 / 16), gy: Math.ceil(h8 / 16), gz: 2 });

        const uWf = allocU(w8, h8, 24, 24);
        if (w["motion.tcm_offset_head.0.weight"]) {
          addPw(sub1, ws.bufMotH16, "motion.tcm_offset_head.0.weight", "motion.tcm_offset_head.0.bias", ws.bufTcmBaseA, yW, yH, 64, 32, 0, 1);
          addPw(sub1, ws.bufTcmBaseA, "motion.tcm_offset_head.2.weight", "motion.tcm_offset_head.2.bias", ws.bufTcmBaseUp, yW, yH, 32, 48, 0, 0);
          addPs2x(sub1, ws.bufTcmBaseUp, ws.bufTcmBaseA, yW, yH, 12, 0, null, 0);
          const bgWf = dev.createBindGroup({
            layout: p.warpLatentMultiGroup.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: uWf },
              { binding: 1, resource: { buffer: refFHatBuf } },
              { binding: 2, resource: { buffer: ws.bufFlowH8 } },
              { binding: 3, resource: { buffer: ws.bufTcmBaseA } },
              { binding: 4, resource: { buffer: ws.bufFWarpH8 } },
            ],
          });
          sub1.push({ pipe: p.warpLatentMultiGroup, bg: bgWf, gx: Math.ceil(w8 / 16), gy: Math.ceil(h8 / 16), gz: 24 });
        } else {
          const bgWf = dev.createBindGroup({
            layout: p.warpLatent.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: uWf },
              { binding: 1, resource: { buffer: refFHatBuf } },
              { binding: 2, resource: { buffer: ws.bufFlowH8 } },
              { binding: 4, resource: { buffer: ws.bufFWarpH8 } },
            ],
          });
          sub1.push({ pipe: p.warpLatent, bg: bgWf, gx: Math.ceil(w8 / 16), gy: Math.ceil(h8 / 16), gz: 24 });
        }

        addConv3x3(sub1, ws.bufFWarpH8, "motion.tcm_ent_proj.0.weight", "motion.tcm_ent_proj.0.bias", ws.bufTcmEntMid, w8, h8, 24, 32, 2, 1);
        addPw(sub1, ws.bufTcmEntMid, "motion.tcm_ent_proj.2.weight", "motion.tcm_ent_proj.2.bias", ws.bufMotH16, yW, yH, 32, 48, 1, 0);
      }

      // LL1 H/2 Bilinear Warp -> 5x5 Stride-2 Forward 5/3 DWT -> warp_refine -> tcm_base_head -> bPred
      {
        const uWl = allocU(w2, h2, 3, 3);
        const bgWl = dev.createBindGroup({
          layout: p.warpLatent.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uWl },
            { binding: 1, resource: { buffer: refLL1Buf } },
            { binding: 2, resource: { buffer: ws.bufFlowHalf } },
            { binding: 4, resource: { buffer: ws.bufLL1Warped } },
          ],
        });
        sub1.push({ pipe: p.warpLatent, bg: bgWl, gx: Math.ceil(w2 / 16), gy: Math.ceil(h2 / 16), gz: 3 });

        const uDwt = allocU(w2, h2, 3, 12);
        const bgDwt = dev.createBindGroup({
          layout: p.fwdDwt53.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uDwt },
            { binding: 1, resource: { buffer: ws.bufLL1Warped } },
            { binding: 4, resource: { buffer: ws.bufBWarp } },
          ],
        });
        sub1.push({ pipe: p.fwdDwt53, bg: bgDwt, gx: Math.ceil(w4 / 16), gy: Math.ceil(h4 / 16), gz: 3 });
      }

      if (hasWarpRefine) {
        if (w["motion.warp_refine.2.weight"]) {
          // v1.7 lean 12-ch 3-kernel warp_refine
          addPwCat2(sub1, ws.bufBWarp, 12, ws.bufMotRaw, 12, 14, "motion.warp_refine.0.weight", "motion.warp_refine.0.bias", ws.bufWrA, w4, h4, 12, 1);
          addDwGen(sub1, ws.bufWrA, "motion.warp_refine.2.weight", ws.bufWrTmp, w4, h4, 12, 3, 0);
          addPw(sub1, ws.bufWrTmp, "motion.warp_refine.3.weight", "motion.warp_refine.3.bias", ws.bufBWarp, w4, h4, 12, 12, 1, 0);
        } else {
          addPwCat2(sub1, ws.bufBWarp, 12, ws.bufMotRaw, 12, 14, "motion.warp_refine.0.weight", "motion.warp_refine.0.bias", ws.bufWrA, w4, h4, 24, 1);
          addResBlock(sub1, ws.bufWrA, ws.bufWrTmp, "motion.warp_refine.2", w4, h4, 24);
          addPw(sub1, ws.bufWrA, "motion.warp_refine.3.weight", "motion.warp_refine.3.bias", ws.bufBWarp, w4, h4, 24, 12, 1, 0);
        }
      }

      if (hasTcm) {
        if (w["motion.tcm_base_head.2.weight"]) {
          // v1.7 lean 3-kernel tcm_base_head
          addDw3x3Gelu(sub1, ws.bufFWarpH8, "motion.tcm_base_head.0.weight", ws.bufTcmBaseA, w8, h8, 24);
          addPw(sub1, ws.bufTcmBaseA, "motion.tcm_base_head.2.weight", "motion.tcm_base_head.2.bias", ws.bufTcmBaseUp, w8, h8, 24, 48, 0, 0);
          addPs2x(sub1, ws.bufTcmBaseUp, ws.bufBWarp, w8, h8, 12, 4, null, 0);
        } else {
          addPw(sub1, ws.bufFWarpH8, "motion.tcm_base_head.0.weight", "motion.tcm_base_head.0.bias", ws.bufTcmBaseA, w8, h8, 24, 24, 0, 1);
          addResBlock(sub1, ws.bufTcmBaseA, ws.bufTcmBaseTmp, "motion.tcm_base_head.2", w8, h8, 24);
          addPw(sub1, ws.bufTcmBaseA, "motion.tcm_base_head.3.weight", "motion.tcm_base_head.3.bias", ws.bufTcmBaseUp, w8, h8, 24, 48, 0, 0);
          addPs2x(sub1, ws.bufTcmBaseUp, ws.bufBWarp, w8, h8, 12, 4, null, 0);
        }
      }

      {
        const uFa = allocU(w4, h4, 12, 12, hasWarpRefine ? 1 : 0, 0);
        const bgFa = dev.createBindGroup({
          layout: p.fuseAlpha.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uFa },
            { binding: 1, resource: { buffer: ws.bufMotRaw } },
            { binding: 2, resource: { buffer: ws.bufBWarp } },
            { binding: 4, resource: { buffer: ws.bufBPred } },
          ],
        });
        sub1.push({ pipe: p.fuseAlpha, bg: bgFa, gx: Math.ceil(w4 / 16), gy: Math.ceil(h4 / 16), gz: 12 });
      }

      // Full-res Luma Detail Flow-Warp + 1-Level Forward 5/3 DWT right on GPU!
      if (parsed.hasDetail && isFlowWarpedDetail && refYCbCrBuf) {
        const uWy = allocU(padW, padH, 1, 1);
        const bgWy = dev.createBindGroup({
          layout: p.warpYFull.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uWy },
            { binding: 1, resource: { buffer: refYCbCrBuf } },
            { binding: 2, resource: { buffer: ws.bufFlowHalf } },
            { binding: 4, resource: { buffer: ws.bufWarpedY } },
          ],
        });
        sub1.push({ pipe: p.warpYFull, bg: bgWy, gx: Math.ceil(padW / 16), gy: Math.ceil(padH / 16), gz: 1 });

        const uLh = allocU(padW, padH, 1, 2);
        const bgLh = dev.createBindGroup({
          layout: p.fwdLiftH.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uLh },
            { binding: 1, resource: { buffer: ws.bufWarpedY } },
            { binding: 4, resource: { buffer: ws.bufLiftMid } },
          ],
        });
        sub1.push({ pipe: p.fwdLiftH, bg: bgLh, gx: Math.ceil(w2 / 16), gy: Math.ceil(padH / 16), gz: 1 });

        const uLv = allocU(w2, h2, 2, 3);
        const bgLv = dev.createBindGroup({
          layout: p.fwdLiftV.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uLv },
            { binding: 1, resource: { buffer: ws.bufLiftMid } },
            { binding: 4, resource: { buffer: ws.bufWarpPred3 } },
          ],
        });
        sub1.push({ pipe: p.fwdLiftV, bg: bgLv, gx: Math.ceil(w2 / 16), gy: Math.ceil(h2 / 16), gz: 1 });
      }
    }

    // Prior Fuse + Wavefront 1 Context Head + Pack sidxWf1
    addPwCat2(
      sub1,
      ws.bufPhi, 144,
      isPFrame ? ws.bufMotH16 : ws.bufZero48, 48, 0,
      "context.prior_fuse.0.weight", "context.prior_fuse.0.bias",
      ws.bufPsi, yW, yH, 128, 1
    );
    if (w["context.prior_spatial.dw.weight"]) {
      addResBlock(sub1, ws.bufPsi, ws.bufChH128A, "context.prior_spatial", yW, yH, 128);
    }
    addPw(sub1, ws.bufPhi, "context.wf1_head.0.weight", "context.wf1_head.0.bias", ws.bufChH128A, yW, yH, 144, 128, 0, 1);
    addPw(sub1, ws.bufChH128A, "context.wf1_head.2.weight", "context.wf1_head.2.bias", ws.bufWf1Raw, yW, yH, 128, 96, 0, 0);
    if (w["context.wf1_temp_head.0.weight"]) {
      addPw(sub1, ws.bufPsi, "context.wf1_temp_head.0.weight", "context.wf1_temp_head.0.bias", ws.bufChH128A, yW, yH, 128, 128, 0, 1);
      addPw(sub1, ws.bufChH128A, "context.wf1_temp_head.2.weight", "context.wf1_temp_head.2.bias", ws.bufWf1Raw, yW, yH, 128, 96, 1, 0);
    }
    addPackSidx(sub1, ws.bufWf1Raw, null, ws.bufSidx1, hc * yHw, 1);

    submitDispatches(sub1, (enc) => {
      enc.copyBufferToBuffer(ws.bufSidx1, 0, ws.bufReadSidx1, 0, ws.sidx1Bytes);
    });
    const mapSidx1Promise = ws.bufReadSidx1.mapAsync(GPUMapMode.READ);

    // OVERLAP: While GPU executes Sub 1, decode Segment-3 Detail rANS + Wet-Paper STC + FIPS-204 ML-DSA-65 on CPU/WASM!
    const tDet0 = performance.now();
    let qDetailWire = null;
    let stcExtracted = null;
    const computedDigest = computeProvenanceDigest(parsed, gopAnchorDigest);
    let provenanceVerified = null;
    let pqcPublicKeyVerified = false;

    if (parsed.hasDetail) {
      qDetailWire = wasm
        ? wasm.ransDecodeDetail2dMt(parsed.segDetail, 3, h2, w2, signKey, frameNonceBig)
        : ransDecodeDetail2dMt(parsed.segDetail, 3, h2, w2, signKey, frameNonceBig);
      if (parsed.hasStc && subkeys) {
        const kStegF = deriveFrameStegKey(subkeys.kSteg, parsed.frameIdx);
        stcExtracted = wasm
          ? wasm.extractWetPaperStcSubbands(qDetailWire, h2, w2, kStegF, parsed.stcPayloadLen)
          : extractWetPaperStcSubbands(qDetailWire, h2, w2, kStegF, parsed.stcPayloadLen);
        if (parsed.stcPayloadLen === 32 && gopAnchorDigest) {
          const expectedTag = computePframeMerkleTag(subkeys.kAuth, gopAnchorDigest, refFrameDigest, computedDigest);
          provenanceVerified = _bytesEqual(stcExtracted, expectedTag);
        } else if (wasm && dsaPublicKey && dsaPublicKey.length === 1952 && stcExtracted.length === 3309) {
          let ok = wasm.mldsa65Verify(dsaPublicKey, computedDigest, stcExtracted);
          if (ok && expectedStcSignature) ok = _bytesEqual(stcExtracted, expectedStcSignature);
          if (ok && expectedProvenanceDigest) ok = _bytesEqual(computedDigest, expectedProvenanceDigest);
          provenanceVerified = ok;
          pqcPublicKeyVerified = ok;
        } else if (expectedStcSignature && expectedProvenanceDigest) {
          provenanceVerified =
            _bytesEqual(stcExtracted, expectedStcSignature) && _bytesEqual(computedDigest, expectedProvenanceDigest);
        }
      }
    }
    const detailAndStcMs = performance.now() - tDet0;

    const anchorDv = new DataView(parsed.segAnchor.buffer, parsed.segAnchor.byteOffset, parsed.segAnchor.byteLength);
    const lenWf1 = anchorDv.getUint32(0, true);
    const wf1Bytes = parsed.segAnchor.subarray(4, 4 + lenWf1);
    const wf2Bytes = parsed.segAnchor.subarray(4 + lenWf1);
    const wf3Bytes = parsed.segNonAnchor;

    await mapSidx1Promise;
    const sidxWf1 = new Uint8Array(ws.bufReadSidx1.getMappedRange(), 0, hc * yHw).slice();
    ws.bufReadSidx1.unmap();

    // =====================================================================
    // WASM WF1 rANS + GPU SUBMISSION 2: Wavefront 2 Context -> sidxWf2
    // =====================================================================
    let rBarWf1F32;
    if (wasm) {
      rBarWf1F32 = wasm.ransDecodeCheckerboardFloat32(wf1Bytes, sidxWf1, hc, yH, yW, 0, signKey, frameNonceBig);
    } else {
      const tmpI32 = new Int32Array(hc * yHw);
      ransDecodeCheckerboardIdxMt(wf1Bytes, sidxWf1, hc, yH, yW, 0, signKey, frameNonceBig, tmpI32, 0);
      rBarWf1F32 = Float32Array.from(tmpI32);
    }
    dev.queue.writeBuffer(ws.bufRBar48, 0, rBarWf1F32);

    const sub2 = [];
    {
      const u = allocU(yW, yH, hc, hc);
      const bg = dev.createBindGroup({
        layout: p.charmWf1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufRBar48 } },
          { binding: 2, resource: { buffer: ws.bufWf1Raw } },
          { binding: 4, resource: { buffer: ws.bufRaEven } },
        ],
      });
      sub2.push({ pipe: p.charmWf1, bg, gx: Math.ceil(yW / 16), gy: Math.ceil(yH / 16), gz: hc });
    }
    addDwGen(sub2, ws.bufRaEven, "context.spatial_a.0.weight", ws.bufDw48A, yW, yH, hc, 5, 0);
    addPw(sub2, ws.bufDw48A, "context.spatial_a.1.weight", "context.spatial_a.1.bias", ws.bufCtx96A, yW, yH, hc, 96, 0, 0);
    addDwGen(sub2, ws.bufRaEven, "context.cross_b1.0.weight", ws.bufDw48B, yW, yH, hc, 3, 0);
    addPw(sub2, ws.bufDw48B, "context.cross_b1.1.weight", "context.cross_b1.1.bias", ws.bufCtx96B, yW, yH, hc, 96, 0, 0);

    addPwCat2(sub2, ws.bufPsi, 128, ws.bufCtx96A, 96, 0, "context.wf2_a_head.0.weight", "context.wf2_a_head.0.bias", ws.bufChH128A, yW, yH, 128, 1);
    addPw(sub2, ws.bufChH128A, "context.wf2_a_head.2.weight", "context.wf2_a_head.2.bias", ws.bufWf2ARaw, yW, yH, 128, 96, 0, 0);

    addPwCat2(sub2, ws.bufPsi, 128, ws.bufCtx96B, 96, 0, "context.wf2_b_head.0.weight", "context.wf2_b_head.0.bias", ws.bufChH128B, yW, yH, 128, 1);
    addPw(sub2, ws.bufChH128B, "context.wf2_b_head.2.weight", "context.wf2_b_head.2.bias", ws.bufWf2BRaw, yW, yH, 128, 96, 0, 0);

    addPackSidx(sub2, ws.bufWf2ARaw, ws.bufWf2BRaw, ws.bufSidx2, hc * yHw, 2);
    submitDispatches(sub2, (enc) => {
      enc.copyBufferToBuffer(ws.bufSidx2, 0, ws.bufReadSidx2, 0, ws.sidx2Bytes);
    });
    await ws.bufReadSidx2.mapAsync(GPUMapMode.READ);
    const sidxWf2 = new Uint8Array(ws.bufReadSidx2.getMappedRange(), 0, latentCh * yHw).slice();
    ws.bufReadSidx2.unmap();

    // =====================================================================
    // WASM WF2 rANS + GPU SUBMISSION 3: Wavefront 3 Context -> sidxWf3
    // =====================================================================
    let rBarWf2F32;
    if (wasm) {
      rBarWf2F32 = wasm.ransDecodeCheckerboardFloat32(wf2Bytes, sidxWf2, latentCh, yH, yW, 2, signKey, frameNonceBig);
    } else {
      const tmpI32 = new Int32Array(latentCh * yHw);
      ransDecodeCheckerboardIdxMt(wf2Bytes, sidxWf2, latentCh, yH, yW, 2, signKey, frameNonceBig, tmpI32, 0);
      rBarWf2F32 = Float32Array.from(tmpI32);
    }
    dev.queue.writeBuffer(ws.bufRBar96, 0, rBarWf2F32);

    const sub3 = [];
    {
      const u = allocU(yW, yH, hc, latentCh);
      const bg = dev.createBindGroup({
        layout: p.charmWf2.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufRBar96 } },
          { binding: 2, resource: { buffer: ws.bufWf2ARaw } },
          { binding: 3, resource: { buffer: ws.bufWf2BRaw } },
          { binding: 4, resource: { buffer: ws.bufRaFullRbEven } },
          { binding: 6, resource: { buffer: ws.bufRaEven } },
        ],
      });
      sub3.push({ pipe: p.charmWf2, bg, gx: Math.ceil(yW / 16), gy: Math.ceil(yH / 16), gz: hc });
    }
    // Note: rbEvenMasked is stored at channel offset 48..95 of bufRaFullRbEven!
    const rbEvenSliceBytes = hc * yHw * 4;
    {
      const u = allocU(yW, yH, hc, hc, 5, 0);
      const bg = dev.createBindGroup({
        layout: p.dwGen.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufRaFullRbEven, offset: rbEvenSliceBytes, size: rbEvenSliceBytes } },
          { binding: 2, resource: { buffer: w["context.spatial_b.0.weight"] } },
          { binding: 4, resource: { buffer: ws.bufDw48A } },
        ],
      });
      sub3.push({ pipe: p.dwGen, bg, gx: Math.ceil(yW / 16), gy: Math.ceil(yH / 16), gz: hc });
    }
    addPw(sub3, ws.bufDw48A, "context.spatial_b.1.weight", "context.spatial_b.1.bias", ws.bufCtx96A, yW, yH, hc, 96, 0, 0);

    {
      const u = allocU(yW, yH, hc, hc, 3, 0);
      const bg = dev.createBindGroup({
        layout: p.dwGen.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufRaFullRbEven, offset: 0, size: rbEvenSliceBytes } },
          { binding: 2, resource: { buffer: w["context.cross_b2.0.weight"] } },
          { binding: 4, resource: { buffer: ws.bufDw48B } },
        ],
      });
      sub3.push({ pipe: p.dwGen, bg, gx: Math.ceil(yW / 16), gy: Math.ceil(yH / 16), gz: hc });
    }
    addPw(sub3, ws.bufDw48B, "context.cross_b2.1.weight", "context.cross_b2.1.bias", ws.bufCtx96B, yW, yH, hc, 96, 0, 0);

    addPwCat3(
      sub3,
      ws.bufPsi, 128,
      ws.bufCtx96A, 96,
      ws.bufCtx96B, 96,
      "context.wf3_b_head.0.weight", "context.wf3_b_head.0.bias",
      ws.bufChH128A, yW, yH, 128, 1
    );
    addPw(sub3, ws.bufChH128A, "context.wf3_b_head.2.weight", "context.wf3_b_head.2.bias", ws.bufWf3Raw, yW, yH, 128, 96, 0, 0);
    addPackSidx(sub3, ws.bufWf3Raw, null, ws.bufSidx3, hc * yHw, 1);

    submitDispatches(sub3, (enc) => {
      enc.copyBufferToBuffer(ws.bufSidx3, 0, ws.bufReadSidx3, 0, ws.sidx1Bytes);
    });
    await ws.bufReadSidx3.mapAsync(GPUMapMode.READ);
    const sidxWf3 = new Uint8Array(ws.bufReadSidx3.getMappedRange(), 0, hc * yHw).slice();
    ws.bufReadSidx3.unmap();

    // =====================================================================
    // WASM WF3 rANS + GPU SUBMISSION 4: Assemble yHat + Synthesis + Detail + 2-Level iDWT + RGBA8
    // =====================================================================
    let rBarWf3F32;
    if (wasm) {
      rBarWf3F32 = wasm.ransDecodeCheckerboardFloat32(
        wf3Bytes, sidxWf3, hc, yH, yW, 1, signKey, frameNonceBig ^ WF3_NONCE_TAG
      );
    } else {
      const tmpI32 = new Int32Array(hc * yHw);
      ransDecodeCheckerboardIdxMt(wf3Bytes, sidxWf3, hc, yH, yW, 1, signKey, frameNonceBig ^ WF3_NONCE_TAG, tmpI32, 0);
      rBarWf3F32 = Float32Array.from(tmpI32);
    }
    dev.queue.writeBuffer(ws.bufRBar48, 0, rBarWf3F32);
    const entropyAndContextMs = performance.now() - tEnt0 - detailAndStcMs;

    const tGpuSynth0 = performance.now();
    if (qDetailWire) {
      dev.queue.writeBuffer(ws.bufQWireF32, 0, Float32Array.from(qDetailWire));
    }

    const hasDetailStream = Boolean(qDetailWire);
    const hasDetailPriorGpu = Boolean(w["detail_predictor.dw.weight"] || w["detail_predictor.in_proj.weight"]);
    const runDetailPrior = hasDetailPriorGpu && (!hasDetailStream || !isDetailInter);

    // Determine exact detail composition mode matching Python/C++:
    //   0: raw q_wire only
    //   1: inter_static (q_wire + refQDetBuf)
    //   2: intra_base_prior / sfu_base_prior (pred = dBasePred3)
    //   3: inter_ycbcr_warp (pred = bufWarpPred3)
    //   4: inter_fused_prior_warp (pred = 0.35 * dBasePred3 + 0.65 * bufWarpPred3)
    let detComposeMode = 0;
    if (!hasDetailStream) {
      detComposeMode = runDetailPrior ? 2 : 0;
    } else if (isDetailInter && !isFlowWarpedDetail && refQDetBuf) {
      detComposeMode = 1;
    } else if (isDetailInter && isFlowWarpedDetail && refYCbCrBuf) {
      detComposeMode = 3;
    } else if (!isDetailInter && isFlowWarpedDetail && refYCbCrBuf && runDetailPrior) {
      detComposeMode = 4;
    } else if (runDetailPrior) {
      detComposeMode = 2;
    }

    const sub4A = [];
    {
      const u = allocU(yW, yH, hc, latentCh);
      const bg = dev.createBindGroup({
        layout: p.charmYHat.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufRaFullRbEven } },
          { binding: 2, resource: { buffer: ws.bufRBar48 } },
          { binding: 3, resource: { buffer: ws.bufWf3Raw } },
          { binding: 4, resource: { buffer: ws.bufYHat } },
          { binding: 6, resource: { buffer: ws.bufGDec } },
        ],
      });
      sub4A.push({ pipe: p.charmYHat, bg, gx: Math.ceil(yW / 16), gy: Math.ceil(yH / 16), gz: hc });
    }

    // LightweightSynthesisDecoder (71,824 params)
    addPw(sub4A, ws.bufYHat, "decoder.in_proj.weight", "decoder.in_proj.bias", ws.bufH16A, yW, yH, 96, 96, 0, 1);
    addResBlock(sub4A, ws.bufH16A, ws.bufH16Tmp, "decoder.res1a", yW, yH, 96);
    addResBlock(sub4A, ws.bufH16A, ws.bufH16Tmp, "decoder.res1b", yW, yH, 96);
    addPw(sub4A, ws.bufH16A, "decoder.up1.weight", "decoder.up1.bias", ws.bufUp1, yW, yH, 96, 256, 0, 0);
    addPs2x(sub4A, ws.bufUp1, ws.bufH8A, yW, yH, 64, 0, null, 0);
    if (hasTcm && w["decoder.tcm_synth_fuse.weight"]) {
      addPw(sub4A, ws.bufFWarpH8, "decoder.tcm_synth_fuse.weight", "decoder.tcm_synth_fuse.bias", ws.bufH8A, w8, h8, 24, 64, 1, 0);
    }

    addResBlock(sub4A, ws.bufH8A, ws.bufH8Tmp, "decoder.res2a", w8, h8, 64);
    addResBlock(sub4A, ws.bufH8A, ws.bufH8Tmp, "decoder.res2b", w8, h8, 64);
    if (w["decoder.res2c.dw.weight"]) {
      addResBlock(sub4A, ws.bufH8A, ws.bufH8Tmp, "decoder.res2c", w8, h8, 64);
    }
    // Note: right after final H/8 resBlock, ws.bufH8A[0 .. 24*hw8] IS `f_hat` for DCVC-TCM!
    addPw(sub4A, ws.bufH8A, "decoder.up2.weight", "decoder.up2.bias", ws.bufUp2, w8, h8, 64, 48, 0, 0);
    if (isPFrame) {
      addPs2x(sub4A, ws.bufUp2, ws.bufBHat, w8, h8, 12, 2, ws.bufBPred, 0);
    } else {
      addPs2x(sub4A, ws.bufUp2, ws.bufBHat, w8, h8, 12, 1, null, 0);
    }
    if (w["post_fuse.0.weight"]) {
      const predBuf = isPFrame ? ws.bufBPred : ws.bufNeutralPred;
      if (predBuf) {
        addPwCat2(sub4A, ws.bufBHat, 12, predBuf, 12, 0, "post_fuse.0.weight", "post_fuse.0.bias", ws.bufWrA, w4, h4, 16, 1);
        addDw3x3Gelu(sub4A, ws.bufWrA, "post_fuse.2.weight", ws.bufWrTmp, w4, h4, 16);
        addPw(sub4A, ws.bufWrTmp, "post_fuse.4.weight", "post_fuse.4.bias", ws.bufBHat, w4, h4, 16, 12, 1, 0);
      }
    }

    if (runDetailPrior) {
      if (w["detail_predictor.dw.weight"]) {
        // v1.7 lean 3-kernel CrossBandDetailPredictor (276 params)
        addDw3x3Gelu(sub4A, ws.bufBHat, "detail_predictor.dw.weight", ws.bufDetF, w4, h4, 12);
        addPw(sub4A, ws.bufDetF, "detail_predictor.out_proj.weight", "detail_predictor.out_proj.bias", ws.bufDetUp, w4, h4, 12, 12, 0, 0);
        addPs2x(sub4A, ws.bufDetUp, ws.bufDBasePred3, w4, h4, 3, 0, null, 0);
      } else {
        addPw(sub4A, ws.bufBHat, "detail_predictor.in_proj.weight", "detail_predictor.in_proj.bias", ws.bufDetF, w4, h4, 12, 24, 0, 1);
        addResBlock(sub4A, ws.bufDetF, ws.bufDetTmp, "detail_predictor.res", w4, h4, 24);
        addPw(sub4A, ws.bufDetF, "detail_predictor.out_proj.weight", "detail_predictor.out_proj.bias", ws.bufDetUp, w4, h4, 24, 12, 0, 0);
        addPs2x(sub4A, ws.bufDetUp, ws.bufDBasePred3, w4, h4, 3, 0, null, 0);
      }
    }

    // Compose Luma Detail [LH1_Y, HL1_Y, HH1_Y] & GPU-resident q_dpb
    {
      const stepBits = _f32ToU32Bits(parsed.detailStep);
      const u = allocU(hw2, 3, 3, 6, detComposeMode, hasDetailStream ? 1 : 0, stepBits, 0);
      const bg = dev.createBindGroup({
        layout: p.composeDet.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufQWireF32 } },
          { binding: 2, resource: { buffer: runDetailPrior ? ws.bufDBasePred3 : w.dummy } },
          { binding: 4, resource: { buffer: ws.bufDetCompose6 } },
          { binding: 6, resource: { buffer: isPFrame && isFlowWarpedDetail ? ws.bufWarpPred3 : w.dummy } },
          { binding: 7, resource: { buffer: refQDetBuf || w.dummy } },
        ],
      });
      sub4A.push({ pipe: p.composeDet, bg, gx: Math.ceil(hw2 / 64), gy: 3, gz: 1 });
    }

    const addIdwt = (list, pipe, lowRes, highRes, outBuf, inW, inH, dispW, dispH) => {
      const u = allocU(inW, inH, 3, 3);
      const bg = dev.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: lowRes },
          { binding: 2, resource: highRes },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe, bg, gx: Math.ceil(dispW / 16), gy: Math.ceil(dispH / 16), gz: 3 });
    };

    const subBytes4 = 3 * hw4 * 4;
    addIdwt(sub4A, p.idwtV, { buffer: ws.bufBHat, offset: 0, size: subBytes4 }, { buffer: ws.bufBHat, offset: subBytes4, size: subBytes4 }, ws.bufSw2, w4, h4, w4, h4);
    addIdwt(sub4A, p.idwtV, { buffer: ws.bufBHat, offset: 2 * subBytes4, size: subBytes4 }, { buffer: ws.bufBHat, offset: 3 * subBytes4, size: subBytes4 }, ws.bufDw2, w4, h4, w4, h4);
    addIdwt(sub4A, p.idwtH, { buffer: ws.bufSw2 }, { buffer: ws.bufDw2 }, ws.bufLL1, w4, h2, w4, h2);

    const sub4B = [];
    addIdwt(sub4B, p.idwtV, { buffer: ws.bufLL1 }, { buffer: ws.bufLH1 }, ws.bufSw1, w2, h2, w2, h2);
    addIdwt(sub4B, p.idwtV, { buffer: ws.bufHL1 }, { buffer: ws.bufHH1 }, ws.bufDw1, w2, h2, w2, h2);
    addIdwt(sub4B, p.idwtH, { buffer: ws.bufSw1 }, { buffer: ws.bufDw1 }, ws.bufYCbCr, w2, padH, w2, padH);

    const isBt2020 = options.colorSpace === "bt2020";
    const toneMapPq = Boolean(options.toneMapPqHdr);
    {
      const u = allocU(padW, padH, 3, 4, isBt2020 ? 1 : 0, toneMapPq ? 1 : 0, origW, origH);
      const bg = dev.createBindGroup({
        layout: p.ycbcr2rgba.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: ws.bufYCbCr } },
          { binding: 5, resource: { buffer: ws.bufRgba } },
        ],
      });
      sub4B.push({ pipe: p.ycbcr2rgba, bg, gx: Math.ceil(origW / 16), gy: Math.ceil(origH / 16), gz: 1 });
    }

    const needCpuRefs = Boolean(options.returnRefs && !options.gpuRefsOnly);
    const ll1ByteLen = 3 * hw2 * 4;
    const fHatByteLen = 24 * hw8 * 4;
    const ycbcrByteLen = 3 * padH * padW * 4;
    const lumaPlaneBytes = hw2 * 4;

    const tmpCpuLL1 = needCpuRefs ? dev.createBuffer({ size: ll1ByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const tmpCpuFHat = needCpuRefs ? dev.createBuffer({ size: fHatByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const tmpCpuYCbCr = needCpuRefs ? dev.createBuffer({ size: ycbcrByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
    const tmpCpuQDet = needCpuRefs ? dev.createBuffer({ size: ll1ByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;

    dev.queue.writeBuffer(ws.uniformBuf, 0, uStaging.buffer, 0, passIdx * UNIFORM_STRIDE);
    const enc4 = dev.createCommandEncoder();
    for (const d of sub4A) {
      const pass = enc4.beginComputePass();
      pass.setPipeline(d.pipe);
      pass.setBindGroup(0, d.bg);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
      pass.end();
    }

    // Copy composed luma detail [LH1_Y, HL1_Y, HH1_Y] into chroma-zeroed Level-1 bands
    enc4.copyBufferToBuffer(ws.bufDetCompose6, 0, ws.bufLH1, 0, lumaPlaneBytes);
    enc4.copyBufferToBuffer(ws.bufDetCompose6, lumaPlaneBytes, ws.bufHL1, 0, lumaPlaneBytes);
    enc4.copyBufferToBuffer(ws.bufDetCompose6, 2 * lumaPlaneBytes, ws.bufHH1, 0, lumaPlaneBytes);

    if (outGpuRefSlot) {
      enc4.copyBufferToBuffer(ws.bufLL1, 0, outGpuRefSlot.bufLL1, 0, ll1ByteLen);
      enc4.copyBufferToBuffer(ws.bufH8A, 0, outGpuRefSlot.bufFHat, 0, fHatByteLen);
      enc4.copyBufferToBuffer(ws.bufDetCompose6, ll1ByteLen, outGpuRefSlot.bufQDetailDpb, 0, ll1ByteLen);
    }

    for (const d of sub4B) {
      const pass = enc4.beginComputePass();
      pass.setPipeline(d.pipe);
      pass.setBindGroup(0, d.bg);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
      pass.end();
    }

    if (outGpuRefSlot) {
      enc4.copyBufferToBuffer(ws.bufYCbCr, 0, outGpuRefSlot.bufYCbCr, 0, ycbcrByteLen);
    }
    enc4.copyBufferToBuffer(ws.bufRgba, 0, ws.bufReadRgba, 0, ws.rgbaByteLen);

    if (needCpuRefs) {
      enc4.copyBufferToBuffer(ws.bufLL1, 0, tmpCpuLL1, 0, ll1ByteLen);
      enc4.copyBufferToBuffer(ws.bufH8A, 0, tmpCpuFHat, 0, fHatByteLen);
      enc4.copyBufferToBuffer(ws.bufYCbCr, 0, tmpCpuYCbCr, 0, ycbcrByteLen);
      enc4.copyBufferToBuffer(ws.bufDetCompose6, ll1ByteLen, tmpCpuQDet, 0, ll1ByteLen);
    }

    dev.queue.submit([enc4.finish()]);
    passIdx = 0;

    const mapPromises = [ws.bufReadRgba.mapAsync(GPUMapMode.READ)];
    if (needCpuRefs) {
      mapPromises.push(
        tmpCpuLL1.mapAsync(GPUMapMode.READ),
        tmpCpuFHat.mapAsync(GPUMapMode.READ),
        tmpCpuYCbCr.mapAsync(GPUMapMode.READ),
        tmpCpuQDet.mapAsync(GPUMapMode.READ)
      );
    }
    await Promise.all(mapPromises);

    const outRgba = new Uint8ClampedArray(ws.bufReadRgba.getMappedRange().slice(0));
    ws.bufReadRgba.unmap();

    let ll1Out = null;
    let fHatOut = null;
    let ycbcrOut = null;
    let qDetailDpb = null;
    if (needCpuRefs) {
      ll1Out = new Float32Array(tmpCpuLL1.getMappedRange().slice(0));
      fHatOut = new Float32Array(tmpCpuFHat.getMappedRange().slice(0));
      ycbcrOut = new Float32Array(tmpCpuYCbCr.getMappedRange().slice(0));
      const qF32 = new Float32Array(tmpCpuQDet.getMappedRange().slice(0));
      qDetailDpb = hasDetailStream ? Int32Array.from(qF32) : null;
      tmpCpuLL1.unmap();
      tmpCpuFHat.unmap();
      tmpCpuYCbCr.unmap();
      tmpCpuQDet.unmap();
      tmpCpuLL1.destroy();
      tmpCpuFHat.destroy();
      tmpCpuYCbCr.destroy();
      tmpCpuQDet.destroy();
    }

    const gpuSynthesisAndIdwtMs = performance.now() - tGpuSynth0;
    return {
      backend: wasm ? "WebGPU Compute (WGSL) + WASM SIMD" : "WebGPU Compute (WGSL)",
      wasmAccelerated: Boolean(wasm),
      adapterLabel: this.adapterLabel,
      rgba: outRgba,
      ll1Ref: ll1Out,
      fRefHat: fHatOut,
      ycbcrRef: ycbcrOut,
      qDetailDpb,
      width: origW,
      height: origH,
      nalBytes: activeNal.length,
      parsed,
      provenanceVerified,
      pqcPublicKeyVerified,
      computedDigest,
      computedDigestHex: bytesToHex(computedDigest),
      stcSignatureBytes: stcExtracted ? stcExtracted.length : 0,
      timings: {
        entropyAndContextMs,
        detailAndStcMs,
        gpuSynthesisAndIdwtMs,
        totalMs: performance.now() - tTotal0,
      },
    };
  }

  async *_decodeEntriesGenerator(containerInfo, entryAsyncIterable, options = {}) {
    const gopSize = containerInfo.gopSize || 32;
    const lastNeededMap = getGopLastNeededMap(gopSize);
    const wasm = options.wasm !== undefined ? options.wasm : this.wasm;
    const dsaPublicKey = _toBytes(options.dsaPublicKeyBytes) || containerInfo.pqcDsaPk || null;
    const colorSpace = options.colorSpace || containerInfo.colorSpace || "bt709";
    const bitDepth = options.bitDepth || containerInfo.bitDepth || 8;
    const toneMapPqHdr =
      options.toneMapPqHdr !== undefined ? Boolean(options.toneMapPqHdr) : Boolean(containerInfo.isBt2020Pq);
    const isV4 = Boolean(this.gpuWeights && this.gpuWeights["context.sp0.0.weight"]);
    const useGpuDpb = Boolean(this.device && !options.returnCpuRefs && !isV4);

    // Ring-buffer DPB maps (evicted immediately once localIdx >= lastNeededMap.get(refLocalIdx))
    const gpuRefs = new Map();
    const freeGpuSlots = [];
    const ll1Refs = new Map();
    const fHatRefs = new Map();
    const qDetailRefs = new Map();
    const ycbcrRefs = new Map();
    const digestRefs = new Map();

    const clearDpb = () => {
      for (const slot of gpuRefs.values()) freeGpuSlots.push(slot);
      gpuRefs.clear();
      ll1Refs.clear();
      fHatRefs.clear();
      qDetailRefs.clear();
      ycbcrRefs.clear();
      digestRefs.clear();
    };

    const evictExpiredRefs = (curFrameIdx) => {
      const curLocal = curFrameIdx % gopSize;
      for (const refKey of Array.from(digestRefs.keys())) {
        const lastNeeded = lastNeededMap.get(refKey % gopSize) ?? -1;
        if (curLocal >= lastNeeded) {
          const gSlot = gpuRefs.get(refKey);
          if (gSlot) {
            freeGpuSlots.push(gSlot);
            gpuRefs.delete(refKey);
          }
          ll1Refs.delete(refKey);
          fHatRefs.delete(refKey);
          qDetailRefs.delete(refKey);
          ycbcrRefs.delete(refKey);
          digestRefs.delete(refKey);
        }
      }
    };

    let anchorDigest = null;
    let lastGopId = null;
    let gopOrdinal = -1;
    let gop0KemCt = null;
    let currentGopSecret = null;
    let currentExpectedSig = null;
    let currentExpectedDigest = null;
    let gopSecretMissingReason = null;
    let maxDpbSlotsUsed = 0;

    try {
      for await (const entry of entryAsyncIterable) {
        const isIntra = entry.frameType === 0 || entry.frameIdx === 0;
        if (isIntra || entry.gopId !== lastGopId) {
          clearDpb();
          anchorDigest = null;
          lastGopId = entry.gopId;
          gopOrdinal++;
          gopSecretMissingReason = null;

          const hasPqcHdr = Boolean(entry.flags & 1);
          const kemCt =
            hasPqcHdr && entry.nalBytes.length >= 22 + 1088
              ? entry.nalBytes.subarray(22, 22 + 1088)
              : null;

          const perGopKemSk =
            options.gopKemSecretKeys != null
              ? _toBytes(_lookupPerGop(options.gopKemSecretKeys, entry.gopId, gopOrdinal))
              : _toBytes(options.kemSecretKeyBytes);

          if (typeof options.resolveGopSecret === "function") {
            currentGopSecret = _toBytes(
              await options.resolveGopSecret({
                gopId: entry.gopId,
                gopOrdinal,
                kemCiphertext: kemCt,
                nalBytes: entry.nalBytes,
              })
            );
            if (hasPqcHdr && !currentGopSecret) {
              gopSecretMissingReason = `Missing decryption secret for GOP #${entry.gopId} from resolveGopSecret`;
            }
          } else if (options.gopMasterSecrets != null) {
            currentGopSecret = _toBytes(_lookupPerGop(options.gopMasterSecrets, entry.gopId, gopOrdinal));
            if (hasPqcHdr && !currentGopSecret) {
              gopSecretMissingReason = `Missing decryption secret for GOP #${entry.gopId} in gopMasterSecrets`;
            }
          } else if (wasm && perGopKemSk && kemCt) {
            currentGopSecret = wasm.mlkem768Decaps(perGopKemSk, kemCt);
          } else if (typeof options.decapsulateKem === "function" && kemCt) {
            currentGopSecret = _toBytes(await options.decapsulateKem(kemCt, entry.gopId, gopOrdinal));
            if (!currentGopSecret) {
              gopSecretMissingReason = `ML-KEM-768 decapsulation returned no secret for GOP #${entry.gopId}`;
            }
          } else if (options.masterSecretBytes != null) {
            if (!hasPqcHdr || options.broadcastMasterSecret === true || gopOrdinal === 0) {
              currentGopSecret = _toBytes(options.masterSecretBytes);
              if (gopOrdinal === 0 && kemCt) gop0KemCt = kemCt;
            } else if (gop0KemCt && kemCt && _bytesEqual(gop0KemCt, kemCt)) {
              currentGopSecret = _toBytes(options.masterSecretBytes);
            } else {
              currentGopSecret = null;
              gopSecretMissingReason = `Missing decryption secret for GOP #${entry.gopId} (new ML-KEM-768 encapsulation; pass kemSecretKeyBytes, gopMasterSecrets, resolveGopSecret, or decapsulateKem)`;
            }
          } else {
            currentGopSecret = null;
          }

          currentExpectedSig =
            options.gopExpectedSignatures != null
              ? _toBytes(_lookupPerGop(options.gopExpectedSignatures, entry.gopId, gopOrdinal))
              : gopOrdinal === 0
                ? _toBytes(options.expectedStcSignatureBytes)
                : null;
          currentExpectedDigest =
            options.gopExpectedDigests != null
              ? _toBytes(_lookupPerGop(options.gopExpectedDigests, entry.gopId, gopOrdinal))
              : gopOrdinal === 0
                ? _toBytes(options.expectedProvenanceDigestBytes)
                : null;
        }

        const isRef = isGopReferenceFrame(entry.frameIdx, gopSize);
        let outGpuSlot = null;
        if (useGpuDpb && isRef) {
          const pHdr = parseRv1Nal(entry.nalBytes);
          outGpuSlot = freeGpuSlots.pop() || this._createGpuDpbSlot(pHdr.padH, pHdr.padW);
        }

        let frameError = null;
        let res = null;
        try {
          if (gopSecretMissingReason) {
            throw new Error(gopSecretMissingReason);
          }
          res = await this.decodeNal(entry.nalBytes, {
            wasm,
            masterSecretBytes: currentGopSecret,
            dsaPublicKeyBytes: dsaPublicKey,
            expectedStcSignatureBytes: isIntra ? currentExpectedSig : null,
            expectedProvenanceDigestBytes: isIntra ? currentExpectedDigest : null,
            gopAnchorDigestBytes: isIntra ? null : anchorDigest,
            refFrameDigestBytes: isIntra ? null : digestRefs.get(entry.refIdx) || null,
            gpuRefSlot: !isIntra && useGpuDpb ? gpuRefs.get(entry.refIdx) || null : null,
            outGpuRefSlot: outGpuSlot,
            gpuRefsOnly: useGpuDpb,
            ll1Ref: isIntra || useGpuDpb ? null : ll1Refs.get(entry.refIdx) || null,
            fRefHat: isIntra || useGpuDpb ? null : fHatRefs.get(entry.refIdx) || null,
            qDetailRef: isIntra || useGpuDpb ? null : qDetailRefs.get(entry.refIdx) || null,
            ycbcrRef: isIntra || useGpuDpb ? null : ycbcrRefs.get(entry.refIdx) || null,
            returnRefs: isRef,
            colorSpace,
            bitDepth,
            toneMapPqHdr,
            sfuDropDetail: false,
          });
        } catch (err) {
          frameError = err;
          if (outGpuSlot) freeGpuSlots.push(outGpuSlot);
        }

        // Evict any ancestor references whose last dependent frame was <= entry.frameIdx
        evictExpiredRefs(entry.frameIdx);

        if (res) {
          if (isIntra) {
            anchorDigest = res.computedDigest;
          }
          if (isRef) {
            digestRefs.set(entry.frameIdx, res.computedDigest);
            if (useGpuDpb && outGpuSlot) {
              gpuRefs.set(entry.frameIdx, outGpuSlot);
            } else {
              if (res.ll1Ref) ll1Refs.set(entry.frameIdx, res.ll1Ref);
              if (res.fRefHat) fHatRefs.set(entry.frameIdx, res.fRefHat);
              if (res.qDetailDpb) qDetailRefs.set(entry.frameIdx, res.qDetailDpb);
              if (res.ycbcrRef) ycbcrRefs.set(entry.frameIdx, res.ycbcrRef);
            }
          }
        }

        const activeSlots = digestRefs.size;
        if (activeSlots > maxDpbSlotsUsed) maxDpbSlotsUsed = activeSlots;

        const hopDepth = isIntra ? 0 : computeGopHopDepth(entry.frameIdx, gopSize);
        const frameRecord = {
          index: entry.index,
          gopId: entry.gopId,
          frameIdx: entry.frameIdx,
          refIdx: entry.refIdx,
          frameType: entry.frameType,
          hopDepth,
          isReference: isRef,
          dpbActiveSlots: activeSlots,
          maxDpbSlotsUsed,
          qLevel: entry.qLevel,
          nalBytes: entry.nalBytes.length,
          error: frameError ? frameError.message : null,
          result: res,
          provenanceVerified: frameError ? false : res.provenanceVerified,
          pqcPublicKeyVerified: frameError ? false : Boolean(res.pqcPublicKeyVerified),
        };
        yield frameRecord;
      }
    } finally {
      clearDpb();
      for (const s of freeGpuSlots) s.destroy();
    }
  }

  async *decodeContainerStream(uint8Stream, options = {}) {
    const activeStream = options.sfuDropDetail
      ? stripContainerDetailSfu(uint8Stream, Boolean(options.sfuLeafOnly))
      : uint8Stream;
    const container = unpackRv1Container(activeStream);

    // O(1) GOP seeking (`startGop` or `startFrame`, `maxFrames`)
    let startIdx = 0;
    if (options.startGop != null) {
      const targetGop = Number(options.startGop) | 0;
      const found = container.frames.findIndex((f) => f.gopId === targetGop && f.frameIdx === 0);
      if (found >= 0) startIdx = found;
    } else if (options.startFrame != null) {
      const targetF = Math.max(0, Math.min(container.frames.length - 1, Number(options.startFrame) | 0));
      // Backtrack to the enclosing GOP keyframe for O(1) clean random-access decode
      let kf = targetF;
      while (kf > 0 && container.frames[kf].frameIdx !== 0 && container.frames[kf].frameType !== 0) {
        kf--;
      }
      startIdx = kf;
    }
    const endIdx =
      options.maxFrames != null
        ? Math.min(container.frames.length, startIdx + Math.max(0, Number(options.maxFrames) | 0))
        : container.frames.length;

    const sliceFrames = container.frames.slice(startIdx, endIdx);
    async function* iterEntries() {
      for (const f of sliceFrames) yield f;
    }

    for await (const frameRecord of this._decodeEntriesGenerator(container, iterEntries(), options)) {
      frameRecord.container = container;
      yield frameRecord;
    }
  }

  async *decodeUrlRangeStream(url, options = {}) {
    const fetchRange = async (start, endInclusive) => {
      const resp = await fetch(url, {
        headers: { Range: `bytes=${start}-${endInclusive}` },
      });
      if (resp.status === 206) {
        return { partial: true, bytes: new Uint8Array(await resp.arrayBuffer()) };
      }
      if (!resp.ok) throw new Error(`HTTP fetch failed (${resp.status}) for ${url}`);
      // Server ignored Range header and returned full 200 payload
      const full = new Uint8Array(await resp.arrayBuffer());
      return { partial: false, full, bytes: full.subarray(start, endInclusive + 1) };
    };

    const probe = await fetchRange(0, 27);
    if (!probe.partial && probe.full) {
      yield* this.decodeContainerStream(probe.full, options);
      return;
    }

    const hdrProbe = parseRv1ContainerHeaderAndIndex(probe.bytes);
    const prefixRes = await fetchRange(0, hdrProbe.totalPrefixBytes - 1);
    const info = parseRv1ContainerHeaderAndIndex(prefixRes.bytes);

    let startIdx = 0;
    if (options.startGop != null) {
      const targetGop = Number(options.startGop) | 0;
      const found = info.entries.findIndex((e) => e.gopId === targetGop && e.frameIdx === 0);
      if (found >= 0) startIdx = found;
    } else if (options.startFrame != null) {
      let kf = Math.max(0, Math.min(info.entries.length - 1, Number(options.startFrame) | 0));
      while (kf > 0 && info.entries[kf].frameIdx !== 0 && info.entries[kf].frameType !== 0) kf--;
      startIdx = kf;
    }
    const endIdx =
      options.maxFrames != null
        ? Math.min(info.entries.length, startIdx + Math.max(0, Number(options.maxFrames) | 0))
        : info.entries.length;
    const selected = info.entries.slice(startIdx, endIdx);

    const sfuDrop = Boolean(options.sfuDropDetail);
    const sfuLeafOnly = Boolean(options.sfuLeafOnly);
    const gopSize = info.gopSize || 32;

    async function* rangeEntryIter() {
      for (const e of selected) {
        const r = await fetchRange(e.offset, e.offset + e.length - 1);
        let nal = r.bytes;
        if (sfuDrop && (!sfuLeafOnly || !isGopReferenceFrame(e.frameIdx, gopSize))) {
          nal = stripDetailLayerSfu(nal);
        }
        const p = parseRv1Nal(nal);
        yield {
          ...e,
          flags: p.flags,
          stcPayloadLen: p.stcPayloadLen,
          detailStep: p.detailStep,
          nalBytes: nal,
        };
      }
    }

    for await (const frameRecord of this._decodeEntriesGenerator(info, rangeEntryIter(), options)) {
      frameRecord.container = info;
      yield frameRecord;
    }
  }

  async decodeContainer(uint8Stream, options = {}) {
    const activeStream = options.sfuDropDetail
      ? stripContainerDetailSfu(uint8Stream, Boolean(options.sfuLeafOnly))
      : uint8Stream;
    const container = unpackRv1Container(activeStream);
    const frames = [];
    let maxDpbSlotsUsed = 0;

    let idx = 0;
    for await (const frameRecord of this.decodeContainerStream(activeStream, { ...options, sfuDropDetail: false })) {
      delete frameRecord.container;
      if (frameRecord.maxDpbSlotsUsed > maxDpbSlotsUsed) {
        maxDpbSlotsUsed = frameRecord.maxDpbSlotsUsed;
      }
      frames.push(frameRecord);
      if (typeof options.onFrame === "function") {
        await options.onFrame(frameRecord, idx, container.frames.length);
      }
      idx++;
    }

    return {
      container,
      streamBytes: activeStream.length,
      maxDpbSlotsUsed,
      frames,
    };
  }
}
