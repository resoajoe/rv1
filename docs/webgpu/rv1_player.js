/**
 * Resoa-V1 (RV1) v1.5 WebGPU Multi-Frame Video Stream & PQC/Merkle-STC Browser Decoder
 *
 * Executes end-to-end decoding of both seekable `RV1V` multi-frame `.rv1` video containers and
 * standalone `RV1\0` binary NAL packets in the browser:
 *   1. Container demuxing, O(1) GOP/Frame Index parsing, SHAKE-256 Fisher-Yates hyperprior decryption,
 *      phase-coherent P-frame motion + H/4 wavelet warp deblur refinement, 3-Wavefront SC-ChARM
 *      14-bit rANS decoding, 4:2:0 2D-context detail rANS, and full-GOP ML-DSA-65 + Per-P-Frame
 *      32-byte Causal-DAG Merkle Wet-Paper STC (h=7) provenance verification.
 *   2. WebGPU WGSL Compute Pipeline (rv1_decode.wgsl):
 *      - 71,824-param (143.6 KB FP16) LightweightSynthesisDecoder + P-frame b_pred fusion
 *      - 1,428-param (2.86 KB FP16) CrossBandDetailPredictor (`b_hat -> LH1_Y, HL1_Y, HH1_Y` prior)
 *      - Exact 2-Level Separable Inverse LeGall 5/3 Lifting DWT
 *      - Padded BT.709 YCbCr -> Cropped RGBA8 display buffer
 *   3. Automatic TypedArray CPU fallback when WebGPU is unavailable in the host browser.
 */

import {
  bytesToHex,
  computeGopHopDepth,
  decodeRv1EntropyAndStc,
  hexToBytes,
  isGopReferenceFrame,
  loadClientWeights,
  quantizeContinuousLumaDetailJs,
  stripContainerDetailSfu,
  stripDetailLayerSfu,
  synthesizeAndReconstructCpu,
  unpackRv1Container,
} from "./rv1_bitstream_web.js";

const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment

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

export class Rv1WebGpuDecoder {
  constructor(device, adapterLabel, pipelines, clientWeights, gpuWeights) {
    this.device = device;
    this.adapterLabel = adapterLabel;
    this.pipelines = pipelines;
    this.clientWeights = clientWeights;
    this.gpuWeights = gpuWeights;
  }

  static async create(wgslUrl, clientWeightsBinUrl, clientManifestUrl, options = {}) {
    const [wgslCode, binData, manifest] = await Promise.all([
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
          const pipelines = {
            dw3x3: device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint: "depthwise_conv3x3_gelu" },
            }),
            pw1x1: device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint: "pointwise_conv1x1_add" },
            }),
            ps2x: device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint: "pixel_shuffle_2x" },
            }),
            idwtV: device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint: "inverse_lifting_dwt_vertical" },
            }),
            idwtH: device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint: "inverse_lifting_dwt_horizontal" },
            }),
            ycbcr2rgba: device.createComputePipeline({
              layout: "auto",
              compute: { module: shaderModule, entryPoint: "ycbcr_to_rgba8" },
            }),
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
            dummy: mkStaticBuf(new Float32Array(4)),
          };
          for (const [name, tensor] of Object.entries(clientWeights)) {
            if (name.startsWith("decoder.") || name.startsWith("detail_predictor.")) {
              gpuWeights[name] = mkStaticBuf(tensor.data);
            }
          }
          return new Rv1WebGpuDecoder(device, adapterLabel, pipelines, clientWeights, gpuWeights);
        }
      } catch (err) {
        console.warn("[RV1 WebGPU] Falling back to TypedArray CPU synthesis:", err);
      }
    }
    return new Rv1WebGpuDecoder(null, "TypedArray CPU Fallback", null, clientWeights, null);
  }

  async decodeNal(uint8Nal, options = {}) {
    const tTotal0 = performance.now();
    const activeNal = options.sfuDropDetail ? stripDetailLayerSfu(uint8Nal) : uint8Nal;
    const ent = decodeRv1EntropyAndStc(activeNal, this.clientWeights, options);
    const { parsed, yHat, bPred, qDetail, warpPred3, isDetailInter, isFlowWarpedDetail } = ent;
    const needRefs = Boolean(options.returnRefs);

    if (!this.device) {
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
        }
      );
      const synthIdwtMs = performance.now() - tSynth0;
      return {
        backend: "CPU TypedArray Fallback",
        adapterLabel: this.adapterLabel,
        rgba: cpuRes.rgba,
        ll1Ref: needRefs ? cpuRes.ll1 : null,
        ycbcrRef: needRefs ? cpuRes.ycbcr : null,
        qDetailDpb: needRefs ? cpuRes.qDetailDpb : null,
        width: parsed.width,
        height: parsed.height,
        nalBytes: activeNal.length,
        parsed,
        provenanceVerified: ent.provenanceVerified,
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

    const tGpu0 = performance.now();
    const gpuRes = await this._runWebGpuSynthesisAndIdwt(
      yHat,
      bPred,
      qDetail,
      warpPred3,
      isDetailInter,
      isFlowWarpedDetail,
      parsed.detailStep,
      parsed.padH,
      parsed.padW,
      parsed.height,
      parsed.width,
      needRefs
    );
    const gpuMs = performance.now() - tGpu0;

    return {
      backend: "WebGPU Compute (WGSL)",
      adapterLabel: this.adapterLabel,
      rgba: gpuRes.rgba,
      ll1Ref: gpuRes.ll1,
      ycbcrRef: gpuRes.ycbcr,
      qDetailDpb: gpuRes.qDetailDpb,
      width: parsed.width,
      height: parsed.height,
      nalBytes: activeNal.length,
      parsed,
      provenanceVerified: ent.provenanceVerified,
      computedDigest: ent.computedDigest,
      computedDigestHex: bytesToHex(ent.computedDigest),
      stcSignatureBytes: ent.stcExtracted ? ent.stcExtracted.length : 0,
      timings: {
        ...ent.timings,
        gpuSynthesisAndIdwtMs: gpuMs,
        totalMs: performance.now() - tTotal0,
      },
    };
  }

  async decodeContainer(uint8Stream, options = {}) {
    const activeStream = options.sfuDropDetail
      ? stripContainerDetailSfu(uint8Stream, Boolean(options.sfuLeafOnly))
      : uint8Stream;
    const container = unpackRv1Container(activeStream);
    const gopSize = container.gopSize || 32;

    const ll1Refs = new Map();
    const qDetailRefs = new Map();
    const ycbcrRefs = new Map();
    const digestRefs = new Map();

    let anchorDigest = null;
    let lastGopId = null;
    let gopOrdinal = -1;
    let gop0KemCt = null;
    let currentGopSecret = null;
    let currentExpectedSig = null;
    let currentExpectedDigest = null;
    let gopSecretMissingReason = null;
    const frames = [];

    for (let i = 0; i < container.frames.length; i++) {
      const entry = container.frames[i];
      const isIntra = entry.frameType === 0 || entry.frameIdx === 0;
      if (isIntra || entry.gopId !== lastGopId) {
        ll1Refs.clear();
        qDetailRefs.clear();
        ycbcrRefs.clear();
        digestRefs.clear();
        anchorDigest = null;
        lastGopId = entry.gopId;
        gopOrdinal++;
        gopSecretMissingReason = null;

        const hasPqcHdr = Boolean(entry.flags & 1);
        const kemCt =
          hasPqcHdr && entry.nalBytes.length >= 22 + 1088
            ? entry.nalBytes.subarray(22, 22 + 1088)
            : null;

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
            gopSecretMissingReason = `Missing decryption secret for GOP #${entry.gopId} (new ML-KEM-768 encapsulation; pass gopMasterSecrets, resolveGopSecret, or decapsulateKem)`;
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
      let frameError = null;
      let res = null;
      try {
        if (gopSecretMissingReason) {
          throw new Error(gopSecretMissingReason);
        }
        res = await this.decodeNal(entry.nalBytes, {
          masterSecretBytes: currentGopSecret,
          expectedStcSignatureBytes: isIntra ? currentExpectedSig : null,
          expectedProvenanceDigestBytes: isIntra ? currentExpectedDigest : null,
          gopAnchorDigestBytes: isIntra ? null : anchorDigest,
          refFrameDigestBytes: isIntra ? null : digestRefs.get(entry.refIdx) || null,
          ll1Ref: isIntra ? null : ll1Refs.get(entry.refIdx) || null,
          qDetailRef: isIntra ? null : qDetailRefs.get(entry.refIdx) || null,
          ycbcrRef: isIntra ? null : ycbcrRefs.get(entry.refIdx) || null,
          returnRefs: isRef,
          sfuDropDetail: false, // already stripped at container level if requested
        });
      } catch (err) {
        frameError = err;
      }

      if (res) {
        if (isIntra) {
          anchorDigest = res.computedDigest;
        }
        if (isRef) {
          if (res.ll1Ref) ll1Refs.set(entry.frameIdx, res.ll1Ref);
          if (res.qDetailDpb) qDetailRefs.set(entry.frameIdx, res.qDetailDpb);
          if (res.ycbcrRef) ycbcrRefs.set(entry.frameIdx, res.ycbcrRef);
          digestRefs.set(entry.frameIdx, res.computedDigest);
        }
      }

      const hopDepth = isIntra ? 0 : computeGopHopDepth(entry.frameIdx, gopSize);
      const frameRecord = {
        index: i,
        gopId: entry.gopId,
        frameIdx: entry.frameIdx,
        refIdx: entry.refIdx,
        frameType: entry.frameType,
        hopDepth,
        isReference: isRef,
        qLevel: entry.qLevel,
        nalBytes: entry.nalBytes.length,
        error: frameError ? frameError.message : null,
        result: res,
        provenanceVerified: frameError ? false : res.provenanceVerified,
      };
      frames.push(frameRecord);
      if (typeof options.onFrame === "function") {
        await options.onFrame(frameRecord, i, container.frames.length);
      }
    }

    return {
      container,
      streamBytes: activeStream.length,
      frames,
    };
  }

  async _runWebGpuSynthesisAndIdwt(
    yHat,
    bPred,
    qDetail,
    warpPred3,
    isDetailInter,
    isFlowWarpedDetail,
    detailStep,
    padH,
    padW,
    origH,
    origW,
    needRefs = false
  ) {
    const dev = this.device;
    const w = this.gpuWeights;
    const p = this.pipelines;

    const h16 = padH >> 4;
    const w16 = padW >> 4;
    const h8 = padH >> 3;
    const w8 = padW >> 3;
    const h4 = padH >> 2;
    const w4 = padW >> 2;
    const h2 = padH >> 1;
    const w2 = padW >> 1;
    const hw4 = h4 * w4;
    const hw2 = h2 * w2;

    const hasDetailStream = Boolean(qDetail);
    const hasDetailPriorGpu = Boolean(w["detail_predictor.in_proj.weight"]);
    const useGpuDetailPrior = hasDetailPriorGpu && (!hasDetailStream || !isDetailInter);

    const mkStorage = (numF32, extraUsage = 0) =>
      dev.createBuffer({
        size: Math.max(16, numF32 * 4),
        usage: GPUBufferUsage.STORAGE | extraUsage,
      });

    const bufYHat = mkStorage(yHat.length, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufYHat, 0, yHat);

    let bufBPred = null;
    if (bPred) {
      bufBPred = mkStorage(bPred.length, GPUBufferUsage.COPY_DST);
      dev.queue.writeBuffer(bufBPred, 0, bPred);
    }

    const lh1 = new Float32Array(3 * hw2);
    const hl1 = new Float32Array(3 * hw2);
    const hh1 = new Float32Array(3 * hw2);
    const sHH = detailStep * 1.35;

    let detResidual3 = null;
    let detResidualMode = 0; // 0: d_base_pred only (SFU), 2: d_base_pred + res, 3: 0.35 * d_base_pred + res
    if (useGpuDetailPrior) {
      if (hasDetailStream) {
        detResidual3 = new Float32Array(3 * hw2);
        if (isFlowWarpedDetail && warpPred3) {
          detResidualMode = 3;
          for (let i = 0; i < hw2; i++) {
            detResidual3[i] = 0.65 * warpPred3[i] + qDetail[i] * detailStep;
            detResidual3[hw2 + i] = 0.65 * warpPred3[hw2 + i] + qDetail[hw2 + i] * detailStep;
            detResidual3[2 * hw2 + i] = 0.65 * warpPred3[2 * hw2 + i] + qDetail[2 * hw2 + i] * sHH;
          }
        } else {
          detResidualMode = 2;
          for (let i = 0; i < hw2; i++) {
            detResidual3[i] = qDetail[i] * detailStep;
            detResidual3[hw2 + i] = qDetail[hw2 + i] * detailStep;
            detResidual3[2 * hw2 + i] = qDetail[2 * hw2 + i] * sHH;
          }
        }
      }
    } else if (hasDetailStream) {
      for (let i = 0; i < hw2; i++) {
        const wLH = isFlowWarpedDetail && warpPred3 ? warpPred3[i] : 0.0;
        const wHL = isFlowWarpedDetail && warpPred3 ? warpPred3[hw2 + i] : 0.0;
        const wHH = isFlowWarpedDetail && warpPred3 ? warpPred3[2 * hw2 + i] : 0.0;
        lh1[i] = wLH + qDetail[i] * detailStep;
        hl1[i] = wHL + qDetail[hw2 + i] * detailStep;
        hh1[i] = wHH + qDetail[2 * hw2 + i] * sHH;
      }
    }

    const bufLH1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    const bufHL1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    const bufHH1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufLH1, 0, lh1);
    dev.queue.writeBuffer(bufHL1, 0, hl1);
    dev.queue.writeBuffer(bufHH1, 0, hh1);

    let bufDetF = null;
    let bufDetTmp = null;
    let bufDetUp = null;
    let bufDetRes = null;
    let bufDetOut3 = null;
    if (useGpuDetailPrior) {
      bufDetF = mkStorage(24 * hw4);
      bufDetTmp = mkStorage(24 * hw4);
      bufDetUp = mkStorage(12 * hw4);
      bufDetOut3 = mkStorage(3 * hw2, GPUBufferUsage.COPY_SRC);
      if (detResidual3) {
        bufDetRes = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
        dev.queue.writeBuffer(bufDetRes, 0, detResidual3);
      }
    }

    const bufH16A = mkStorage(96 * h16 * w16);
    const bufH16Tmp = mkStorage(96 * h16 * w16);
    const bufUp1 = mkStorage(256 * h16 * w16);
    const bufH8A = mkStorage(64 * h8 * w8);
    const bufH8Tmp = mkStorage(64 * h8 * w8);
    const bufUp2 = mkStorage(48 * h8 * w8);
    const bufBHat = mkStorage(12 * hw4);

    const bufSw2 = mkStorage(3 * h2 * w4);
    const bufDw2 = mkStorage(3 * h2 * w4);
    const bufLL1 = mkStorage(3 * hw2, needRefs ? GPUBufferUsage.COPY_SRC : 0);

    const bufSw1 = mkStorage(3 * padH * w2);
    const bufDw1 = mkStorage(3 * padH * w2);
    const bufYCbCr = mkStorage(3 * padH * padW, needRefs ? GPUBufferUsage.COPY_SRC : 0);

    const rgbaByteLen = origH * origW * 4;
    const bufRgba = dev.createBuffer({
      size: rgbaByteLen,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const bufReadback = dev.createBuffer({
      size: rgbaByteLen,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const ll1ByteLen = 3 * hw2 * 4;
    const ycbcrByteLen = 3 * padH * padW * 4;
    const bufReadLL1 = needRefs
      ? dev.createBuffer({ size: ll1ByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      : null;
    const bufReadYCbCr = needRefs
      ? dev.createBuffer({ size: ycbcrByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      : null;
    const bufReadDet3 =
      needRefs && useGpuDetailPrior && hasDetailStream
        ? dev.createBuffer({ size: ll1ByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
        : null;

    const MAX_PASSES = 32;
    const uStaging = new Uint32Array((MAX_PASSES * UNIFORM_STRIDE) / 4);
    const uniformBuf = dev.createBuffer({
      size: uStaging.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    let passIdx = 0;
    const allocUniform = (inW, inH, inCh, outCh, addRes = 0, applyGelu = 0, outW = 0, outH = 0) => {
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
      return { buffer: uniformBuf, offset: slot * UNIFORM_STRIDE, size: 32 };
    };

    const dispatchesStageA = [];
    const dispatchesStageB = [];

    const addPw = (list, inBuf, weightName, biasName, outBuf, inW, inH, inCh, outCh, addRes, applyGelu) => {
      const u = allocUniform(inW, inH, inCh, outCh, addRes, applyGelu);
      const bg = dev.createBindGroup({
        layout: p.pw1x1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[weightName] } },
          { binding: 3, resource: { buffer: w[biasName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.pw1x1, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };

    const addDw = (list, inBuf, weightName, outBuf, inW, inH, ch) => {
      const u = allocUniform(inW, inH, ch, ch, 0, 1);
      const bg = dev.createBindGroup({
        layout: p.dw3x3.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w[weightName] } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({ pipe: p.dw3x3, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: ch });
    };

    const addResBlock = (list, bufMain, bufTmp, prefix, inW, inH, ch) => {
      addDw(list, bufMain, `${prefix}.dw.weight`, bufTmp, inW, inH, ch);
      addPw(list, bufTmp, `${prefix}.pw.weight`, `${prefix}.pw.bias`, bufMain, inW, inH, ch, ch, 1, 0);
    };

    const addPs2x = (list, inBuf, outBuf, inW, inH, outCh, residualMode = 0, residualBuf = null) => {
      const u = allocUniform(inW, inH, outCh * 4, outCh, residualMode, 0);
      const bg = dev.createBindGroup({
        layout: p.ps2x.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: residualBuf || w.dummy } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      list.push({
        pipe: p.ps2x,
        bg,
        gx: Math.ceil((inW * 2) / 16),
        gy: Math.ceil((inH * 2) / 16),
        gz: outCh,
      });
    };

    const addIdwt = (list, pipe, lowRes, highRes, outBuf, inW, inH, dispW, dispH) => {
      const u = allocUniform(inW, inH, 3, 3);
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

    // Stage A.1: LightweightSynthesisDecoder (71,824 params): [96, H/16, W/16] -> [12, H/4, W/4]
    addPw(dispatchesStageA, bufYHat, "decoder.in_proj.weight", "decoder.in_proj.bias", bufH16A, w16, h16, 96, 96, 0, 1);
    addResBlock(dispatchesStageA, bufH16A, bufH16Tmp, "decoder.res1a", w16, h16, 96);
    addResBlock(dispatchesStageA, bufH16A, bufH16Tmp, "decoder.res1b", w16, h16, 96);
    addPw(dispatchesStageA, bufH16A, "decoder.up1.weight", "decoder.up1.bias", bufUp1, w16, h16, 96, 256, 0, 0);
    addPs2x(dispatchesStageA, bufUp1, bufH8A, w16, h16, 64, 0, null);

    addResBlock(dispatchesStageA, bufH8A, bufH8Tmp, "decoder.res2a", w8, h8, 64);
    addResBlock(dispatchesStageA, bufH8A, bufH8Tmp, "decoder.res2b", w8, h8, 64);
    addResBlock(dispatchesStageA, bufH8A, bufH8Tmp, "decoder.res2c", w8, h8, 64);
    addPw(dispatchesStageA, bufH8A, "decoder.up2.weight", "decoder.up2.bias", bufUp2, w8, h8, 64, 48, 0, 0);
    if (bufBPred) {
      addPs2x(dispatchesStageA, bufUp2, bufBHat, w8, h8, 12, 2, bufBPred);
    } else {
      addPs2x(dispatchesStageA, bufUp2, bufBHat, w8, h8, 12, 1, null);
    }

    // Stage A.2: CrossBandDetailPredictor (1,428 params): [12, H/4, W/4] -> [3, H/2, W/2]
    if (useGpuDetailPrior) {
      addPw(
        dispatchesStageA,
        bufBHat,
        "detail_predictor.in_proj.weight",
        "detail_predictor.in_proj.bias",
        bufDetF,
        w4, h4, 12, 24, 0, 1
      );
      addResBlock(dispatchesStageA, bufDetF, bufDetTmp, "detail_predictor.res", w4, h4, 24);
      addPw(
        dispatchesStageA,
        bufDetF,
        "detail_predictor.out_proj.weight",
        "detail_predictor.out_proj.bias",
        bufDetUp,
        w4, h4, 24, 12, 0, 0
      );
      addPs2x(dispatchesStageA, bufDetUp, bufDetOut3, w4, h4, 3, detResidualMode, bufDetRes);
    }

    // Stage A.3: Level-2 Separable Inverse LeGall 5/3 Lifting DWT -> LL1 [3, H/2, W/2]
    const subBytes4 = 3 * hw4 * 4;
    addIdwt(
      dispatchesStageA,
      p.idwtV,
      { buffer: bufBHat, offset: 0, size: subBytes4 },
      { buffer: bufBHat, offset: subBytes4, size: subBytes4 },
      bufSw2, w4, h4, w4, h4
    );
    addIdwt(
      dispatchesStageA,
      p.idwtV,
      { buffer: bufBHat, offset: 2 * subBytes4, size: subBytes4 },
      { buffer: bufBHat, offset: 3 * subBytes4, size: subBytes4 },
      bufDw2, w4, h4, w4, h4
    );
    addIdwt(dispatchesStageA, p.idwtH, { buffer: bufSw2 }, { buffer: bufDw2 }, bufLL1, w4, h2, w4, h2);

    // Stage B.1: Level-1 Separable Inverse LeGall 5/3 Lifting DWT -> YCbCr [3, padH, padW]
    addIdwt(dispatchesStageB, p.idwtV, { buffer: bufLL1 }, { buffer: bufLH1 }, bufSw1, w2, h2, w2, h2);
    addIdwt(dispatchesStageB, p.idwtV, { buffer: bufHL1 }, { buffer: bufHH1 }, bufDw1, w2, h2, w2, h2);
    addIdwt(dispatchesStageB, p.idwtH, { buffer: bufSw1 }, { buffer: bufDw1 }, bufYCbCr, w2, padH, w2, padH);

    // Stage B.2: Padded BT.709 YCbCr -> Cropped RGBA8
    {
      const u = allocUniform(padW, padH, 3, 4, 0, 0, origW, origH);
      const bg = dev.createBindGroup({
        layout: p.ycbcr2rgba.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: bufYCbCr } },
          { binding: 5, resource: { buffer: bufRgba } },
        ],
      });
      dispatchesStageB.push({
        pipe: p.ycbcr2rgba,
        bg,
        gx: Math.ceil(origW / 16),
        gy: Math.ceil(origH / 16),
        gz: 1,
      });
    }

    dev.queue.writeBuffer(uniformBuf, 0, uStaging);

    const enc = dev.createCommandEncoder();
    for (const d of dispatchesStageA) {
      const pass = enc.beginComputePass();
      pass.setPipeline(d.pipe);
      pass.setBindGroup(0, d.bg);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
      pass.end();
    }

    if (useGpuDetailPrior && bufDetOut3) {
      const lumaPlaneBytes = hw2 * 4;
      enc.copyBufferToBuffer(bufDetOut3, 0, bufLH1, 0, lumaPlaneBytes);
      enc.copyBufferToBuffer(bufDetOut3, lumaPlaneBytes, bufHL1, 0, lumaPlaneBytes);
      enc.copyBufferToBuffer(bufDetOut3, 2 * lumaPlaneBytes, bufHH1, 0, lumaPlaneBytes);
      if (bufReadDet3) {
        enc.copyBufferToBuffer(bufDetOut3, 0, bufReadDet3, 0, ll1ByteLen);
      }
    }
    if (bufReadLL1) {
      enc.copyBufferToBuffer(bufLL1, 0, bufReadLL1, 0, ll1ByteLen);
    }

    for (const d of dispatchesStageB) {
      const pass = enc.beginComputePass();
      pass.setPipeline(d.pipe);
      pass.setBindGroup(0, d.bg);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
      pass.end();
    }

    enc.copyBufferToBuffer(bufRgba, 0, bufReadback, 0, rgbaByteLen);
    if (bufReadYCbCr) {
      enc.copyBufferToBuffer(bufYCbCr, 0, bufReadYCbCr, 0, ycbcrByteLen);
    }
    dev.queue.submit([enc.finish()]);

    const mapPromises = [bufReadback.mapAsync(GPUMapMode.READ)];
    if (bufReadLL1) mapPromises.push(bufReadLL1.mapAsync(GPUMapMode.READ));
    if (bufReadYCbCr) mapPromises.push(bufReadYCbCr.mapAsync(GPUMapMode.READ));
    if (bufReadDet3) mapPromises.push(bufReadDet3.mapAsync(GPUMapMode.READ));
    await Promise.all(mapPromises);

    const outRgba = new Uint8ClampedArray(bufReadback.getMappedRange().slice(0));
    bufReadback.unmap();

    let ll1Out = null;
    let ycbcrOut = null;
    let qDetailDpb = qDetail;
    if (bufReadLL1) {
      ll1Out = new Float32Array(bufReadLL1.getMappedRange().slice(0));
      bufReadLL1.unmap();
    }
    if (bufReadYCbCr) {
      ycbcrOut = new Float32Array(bufReadYCbCr.getMappedRange().slice(0));
      bufReadYCbCr.unmap();
    }
    if (bufReadDet3) {
      const detRec3 = new Float32Array(bufReadDet3.getMappedRange().slice(0));
      bufReadDet3.unmap();
      qDetailDpb = quantizeContinuousLumaDetailJs(detRec3, detailStep, qDetail);
    } else if (needRefs && hasDetailStream && isFlowWarpedDetail && warpPred3) {
      const detRec3 = new Float32Array(3 * hw2);
      for (let i = 0; i < hw2; i++) {
        detRec3[i] = lh1[i];
        detRec3[hw2 + i] = hl1[i];
        detRec3[2 * hw2 + i] = hh1[i];
      }
      qDetailDpb = quantizeContinuousLumaDetailJs(detRec3, detailStep, qDetail);
    }

    const toDestroy = [
      bufYHat, bufBPred, bufLH1, bufHL1, bufHH1,
      bufDetF, bufDetTmp, bufDetUp, bufDetRes, bufDetOut3,
      bufH16A, bufH16Tmp, bufUp1, bufH8A, bufH8Tmp, bufUp2, bufBHat,
      bufSw2, bufDw2, bufLL1, bufSw1, bufDw1, bufYCbCr,
      bufRgba, bufReadback, bufReadLL1, bufReadYCbCr, bufReadDet3, uniformBuf,
    ];
    for (const b of toDestroy) {
      if (b) b.destroy();
    }
    return { rgba: outRgba, ll1: ll1Out, ycbcr: ycbcrOut, qDetailDpb };
  }
}
