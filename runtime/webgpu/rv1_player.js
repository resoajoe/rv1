/**
 * Resoa-V1 (RV1) v1.4 WebGPU Real-Time Browser Decoder Pipeline
 *
 * Executes end-to-end decoding of binary .rv1 v1.4 packets in the browser:
 *   1. Binary NAL parsing, SHAKE-256 Fisher-Yates hyperprior decryption, 3-Wavefront SC-ChARM
 *      14-bit rANS decoding, 4:2:0 2D-context detail rANS, and Wet-Paper STC (h=7) provenance check.
 *   2. WebGPU WGSL Compute Pipeline (rv1_decode.wgsl):
 *      - 71,824-param (143.6 KB FP16) LightweightSynthesisDecoder (15 fused WGSL dispatches)
 *      - Exact 2-Level Separable Inverse LeGall 5/3 Lifting DWT (6 WGSL dispatches)
 *      - Padded BT.709 YCbCr -> Cropped RGBA8 display buffer (1 WGSL dispatch)
 *   3. Automatic TypedArray CPU fallback when WebGPU is unavailable in the host browser.
 */

import {
  bytesToHex,
  decodeRv1EntropyAndStc,
  loadClientWeights,
  stripDetailLayerSfu,
  synthesizeAndReconstructCpu,
} from "./rv1_bitstream_web.js";

const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment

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
            if (name.startsWith("decoder.")) {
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
    const { parsed, yHat, qDetail } = ent;

    if (!this.device) {
      const tSynth0 = performance.now();
      const rgba = synthesizeAndReconstructCpu(
        yHat,
        qDetail,
        parsed.detailStep,
        parsed.padH,
        parsed.padW,
        parsed.height,
        parsed.width,
        this.clientWeights
      );
      const synthIdwtMs = performance.now() - tSynth0;
      return {
        backend: "CPU TypedArray Fallback",
        adapterLabel: this.adapterLabel,
        rgba,
        width: parsed.width,
        height: parsed.height,
        nalBytes: activeNal.length,
        parsed,
        provenanceVerified: ent.provenanceVerified,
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
    const rgba = await this._runWebGpuSynthesisAndIdwt(
      yHat,
      qDetail,
      parsed.detailStep,
      parsed.padH,
      parsed.padW,
      parsed.height,
      parsed.width
    );
    const gpuMs = performance.now() - tGpu0;

    return {
      backend: "WebGPU Compute (WGSL)",
      adapterLabel: this.adapterLabel,
      rgba,
      width: parsed.width,
      height: parsed.height,
      nalBytes: activeNal.length,
      parsed,
      provenanceVerified: ent.provenanceVerified,
      computedDigestHex: bytesToHex(ent.computedDigest),
      stcSignatureBytes: ent.stcExtracted ? ent.stcExtracted.length : 0,
      timings: {
        ...ent.timings,
        gpuSynthesisAndIdwtMs: gpuMs,
        totalMs: performance.now() - tTotal0,
      },
    };
  }

  async _runWebGpuSynthesisAndIdwt(yHat, qDetail, detailStep, padH, padW, origH, origW) {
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

    const mkStorage = (numF32, extraUsage = 0) =>
      dev.createBuffer({
        size: Math.max(16, numF32 * 4),
        usage: GPUBufferUsage.STORAGE | extraUsage,
      });

    const bufYHat = mkStorage(yHat.length, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufYHat, 0, yHat);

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
    const bufLH1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    const bufHL1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    const bufHH1 = mkStorage(3 * hw2, GPUBufferUsage.COPY_DST);
    dev.queue.writeBuffer(bufLH1, 0, lh1);
    dev.queue.writeBuffer(bufHL1, 0, hl1);
    dev.queue.writeBuffer(bufHH1, 0, hh1);

    const bufH16A = mkStorage(96 * h16 * w16);
    const bufH16Tmp = mkStorage(96 * h16 * w16);
    const bufUp1 = mkStorage(256 * h16 * w16);
    const bufH8A = mkStorage(64 * h8 * w8);
    const bufH8Tmp = mkStorage(64 * h8 * w8);
    const bufUp2 = mkStorage(48 * h8 * w8);
    const bufBHat = mkStorage(12 * hw4);

    const bufSw2 = mkStorage(3 * h2 * w4);
    const bufDw2 = mkStorage(3 * h2 * w4);
    const bufLL1 = mkStorage(3 * hw2);

    const bufSw1 = mkStorage(3 * padH * w2);
    const bufDw1 = mkStorage(3 * padH * w2);
    const bufYCbCr = mkStorage(3 * padH * padW);

    const rgbaByteLen = origH * origW * 4;
    const bufRgba = dev.createBuffer({
      size: rgbaByteLen,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const bufReadback = dev.createBuffer({
      size: rgbaByteLen,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    // Pack all 22 pass uniforms into one 256B-aligned uniform buffer
    const MAX_PASSES = 24;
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

    const dispatches = [];
    const addPw = (inBuf, weightName, biasName, outBuf, inW, inH, inCh, outCh, addRes, applyGelu) => {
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
      dispatches.push({ pipe: p.pw1x1, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: outCh });
    };

    const addDw = (inBuf, weightName, outBuf, inW, inH, ch) => {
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
      dispatches.push({ pipe: p.dw3x3, bg, gx: Math.ceil(inW / 16), gy: Math.ceil(inH / 16), gz: ch });
    };

    const addResBlock = (bufMain, bufTmp, prefix, inW, inH, ch) => {
      addDw(bufMain, `${prefix}.dw.weight`, bufTmp, inW, inH, ch);
      addPw(bufTmp, `${prefix}.pw.weight`, `${prefix}.pw.bias`, bufMain, inW, inH, ch, ch, 1, 0);
    };

    const addPs2x = (inBuf, outBuf, inW, inH, outCh, addNeutralPrior) => {
      const u = allocUniform(inW, inH, outCh * 4, outCh, addNeutralPrior ? 1 : 0, 0);
      const bg = dev.createBindGroup({
        layout: p.ps2x.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: w.dummy } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      dispatches.push({
        pipe: p.ps2x,
        bg,
        gx: Math.ceil((inW * 2) / 16),
        gy: Math.ceil((inH * 2) / 16),
        gz: outCh,
      });
    };

    // 1. LightweightSynthesisDecoder (71,824 params): [96, H/16, W/16] -> [12, H/4, W/4]
    addPw(bufYHat, "decoder.in_proj.weight", "decoder.in_proj.bias", bufH16A, w16, h16, 96, 96, 0, 1);
    addResBlock(bufH16A, bufH16Tmp, "decoder.res1a", w16, h16, 96);
    addResBlock(bufH16A, bufH16Tmp, "decoder.res1b", w16, h16, 96);
    addPw(bufH16A, "decoder.up1.weight", "decoder.up1.bias", bufUp1, w16, h16, 96, 256, 0, 0);
    addPs2x(bufUp1, bufH8A, w16, h16, 64, false);

    addResBlock(bufH8A, bufH8Tmp, "decoder.res2a", w8, h8, 64);
    addResBlock(bufH8A, bufH8Tmp, "decoder.res2b", w8, h8, 64);
    addResBlock(bufH8A, bufH8Tmp, "decoder.res2c", w8, h8, 64);
    addPw(bufH8A, "decoder.up2.weight", "decoder.up2.bias", bufUp2, w8, h8, 64, 48, 0, 0);
    addPs2x(bufUp2, bufBHat, w8, h8, 12, true); // +0.5 I-frame neutral_base_prior on LL2_Y

    // 2. Level-2 Separable Inverse LeGall 5/3 Lifting DWT -> LL1 [3, H/2, W/2]
    const subBytes4 = 3 * hw4 * 4; // Always multiple of 12,288 = 48 * 256 bytes!
    const addIdwt = (pipe, lowRes, highRes, outBuf, inW, inH, dispW, dispH) => {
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
      dispatches.push({ pipe, bg, gx: Math.ceil(dispW / 16), gy: Math.ceil(dispH / 16), gz: 3 });
    };

    addIdwt(
      p.idwtV,
      { buffer: bufBHat, offset: 0, size: subBytes4 },
      { buffer: bufBHat, offset: subBytes4, size: subBytes4 },
      bufSw2, w4, h4, w4, h4
    );
    addIdwt(
      p.idwtV,
      { buffer: bufBHat, offset: 2 * subBytes4, size: subBytes4 },
      { buffer: bufBHat, offset: 3 * subBytes4, size: subBytes4 },
      bufDw2, w4, h4, w4, h4
    );
    addIdwt(p.idwtH, { buffer: bufSw2 }, { buffer: bufDw2 }, bufLL1, w4, h2, w4, h2);

    // 3. Level-1 Separable Inverse LeGall 5/3 Lifting DWT -> YCbCr [3, padH, padW]
    addIdwt(p.idwtV, { buffer: bufLL1 }, { buffer: bufLH1 }, bufSw1, w2, h2, w2, h2);
    addIdwt(p.idwtV, { buffer: bufHL1 }, { buffer: bufHH1 }, bufDw1, w2, h2, w2, h2);
    addIdwt(p.idwtH, { buffer: bufSw1 }, { buffer: bufDw1 }, bufYCbCr, w2, padH, w2, padH);

    // 4. Padded BT.709 YCbCr -> Cropped RGBA8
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
      dispatches.push({
        pipe: p.ycbcr2rgba,
        bg,
        gx: Math.ceil(origW / 16),
        gy: Math.ceil(origH / 16),
        gz: 1,
      });
    }

    dev.queue.writeBuffer(uniformBuf, 0, uStaging);

    const enc = dev.createCommandEncoder();
    for (const d of dispatches) {
      const pass = enc.beginComputePass();
      pass.setPipeline(d.pipe);
      pass.setBindGroup(0, d.bg);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
      pass.end();
    }
    enc.copyBufferToBuffer(bufRgba, 0, bufReadback, 0, rgbaByteLen);
    dev.queue.submit([enc.finish()]);

    await bufReadback.mapAsync(GPUMapMode.READ);
    const outRgba = new Uint8ClampedArray(bufReadback.getMappedRange().slice(0));
    bufReadback.unmap();

    for (const b of [
      bufYHat, bufLH1, bufHL1, bufHH1, bufH16A, bufH16Tmp, bufUp1, bufH8A, bufH8Tmp,
      bufUp2, bufBHat, bufSw2, bufDw2, bufLL1, bufSw1, bufDw1, bufYCbCr, bufRgba, bufReadback, uniformBuf,
    ]) {
      b.destroy();
    }
    return outRgba;
  }
}
