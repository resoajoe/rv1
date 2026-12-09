/**
 * Resoa-V1 (RV1) WebGPU Real-Time Browser Decoder Pipeline
 *
 * Executes:
 *   1. Synthesis Decoder (68,752 params / 137.5 KB FP16): in_proj -> 2x (DepthwiseResBlock + Pointwise + PixelShuffle2x) -> out_proj
 *   2. Exact 2-Level Separable Inverse LeGall 5/3 Lifting DWT (vertical -> horizontal)
 *   3. BT.709 YCbCr -> RGBA8 display conversion
 */

export class Rv1WebGpuDecoder {
  constructor(device, shaderModule, weightBuffer, manifest) {
    this.device = device;
    this.manifest = manifest;
    this.weightBuffer = weightBuffer;
    this.pipelines = {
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
  }

  static async create(wgslUrl, weightsBinUrl, manifestUrl) {
    if (!navigator.gpu) throw new Error("WebGPU not supported in this browser");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    const device = await adapter.requestDevice();
    const [wgslCode, binData, manifest] = await Promise.all([
      fetch(wgslUrl).then((r) => r.text()),
      fetch(weightsBinUrl).then((r) => r.arrayBuffer()),
      fetch(manifestUrl).then((r) => r.json()),
    ]);
    const shaderModule = device.createShaderModule({ code: wgslCode });
    const weightBuffer = device.createBuffer({
      size: binData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(weightBuffer, 0, binData);
    return new Rv1WebGpuDecoder(device, shaderModule, weightBuffer, manifest);
  }

  dispatch2D(pass, pipeline, bindGroup, width, height, channels = 1) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), channels);
  }
}
