// Resoa-V1 (RV1) v1.6 Full-Stack WebGPU Compute Shaders (rv1_decode.wgsl)
//
// Executes the ENTIRE RV1 v1.6 client neural + wavelet + motion + TCM stack on WebGPU:
//   1. Hyperprior Synthesis `hyper.h_s` (64 @ H/64 -> 144 @ H/16)
//   2. Phase-Coherent Motion Synthesis (`ms_stage1`, `ms_stage2`), Bilinear `LL1` & `H/8` DCVC-TCM
//      Feature Warping, 5x5 Stride-2 LeGall 5/3 Forward DWT, `warp_refine`, `tcm_ent_proj`, `tcm_base_head`,
//      and Full-Res Luma Detail Flow-Warp + 1-Level Forward 5/3 Lifting DWT
//   3. 3-Wavefront Dual-Slice Spatial-Channel Checkerboard Context (`SC-ChARM`) + GPU `u8->u32` `sidx` Packing
//   4. 71,824-param (143.6 KB FP16) `LightweightSynthesisDecoder` (with zero-cost `H/8` `f_hat` extraction)
//   5. 1,428-param (2.86 KB FP16) `CrossBandDetailPredictor` + Luma Detail Composition & DPB Quantization
//   6. Exact 2-Level Separable Inverse LeGall 5/3 Lifting DWT
//   7. Padded BT.709 SDR / BT.2020-NCL 10-Bit PQ HDR YCbCr -> Cropped RGBA8 Canvas Conversion
//
// All compute entry points bind exclusively on @group(0) for zero empty bind-group validation warnings.

struct ConvUniforms {
    in_w: u32,
    in_h: u32,
    in_ch: u32,
    out_ch: u32,
    add_residual: u32,
    apply_gelu: u32,
    out_w: u32,
    out_h: u32,
};

@group(0) @binding(0) var<uniform> conv_u: ConvUniforms;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(3) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> rgba8_out: array<u32>;
@group(0) @binding(6) var<storage, read> aux_buf: array<f32>;
@group(0) @binding(7) var<storage, read> aux2_buf: array<f32>;

fn erf_approx(x: f32) -> f32 {
    let sign_x = select(-1.0, 1.0, x >= 0.0);
    let ax = min(abs(x), 8.0);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let y = 1.0 - poly * exp(-ax * ax);
    return sign_x * y;
}

fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865475));
}

fn apply_act(x: f32, mode: u32) -> f32 {
    if (mode == 1u) {
        return gelu(x);
    }
    if (mode == 2u) {
        return select(0.2 * x, x, x >= 0.0);
    }
    return x;
}

fn log_sigma_to_sidx(log_s: f32) -> u32 {
    let ls = clamp(log_s, -2.2, 3.6);
    let idx = i32(floor((ls + 2.207274913) * 10.6848905 + 0.5));
    return u32(clamp(idx, 0, 63));
}

// Pass 1a: Depthwise 3x3 Convolution + GELU  [C, H, W] -> [C, H, W]
@compute @workgroup_size(16, 16, 1)
fn depthwise_conv3x3_gelu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    if (x >= conv_u.in_w || y >= conv_u.in_h || c >= conv_u.in_ch) {
        return;
    }

    let hw = conv_u.in_w * conv_u.in_h;
    let c_off = c * hw;
    let w_off = c * 9u;
    var acc: f32 = 0.0;

    for (var ky: i32 = -1; ky <= 1; ky = ky + 1) {
        let sy = i32(y) + ky;
        let in_y_bounds = sy >= 0 && sy < i32(conv_u.in_h);
        for (var kx: i32 = -1; kx <= 1; kx = kx + 1) {
            let sx = i32(x) + kx;
            if (in_y_bounds && sx >= 0 && sx < i32(conv_u.in_w)) {
                let in_idx = c_off + u32(sy) * conv_u.in_w + u32(sx);
                let w_idx = w_off + u32(ky + 1) * 3u + u32(kx + 1);
                acc += input_buf[in_idx] * weight_buf[w_idx];
            }
        }
    }
    output_buf[c_off + y * conv_u.in_w + x] = gelu(acc);
}

// Pass 1b: General Depthwise kSize x kSize Convolution (add_residual = kSize in {3, 5}, apply_gelu = act_mode)
@compute @workgroup_size(16, 16, 1)
fn depthwise_conv_general(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    if (x >= conv_u.in_w || y >= conv_u.in_h || c >= conv_u.in_ch) {
        return;
    }

    let k_size = conv_u.add_residual;
    let pad = i32(k_size >> 1u);
    let kk = k_size * k_size;
    let hw = conv_u.in_w * conv_u.in_h;
    let c_off = c * hw;
    let w_off = c * kk;
    var acc: f32 = 0.0;

    for (var ky: i32 = -pad; ky <= pad; ky = ky + 1) {
        let sy = i32(y) + ky;
        if (sy >= 0 && sy < i32(conv_u.in_h)) {
            let r_off = c_off + u32(sy) * conv_u.in_w;
            let kw_row = w_off + u32(ky + pad) * k_size + u32(pad);
            for (var kx: i32 = -pad; kx <= pad; kx = kx + 1) {
                let sx = i32(x) + kx;
                if (sx >= 0 && sx < i32(conv_u.in_w)) {
                    acc += input_buf[r_off + u32(sx)] * weight_buf[kw_row + u32(kx)];
                }
            }
        }
    }
    output_buf[c_off + y * conv_u.in_w + x] = apply_act(acc, conv_u.apply_gelu);
}

// Pass 1c: Dense 3x3 Convolution with stride in {1, 2} (add_residual = stride, apply_gelu = act_mode)
// Padding = 1, out_w = conv_u.out_w, out_h = conv_u.out_h
@compute @workgroup_size(8, 8, 1)
fn dense_conv3x3_stride(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let oc = gid.z;
    if (ox >= conv_u.out_w || oy >= conv_u.out_h || oc >= conv_u.out_ch) {
        return;
    }

    let stride = max(1u, conv_u.add_residual);
    let in_hw = conv_u.in_w * conv_u.in_h;
    let out_hw = conv_u.out_w * conv_u.out_h;
    let base_y = i32(oy * stride);
    let base_x = i32(ox * stride);
    var acc: f32 = bias_buf[oc];

    for (var ic: u32 = 0u; ic < conv_u.in_ch; ic = ic + 1u) {
        let in_c = ic * in_hw;
        let w_base = (oc * conv_u.in_ch + ic) * 9u;
        for (var ky: i32 = -1; ky <= 1; ky = ky + 1) {
            let sy = base_y + ky;
            if (sy >= 0 && sy < i32(conv_u.in_h)) {
                let r_in = in_c + u32(sy) * conv_u.in_w;
                let kw_row = w_base + u32(ky + 1) * 3u;
                for (var kx: i32 = -1; kx <= 1; kx = kx + 1) {
                    let sx = base_x + kx;
                    if (sx >= 0 && sx < i32(conv_u.in_w)) {
                        acc += input_buf[r_in + u32(sx)] * weight_buf[kw_row + u32(kx + 1)];
                    }
                }
            }
        }
    }
    output_buf[oc * out_hw + oy * conv_u.out_w + ox] = apply_act(acc, conv_u.apply_gelu);
}

// Pass 2a: Pointwise 1x1 Convolution (+ optional activation, + optional residual accumulate into output_buf)
@compute @workgroup_size(16, 16, 1)
fn pointwise_conv1x1_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc = gid.z;
    if (x >= conv_u.in_w || y >= conv_u.in_h || oc >= conv_u.out_ch) {
        return;
    }

    let hw = conv_u.in_w * conv_u.in_h;
    let pix = y * conv_u.in_w + x;
    let w_row = oc * conv_u.in_ch;
    var acc: f32 = bias_buf[oc];

    for (var ic: u32 = 0u; ic < conv_u.in_ch; ic = ic + 1u) {
        acc += input_buf[ic * hw + pix] * weight_buf[w_row + ic];
    }
    acc = apply_act(acc, conv_u.apply_gelu);

    let out_idx = oc * hw + pix;
    if (conv_u.add_residual != 0u) {
        output_buf[out_idx] = output_buf[out_idx] + acc;
    } else {
        output_buf[out_idx] = acc;
    }
}

// Pass 2b: Pointwise 1x1 over Virtual Channel Concat([input_buf (in_ch), aux_buf[out_h..] (out_w)])
// Avoids allocating & copying concatenated context buffers:
//   - input_buf provides first `in_ch` channels
//   - aux_buf provides next `out_w` channels starting at channel offset `out_h` (so sub-slices like raw[14..26] work zero-copy!)
@compute @workgroup_size(16, 16, 1)
fn pointwise_conv1x1_concat2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc = gid.z;
    if (x >= conv_u.in_w || y >= conv_u.in_h || oc >= conv_u.out_ch) {
        return;
    }

    let hw = conv_u.in_w * conv_u.in_h;
    let pix = y * conv_u.in_w + x;
    let ch1 = conv_u.in_ch;
    let ch2 = conv_u.out_w;
    let aux_ch_off = conv_u.out_h;
    let total_in = ch1 + ch2;
    let w_row = oc * total_in;
    var acc: f32 = bias_buf[oc];

    for (var ic: u32 = 0u; ic < ch1; ic = ic + 1u) {
        acc += input_buf[ic * hw + pix] * weight_buf[w_row + ic];
    }
    for (var ic2: u32 = 0u; ic2 < ch2; ic2 = ic2 + 1u) {
        acc += aux_buf[(aux_ch_off + ic2) * hw + pix] * weight_buf[w_row + ch1 + ic2];
    }
    acc = apply_act(acc, conv_u.apply_gelu);

    let out_idx = oc * hw + pix;
    if (conv_u.add_residual != 0u) {
        output_buf[out_idx] = output_buf[out_idx] + acc;
    } else {
        output_buf[out_idx] = acc;
    }
}

// Pass 2c: Pointwise 1x1 over Virtual Channel Concat([input_buf (in_ch), aux_buf (out_w), aux2_buf (out_h)])
@compute @workgroup_size(16, 16, 1)
fn pointwise_conv1x1_concat3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc = gid.z;
    if (x >= conv_u.in_w || y >= conv_u.in_h || oc >= conv_u.out_ch) {
        return;
    }

    let hw = conv_u.in_w * conv_u.in_h;
    let pix = y * conv_u.in_w + x;
    let ch1 = conv_u.in_ch;
    let ch2 = conv_u.out_w;
    let ch3 = conv_u.out_h;
    let total_in = ch1 + ch2 + ch3;
    let w_row = oc * total_in;
    var acc: f32 = bias_buf[oc];

    for (var ic: u32 = 0u; ic < ch1; ic = ic + 1u) {
        acc += input_buf[ic * hw + pix] * weight_buf[w_row + ic];
    }
    for (var ic2: u32 = 0u; ic2 < ch2; ic2 = ic2 + 1u) {
        acc += aux_buf[ic2 * hw + pix] * weight_buf[w_row + ch1 + ic2];
    }
    for (var ic3: u32 = 0u; ic3 < ch3; ic3 = ic3 + 1u) {
        acc += aux2_buf[ic3 * hw + pix] * weight_buf[w_row + ch1 + ch2 + ic3];
    }
    acc = apply_act(acc, conv_u.apply_gelu);

    let out_idx = oc * hw + pix;
    if (conv_u.add_residual != 0u) {
        output_buf[out_idx] = output_buf[out_idx] + acc;
    } else {
        output_buf[out_idx] = acc;
    }
}

// Pass 3: PixelShuffle(2)  [out_ch * 4, in_h, in_w] -> [out_ch, in_h * 2, in_w * 2]
// add_residual == 0u: plain PixelShuffle (+ apply_act(val, apply_gelu))
// add_residual == 1u: adds I-frame neutral_base_prior (+0.5 on oc == 0)
// add_residual == 2u: adds tensor from weight_buf (P-frame b_pred or CrossBandDetailPredictor + dequant(q))
// add_residual == 3u: fused 0.35 * d_base_pred + weight_buf (inter_fused_prior_warp mode)
// add_residual == 4u: accumulates in-place onto output_buf (motion.tcm_base_head -> b_warp)
@compute @workgroup_size(16, 16, 1)
fn pixel_shuffle_2x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let oc = gid.z;
    let out_w = conv_u.in_w * 2u;
    let out_h = conv_u.in_h * 2u;
    if (ox >= out_w || oy >= out_h || oc >= conv_u.out_ch) {
        return;
    }

    let ix = ox >> 1u;
    let iy = oy >> 1u;
    let sub_y = oy & 1u;
    let sub_x = ox & 1u;
    let ic = oc * 4u + sub_y * 2u + sub_x;

    let in_hw = conv_u.in_w * conv_u.in_h;
    let out_hw = out_w * out_h;
    let dst_idx = oc * out_hw + oy * out_w + ox;
    var val: f32 = apply_act(input_buf[ic * in_hw + iy * conv_u.in_w + ix], conv_u.apply_gelu);

    if (conv_u.add_residual == 1u && oc == 0u) {
        val += 0.5;
    } else if (conv_u.add_residual == 2u) {
        val += weight_buf[dst_idx];
    } else if (conv_u.add_residual == 3u) {
        val = 0.35 * val + weight_buf[dst_idx];
    } else if (conv_u.add_residual == 4u) {
        output_buf[dst_idx] = output_buf[dst_idx] + val;
        return;
    }
    output_buf[dst_idx] = val;
}

// =====================================================================
// MOTION, BILINEAR WARP, DCVC-TCM & FORWARD 5/3 WAVELET KERNELS
// =====================================================================

// Bilinear 2x Flow Upsample (align_corners = true, scale = 2.0): input_buf [2+, in_h, in_w] -> output_buf [2, out_h, out_w]
@compute @workgroup_size(16, 16, 1)
fn upsample_flow_2x_align_corners(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let c = gid.z;
    if (ox >= conv_u.out_w || oy >= conv_u.out_h || c >= 2u) {
        return;
    }

    let in_w = conv_u.in_w;
    let in_h = conv_u.in_h;
    let out_w = conv_u.out_w;
    let out_h = conv_u.out_h;
    let ry = select(0.0, f32(in_h - 1u) / f32(out_h - 1u), out_h > 1u);
    let rx = select(0.0, f32(in_w - 1u) / f32(out_w - 1u), out_w > 1u);

    let sy = f32(oy) * ry;
    let sx = f32(ox) * rx;
    let y0 = u32(floor(sy));
    let x0 = u32(floor(sx));
    let y1 = min(in_h - 1u, y0 + 1u);
    let x1 = min(in_w - 1u, x0 + 1u);
    let wy = sy - f32(y0);
    let wx = sx - f32(x0);
    let iwy = 1.0 - wy;
    let iwx = 1.0 - wx;

    let c_in = c * in_h * in_w;
    let v =
        input_buf[c_in + y0 * in_w + x0] * (iwx * iwy) +
        input_buf[c_in + y0 * in_w + x1] * (wx * iwy) +
        input_buf[c_in + y1 * in_w + x0] * (iwx * wy) +
        input_buf[c_in + y1 * in_w + x1] * (wx * wy);
    output_buf[c * out_h * out_w + oy * out_w + ox] = v * 2.0;
}

// 4x4 Average-Pool Flow Downsample * 0.25 for H/8 DCVC-TCM Warp: flow_half [2, H/2, W/2] -> flow_h8 [2, H/8, W/8]
@compute @workgroup_size(16, 16, 1)
fn downsample_flow_4x_tcm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let c = gid.z;
    if (ox >= conv_u.out_w || oy >= conv_u.out_h || c >= 2u) {
        return;
    }

    let in_w = conv_u.in_w;
    let c_in = c * conv_u.in_h * in_w;
    var acc: f32 = 0.0;
    let by = oy * 4u;
    let bx = ox * 4u;
    for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
        let r = c_in + (by + dy) * in_w + bx;
        for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
            acc += input_buf[r + dx];
        }
    }
    // avg_pool2d(4x4) divides by 16.0, then * 0.25 coordinate scale => / 64.0
    output_buf[c * conv_u.out_h * conv_u.out_w + oy * conv_u.out_w + ox] = acc * (1.0 / 64.0);
}

// Bilinear Border-Clamped Latent/Feature Warp: input_buf = ref [C, H, W], weight_buf = flow [2, H, W] -> output_buf [C, H, W]
@compute @workgroup_size(16, 16, 1)
fn warp_latent_border(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W = conv_u.in_w;
    let H = conv_u.in_h;
    if (x >= W || y >= H || c >= conv_u.in_ch) {
        return;
    }

    let hw = H * W;
    let p = y * W + x;
    let max_x = f32(W - 1u);
    let max_y = f32(H - 1u);
    let gx = clamp(f32(x) + weight_buf[p], 0.0, max_x);
    let gy = clamp(f32(y) + weight_buf[hw + p], 0.0, max_y);
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(W - 1u, x0 + 1u);
    let y1 = min(H - 1u, y0 + 1u);
    let wx = gx - f32(x0);
    let wy = gy - f32(y0);
    let iwx = 1.0 - wx;
    let iwy = 1.0 - wy;

    let c_off = c * hw;
    output_buf[c_off + p] =
        input_buf[c_off + y0 * W + x0] * (iwx * iwy) +
        input_buf[c_off + y0 * W + x1] * (wx * iwy) +
        input_buf[c_off + y1 * W + x0] * (iwx * wy) +
        input_buf[c_off + y1 * W + x1] * (wx * wy);
}

// v2.0 4-Group Multi-Offset Latent Warp: input_buf = ref [24, H, W], weight_buf = flow [2, H, W], bias_buf = off [12, H, W] -> output_buf [24, H, W]
@compute @workgroup_size(16, 16, 1)
fn warp_latent_multigroup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W = conv_u.in_w;
    let H = conv_u.in_h;
    if (x >= W || y >= H || c >= conv_u.in_ch) {
        return;
    }

    let hw = H * W;
    let p = y * W + x;
    let g = c / max(1u, conv_u.in_ch / 4u);
    let dx = tanh(bias_buf[(g * 2u) * hw + p]) * 4.0;
    let dy = tanh(bias_buf[(g * 2u + 1u) * hw + p]) * 4.0;
    let gate = 1.0 + 0.5 * tanh(bias_buf[(8u + g) * hw + p]);
    let max_x = f32(W - 1u);
    let max_y = f32(H - 1u);
    let gx = clamp(f32(x) + weight_buf[p] + dx, 0.0, max_x);
    let gy = clamp(f32(y) + weight_buf[hw + p] + dy, 0.0, max_y);
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(W - 1u, x0 + 1u);
    let y1 = min(H - 1u, y0 + 1u);
    let wx = gx - f32(x0);
    let wy = gy - f32(y0);
    let iwx = 1.0 - wx;
    let iwy = 1.0 - wy;

    let c_off = c * hw;
    let val =
        input_buf[c_off + y0 * W + x0] * (iwx * iwy) +
        input_buf[c_off + y0 * W + x1] * (wx * iwy) +
        input_buf[c_off + y1 * W + x0] * (iwx * wy) +
        input_buf[c_off + y1 * W + x1] * (wx * wy);
    output_buf[c_off + p] = val * gate;
}

fn dwt53_low(k: i32) -> f32 {
    if (k == 0 || k == 4) { return -0.125; }
    if (k == 1 || k == 3) { return 0.25; }
    return 0.75;
}

fn dwt53_high(k: i32) -> f32 {
    if (k == 2 || k == 4) { return -0.5; }
    if (k == 3) { return 1.0; }
    return 0.0;
}

// 5x5 Stride-2 Replicate-Padded LeGall 5/3 Forward DWT: ll1_warped [3, H/2, W/2] -> b_warp [12, H/4, W/4]
@compute @workgroup_size(16, 16, 1)
fn forward_dwt53_stride2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x4 = gid.x;
    let y4 = gid.y;
    let c = gid.z;
    let W2 = conv_u.in_w;
    let H2 = conv_u.in_h;
    let W4 = W2 >> 1u;
    let H4 = H2 >> 1u;
    if (x4 >= W4 || y4 >= H4 || c >= 3u) {
        return;
    }

    let hw2 = H2 * W2;
    let hw4 = H4 * W4;
    let src_off = c * hw2;
    let base_y = 2 * i32(y4) - 2;
    let base_x = 2 * i32(x4) - 2;

    var ll: f32 = 0.0;
    var lh: f32 = 0.0;
    var hl: f32 = 0.0;
    var hh: f32 = 0.0;

    for (var ky: i32 = 0; ky < 5; ky = ky + 1) {
        let sy = u32(clamp(base_y + ky, 0, i32(H2) - 1));
        let r_in = src_off + sy * W2;
        var s_l: f32 = 0.0;
        var s_h: f32 = 0.0;
        for (var kx: i32 = 0; kx < 5; kx = kx + 1) {
            let sx = u32(clamp(base_x + kx, 0, i32(W2) - 1));
            let val = input_buf[r_in + sx];
            s_l += val * dwt53_low(kx);
            s_h += val * dwt53_high(kx);
        }
        let wy_l = dwt53_low(ky);
        let wy_h = dwt53_high(ky);
        ll += s_l * wy_l;
        lh += s_l * wy_h;
        hl += s_h * wy_l;
        hh += s_h * wy_h;
    }

    let pix4 = y4 * W4 + x4;
    output_buf[(0u + c) * hw4 + pix4] = ll;
    output_buf[(3u + c) * hw4 + pix4] = lh;
    output_buf[(6u + c) * hw4 + pix4] = hl;
    output_buf[(9u + c) * hw4 + pix4] = hh;
}

// Fuse P-frame Alpha Gate + Neutral Prior: input_buf = raw [26, H/4, W/4], weight_buf = b_warp [12, H/4, W/4] -> output_buf = b_pred [12, H/4, W/4]
@compute @workgroup_size(16, 16, 1)
fn fuse_alpha_bpred(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W4 = conv_u.in_w;
    let H4 = conv_u.in_h;
    if (x >= W4 || y >= H4 || c >= 12u) {
        return;
    }

    let hw4 = H4 * W4;
    let p = y * W4 + x;
    let r_val = input_buf[(2u + c) * hw4 + p];
    var alpha: f32 = 0.0;
    if (conv_u.add_residual != 0u) {
        let sig = 1.0 / (1.0 + exp(-(r_val + 2.6)));
        alpha = clamp(sig * 1.08 - 0.03, 0.0, 1.0);
    } else {
        alpha = 1.0 / (1.0 + exp(-(r_val + 2.5)));
    }
    var bp = alpha * weight_buf[c * hw4 + p];
    if (c == 0u) {
        bp += (1.0 - alpha) * 0.5;
    }
    output_buf[c * hw4 + p] = bp;
}

// Full-Resolution Luma Y Flow Warp (matches C++ rv1_predict_detail_from_ycbcr_ref_mt):
// input_buf = ycbcr_ref [3, padH, padW] (uses Y plane), weight_buf = flow_half [2, H/2, W/2] -> output_buf = warped_y [padH, padW]
@compute @workgroup_size(16, 16, 1)
fn warp_y_plane_fullres(@builtin(global_invocation_id) gid: vec3<u32>) {
    let xf = gid.x;
    let yf = gid.y;
    let pad_w = conv_u.in_w;
    let pad_h = conv_u.in_h;
    if (xf >= pad_w || yf >= pad_h) {
        return;
    }

    let w2 = pad_w >> 1u;
    let h2 = pad_h >> 1u;
    let hw2 = h2 * w2;
    let yh = min(yf >> 1u, h2 - 1u);
    let xh = min(xf >> 1u, w2 - 1u);
    let f_idx = yh * w2 + xh;

    let max_x = f32(pad_w - 1u);
    let max_y = f32(pad_h - 1u);
    let gx = clamp(f32(xf) + 2.0 * weight_buf[f_idx], 0.0, max_x);
    let gy = clamp(f32(yf) + 2.0 * weight_buf[hw2 + f_idx], 0.0, max_y);
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(pad_w - 1u, x0 + 1u);
    let y1 = min(pad_h - 1u, y0 + 1u);
    let wx = gx - f32(x0);
    let wy = gy - f32(y0);
    let iwx = 1.0 - wx;
    let iwy = 1.0 - wy;

    output_buf[yf * pad_w + xf] =
        input_buf[y0 * pad_w + x0] * (iwx * iwy) +
        input_buf[y0 * pad_w + x1] * (wx * iwy) +
        input_buf[y1 * pad_w + x0] * (iwx * wy) +
        input_buf[y1 * pad_w + x1] * (wx * wy);
}

// Forward 1-Level LeGall 5/3 Horizontal Lifting on warped_y [padH, padW] -> output_buf [2, padH, W/2] (ch 0 = sW, ch 1 = dW)
@compute @workgroup_size(16, 16, 1)
fn forward_lift1_luma_horiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let pad_w = conv_u.in_w;
    let pad_h = conv_u.in_h;
    let w2 = pad_w >> 1u;
    if (x >= w2 || y >= pad_h) {
        return;
    }

    let r_in = y * pad_w;
    let even_cur = input_buf[r_in + 2u * x];
    let odd_cur = input_buf[r_in + 2u * x + 1u];
    let even_next = select(even_cur, input_buf[r_in + 2u * (x + 1u)], x + 1u < w2);
    let d_cur = odd_cur - 0.5 * (even_cur + even_next);

    var d_prev = d_cur;
    if (x > 0u) {
        let xp = x - 1u;
        let ev_p = input_buf[r_in + 2u * xp];
        let od_p = input_buf[r_in + 2u * xp + 1u];
        d_prev = od_p - 0.5 * (ev_p + even_cur);
    }
    let s_cur = even_cur + 0.25 * (d_cur + d_prev);
    let plane_mid = pad_h * w2;
    let o_idx = y * w2 + x;
    output_buf[o_idx] = s_cur;
    output_buf[plane_mid + o_idx] = d_cur;
}

// Forward 1-Level LeGall 5/3 Vertical Lifting on [sW, dW] [2, padH, W/2] -> warp_pred_3 [3, H/2, W/2] (LH1_Y, HL1_Y, HH1_Y)
@compute @workgroup_size(16, 16, 1)
fn forward_lift1_luma_vert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w2 = conv_u.in_w;
    let h2 = conv_u.in_h;
    if (x >= w2 || y >= h2) {
        return;
    }

    let pad_h = h2 * 2u;
    let plane_mid = pad_h * w2;
    let r_ev = (2u * y) * w2 + x;
    let r_od = (2u * y + 1u) * w2 + x;
    let next_y = select(y, y + 1u, y + 1u < h2);
    let r_next_ev = (2u * next_y) * w2 + x;

    let lh1 = input_buf[r_od] - 0.5 * (input_buf[r_ev] + input_buf[r_next_ev]);
    let hh1 = input_buf[plane_mid + r_od] - 0.5 * (input_buf[plane_mid + r_ev] + input_buf[plane_mid + r_next_ev]);

    var hh1_prev = hh1;
    if (y > 0u) {
        let yp = y - 1u;
        let p_ev = (2u * yp) * w2 + x;
        let p_od = (2u * yp + 1u) * w2 + x;
        hh1_prev = input_buf[plane_mid + p_od] - 0.5 * (input_buf[plane_mid + p_ev] + input_buf[plane_mid + r_ev]);
    }
    let hl1 = input_buf[plane_mid + r_ev] + 0.25 * (hh1 + hh1_prev);

    let hw2 = h2 * w2;
    let dst = y * w2 + x;
    output_buf[dst] = lh1;
    output_buf[hw2 + dst] = hl1;
    output_buf[2u * hw2 + dst] = hh1;
}

// =====================================================================
// 3-WAVEFRONT SC-ChARM CONTEXT & SCALE-INDEX PACKING KERNELS
// =====================================================================

// Pack 4 `u8` Gaussian rANS scale indices per `u32` from raw `[mu (hc), log_sigma (hc)]` tensor(s):
//   conv_u.in_w = count_per_head (hc * yHw), conv_u.in_h = num_heads (1 for WF1/WF3, 2 for WF2: input_buf + weight_buf)
@compute @workgroup_size(64, 1, 1)
fn pack_sidx_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx4 = gid.x;
    let count_one = conv_u.in_w;
    let total_syms = count_one * conv_u.in_h;
    let base = idx4 * 4u;
    if (base >= total_syms) {
        return;
    }

    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let pos = base + k;
        if (pos < total_syms) {
            var ls: f32 = 0.0;
            if (pos < count_one) {
                ls = input_buf[count_one + pos];
            } else {
                ls = weight_buf[count_one + (pos - count_one)];
            }
            let s = log_sigma_to_sidx(ls);
            packed = packed | (s << (8u * k));
        }
    }
    rgba8_out[idx4] = packed;
}

// WF1 Update: input_buf = rBarWf1 [48, yH, yW], weight_buf = wf1Raw [96, yH, yW] -> output_buf = raEvenMasked [48, yH, yW]
@compute @workgroup_size(16, 16, 1)
fn charm_update_wf1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    if (x >= conv_u.in_w || y >= conv_u.in_h || c >= conv_u.in_ch) {
        return;
    }
    let idx = c * conv_u.in_h * conv_u.in_w + y * conv_u.in_w + x;
    if (((x + y) & 1u) == 0u) {
        output_buf[idx] = input_buf[idx] + weight_buf[idx];
    } else {
        output_buf[idx] = 0.0;
    }
}

// WF2 Update:
//   input_buf = rBarWf2 [96, yH, yW], weight_buf = rawWf2A [96, yH, yW],
//   bias_buf = rawWf2B [96, yH, yW], aux_buf = raEvenMasked [48, yH, yW]
//   -> output_buf [96, yH, yW] (ch 0..47 = raFull, ch 48..95 = rbEvenMasked)
@compute @workgroup_size(16, 16, 1)
fn charm_update_wf2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W = conv_u.in_w;
    let H = conv_u.in_h;
    let hc = conv_u.in_ch;
    if (x >= W || y >= H || c >= hc) {
        return;
    }

    let hw = H * W;
    let p = y * W + x;
    let idx_a = c * hw + p;
    let idx_b = (hc + c) * hw + p;
    if (((x + y) & 1u) == 1u) {
        output_buf[idx_a] = input_buf[idx_a] + weight_buf[idx_a];
        output_buf[idx_b] = 0.0;
    } else {
        output_buf[idx_a] = aux_buf[idx_a];
        output_buf[idx_b] = input_buf[idx_b] + bias_buf[idx_a];
    }
}

// WF3 Assemble & Dequantize `y_hat`:
//   input_buf = raFull_and_rbEven [96, yH, yW], weight_buf = rBarWf3 [48, yH, yW],
//   bias_buf = rawWf3 [96, yH, yW], aux_buf = gDec [96]
//   -> output_buf = y_hat [96, yH, yW]
@compute @workgroup_size(16, 16, 1)
fn charm_assemble_yhat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W = conv_u.in_w;
    let H = conv_u.in_h;
    let hc = conv_u.in_ch;
    if (x >= W || y >= H || c >= hc) {
        return;
    }

    let hw = H * W;
    let p = y * W + x;
    let idx_a = c * hw + p;
    let idx_b = (hc + c) * hw + p;

    output_buf[idx_a] = input_buf[idx_a] * aux_buf[c];
    var rb_val: f32 = input_buf[idx_b];
    if (((x + y) & 1u) == 1u) {
        rb_val = weight_buf[idx_a] + bias_buf[idx_a];
    }
    output_buf[idx_b] = rb_val * aux_buf[hc + c];
}

// =====================================================================
// LUMA DETAIL COMPOSITION & GPU-RESIDENT DPB QUANTIZATION KERNEL
// =====================================================================
// Composes [LH1_Y, HL1_Y, HH1_Y] (output_buf[0..3*hw2]) and in-place integer-valued q_dpb (output_buf[3*hw2..6*hw2]):
//   conv_u.in_w = hw2, conv_u.add_residual = mode:
//     0u: raw q_wire only
//     1u: inter_static (q_wire + aux2_buf[q_detail_ref], pred = 0)
//     2u: intra_base_prior / sfu_base_prior (pred = weight_buf[d_base_pred])
//     3u: inter_ycbcr_warp (pred = aux_buf[warp_pred_3])
//     4u: inter_fused_prior_warp (pred = 0.35 * weight_buf[d_base_pred] + 0.65 * aux_buf[warp_pred_3])
//   conv_u.apply_gelu = has_q_wire (1u if input_buf holds q_wire f32, 0u for SFU zero-wire)
//   conv_u.out_w = IEEE-754 u32 bitcast of detail_step (f32)
@compute @workgroup_size(64, 1, 1)
fn compose_luma_detail_and_dpb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let c = gid.y;
    let hw2 = conv_u.in_w;
    if (i >= hw2 || c >= 3u) {
        return;
    }

    let step_base = bitcast<f32>(conv_u.out_w);
    let scale = select(step_base, step_base * 1.35, c == 2u);
    let idx = c * hw2 + i;
    let mode = conv_u.add_residual;

    var q_val: f32 = 0.0;
    if (conv_u.apply_gelu != 0u) {
        q_val = input_buf[idx];
    }
    if (mode == 1u) {
        q_val = q_val + aux2_buf[idx];
    }

    var pred: f32 = 0.0;
    if (mode == 2u) {
        pred = weight_buf[idx];
    } else if (mode == 3u) {
        pred = aux_buf[idx];
    } else if (mode == 4u) {
        pred = 0.35 * weight_buf[idx] + 0.65 * aux_buf[idx];
    }

    output_buf[idx] = pred + q_val * scale;
    let v = pred / max(scale, 1e-8);
    let p_int = trunc(v + select(-0.5, 0.5, v >= 0.0));
    output_buf[3u * hw2 + idx] = q_val + p_int;
}

// =====================================================================
// INVERSE 5/3 LIFTING DWT & BT.709 / BT.2020-PQ YCbCr -> RGBA8
// =====================================================================

// Pass 4a: Vertical Inverse Lifting  ([C, half_h, W], [C, half_h, W]) -> [C, half_h * 2, W]
@compute @workgroup_size(16, 16, 1)
fn inverse_lifting_dwt_vertical(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let hy = gid.y;
    let c = gid.z;
    let W = conv_u.in_w;
    let H2 = conv_u.in_h;
    if (x >= W || hy >= H2 || c >= conv_u.in_ch) {
        return;
    }

    let plane_in = H2 * W;
    let base_in = c * plane_in;
    let prev_y = select(hy - 1u, 0u, hy == 0u);
    let next_y = min(hy + 1u, H2 - 1u);
    let prev_next_y = select(next_y - 1u, 0u, next_y == 0u);

    let d_cur = weight_buf[base_in + hy * W + x];
    let d_prev = weight_buf[base_in + prev_y * W + x];
    let s_cur = input_buf[base_in + hy * W + x];
    let even_cur = s_cur - 0.25 * (d_cur + d_prev);

    let d_next = weight_buf[base_in + next_y * W + x];
    let d_next_prev = weight_buf[base_in + prev_next_y * W + x];
    let s_next = input_buf[base_in + next_y * W + x];
    let even_next = s_next - 0.25 * (d_next + d_next_prev);

    let odd_cur = d_cur + 0.5 * (even_cur + even_next);

    let full_h = H2 * 2u;
    let base_out = c * full_h * W;
    output_buf[base_out + (hy * 2u) * W + x] = even_cur;
    output_buf[base_out + (hy * 2u + 1u) * W + x] = odd_cur;
}

// Pass 4b: Horizontal Inverse Lifting  ([C, H, half_w], [C, H, half_w]) -> [C, H, half_w * 2]
@compute @workgroup_size(16, 16, 1)
fn inverse_lifting_dwt_horizontal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hx = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W2 = conv_u.in_w;
    let H = conv_u.in_h;
    if (hx >= W2 || y >= H || c >= conv_u.in_ch) {
        return;
    }

    let base_in = c * H * W2 + y * W2;
    let prev_x = select(hx - 1u, 0u, hx == 0u);
    let next_x = min(hx + 1u, W2 - 1u);
    let prev_next_x = select(next_x - 1u, 0u, next_x == 0u);

    let d_cur = weight_buf[base_in + hx];
    let d_prev = weight_buf[base_in + prev_x];
    let s_cur = input_buf[base_in + hx];
    let even_cur = s_cur - 0.25 * (d_cur + d_prev);

    let d_next = weight_buf[base_in + next_x];
    let d_next_prev = weight_buf[base_in + prev_next_x];
    let s_next = input_buf[base_in + next_x];
    let even_next = s_next - 0.25 * (d_next + d_next_prev);

    let odd_cur = d_cur + 0.5 * (even_cur + even_next);

    let full_w = W2 * 2u;
    let base_out = c * H * full_w + y * full_w;
    output_buf[base_out + hx * 2u] = even_cur;
    output_buf[base_out + hx * 2u + 1u] = odd_cur;
}

fn pq_eotf_to_sdr(e_val: f32) -> f32 {
    let e = clamp(e_val, 0.0, 1.0);
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let ep = pow(e + 1e-12, 1.0 / m2);
    let num = max(ep - c1, 0.0);
    let den = max(c2 - c3 * ep, 1e-9);
    let lin_10k = clamp(pow(num / den, 1.0 / m1), 0.0, 1.0);
    let nits = lin_10k * 10000.0;
    return clamp(pow(nits / (nits + 203.0), 1.0 / 2.2), 0.0, 1.0);
}

// Pass 5: Padded BT.709 / BT.2020-NCL YCbCr [3, in_h, in_w] -> Cropped Packed RGBA8 (u32) [out_h * out_w]
//   conv_u.add_residual == 1u: BT.2020-NCL matrix (else BT.709)
//   conv_u.apply_gelu   == 1u: SMPTE ST 2084 PQ EOTF -> SDR preview tone-map
@compute @workgroup_size(16, 16, 1)
fn ycbcr_to_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let pad_w = conv_u.in_w;
    let pad_h = conv_u.in_h;
    let out_w = conv_u.out_w;
    let out_h = conv_u.out_h;
    if (x >= out_w || y >= out_h) {
        return;
    }
    let pad_hw = pad_w * pad_h;
    let in_idx = y * pad_w + x;
    let Y = input_buf[in_idx];
    let Cb = input_buf[pad_hw + in_idx];
    let Cr = input_buf[2u * pad_hw + in_idx];

    var r_raw: f32 = 0.0;
    var g_raw: f32 = 0.0;
    var b_raw: f32 = 0.0;
    if (conv_u.add_residual == 1u) {
        r_raw = Y + 1.4746 * Cr;
        b_raw = Y + 1.8814 * Cb;
        g_raw = (Y - 0.2627 * r_raw - 0.0593 * b_raw) / 0.6780;
    } else {
        r_raw = Y + 1.5748 * Cr;
        b_raw = Y + 1.8556 * Cb;
        g_raw = (Y - 0.2126 * r_raw - 0.0722 * b_raw) / 0.7152;
    }

    var r = clamp(r_raw, 0.0, 1.0);
    var g = clamp(g_raw, 0.0, 1.0);
    var b = clamp(b_raw, 0.0, 1.0);
    if (conv_u.apply_gelu == 1u) {
        r = pq_eotf_to_sdr(r);
        g = pq_eotf_to_sdr(g);
        b = pq_eotf_to_sdr(b);
    }

    let r8 = u32(round(r * 255.0)) & 0xFFu;
    let g8 = u32(round(g * 255.0)) & 0xFFu;
    let b8 = u32(round(b * 255.0)) & 0xFFu;
    rgba8_out[y * out_w + x] = r8 | (g8 << 8u) | (b8 << 16u) | (0xFFu << 24u);
}
