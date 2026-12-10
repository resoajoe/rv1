// Resoa-V1 (RV1) v1.4 WebGPU Compute Shaders (rv1_decode.wgsl)
//
// Executes the complete 71,824-parameter (143.6 KB FP16) LightweightSynthesisDecoder
// plus exact 2-Level Separable Inverse LeGall 5/3 Lifting DWT and BT.709 YCbCr -> RGBA8:
//   1. Splits DepthwiseResBlock into O(9*C) depthwise_conv3x3_gelu + O(C^2) pointwise_conv1x1_add
//      with exact erf-based GELU matching PyTorch nn.GELU() to < 1e-6.
//   2. PixelShuffle(2) with optional I-frame neutral_base_prior (+0.5 on LL2_Y) or P-frame b_pred fusion.
//   3. Exact separable 2-pass Inverse LeGall 5/3 Lifting DWT (vertical -> horizontal).
//   4. Padded YCbCr -> cropped RGBA8 canvas conversion.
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

// Pass 1: Depthwise 3x3 Convolution + GELU  [C, H, W] -> [C, H, W]   O(9*C) per pixel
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

// Pass 2: Pointwise 1x1 Convolution (+ optional GELU, + optional residual from output_buf)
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
    if (conv_u.apply_gelu != 0u) {
        acc = gelu(acc);
    }

    let out_idx = oc * hw + pix;
    if (conv_u.add_residual != 0u) {
        output_buf[out_idx] = output_buf[out_idx] + acc;
    } else {
        output_buf[out_idx] = acc;
    }
}

// Pass 3: PixelShuffle(2)  [out_ch * 4, in_h, in_w] -> [out_ch, in_h * 2, in_w * 2]
// add_residual == 1u: adds I-frame neutral_base_prior (+0.5 on oc == 0)
// add_residual == 2u: adds tensor from weight_buf (P-frame b_pred or CrossBandDetailPredictor + dequant(q))
// add_residual == 3u: fused 0.35 * d_base_pred + weight_buf (inter_fused_prior_warp mode)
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
    var val: f32 = input_buf[ic * in_hw + iy * conv_u.in_w + ix];
    if (conv_u.add_residual == 1u && oc == 0u) {
        val += 0.5;
    } else if (conv_u.add_residual == 2u) {
        val += weight_buf[dst_idx];
    } else if (conv_u.add_residual == 3u) {
        val = 0.35 * val + weight_buf[dst_idx];
    }
    output_buf[dst_idx] = val;
}

// Pass 4a: Vertical Inverse Lifting  ([C, half_h, W], [C, half_h, W]) -> [C, half_h * 2, W]
// input_buf = band_low, weight_buf = band_high, conv_u = (in_w: W, in_h: half_h, in_ch: C)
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
// input_buf = band_low, weight_buf = band_high, conv_u = (in_w: half_w, in_h: H, in_ch: C)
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

// Pass 5: Padded BT.709 YCbCr [3, in_h, in_w] -> Cropped Packed RGBA8 (u32) [out_h * out_w]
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

    let r_raw = Y + 1.5748 * Cr;
    let b_raw = Y + 1.8556 * Cb;
    let g_raw = (Y - 0.2126 * r_raw - 0.0722 * b_raw) / 0.7152;
    let r = clamp(r_raw, 0.0, 1.0);
    let g = clamp(g_raw, 0.0, 1.0);
    let b = clamp(b_raw, 0.0, 1.0);

    let r8 = u32(round(r * 255.0)) & 0xFFu;
    let g8 = u32(round(g * 255.0)) & 0xFFu;
    let b8 = u32(round(b * 255.0)) & 0xFFu;
    rgba8_out[y * out_w + x] = r8 | (g8 << 8u) | (b8 << 16u) | (0xFFu << 24u);
}
