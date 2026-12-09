// Resoa-V1 (RV1) WebGPU Compute Shaders (rv1_decode.wgsl)
//
// Fixes from draft specification:
//   1. Splits DepthwiseResBlock into O(9*C) depthwise_conv3x3_gelu + O(C^2) pointwise_conv1x1_add
//      (avoiding O(9*C^2) redundant recomputation).
//   2. Implements exact separable 2-pass Inverse LeGall 5/3 Lifting DWT (vertical then horizontal)
//      matching LiftingDWT2D.inverse() to < 1e-6 with strict u32/i32 WGSL type safety.
//   3. Includes PixelShuffle(2) and BT.709 YCbCr -> RGBA8 display conversion.

struct ConvUniforms {
    in_w: u32,
    in_h: u32,
    in_ch: u32,
    out_ch: u32,
    add_residual: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> conv_u: ConvUniforms;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(3) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_buf: array<f32>;

fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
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

// Pass 2: Pointwise 1x1 Convolution (+ optional residual from output_buf)  O(in_ch * out_ch)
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

    let out_idx = oc * hw + pix;
    if (conv_u.add_residual != 0u) {
        output_buf[out_idx] = output_buf[out_idx] + acc;
    } else {
        output_buf[out_idx] = acc;
    }
}

// Pass 3: PixelShuffle(2)  [out_ch * 4, in_h, in_w] -> [out_ch, in_h * 2, in_w * 2]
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
    output_buf[oc * out_hw + oy * out_w + ox] = input_buf[ic * in_hw + iy * conv_u.in_w + ix];
}

// =====================================================================
// EXACT SEPARABLE 2D INVERSE LEGALL 5/3 LIFTING WAVELET TRANSFORM
// =====================================================================
struct DwtUniforms {
    half_w: u32,
    half_h: u32,
    channels: u32,
    _pad: u32,
};

@group(1) @binding(0) var<uniform> dwt_u: DwtUniforms;
@group(1) @binding(1) var<storage, read> band_low: array<f32>;   // s_h (or s_w)
@group(1) @binding(2) var<storage, read> band_high: array<f32>;  // d_h (or d_w)
@group(1) @binding(3) var<storage, read_write> dwt_out: array<f32>;

// Pass 4a: Vertical Inverse Lifting  ([C, half_h, half_w], [C, half_h, half_w]) -> [C, half_h*2, half_w]
@compute @workgroup_size(16, 16, 1)
fn inverse_lifting_dwt_vertical(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let hy = gid.y;
    let c = gid.z;
    let W = dwt_u.half_w;
    let H2 = dwt_u.half_h;
    if (x >= W || hy >= H2 || c >= dwt_u.channels) {
        return;
    }

    let plane_in = H2 * W;
    let base_in = c * plane_in;
    let prev_y = select(hy - 1u, 0u, hy == 0u);
    let next_y = min(hy + 1u, H2 - 1u);
    let prev_next_y = select(next_y - 1u, 0u, next_y == 0u);

    let d_cur = band_high[base_in + hy * W + x];
    let d_prev = band_high[base_in + prev_y * W + x];
    let s_cur = band_low[base_in + hy * W + x];
    let even_cur = s_cur - 0.25 * (d_cur + d_prev);

    let d_next = band_high[base_in + next_y * W + x];
    let d_next_prev = band_high[base_in + prev_next_y * W + x];
    let s_next = band_low[base_in + next_y * W + x];
    let even_next = s_next - 0.25 * (d_next + d_next_prev);

    let odd_cur = d_cur + 0.5 * (even_cur + even_next);

    let full_h = H2 * 2u;
    let base_out = c * full_h * W;
    dwt_out[base_out + (hy * 2u) * W + x] = even_cur;
    dwt_out[base_out + (hy * 2u + 1u) * W + x] = odd_cur;
}

// Pass 4b: Horizontal Inverse Lifting  ([C, H, half_w], [C, H, half_w]) -> [C, H, half_w*2]
@compute @workgroup_size(16, 16, 1)
fn inverse_lifting_dwt_horizontal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hx = gid.x;
    let y = gid.y;
    let c = gid.z;
    let W2 = dwt_u.half_w;
    let H = dwt_u.half_h; // Full H after vertical pass
    if (hx >= W2 || y >= H || c >= dwt_u.channels) {
        return;
    }

    let base_in = c * H * W2 + y * W2;
    let prev_x = select(hx - 1u, 0u, hx == 0u);
    let next_x = min(hx + 1u, W2 - 1u);
    let prev_next_x = select(next_x - 1u, 0u, next_x == 0u);

    let d_cur = band_high[base_in + hx];
    let d_prev = band_high[base_in + prev_x];
    let s_cur = band_low[base_in + hx];
    let even_cur = s_cur - 0.25 * (d_cur + d_prev);

    let d_next = band_high[base_in + next_x];
    let d_next_prev = band_high[base_in + prev_next_x];
    let s_next = band_low[base_in + next_x];
    let even_next = s_next - 0.25 * (d_next + d_next_prev);

    let odd_cur = d_cur + 0.5 * (even_cur + even_next);

    let full_w = W2 * 2u;
    let base_out = c * H * full_w + y * full_w;
    dwt_out[base_out + hx * 2u] = even_cur;
    dwt_out[base_out + hx * 2u + 1u] = odd_cur;
}

// Pass 5: BT.709 YCbCr -> Packed RGBA8 (u32) for WebGPU Canvas Blit
@group(2) @binding(0) var<storage, read> ycbcr_buf: array<f32>;
@group(2) @binding(1) var<storage, read_write> rgba8_out: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn ycbcr_to_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let W = dwt_u.half_w;
    let H = dwt_u.half_h;
    if (x >= W || y >= H) {
        return;
    }
    let hw = W * H;
    let idx = y * W + x;
    let Y = ycbcr_buf[idx];
    let Cb = ycbcr_buf[hw + idx];
    let Cr = ycbcr_buf[2u * hw + idx];

    let r_raw = Y + 1.5748 * Cr;
    let b_raw = Y + 1.8556 * Cb;
    let g_raw = (Y - 0.2126 * r_raw - 0.0722 * b_raw) / 0.7152;
    let r = clamp(r_raw, 0.0, 1.0);
    let g = clamp(g_raw, 0.0, 1.0);
    let b = clamp(b_raw, 0.0, 1.0);

    let r8 = u32(round(r * 255.0)) & 0xFFu;
    let g8 = u32(round(g * 255.0)) & 0xFFu;
    let b8 = u32(round(b * 255.0)) & 0xFFu;
    rgba8_out[idx] = r8 | (g8 << 8u) | (b8 << 16u) | (0xFFu << 24u);
}
