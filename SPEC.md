# Resoa-V1 (RV1) Bitstream & Architecture Specification (v1.5)

## 1. Scope and Design Objectives

Resoa-V1 (**RV1 v1.5**) is an open-source, wavelet-conditioned, unified variable-rate neural video codec and seekable multi-frame stream container (`RV1V`) designed for 4K (`3840×2160`) and 8K (`7680×4320`) real-time streaming, browser WebGPU video playback, and archival distribution with:

1. **Block-Hybrid Patent Avoidance:** Eliminates DCT/DST block transforms, quadtree/binary-tree (QTBT/MTT) partitioning, angular intra prediction, sub-pixel FIR interpolation filters, loop filters (deblocking/SAO/ALF), and CABAC. All non-learned primitives are public domain or expired prior art: LeGall 5/3 integer-reversible lifting wavelets (Sweldens 1996 / LeGall 1988), bilinear grid sampling, and 32-bit range Asymmetric Numeral Systems (rANS, Duda 2013).
2. **Intrinsic 2×/4× Spatial Scalability & 16.0× VRAM Reduction:** A deterministic 2-level LeGall 5/3 lifting DWT isolates neural inference to the $H/4 \times W/4$ base subbands (`LL2, LH2, HL2, HH2`), while coding Level-1 `4:2:0` luma high-frequency subbands (`LH1_Y, HL1_Y, HH1_Y`) via wavelet-conditioned dead-zone scalar quantization and orientation-aware 2D-context 14-bit rANS. Dropping Payload Segment 3 at an SFU yields zero-transcode half-resolution decoding (4K from 8K, 1080p from 4K).
3. **Asymmetric Compute Profile, Cross-Band Detail Prior & Unified Continuous Variable-Rate Decoding:** Pairs a high-capacity conditional SwiGLU-gated analysis encoder, closed-form **Bayesian Rate-Distortion Optimized Quantization (RDOQ)**, and a 2-scale coarse-to-fine wavelet motion estimator + $H_p/4$ wavelet warp deblur refiner with an ultra-lightweight depthwise-separable synthesis decoder (`< 150,000` parameters; specifically **`71,824` base synthesis parameters + `1,428` Cross-Band Detail Predictor parameters = `73,252` parameters / `146.5 KB` FP16** in v1.5) executable in real-time WebGPU WGSL compute shaders (`runtime/webgpu/rv1_decode.wgsl` + `docs/index.html`). Learned log-linear latent and motion gain banks serve **64 continuous quality levels** ($q \in [0.0, 3.0]$) from **one unified checkpoint** with **0 extra header bytes**.
4. **Bounded-Drift Closed-GOP Low-Delay Pyramid & Hierarchical QP Allocation:** Enforces a 32-frame closed GOP with strictly causal anchor referencing (`I0 -> P8, P16 -> P24`), capping maximum temporal warp hops at `≤ 4` with zero B-frame reordering delay while allocating finer quantization to anchor frames and coarser quantization to non-referenced hop-4 leaf frames (`50%` of the GOP).
5. **Native Post-Quantum Security & Wet-Paper Provenance:**
   - Key exchange: NIST FIPS-203 **ML-KEM-768** (1,088-byte ciphertext) + **SHAKE-256** domain-separated KDF.
   - Confidentiality: Measure-preserving, **format-compliant selective encryption** (cryptographic OpenSSL `SHAKE-256` Fisher-Yates per-channel spatial bijection + sign-bit masking on centered hyperprior $\bar{z}_t$ and branchless ARM NEON sign-bit masking across all 96 channels of $\bar{r}_t$ and all active `8×8` tiles of Level-1 detail) incurring **0.000 bits/symbol** of theoretical Shannon overhead while remaining 100% syntax-valid to unkeyed decoders.
   - **Full-GOP Provenance (Keyframe `ML-DSA-65` + Per-P-Frame Causal-DAG Merkle STC):** Keyframes carry NIST FIPS-204 **ML-DSA-65** (3,309-byte post-quantum digital signatures) over a motion- and quality-bound SHA3-256 digest (`RV1_PROVENANCE_V1_4|...`), while every P-frame embeds a 32-byte (256-bit) **SHAKE-256 Causal-DAG Merkle Authenticator** binding `K_auth`, the keyframe anchor digest $D_0$, the immediate causal GOP reference frame's digest $D_{\text{ref}}$, and the P-frame's own digest $D_t$ via **Wet-Paper Syndrome-Trellis Codes** (STC, Filler et al. 2011, Viterbi trellis height $h=7$) into quantized luma `LH1_Y, HL1_Y` wire residuals across all 4 detail prediction modes.

---

## 2. Formal Mathematical Pipeline

### 2.1 Color Space and Padding
Input RGB frame $X_t^{\text{RGB}} \in [0, 1]^{3 \times H \times W}$ is converted to BT.709 YCbCr:
$$
Y = 0.2126 R + 0.7152 G + 0.0722 B, \quad C_b = \frac{B - Y}{1.8556}, \quad C_r = \frac{R - Y}{1.5748}
$$
Before lifting analysis, $X_t$ is replicate-padded along the right/bottom edges to $(H_p, W_p) = (\lceil H / 128 \rceil \cdot 128, \lceil W / 128 \rceil \cdot 128)$ so all downsampling strides align identically across arbitrary resolutions (including 4K `3840×2160 -> 3840×2176` and 8K `7680×4320 -> 7680×4352`). Original $(W, H)$ are stored in the NAL header and cropped exactly upon decode.

### 2.2 Deterministic 2-Level LeGall 5/3 Lifting DWT ($\Psi^{(2)}$)
For 1D signal split into even $x_{2k}$ and odd $x_{2k+1}$ samples with boundary replication:
$$
d_k = x_{2k+1} - \frac{1}{2}(x_{2k} + x_{2k+2}), \qquad s_k = x_{2k} + \frac{1}{4}(d_{k-1} + d_k)
$$
Exact inverse:
$$
x_{2k} = s_k - \frac{1}{4}(d_{k-1} + d_k), \qquad x_{2k+1} = d_k + \frac{1}{2}(x_{2k} + x_{2k+2})
$$
Applying horizontal then vertical lifting produces Level-1 subbands $(LL_1, LH_1, HL_1, HH_1) \in \mathbb{R}^{3 \times H_p/2 \times W_p/2}$; applying $\Psi$ again to $LL_1$ yields Level-2 subbands $(LL_2, LH_2, HL_2, HH_2) \in \mathbb{R}^{3 \times H_p/4 \times W_p/4}$, concatenated into the neural base input $B_t \in \mathbb{R}^{12 \times H_p/4 \times W_p/4}$.

### 2.3 Phase-Coherent 2-Scale Motion, Conditional Coding, Continuous Gain Banks & 3-Wavefront SC-ChARM
- **64-Level Continuous Variable-Rate Gain Interpolation:** Each NAL header packs a 6-bit unsigned quality integer $q_{u6} \in [0, 63]$ ($q = q_{u6}/21.0 \in [0.0, 3.0]$) into `FrameTypeAndQ` bits `[7:2]`. Channel-wise gain vectors $(g_{\text{enc}}(q), g_{\text{dec}}(q)) \in \mathbb{R}_+^{96}$ and $(g_{v,\text{enc}}(q), g_{v,\text{dec}}(q)) \in \mathbb{R}_+^{32}$ are interpolated log-linearly between four learned anchor rows $\{0, 1, 2, 3\}$:
  $$
  g(q) = \exp\Big((1 - w)\,L_{\lfloor q \rfloor} + w\,L_{\lfloor q \rfloor + 1}\Big), \qquad w = q - \lfloor q \rfloor
  $$
- **2-Scale Coarse-to-Fine Inter Prediction & Temporal Entropy Context (P-frames):** A 2-scale pyramid estimates macro-motion at $H_p/16$ ($\pm 48\text{ px}$ receptive field) followed by warped residual refinement at $H_p/8$, emitting $\hat{v}_t = \lfloor m_a(LL_{1,t}, \widehat{LL}_{1,\text{ref}}) \odot g_{v,\text{enc}}(q) \rceil \in \mathbb{Z}^{32 \times H_p/32 \times W_p/32}$ (Segment 1m). Stage 1 of $m_s(\hat{v}_t \odot g_{v,\text{dec}}(q))$ emits an $H_p/16 \times W_p/16$ temporal entropy context tensor $C_{\text{temp}} \in \mathbb{R}^{48 \times H_p/16 \times W_p/16}$ at zero extra convolutional cost, while Stage 2 synthesizes half-resolution flow $\hat{f}_t$ and confidence gate $\hat{\alpha}_t$:
  $$
  \widetilde{LL}_{1,t} = \mathcal{W}(\widehat{LL}_{1,\text{ref}}, \hat{f}_t), \qquad B_{\text{pred}} = \hat{\alpha}_t \odot \Psi(\widetilde{LL}_{1,t}) + (1 - \hat{\alpha}_t) \odot B_{\text{gray}}
  $$
  On I-frames, $B_{\text{pred}} = B_{\text{gray}} = [0.5, 0, \dots, 0]$ and $C_{\text{temp}} = \mathbf{0}$.
- **Conditional Wavelet-Feature Analysis ($g_a$):** Instead of feeding raw frame differences (which double misaligned high-contrast edge energy under fast motion or disocclusion), $g_a$ maps the 36-channel conditional stack $[B_t - B_{\text{pred}},\, B_t \odot (1 - \hat{\alpha}_t),\, B_{\text{pred}}] \mapsto r_t \odot g_{\text{enc}}(q) \in \mathbb{R}^{96 \times H_p/16 \times W_p/16}$.
- **Centered Hyperprior & 3-Wavefront Dual-Slice Spatial-Channel Context (`SC-ChARM`):**
  $$
  \bar{z}_t = \lfloor h_a(r_t^{\text{scaled}}) - \mu_z \rceil \in \mathbb{Z}^{64 \times H_p/64 \times W_p/64}, \quad \Phi_t = h_s(\bar{z}_t + \mu_z), \quad \Psi_t = f_{\text{prior}}([\Phi_t, C_{\text{temp}}])
  $$
  Splitting $C = 96$ into Slice A ($r_A \in \mathbb{R}^{48}$) and Slice B ($r_B \in \mathbb{R}^{48}$) with checkerboard masks $M_{\text{even}}, M_{\text{odd}}$:
  1. **Wavefront 1 (25% — Slice A Even):** $(\mu_{A,1}, \sigma_{A,1}) = f_{\text{wf1}}(\Phi_t)$ (decoupled from $C_{\text{temp}}$ so Wavefront 1 CPU rANS overlaps GPU `motion.decode` 100%).
  2. **Wavefront 2 (50% — Slice A Odd + Slice B Even, fused):** Conditioned on $\hat{r}_{A,\text{even}}$ ($5\times 5$ depthwise spatial neighbors for $A_{\text{odd}}$; co-located $3\times 3$ cross-slice features for $B_{\text{even}}$) and $\Psi_t$, decoded in a **single** 8-stripe C++ call (`parity = 2`) directly into FP16.
  3. **Wavefront 3 (25% — Slice B Odd):** Conditioned on full $\hat{r}_A$ (even + odd), $5\times 5$ spatial neighbors of $\hat{r}_{B,\text{even}}$, and $\Psi_t$ (Segment 1b).
- **Lightweight Synthesis ($g_s$, 71,824 params) & Cross-Band Detail Prior ($g_d$, 1,428 params):** Reconstructs $\hat{B}_t = B_{\text{pred}} + g_s(\hat{r}_t^{\text{scaled}} \odot g_{\text{dec}}(q))$, synthesizes the continuous Level-1 luma detail prior $\hat{D}_{\text{base}} = g_d(\hat{B}_t) \in \mathbb{R}^{3 \times H_p/2 \times W_p/2}$ (active even under zero-transcode SFU Segment-3 truncation), and reconstructs $\widehat{LL}_1 = \Psi^{-1}(\widehat{LL}_2, \widehat{LH}_2, \widehat{HL}_2, \widehat{HH}_2)$.
- **Encoder-Only Closed-Form Bayesian RDOQ:** Rather than greedy rounding, the v1.5 encoder selects integer symbols $k^* \in \{0, k_{\text{trunc}}, k_{\text{round}}\}$ minimizing $J(k) = -\log_2 P(k \mid 0, \sigma_{\text{idx}}) + \Lambda(q)\,g_{\text{dec}}^2 (\delta - k)^2$ sequentially across `SC-ChARM` wavefronts, motion $\hat{v}_t$, and hyperprior $\bar{z}_t$, coupled with a vectorized $8\times8$ zero-tile RDO gate on Segment-3 luma detail residuals.

### 2.4 `4:2:0` Wavelet Luma Detail, 4-Way Prior/Warp Prediction, `8×8` Zero-Tile rANS & Full-GOP Merkle STC
Because `LL1` ($H_p/2 \times W_p/2$) already carries full `4:2:0`-equivalent half-resolution $(C_b, C_r)$ chroma via biorthogonal 5/3 lifting, RV1 v1.5 codes only the 3 luma Level-1 high-frequency subbands $(LH_{1,Y}, HL_{1,Y}, HH_{1,Y}) \in \mathbb{R}^{3 \times H_p/2 \times W_p/2}$ with step $\Delta_1$ ($1.35\Delta_1$ on $HH_{1,Y}$) and 4-way adaptive prediction signaled via `(DETAIL_INTER, DETAIL_FLOW_WARP)`:
- `(0, 0)` **`intra_base_prior`**: residual against neural cross-band prior $\hat{D}_{\text{base}} = g_d(\hat{B}_t)$.
- `(1, 0)` **`inter_static`**: integer delta against causal reference DPB subband $\hat{Q}_{\text{ref}}$.
- `(1, 1)` **`inter_ycbcr_warp`**: residual against luma flow-warped 1-level 5/3 lifting predictor $\hat{D}_{\text{warp}}$.
- `(0, 1)` **`inter_fused_prior_warp`**: residual against convex combination $0.35\hat{D}_{\text{base}} + 0.65\hat{D}_{\text{warp}}$.

Segment 3 (`0xD2` format) partitions each subband into `8×8` tiles across 4 parallel stripes:
1. An `8×8` **zero-tile bitmap** skips all-zero background/sky tiles in `< 0.05` bits/tile via 14-bit Bernoulli rANS.
2. Active tiles classify each pixel into **4 causal magnitude contexts** using orientation-weighted neighbor energy $E = w_L |\hat{w}_{y, x-1}| + w_T |\hat{w}_{y-1, x}| + |\hat{w}_{y-1, x-1}|$ ($(w_L, w_T) = (2, 1)$ on horizontal edges $LH_{1,Y}$, $(1, 2)$ on vertical edges $HL_{1,Y}$, $(1, 1)$ on $HH_{1,Y}$) and encode via **sign-symmetric** ($f(-m) = f(+m)$) 14-bit empirical rANS so keyed per-tile sign encryption preserves exact compressed byte lengths.

On keyframes, **Wet-Paper Viterbi Syndrome-Trellis Coding** ($h=7$, 128 states) embeds the 3,309-byte `ML-DSA-65` signature into quantized $(LH_{1,Y}, HL_{1,Y})$ wire residual LSBs before rANS serialization; on P-frames, it embeds a 32-byte `SHAKE-256` Causal-DAG Merkle tag (`RV1_MERKLE_DAG_V1_5|...`), recoverable blindly via $\mathbf{m} = \mathbf{H}\mathbf{c}^* \pmod 2$ across all 4 detail prediction modes.

---

## 3. Binary Wire Format (`.rv1` v1.5 NAL Unit & `RV1V` Stream Container)

All multi-byte integers are little-endian unless explicitly noted (Magic is big-endian ASCII `RV1\0`).

```text
+-----------------------------------------------------------------------+
| RV1 NAL Unit Header (22 Bytes — Unencrypted for SFU Routing & Crop)   |
|  [0..3]   Magic          : 0x52 0x56 0x31 0x00 ("RV1\0")              |
|  [4]      Version/Flags  : bits[7:6]=version(3), bit0=PQC_HDR,        |
|                            bit1=HAS_MOTION, bit2=HAS_DETAIL,          |
|                            bit3=HAS_STC, bit4=DETAIL_INTER,           |
|                            bit5=DETAIL_FLOW_WARP                      |
|  [5]      FrameTypeAndQ  : bits[1:0]=FrameType (0=I, 1=ANC_P, 2=P),   |
|                            bits[7:2]=q_u6 (0..63 => q = q_u6 / 21.0)  |
|  [6..7]   GOP_ID         : uint16                                     |
|  [8..9]   Frame_Idx      : uint16 (frame index within GOP, 0..31)     |
|  [10..11] Ref_Idx        : uint16 (reference frame index in GOP)      |
|  [12..13] Width          : uint16 (original unpadded width)           |
|  [14..15] Height         : uint16 (original unpadded height)          |
|  [16..17] STCPayloadLen  : uint16 (embedded STC provenance bytes)     |
|  [18..21] DetailStepF32  : float32 (Delta_1 for Level-1 luma detail)  |
+-----------------------------------------------------------------------+
| PQC Crypto Header (1,100 Bytes — Present iff Flags.PQC_HDR == 1)      |
|  [0..1087] ML-KEM-768 Ciphertext (FIPS-203, 1,088 bytes)              |
|  [1088..1099] Nonce (12 bytes)                                        |
+-----------------------------------------------------------------------+
| Subband Offset Table (20 Bytes — Zero-Transcode Layer Dropping)       |
|  [0..3]   Len_Hyper      : uint32 (Segment 0 byte length)             |
|  [4..7]   Len_Motion     : uint32 (Segment 1m byte length, 0 if I)    |
|  [8..11]  Len_Base_WF12  : uint32 (4B len_wf1 + WF1 + fused WF2)      |
|  [12..15] Len_Base_WF3   : uint32 (Wavefront 3 Slice B Odd length)    |
|  [16..19] Len_Detail_L1  : uint32 (Segment 3 0xD2 4:2:0 detail bytes) |
+-----------------------------------------------------------------------+
| Segment 0  : Fisher-Yates Encrypted Centered Hyperprior rANS (64 ch)  |
| Segment 1m : 2-Scale Latent Motion rANS Stream (v_hat, if P-frame)    |
| Segment 1a : SC-ChARM Wavefront 1 (A_even) + Wavefront 2 (A_odd+B_ev) |
| Segment 1b : SC-ChARM Wavefront 3 (B_odd, 96-ch sign-masked)          |
| Segment 3  : 0xD2 4:2:0 Luma Detail 8x8-Tile 4-Ctx rANS + Wet STC     |
+-----------------------------------------------------------------------+
```

### Zero-Transcode SFU Truncation Rule
To downgrade an 8K RV1 packet to 4K (or 4K to 1080p) at a Selective Forwarding Unit without entropy decoding or GPU compute:
1. Clear `Flags.HAS_DETAIL` (bit 2), `Flags.HAS_STC` (bit 3), `Flags.DETAIL_INTER` (bit 4), and `Flags.DETAIL_FLOW_WARP` (bit 5), preserving the 2-bit version field (`3`) in `bits[7:6]`.
2. Set `STCPayloadLen = 0` and `Len_Detail_L1 = 0`.
3. Truncate the final `Len_Detail_L1` bytes (Segment 3). Because the `RV1_PROVENANCE_V1_4|` SHA3-256 digest covers header geometry, `FrameTypeAndQ`, the GOP anchor digest, and Segments `0, 1m, 1a, 1b`, base stream integrity remains unchanged under SFU truncation, while the receiver's `CrossBandDetailPredictor` $g_d(\hat{B}_t)$ automatically synthesizes high-frequency luma edges from the base subbands.

### Seekable Multi-Frame `RV1V` Stream Container Layout (v1.5)
Multi-frame `.rv1` video files begin with magic `RV1V` (`0x52 0x56 0x31 0x56`), a 28-byte stream header (`<4sBBHHHHHI B3s HH`: magic, container version `1`, container flags, `gop_size`, `width`, `height`, `fps_num`, `fps_den`, `num_frames`, `default_q_u6`, `dsa_pk_len`, `meta_json_len`), optional embedded 1,952-byte FIPS-204 `ML-DSA-65` public key and UTF-8 JSON metadata, an O(1) random-access Frame Index Table (`num_frames × 16` bytes `<IIHHBBH`: `offset_u32`, `length_u32`, `gop_id`, `frame_idx`, `ref_idx_u8`, `flags_and_type`, `q_milli`), and concatenated `RV1\0` NAL units in causal decode order.
