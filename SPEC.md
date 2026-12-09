# Resoa-V1 (RV1) Bitstream & Architecture Specification (v1.2)

## 1. Scope and Design Objectives

Resoa-V1 (**RV1**) is an open-source, wavelet-conditioned neural video codec designed for 4K (`3840×2160`) and 8K (`7680×4320`) real-time streaming and archival distribution with:

1. **Block-Hybrid Patent Avoidance:** Eliminates DCT/DST block transforms, quadtree/binary-tree (QTBT/MTT) partitioning, angular intra prediction, sub-pixel FIR interpolation filters, loop filters (deblocking/SAO/ALF), and CABAC. All non-learned primitives are public domain or expired prior art: LeGall 5/3 integer-reversible lifting wavelets (Sweldens 1996 / LeGall 1988), bilinear grid sampling, and 32-bit range Asymmetric Numeral Systems (rANS, Duda 2013).
2. **Intrinsic 2×/4× Spatial Scalability & 16× VRAM Reduction:** A deterministic 2-level LeGall 5/3 lifting DWT isolates neural inference to the $H/4 \times W/4$ base subbands (`LL2, LH2, HL2, HH2`), while coding Level-1 high-frequency subbands (`LH1, HL1, HH1`) via wavelet-conditioned scalar quantization and sparse rANS. Dropping Payload Segment 3 at an SFU yields zero-transcode half-resolution decoding (4K from 8K, 1080p from 4K).
3. **Asymmetric Compute Profile:** Pairs a high-capacity SwiGLU-gated analysis encoder with an ultra-lightweight depthwise-separable synthesis decoder (`< 150,000` parameters; specifically `123,728` parameters in v1.0) executable in real-time WebGPU compute shaders.
4. **Bounded-Drift Closed-GOP Low-Delay Pyramid:** Enforces a 32-frame closed GOP with hierarchical anchor referencing (`I0 -> P8 -> P16 -> P24`) and quantized latent motion side-information, capping maximum temporal warp hops at `≤ 4` with zero B-frame reordering delay.
5. **Native Post-Quantum Security & Wet-Paper Provenance:**
   - Key exchange: NIST FIPS-203 **ML-KEM-768** (1,088-byte ciphertext) + **HKDF-SHA3-256**.
   - Confidentiality: Measure-preserving, **format-compliant selective encryption** (keyed channel-wise spatial permutation + sign-bit masking on hyperprior $\hat{z}_t$ and DC residual channels $c \in [0, 31]$) incurring **0.000 bits** of entropy overhead while remaining 100% syntax-valid to unkeyed decoders.
   - Provenance: NIST FIPS-204 **ML-DSA-65** (3,309-byte post-quantum digital signatures) embedded via **Wet-Paper Syndrome-Trellis Codes** (STC, Filler et al. 2011, Viterbi trellis height $h=7$) into quantized `LH1, HL1` coefficients before rANS coding, recoverable with zero bit errors without side-channel knowledge of the wet/dry mask.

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

### 2.3 Base Neural Codec & Quantized Latent Motion
- **Analysis:** $y_t = g_a(B_t) \in \mathbb{R}^{192 \times H_p/32 \times W_p/32}$.
- **Inter Prediction (for P-frames):** A motion encoder compresses $(y_t, \hat{y}_{\text{ref}}) \mapsto v_t \in \mathbb{R}^{32 \times H_p/64 \times W_p/64}$. The quantized latent motion code $\hat{v}_t = \lfloor v_t \rceil$ is entropy-coded via factorized rANS in Segment 1m. Both encoder and decoder run the lightweight motion synthesizer $m_s(\hat{v}_t) \mapsto (\hat{m}_t, \hat{\alpha}_t)$ and compute:
  $$
  \tilde{y}_t = \hat{\alpha}_t \odot \mathcal{W}(\hat{y}_{\text{ref}}, \hat{m}_t), \qquad r_t = y_t - \tilde{y}_t
  $$
  where $\mathcal{W}$ is bilinear `grid_sample` warping with border padding and $\hat{\alpha}_t \in [0, 1]^{192 \times H_p/32 \times W_p/32}$ is a disocclusion confidence gate.
- **Hyperprior & 2-Pass Depthwise-Separable Checkerboard Entropy Model:**
  $$
  z_t = h_a(|r_t|), \quad \hat{z}_t = \lfloor z_t \rceil, \quad \Phi_t = h_s(\hat{z}_t)
  $$
  - Pass 1 (Anchor $M_{\text{even}}$, $i+j \equiv 0 \pmod 2$): $(\mu_t^{(1)}, \sigma_t^{(1)}) = g_{ep}(\Phi_t, \mathbf{0})$.
  - Quantize anchors: $\bar{r}_t^{(1)} = \lfloor r_t - \mu_t^{(1)} \rceil$, $\hat{r}_t^{(1)} = \bar{r}_t^{(1)} + \mu_t^{(1)}$.
  - Pass 2 (Non-Anchor $M_{\text{odd}}$, $i+j \equiv 1 \pmod 2$): $(\mu_t^{(2)}, \sigma_t^{(2)}) = g_{ep}(\Phi_t, \hat{r}_t^{(1)} \odot M_{\text{even}})$.
  - Quantize non-anchors: $\bar{r}_t^{(2)} = \lfloor r_t - \mu_t^{(2)} \rceil$, $\hat{r}_t = \hat{r}_t^{(1)} \odot M_{\text{even}} + (\bar{r}_t^{(2)} + \mu_t^{(2)}) \odot M_{\text{odd}}$.
- **Lightweight Synthesis ($g_s$, 123,728 params):** Reconstructs $\hat{B}_t = g_s(\tilde{y}_t + \hat{r}_t)$, then $\widehat{LL}_1 = \Psi^{-1}(\widehat{LL}_2, \widehat{LH}_2, \widehat{HL}_2, \widehat{HH}_2)$.

### 2.4 Level-1 Detail Layer & Wet-Paper Viterbi STC
For full-resolution reconstruction, Level-1 subbands $(LH_1, HL_1, HH_1)$ are scalar-quantized with step $\Delta_1$ (and dead-zone threshold $\theta_{\text{dz}} = 0.55$):
$$
w_i = \frac{\text{coeff}_i}{\Delta_1}, \qquad \hat{w}_i = \begin{cases} 0 & |w_i| < \theta_{\text{dz}} \\ \lfloor w_i \rceil & \text{otherwise} \end{cases}
$$
On P-frames, RV1 automatically selects the lowest-sparsity Level-1 residual representation among three modes without adding motion side-information bits: **intra** (`FLAG_DETAIL_INTER = 0`), **static inter** (`FLAG_DETAIL_INTER = 1`, $\hat{w}_t - \hat{w}_{\text{ref}}$), or **flow-warped inter** (`FLAG_DETAIL_INTER | FLAG_DETAIL_FLOW_WARP`, warping $\hat{w}_{\text{ref}}$ with the $16\times$-upsampled decoded latent flow $\hat{m}_t$).
Before lossless rANS coding of $\hat{w}$, **Wet-Paper Syndrome-Trellis Coding** (height $h=7$, rate $1/w$) embeds message $\mathbf{m} \in \{0, 1\}^M$ (carrying an ML-DSA-65 signature or signature shard) into the LSB vector $\mathbf{c} = (|\hat{w}| \bmod 2)$ of `LH1, HL1` permuted by $K_{\text{steg}}$:
- **Wet coefficients** ($|\hat{w}_i| = 0$ or $3\times 3$ local variance $\sigma^2_i < \tau$) receive $\rho_i = +\infty$.
- **Dry coefficients** receive exact MSE-optimal flip cost $\rho_i = (1 - 2|w_i - \hat{w}_i|) + \epsilon_0$.
- Viterbi minimization solves $\mathbf{c}^* = \arg\min_{\mathbf{H}\mathbf{c}' = \mathbf{m} \pmod 2} \sum_i \rho_i |c_i - c'_i|$.
- When $c^*_i \neq c_i$, $\hat{w}_i$ is nudged by $\pm 1$ in the direction of $w_i$ (moving toward the unquantized value, incurring exact squared error $\Delta e_i^2 = \Delta_1^2 (1 - 2\delta_i)$).
- **Decoder extraction** requires zero wet/dry mask side information: $\mathbf{m} = \mathbf{H}\mathbf{c}^* \pmod 2$.

### 2.5 Format-Compliant Post-Quantum Selective Encryption
From ML-KEM-768 shared secret $K_{\text{master}}$, HKDF-SHA3-256 derives per-GOP $(K_{\text{enc}}, K_{\text{steg}}, K_{\text{auth}})$.
Before rANS serialization:
1. Each channel $c$ of $\hat{z}_t$ undergoes a SHAKE-256 keyed spatial permutation $\pi_c$ and non-zero sign flip $s_{c,h,w} \in \{-1, +1\}$.
2. Channels $c \in [0, 31]$ of $\bar{r}_t$ undergo non-zero sign flipping via SHAKE-256 keystream $S_t^{(\text{sign})}$.
Because the factorized hyperprior $p_c(\hat{z})$ and zero-mean Gaussian $p(\bar{r} \mid \sigma)$ are symmetric ($p(x)=p(-x)$) and spatially i.i.d. within each hyperprior channel, this transformation is a **measure-preserving bijection**: **0 bits** of compression penalty and **100% syntax compliance** on unkeyed decoders.

---

## 3. Binary Wire Format (`.rv1` NAL Unit Layout)

All multi-byte integers are little-endian unless explicitly noted (Magic is big-endian ASCII `RV1\0`).

```text
+-----------------------------------------------------------------------+
| RV1 NAL Unit Header (22 Bytes — Unencrypted for SFU Routing & Crop)   |
|  [0..3]   Magic          : 0x52 0x56 0x31 0x00 ("RV1\0")              |
|  [4]      Version/Flags  : bits[7:6]=version(1), bit0=PQC_HDR,        |
|                            bit1=HAS_MOTION, bit2=HAS_DETAIL,          |
|                            bit3=HAS_STC, bit4=DETAIL_INTER,           |
|                            bit5=DETAIL_FLOW_WARP                      |
|  [5]      FrameType      : 0=INTRA, 1=ANCHOR_P, 2=INTER_P             |
|  [6..7]   GOP_ID         : uint16                                     |
|  [8..9]   Frame_Idx      : uint16 (frame index within GOP, 0..31)     |
|  [10..11] Ref_Idx        : uint16 (reference frame index in GOP)      |
|  [12..13] Width          : uint16 (original unpadded width)           |
|  [14..15] Height         : uint16 (original unpadded height)          |
|  [16..17] STCPayloadLen  : uint16 (embedded STC provenance bytes)     |
|  [18..21] DetailStepF32  : float32 (Delta_1 for Level-1 detail)       |
+-----------------------------------------------------------------------+
| PQC Crypto Header (1,100 Bytes — Present iff Flags.PQC_HDR == 1)      |
|  [0..1087] ML-KEM-768 Ciphertext (FIPS-203, 1,088 bytes)              |
|  [1088..1099] Nonce (12 bytes)                                        |
+-----------------------------------------------------------------------+
| Subband Offset Table (20 Bytes — Zero-Transcode Layer Dropping)       |
|  [0..3]   Len_Hyper      : uint32 (Segment 0 byte length)             |
|  [4..7]   Len_Motion     : uint32 (Segment 1m byte length, 0 if I)    |
|  [8..11]  Len_Base_Anchor: uint32 (Segment 1a byte length)            |
|  [12..15] Len_Base_NonAnc: uint32 (Segment 1b byte length)            |
|  [16..19] Len_Detail_L1  : uint32 (Segment 3 byte length; drop for    |
|                            zero-transcode 2x spatial downscale)       |
+-----------------------------------------------------------------------+
| Segment 0  : Encrypted Hyperprior rANS Stream (z_hat_enc)             |
| Segment 1m : Latent Motion rANS Stream (v_hat, if P-frame)            |
| Segment 1a : Base Latent Anchor rANS Stream (M_even, sign-masked DC)  |
| Segment 1b : Base Latent Non-Anchor rANS Stream (M_odd, sign-masked)  |
| Segment 3  : Level-1 Detail rANS Stream (LH1, HL1, HH1 + Wet STC)     |
+-----------------------------------------------------------------------+
```

### Zero-Transcode SFU Truncation Rule
To downgrade an 8K RV1 packet to 4K (or 4K to 1080p) at a Selective Forwarding Unit without entropy decoding or GPU compute:
1. Clear `Flags.HAS_DETAIL` (bit 2), `Flags.HAS_STC` (bit 3), `Flags.DETAIL_INTER` (bit 4), and `Flags.DETAIL_FLOW_WARP` (bit 5), preserving the 2-bit version field in `bits[7:6]`.
2. Set `Len_Detail_L1 = 0`.
3. Truncate the final `Len_Detail_L1` bytes (Segment 3).

---

## 4. Entropy Coding Format (8-Stripe Multi-Threaded 14-bit Active-Support rANS)

RV1 v1.2 uses an 8-stripe multi-threaded 32-bit state rANS coder (`RANS_L = 1 << 16`, precision `SCALE_BITS = 14`, total frequency `M = 16384`) with 64 logarithmically spaced discrete zero-mean Gaussian CDF tables $\sigma_k \in [0.11, 40.0]$. Each scale table restricts active support dynamically to $[-\lceil 6\sigma_k \rceil, +\lceil 6\sigma_k \rceil]$ (capped at `[-255, +255]`) plus escape coding for out-of-range magnitudes, eliminating probability-floor waste on zero symbols while guaranteeing lossless invertibility across all quantized symbols. Level-1 detail streams use 8-stripe sparse zero-run rANS with fused C++ sign masking and reference residual addition.
