# Resoa-V1 (RV1) Bitstream & Architecture Specification (v1.6)

## 1. Scope and Design Objectives

Resoa-V1 (**RV1 v1.6**) is an open-source, wavelet-conditioned, unified variable-rate neural video codec and seekable multi-frame stream container (`RV1V`) designed for 4K (`3840×2160`) and 8K (`7680×4320`) real-time streaming, 10-bit `BT.2020-PQ` HDR delivery, full-stack browser WebGPU + WebAssembly SIMD playback, and archival distribution with:

1. **Block-Hybrid Patent Avoidance:** Eliminates DCT/DST block transforms, quadtree/binary-tree (QTBT/MTT) partitioning, angular intra prediction, sub-pixel FIR interpolation filters, loop filters (deblocking/SAO/ALF), and CABAC. All non-learned primitives are public domain or expired prior art: LeGall 5/3 integer-reversible lifting wavelets (Sweldens 1996 / LeGall 1988), bilinear grid sampling, and 32-bit range Asymmetric Numeral Systems (rANS, Duda 2013).
2. **Intrinsic 2×/4× Spatial Scalability & 16.0× VRAM Reduction:** A deterministic 2-level LeGall 5/3 lifting DWT isolates neural inference to the $H/4 \times W/4$ base subbands (`LL2, LH2, HL2, HH2`), while coding Level-1 `4:2:0` luma high-frequency subbands (`LH1_Y, HL1_Y, HH1_Y`) via wavelet-conditioned dead-zone scalar quantization and orientation-aware 2D-context 14-bit rANS. Dropping Payload Segment 3 at an SFU yields zero-transcode half-resolution decoding (4K from 8K, 1080p from 4K).
3. **Asymmetric Compute Profile, DCVC-TCM Feature Propagation, Semidefinite Latent RDO & Unified Variable-Rate Decoding:** Pairs a high-capacity conditional SwiGLU-gated analysis encoder, **DCVC-TCM Temporal Contextual Memory** (`f_hat` $24\text{-ch } H_p/8 \times W_p/8$ synthesis activations warped across causal GOP references via `tcm_ent_proj` + `tcm_base_head` with **0 extra synthesis decoder parameters**), encoder-only **Semidefinite Latent RDO** (`optimize_latents_rdo`) + closed-form **Bayesian RDOQ**, and a 2-scale coarse-to-fine wavelet motion estimator + $H_p/4$ wavelet warp deblur refiner with an ultra-lightweight depthwise-separable synthesis decoder (**`71,824` base synthesis parameters + `1,428` Cross-Band Detail Predictor parameters = `73,252` parameters / `146.5 KB` FP16**). All client neural stages execute in **23 WebGPU WGSL compute shaders** (`runtime/webgpu/rv1_decode.wgsl`) paired with a freestanding **WebAssembly SIMD** entropy/PQC/STC module (`runtime/webgpu/rv1_wasm_simd.wasm`, `126.4 KB`). Learned log-linear latent and motion gain banks serve **64 continuous quality levels** ($q \in [0.0, 3.0]$) from **one unified committed checkpoint** (`checkpoints/rv1_v16_unified.pt`) with **0 extra header bytes**.
4. **Bounded-Drift Closed-GOP Low-Delay Pyramid & `≤ 3`-Slot Ring-Buffer DPB:** Enforces a 32-frame closed GOP with strictly causal anchor referencing (`I0 -> P8, P16 -> P24`), capping maximum temporal warp hops at `≤ 4` with zero B-frame reordering delay. Deterministic last-consumer eviction (`last_needed[r] = max{u > r : ref(u) = r}`) bounds simultaneous live DPB storage across a 32-frame GOP to at most **3 reference slots** on GPU and CPU.
5. **Pure NIST FIPS-202/203/204 Post-Quantum Security & Wet-Paper Provenance:**
   - **Key Exchange:** NIST FIPS-203 **ML-KEM-768** (`1,088`-byte ciphertext) + **SHAKE-256** domain-separated KDF (`ENC`, `STEG`, `AUTH`), verified bit-exact between OpenSSL 3.6+ and freestanding browser WebAssembly SIMD.
   - **Pure `SHAKE-256` Format-Compliant Selective Cipher (Zero Non-Cryptographic PRNGs):** All non-cryptographic `SplitMix64` mixers from v1.0–v1.5 are eliminated in v1.6 across C++, Python, WebAssembly SIMD, and JavaScript. Hyperprior Fisher-Yates channel permutations and sign masks expand directly from domain-separated FIPS-202 `SHAKE-256` XOF streams (`|RV1_Z_FY_V16|`), 96-channel base wavefront sign masks expand from `|RV1_SIGN_V16|`, and active `8×8` detail tile sign masks expand from `|RV1_TILE_V16|`, incurring **0.000 bits/symbol** theoretical Shannon overhead while remaining 100% syntax-valid to unkeyed decoders.
   - **Full-GOP Provenance (Keyframe `ML-DSA-65` + Per-P-Frame Causal-DAG Merkle STC):** Keyframes carry NIST FIPS-204 **ML-DSA-65** (`3,309`-byte post-quantum digital signatures) verified directly against the container's embedded `1,952`-byte `ML-DSA-65` public key in both C++/OpenSSL and browser WebAssembly SIMD, while every P-frame embeds a `32`-byte (`256`-bit) **SHAKE-256 Causal-DAG Merkle Authenticator** binding `K_auth`, keyframe anchor digest $D_0$, immediate causal reference digest $D_{\text{ref}}$, and frame digest $D_t$ via **Wet-Paper Syndrome-Trellis Codes** (STC, Filler et al. 2011, Viterbi trellis height $h=7$, permutation tag `|RV1_STC_COPRIME|`).

---

## 2. Formal Mathematical Pipeline

### 2.1 Color Space (8-Bit `BT.709` SDR & 10-Bit `BT.2020-PQ` HDR) and Alignment
Input RGB frame $X_t^{\text{RGB}} \in [0, 1]^{3 \times H \times W}$ is converted either to ITU-R **BT.709** YCbCr (default 8-bit SDR):
$$
Y = 0.2126 R + 0.7152 G + 0.0722 B, \quad C_b = \frac{B - Y}{1.8556}, \quad C_r = \frac{R - Y}{1.5748}
$$
or, when `CONTAINER_FLAG_BT2020_PQ` (`0x08`) is set alongside `CONTAINER_FLAG_10BIT_HDR` (`0x04`), to ITU-R **BT.2020-NCL** YCbCr over SMPTE ST 2084 (**PQ**) transfer-encoded RGB ($m_1 = \frac{2610}{16384}, m_2 = \frac{2523}{32}, c_1 = \frac{3424}{4096}, c_2 = \frac{2413}{128}, c_3 = \frac{2392}{128}$):
$$
Y = 0.2627 R' + 0.6780 G' + 0.0593 B', \quad C_b = \frac{B' - Y}{1.8814}, \quad C_r = \frac{R' - Y}{1.4746}
$$
Before lifting analysis, $X_t$ is replicate-padded along the right/bottom edges to $(H_p, W_p) = (\lceil H / 128 \rceil \cdot 128, \lceil W / 128 \rceil \cdot 128)$ (e.g., 4K `3840×2160 -> 3840×2176`, 8K `7680×4320 -> 7680×4352`). Original $(W, H)$ are stored in the NAL header and cropped upon decode.

### 2.2 Deterministic 2-Level LeGall 5/3 Lifting DWT ($\Psi^{(2)}$) & Barrier-Synchronized Multi-Threaded iDWT
For 1D signal split into even $x_{2k}$ and odd $x_{2k+1}$ samples with boundary replication:
$$
d_k = x_{2k+1} - \frac{1}{2}(x_{2k} + x_{2k+2}), \qquad s_k = x_{2k} + \frac{1}{4}(d_{k-1} + d_k)
$$
(and exact integer-to-integer 10-bit form $d_k = x_{2k+1} - \lfloor(x_{2k} + x_{2k+2})/2\rfloor$, $s_k = x_{2k} + \lfloor(d_{k-1} + d_k + 2)/4\rfloor$). Two separable levels yield Level-1 subbands $(LL_1, LH_1, HL_1, HH_1) \in \mathbb{R}^{3 \times H_p/2 \times W_p/2}$ and Level-2 base subbands concatenated into $B_t \in \mathbb{R}^{12 \times H_p/4 \times W_p/4}$. In `rv1_inv_dwt_2level_v13_mt`, the 8-thread 3-row sliding-window inverse lifting kernel reads `q_detail` strictly read-only across stripe boundaries and performs the in-place DPB predictor accumulation (`q_detail += round(pred_detail / step)`) in a **separate barrier-synchronized thread-pool pass**, guaranteeing 100% deterministic multi-threaded reference reconstruction with zero stripe-boundary data races.

### 2.3 2-Scale Motion, DCVC-TCM Temporal Feature Propagation, Semidefinite Latent RDO & 3-Wavefront SC-ChARM
- **64-Level Continuous Variable-Rate Gain Interpolation:** Each NAL header packs $q_{u6} \in [0, 63]$ ($q = q_{u6}/21.0 \in [0.0, 3.0]$) into `FrameTypeAndQ[7:2]`, interpolating channel-wise gain vectors $(g_{\text{enc}}(q), g_{\text{dec}}(q)) \in \mathbb{R}_+^{96}$ and $(g_{v,\text{enc}}(q), g_{v,\text{dec}}(q)) \in \mathbb{R}_+^{32}$ log-linearly across 4 learned anchor rows.
- **2-Scale Wavelet Motion & Zero-Decoder-Param `DCVC-TCM` Feature Propagation (P-frames):**
  Stage 1 of $m_s(\hat{v}_t \odot g_{v,\text{dec}}(q))$ emits raw $H_p/16$ temporal entropy features $C_{\text{temp},0} \in \mathbb{R}^{48 \times H_p/16 \times W_p/16}$; Stage 2 synthesizes half-res flow $\hat{f}_t$, confidence gate $\hat{\alpha}_t$, and motion context $M_{\text{ctx}}$. From the causal reference frame's Stage-1 synthesis activation ($64\text{ ch}$ at $H_p/8 \times W_p/8$), RV1 v1.6 caches the leading $24$ channels $\hat{F}_{\text{ref}} \in \mathbb{R}^{24 \times H_p/8 \times W_p/8}$ (`0` new parameters added to `LightweightSynthesisDecoder`), bilinearly warps $\widetilde{F}_t = \mathcal{W}_{1/2}(\hat{F}_{\text{ref}}, \frac{1}{2}\hat{f}_t)$, projects `tcm_ent_proj`($\widetilde{F}_t$) into $C_{\text{temp}}$, and injects `tcm_base_head`($\widetilde{F}_t$) into the deblurred wavelet predictor $B_{\text{pred}}$:
  $$
  C_{\text{temp}} = C_{\text{temp},0} + p_{\text{tcm,ent}}(\widetilde{F}_t), \qquad B_{\text{pred}} = \hat{\alpha}_t \odot \Big(\Psi(\widetilde{LL}_{1,t}) + r_{\text{warp}}([\Psi(\widetilde{LL}_{1,t}), M_{\text{ctx}}]) + p_{\text{tcm,base}}(\widetilde{F}_t)\Big) + (1 - \hat{\alpha}_t) \odot B_{\text{gray}}
  $$
- **Encoder-Only Semidefinite Latent RDO & Closed-Form Bayesian RDOQ:** On top of closed-form Bayesian RDOQ over $\{0, k_{\text{trunc}}, k_{\text{round}}\}$, the v1.6 encoder optionally runs $K$ iterations (`--preset balanced` $K=2$, `--preset slow` $K=5$) of **Semidefinite Latent RDO** (`optimize_latents_rdo`), backpropagating analytical Gaussian differential rate + `CrossBandDetailPredictor` Segment-3 softplus bit cost + full-resolution RGB distortion with respect to $(r_t^{\text{scaled}}, \bar{z}_t)$ while freezing all network weights and monotonically retaining $\arg\min_{0 \le k \le K} J_k$ (`0` decoder parameters, `0.00 ms` decode latency, `0` header bits).
- **3-Wavefront Dual-Slice `SC-ChARM` & Synthesis Stack (`71,824 + 1,428 = 73,252` params):** Wavefront 1 ($25\%$, $A_{\text{even}}$ from $\Phi_t$), Wavefront 2 ($50\%$, fused $A_{\text{odd}} + B_{\text{even}}$ from $\hat{r}_{A,\text{even}}, \Psi_t$), and Wavefront 3 ($25\%$, $B_{\text{odd}}$ from $\hat{r}_A, \hat{r}_{B,\text{even}}, \Psi_t$) feed `LightweightSynthesisDecoder` ($71,824$ params) and `CrossBandDetailPredictor` ($1,428$ params). All float-to-index rANS scale lookups (`splitMuAndSigma`) use IEEE-754 single-precision `float32` (`Math.fround` in JS, `f32` in WGSL/C++/PyTorch) for cross-platform bit-exactness.

### 2.4 Pure `SHAKE-256` Domain-Separated Selective Cipher Specification
Given 32-byte encryption subkey $K_{\text{enc}}$, 64-bit `frame_nonce = (gop_id << 32) | frame_idx`, and 32-bit `frame_id`:
1. **Hyperprior Bijection (`|RV1_Z_FY_V16|`):** For each hyperprior channel $c \in [0, 63]$ of size $N = (H_p/64)(W_p/64)$, squeeze $4(N-1) + \lceil N/8 \rceil$ bytes from $\text{SHAKE256}(K_{\text{enc}} \,\|\, \texttt{"|RV1\_Z\_FY\_V16|"} \,\|\, \text{LE32}(\text{frame\_id}) \,\|\, \text{LE16}(c))$. Draw unbiased 32-bit Lemire fixed-point swaps $j = (\text{LE32}(\text{ks}_{4k}) \cdot (i + 1)) \gg 32$ for $i = N-1 \dots 1$, and apply packed sign bits from the trailing $\lceil N/8 \rceil$ bytes.
2. **Base Wavefront Sign Mask (`|RV1_SIGN_V16|`):** For each stripe $s \in [0, 7]$ and parity pass (`0` for WF1, `2`/`3` for WF2, `1` with `frame_nonce ^ 0x5746335F52563134` for WF3), squeeze $\lceil M_s / 8 \rceil$ sign-mask bytes from $\text{SHAKE256}(K_{\text{enc}} \,\|\, \texttt{"|RV1\_SIGN\_V16|"} \,\|\, \text{LE64}(\text{nonce}) \,\|\, \text{LE32}(s) \,\|\, \text{LE32}(\text{pass}))$ and flip signs of all nonzero residual symbols.
3. **Active `8×8` Detail Tile Sign Mask (`|RV1_TILE_V16|`):** For each nonzero `8×8` tile $(c, ty, tx)$ in Segment 3 (`0xD2`), squeeze an 8-byte (64-bit) mask from $\text{SHAKE256}(K_{\text{enc}} \,\|\, \texttt{"|RV1\_TILE\_V16|"} \,\|\, \text{LE64}(\text{frame\_nonce}) \,\|\, \text{LE32}((c \ll 24) \mid (ty \ll 12) \mid tx))$.

---

## 3. Binary Wire Format (`.rv1` v1.6 NAL Unit & `RV1V` Stream Container)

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
| Segment 0  : SHAKE-256 Fisher-Yates Encrypted Hyperprior rANS (64 ch) |
| Segment 1m : 2-Scale Latent Motion rANS Stream (v_hat, if P-frame)    |
| Segment 1a : SC-ChARM Wavefront 1 (A_even) + Wavefront 2 (A_odd+B_ev) |
| Segment 1b : SC-ChARM Wavefront 3 (B_odd, SHAKE-256 sign-masked)      |
| Segment 3  : 0xD2 4:2:0 Luma Detail 8x8-Tile 4-Ctx rANS + Wet STC     |
+-----------------------------------------------------------------------+
```

### Seekable Multi-Frame `RV1V` Stream Container, 10-Bit HDR Flags & HTTP `206` Range Streaming (v1.6)
Multi-frame `.rv1` files begin with magic `RV1V` (`0x52 0x56 0x31 0x56`), a 28-byte stream header (`<4sBBHHHHHI B3s HH`), optional embedded `1,952`-byte FIPS-204 `ML-DSA-65` public key (`CONTAINER_FLAG_HAS_DSA_PK = 0x01`), optional UTF-8 JSON metadata (`CONTAINER_FLAG_HAS_METADATA = 0x02`), 10-bit sample signaling (`CONTAINER_FLAG_10BIT_HDR = 0x04`), `BT.2020-NCL` + SMPTE ST 2084 PQ HDR color signaling (`CONTAINER_FLAG_BT2020_PQ = 0x08`), an `O(1)` Frame Index Table (`num_frames × 16` bytes `<IIHHBBH`), and concatenated `RV1\0` NAL units. Both `python/rv1_cli.py` (`--start-frame`, `--end-frame`) and the browser WebGPU player (`decodeUrlRangeStream` in `runtime/webgpu/rv1_player.js`) support `O(1)` GOP seeking and HTTP `206 Partial Content` `Range` streaming by fetching the leading header/index bytes followed only by the required GOP byte range.
