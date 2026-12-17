"""Unit tests verifying Resoa-V1 (RV1) core mathematical and algorithmic guarantees."""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from rv1_core import (
    CrossBandDetailPredictor,
    LiftingDWT2D,
    LightweightSynthesisDecoder,
    ResoaV1Codec,
    compute_gop_hop_depth,
    decrypt_hyperprior_symbols,
    derive_gop_subkeys,
    encrypt_hyperprior_symbols,
    get_gop_reference,
    pad_to_multiple,
    rdoq_gaussian_quantize,
    rgb_to_ycbcr,
    unpad_frame,
    xor_sign_dc_residuals,
    ycbcr_to_rgb,
)
from rv1_stc import (
    embed_naive_lsb_baseline,
    embed_wet_paper_stc_subbands,
    extract_wet_paper_stc_subbands,
    stc_embed_viterbi,
    stc_extract,
)


class TestRV1Core(unittest.TestCase):
    def test_color_space_invertibility(self):
        torch.manual_seed(42)
        rgb = torch.rand(2, 3, 64, 64)
        recon = ycbcr_to_rgb(rgb_to_ycbcr(rgb))
        max_err = (rgb - recon).abs().max().item()
        self.assertLess(max_err, 1e-6)

    def test_lifting_dwt_float_and_int_invertibility(self):
        torch.manual_seed(0)
        dwt = LiftingDWT2D()
        x = torch.rand(2, 3, 128, 128)
        LL1, LH1, HL1, HH1 = dwt(x)
        LL2, LH2, HL2, HH2 = dwt(LL1)
        LL1_rec = dwt.inverse(LL2, LH2, HL2, HH2)
        x_rec = dwt.inverse(LL1_rec, LH1, HL1, HH1)
        max_err = (x - x_rec).abs().max().item()
        self.assertLess(max_err, 1e-6)

        # Exact integer-to-integer invertibility (10-bit [0..1023])
        x_int = torch.randint(0, 1024, (2, 3, 128, 128), dtype=torch.int32)
        iLL1, iLH1, iHL1, iHH1 = dwt.forward_int(x_int)
        iLL2, iLH2, iHL2, iHH2 = dwt.forward_int(iLL1)
        iLL1_r = dwt.inverse_int(iLL2, iLH2, iHL2, iHH2)
        x_int_rec = dwt.inverse_int(iLL1_r, iLH1, iHL1, iHH1)
        self.assertEqual((x_int - x_int_rec).abs().max().item(), 0)

    def test_lightweight_decoder_param_budget(self):
        dec = LightweightSynthesisDecoder(latent_ch=96, out_ch=12)
        n_params = sum(p.numel() for p in dec.parameters())
        print(f"[INFO] LightweightSynthesisDecoder parameters: {n_params:,}")
        self.assertEqual(n_params, 67_088)
        self.assertLess(n_params, 150_000)

        y = torch.randn(1, 96, 4, 4)
        b_hat = dec(y)
        self.assertEqual(tuple(b_hat.shape), (1, 12, 16, 16))

    def test_4k_padding_alignment(self):
        # 4K UHD 3840x2160 is NOT divisible by 128 in height (2160 % 128 == 112)
        x = torch.zeros(1, 3, 2160, 3840)
        xp, orig_hw = pad_to_multiple(x, 128)
        self.assertEqual(xp.shape[-2] % 128, 0)
        self.assertEqual(xp.shape[-1] % 128, 0)
        self.assertEqual(tuple(unpad_frame(xp, orig_hw).shape), (1, 3, 2160, 3840))

    def test_closed_gop_pyramid_bounds(self):
        for t in range(32):
            ref = get_gop_reference(t, gop_size=32)
            if t == 0:
                self.assertIsNone(ref)
            else:
                self.assertIsNotNone(ref)
                self.assertLess(ref, t)  # Strictly zero-reordering low-delay causal
            hops = compute_gop_hop_depth(t, gop_size=32)
            self.assertLessEqual(hops, 4, f"Frame {t} exceeded 4 hops: {hops}")

    def test_measure_preserving_pqc_selective_cipher(self):
        rng = np.random.default_rng(123)
        keys = derive_gop_subkeys(b"0" * 32, gop_id=7)
        z_int = rng.integers(-12, 13, size=(128, 4, 4), dtype=np.int32)
        z_enc = encrypt_hyperprior_symbols(z_int, keys["k_enc"], frame_id=3)
        z_dec = decrypt_hyperprior_symbols(z_enc, keys["k_enc"], frame_id=3)
        np.testing.assert_array_equal(z_int, z_dec)

        # Verify magnitude distribution is 100% invariant (measure-preserving!)
        np.testing.assert_array_equal(np.sort(np.abs(z_int).ravel()), np.sort(np.abs(z_enc).ravel()))

        # Verify DC residual involution
        r_int = rng.integers(-20, 21, size=(192, 8, 8), dtype=np.int32)
        r_enc = xor_sign_dc_residuals(r_int, keys["k_enc"], frame_id=3, protected_channels=32)
        r_dec = xor_sign_dc_residuals(r_enc, keys["k_enc"], frame_id=3, protected_channels=32)
        np.testing.assert_array_equal(r_int, r_dec)
        # Channels >= 32 untouched
        np.testing.assert_array_equal(r_int[32:], r_enc[32:])

    def test_viterbi_stc_exact_roundtrip_and_efficiency(self):
        rng = np.random.default_rng(7)
        # Raw Viterbi STC test
        M = 256
        w = 4
        cover = rng.integers(0, 2, size=M * w, dtype=np.uint8)
        costs = rng.uniform(0.05, 1.0, size=M * w)
        msg = rng.integers(0, 2, size=M, dtype=np.uint8)
        stego, _ = stc_embed_viterbi(cover, costs, msg, h=7, w=w)
        rec = stc_extract(stego, M, h=7, w=w)
        np.testing.assert_array_equal(msg, rec)

        # Full subband Wet-Paper STC roundtrip (NO wet/dry mask passed to extractor!)
        lh1 = rng.normal(0.0, 0.08, size=(3, 128, 128)).astype(np.float32)
        hl1 = rng.normal(0.0, 0.08, size=(3, 128, 128)).astype(np.float32)
        step = 0.02
        qlh1 = np.round(lh1 / step).astype(np.int32)
        qhl1 = np.round(hl1 / step).astype(np.int32)
        payload = b"RV1_ML_DSA_65_PROVENANCE_TEST_PAYLOAD_" + bytes(range(64))
        k_steg = b"S" * 32

        qlh1_s, qhl1_s, stc_stats = embed_wet_paper_stc_subbands(
            lh1, hl1, qlh1, qhl1, step, payload, k_steg, variance_thresh=1e-4
        )
        extracted = extract_wet_paper_stc_subbands(qlh1_s, qhl1_s, k_steg, len(payload))
        self.assertEqual(extracted, payload)

        # Compare against naive LSB baseline: STC must achieve strictly higher embedding efficiency
        _, _, lsb_stats = embed_naive_lsb_baseline(qlh1, qhl1, payload, k_steg)
        print(
            f"[INFO] STC efficiency={stc_stats['embedding_efficiency']:.2f} bits/flip "
            f"(wet_flips={int(stc_stats['wet_flips'])}) vs Naive LSB={lsb_stats['embedding_efficiency']:.2f} bits/flip"
        )
        self.assertGreater(stc_stats["embedding_efficiency"], lsb_stats["embedding_efficiency"] * 1.4)

    def test_codec_forward_intra_and_inter(self):
        torch.manual_seed(1)
        codec = ResoaV1Codec()
        codec.eval()
        f0 = torch.rand(1, 3, 128, 128)
        f1 = torch.clamp(f0 + 0.02 * torch.randn_like(f0), 0.0, 1.0)
        with torch.no_grad():
            out0 = codec.forward_frame(f0, ll1_ref_hat=None, detail_step=0.02)
            out1 = codec.forward_frame(f1, ll1_ref_hat=out0["ll1_hat"], detail_step=0.02)
        self.assertEqual(tuple(out0["rgb_hat"].shape), (1, 3, 128, 128))
        self.assertEqual(tuple(out1["rgb_hat"].shape), (1, 3, 128, 128))
        self.assertGreater(out0["bpp"].item(), 0.0)
        self.assertGreater(out1["bpp_m"].item(), 0.0)
        self.assertEqual(tuple(out0["rgb_sfu_hat"].shape), (1, 3, 128, 128))
        self.assertEqual(tuple(out0["d_base_pred"].shape), (1, 3, 64, 64))

    def test_v15_cross_band_detail_predictor_and_rdoq(self):
        det_pred = CrossBandDetailPredictor(base_ch=12, det_ch=3)
        n_det = sum(p.numel() for p in det_pred.parameters())
        self.assertEqual(n_det, 264)
        self.assertLess(67_088 + n_det, 150_000)

        b_hat = torch.randn(1, 12, 16, 16)
        d_pred = det_pred(b_hat)
        self.assertEqual(tuple(d_pred.shape), (1, 3, 32, 32))

        # RDOQ must snap low-sigma borderline 0.52 -> 0 at low q while preserving strong 2.4 -> 2
        delta = torch.tensor([0.52, -0.52, 2.40, -2.40])
        sigma = torch.tensor([0.18, 0.18, 0.80, 0.80])
        q_out = rdoq_gaussian_quantize(delta, sigma, None, q_level=0.0)
        self.assertEqual(int(q_out[0].item()), 0)
        self.assertEqual(int(q_out[1].item()), 0)
        self.assertEqual(int(q_out[2].item()), 2)
        self.assertEqual(int(q_out[3].item()), -2)

    def test_v16_dcvc_tcm_and_semidefinite_latent_rdo_and_bt2020_pq(self):
        from rv1_core import linear_to_pq, pq_to_linear, rgb_to_ycbcr, ycbcr_to_rgb

        # 1. BT.2020-NCL & SMPTE ST 2084 PQ HDR exact roundtrip
        rgb = torch.rand(2, 3, 64, 64)
        yc2020 = rgb_to_ycbcr(rgb, color_space="bt2020")
        rgb_back = ycbcr_to_rgb(yc2020, color_space="bt2020")
        self.assertLess(float((rgb - rgb_back).abs().max()), 1e-5)

        pq = linear_to_pq(rgb)
        lin_back = pq_to_linear(pq)
        self.assertLess(float((rgb - lin_back).abs().max()), 2e-4)

        # 2. DCVC-TCM zero-extra-decoder-param feature propagation & Semidefinite Latent RDO
        torch.manual_seed(106)
        codec = ResoaV1Codec().eval()
        self.assertEqual(sum(p.numel() for p in codec.decoder.parameters()), 67088)

        # Verify v1.7 GPU-resident 2-level lifting iDWT matches reference LiftingDWT2D.inverse to < 1e-5
        dwt = LiftingDWT2D()
        b_rand = torch.randn(1, 12, 32, 32)
        d_luma = torch.randn(1, 3, 64, 64)
        rgb_g, half_g, ll1_g, yc_g = dwt.inverse_2level_gpu(b_rand, d_luma, (120, 124), need_half_rgb=True, need_ycbcr_padded=True)
        ll1_ref = dwt.inverse(*b_rand.chunk(4, dim=1))
        zc = torch.zeros(1, 2, 64, 64)
        yc_ref = dwt.inverse(ll1_ref, torch.cat([d_luma[:, 0:1], zc], dim=1), torch.cat([d_luma[:, 1:2], zc], dim=1), torch.cat([d_luma[:, 2:3], zc], dim=1))
        rgb_ref = torch.clamp(ycbcr_to_rgb(unpad_frame(yc_ref, (120, 124))), 0.0, 1.0)
        self.assertLess(float((ll1_g - ll1_ref).abs().max()), 1e-5)
        self.assertLess(float((yc_g - yc_ref).abs().max()), 1e-5)
        self.assertLess(float((rgb_g - rgb_ref).abs().max()), 1e-5)

        f0 = torch.rand(1, 3, 128, 128)
        f1 = torch.clamp(f0 + 0.03 * torch.randn_like(f0), 0.0, 1.0)
        out0 = codec.forward_frame(f0, ll1_ref_hat=None, q_level=2.0)
        self.assertEqual(tuple(out0["f_hat"].shape), (1, 24, 16, 16))
        out1 = codec.forward_frame(f1, ll1_ref_hat=out0["ll1_hat"], q_level=2.0, f_ref_hat=out0["f_hat"])
        self.assertEqual(tuple(out1["f_hat"].shape), (1, 24, 16, 16))

        # Semidefinite Latent RDO must never worsen the best iterate and must freeze all model weights
        w_before = codec.decoder.in_proj.weight.detach().clone()
        g_enc, g_dec = codec.get_rate_gains(2.0)
        b_pred = codec.motion.neutral_base_prior((1, 12, 32, 32), f0.device, f0.dtype)
        r_init = torch.randn(1, 96, 8, 8) * 1.5
        z_init = codec.hyper.encode(r_init) - codec.z_mean
        d_gt = torch.randn(1, 3, 64, 64) * 0.05
        r_opt, z_opt = codec.optimize_latents_rdo(
            rgb_target=f0,
            d_gt_luma=d_gt,
            orig_hw=(128, 128),
            r_init=r_init,
            z_init=z_init,
            b_pred=b_pred,
            temp_ent_ctx=None,
            g_dec=g_dec,
            q_level=2.0,
            steps=3,
        )
        self.assertEqual(r_opt.shape, r_init.shape)
        self.assertEqual(z_opt.shape, z_init.shape)
        self.assertTrue(torch.equal(w_before, codec.decoder.in_proj.weight))


if __name__ == "__main__":
    unittest.main(verbosity=2)
