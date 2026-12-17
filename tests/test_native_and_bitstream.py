"""End-to-end integration tests for native C++ PQC (ML-KEM-768 / ML-DSA-65),
32-bit rANS entropy coding, binary .rv1 NAL round-trip, SFU layer dropping,
wrong-key format-compliant decoding, and Wet-Paper STC provenance verification."""

import os
import sys
import time
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from rv1_bitstream import (
    decode_nal_to_frame,
    decode_rv1_container,
    encode_frame_to_nal,
    encode_video_to_rv1_container,
    pack_rv1_container,
    strip_container_detail_sfu,
    strip_detail_layer_sfu,
    unpack_rv1_container,
)
from rv1_core import LiftingDWT2D, ResoaV1Codec, get_gop_reference, ycbcr_to_rgb
from rv1_native import (
    inv_dwt_2level_ycbcr_to_rgb_mt,
    mldsa65_keygen,
    mldsa65_sign,
    mldsa65_verify,
    mlkem768_decaps,
    mlkem768_encaps,
    mlkem768_keygen,
    rans_decode_detail_2d_mt,
    rans_decode_gaussian,
    rans_decode_sparse,
    rans_encode_detail_2d_mt,
    rans_encode_gaussian,
    rans_encode_sparse,
)


class TestNativeAndBitstream(unittest.TestCase):
    def test_real_fips203_mlkem768_and_fips204_mldsa65(self):
        t0 = time.perf_counter()
        pk, sk = mlkem768_keygen()
        ct, ss_enc = mlkem768_encaps(pk)
        ss_dec = mlkem768_decaps(sk, ct)
        t_kem = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(pk), 1184)
        self.assertEqual(len(sk), 2400)
        self.assertEqual(len(ct), 1088)
        self.assertEqual(ss_enc, ss_dec)

        t1 = time.perf_counter()
        dpk, dsk = mldsa65_keygen()
        msg = b"RV1 frame provenance test digest"
        sig = mldsa65_sign(dsk, msg)
        ok = mldsa65_verify(dpk, msg, sig)
        bad = mldsa65_verify(dpk, msg + b"!", sig)
        t_dsa = (time.perf_counter() - t1) * 1000.0
        self.assertEqual(len(sig), 3309)
        self.assertTrue(ok)
        self.assertFalse(bad)
        print(f"[INFO] Real OpenSSL 3.5+ EVP ML-KEM-768 total={t_kem:.3f}ms, ML-DSA-65 total={t_dsa:.3f}ms")

    def test_rans_gaussian_and_sparse_bit_exact(self):
        rng = np.random.default_rng(99)
        sigmas = rng.uniform(0.15, 12.0, size=(32, 16, 16)).astype(np.float32)
        syms = np.round(rng.normal(0.0, sigmas)).astype(np.int32)
        # Inject extreme escape symbols > 127 and < -127
        syms[0, 0, 0] = 512
        syms[0, 0, 1] = -399
        raw = rans_encode_gaussian(syms, sigmas)
        rec = rans_decode_gaussian(raw, sigmas)
        np.testing.assert_array_equal(syms, rec)

        # Sparse Level-1 detail subband test (90% zeros + escape values)
        sp = np.zeros((9, 64, 64), dtype=np.int32)
        nz = rng.random(sp.shape) < 0.08
        sp[nz] = rng.integers(-15, 16, size=int(nz.sum()), dtype=np.int32)
        sp[0, 1, 1] = 240
        sp[0, 1, 2] = -241
        sp_bytes = rans_encode_sparse(sp)
        sp_rec = rans_decode_sparse(sp_bytes, sp.shape)
        np.testing.assert_array_equal(sp, sp_rec)
        print(f"[INFO] Gaussian rANS: {len(raw)}B for {syms.size} syms; Sparse rANS: {len(sp_bytes)}B for {sp.size} syms")

    def test_full_nal_roundtrip_pqc_stc_sfu_and_wrong_key(self):
        torch.manual_seed(42)
        codec = ResoaV1Codec()
        # Scale encoder/hyper output slightly so untrained latents are non-zero for encryption testing
        with torch.no_grad():
            for m in codec.encoder.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(2.5)
            for m in codec.hyper.h_a.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(2.5)
        codec.eval()

        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()

        # 512x512 frame gives 2*3*256*256 = 393,216 cover coeffs in LH1+HL1 (> 2 * 26,488 bits for ML-DSA-65!)
        f0 = torch.rand(1, 3, 512, 512)
        f1 = torch.clamp(f0 + 0.03 * torch.randn_like(f0), 0.0, 1.0)

        # Encode I-frame with ML-KEM-768 header + full 3,309-byte ML-DSA-65 Wet-Paper STC provenance!
        nal0, y0_enc, tel0 = encode_frame_to_nal(
            codec,
            f0,
            gop_id=1,
            frame_idx=0,
            ref_idx=0,
            y_ref_hat=None,
            detail_step=0.02,
            include_detail=True,
            pqc_kem_pk=kem_pk,
            pqc_dsa_sk=dsa_sk,
        )
        self.assertEqual(tel0["stc_payload_len"], 3309)

        # 1. Authorized decode: exact latent match + ML-DSA-65 signature VERIFIED!
        dec0 = decode_nal_to_frame(codec, nal0, pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
        self.assertTrue(dec0["provenance_verified"])
        self.assertEqual(dec0["master_secret"], tel0["master_secret"])
        self.assertLess((dec0["y_hat"] - y0_enc).abs().max().item(), 1e-5)

        # 2. Encode P-frame referencing y0_enc (reusing session secret, no 1100B KEM header!)
        nal1, y1_enc, tel1 = encode_frame_to_nal(
            codec,
            f1,
            gop_id=1,
            frame_idx=1,
            ref_idx=0,
            y_ref_hat=y0_enc,
            detail_step=0.02,
            include_detail=True,
            session_master_secret=tel0["master_secret"],
            pqc_dsa_sk=dsa_sk,
        )
        self.assertEqual(tel1["header_bytes"], 42)  # 22B NAL + 20B Offset Table, 0B KEM!
        dec1 = decode_nal_to_frame(
            codec, nal1, y_ref_hat=dec0["y_hat"], session_master_secret=dec0["master_secret"], pqc_dsa_pk=dsa_pk
        )
        self.assertTrue(dec1["provenance_verified"])
        self.assertLess((dec1["y_hat"] - y1_enc).abs().max().item(), 1e-5)

        # Verify motion-stream provenance binding: tampering 1 byte in seg_motion invalidates ML-DSA-65!
        mot_pos = 22 + 20 + tel1["seg_hyper_bytes"]
        if tel1["seg_motion_bytes"] > 0:
            tampered_nal1 = bytearray(nal1)
            tampered_nal1[mot_pos] ^= 0x01
            # Even if rANS still parses (or flip final byte of seg_motion), provenance digest changes
            tampered_nal1 = bytearray(nal1)
            tampered_nal1[mot_pos + tel1["seg_motion_bytes"] - 1] ^= 0x01
            try:
                dec1_bad = decode_nal_to_frame(
                    codec, bytes(tampered_nal1), y_ref_hat=dec0["y_hat"],
                    session_master_secret=dec0["master_secret"], pqc_dsa_pk=dsa_pk,
                )
                self.assertFalse(dec1_bad["provenance_verified"])
            except RuntimeError:
                pass  # rANS corruption on tampered motion stream is also safely rejected

        # 3. Zero-transcode SFU truncation: drop Segment 3 without decoding!
        nal0_half = strip_detail_layer_sfu(nal0)
        self.assertLess(len(nal0_half), len(nal0))
        dec0_half = decode_nal_to_frame(codec, nal0_half, pqc_kem_sk=kem_sk)
        self.assertFalse(dec0_half["has_detail"])
        self.assertEqual(tuple(dec0_half["half_res_rgb"].shape), (1, 3, 256, 256))
        # Half-res base LL1 reconstruction must be bit-identical to full-res base LL1!
        self.assertLess((dec0_half["half_res_rgb"] - dec0["half_res_rgb"]).abs().max().item(), 1e-6)

        # 4. Wrong-key unauthorized decode: parses cleanly with ZERO crash!
        wrong_dec = decode_nal_to_frame(codec, nal0, session_master_secret=b"WRONG_KEY_" + b"0" * 22)
        self.assertEqual(tuple(wrong_dec["rgb_hat"].shape), (1, 3, 512, 512))
        diff = (wrong_dec["rgb_hat"] - dec0["rgb_hat"]).abs().mean().item()
        self.assertGreater(diff, 0.05)
        print(
            f"[INFO] Full 512x512 NAL={len(nal0):,}B (SFU half-res={len(nal0_half):,}B), "
            f"ML-DSA-65 verified={dec0['provenance_verified']}, wrong-key L1 diff={diff:.4f}"
        )

    def test_cpp_idwt_matches_pytorch_with_out_of_gamut_clamping(self):
        dwt = LiftingDWT2D()
        torch.manual_seed(7)
        pad_h, pad_w, orig_h, orig_w = 256, 384, 240, 360
        b_hat = torch.randn(1, 12, pad_h // 4, pad_w // 4) * 0.6 + 0.3
        q_det = torch.randint(-4, 5, (1, 9, pad_h // 2, pad_w // 2), dtype=torch.int32)
        step = 0.08
        ll2, lh2, hl2, hh2 = torch.chunk(b_hat, 4, dim=1)
        ll1 = dwt.inverse(ll2, lh2, hl2, hh2)
        lh1 = q_det[:, 0:3].float() * step
        hl1 = q_det[:, 3:6].float() * step
        hh1 = q_det[:, 6:9].float() * (step * 1.35)
        ycbcr = dwt.inverse(ll1, lh1, hl1, hh1)
        rgb_pt = torch.clamp(ycbcr_to_rgb(ycbcr), 0.0, 1.0)[0, :, :orig_h, :orig_w].numpy()
        half_pt = torch.clamp(ycbcr_to_rgb(ll1), 0.0, 1.0)[0, :, : (orig_h + 1) // 2, : (orig_w + 1) // 2].numpy()

        rgb_cpp, half_cpp = inv_dwt_2level_ycbcr_to_rgb_mt(
            b_hat[0].numpy(), q_det[0].numpy(), step, pad_h, pad_w, orig_h, orig_w
        )
        self.assertLess(float(np.max(np.abs(rgb_pt - rgb_cpp))), 1e-5)
        self.assertLess(float(np.max(np.abs(half_pt - half_cpp))), 1e-5)

    def test_multiframe_gop_detail_exact_roundtrip_and_no_aliasing(self):
        """Regression test for disjoint NAL flags and refcount-safe DPB detail buffer pooling."""
        torch.manual_seed(123)
        codec = ResoaV1Codec().eval()
        kem_pk, kem_sk = mlkem768_keygen()
        y_enc, y_dec, q_enc, q_dec = {}, {}, {}, {}
        sec_e = sec_d = None
        base = torch.rand(1, 3, 256, 256)
        for t in range(8):
            ridx = get_gop_reference(t, gop_size=32)
            # Alternate small motion and larger perturbation to exercise intra & inter detail modes
            frame = torch.clamp(base + (0.01 if t % 2 else 0.12) * torch.randn_like(base), 0.0, 1.0)
            nal, ye, tel = encode_frame_to_nal(
                codec,
                frame,
                gop_id=3,
                frame_idx=t,
                ref_idx=0 if ridx is None else ridx,
                y_ref_hat=None if ridx is None else y_enc[ridx],
                q_detail_ref=None if ridx is None else q_enc[ridx],
                detail_step=0.05,
                include_detail=True,
                pqc_kem_pk=kem_pk if t == 0 else None,
                session_master_secret=None if t == 0 else sec_e,
            )
            if t == 0:
                sec_e = tel["master_secret"]
            y_enc[t], q_enc[t] = ye, tel["q_detail_hat"]

            dec = decode_nal_to_frame(
                codec,
                nal,
                y_ref_hat=None if ridx is None else y_dec[ridx],
                q_detail_ref=None if ridx is None else q_dec[ridx],
                pqc_kem_sk=kem_sk if t == 0 else None,
                session_master_secret=None if t == 0 else sec_d,
            )
            if t == 0:
                sec_d = dec["master_secret"]
            y_dec[t], q_dec[t] = dec["y_hat"], dec["q_detail_hat"]
            np.testing.assert_array_equal(q_enc[t], q_dec[t])
        # Ensure earlier GOP references were never overwritten in place by subsequent decodes
        for t in range(8):
            np.testing.assert_array_equal(q_enc[t], q_dec[t])

    def test_v14_unified_variable_rate_and_detail_2d_rans(self):
        """Verify v1.4 8x8 zero-tile 4-context detail rANS and 64-level continuous variable-rate NALs."""
        rng = np.random.default_rng(2026)
        det = np.zeros((3, 128, 128), dtype=np.int32)
        # Leave top half sparse/all-zero 8x8 tiles; populate textured patches + escape magnitudes > 63
        patch_mask = rng.random((3, 64, 64)) < 0.22
        det[:, 32:96, 32:96][patch_mask] = rng.integers(-18, 19, size=int(patch_mask.sum()), dtype=np.int32)
        det[0, 40, 40] = 312
        det[1, 41, 41] = -289
        key = b"RV1_V14_DETAIL2D_KEY_32BYTES_XYZ"
        enc_2d = rans_encode_detail_2d_mt(det, num_stripes=4, sign_key=key, frame_nonce=77)
        rec_2d = rans_decode_detail_2d_mt(enc_2d, det.shape, sign_key=key, frame_nonce=77)
        np.testing.assert_array_equal(det, rec_2d)

        # Wrong key decodes cleanly with zero crash and scrambled signs
        wrong_2d = rans_decode_detail_2d_mt(enc_2d, det.shape, sign_key=b"0" * 32, frame_nonce=77)
        self.assertEqual(wrong_2d.shape, det.shape)
        self.assertFalse(np.array_equal(det, wrong_2d))

        # Continuous variable-rate roundtrip from a single unified codec instance
        torch.manual_seed(14)
        codec = ResoaV1Codec()
        with torch.no_grad():
            for m in codec.encoder.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(2.2)
        codec.eval()
        frame = torch.rand(1, 3, 256, 256)
        nal_lo, y_lo, _ = encode_frame_to_nal(codec, frame, detail_step=0.14, q_level=0.35)
        nal_hi, y_hi, _ = encode_frame_to_nal(codec, frame, detail_step=0.05, q_level=2.75)
        self.assertGreater(len(nal_hi), len(nal_lo))
        dec_lo = decode_nal_to_frame(codec, nal_lo)
        dec_hi = decode_nal_to_frame(codec, nal_hi)
        self.assertAlmostEqual(dec_lo["q_level"], round(round(0.35 * 21.0) / 21.0, 4), places=3)
        self.assertAlmostEqual(dec_hi["q_level"], round(round(2.75 * 21.0) / 21.0, 4), places=3)
        self.assertLess((dec_lo["y_hat"] - y_lo).abs().max().item(), 1e-5)
        self.assertLess((dec_hi["y_hat"] - y_hi).abs().max().item(), 1e-5)

    def test_v15_rv1v_container_per_pframe_merkle_stc_and_sfu(self):
        """Verify seekable RV1V multi-frame container, per-P-frame 32B Merkle STC, and mid-GOP tamper rejection."""
        torch.manual_seed(2027)
        codec = ResoaV1Codec().eval()
        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()

        rng = np.random.default_rng(15)
        base = rng.uniform(0.1, 0.9, size=(3, 512, 512)).astype(np.float32)
        frames = np.stack(
            [np.clip(base + 0.025 * rng.standard_normal(base.shape).astype(np.float32), 0.0, 1.0) for _ in range(5)],
            axis=0,
        )

        container_bytes, _ = encode_video_to_rv1_container(
            codec,
            frames,
            q_base=2.0,
            detail_step_base=0.04,
            gop_size=32,
            fps_num=24,
            fps_den=1,
            pqc_kem_pk=kem_pk,
            pqc_dsa_sk=dsa_sk,
            pqc_dsa_pk=dsa_pk,
            enable_pframe_stc=True,
            use_rdoq=True,
            metadata={"suite": "test_v15"},
        )

        parsed = unpack_rv1_container(container_bytes)
        self.assertTrue(parsed["is_container"])
        self.assertEqual(parsed["num_frames"], 5)
        self.assertEqual(parsed["frames"][0]["stc_payload_len"], 3309)
        for t in range(1, 5):
            self.assertEqual(parsed["frames"][t]["stc_payload_len"], 32)

        dec_res = decode_rv1_container(codec, container_bytes, pqc_kem_sk=kem_sk)
        self.assertEqual(dec_res["frames_tchw"].shape, (5, 3, 512, 512))
        for rep in dec_res["reports"]:
            self.assertTrue(rep["provenance_verified"], f"Frame {rep['index']} failed STC verification")

        # Zero-transcode SFU leaf-only & full container stripping
        sfu_leaf = strip_container_detail_sfu(container_bytes, leaf_only=True)
        sfu_full = strip_container_detail_sfu(container_bytes, leaf_only=False)
        self.assertLess(len(sfu_leaf), len(container_bytes))
        self.assertLess(len(sfu_full), len(sfu_leaf))
        dec_sfu = decode_rv1_container(codec, sfu_full, pqc_kem_sk=kem_sk)
        self.assertEqual(dec_sfu["frames_tchw"].shape, (5, 3, 512, 512))

        # Mid-GOP P-frame tamper: flip 1 byte in P-frame 2's base residual (`seg_non_anchor`) and re-mux
        nals_tampered = [f["nal_bytes"] for f in parsed["frames"]]
        p2 = bytearray(nals_tampered[2])
        # Offset table starts at byte 22 on P-frames (no PQC header): <5I> = hyper, motion, anchor, non_anchor, detail
        import struct
        lh, lm, la, lna, ld = struct.unpack_from("<5I", p2, 22)
        non_anchor_pos = 22 + 20 + lh + lm + la
        p2[non_anchor_pos + max(0, lna // 2)] ^= 0x01
        nals_tampered[2] = bytes(p2)
        tampered_container = pack_rv1_container(
            nals_tampered, width=512, height=512, fps_num=24, fps_den=1, gop_size=32, default_q=2.0, pqc_dsa_pk=dsa_pk
        )
        try:
            bad_res = decode_rv1_container(codec, tampered_container, pqc_kem_sk=kem_sk)
            self.assertTrue(bad_res["reports"][0]["provenance_verified"])
            self.assertFalse(bad_res["reports"][2]["provenance_verified"])
        except RuntimeError:
            pass  # rANS stream sanity check rejection is also valid tamper detection

    def test_cli_checkpoint_validation_and_generalized_gop64(self):
        """Regression test for PR #5 review: CLI missing-checkpoint rejection & gop_size=64 DPB retention."""
        import unittest.mock as mock
        import rv1_cli
        from rv1_core import get_gop_reference, is_gop_reference_frame

        # 1. Explicit nonexistent checkpoint path must fail immediately
        with self.assertRaises(FileNotFoundError):
            rv1_cli._load_codec("/tmp/nonexistent_rv1_ckpt_12345.pt", torch.device("cpu"))

        # 2. Missing default checkpoints in a fresh checkout must fail unless allow_untrained=True
        with mock.patch.object(rv1_cli, "_resolve_checkpoint_path", return_value=None):
            with self.assertRaises(FileNotFoundError):
                rv1_cli._load_codec(None, torch.device("cpu"), allow_untrained=False)
            c1 = rv1_cli._load_codec(None, torch.device("cpu"), allow_untrained=True)
            c2 = rv1_cli._load_codec(None, torch.device("cpu"), allow_untrained=True)
            for p1, p2 in zip(c1.parameters(), c2.parameters()):
                self.assertTrue(torch.equal(p1, p2))

        # 3. Verify reference graph consistency across arbitrary valid GOP sizes and encode/decode gop_size=64 (>= 33 frames)
        for gs in (1, 8, 16, 32, 33, 64, 128, 256):
            for idx in range(1, gs):
                ref = get_gop_reference(idx, gop_size=gs)
                self.assertIsNotNone(ref)
                self.assertLess(ref, idx)
                self.assertTrue(
                    is_gop_reference_frame(ref, gop_size=gs),
                    f"gop_size={gs}: frame {idx} references {ref}, which was not marked as a retained reference!",
                )
        with self.assertRaises(ValueError):
            get_gop_reference(0, gop_size=0)
        with self.assertRaises(ValueError):
            get_gop_reference(0, gop_size=300)

        torch.manual_seed(77)
        codec = ResoaV1Codec().eval()
        rng = np.random.default_rng(77)
        frames34 = rng.uniform(0.15, 0.85, size=(34, 3, 128, 128)).astype(np.float32)
        stream64, _ = encode_video_to_rv1_container(
            codec,
            frames34,
            q_base=1.5,
            detail_step_base=0.10,
            gop_size=64,
            enable_pframe_stc=False,
            use_rdoq=True,
        )
        dec64 = decode_rv1_container(codec, stream64)
        self.assertEqual(dec64["frames_tchw"].shape, (34, 3, 128, 128))
        self.assertEqual(dec64["container"]["gop_size"], 64)

    def test_v16_no_splitmix_and_dpb_stripe_race_determinism(self):
        """Regression test for external v1.5 review: zero SplitMix64 PRNG anywhere + zero multi-thread DPB stripe race."""
        import glob
        from rv1_core import _pure_py_hyperprior_fy, decrypt_hyperprior_symbols, encrypt_hyperprior_symbols
        from rv1_native import inv_dwt_2level_v13_mt

        # 1. Static source audit: zero occurrences of non-cryptographic SplitMix64 across python/ and runtime/
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        src_patterns = [
            os.path.join(root_dir, "python", "*.py"),
            os.path.join(root_dir, "runtime", "cpp", "*.cpp"),
            os.path.join(root_dir, "runtime", "wasm", "*.c"),
            os.path.join(root_dir, "runtime", "webgpu", "*.js"),
        ]
        for pat in src_patterns:
            for p in glob.glob(pat):
                with open(p, "r", encoding="utf-8") as f:
                    txt = f.read().lower()
                self.assertNotIn("splitmix", txt, f"Found banned non-cryptographic PRNG in {p}")

        # 2. Pure-Python SHAKE-256 Fisher-Yates must match C++ native SHAKE-256 Fisher-Yates bit-for-bit
        rng = np.random.default_rng(2026)
        z_orig = rng.integers(-25, 26, size=(64, 8, 8), dtype=np.int32)
        key32 = bytes(range(1, 33))
        z_cpp_enc = encrypt_hyperprior_symbols(z_orig, key32, frame_id=42)
        z_py_enc = _pure_py_hyperprior_fy(z_orig, key32, frame_id=42, encrypt=True)
        self.assertTrue(np.array_equal(z_cpp_enc, z_py_enc))
        self.assertTrue(np.array_equal(decrypt_hyperprior_symbols(z_cpp_enc, key32, frame_id=42), z_orig))

        # 3. 8-thread inv_dwt_2level_v13_mt with need_ycbcr_padded=True must have zero stripe-boundary data race
        b_hat = rng.standard_normal((12, 64, 64)).astype(np.float32) * 0.25
        q_init = rng.integers(-8, 9, size=(3, 128, 128), dtype=np.int32)
        pred_3 = rng.standard_normal((3, 128, 128)).astype(np.float32) * 0.18
        step = 0.05
        scales = np.array([step, step, step * 1.35], dtype=np.float32)[:, None, None]
        v = pred_3 / scales
        expected_q_dpb = q_init + np.where(v >= 0.0, v + 0.5, v - 0.5).astype(np.int32)

        ref_rgb = None
        ref_ycbcr = None
        for _ in range(32):
            q_work = q_init.copy()
            rgb_np, _, _, yc_np = inv_dwt_2level_v13_mt(
                b_hat, q_work, pred_3, step, 2.0, 256, 256, 256, 256,
                need_half_rgb=False, need_ll1=True, need_ycbcr_padded=True,
                reuse_buffers=False, detail_channels=3,
            )
            self.assertTrue(np.array_equal(q_work, expected_q_dpb))
            if ref_rgb is None:
                ref_rgb = rgb_np
                ref_ycbcr = yc_np
            else:
                self.assertTrue(np.array_equal(rgb_np, ref_rgb))
                self.assertTrue(np.array_equal(yc_np, ref_ycbcr))

    def test_v16_streaming_ring_dpb_o1_seek_and_10bit_hdr(self):
        """Verify 10-bit BT.2020-PQ HDR container flags, O(1) GOP seeking, and <= 3 active ring-buffer DPB slots."""
        from rv1_bitstream import (
            CONTAINER_FLAG_10BIT_HDR,
            CONTAINER_FLAG_BT2020_PQ,
            decode_rv1_container_iter,
            unpack_rv1_container,
        )

        torch.manual_seed(116)
        codec = ResoaV1Codec().eval()
        rng = np.random.default_rng(116)
        frames = rng.uniform(0.1, 0.9, size=(8, 3, 128, 128)).astype(np.float32)
        stream, _ = encode_video_to_rv1_container(
            codec,
            frames,
            q_base=2.0,
            detail_step_base=0.06,
            gop_size=4,
            enable_pframe_stc=False,
            bit_depth=10,
            color_space="bt2020",
        )
        info = unpack_rv1_container(stream)
        self.assertTrue(bool(info["container_flags"] & CONTAINER_FLAG_10BIT_HDR))
        self.assertTrue(bool(info["container_flags"] & CONTAINER_FLAG_BT2020_PQ))
        self.assertEqual(info["bit_depth"], 10)
        self.assertEqual(info["color_space"], "bt2020")

        full_dec = decode_rv1_container(codec, stream)
        # Seek directly to frame 6 (inside GOP #2 [frames 4..7]): must skip GOP #1 and match full_dec[6:8] bit-for-bit!
        sought = list(decode_rv1_container_iter(codec, stream, start_frame=6, end_frame=8))
        self.assertEqual(len(sought), 2)
        self.assertEqual(sought[0][2]["index"], 6)
        self.assertTrue(np.allclose(sought[0][1], full_dec["frames_tchw"][6], atol=1e-6))
        self.assertTrue(np.allclose(sought[1][1], full_dec["frames_tchw"][7], atol=1e-6))
        for _, _, rep in decode_rv1_container_iter(codec, stream):
            self.assertLessEqual(rep["dpb_active_slots"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
