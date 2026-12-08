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

from rv1_bitstream import decode_nal_to_frame, encode_frame_to_nal, strip_detail_layer_sfu
from rv1_core import ResoaV1Codec
from rv1_native import (
    mldsa65_keygen,
    mldsa65_sign,
    mldsa65_verify,
    mlkem768_decaps,
    mlkem768_encaps,
    mlkem768_keygen,
    rans_decode_gaussian,
    rans_decode_sparse,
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
        print(f"[INFO] Real OpenSSL 3.6.3 ML-KEM-768 total={t_kem:.3f}ms, ML-DSA-65 total={t_dsa:.3f}ms")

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
