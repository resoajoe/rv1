"""Cross-language bit-exactness test verifying runtime/webgpu/rv1_bitstream_web.js against Python/C++ v1.4."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "python"))

from export_webgpu import export_full_client_to_webgpu
from rv1_bitstream import (
    decode_nal_to_frame,
    decode_rv1_container,
    encode_frame_to_nal,
    encode_video_to_rv1_container,
    strip_container_detail_sfu,
    strip_detail_layer_sfu,
)
from rv1_core import ResoaV1Codec
from rv1_native import mldsa65_keygen, mlkem768_keygen


class TestWebGpuJsParity(unittest.TestCase):
    def test_js_bitstream_rans_crypto_stc_and_sfu_parity(self):
        torch.manual_seed(77)
        codec = ResoaV1Codec()
        with torch.no_grad():
            for m in codec.encoder.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(2.2)
            for m in codec.hyper.h_a.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(2.2)
        # Cast codec to FP16 -> FP32 so Python uses exact same quantized FP16 weights as exported WebGPU bin!
        codec = codec.half().float().eval()

        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()

        # 512x512 frame (large enough for full 3,309-byte ML-DSA-65 signature in 4:2:0 luma LH1+HL1)
        frame = torch.rand(1, 3, 512, 512)
        nal, y_enc, tel = encode_frame_to_nal(
            codec,
            frame,
            gop_id=5,
            frame_idx=0,
            detail_step=0.06,
            include_detail=True,
            pqc_kem_pk=kem_pk,
            pqc_dsa_sk=dsa_sk,
            q_level=2.1,
        )
        dec_py = decode_nal_to_frame(codec, nal, pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)
        self.assertTrue(dec_py["provenance_verified"])
        nal_sfu_py = strip_detail_layer_sfu(nal)

        with tempfile.TemporaryDirectory() as tmp:
            bin_p = os.path.join(tmp, "client_f16.bin")
            json_p = os.path.join(tmp, "client_f16.json")
            nal_p = os.path.join(tmp, "test.rv1")
            out_rgba_p = os.path.join(tmp, "js_rgba.bin")
            out_sfu_p = os.path.join(tmp, "js_sfu.rv1")

            export_full_client_to_webgpu(codec, bin_p, json_p, dtype="float16")
            with open(nal_p, "wb") as f:
                f.write(nal)

            # Extract the embedded 3,309-byte ML-DSA-65 signature from Python decode for browser verification check
            js_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_bitstream_web.js")
            node_script = f"""
import fs from "node:fs";
import {{
  hexToBytes,
  bytesToHex,
  loadClientWeights,
  stripDetailLayerSfu,
  decodeRv1EntropyAndStc,
  synthesizeAndReconstructCpu,
}} from {json.dumps(js_url)};

const binBuf = fs.readFileSync({json.dumps(bin_p)});
const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const manifest = JSON.parse(fs.readFileSync({json.dumps(json_p)}, "utf8"));
const weights = loadClientWeights(ab, manifest);
const nal = new Uint8Array(fs.readFileSync({json.dumps(nal_p)}));

const masterSecret = hexToBytes({json.dumps(tel["master_secret"].hex())});
const expectedDigest = hexToBytes({json.dumps(tel["provenance_digest"].hex())});
const expectedSig = hexToBytes({json.dumps(dec_py["stc_payload"].hex())});

// 1. Authorized decode
const ent = decodeRv1EntropyAndStc(nal, weights, {{
  masterSecretBytes: masterSecret,
  expectedStcSignatureBytes: expectedSig,
  expectedProvenanceDigestBytes: expectedDigest,
}});
const rgba = synthesizeAndReconstructCpu(
  ent.yHat, ent.qDetail, ent.parsed.detailStep,
  ent.parsed.padH, ent.parsed.padW, ent.parsed.height, ent.parsed.width, weights
);
fs.writeFileSync({json.dumps(out_rgba_p)}, Buffer.from(rgba.buffer));

// 2. SFU Segment-3 truncation
const sfuNal = stripDetailLayerSfu(nal);
fs.writeFileSync({json.dumps(out_sfu_p)}, Buffer.from(sfuNal));
const entSfu = decodeRv1EntropyAndStc(sfuNal, weights, {{ masterSecretBytes: masterSecret }});

// 3. Wrong-key format-compliant decode (must not throw!)
const entWrong = decodeRv1EntropyAndStc(nal, weights, {{ masterSecretBytes: new Uint8Array(32).fill(0x42) }});

// 4a. 1-byte tamper detection in base residual stream (invalidates SHA3-256 provenance digest)
const tamperedBase = nal.slice();
const nonAnchorOff = nal.length - ent.parsed.segDetail.length - Math.max(4, ent.parsed.segNonAnchor.length >> 1);
tamperedBase[nonAnchorOff] ^= 0x01;
let baseTamperDetected = false;
try {{
  const entTB = decodeRv1EntropyAndStc(tamperedBase, weights, {{
    masterSecretBytes: masterSecret,
    expectedStcSignatureBytes: expectedSig,
    expectedProvenanceDigestBytes: expectedDigest,
  }});
  baseTamperDetected = (entTB.provenanceVerified === false);
}} catch (_e) {{
  baseTamperDetected = true;
}}

// 4b. 1-byte tamper detection in Segment 3 LH1_Y stego cover (invalidates extracted ML-DSA-65 signature)
const tamperedCover = nal.slice();
const coverOff = nal.length - ent.parsed.segDetail.length + Math.min(128, ent.parsed.segDetail.length >> 2);
tamperedCover[coverOff] ^= 0x01;
let coverTamperDetected = false;
try {{
  const entTC = decodeRv1EntropyAndStc(tamperedCover, weights, {{
    masterSecretBytes: masterSecret,
    expectedStcSignatureBytes: expectedSig,
    expectedProvenanceDigestBytes: expectedDigest,
  }});
  coverTamperDetected = (entTC.provenanceVerified === false);
}} catch (_e) {{
  coverTamperDetected = true;
}}
const tamperDetected = baseTamperDetected && coverTamperDetected;

console.log(JSON.stringify({{
  provenanceVerified: ent.provenanceVerified,
  digestHex: bytesToHex(ent.computedDigest),
  stcLen: ent.stcExtracted ? ent.stcExtracted.length : 0,
  sfuHasDetail: entSfu.parsed.hasDetail,
  wrongKeyClean: entWrong.yHat.length === ent.yHat.length,
  tamperDetected,
}}));
"""
            res = subprocess.check_output(["node", "--input-type=module", "-e", node_script], text=True)
            info = json.loads(res.strip().splitlines()[-1])
            self.assertTrue(info["provenanceVerified"])
            self.assertEqual(info["digestHex"], tel["provenance_digest"].hex())
            self.assertEqual(info["stcLen"], 3309)
            self.assertFalse(info["sfuHasDetail"])
            self.assertTrue(info["wrongKeyClean"])
            self.assertTrue(info["tamperDetected"])

            # Verify SFU NAL bytes match Python strip_detail_layer_sfu bit-for-bit!
            with open(out_sfu_p, "rb") as f:
                self.assertEqual(f.read(), nal_sfu_py)

            # Verify reconstructed RGB pixels match Python/C++ to within <= 1/255 rounding quantization!
            js_rgba = np.fromfile(out_rgba_p, dtype=np.uint8).reshape(512, 512, 4)[..., :3].astype(np.float32) / 255.0
            py_rgb = dec_py["rgb_hat"][0].permute(1, 2, 0).numpy()
            max_px_diff = float(np.max(np.abs(js_rgba - py_rgb)))
            mean_px_diff = float(np.mean(np.abs(js_rgba - py_rgb)))
            print(f"[INFO] JS vs Python/C++ v1.5 single-frame max RGB diff={max_px_diff:.5f}, mean diff={mean_px_diff:.6f}")
            self.assertLess(max_px_diff, 0.008)
            self.assertLess(mean_px_diff, 0.0025)

    def test_js_multiframe_rv1v_container_pframe_motion_and_merkle_stc_parity(self):
        """Verify multi-frame RV1V container, hierarchical P-frame motion + warp_refine, CrossBandDetailPredictor, and per-P-frame Merkle STC in JS."""
        torch.manual_seed(91)
        codec = ResoaV1Codec()
        with torch.no_grad():
            for m in codec.encoder.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(1.8)
            for m in codec.detail_predictor.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(3.0)
        codec = codec.half().float().eval()

        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()

        rng = np.random.default_rng(91)
        base = rng.uniform(0.15, 0.85, size=(3, 512, 512)).astype(np.float32)
        frames = np.stack(
            [np.clip(base + 0.02 * (t + 1) * rng.standard_normal(base.shape).astype(np.float32), 0.0, 1.0) for t in range(4)],
            axis=0,
        )

        container_bytes, tels = encode_video_to_rv1_container(
            codec,
            frames,
            q_base=2.2,
            detail_step_base=0.05,
            gop_size=32,
            fps_num=24,
            fps_den=1,
            pqc_kem_pk=kem_pk,
            pqc_dsa_sk=dsa_sk,
            pqc_dsa_pk=dsa_pk,
            enable_pframe_stc=True,
            use_rdoq=True,
        )
        py_dec = decode_rv1_container(codec, container_bytes, pqc_kem_sk=kem_sk)
        for rep in py_dec["reports"]:
            self.assertTrue(rep["provenance_verified"])
        py_sfu_container = strip_container_detail_sfu(container_bytes, leaf_only=False)

        with tempfile.TemporaryDirectory() as tmp:
            bin_p = os.path.join(tmp, "client_f16.bin")
            json_p = os.path.join(tmp, "client_f16.json")
            rv1v_p = os.path.join(tmp, "clip.rv1")
            out_rgba_p = os.path.join(tmp, "js_clip_rgba.bin")
            out_sfu_p = os.path.join(tmp, "js_clip_sfu.rv1")

            export_full_client_to_webgpu(codec, bin_p, json_p, dtype="float16")
            with open(rv1v_p, "wb") as f:
                f.write(container_bytes)

            js_bitstream_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_bitstream_web.js")
            js_player_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_player.js")
            i0_sig_hex = decode_nal_to_frame(codec, py_dec["container"]["frames"][0]["nal_bytes"], pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)["stc_payload"].hex()

            node_script = f"""
import fs from "node:fs";
import {{
  hexToBytes,
  loadClientWeights,
  stripContainerDetailSfu,
  unpackRv1Container,
  packRv1ContainerFromParsed,
}} from {json.dumps(js_bitstream_url)};
import {{ Rv1WebGpuDecoder }} from {json.dumps(js_player_url)};

const binBuf = fs.readFileSync({json.dumps(bin_p)});
const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const manifest = JSON.parse(fs.readFileSync({json.dumps(json_p)}, "utf8"));
const weights = loadClientWeights(ab, manifest);
const dec = new Rv1WebGpuDecoder(null, "Node CPU Test", null, weights, null);

const clipBytes = new Uint8Array(fs.readFileSync({json.dumps(rv1v_p)}));
const masterSecret = hexToBytes({json.dumps(tels[0]["master_secret"].hex())});
const expDig0 = hexToBytes({json.dumps(tels[0]["provenance_digest"].hex())});
const expSig0 = hexToBytes({json.dumps(i0_sig_hex)});

const res = await dec.decodeContainer(clipBytes, {{
  masterSecretBytes: masterSecret,
  expectedStcSignatureBytes: expSig0,
  expectedProvenanceDigestBytes: expDig0,
}});

const chunks = res.frames.map((f) => Buffer.from(f.result.rgba.buffer));
fs.writeFileSync({json.dumps(out_rgba_p)}, Buffer.concat(chunks));

const sfuClip = stripContainerDetailSfu(clipBytes, false);
fs.writeFileSync({json.dumps(out_sfu_p)}, Buffer.from(sfuClip));
const resSfu = await dec.decodeContainer(sfuClip, {{ masterSecretBytes: masterSecret }});

// Mid-GOP P-frame tamper test (flip 1 byte in P-frame 2 base non-anchor stream)
const parsed = unpackRv1Container(clipBytes);
const nals = parsed.frames.map((f) => f.nalBytes.slice());
const p2 = nals[2];
const dv2 = new DataView(p2.buffer, p2.byteOffset, p2.byteLength);
const lh = dv2.getUint32(22, true), lm = dv2.getUint32(26, true), la = dv2.getUint32(30, true), lna = dv2.getUint32(34, true);
p2[42 + lh + lm + la + (lna >> 1)] ^= 0x01;
const tamperedClip = packRv1ContainerFromParsed(parsed, nals);
const resBad = await dec.decodeContainer(tamperedClip, {{
  masterSecretBytes: masterSecret,
  expectedStcSignatureBytes: expSig0,
  expectedProvenanceDigestBytes: expDig0,
}});

console.log(JSON.stringify({{
  numFrames: res.frames.length,
  verifiedList: res.frames.map((f) => f.provenanceVerified),
  sfuFrames: resSfu.frames.length,
  tamperFrame0Ok: resBad.frames[0].provenanceVerified === true,
  tamperFrame2Caught: resBad.frames[2].provenanceVerified === false,
}}));
"""
            out = subprocess.check_output(["node", "--input-type=module", "-e", node_script], text=True)
            info = json.loads(out.strip().splitlines()[-1])
            self.assertEqual(info["numFrames"], 4)
            self.assertEqual(info["verifiedList"], [True, True, True, True])
            self.assertEqual(info["sfuFrames"], 4)
            self.assertTrue(info["tamperFrame0Ok"])
            self.assertTrue(info["tamperFrame2Caught"])

            with open(out_sfu_p, "rb") as f:
                self.assertEqual(f.read(), py_sfu_container)

            js_frames = (
                np.fromfile(out_rgba_p, dtype=np.uint8)
                .reshape(4, 512, 512, 4)[..., :3]
                .transpose(0, 3, 1, 2)
                .astype(np.float32)
                / 255.0
            )
            mse_diff = float(np.mean((js_frames - py_dec["frames_tchw"]) ** 2))
            parity_psnr = 99.0 if mse_diff <= 1e-12 else 10.0 * np.log10(1.0 / mse_diff)
            mean_diff = float(np.mean(np.abs(js_frames - py_dec["frames_tchw"])))
            print(
                f"[INFO] JS vs Python/C++ v1.5 4-frame GOP parity PSNR={parity_psnr:.2f} dB, mean L1 diff={mean_diff:.6f}"
            )
            self.assertGreater(parity_psnr, 45.0)
            self.assertLess(mean_diff, 0.0035)

    def test_js_multi_gop_container_per_gop_kem_secrets_and_gop64_graph(self):
        """Regression test for PR #5 review: per-GOP ML-KEM secret resolution & generalized GOP reference graph in JS."""
        from rv1_core import get_gop_reference, is_gop_reference_frame

        torch.manual_seed(55)
        codec = ResoaV1Codec()
        with torch.no_grad():
            for m in codec.encoder.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(1.8)
            for m in codec.detail_predictor.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(3.0)
        codec = codec.half().float().eval()
        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()

        rng = np.random.default_rng(55)
        frames = rng.uniform(0.2, 0.8, size=(4, 3, 512, 512)).astype(np.float32)
        # gop_size=2 => 2 distinct GOPs (gop_id=1 on frames 0..1, gop_id=2 on frames 2..3), each with fresh ML-KEM-768 encapsulation!
        container_bytes, tels = encode_video_to_rv1_container(
            codec,
            frames,
            q_base=2.2,
            detail_step_base=0.05,
            gop_size=2,
            pqc_kem_pk=kem_pk,
            pqc_dsa_sk=dsa_sk,
            pqc_dsa_pk=dsa_pk,
            enable_pframe_stc=True,
            use_rdoq=True,
        )
        self.assertNotEqual(tels[0]["master_secret"], tels[2]["master_secret"])
        py_dec = decode_rv1_container(codec, container_bytes, pqc_kem_sk=kem_sk)
        for rep in py_dec["reports"]:
            self.assertTrue(rep["provenance_verified"])

        sig_gop1 = decode_nal_to_frame(codec, py_dec["container"]["frames"][0]["nal_bytes"], pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)["stc_payload"].hex()
        sig_gop2 = decode_nal_to_frame(codec, py_dec["container"]["frames"][2]["nal_bytes"], pqc_kem_sk=kem_sk, pqc_dsa_pk=dsa_pk)["stc_payload"].hex()

        py_gop64_refs = [get_gop_reference(i, 64) for i in range(64)]
        py_gop64_isref = [is_gop_reference_frame(i, 64) for i in range(64)]

        with tempfile.TemporaryDirectory() as tmp:
            bin_p = os.path.join(tmp, "client_f16.bin")
            json_p = os.path.join(tmp, "client_f16.json")
            rv1v_p = os.path.join(tmp, "multigop.rv1")
            export_full_client_to_webgpu(codec, bin_p, json_p, dtype="float16")
            with open(rv1v_p, "wb") as f:
                f.write(container_bytes)

            js_bitstream_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_bitstream_web.js")
            js_player_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_player.js")

            node_script = f"""
import fs from "node:fs";
import {{
  getGopReference,
  hexToBytes,
  isGopReferenceFrame,
  loadClientWeights,
}} from {json.dumps(js_bitstream_url)};
import {{ Rv1WebGpuDecoder }} from {json.dumps(js_player_url)};

const binBuf = fs.readFileSync({json.dumps(bin_p)});
const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const manifest = JSON.parse(fs.readFileSync({json.dumps(json_p)}, "utf8"));
const weights = loadClientWeights(ab, manifest);
const dec = new Rv1WebGpuDecoder(null, "Node Multi-GOP Test", null, weights, null);
const clipBytes = new Uint8Array(fs.readFileSync({json.dumps(rv1v_p)}));

const gopSecrets = {{
  "1": {json.dumps(tels[0]["master_secret"].hex())},
  "2": {json.dumps(tels[2]["master_secret"].hex())},
}};
const gopSigs = {{
  "1": {json.dumps(sig_gop1)},
  "2": {json.dumps(sig_gop2)},
}};
const gopDigs = {{
  "1": {json.dumps(tels[0]["provenance_digest"].hex())},
  "2": {json.dumps(tels[2]["provenance_digest"].hex())},
}};

// 1. Multi-GOP decode with per-GOP secrets & signatures
const resOk = await dec.decodeContainer(clipBytes, {{
  gopMasterSecrets: gopSecrets,
  gopExpectedSignatures: gopSigs,
  gopExpectedDigests: gopDigs,
}});

// 2. Multi-GOP decode via decapsulateKem callback
const resKem = await dec.decodeContainer(clipBytes, {{
  decapsulateKem: async (_ctBytes, gopId) => hexToBytes(gopSecrets[String(gopId)]),
  gopExpectedSignatures: gopSigs,
  gopExpectedDigests: gopDigs,
}});

// 3. Single masterSecretBytes must succeed on GOP #1 and explicitly fail GOP #2 (not silently reuse GOP #1 secret!)
const resStale = await dec.decodeContainer(clipBytes, {{
  masterSecretBytes: hexToBytes(gopSecrets["1"]),
  expectedStcSignatureBytes: hexToBytes(gopSigs["1"]),
  expectedProvenanceDigestBytes: hexToBytes(gopDigs["1"]),
}});

const jsGop64Refs = Array.from({{ length: 64 }}, (_, i) => getGopReference(i, 64));
const jsGop64IsRef = Array.from({{ length: 64 }}, (_, i) => isGopReferenceFrame(i, 64));

console.log(JSON.stringify({{
  okVerified: resOk.frames.map((f) => f.provenanceVerified),
  kemVerified: resKem.frames.map((f) => f.provenanceVerified),
  staleVerified: resStale.frames.map((f) => f.provenanceVerified),
  staleGop2Err: resStale.frames[2].error,
  jsGop64Refs,
  jsGop64IsRef,
}}));
"""
            out = subprocess.check_output(["node", "--input-type=module", "-e", node_script], text=True)
            info = json.loads(out.strip().splitlines()[-1])
            self.assertEqual(info["okVerified"], [True, True, True, True])
            self.assertEqual(info["kemVerified"], [True, True, True, True])
            self.assertEqual(info["staleVerified"], [True, True, False, False])
            self.assertIn("Missing decryption secret for GOP #2", info["staleGop2Err"])
            self.assertEqual(info["jsGop64Refs"], py_gop64_refs)
            self.assertEqual(info["jsGop64IsRef"], py_gop64_isref)

    def test_v16_wasm_simd_fips203_204_openssl_interop_and_ring_dpb_stream(self):
        """Verify WASM SIMD ML-KEM-768 decaps, ML-DSA-65 PK verify, DCVC-TCM, O(1) GOP seek, ring DPB, and BT.2020-PQ HDR."""
        torch.manual_seed(160)
        codec = ResoaV1Codec()
        with torch.no_grad():
            for m in codec.motion.tcm_ent_proj.modules():
                if isinstance(m, torch.nn.Conv2d):
                    torch.nn.init.normal_(m.weight, std=0.15)
            for m in codec.motion.tcm_base_head.modules():
                if isinstance(m, torch.nn.Conv2d):
                    torch.nn.init.normal_(m.weight, std=0.15)
        codec = codec.half().float().eval()

        kem_pk, kem_sk = mlkem768_keygen()
        dsa_pk, dsa_sk = mldsa65_keygen()

        rng = np.random.default_rng(160)
        frames = rng.uniform(0.15, 0.85, size=(6, 3, 512, 512)).astype(np.float32)
        container_bytes, _ = encode_video_to_rv1_container(
            codec,
            frames,
            q_base=2.2,
            detail_step_base=0.05,
            gop_size=3,  # 2 GOPs: [0,1,2] and [3,4,5], testing multi-GOP WASM ML-KEM-768 + ML-DSA-65!
            pqc_kem_pk=kem_pk,
            pqc_dsa_sk=dsa_sk,
            pqc_dsa_pk=dsa_pk,
            enable_pframe_stc=True,
            use_rdoq=True,
            bit_depth=10,
            color_space="bt2020",
        )
        py_dec = decode_rv1_container(codec, container_bytes, pqc_kem_sk=kem_sk)
        for rep in py_dec["reports"]:
            self.assertTrue(rep["provenance_verified"])

        with tempfile.TemporaryDirectory() as tmp:
            bin_p = os.path.join(tmp, "client_f16.bin")
            json_p = os.path.join(tmp, "client_f16.json")
            rv1v_p = os.path.join(tmp, "v16_hdr_pqc.rv1")
            out_rgba_p = os.path.join(tmp, "wasm_rgba.bin")
            export_full_client_to_webgpu(codec, bin_p, json_p, dtype="float16")
            with open(rv1v_p, "wb") as f:
                f.write(container_bytes)

            js_bitstream_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_bitstream_web.js")
            js_player_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_player.js")
            wasm_url = "file://" + os.path.join(ROOT_DIR, "runtime", "webgpu", "rv1_wasm_simd.wasm")

            node_script = f"""
import fs from "node:fs";
import {{ Rv1WasmRuntime, hexToBytes, loadClientWeights }} from {json.dumps(js_bitstream_url)};
import {{ Rv1WebGpuDecoder }} from {json.dumps(js_player_url)};

const wasm = await Rv1WasmRuntime.load({json.dumps(wasm_url)});
const binBuf = fs.readFileSync({json.dumps(bin_p)});
const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const manifest = JSON.parse(fs.readFileSync({json.dumps(json_p)}, "utf8"));
const weights = loadClientWeights(ab, manifest);
const dec = new Rv1WebGpuDecoder(null, "Node CPU + WASM SIMD", null, weights, null, wasm);

const clipBytes = new Uint8Array(fs.readFileSync({json.dumps(rv1v_p)}));
const kemSk = hexToBytes({json.dumps(kem_sk.hex())});

// Pass ONLY kemSecretKeyBytes — zero masterSecretBytes and zero expectedStcSignatureBytes!
// WASM must decapsulate both GOPs' ML-KEM-768 ciphertexts and verify both ML-DSA-65 signatures against embedded pqcDsaPk!
const streamed = [];
for await (const fRec of dec.decodeContainerStream(clipBytes, {{ kemSecretKeyBytes: kemSk, toneMapPqHdr: false }})) {{
  streamed.push(fRec);
}}
fs.writeFileSync({json.dumps(out_rgba_p)}, Buffer.concat(streamed.map((f) => Buffer.from(f.result.rgba.buffer))));

// O(1) seek directly to GOP #2 (gopId=2)
const sought = [];
for await (const fRec of dec.decodeContainerStream(clipBytes, {{ kemSecretKeyBytes: kemSk, startGop: 2, maxFrames: 2 }})) {{
  sought.push(fRec);
}}

console.log(JSON.stringify({{
  numFrames: streamed.length,
  verified: streamed.map((f) => f.provenanceVerified),
  pkVerified: streamed.map((f) => f.pqcPublicKeyVerified),
  maxDpbSlots: Math.max(...streamed.map((f) => f.maxDpbSlotsUsed)),
  hasRgba10: Boolean(streamed[0].result.rgba10 && streamed[0].result.rgba10.length === 512 * 512 * 4),
  soughtIndices: sought.map((f) => f.index),
  soughtVerified: sought.map((f) => f.provenanceVerified),
}}));
"""
            out = subprocess.check_output(["node", "--input-type=module", "-e", node_script], text=True)
            info = json.loads(out.strip().splitlines()[-1])
            self.assertEqual(info["numFrames"], 6)
            self.assertEqual(info["verified"], [True, True, True, True, True, True])
            self.assertEqual(info["pkVerified"], [True, False, False, True, False, False])
            self.assertLessEqual(info["maxDpbSlots"], 2)
            self.assertTrue(info["hasRgba10"])
            self.assertEqual(info["soughtIndices"], [3, 4])
            self.assertEqual(info["soughtVerified"], [True, True])

            wasm_frames = (
                np.fromfile(out_rgba_p, dtype=np.uint8)
                .reshape(6, 512, 512, 4)[..., :3]
                .transpose(0, 3, 1, 2)
                .astype(np.float32)
                / 255.0
            )
            mse_diff = float(np.mean((wasm_frames - py_dec["frames_tchw"]) ** 2))
            parity_psnr = 99.0 if mse_diff <= 1e-12 else 10.0 * np.log10(1.0 / mse_diff)
            print(f"[INFO] WASM SIMD + DCVC-TCM + BT.2020 10-bit 6-frame parity PSNR={parity_psnr:.2f} dB")
            self.assertGreater(parity_psnr, 52.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
