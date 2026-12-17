#!/usr/bin/env python3
"""Fine-grained profile of the native 3840x2160 P-frame decode path (CPU rANS vs GPU context/synthesis vs transfers).

Usage: python3 scripts/profile_decode_4k.py [--cudnn-benchmark] [--runs 10]
Wraps the hot functions with synchronized timers, so per-stage numbers are slower than the pipelined total;
the unsynchronized total is reported separately.
"""
import argparse, collections, glob, os, sys, time
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python")); sys.path.insert(0, os.path.join(ROOT, "paper", "benchmarks"))
import rv1_bitstream as B
from run_all import load_unified_codec, load_video_clip

ap = argparse.ArgumentParser()
ap.add_argument("--cudnn-benchmark", action="store_true")
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--no-wrap", action="store_true", help="only report the unsynchronized total")
a = ap.parse_args()
torch.backends.cudnn.benchmark = a.cudnn_benchmark
dev = torch.device("cuda")
codec, _ = load_unified_codec(os.path.join(ROOT, "checkpoints"), dev, dtype=torch.float16)
q, d = 2.0, 0.080
codec.default_q_level = q
clip = load_video_clip(sorted(glob.glob(os.path.join(ROOT, "data/test_video_4k/*.mkv")))[0], 2, require_exact_native_hw=(2160, 3840))
f0, f1 = (torch.from_numpy(np.clip(clip[i], 0, 1)).unsqueeze(0) for i in (0, 1))
import rv1_native as N; kpk, ksk = N.mlkem768_keygen(); dpk, dsk = N.mldsa65_keygen()
nal_i, y0, ti = B.encode_frame_to_nal(codec, f0, gop_id=1, frame_idx=0, detail_step=d, include_detail=True, pqc_kem_pk=kpk, pqc_dsa_sk=dsk, q_level=q, use_rdoq=True)
q1, d1 = B.get_gop_frame_qp(q, d, 1, gop_size=32)
nal_p, _, _ = B.encode_frame_to_nal(codec, f1, gop_id=1, frame_idx=1, ref_idx=0, y_ref_hat=y0, f_ref_hat=ti["f_hat"], q_detail_ref=ti["q_detail_hat"], ycbcr_ref_hat=ti["ycbcr_hat"], detail_step=d1, include_detail=True, session_master_secret=ti["master_secret"], gop_anchor_digest=ti["provenance_digest"], ref_frame_digest=ti["provenance_digest"], enable_pframe_stc=True, q_level=q1, use_rdoq=True)

def dec_i():
    return B.decode_nal_to_frame(codec, nal_i, pqc_kem_sk=ksk, pqc_dsa_pk=dpk, need_ycbcr_ref=True, need_half_rgb=False)
def dec_p(di):
    return B.decode_nal_to_frame(codec, nal_p, y_ref_hat=di["y_hat"], f_ref_hat=di["f_hat"], q_detail_ref=di["q_detail_hat"], ycbcr_ref_hat=di["ycbcr_hat"], session_master_secret=di["master_secret"], gop_anchor_digest=di["provenance_digest"], ref_frame_digest=di["provenance_digest"], need_ll1_ref=B.is_gop_reference_frame(1, gop_size=32), need_half_rgb=False)

for _ in range(4): di = dec_i(); dec_p(di)
tot = collections.defaultdict(list)
for _ in range(a.runs):
    di = dec_i(); dp = dec_p(di)
    for k, v in dp["timings_ms"].items(): tot[k].append(v)
print("== unsynchronized pipeline (as benchmarked) ==")
for k, v in tot.items(): print(f"  {k:28s} {np.median(v):7.2f} ms")
if a.no_wrap: sys.exit()

acc = collections.defaultdict(float)
def wrap(obj, name, label, gpu):
    fn = getattr(obj, name)
    def w(*x, **k):
        if gpu: torch.cuda.synchronize()
        t = time.perf_counter(); r = fn(*x, **k)
        if gpu: torch.cuda.synchronize()
        acc[label] += (time.perf_counter() - t) * 1e3; return r
    setattr(obj, name, w)
for n in ("rans_decode_checkerboard_idx_mt", "rans_decode_gaussian_idx_mt", "decrypt_hyperprior_symbols", "inv_dwt_2level_v13_mt"):
    wrap(B, n, "cpu:" + n, False)
for o, n in ((codec.hyper, "decode"), (codec.context, "predict_wf1_idx"), (codec.context, "predict_wf2_idx"), (codec.context, "predict_wf3_idx"), (codec.context, "fuse_prior"), (codec.motion, "decode_stage1"), (codec.motion, "decode_flow_and_alpha"), (codec.motion, "apply_tcm_context"), (codec.motion, "warp_and_dwt_base"), (codec.decoder, "forward_with_tcm"), (codec.decoder, "forward"), (codec.detail_predictor, "forward")):
    wrap(o, n, "gpu:" + type(o).__name__ + "." + n, True)
di = dec_i(); acc.clear(); T = []
for _ in range(a.runs):
    di = dec_i(); snap = dict(acc); t = time.perf_counter(); dp = dec_p(di); T.append((time.perf_counter() - t) * 1e3)
    pacc = {k: acc[k] - snap.get(k, 0) for k in acc}; 
    for k, v in pacc.items(): tot["W:" + k].append(v)
print(f"== synchronized per-stage (P-frame), wrapped total {np.median(T):.2f} ms ==")
s = 0
for k in sorted(k for k in tot if k.startswith("W:")):
    m = float(np.median(tot[k])); s += m; print(f"  {k[2:]:52s} {m:7.2f} ms")
print(f"  {'(sum of wrapped stages)':52s} {s:7.2f} ms")
