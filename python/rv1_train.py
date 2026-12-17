"""
Resoa-V1 (RV1) v1.5 Unified Variable-Rate, Cross-Band Detail Prior & Multi-Hop Closed-GOP Trainer.

Key v1.5 Training Upgrades:
  1. Single Unified Variable-Rate Model across 64 continuous quality levels (`q in [0.0, 3.0]`),
     jointly optimizing the 96-ch SC-ChARM base codec, 2-scale LL1 motion + H/4 wavelet warp deblur
     refiner (`warp_refine`), and 1,428-param `CrossBandDetailPredictor` (`b_hat -> LH1_Y, HL1_Y, HH1_Y`).
  2. Expanded 12-Sequence 1080p Real Camera Corpus (`aspen`, `blue_sky`, `controlled_burn`, `crowd_run`,
     `ducks_take_off`, `old_town_cross`, `park_joy`, `rush_hour`, `station2`, `sunflower`,
     `touchdown_pass`, `tractor` — strictly disjoint from held-out `in_to_tree` & `pedestrian_area`).
  3. Exact Function-Preserving Warm-Start from `v1.4` + 6-Frame Hierarchical Multi-Stride Unroll (`dt in {1,2,4}`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_webgpu import export_decoder_to_webgpu, export_full_client_to_webgpu
from rv1_core import ResoaV1Codec
from rv1_dataset import ExternalVideoDataset, NaturalSpectrumVideoDataset

DEFAULT_RD_SCHEDULE = [
    {"name": "q0_low", "q_level": 0.0, "lambda": 0.0020, "detail_step": 0.175},
    {"name": "q1_medlow", "q_level": 1.0, "lambda": 0.0072, "detail_step": 0.118},
    {"name": "q2_medhigh", "q_level": 2.0, "lambda": 0.0280, "detail_step": 0.078},
    {"name": "q3_high", "q_level": 3.0, "lambda": 0.1350, "detail_step": 0.052},
]


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _gradient_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


def _warm_start_from_checkpoint(model: ResoaV1Codec, ckpt_path: str) -> int:
    """
    Function-preserving warm-start from either a v1.4 or v1.5 checkpoint:
    copies all matching tensors and slices the first 56 PixelShuffle channels (`flow + alpha`)
    of `motion.ms_stage2.3` when upgrading a v1.4 checkpoint to v1.5's 104-channel head.
    """
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = raw["model"] if "model" in raw else raw
    dst = model.state_dict()
    loaded = 0
    for k, v_dst in dst.items():
        if k not in src:
            continue
        v_src = src[k]
        if v_src.shape == v_dst.shape:
            v_dst.copy_(v_src)
            loaded += 1
        elif k == "motion.ms_stage2.3.weight" and v_src.shape[0] == 56 and v_dst.shape[0] == 104:
            v_dst[:56].copy_(v_src)
            loaded += 1
        elif k == "motion.ms_stage2.3.bias" and v_src.shape[0] == 56 and v_dst.shape[0] == 104:
            v_dst[:56].copy_(v_src)
            loaded += 1
    model.load_state_dict(dst)
    return loaded


def _compute_clip_rd_loss(
    model: ResoaV1Codec, clips: torch.Tensor, lmbda: float, q_level: float, device: torch.device
):
    _, T, _, _, _ = clips.shape
    total_loss = torch.zeros((), device=device)
    total_bpp = 0.0
    bpp_i_val = 0.0
    bpp_p_sum = 0.0
    total_mse_full = 0.0
    total_mse_sfu = 0.0
    total_mse_ll1 = 0.0
    ll1_ref_hat = None
    f_ref_hat = None

    for t in range(T):
        x_t = clips[:, t]
        # Hierarchical GOP training: anchor t=0 uses slightly higher q, non-reference odd frames use lower q
        if t == 0:
            q_t = min(3.0, q_level + 0.18)
        elif t % 2 == 1 and t == T - 1:
            q_t = max(0.0, q_level - 0.30)
        else:
            q_t = q_level

        out = model.forward_frame(x_t, ll1_ref_hat=ll1_ref_hat, f_ref_hat=f_ref_hat, detail_step=None, q_level=q_t)

        mse_full_rgb = F.mse_loss(out["rgb_hat"], x_t)
        mse_sfu_rgb = F.mse_loss(out["rgb_sfu_hat"], x_t)
        mse_detail_prior = F.mse_loss(out["d_base_pred"], out["d_gt_luma"].detach())
        mse_ll1_rgb = F.mse_loss(out["ll1_rgb_hat"], out["ll1_rgb_gt"])
        mse_sub = F.mse_loss(out["b_hat"], out["b_gt"])
        edge_l1 = _gradient_edge_loss(out["rgb_sfu_hat"], x_t)

        flow = out["flow"]
        flow_tv = torch.mean(torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])) + torch.mean(
            torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
        )
        warp_term = (
            0.22 * F.mse_loss(out["ll1_warped"], out["ll1_gt"].detach())
            if t > 0
            else torch.zeros((), device=device)
        )

        step_loss = (
            out["bpp"]
            + lmbda
            * (255.0 ** 2)
            * (
                0.58 * mse_full_rgb
                + 0.24 * mse_sfu_rgb
                + 0.18 * mse_ll1_rgb
                + 0.16 * mse_detail_prior
                + 0.05 * mse_sub
                + warp_term
            )
            + math.sqrt(lmbda) * 0.38 * edge_l1
            + 0.0022 * flow_tv
        )
        total_loss = total_loss + step_loss
        b_item = float(out["bpp"].item())
        total_bpp += b_item
        if t == 0:
            bpp_i_val = b_item
        else:
            bpp_p_sum += b_item
        total_mse_full += float(mse_full_rgb.item())
        total_mse_sfu += float(mse_sfu_rgb.item())
        total_mse_ll1 += float(mse_ll1_rgb.item())
        keep_grad = (t + 1) % 3 != 0
        ll1_ref_hat = out["ll1_hat"] if keep_grad else out["ll1_hat"].detach()
        f_ref_hat = out["f_hat"] if keep_grad else out["f_hat"].detach()

    return (
        total_loss / T,
        total_bpp / T,
        bpp_i_val,
        bpp_p_sum / max(T - 1, 1),
        total_mse_full / T,
        total_mse_sfu / T,
        total_mse_ll1 / T,
    )


@torch.no_grad()
def evaluate_operating_point(
    model: ResoaV1Codec, loader: DataLoader, pt: Dict[str, float], device: torch.device, max_batches: int = 16
) -> Dict[str, float]:
    model.eval()
    sum_loss = sum_bpp = sum_bi = sum_bp = sum_pf = sum_psfu = sum_pl = 0.0
    n = 0
    for clips in loader:
        if n >= max_batches:
            break
        clips = clips.to(device)
        loss, bpp, bi, bp, mf, msfu, ml = _compute_clip_rd_loss(
            model, clips, pt["lambda"], pt["q_level"], device
        )
        sum_loss += float(loss.item())
        sum_bpp += bpp
        sum_bi += bi
        sum_bp += bp
        sum_pf += 10.0 * math.log10(1.0 / max(mf, 1e-10))
        sum_psfu += 10.0 * math.log10(1.0 / max(msfu, 1e-10))
        sum_pl += 10.0 * math.log10(1.0 / max(ml, 1e-10))
        n += 1
    d = max(n, 1)
    return {
        "name": pt["name"],
        "q_level": pt["q_level"],
        "lambda": pt["lambda"],
        "detail_step": pt["detail_step"],
        "final_loss": sum_loss / d,
        "final_base_bpp": sum_bpp / d,
        "final_i_base_bpp": sum_bi / d,
        "final_p_base_bpp": sum_bp / d,
        "final_full_base_psnr_db": sum_pf / d,
        "final_sfu_prior_psnr_db": sum_psfu / d,
        "final_ll1_psnr_db": sum_pl / d,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Unified Variable-Rate Resoa-V1 (RV1) v1.5 Codec")
    parser.add_argument("--video-dir", type=str, default=None, help="Folder of real training videos")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--webgpu-dir", type=str, default="runtime/webgpu/weights")
    parser.add_argument("--resume", type=str, default=None, help="Optional v1.4/v1.5 checkpoint to warm-start from")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs-warmup", type=int, default=10)
    parser.add_argument("--epochs-joint", type=int, default=44)
    parser.add_argument("--epochs-gain-cal", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--clip-len", type=int, default=6)
    parser.add_argument("--num-clips", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = select_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"[RV1 v1.5 Unified Trainer] Device={device}, patch={args.patch_size}, clip_len={args.clip_len}, "
        f"samples/ep={args.num_clips}, batch={args.batch_size}",
        flush=True,
    )

    if args.video_dir:
        dataset = ExternalVideoDataset(
            args.video_dir, clip_len=args.clip_len, patch_size=args.patch_size, samples_per_epoch=args.num_clips
        )
        print(f"  Loaded {len(dataset.files)} real video files ({len(dataset.videos)} multi-scale cached tensors).", flush=True)
    else:
        dataset = NaturalSpectrumVideoDataset(
            num_clips=args.num_clips, clip_len=args.clip_len, patch_size=args.patch_size
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    torch.manual_seed(42)
    model = ResoaV1Codec()
    warm_started = False
    resume_path: Optional[str] = args.resume
    if resume_path is None:
        for cand_name in ("rv1_v15_unified.pt", "rv1_v14_unified.pt"):
            cand = os.path.join(args.out_dir, cand_name)
            if os.path.exists(cand):
                resume_path = cand
                break
    if resume_path and os.path.exists(resume_path):
        n_loaded = _warm_start_from_checkpoint(model, resume_path)
        warm_started = n_loaded > 20
        print(f"  Warm-started {n_loaded}/{len(model.state_dict())} tensors from {resume_path}", flush=True)

    model = model.to(device)
    t_global = time.perf_counter()

    # Phase 1: High-rate representation, warp_refine & CrossBandDetailPredictor warmup
    if args.epochs_warmup > 0:
        lr_w = args.lr * (0.45 if warm_started else 1.0)
        print(f"  [Phase 1: High-Rate & Detail-Prior Warmup | q=3.0] {args.epochs_warmup} epochs (lr={lr_w:.2e})...", flush=True)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(args.epochs_warmup * len(loader), 1), eta_min=lr_w * 0.35
        )
        for ep in range(args.epochs_warmup):
            eb = epi = epp = epf = epsfu = 0.0
            st = 0
            for clips in loader:
                clips = clips.to(device)
                opt.zero_grad(set_to_none=True)
                loss, bpp, bi, bp, mf, msfu, _ = _compute_clip_rd_loss(model, clips, 0.1150, 3.0, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                sched.step()
                eb += bpp; epi += bi; epp += bp
                epf += 10.0 * math.log10(1.0 / max(mf, 1e-10))
                epsfu += 10.0 * math.log10(1.0 / max(msfu, 1e-10))
                st += 1
            if (ep + 1) % max(1, args.epochs_warmup // 4) == 0 or ep == args.epochs_warmup - 1:
                print(
                    f"    [warmup] ep {ep+1:02d}/{args.epochs_warmup} base_bpp={eb/st:.4f} "
                    f"(I={epi/st:.4f}, P={epp/st:.4f}) Base_PSNR={epf/st:.2f}dB SFUPrior_PSNR={epsfu/st:.2f}dB",
                    flush=True,
                )

    # Phase 2: Joint Variable-Rate Multi-Point Training across all 12 real camera clips
    lr_j = args.lr * (0.35 if warm_started else 0.6)
    print(f"  [Phase 2: Unified Variable-Rate Joint Training] {args.epochs_joint} epochs across q in [0..3] (lr={lr_j:.2e})...", flush=True)
    model.train()
    opt_j = torch.optim.AdamW(model.parameters(), lr=lr_j, weight_decay=1e-5)
    sched_j = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_j, T_max=max(args.epochs_joint * len(loader), 1), eta_min=args.lr * 0.03
    )
    for ep in range(args.epochs_joint):
        pt_bpp = [0.0, 0.0, 0.0, 0.0]
        pt_psnr = [0.0, 0.0, 0.0, 0.0]
        pt_cnt = [0, 0, 0, 0]
        for b_idx, clips in enumerate(loader):
            clips = clips.to(device)
            q_idx = (ep + b_idx) % 4
            pt = DEFAULT_RD_SCHEDULE[q_idx]
            opt_j.zero_grad(set_to_none=True)
            loss, bpp, _, _, mf, _, _ = _compute_clip_rd_loss(model, clips, pt["lambda"], pt["q_level"], device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt_j.step()
            sched_j.step()
            pt_bpp[q_idx] += bpp
            pt_psnr[q_idx] += 10.0 * math.log10(1.0 / max(mf, 1e-10))
            pt_cnt[q_idx] += 1
        if (ep + 1) % max(1, args.epochs_joint // 8) == 0 or ep == args.epochs_joint - 1:
            msg_parts = [
                f"q{i}:{pt_bpp[i]/max(pt_cnt[i],1):.3f}bpp/{pt_psnr[i]/max(pt_cnt[i],1):.2f}dB"
                for i in range(4)
            ]
            print(f"    [joint] ep {ep+1:02d}/{args.epochs_joint} | " + " | ".join(msg_parts), flush=True)

    # Save Phase-2 snapshot before frozen-backbone calibration
    torch.save(
        {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "unified_v17": True, "unified_v16": True},
        os.path.join(args.out_dir, "rv1_v17_unified.pt"),
    )

    # Phase 3: Gain-Bank + Detail-Prior + TCM Fine Calibration
    if args.epochs_gain_cal > 0:
        print(f"  [Phase 3: Gain-Bank, Detail-Prior & TCM Calibration] {args.epochs_gain_cal} epochs...", flush=True)
        cal_params = [
            model.log_gain_enc,
            model.log_gain_dec,
            model.log_gain_v_enc,
            model.log_gain_v_dec,
            *list(model.detail_predictor.parameters()),
            *list(model.motion.tcm_ent_proj.parameters()),
            *list(model.motion.tcm_base_head.parameters()),
        ]
        cal_ids = {id(p) for p in cal_params}
        for p in model.parameters():
            p.requires_grad_(id(p) in cal_ids)
        model.train()
        opt_g = torch.optim.Adam(cal_params, lr=args.lr * 0.20)
        for ep in range(args.epochs_gain_cal):
            for b_idx, clips in enumerate(loader):
                clips = clips.to(device)
                pt = DEFAULT_RD_SCHEDULE[(ep + b_idx) % 4]
                opt_g.zero_grad(set_to_none=True)
                loss, _, _, _, _, _, _ = _compute_clip_rd_loss(model, clips, pt["lambda"], pt["q_level"], device)
                loss.backward()
                opt_g.step()
        for p in model.parameters():
            p.requires_grad_(True)

    total_train_sec = time.perf_counter() - t_global
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # Evaluate & save 1 unified checkpoint + 4 operating-point aliases sharing the EXACT unified weights!
    summary: List[Dict[str, float]] = []
    for pt in DEFAULT_RD_SCHEDULE:
        metrics = evaluate_operating_point(model, loader, pt, device)
        metrics["train_seconds"] = round(total_train_sec / 4.0, 2)
        summary.append(metrics)
        print(
            f"  [Final Unified Eval | {pt['name']} q={pt['q_level']:.1f}] base_bpp={metrics['final_base_bpp']:.4f} "
            f"(I={metrics['final_i_base_bpp']:.4f}, P={metrics['final_p_base_bpp']:.4f}) "
            f"FullBase_PSNR={metrics['final_full_base_psnr_db']:.2f}dB "
            f"SFUPrior_PSNR={metrics['final_sfu_prior_psnr_db']:.2f}dB LL1_PSNR={metrics['final_ll1_psnr_db']:.2f}dB",
            flush=True,
        )
        ckpt_path = os.path.join(args.out_dir, f"rv1_{pt['name']}.pt")
        torch.save(
            {
                "model": cpu_state,
                "q_level": pt["q_level"],
                "lambda": pt["lambda"],
                "detail_step": pt["detail_step"],
                "unified_v15": True,
                "metrics": metrics,
            },
            ckpt_path,
        )

    unified_v17_path = os.path.join(args.out_dir, "rv1_v17_unified.pt")
    unified_v16_path = os.path.join(args.out_dir, "rv1_v16_unified.pt")
    unified_v15_path = os.path.join(args.out_dir, "rv1_v15_unified.pt")
    unified_compat_path = os.path.join(args.out_dir, "rv1_v14_unified.pt")
    payload = {
        "model": cpu_state,
        "schedule": DEFAULT_RD_SCHEDULE,
        "unified_v17": True,
        "unified_v16": True,
        "unified_v15": True,
        "total_train_seconds": round(total_train_sec, 2),
    }
    torch.save(payload, unified_v17_path)
    torch.save(payload, unified_v16_path)
    torch.save(payload, unified_v15_path)
    torch.save(payload, unified_compat_path)

    with open(os.path.join(args.out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    model_cpu = ResoaV1Codec()
    model_cpu.load_state_dict(cpu_state)
    dec_m = export_decoder_to_webgpu(
        model_cpu.decoder,
        os.path.join(args.webgpu_dir, "rv1_decoder_float16.bin"),
        os.path.join(args.webgpu_dir, "rv1_decoder_float16.json"),
        dtype="float16",
    )
    cli_m = export_full_client_to_webgpu(
        model_cpu,
        os.path.join(args.webgpu_dir, "rv1_client_float16.bin"),
        os.path.join(args.webgpu_dir, "rv1_client_float16.json"),
        dtype="float16",
    )
    det_params = sum(p.numel() for p in model_cpu.detail_predictor.parameters())
    tcm_params = sum(p.numel() for p in model_cpu.motion.tcm_ent_proj.parameters()) + sum(
        p.numel() for p in model_cpu.motion.tcm_base_head.parameters()
    )
    print(
        f"[RV1 v1.6 Unified Trainer] Finished in {total_train_sec:.1f}s -> {unified_v16_path}\n"
        f"  WebGPU Base Synthesis Decoder : {dec_m['totalParameters']:,} params ({dec_m['totalBytes']:,} B)\n"
        f"  Cross-Band Detail Prior Head  : {det_params:,} params ({det_params * 2:,} B FP16)\n"
        f"  DCVC-TCM Wavelet Memory Heads : {tcm_params:,} params ({tcm_params * 2:,} B FP16)\n"
        f"  WebGPU Full Client Stack      : {cli_m['totalParameters']:,} params ({cli_m['totalBytes']:,} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
