"""
Resoa-V1 (RV1) v1.4 Unified Variable-Rate & SC-ChARM Multi-Hop Closed-GOP Trainer.

Key v1.4 Training Upgrades:
  1. Single Unified Variable-Rate Model: Trains ONE shared 96-channel SC-ChARM + 2-scale LL1 motion
     backbone across all 4 continuous rate anchors q_level in {0.0, 1.0, 2.0, 3.0} simultaneously,
     followed by a frozen-backbone gain-bank calibration pass so a single 143.6 KB FP16 WebGPU
     decoder serves the entire continuous bitrate curve.
  2. Multi-Scale Spatial (1080p + 576p) & Hierarchical Temporal Stride (dt in {1, 2, 3}) Sampling.
  3. Biorthogonal Full-Res RGB + Perceptual Spatial-Gradient Edge Sharpness + Cascaded 5-Frame Unroll.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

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


def _compute_clip_rd_loss(
    model: ResoaV1Codec, clips: torch.Tensor, lmbda: float, q_level: float, device: torch.device
):
    _, T, _, _, _ = clips.shape
    total_loss = torch.zeros((), device=device)
    total_bpp = 0.0
    bpp_i_val = 0.0
    bpp_p_sum = 0.0
    total_mse_full = 0.0
    total_mse_ll1 = 0.0
    ll1_ref_hat = None

    for t in range(T):
        x_t = clips[:, t]
        out = model.forward_frame(x_t, ll1_ref_hat=ll1_ref_hat, detail_step=None, q_level=q_level)

        mse_full_rgb = F.mse_loss(out["rgb_hat"], x_t)
        mse_ll1_rgb = F.mse_loss(out["ll1_rgb_hat"], out["ll1_rgb_gt"])
        mse_sub = F.mse_loss(out["b_hat"], out["b_gt"])
        edge_l1 = _gradient_edge_loss(out["rgb_hat"], x_t)
        flow = out["flow"]
        flow_tv = torch.mean(torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])) + torch.mean(
            torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
        )
        warp_term = (
            0.18 * F.mse_loss(out["ll1_warped"], out["ll1_gt"].detach())
            if t > 0
            else torch.zeros((), device=device)
        )

        step_loss = (
            out["bpp"]
            + lmbda * (255.0 ** 2) * (0.76 * mse_full_rgb + 0.24 * mse_ll1_rgb + 0.06 * mse_sub + warp_term)
            + math.sqrt(lmbda) * 0.35 * edge_l1
            + 0.0025 * flow_tv
        )
        total_loss = total_loss + step_loss
        b_item = float(out["bpp"].item())
        total_bpp += b_item
        if t == 0:
            bpp_i_val = b_item
        else:
            bpp_p_sum += b_item
        total_mse_full += float(mse_full_rgb.item())
        total_mse_ll1 += float(mse_ll1_rgb.item())
        ll1_ref_hat = out["ll1_hat"] if (t + 1) % 4 != 0 else out["ll1_hat"].detach()

    return (
        total_loss / T,
        total_bpp / T,
        bpp_i_val,
        bpp_p_sum / max(T - 1, 1),
        total_mse_full / T,
        total_mse_ll1 / T,
    )


@torch.no_grad()
def evaluate_operating_point(
    model: ResoaV1Codec, loader: DataLoader, pt: Dict[str, float], device: torch.device, max_batches: int = 12
) -> Dict[str, float]:
    model.eval()
    sum_loss = sum_bpp = sum_bi = sum_bp = sum_pf = sum_pl = 0.0
    n = 0
    for clips in loader:
        if n >= max_batches:
            break
        clips = clips.to(device)
        loss, bpp, bi, bp, mf, ml = _compute_clip_rd_loss(
            model, clips, pt["lambda"], pt["q_level"], device
        )
        sum_loss += float(loss.item())
        sum_bpp += bpp
        sum_bi += bi
        sum_bp += bp
        sum_pf += 10.0 * math.log10(1.0 / max(mf, 1e-10))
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
        "final_ll1_psnr_db": sum_pl / d,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Unified Variable-Rate Resoa-V1 (RV1) v1.4 Codec")
    parser.add_argument("--video-dir", type=str, default=None, help="Folder of real training videos")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--webgpu-dir", type=str, default="runtime/webgpu/weights")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs-warmup", type=int, default=24)
    parser.add_argument("--epochs-joint", type=int, default=72)
    parser.add_argument("--epochs-gain-cal", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-clips", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = select_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"[RV1 v1.4 Unified Trainer] Device={device}, patch={args.patch_size}, samples/ep={args.num_clips}, batch={args.batch_size}",
        flush=True,
    )

    if args.video_dir:
        dataset = ExternalVideoDataset(
            args.video_dir, clip_len=5, patch_size=args.patch_size, samples_per_epoch=args.num_clips
        )
    else:
        dataset = NaturalSpectrumVideoDataset(
            num_clips=args.num_clips, clip_len=5, patch_size=args.patch_size
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    torch.manual_seed(42)
    model = ResoaV1Codec().to(device)
    t_global = time.perf_counter()

    # Phase 1: High-rate representation & 2-scale optical-flow warmup (prevents channel collapse)
    if args.epochs_warmup > 0:
        print(f"  [Phase 1: Warmup | q=3.0, lambda=0.1000] {args.epochs_warmup} epochs...", flush=True)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(args.epochs_warmup * len(loader), 1), eta_min=args.lr * 0.3
        )
        for ep in range(args.epochs_warmup):
            eb = epi = epp = epf = 0.0
            st = 0
            for clips in loader:
                clips = clips.to(device)
                opt.zero_grad(set_to_none=True)
                loss, bpp, bi, bp, mf, _ = _compute_clip_rd_loss(model, clips, 0.1000, 3.0, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                sched.step()
                eb += bpp; epi += bi; epp += bp
                epf += 10.0 * math.log10(1.0 / max(mf, 1e-10))
                st += 1
            if (ep + 1) % max(1, args.epochs_warmup // 4) == 0 or ep == args.epochs_warmup - 1:
                print(
                    f"    [warmup] ep {ep+1:02d}/{args.epochs_warmup} base_bpp={eb/st:.4f} "
                    f"(I={epi/st:.4f}, P={epp/st:.4f}) FullBase_PSNR={epf/st:.2f} dB",
                    flush=True,
                )

    # Phase 2: Joint Variable-Rate Multi-Point Training (1 shared backbone across all 4 rate anchors!)
    print(f"  [Phase 2: Unified Variable-Rate Joint Training] {args.epochs_joint} epochs across q in [0..3]...", flush=True)
    model.train()
    opt_j = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.6, weight_decay=1e-5)
    sched_j = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_j, T_max=max(args.epochs_joint * len(loader), 1), eta_min=args.lr * 0.04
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
            loss, bpp, _, _, mf, _ = _compute_clip_rd_loss(model, clips, pt["lambda"], pt["q_level"], device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt_j.step()
            sched_j.step()
            pt_bpp[q_idx] += bpp
            pt_psnr[q_idx] += 10.0 * math.log10(1.0 / max(mf, 1e-10))
            pt_cnt[q_idx] += 1
        if (ep + 1) % max(1, args.epochs_joint // 6) == 0 or ep == args.epochs_joint - 1:
            msg_parts = [
                f"q{i}:{pt_bpp[i]/max(pt_cnt[i],1):.3f}bpp/{pt_psnr[i]/max(pt_cnt[i],1):.2f}dB"
                for i in range(4)
            ]
            print(f"    [joint] ep {ep+1:02d}/{args.epochs_joint} | " + " | ".join(msg_parts), flush=True)

    # Phase 3: Gain-Bank Calibration (freezes shared conv backbone; polishes only the 4x96 rate gain banks!)
    if args.epochs_gain_cal > 0:
        print(f"  [Phase 3: Gain-Bank Calibration] {args.epochs_gain_cal} epochs (shared backbone frozen)...", flush=True)
        gain_params = [model.log_gain_enc, model.log_gain_dec, model.log_gain_v_enc, model.log_gain_v_dec]
        gain_ids = {id(p) for p in gain_params}
        for p in model.parameters():
            p.requires_grad_(id(p) in gain_ids)
        model.train()
        opt_g = torch.optim.Adam(gain_params, lr=args.lr * 0.25)
        for ep in range(args.epochs_gain_cal):
            for b_idx, clips in enumerate(loader):
                clips = clips.to(device)
                pt = DEFAULT_RD_SCHEDULE[(ep + b_idx) % 4]
                opt_g.zero_grad(set_to_none=True)
                loss, _, _, _, _, _ = _compute_clip_rd_loss(model, clips, pt["lambda"], pt["q_level"], device)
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
            f"FullBase_PSNR={metrics['final_full_base_psnr_db']:.2f} dB LL1_PSNR={metrics['final_ll1_psnr_db']:.2f} dB",
            flush=True,
        )
        ckpt_path = os.path.join(args.out_dir, f"rv1_{pt['name']}.pt")
        torch.save(
            {
                "model": cpu_state,
                "q_level": pt["q_level"],
                "lambda": pt["lambda"],
                "detail_step": pt["detail_step"],
                "unified_v14": True,
                "metrics": metrics,
            },
            ckpt_path,
        )

    unified_path = os.path.join(args.out_dir, "rv1_v14_unified.pt")
    torch.save(
        {
            "model": cpu_state,
            "schedule": DEFAULT_RD_SCHEDULE,
            "unified_v14": True,
            "total_train_seconds": round(total_train_sec, 2),
        },
        unified_path,
    )
    with open(os.path.join(args.out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Export FP16 WebGPU synthesis decoder & full browser client weights automatically!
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
    print(
        f"[RV1 v1.4 Unified Trainer] Finished in {total_train_sec:.1f}s -> {unified_path}\n"
        f"  WebGPU Synthesis Decoder: {dec_m['totalParameters']:,} params ({dec_m['totalBytes']:,} B)\n"
        f"  WebGPU Full Client Stack: {cli_m['totalParameters']:,} params ({cli_m['totalBytes']:,} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
