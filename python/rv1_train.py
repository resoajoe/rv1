"""
Resoa-V1 (RV1) v1.3 High-to-Low Annealed Multi-Hop Closed-GOP Trainer across 4 R-D Operating Points.

Key v1.3 Training Improvements:
  1. High-to-Low Rate Annealing (q3_high -> q2_medhigh -> q1_medlow -> q0_low): prevents variational
     channel collapse on the 64-channel H/16 latent bottleneck and wakes up coarse-to-fine motion flow.
  2. Full-Resolution Biorthogonal RGB + Half-Res SFU RGB Distortion: backpropagates through both levels
     of LeGall 5/3 inverse lifting DWT (`rgb_hat` with detached GT Level-1 detail) alongside `LL1` RGB.
  3. Direct Self-Supervised Motion Warp Supervision (`ll1_warped` vs `ll1_gt`) on P-frames (t >= 1).
  4. Larger 384x384 spatial patches (24x24 H/16 latent) capturing real camera pan & foreground motion.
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
from rv1_core import ResoaV1Codec
from rv1_dataset import ExternalVideoDataset, NaturalSpectrumVideoDataset

# Canonical 4-point RV1 v1.3 R-D schedule:
# Stage 1 runs a 32-epoch high-rate representation warmup (lambda=0.080) so the H/16 latent & optical flow
# converge fully; Stage 2 sweeps q0_low -> q3_high monotonically (20 epochs each).
DEFAULT_RD_SCHEDULE = [
    {"name": "q0_low", "lambda": 0.0022, "detail_step": 0.190},
    {"name": "q1_medlow", "lambda": 0.0075, "detail_step": 0.125},
    {"name": "q2_medhigh", "lambda": 0.0280, "detail_step": 0.080},
    {"name": "q3_high", "lambda": 0.1200, "detail_step": 0.050},
]


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_point(
    model: ResoaV1Codec,
    loader: DataLoader,
    lmbda: float,
    epochs: int,
    lr: float,
    device: torch.device,
    name: str,
) -> Dict[str, float]:
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs * len(loader), 1), eta_min=lr * 0.1
    )

    t_start = time.perf_counter()
    last_metrics: Dict[str, float] = {}

    for epoch in range(epochs):
        ep_loss = 0.0
        ep_bpp = 0.0
        ep_bpp_i = 0.0
        ep_bpp_p = 0.0
        ep_psnr_full = 0.0
        ep_psnr_ll1 = 0.0
        steps = 0

        for clips in loader:
            # clips: [B, T=5, 3, H, W]
            clips = clips.to(device)
            _, T, _, _, _ = clips.shape

            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            total_bpp = 0.0
            bpp_i_val = 0.0
            bpp_p_sum = 0.0
            total_mse_full = 0.0
            total_mse_ll1 = 0.0
            ll1_ref_hat = None

            for t in range(T):
                x_t = clips[:, t]
                out = model.forward_frame(x_t, ll1_ref_hat=ll1_ref_hat, detail_step=None)

                mse_full_rgb = F.mse_loss(out["rgb_hat"], x_t)
                mse_ll1_rgb = F.mse_loss(out["ll1_rgb_hat"], out["ll1_rgb_gt"])
                mse_sub = F.mse_loss(out["b_hat"], out["b_gt"])
                flow = out["flow"]
                flow_tv = torch.mean(torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])) + torch.mean(
                    torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
                )
                warp_term = (
                    0.20 * F.mse_loss(out["ll1_warped"], out["ll1_gt"].detach())
                    if t > 0
                    else torch.zeros((), device=device)
                )

                step_loss = (
                    out["bpp"]
                    + lmbda * (255.0 ** 2) * (0.75 * mse_full_rgb + 0.25 * mse_ll1_rgb + 0.08 * mse_sub + warp_term)
                    + 0.003 * flow_tv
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

                # Unroll up to 4 hops so synthesis & motion learn multi-hop drift suppression
                ll1_ref_hat = out["ll1_hat"] if (t + 1) % 4 != 0 else out["ll1_hat"].detach()

            loss = total_loss / T
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            ep_bpp += total_bpp / T
            ep_bpp_i += bpp_i_val
            ep_bpp_p += bpp_p_sum / max(T - 1, 1)
            ep_psnr_full += 10.0 * math.log10(1.0 / max(total_mse_full / T, 1e-10))
            ep_psnr_ll1 += 10.0 * math.log10(1.0 / max(total_mse_ll1 / T, 1e-10))
            steps += 1

        avg_loss = ep_loss / max(steps, 1)
        avg_bpp = ep_bpp / max(steps, 1)
        avg_bpp_i = ep_bpp_i / max(steps, 1)
        avg_bpp_p = ep_bpp_p / max(steps, 1)
        avg_psnr_full = ep_psnr_full / max(steps, 1)
        avg_psnr_ll1 = ep_psnr_ll1 / max(steps, 1)
        if (epoch + 1) % max(1, epochs // 4) == 0 or epoch == epochs - 1:
            print(
                f"  [{name} | lambda={lmbda:.4f}] epoch {epoch+1:02d}/{epochs} "
                f"loss={avg_loss:.4f} base_bpp={avg_bpp:.4f} (I={avg_bpp_i:.4f}, P={avg_bpp_p:.4f}) "
                f"FullBase_PSNR={avg_psnr_full:.2f} dB LL1_PSNR={avg_psnr_ll1:.2f} dB",
                flush=True,
            )
        last_metrics = {
            "name": name,
            "lambda": lmbda,
            "final_loss": avg_loss,
            "final_base_bpp": avg_bpp,
            "final_i_base_bpp": avg_bpp_i,
            "final_p_base_bpp": avg_bpp_p,
            "final_full_base_psnr_db": avg_psnr_full,
            "final_ll1_psnr_db": avg_psnr_ll1,
            "train_seconds": time.perf_counter() - t_start,
        }

    return last_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Resoa-V1 (RV1) v1.3 4-point R-D checkpoints")
    parser.add_argument("--video-dir", type=str, default=None, help="Optional folder of real training videos")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs-init", type=int, default=32, help="Warmup epochs at lambda=0.080 before sweep")
    parser.add_argument("--epochs-finetune", type=int, default=20, help="Epochs per R-D operating point")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-clips", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = select_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"[RV1 v1.3 Trainer] Device={device}, patch={args.patch_size}, clips={args.num_clips}, batch={args.batch_size}",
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
    model = ResoaV1Codec()
    summary: List[Dict[str, float]] = []

    # Stage 1: High-rate representation & optical-flow warmup (prevents channel collapse across all 4 points)
    if args.epochs_init > 0:
        print(f"  [warmup | lambda=0.0800] running {args.epochs_init} warmup epochs...", flush=True)
        train_one_point(model, loader, 0.0800, epochs=args.epochs_init, lr=args.lr, device=device, name="warmup")

    # Stage 2: Monotonic 4-point R-D sweep (q0_low -> q3_high) from fully converged base representation
    for pt in DEFAULT_RD_SCHEDULE:
        metrics = train_one_point(
            model, loader, pt["lambda"], epochs=args.epochs_finetune, lr=args.lr * 0.4, device=device, name=pt["name"]
        )
        metrics["detail_step"] = pt["detail_step"]
        ckpt_path = os.path.join(args.out_dir, f"rv1_{pt['name']}.pt")
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "lambda": pt["lambda"],
                "detail_step": pt["detail_step"],
                "metrics": metrics,
            },
            ckpt_path,
        )
        print(f"  -> Saved checkpoint: {ckpt_path}", flush=True)
        summary.append(metrics)

    # Save summary in canonical ascending rate order (q0_low -> q3_high)
    summary.sort(key=lambda m: m["lambda"])
    with open(os.path.join(args.out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[RV1 v1.3 Trainer] All 4 R-D checkpoints trained and saved.", flush=True)


if __name__ == "__main__":
    main()
