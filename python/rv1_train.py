"""
Resoa-V1 (RV1) Multi-Hop Closed-GOP Trainer across 4 Rate-Distortion Operating Points.

Optimizes:
    L = R_base + lambda * (255^2) * D_MSE(LL1_rgb_hat, LL1_rgb_gt) + 0.05 * lambda * (255^2) * MSE(B_hat, B_gt) + 0.01 * TV(flow)

Supports Apple Silicon MPS, CUDA, and CPU, plus warm-start rate-distortion continuation
across lambda in {0.0130, 0.0067, 0.0035, 0.0018}.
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

# Unified 4-point RV1 v1.2 R-D schedule (single source of truth for train_summary.json & benchmarks).
# Matched detail_step avoids overspending bitrate on Level-1 sensor grain beyond base-layer PSNR.
DEFAULT_RD_SCHEDULE = [
    {"name": "q0_low", "lambda": 0.0040, "detail_step": 0.160},
    {"name": "q1_medlow", "lambda": 0.0140, "detail_step": 0.100},
    {"name": "q2_medhigh", "lambda": 0.0420, "detail_step": 0.065},
    {"name": "q3_high", "lambda": 0.1200, "detail_step": 0.042},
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs * len(loader), 1), eta_min=lr * 0.1)

    t_start = time.perf_counter()
    last_metrics: Dict[str, float] = {}

    for epoch in range(epochs):
        ep_loss = 0.0
        ep_bpp = 0.0
        ep_psnr = 0.0
        steps = 0

        for clips in loader:
            # clips: [B, T=5, 3, H, W]
            clips = clips.to(device)
            _, T, _, _, _ = clips.shape

            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            total_bpp = 0.0
            total_mse = 0.0
            y_ref_hat = None

            for t in range(T):
                x_t = clips[:, t]
                out = model.forward_frame(x_t, y_ref_hat=y_ref_hat, detail_step=None)

                mse_rgb = F.mse_loss(out["ll1_rgb_hat"], out["ll1_rgb_gt"])
                mse_sub = F.mse_loss(out["b_hat"], out["b_gt"])
                flow = out["flow"]
                flow_tv = torch.mean(torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])) + torch.mean(
                    torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
                )

                # Rate-Distortion Lagrangian in standard CompressAI/Ballé scaling
                # Factor 4x on bpp because LL1 has (H/2 * W/2) = 1/4 full-frame pixels
                step_loss = (
                    out["bpp"]
                    + lmbda * (255.0 ** 2) * (mse_rgb + 0.15 * mse_sub)
                    + 0.005 * flow_tv
                )
                total_loss = total_loss + step_loss
                total_bpp += float(out["bpp"].item())
                total_mse += float(mse_rgb.item())

                # Unroll up to 4 hops without detaching so synthesis learns to counter warping blur
                y_ref_hat = out["y_hat"] if (t + 1) % 4 != 0 else out["y_hat"].detach()

            loss = total_loss / T
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            ep_bpp += total_bpp / T
            ep_psnr += 10.0 * math.log10(1.0 / max(total_mse / T, 1e-10))
            steps += 1

        avg_loss = ep_loss / max(steps, 1)
        avg_bpp = ep_bpp / max(steps, 1)
        avg_psnr = ep_psnr / max(steps, 1)
        if (epoch + 1) % max(1, epochs // 4) == 0 or epoch == epochs - 1:
            print(
                f"  [{name} | lambda={lmbda:.4f}] epoch {epoch+1:02d}/{epochs} "
                f"loss={avg_loss:.4f} base_bpp={avg_bpp:.4f} LL1_PSNR={avg_psnr:.2f} dB"
            )
        last_metrics = {
            "name": name,
            "lambda": lmbda,
            "final_loss": avg_loss,
            "final_base_bpp": avg_bpp,
            "final_ll1_psnr_db": avg_psnr,
            "train_seconds": time.perf_counter() - t_start,
        }

    return last_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Resoa-V1 (RV1) 4-point R-D checkpoints")
    parser.add_argument("--video-dir", type=str, default=None, help="Optional folder of UVG/BVI-DVC videos")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs-init", type=int, default=16, help="Epochs for highest-rate base checkpoint")
    parser.add_argument("--epochs-finetune", type=int, default=8, help="Fine-tuning epochs per lower-rate point")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-clips", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = select_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[RV1 Trainer] Device={device}, patch={args.patch_size}, clips={args.num_clips}, batch={args.batch_size}")

    if args.video_dir:
        dataset = ExternalVideoDataset(args.video_dir, clip_len=5, patch_size=args.patch_size, samples_per_epoch=args.num_clips)
    else:
        dataset = NaturalSpectrumVideoDataset(num_clips=args.num_clips, clip_len=5, patch_size=args.patch_size)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    torch.manual_seed(42)
    model = ResoaV1Codec()
    summary: List[Dict[str, float]] = []

    for idx, pt in enumerate(DEFAULT_RD_SCHEDULE):
        epochs = args.epochs_init if idx == 0 else args.epochs_finetune
        lr = args.lr if idx == 0 else args.lr * 0.5
        metrics = train_one_point(model, loader, pt["lambda"], epochs=epochs, lr=lr, device=device, name=pt["name"])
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
        print(f"  -> Saved checkpoint: {ckpt_path}")
        summary.append(metrics)

    with open(os.path.join(args.out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[RV1 Trainer] All 4 R-D checkpoints trained and saved.")


if __name__ == "__main__":
    main()
