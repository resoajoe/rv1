"""Generate publication-quality vector/PNG figures strictly from measured results.json."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rv1_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_PATH = os.path.join(ROOT_DIR, "paper", "benchmarks", "results.json")
FIG_DIR = os.path.join(ROOT_DIR, "paper", "figures")


def set_pub_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 220,
    })


def main():
    set_pub_style()
    data = json.load(open(RES_PATH))
    os.makedirs(FIG_DIR, exist_ok=True)

    # --- Figure 1: Rate-Distortion Curves (PSNR & MS-SSIM vs BPP) ---
    rd = data["exp1_rd_comparison"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    for label, key, marker, color in [
        ("Resoa-V1 (RV1, Real .rv1 + PQC + STC)", "rv1", "o", "#0066CC"),
        ("SVT-AV1 (preset 6, 10-bit)", "svt_av1", "s", "#D95F02"),
        ("x265 / HEVC (medium, 10-bit)", "x265", "^", "#1B9E77"),
    ]:
        pts = sorted(rd[key], key=lambda p: p["bpp"])
        bpps = [p["bpp"] for p in pts]
        psnrs = [p["psnr_db"] for p in pts]
        ssims = [p["ms_ssim"] for p in pts]
        ax1.plot(bpps, psnrs, marker=marker, linewidth=2.2, markersize=6, label=label, color=color)
        ax2.plot(bpps, ssims, marker=marker, linewidth=2.2, markersize=6, label=label, color=color)

    ax1.set_xscale("log")
    ax1.set_title("Rate-Distortion: RGB-PSNR (Measured Bitstreams)")
    ax1.set_xlabel("Actual Bitrate (bits per pixel, log scale)")
    ax1.set_ylabel("RGB-PSNR (dB)")
    ax1.legend(loc="center right")

    ax2.set_xscale("log")
    ax2.set_title("Rate-Distortion: MS-SSIM (Measured Bitstreams)")
    ax2.set_xlabel("Actual Bitrate (bits per pixel, log scale)")
    ax2.set_ylabel("MS-SSIM")
    ax2.legend(loc="center right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_rd_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: 8K/4K Activation VRAM Reduction & M3 Max Decode Latency ---
    sc = data["exp2_silicon_scaling"]["scaling"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    labels = [r["resolution"] for r in sc]
    x = np.arange(len(labels))
    w = 0.35
    rv1_mb = [r["rv1_activation_mb_fp16"] for r in sc]
    pix_mb = [r["pixel_neural_activation_mb_fp16"] for r in sc]

    b1 = ax1.bar(x - w / 2, pix_mb, w, label="Pixel-Space Neural Decoder", color="#C44E52")
    b2 = ax1.bar(x + w / 2, rv1_mb, w, label="RV1 Wavelet-Conditioned (16x Lower)", color="#0066CC")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Peak FP16 Activation Memory (MB, log)")
    ax1.set_title("Decoder Activation Memory Scaling (1080p → 8K)")
    ax1.legend(loc="upper left")
    for rect, val in zip(b2, rv1_mb):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.15, f"{val:.1f} MB", ha="center", va="bottom", fontsize=8)

    synth = [r["synth_ms"] for r in sc]
    idwt = [r["idwt_ms"] for r in sc]
    ax2.bar(x, synth, 0.45, label="Neural Synthesis (123.7k params)", color="#0066CC")
    ax2.bar(x, idwt, 0.45, bottom=synth, label="2-Level Inverse Lifting DWT", color="#55A868")
    ax2.axhline(16.67, color="#D95F02", linestyle="--", linewidth=1.3, label="60 fps budget (16.7 ms)")
    ax2.axhline(33.33, color="#8172B2", linestyle=":", linewidth=1.3, label="30 fps budget (33.3 ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Measured GPU Decode Latency (ms/frame)")
    ax2.set_title("Apple M3 Max MPS GPU Decode Breakdown")
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_vram_latency.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Wet-Paper Viterbi STC vs Naive LSB at 4K UHD ---
    stc = data["exp5_stc_ablation_4k"]["sweep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    payload_kb = [r["payload_bytes"] / 1024.0 for r in stc]
    stc_dp = [r["stc_delta_psnr_db"] for r in stc]
    lsb_dp = [r["lsb_delta_psnr_db"] for r in stc]
    stc_eff = [r["stc_efficiency_bits_per_flip"] for r in stc]
    lsb_eff = [r["lsb_efficiency_bits_per_flip"] for r in stc]

    ax1.plot(payload_kb, stc_dp, "o-", linewidth=2.2, color="#0066CC", label="RV1 Wet-Paper Viterbi STC (h=7)")
    ax1.plot(payload_kb, lsb_dp, "s--", linewidth=2.0, color="#C44E52", label="Naive LSB Replacement")
    ax1.axvline(3309 / 1024.0, color="#1B9E77", linestyle=":", linewidth=1.4, label="Full ML-DSA-65 Sig (3,309 B)")
    ax1.set_title("4K UHD Steganographic Distortion (ΔPSNR)")
    ax1.set_xlabel("Embedded Payload per 4K Frame (KiB)")
    ax1.set_ylabel("PSNR Degradation ΔPSNR (dB, lower is better)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(payload_kb, stc_eff, "o-", linewidth=2.2, color="#0066CC", label="RV1 Wet-Paper Viterbi STC (h=7)")
    ax2.plot(payload_kb, lsb_eff, "s--", linewidth=2.0, color="#C44E52", label="Naive LSB Replacement")
    ax2.axvline(3309 / 1024.0, color="#1B9E77", linestyle=":", linewidth=1.4, label="Full ML-DSA-65 Sig (3,309 B)")
    ax2.set_title("Embedding Efficiency (Bits Embedded per Coeff Flip)")
    ax2.set_xlabel("Embedded Payload per 4K Frame (KiB)")
    ax2.set_ylabel("Efficiency (bits / flip, higher is better)")
    ax2.legend(loc="center right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_stc_ablation.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: 500-Frame Long-Horizon Temporal Drift Stress Test ---
    dr = data["exp6_temporal_drift_500f"]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    frames = np.arange(dr["num_frames"])
    ax.plot(frames, dr["curve_rv1_gop32"], linewidth=1.8, color="#0066CC", label="RV1 Closed-GOP Hierarchical Pyramid (GOP=32, hops ≤ 4)")
    ax.plot(frames, dr["curve_unanchored"], linewidth=1.6, color="#C44E52", alpha=0.88, label="Unanchored Infinite P-Frame Warping Chain")
    ax.set_title("500-Frame Long-Horizon Temporal Stability Stress Test")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Reconstructed RGB-PSNR (dB)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_temporal_drift.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: Visual Format-Compliant Encryption Comparison (3-panel) ---
    p_orig = os.path.join(FIG_DIR, "sample_orig.png")
    p_auth = os.path.join(FIG_DIR, "sample_rv1_auth.png")
    p_wrong = os.path.join(FIG_DIR, "sample_rv1_wrong_key.png")
    if os.path.exists(p_orig) and os.path.exists(p_auth) and os.path.exists(p_wrong):
        sec = data["exp4_security_audit"]
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        for ax, pth, ttl in [
            (axes[0], p_orig, "Original Reference Frame"),
            (axes[1], p_auth, f"RV1 Authorized Decode\n(ML-KEM-768 + ML-DSA-65 Verified)"),
            (axes[2], p_wrong, f"RV1 Wrong-Key Decode (0 Errors)\nPSNR={sec['wrong_key_psnr_db']} dB, MS-SSIM={sec['wrong_key_ms_ssim']}"),
        ]:
            ax.imshow(Image.open(pth))
            ax.set_title(ttl, fontsize=9.5)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig5_pqc_visual.png"), bbox_inches="tight")
        plt.close(fig)

    print(f"[RV1 Figures] Generated publication figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
