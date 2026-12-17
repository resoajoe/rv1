"""Generate v1.6 publication figures strictly from measured empirical results.json."""

from __future__ import annotations

import json
import os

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
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 220,
    })


def main():
    set_pub_style()
    data = json.load(open(RES_PATH))
    os.makedirs(FIG_DIR, exist_ok=True)

    # --- Figure 1: Wide-Overlap Real Camera Video R-D Curves (4 Clips x 32-Frame GOP) ---
    rd = data["exp1_rd_comparison"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for label, key, marker, color in [
        ("Resoa-V1 v1.7 (Orin-30fps Slim H/4 + TCM + PQC + STC)", "rv1", "o", "#0066CC"),
        ("SVT-AV1 v4.3.0 (preset 6, 10-bit)", "svt_av1", "s", "#D95F02"),
        ("x265 / HEVC (medium, 10-bit)", "x265", "^", "#1B9E77"),
        ("VP9 (libvpx-vp9, cpu-used 4)", "vp9", "D", "#7570B3"),
        ("x264 / H.264 (medium)", "x264", "v", "#E7298A"),
    ]:
        if key not in rd:
            continue
        pts = sorted(rd[key], key=lambda p: p["bpp"])
        bpps = [p["bpp"] for p in pts]
        ax1.plot(bpps, [p["psnr_db"] for p in pts], marker=marker, linewidth=2.0, markersize=5.5, label=label, color=color)
        ax2.plot(bpps, [p["ms_ssim"] for p in pts], marker=marker, linewidth=2.0, markersize=5.5, label=label, color=color)

    eq_psnr = rd.get("equal_quality_rv1_vs_av1_psnr", {})
    if eq_psnr.get("overlap_valid"):
        ax1.axhspan(
            eq_psnr["overlap_min"],
            eq_psnr["overlap_max"],
            color="#0066CC",
            alpha=0.07,
            label=f"Equal-Quality Overlap ({eq_psnr['overlap_span']:.2f} dB)",
        )

    ax1.set_xscale("log")
    ax1.set_title("Held-Out Xiph Video (4 Clips x 32f): RGB-PSNR")
    ax1.set_xlabel("Actual Bitrate (bits per pixel, log scale)")
    ax1.set_ylabel("RGB-PSNR (dB)")

    ax2.set_xscale("log")
    ax2.set_title("Held-Out Xiph Video (4 Clips x 32f): MS-SSIM")
    ax2.set_xlabel("Actual Bitrate (bits per pixel, log scale)")
    ax2.set_ylabel("MS-SSIM")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_rd_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: EMPIRICAL Peak GPU VRAM + TRUE Native 3840x2160 4K .rv1 Decode Breakdown ---
    exp2 = data["exp2_empirical_vram_and_latency"]
    vrows = exp2["empirical_vram_fp16"]
    erows = exp2["end_to_end_real_decode"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    vlabels = [r["resolution"] for r in vrows]
    vx = np.arange(len(vlabels))
    w = 0.35
    rv1_mb = [r["rv1_empirical_mps_peak_mb"] for r in vrows]
    pix_mb = [r["pixel_nn_empirical_mps_peak_mb"] if isinstance(r["pixel_nn_empirical_mps_peak_mb"], (int, float)) else 0.0 for r in vrows]

    b1 = ax1.bar(vx - w / 2, pix_mb, w, label="Actual Pixel-Space NN (Measured)", color="#C44E52")
    b2 = ax1.bar(vx + w / 2, rv1_mb, w, label="RV1 Wavelet Decoder (Measured)", color="#0066CC")
    ax1.set_yscale("log")
    ax1.set_xticks(vx)
    ax1.set_xticklabels(vlabels)
    ax1.set_ylabel("Measured Peak FP16 GPU Allocation (MB, log)")
    ax1.set_title("Empirical Peak GPU Memory (Apple M3 Max)")
    ax1.legend(loc="upper left", fontsize=8)
    for rect, val, r in zip(b2, rv1_mb, vrows):
        tag = f"{val:.0f} MB\n({r['empirical_vram_ratio']}x)" if r["empirical_vram_ratio"] else f"{val:.0f} MB"
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.15, tag, ha="center", va="bottom", fontsize=7.5)

    elabels = []
    totals = []
    base_and_overlap = []
    idwt_parts = []
    fps_tags = []
    for r in erows:
        res_tag = "Native 4K" if r["width"] == 3840 else r["resolution"]
        for ftype, tkey in [("I-frame\n(KEM+DSA)", "iframe_decode_ms"), ("P-frame\n(TCM+STC)", "pframe_decode_ms")]:
            td = r[tkey]
            tot = td["total_end_to_end_ms"]
            idwt = td["inverse_dwt_and_color_ms"]
            elabels.append(f"{res_tag}\n{ftype}")
            totals.append(tot)
            idwt_parts.append(idwt)
            base_and_overlap.append(max(tot - idwt, 0.0))
            fps_tags.append(f"{tot:.1f} ms\n({1000.0 / max(tot, 1e-3):.1f} fps)")

    ex = np.arange(len(elabels))
    ax2.bar(ex, base_and_overlap, 0.52, label="Base rANS + TCM + Synth\n(overlapped w/ Detail rANS & STC)", color="#0066CC")
    ax2.bar(ex, idwt_parts, 0.52, bottom=base_and_overlap, label="8-Thread C++ 2-Level iDWT + Color", color="#55A868")
    ax2.axhline(33.33, color="#C44E52", linestyle="--", linewidth=1.4, label="30 fps kill-line budget (33.3 ms)")
    for xi, tot, tag in zip(ex, totals, fps_tags):
        ax2.text(
            xi,
            tot + 0.7,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0),
        )
    ax2.set_ylim(0, max(max(totals) * 1.34, 42.0))
    ax2.set_xticks(ex)
    ax2.set_xticklabels(elabels, fontsize=8)
    ax2.set_ylabel("Full End-to-End .rv1 Decode Latency (ms/frame)")
    ax2.set_title("Native 1080p & Native 4K UHD End-to-End Decode")
    ax2.legend(loc="upper left", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_vram_latency.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Real 1080p Camera Video Wet-Paper Viterbi STC vs Naive LSB ---
    stc = data["exp5_stc_ablation_real_1080p"]["sweep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    payload_kb = [r["payload_bytes"] / 1024.0 for r in stc]
    ax1.plot(payload_kb, [r["stc_delta_psnr_db"] for r in stc], "o-", linewidth=2.2, color="#0066CC", label="RV1 Wet-Paper Viterbi STC (h=7)")
    ax1.plot(payload_kb, [r["lsb_delta_psnr_db"] for r in stc], "s--", linewidth=2.0, color="#C44E52", label="Naive LSB Replacement")
    ax1.axvline(3309 / 1024.0, color="#1B9E77", linestyle=":", linewidth=1.4, label="Full ML-DSA-65 Sig (3,309 B)")
    ax1.set_title("Real 1080p Camera Frames: Steganographic ΔPSNR")
    ax1.set_xlabel("Embedded Payload per Frame (KiB)")
    ax1.set_ylabel("PSNR Degradation ΔPSNR (dB, lower is better)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(payload_kb, [r["stc_efficiency_bits_per_flip"] for r in stc], "o-", linewidth=2.2, color="#0066CC", label="RV1 Wet-Paper Viterbi STC (h=7)")
    ax2.plot(payload_kb, [r["lsb_efficiency_bits_per_flip"] for r in stc], "s--", linewidth=2.0, color="#C44E52", label="Naive LSB Replacement")
    ax2.axvline(3309 / 1024.0, color="#1B9E77", linestyle=":", linewidth=1.4, label="Full ML-DSA-65 Sig (3,309 B)")
    ax2.set_title("Embedding Efficiency (Bits per Coeff Flip)")
    ax2.set_xlabel("Embedded Payload per Frame (KiB)")
    ax2.set_ylabel("Efficiency (bits / flip, higher is better)")
    ax2.legend(loc="center right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_stc_ablation.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: Visual Format-Compliant Pure SHAKE-256 Encryption on Real Camera Frame ---
    p_orig = os.path.join(FIG_DIR, "sample_orig.png")
    p_auth = os.path.join(FIG_DIR, "sample_rv1_auth.png")
    p_wrong = os.path.join(FIG_DIR, "sample_rv1_wrong_key.png")
    if os.path.exists(p_orig) and os.path.exists(p_auth) and os.path.exists(p_wrong):
        sec = data["exp4_security_audit"]
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        for ax, pth, ttl in [
            (axes[0], p_orig, "Real Xiph Camera Frame"),
            (axes[1], p_auth, "RV1 v1.6 Authorized Decode\n(ML-KEM-768 + SHAKE-256 + ML-DSA-65 Verified)"),
            (axes[2], p_wrong, f"RV1 Wrong-Key Decode (0 Errors)\nPSNR={sec['wrong_key_psnr_db']} dB, MS-SSIM={sec['wrong_key_ms_ssim']}"),
        ]:
            ax.imshow(Image.open(pth))
            ax.set_title(ttl, fontsize=9.5)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig5_pqc_visual.png"), bbox_inches="tight")
        plt.close(fig)

    print(f"[RV1 v1.6 Figures] Generated empirical figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
