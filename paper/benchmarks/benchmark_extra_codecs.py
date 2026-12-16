"""Benchmark libx264 (H.264/AVC) and libvpx-vp9 (VP9) on the exact same 4 held-out Xiph test clips
x 32-frame GOPs as Experiment 1 in run_all.py, and merge BD-Rate + Equal-Quality BPP ratios into results.json."""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_all import (
    compute_bd_rate,
    compute_equal_quality_comparison,
    compute_ffmpeg_vmaf,
    compute_ms_ssim,
    compute_psnr,
    load_video_clip,
    read_ffmpeg_decoded_rgb,
    write_raw_rgb_video,
)


def main():
    res_path = os.path.join(ROOT_DIR, "paper", "benchmarks", "results.json")
    data = json.load(open(res_path))
    test_dir = os.path.join(ROOT_DIR, "data", "test_video")
    H, W, T = 576, 1024, 32
    clips = [
        (os.path.splitext(os.path.basename(p))[0], load_video_clip(p, T, target_hw=(H, W)))
        for p in sorted(glob.glob(os.path.join(test_dir, "*.mkv")))
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_paths = {}
        for cname, clip in clips:
            rp = os.path.join(tmpdir, f"{cname}_ref.rgb")
            write_raw_rgb_video(clip, rp)
            ref_paths[cname] = rp

        # 1. libx264 (H.264 / AVC medium, keyint=32)
        h264_points = []
        for crf in [40, 35, 30, 26, 22]:
            bpps, psnrs, ssims, vmafs = [], [], [], []
            for cname, clip in clips:
                out = os.path.join(tmpdir, f"h264_{crf}_{cname}.mkv")
                subprocess.check_call([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", ref_paths[cname],
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-g", "32", "-pix_fmt", "yuv420p",
                    out,
                ])
                rec = read_ffmpeg_decoded_rgb(out, W, H, T)
                bpps.append((os.path.getsize(out) * 8.0) / (T * H * W))
                psnrs.append(float(np.mean([compute_psnr(clip[t], rec[t]) for t in range(T)])))
                ssims.append(float(np.mean([compute_ms_ssim(clip[t], rec[t]) for t in range(T)])))
                dp = os.path.join(tmpdir, f"h264_{crf}_{cname}.rgb")
                write_raw_rgb_video(rec, dp)
                vmafs.append(compute_ffmpeg_vmaf(ref_paths[cname], dp, W, H))
            pt = {
                "crf": crf,
                "bpp": round(float(np.mean(bpps)), 5),
                "psnr_db": round(float(np.mean(psnrs)), 2),
                "ms_ssim": round(float(np.mean(ssims)), 4),
                "vmaf": round(float(np.nanmean(vmafs)), 1),
            }
            h264_points.append(pt)
            print(f"  [x264 crf={crf:2d}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f}dB MS-SSIM={pt['ms_ssim']:.4f} VMAF={pt['vmaf']:.1f}")

        # 2. libvpx-vp9 (VP9 cpu-used=4, keyint=32, CRF 57..23 for wide overlap)
        vp9_points = []
        for crf in [57, 50, 43, 36, 29, 23]:
            bpps, psnrs, ssims, vmafs = [], [], [], []
            for cname, clip in clips:
                out = os.path.join(tmpdir, f"vp9_{crf}_{cname}.mkv")
                subprocess.check_call([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", ref_paths[cname],
                    "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf), "-cpu-used", "4", "-g", "32", "-pix_fmt", "yuv420p",
                    out,
                ])
                rec = read_ffmpeg_decoded_rgb(out, W, H, T)
                bpps.append((os.path.getsize(out) * 8.0) / (T * H * W))
                psnrs.append(float(np.mean([compute_psnr(clip[t], rec[t]) for t in range(T)])))
                ssims.append(float(np.mean([compute_ms_ssim(clip[t], rec[t]) for t in range(T)])))
                dp = os.path.join(tmpdir, f"vp9_{crf}_{cname}.rgb")
                write_raw_rgb_video(rec, dp)
                vmafs.append(compute_ffmpeg_vmaf(ref_paths[cname], dp, W, H))
            pt = {
                "crf": crf,
                "bpp": round(float(np.mean(bpps)), 5),
                "psnr_db": round(float(np.mean(psnrs)), 2),
                "ms_ssim": round(float(np.mean(ssims)), 4),
                "vmaf": round(float(np.nanmean(vmafs)), 1),
            }
            vp9_points.append(pt)
            print(f"  [VP9  crf={crf:2d}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f}dB MS-SSIM={pt['ms_ssim']:.4f} VMAF={pt['vmaf']:.1f}")

    rd = data["exp1_rd_comparison"]
    av1 = rd["svt_av1"]
    rv1 = rd["rv1"]
    rd["x264"] = h264_points
    rd["vp9"] = vp9_points
    rd["bd_rate_x264_vs_av1_psnr_pct"] = round(
        compute_bd_rate([p["bpp"] for p in av1], [p["psnr_db"] for p in av1], [p["bpp"] for p in h264_points], [p["psnr_db"] for p in h264_points]), 2
    )
    rd["bd_rate_vp9_vs_av1_psnr_pct"] = round(
        compute_bd_rate([p["bpp"] for p in av1], [p["psnr_db"] for p in av1], [p["bpp"] for p in vp9_points], [p["psnr_db"] for p in vp9_points]), 2
    )
    rd["equal_quality_rv1_vs_x264_psnr"] = compute_equal_quality_comparison(
        [p["bpp"] for p in h264_points], [p["psnr_db"] for p in h264_points],
        [p["bpp"] for p in rv1], [p["psnr_db"] for p in rv1],
        metric_name="RGB-PSNR (dB) vs x264",
    )
    rd["equal_quality_rv1_vs_vp9_psnr"] = compute_equal_quality_comparison(
        [p["bpp"] for p in vp9_points], [p["psnr_db"] for p in vp9_points],
        [p["bpp"] for p in rv1], [p["psnr_db"] for p in rv1],
        metric_name="RGB-PSNR (dB) vs VP9",
    )
    with open(res_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Extra Codecs] Merged x264 & VP9 (4 clips x 32 frames) into {res_path}")


if __name__ == "__main__":
    main()
