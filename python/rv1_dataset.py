"""
Deterministic Natural-Spectrum Video Sequence Generator & Video Folder Loader for RV1.

Provides:
  1. NaturalSpectrumVideoDataset: generates multi-scale 1/f^alpha textured scenes with
     smooth gradients (for Wet-Paper STC wet-region validation), crisp architectural edges,
     high-frequency micro-textures, sub-pixel camera pan/zoom, and moving textured occluders
     (testing latent optical flow + disocclusion confidence gating).
  2. ExternalVideoDataset: loads real .mp4/.mkv/.y4m sequences (e.g., UVG 4K, BVI-DVC)
     via OpenCV when `--video-dir` is supplied.
"""

from __future__ import annotations

import glob
import math
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _pink_noise_field(h: int, w: int, rng: np.random.Generator, alpha: float = 1.6) -> np.ndarray:
    """Generate natural-image 1/f^alpha spectral texture in [0, 1]."""
    white = rng.standard_normal((h, w)).astype(np.float32)
    fft = np.fft.rfft2(white)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    radius[0, 0] = 1.0
    shaped = fft / (radius ** alpha)
    shaped[0, 0] = 0.0
    img = np.fft.irfft2(shaped, s=(h, w)).astype(np.float32)
    lo, hi = np.percentile(img, 2), np.percentile(img, 98)
    return np.clip((img - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def generate_natural_clip(
    num_frames: int,
    height: int,
    width: int,
    seed: int = 0,
    scene_type: str = "mixed",
) -> np.ndarray:
    """
    Generate a rich, deterministic [T, 3, H, W] float32 RGB video clip in [0, 1].
    Combines:
      - Smooth sky/studio gradient background (tests smooth-region quantization & STC wet mask)
      - 1/f^1.6 photographic-spectrum foliage/cloud terrain (tests mid/high frequency DWT)
      - Sharp geometric architectural blocks & thin lines (tests ringing / high-freq LH1/HL1)
      - Moving textured foreground objects with camera pan (tests inter-frame latent flow & disocclusion)
    """
    rng = np.random.default_rng(seed)
    # Overscan canvas for smooth sub-pixel camera pan
    pad_x = max(64, width // 8)
    pad_y = max(64, height // 8)
    ch, cw = height + 2 * pad_y, width + 2 * pad_x

    # 1. Smooth gradient base (top = sky-like, bottom = warm terrain)
    yy = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]
    c_top = rng.uniform(0.15, 0.85, size=3).astype(np.float32)
    c_bot = rng.uniform(0.15, 0.85, size=3).astype(np.float32)
    canvas = (1.0 - yy[:, :, None]) * c_top[None, None, :] + yy[:, :, None] * c_bot[None, None, :]

    # 2. Multi-scale 1/f^alpha photographic texture blend in lower/textured regions
    tex_r = _pink_noise_field(ch, cw, rng, alpha=1.55)
    tex_g = 0.7 * tex_r + 0.3 * _pink_noise_field(ch, cw, rng, alpha=1.55)
    tex_b = 0.5 * tex_r + 0.5 * _pink_noise_field(ch, cw, rng, alpha=1.65)
    tex_rgb = np.stack([tex_r, tex_g, tex_b], axis=-1)

    if scene_type == "smooth_sky":
        blend_mask = np.clip((yy - 0.55) * 3.0, 0.0, 1.0)[:, :, None] * 0.65
    elif scene_type == "high_texture":
        blend_mask = np.full((ch, cw, 1), 0.75, dtype=np.float32)
    else:
        blend_mask = (0.25 + 0.55 * np.clip((yy - 0.25) * 2.0, 0.0, 1.0))[:, :, None]
    canvas = (1.0 - blend_mask) * canvas + blend_mask * tex_rgb

    # 3. Sharp architectural rectangles, circles, and fine grids (for crisp high-freq edges)
    n_shapes = 10 if height >= 512 else 6
    for _ in range(n_shapes):
        x0 = int(rng.integers(pad_x // 2, cw - pad_x))
        y0 = int(rng.integers(pad_y // 2, ch - pad_y))
        bw = int(rng.integers(max(16, width // 16), max(32, width // 5)))
        bh = int(rng.integers(max(16, height // 16), max(32, height // 5)))
        col = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x0, y0), (min(cw - 1, x0 + bw), min(ch - 1, y0 + bh)), col.tolist(), -1)
            # Add sharp 2px border & window stripes
            edge_col = np.clip(col * 0.4 + 0.5, 0.0, 1.0).tolist()
            cv2.rectangle(canvas, (x0, y0), (min(cw - 1, x0 + bw), min(ch - 1, y0 + bh)), edge_col, 2)
        else:
            rad = max(12, min(bw, bh) // 2)
            cv2.circle(canvas, (x0, y0), rad, col.tolist(), -1, lineType=cv2.LINE_AA)

    # Fine high-frequency grating patch (tests 4K detail preservation)
    gx0 = int(rng.integers(pad_x, cw - pad_x - max(32, width // 8)))
    gy0 = int(rng.integers(pad_y, ch - pad_y - max(32, height // 8)))
    gsz = max(32, min(width, height) // 6)
    gy, gx = np.mgrid[0:gsz, 0:gsz].astype(np.float32)
    grating = 0.5 + 0.35 * np.sin(0.65 * gx + 0.25 * gy) * np.cos(0.15 * gy)
    canvas[gy0 : gy0 + gsz, gx0 : gx0 + gsz] = (
        0.5 * canvas[gy0 : gy0 + gsz, gx0 : gx0 + gsz] + 0.5 * grating[:, :, None]
    )

    # 4. Prepare 3 moving foreground textured sprites (tests motion warping & disocclusion)
    sprites = []
    for _ in range(3):
        sw = max(24, int(rng.integers(width // 12, max(width // 6, 28))))
        sh = max(24, int(rng.integers(height // 12, max(height // 6, 28))))
        stex = np.stack(
            [
                _pink_noise_field(sh, sw, rng, alpha=1.2) * rng.uniform(0.4, 1.0),
                _pink_noise_field(sh, sw, rng, alpha=1.2) * rng.uniform(0.4, 1.0),
                _pink_noise_field(sh, sw, rng, alpha=1.2) * rng.uniform(0.4, 1.0),
            ],
            axis=-1,
        )
        sx = float(rng.uniform(0.1 * width, 0.7 * width))
        sy = float(rng.uniform(0.1 * height, 0.7 * height))
        vx = float(rng.uniform(-3.0, 3.0))
        vy = float(rng.uniform(-2.0, 2.0))
        sprites.append((stex, sx, sy, vx, vy))

    # Camera pan velocity
    pan_vx = float(rng.uniform(-1.5, 1.5))
    pan_vy = float(rng.uniform(-1.0, 1.0))

    frames = np.empty((num_frames, 3, height, width), dtype=np.float32)
    for t in range(num_frames):
        ox = pad_x + pan_vx * t
        oy = pad_y + pan_vy * t
        ox = float(np.clip(ox, 0, cw - width - 1))
        oy = float(np.clip(oy, 0, ch - height - 1))
        M = np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy]], dtype=np.float32)
        frame = cv2.warpAffine(canvas, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        for stex, sx, sy, vx, vy in sprites:
            sh, sw, _ = stex.shape
            cx = int(round((sx + vx * t) % max(1, width - sw)))
            cy = int(round((sy + vy * t) % max(1, height - sh)))
            frame[cy : cy + sh, cx : cx + sw] = stex

        frame = np.clip(frame, 0.0, 1.0)
        frames[t] = frame.transpose(2, 0, 1)

    return frames


class NaturalSpectrumVideoDataset(Dataset):
    """On-the-fly multi-frame GOP training dataset."""

    def __init__(self, num_clips: int = 256, clip_len: int = 5, patch_size: int = 256, base_seed: int = 1000):
        self.num_clips = num_clips
        self.clip_len = clip_len
        self.patch_size = patch_size
        self.base_seed = base_seed
        # Pre-generate a pool of diverse clips for fast GPU feeding
        self.pool_size = min(num_clips, 64)
        self.pool = [
            generate_natural_clip(
                clip_len,
                patch_size,
                patch_size,
                seed=base_seed + i,
                scene_type=["mixed", "high_texture", "smooth_sky"][i % 3],
            )
            for i in range(self.pool_size)
        ]

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, idx: int) -> torch.Tensor:
        clip = self.pool[idx % self.pool_size].copy()
        # Random horizontal/vertical flip augmentation
        if (idx // self.pool_size) % 2 == 1:
            clip = clip[:, :, :, ::-1].copy()
        if (idx // self.pool_size) % 4 >= 2:
            clip = clip[:, :, ::-1, :].copy()
        return torch.from_numpy(clip)


class ExternalVideoDataset(Dataset):
    """Pre-caches real .mp4/.mkv/.y4m video files (e.g. Xiph/UVG/BVI-DVC) in RAM for fast GPU training."""

    def __init__(self, video_dir: str, clip_len: int = 5, patch_size: int = 256, samples_per_epoch: int = 256):
        self.files: List[str] = []
        for ext in ("*.mp4", "*.mkv", "*.mov", "*.y4m"):
            self.files.extend(sorted(glob.glob(os.path.join(video_dir, ext))))
        if not self.files:
            raise FileNotFoundError(f"No video files found in {video_dir}")
        self.clip_len = clip_len
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch

        # Pre-load frames into RAM as uint8 [T, H, W, 3] for zero disk/decode bottleneck
        self.videos: List[np.ndarray] = []
        for path in self.files:
            cap = cv2.VideoCapture(path)
            frames = []
            while len(frames) < 64:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(frames) >= clip_len:
                self.videos.append(np.stack(frames, axis=0))
        if not self.videos:
            raise RuntimeError(f"Could not decode >= {clip_len} frames from videos in {video_dir}")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> torch.Tensor:
        vid = self.videos[idx % len(self.videos)]
        T, H, W, _ = vid.shape
        start = int(np.random.randint(0, max(1, T - self.clip_len + 1)))
        y0 = int(np.random.randint(0, max(1, H - self.patch_size + 1)))
        x0 = int(np.random.randint(0, max(1, W - self.patch_size + 1)))
        patch = vid[start : start + self.clip_len, y0 : y0 + self.patch_size, x0 : x0 + self.patch_size]
        if np.random.random() < 0.5:
            patch = patch[:, :, ::-1, :]
        arr = np.ascontiguousarray(patch.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        return torch.from_numpy(arr)
