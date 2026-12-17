"""
Deterministic Natural-Spectrum Video Sequence Generator & Multi-Scale Video Folder Loader for RV1 v1.4.

Provides:
  1. NaturalSpectrumVideoDataset: synthetic 1/f^alpha multi-scale scenes with camera pan & moving occluders.
  2. ExternalVideoDataset: pre-caches real .mp4/.mkv/.y4m sequences at multiple spatial scales (native 1080p
     + anti-aliased 576p) and samples hierarchical temporal strides dt in {1, 2, 4} matching 32-frame GOP hops.
"""

from __future__ import annotations

import glob
import os
from typing import List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _pink_noise_field(h: int, w: int, rng: np.random.Generator, alpha: float = 1.6) -> np.ndarray:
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
    rng = np.random.default_rng(seed)
    pad_x = max(64, width // 8)
    pad_y = max(64, height // 8)
    ch, cw = height + 2 * pad_y, width + 2 * pad_x

    yy = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    c_top = rng.uniform(0.15, 0.85, size=3).astype(np.float32)
    c_bot = rng.uniform(0.15, 0.85, size=3).astype(np.float32)
    canvas = (1.0 - yy[:, :, None]) * c_top[None, None, :] + yy[:, :, None] * c_bot[None, None, :]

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

    n_shapes = 10 if height >= 512 else 6
    for _ in range(n_shapes):
        x0 = int(rng.integers(pad_x // 2, cw - pad_x))
        y0 = int(rng.integers(pad_y // 2, ch - pad_y))
        bw = int(rng.integers(max(16, width // 16), max(32, width // 5)))
        bh = int(rng.integers(max(16, height // 16), max(32, height // 5)))
        col = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x0, y0), (min(cw - 1, x0 + bw), min(ch - 1, y0 + bh)), col.tolist(), -1)
            edge_col = np.clip(col * 0.4 + 0.5, 0.0, 1.0).tolist()
            cv2.rectangle(canvas, (x0, y0), (min(cw - 1, x0 + bw), min(ch - 1, y0 + bh)), edge_col, 2)
        else:
            rad = max(12, min(bw, bh) // 2)
            cv2.circle(canvas, (x0, y0), rad, col.tolist(), -1, lineType=cv2.LINE_AA)

    gx0 = int(rng.integers(pad_x, cw - pad_x - max(32, width // 8)))
    gy0 = int(rng.integers(pad_y, ch - pad_y - max(32, height // 8)))
    gsz = max(32, min(width, height) // 6)
    gy, gx = np.mgrid[0:gsz, 0:gsz].astype(np.float32)
    grating = 0.5 + 0.35 * np.sin(0.65 * gx + 0.25 * gy) * np.cos(0.15 * gy)
    canvas[gy0 : gy0 + gsz, gx0 : gx0 + gsz] = (
        0.5 * canvas[gy0 : gy0 + gsz, gx0 : gx0 + gsz] + 0.5 * grating[:, :, None]
    )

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

    pan_vx = float(rng.uniform(-1.5, 1.5))
    pan_vy = float(rng.uniform(-1.0, 1.0))

    frames = np.empty((num_frames, 3, height, width), dtype=np.float32)
    for t in range(num_frames):
        ox = float(np.clip(pad_x + pan_vx * t, 0, cw - width - 1))
        oy = float(np.clip(pad_y + pan_vy * t, 0, ch - height - 1))
        M = np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy]], dtype=np.float32)
        frame = cv2.warpAffine(canvas, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for stex, sx, sy, vx, vy in sprites:
            sh, sw, _ = stex.shape
            cx = int(round((sx + vx * t) % max(1, width - sw)))
            cy = int(round((sy + vy * t) % max(1, height - sh)))
            frame[cy : cy + sh, cx : cx + sw] = stex
        frames[t] = np.clip(frame, 0.0, 1.0).transpose(2, 0, 1)

    return frames


class NaturalSpectrumVideoDataset(Dataset):
    """On-the-fly multi-frame GOP training dataset."""

    def __init__(self, num_clips: int = 256, clip_len: int = 5, patch_size: int = 256, base_seed: int = 1000):
        self.num_clips = num_clips
        self.clip_len = clip_len
        self.patch_size = patch_size
        self.base_seed = base_seed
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
        if (idx // self.pool_size) % 2 == 1:
            clip = clip[:, :, :, ::-1].copy()
        if (idx // self.pool_size) % 4 >= 2:
            clip = clip[:, :, ::-1, :].copy()
        return torch.from_numpy(clip)


class ExternalVideoDataset(Dataset):
    """
    Pre-caches real .mp4/.mkv/.y4m video files in RAM at both native resolution and anti-aliased
    half/broadcast scale (1024x576) with hierarchical temporal stride sampling dt in {1, 2, 4}.
    """

    def __init__(
        self,
        video_dir: str,
        clip_len: int = 5,
        patch_size: int = 256,
        samples_per_epoch: int = 160,
        max_frames_per_clip: int = 160,
    ):
        self.files: List[str] = []
        for ext in ("*.mp4", "*.mkv", "*.mov", "*.y4m"):
            self.files.extend(sorted(glob.glob(os.path.join(video_dir, ext))))
        if not self.files:
            raise FileNotFoundError(f"No video files found in {video_dir}")
        self.clip_len = clip_len
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch

        # Auto-cap cached frames per clip when loading large corpora (50-300+ clips) to keep RAM bounded
        eff_max_frames = max_frames_per_clip
        if len(self.files) > 80:
            eff_max_frames = min(eff_max_frames, max(clip_len * 2 + 4, 40))
        elif len(self.files) > 40:
            eff_max_frames = min(eff_max_frames, max(clip_len * 3, 64))

        self.videos: List[np.ndarray] = []
        for path in self.files:
            cap = cv2.VideoCapture(path)
            frames_full = []
            frames_mid = []
            while len(frames_full) < eff_max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                # Cap >1080p frames to 1080p in RAM cache so 4K training clips don't OOM host RAM
                if rgb.shape[0] > 1080 and rgb.shape[1] > 1920:
                    rgb = cv2.resize(rgb, (1920, 1080), interpolation=cv2.INTER_AREA)
                if rgb.shape[0] >= patch_size and rgb.shape[1] >= patch_size:
                    frames_full.append(rgb)
                if rgb.shape[0] >= 720 and rgb.shape[1] >= 1280 and patch_size <= 576:
                    frames_mid.append(cv2.resize(rgb, (1024, 576), interpolation=cv2.INTER_AREA))
            cap.release()
            if len(frames_full) >= clip_len:
                self.videos.append(np.stack(frames_full, axis=0))
            if len(frames_mid) >= clip_len:
                self.videos.append(np.stack(frames_mid, axis=0))
        if not self.videos:
            raise RuntimeError(f"Could not decode >= {clip_len} frames from videos in {video_dir}")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> torch.Tensor:
        vid = self.videos[idx % len(self.videos)]
        T, H, W, _ = vid.shape
        # For long-GOP clips (>=12f), dyadic GOP references already cover dt in {1,2,4,8}; sample contiguous mostly
        dt_choices = [1, 1, 1, 2] if self.clip_len >= 12 else [1, 1, 2, 4]
        dt = dt_choices[int(np.random.randint(0, len(dt_choices)))]
        span = (self.clip_len - 1) * dt + 1
        if span > T:
            dt = 1
            span = self.clip_len
        start = int(np.random.randint(0, max(1, T - span + 1)))
        y0 = int(np.random.randint(0, max(1, H - self.patch_size + 1)))
        x0 = int(np.random.randint(0, max(1, W - self.patch_size + 1)))
        patch = vid[start : start + span : dt, y0 : y0 + self.patch_size, x0 : x0 + self.patch_size]
        if np.random.random() < 0.5:
            patch = patch[:, :, ::-1, :]
        arr = np.ascontiguousarray(patch.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        return torch.from_numpy(arr)
