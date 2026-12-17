#!/usr/bin/env bash
set -euo pipefail

cd /content
if [ ! -d rv1 ]; then
  git clone --depth 1 --branch v2.0-multioffset-feature https://github.com/resoajoe/rv1.git
else
  cd rv1 && git fetch origin v2.0-multioffset-feature && git checkout v2.0-multioffset-feature && git reset --hard origin/v2.0-multioffset-feature && cd /content
fi
cd /content/rv1

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p data/train_v20_corpus

# 1) Download all 28 unique strictly disjoint Xiph Derf HD/4K camera scenes
# 2) Also download & slice diverse live-action & cinema scenes from Xiph/Blender open movies (Tears of Steel, Sintel, Big Buck Bunny)
python3 - <<'PY'
import os, re, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

EXCLUDED = (
    "in_to_tree", "pedestrian_area", "riverbed", "west_wind_easy",
    "netflix_aerial", "netflix_barscene", "aerial", "barscene",
)

out_dir = "data/train_v20_corpus"
os.makedirs(out_dir, exist_ok=True)

url = "https://media.xiph.org/video/derf/y4m/"
req = urllib.request.Request(url, headers={"User-Agent": "RV1-Research/2.0"})
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
hrefs = sorted(set(re.findall(r'href="([^"]+\.y4m)"', html)))

seen = set()
selected = []
for h in hrefs:
    low = h.lower()
    if any(ex in low for ex in EXCLUDED):
        continue
    if any(tag in low for tag in ("1080p", "720p", "2160p", "4k", "1920x1080", "1280x720", "1080", "720")):
        stem = re.sub(r'[_-]?(1080p|720p|2160p|10bit|420|422|444|25|30|50|60).*', '', low)
        if stem not in seen:
            seen.add(stem)
            selected.append(h)

print(f"Xiph Derf: selected {len(selected)} unique disjoint HD/4K camera scenes", flush=True)

def fetch_xiph(fname):
    out_mkv = os.path.join(out_dir, fname.replace(".y4m", ".mkv"))
    if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 50_000:
        return True
    cmd = (
        f'curl -sL --max-time 90 "{url + fname}" | '
        f'ffmpeg -hide_banner -loglevel error -y -i pipe:0 -frames:v 56 '
        f'-vf "scale=w=min(iw\\,1920):h=-2:flags=area" -c:v libx264 -crf 12 -preset veryfast "{out_mkv}"'
    )
    subprocess.run(cmd, shell=True, check=False)
    if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 50_000:
        return True
    if os.path.exists(out_mkv):
        os.remove(out_mkv)
    return False

with ThreadPoolExecutor(max_workers=8) as ex:
    xiph_ok = sum(1 for r in ex.map(fetch_xiph, selected) if r)
print(f"Downloaded {xiph_ok}/{len(selected)} Xiph clips", flush=True)

# Additional open-license HD cinema/live-action scenes (Tears of Steel 1080p live-action VFX, Big Buck Bunny 1080p, Sintel 1080p)
open_movies = [
    ("tos", "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/TearsOfSteel.mp4", [45, 95, 145, 200, 260, 320, 380, 440, 500, 560, 620, 680]),
    ("bbb", "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4", [30, 80, 140, 200, 260, 320, 380, 450, 510, 560]),
    ("sintel", "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/Sintel.mp4", [60, 120, 180, 240, 310, 380, 450, 520, 600, 680]),
    ("elephants", "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4", [40, 100, 160, 220, 290, 360, 430, 500]),
]

def fetch_movie_slices(item):
    tag, murl, timestamps = item
    ok = 0
    for idx, ts in enumerate(timestamps):
        out_mkv = os.path.join(out_dir, f"open_{tag}_{idx:02d}.mkv")
        if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 50_000:
            ok += 1
            continue
        cmd = (
            f'ffmpeg -hide_banner -loglevel error -y -ss {ts} -i "{murl}" -frames:v 48 '
            f'-vf "scale=w=min(iw\\,1920):h=-2:flags=area" -c:v libx264 -crf 12 -preset veryfast "{out_mkv}"'
        )
        subprocess.run(cmd, shell=True, check=False)
        if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 50_000:
            ok += 1
        elif os.path.exists(out_mkv):
            os.remove(out_mkv)
    return ok

with ThreadPoolExecutor(max_workers=4) as ex:
    open_ok = sum(ex.map(fetch_movie_slices, open_movies))
print(f"Extracted {open_ok} open-movie HD scenes -> total corpus: {xiph_ok + open_ok} clips", flush=True)
PY

ls -1 data/train_v20_corpus/*.mkv | wc -l

echo "=== Starting RV1 v2.0 Multi-Offset + Feature-Domain Conditional + Spatial Prior Training ==="
python3 -u python/rv1_train.py \
  --video-dir data/train_v20_corpus \
  --resume checkpoints/rv1_v17_unified.pt \
  --out-dir checkpoints \
  --webgpu-dir runtime/webgpu/weights \
  --device cuda \
  --clip-len 16 \
  --patch-size 256 \
  --batch-size 4 \
  --num-clips 800 \
  --epochs-warmup 6 \
  --epochs-joint 52 \
  --epochs-perceptual 16 \
  --msssim-weight 0.18 \
  --epochs-gain-cal 8 \
  --lr 6e-4
