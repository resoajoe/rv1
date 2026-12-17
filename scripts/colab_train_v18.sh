#!/usr/bin/env bash
set -euo pipefail

cd /content
if [ ! -d rv1 ]; then
  git clone --depth 1 --branch v1.8-hierq-longgop https://github.com/resoajoe/rv1.git
else
  cd rv1 && git fetch origin v1.8-hierq-longgop && git checkout v1.8-hierq-longgop && git reset --hard origin/v1.8-hierq-longgop && cd /content
fi
cd /content/rv1

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p data/train_v18_corpus

# Download 60-90+ strictly disjoint real HD/1080p/4K camera clips from Xiph Derf
# STRICTLY EXCLUDING held-out test clips: in_to_tree, pedestrian_area, riverbed, west_wind_easy, Netflix_Aerial, Netflix_BarScene
python3 - <<'PY'
import os, re, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

EXCLUDED = (
    "in_to_tree", "pedestrian_area", "riverbed", "west_wind_easy",
    "netflix_aerial", "netflix_barscene", "aerial", "barscene",
)

out_dir = "data/train_v18_corpus"
os.makedirs(out_dir, exist_ok=True)

# Scrape Xiph derf/y4m/ directory index for all 720p, 1080p, 2160p, 4K, 1280x720, 1920x1080 clips
url = "https://media.xiph.org/video/derf/y4m/"
req = urllib.request.Request(url, headers={"User-Agent": "RV1-Research/1.8"})
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
hrefs = sorted(set(re.findall(r'href="([^"]+\.y4m)"', html)))

candidates = []
for h in hrefs:
    low = h.lower()
    if any(ex in low for ex in EXCLUDED):
        continue
    if any(tag in low for tag in ("1080p", "720p", "2160p", "4k", "1920x1080", "1280x720", "1080", "720")):
        # Avoid duplicate 10bit/444/fps variants of exact same scene prefix
        stem = re.sub(r'[_-]?(1080p|720p|2160p|10bit|420|422|444|25|30|50|60).*', '', low)
        candidates.append((stem, h))

# Deduplicate by scene stem so we maximize scene diversity (up to 75 unique scenes!)
seen = set()
selected = []
for stem, h in candidates:
    if stem not in seen:
        seen.add(stem)
        selected.append(h)
    if len(selected) >= 75:
        break

print(f"Found {len(hrefs)} total Xiph y4m files -> selected {len(selected)} unique disjoint HD/4K scenes", flush=True)

def fetch_one(fname):
    out_mkv = os.path.join(out_dir, fname.replace(".y4m", ".mkv"))
    if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 50_000:
        return True
    src_url = url + fname
    cmd = (
        f'curl -sL --max-time 90 "{src_url}" | '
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
    results = list(ex.map(fetch_one, selected))

ok_cnt = sum(1 for r in results if r)
print(f"Downloaded {ok_cnt}/{len(selected)} strictly disjoint training clips into {out_dir}", flush=True)
PY

ls -1 data/train_v18_corpus/*.mkv | wc -l

echo "=== Starting RV1 v1.8 Long-GOP (clip_len=16) + Hierarchical GOP + MS-SSIM Training ==="
python3 -u python/rv1_train.py \
  --video-dir data/train_v18_corpus \
  --resume checkpoints/rv1_v17_unified.pt \
  --out-dir checkpoints \
  --webgpu-dir runtime/webgpu/weights \
  --device cuda \
  --clip-len 16 \
  --patch-size 256 \
  --batch-size 4 \
  --num-clips 640 \
  --epochs-warmup 0 \
  --epochs-joint 44 \
  --epochs-perceptual 16 \
  --msssim-weight 0.18 \
  --epochs-gain-cal 8 \
  --lr 7e-4
