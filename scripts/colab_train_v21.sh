#!/usr/bin/env bash
set -euo pipefail

cd /content
if [ ! -d rv1 ]; then
  git clone --depth 1 --branch v2.1-beat-h264-interop https://github.com/resoajoe/rv1.git
else
  cd rv1 && git fetch origin v2.1-beat-h264-interop && git checkout v2.1-beat-h264-interop && git reset --hard origin/v2.1-beat-h264-interop && cd /content
fi
cd /content/rv1

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p data/train_v21_corpus

# 1) All 28 unique strictly disjoint Xiph Derf HD/4K camera scenes
# 2) Additional 150+ diverse real HD/720p+ video clips streamed from HuggingFace public video datasets
python3 - <<'PY'
import os, re, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

EXCLUDED = (
    "in_to_tree", "pedestrian_area", "riverbed", "west_wind_easy",
    "netflix_aerial", "netflix_barscene", "aerial", "barscene",
)

out_dir = "data/train_v21_corpus"
os.makedirs(out_dir, exist_ok=True)

# Part A: Xiph Derf HD/4K (28 unique scenes) + Xiph 4CIF/SD diverse scenes (up to 40 more unique scenes >= 352x288)
url = "https://media.xiph.org/video/derf/y4m/"
req = urllib.request.Request(url, headers={"User-Agent": "RV1-Research/2.1"})
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
hrefs = sorted(set(re.findall(r'href="([^"]+\.y4m)"', html)))

seen = set()
selected = []
# Priority 1: HD/4K
for h in hrefs:
    low = h.lower()
    if any(ex in low for ex in EXCLUDED):
        continue
    if any(tag in low for tag in ("1080p", "720p", "2160p", "4k", "1920x1080", "1280x720", "1080", "720")):
        stem = re.sub(r'[_-]?(1080p|720p|2160p|10bit|420|422|444|25|30|50|60).*', '', low)
        if stem not in seen:
            seen.add(stem)
            selected.append(h)

# Priority 2: 4CIF/576p/480p unique Xiph camera scenes (>= 288px, so >= 256px patches work cleanly)
for h in hrefs:
    low = h.lower()
    if any(ex in low for ex in EXCLUDED):
        continue
    if any(tag in low for tag in ("4cif", "576", "480", "ntsc", "pal", "sif", "cif")):
        if "qcif" in low:
            continue
        stem = re.sub(r'[_-]?(4cif|cif|sif|576|480|ntsc|pal|420|422|444|25|30|50|60).*', '', low)
        if stem not in seen:
            seen.add(stem)
            selected.append(h)

print(f"Xiph Derf: selected {len(selected)} unique disjoint camera scenes", flush=True)

def fetch_xiph(fname):
    out_mkv = os.path.join(out_dir, "xiph_" + fname.replace(".y4m", ".mkv"))
    if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 40_000:
        return True
    cmd = (
        f'curl -sL --max-time 75 "{url + fname}" | '
        f'ffmpeg -hide_banner -loglevel error -y -i pipe:0 -frames:v 48 '
        f'-vf "scale=w=min(iw\\,1920):h=-2:flags=area" -c:v libx264 -crf 12 -preset veryfast "{out_mkv}"'
    )
    subprocess.run(cmd, shell=True, check=False)
    if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 40_000:
        return True
    if os.path.exists(out_mkv):
        os.remove(out_mkv)
    return False

with ThreadPoolExecutor(max_workers=8) as ex:
    xiph_ok = sum(1 for r in ex.map(fetch_xiph, selected) if r)
print(f"Downloaded {xiph_ok}/{len(selected)} Xiph clips", flush=True)

# Part B: Stream 120+ diverse real-world HD MP4 clips from HuggingFace public video datasets
hf_ok = 0
try:
    subprocess.run(["pip", "install", "-q", "datasets", "huggingface_hub"], check=False)
    from datasets import load_dataset
    for ds_name, split, col in [
        ("HuggingFaceFV/finevideo", "train", "mp4"),
        ("LanguageBind/Open-Sora-Plan-v1.0.0", "train", "video"),
        ("sayakpaul/ucf101-subset", "train", "video"),
    ]:
        if hf_ok >= 120:
            break
        try:
            print(f"Trying HuggingFace streaming dataset: {ds_name}...", flush=True)
            ds = load_dataset(ds_name, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if hf_ok >= 120 or idx >= 200:
                    break
                blob = row.get(col)
                if isinstance(blob, dict) and "bytes" in blob and blob["bytes"]:
                    raw_bytes = blob["bytes"]
                elif isinstance(blob, (bytes, bytearray)) and len(blob) > 50_000:
                    raw_bytes = bytes(blob)
                else:
                    continue
                tmp_mp4 = os.path.join("/tmp", f"hf_{hf_ok:04d}.mp4")
                out_mkv = os.path.join(out_dir, f"hf_{hf_ok:04d}.mkv")
                with open(tmp_mp4, "wb") as f:
                    f.write(raw_bytes)
                cmd = (
                    f'ffmpeg -hide_banner -loglevel error -y -i "{tmp_mp4}" -frames:v 44 '
                    f'-vf "scale=w=min(iw\\,1280):h=-2:flags=area" -c:v libx264 -crf 14 -preset veryfast "{out_mkv}"'
                )
                subprocess.run(cmd, shell=True, check=False)
                if os.path.exists(tmp_mp4):
                    os.remove(tmp_mp4)
                if os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 40_000:
                    hf_ok += 1
                    if hf_ok % 25 == 0:
                        print(f"  Streamed {hf_ok} HF video clips...", flush=True)
                elif os.path.exists(out_mkv):
                    os.remove(out_mkv)
        except Exception as e:
            print(f"  Skipping {ds_name}: {e}", flush=True)
except Exception as e:
    print(f"HF streaming setup warning: {e}", flush=True)

print(f"Total v2.1 training corpus: {xiph_ok} Xiph + {hf_ok} HuggingFace = {xiph_ok + hf_ok} clips", flush=True)
PY

ls -1 data/train_v21_corpus/*.mkv | wc -l

echo "=== Starting RV1 v2.1 Large-Corpus Asymmetric-Encoder Long-GOP Training ==="
python3 -u python/rv1_train.py \
  --video-dir data/train_v21_corpus \
  --resume checkpoints/rv1_v17_unified.pt \
  --out-dir checkpoints \
  --webgpu-dir runtime/webgpu/weights \
  --device cuda \
  --clip-len 16 \
  --patch-size 256 \
  --batch-size 4 \
  --num-clips 960 \
  --epochs-warmup 6 \
  --epochs-joint 48 \
  --epochs-perceptual 16 \
  --msssim-weight 0.18 \
  --epochs-gain-cal 8 \
  --lr 5e-4
