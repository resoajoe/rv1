#!/usr/bin/env bash
# Turnkey NVIDIA Jetson AGX Orin (Linux aarch64 CUDA) Native 3840x2160 4K Kill-Line Runner for Resoa-V1 (RV1) v1.7
# Evaluates the <= 33.33 ms/frame (>= 30 fps) 4K UHD end-to-end decode kill line on true native 3840x2160 camera footage.
# Supports static OpenSSL 3.5+ linking (OPENSSL_35_PREFIX=/mnt/fast/rv1_deps/ossl35) on JetPack/Ubuntu 22.04 and optional --trt.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

OUT_JSON="paper/benchmarks/results_jetson_orin_4k.json"
EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --trt|--no-gpu-idwt) EXTRA_ARGS+=("$arg") ;;
        *) OUT_JSON="$arg" ;;
    esac
done

echo "=== [1/4] Checking Jetson / CUDA & Power Mode ==="
if command -v nvpmodel >/dev/null 2>&1; then
    nvpmodel -q || true
    echo "Tip: ensure MAXN mode ('sudo nvpmodel -m 0 && sudo jetson_clocks') for deterministic clocks."
fi
python3 -c 'import torch; print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available(), "Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'

echo "=== [2/4] Building Native ARM64 NEON + PQC Shared Library (librv1_native.so) ==="
if [ ! -f "runtime/cpp/librv1_native.so" ] && [ ! -f "runtime/cpp/librv1_native.dylib" ]; then
    OSSL_PREFIX="${OPENSSL_35_PREFIX:-/mnt/fast/rv1_deps/ossl35}"
    if [ -f "${OSSL_PREFIX}/lib/libcrypto.a" ]; then
        echo "Linking statically against private OpenSSL 3.5+ at ${OSSL_PREFIX}..."
        g++ -O3 -std=c++17 -shared -fPIC -pthread \
            -I"${OSSL_PREFIX}/include" runtime/cpp/rv1_core_native.cpp "${OSSL_PREFIX}/lib/libcrypto.a" \
            -Wl,-Bsymbolic -Wl,--exclude-libs,ALL -ldl -o runtime/cpp/librv1_native.so
    elif pkg-config --atleast-version=3.5 openssl 2>/dev/null; then
        g++ -O3 -std=c++17 -shared -fPIC -pthread runtime/cpp/rv1_core_native.cpp \
            $(pkg-config --cflags --libs openssl) -o runtime/cpp/librv1_native.so
    else
        echo "OpenSSL < 3.5 detected and ${OSSL_PREFIX}/lib/libcrypto.a absent; compiling with -DRV1_USE_LIBOQS=1 (-loqs)..."
        g++ -O3 -std=c++17 -shared -fPIC -pthread -DRV1_USE_LIBOQS=1 runtime/cpp/rv1_core_native.cpp \
            -loqs -o runtime/cpp/librv1_native.so
    fi
fi

echo "=== [3/4] Fetching True Native 3840x2160 (4K UHD) Camera Footage (Xiph Netflix Open Content) ==="
mkdir -p data/test_video_4k data/test_video
NATIVE_4K_MKV="data/test_video_4k/Netflix_Aerial_4096x2160_60fps_8bit_420_native4k.mkv"
if [ ! -f "${NATIVE_4K_MKV}" ]; then
    echo "Streaming first 12 lossless 4096x2160 frames from Xiph media.xiph.org -> 3840x2160 center-crop..."
    curl -fsL "https://media.xiph.org/video/derf/y4m/Netflix_Aerial_4096x2160_60fps_8bit_420.y4m" \
        | head -c 165000000 \
        | ffmpeg -y -hide_banner -loglevel error -f yuv4mpegpipe -i pipe:0 \
            -frames:v 12 -vf "crop=3840:2160:128:0" -c:v libx264 -qp 0 -pix_fmt yuv420p "${NATIVE_4K_MKV}" || true
    # curl exits non-zero when head closes the pipe after 165 MB; judge success by the output file instead.
    [ -s "${NATIVE_4K_MKV}" ] || { echo "ERROR: failed to fetch native 4K clip" >&2; rm -f "${NATIVE_4K_MKV}"; exit 1; }
fi

echo "=== [4/4] Running RV1 v1.7 Native 3840x2160 4K End-to-End Decode Kill-Line Benchmark ==="
python3 paper/benchmarks/run_all.py --device cuda --orin-4k-only --out-json "${OUT_JSON}" "${EXTRA_ARGS[@]}"
echo "Saved Jetson Orin 4K telemetry to ${OUT_JSON}"
