#!/usr/bin/env bash
# Private toolchain bootstrap for the Qwen4 engine.
# Nothing system-wide is installed or changed: uv, cmake, ninja and the CUDA toolkit
# all land inside this repository. Versions are pinned in runtime-manifest.json.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/.tools/venv"
CUDA_HOME="$ROOT/.cuda-toolkit/nvidia/cu13"
MANIFEST="$ROOT/runtime-manifest.json"
MIN_DRIVER=580

fail() { printf 'error: %s\n' "$1" >&2; exit 1; }
step() { printf '\n== %s ==\n' "$1"; }

[[ -f "$MANIFEST" ]] || fail "runtime-manifest.json not found"
read -r CUDA_VERSION < <(python3 -c "import json;print(json.load(open('$MANIFEST'))['runtime']['cuda'])")
mapfile -t CUDA_PACKAGES < <(python3 -c "import json;[print(p) for p in json.load(open('$MANIFEST'))['runtime']['cuda_packages']]")
mapfile -t BUILD_TOOLS   < <(python3 -c "import json;[print(p) for p in json.load(open('$MANIFEST'))['runtime']['build_tools']]")

step "checking the GPU"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found"
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
printf 'driver %s, compute capability %s\n' "$driver" "$cc"
[[ ${driver%%.*} -ge $MIN_DRIVER ]] || fail "driver $driver is older than $MIN_DRIVER (CUDA 13)"
[[ "$cc" == "12.0" ]] || printf 'warning: kernels target sm_120a; cc %s is untested\n' "$cc"

step "uv"
if [[ -x "$ROOT/.tools/bin/uv" ]]; then UV="$ROOT/.tools/bin/uv"
elif command -v uv >/dev/null; then UV="$(command -v uv)"
else
  mkdir -p "$ROOT/.tools/bin"
  curl -fsSL https://astral.sh/uv/install.sh -o "$ROOT/.tools/uv-install.sh"
  UV_UNMANAGED_INSTALL="$ROOT/.tools/bin" sh "$ROOT/.tools/uv-install.sh"
  UV="$ROOT/.tools/bin/uv"
fi
printf 'using %s (%s)\n' "$UV" "$("$UV" --version)"

step "build tools into .tools/venv (${BUILD_TOOLS[*]})"
[[ -d "$TOOLS" ]] || "$UV" venv --python 3.12 "$TOOLS"
"$UV" pip install --python "$TOOLS/bin/python" --quiet "${BUILD_TOOLS[@]}"
"$TOOLS/bin/cmake" --version | head -1
"$TOOLS/bin/ninja" --version

step "CUDA $CUDA_VERSION into .cuda-toolkit/ (about 2 GB on first install)"
[[ ! -L "$ROOT/.cuda-toolkit" ]] || fail "refusing to modify a symlinked .cuda-toolkit"
"$UV" pip install --python "$TOOLS/bin/python" --target "$ROOT/.cuda-toolkit" --no-deps --quiet "${CUDA_PACKAGES[@]}"
for f in bin/nvcc include/cuda_runtime.h include/cuda_fp8.h include/cublasLt.h; do
  [[ -e "$CUDA_HOME/$f" ]] || fail "the private toolkit is missing $f"
done
"$CUDA_HOME/bin/nvcc" --version | tail -2
[[ "$("$CUDA_HOME/bin/nvcc" --version)" == *"V$CUDA_VERSION"* ]] || fail "private nvcc is not CUDA $CUDA_VERSION"

step "host compiler nvcc accepts (sm_120a)"
probe=$(mktemp -d); trap 'rm -rf "$probe"' EXIT
printf '__global__ void k(){}\nint main(){k<<<1,1>>>();return cudaDeviceSynchronize();}\n' > "$probe/t.cu"
CXX_PATH=""
for cand in ${CXX:-} c++ g++ g++-16 g++-15 g++-14 g++-13 g++-12; do
  p=$(command -v "$cand" 2>/dev/null) || continue
  if "$CUDA_HOME/bin/nvcc" -ccbin "$p" -std=c++20 -gencode=arch=compute_120a,code=sm_120a \
       -o "$probe/t" "$probe/t.cu" >/dev/null 2>&1; then CXX_PATH="$p"; break; fi
done
[[ -n "$CXX_PATH" ]] || fail "no host compiler that this nvcc accepts (CUDA 13.4 takes GCC up to 16)"
printf 'host compiler: %s (%s)\n' "$CXX_PATH" "$("$CXX_PATH" -dumpversion)"

step "running the probe kernel on the GPU"
"$probe/t" && printf 'sm_120a kernel launched and synchronised OK\n'

step "writing .tools/env"
cat > "$ROOT/.tools/env" <<ENV
CUDA_HOME=$CUDA_HOME
CMAKE=$TOOLS/bin/cmake
NINJA=$TOOLS/bin/ninja
CXX_PATH=$CXX_PATH
ENV
printf '\ntoolchain ready. Build with:\n  %s --preset blackwell -DCMAKE_MAKE_PROGRAM=%s -DCMAKE_CXX_COMPILER=%s -DCMAKE_CUDA_COMPILER=%s/bin/nvcc\n' \
  "$TOOLS/bin/cmake" "$TOOLS/bin/ninja" "$CXX_PATH" "$CUDA_HOME"
