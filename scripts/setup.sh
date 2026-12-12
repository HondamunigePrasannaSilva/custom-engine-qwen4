#!/usr/bin/env bash
# Toolchain bootstrap. Mirrors the approach in inkling-2-mini-abliterated-ingine:
# nothing system-wide is installed or changed; everything lands inside this folder.
#
# Phase 0: this script reports what is missing. It does not install yet.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ok=1
say() { printf '%-28s %s\n' "$1" "$2"; }

say "repo" "$ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
  n=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
  say "gpu" "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) (cc $cc, ${n} card(s))"
  [ "$cc" = "12.0" ] || { say "  !" "kernels target sm_120a; cc $cc is untested"; }
  say "driver" "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
else
  say "gpu" "nvidia-smi not found"; ok=0
fi

if command -v nvcc >/dev/null 2>&1; then
  v=$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
  say "nvcc" "$v"
  case "$v" in
    13.*|12.8|12.9) ;;
    *) say "  !" "sm_120a needs CUDA 12.8+ or 13.x - a private toolkit will be fetched"; ok=0 ;;
  esac
else
  say "nvcc" "missing - a private CUDA 13.x toolkit will be fetched"; ok=0
fi

command -v cmake >/dev/null 2>&1 && say "cmake" "$(cmake --version | head -1 | awk '{print $3}')" || { say "cmake" "missing"; ok=0; }
command -v ninja >/dev/null 2>&1 && say "ninja" "$(ninja --version)" || { say "ninja" "missing"; ok=0; }
command -v g++   >/dev/null 2>&1 && say "g++"   "$(g++ -dumpversion)" || { say "g++" "missing"; ok=0; }

say "free disk" "$(df -h "$ROOT" | awk 'NR==2{print $4}')"
say "ram" "$(free -g | awk 'NR==2{print $2" GB"}')"

echo
[ "$ok" = 1 ] && echo "toolchain looks usable: cmake --preset blackwell && cmake --build --preset blackwell" \
             || echo "missing pieces above; Phase 1 adds the private toolkit bootstrap"
