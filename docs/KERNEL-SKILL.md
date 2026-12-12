# Using the HuggingFace `cuda-kernels` skill

Installed at `.claude/skills/cuda-kernels/`, from
https://github.com/huggingface/kernels/tree/main/kernel-builder/skills/cuda-kernels
(blog: https://huggingface.co/blog/custom-cuda-kernels-agent-skills).

Install note: the blog's `kernels skills add` subcommand does not exist in the
published `kernels` package. `pip install git+...#subdirectory=kernels` **does** work
(the reader reports of breakage were about the plain repo-root form), but it installs
the runtime library only. The skill itself lives in `kernel-builder/skills/` and was
copied in directly.

## What we take from it

The CUDA craft in `references/` is architecture-agnostic and directly useful:

- **`kernel-templates.md`** - Template 2 (vectorized row-wise reduction) and Template 3
  (tiled matrix op). The `__nv_bfloat162` / `__half2` / `float4` vectorized-load idiom
  and the warp-shuffle reduction are exactly what the RMSNorm, linear-attention and
  MoE kernels here need.
- **`h100-optimization-guide.md`** and **`a100-optimization-guide.md`** - occupancy,
  shared-memory tiling, coalescing, grid sizing to SM multiples. Hopper is the closest
  documented architecture to Blackwell of the three.
- **`troubleshooting.md`** - generic CUDA debugging.
- Its benchmark-first workflow matches `native/apps/bench` and `tools/compare.py`,
  which already exist here.

## What we cannot take from it

The skill's **hard constraints** are incompatible with this engine's design. From its
own SKILL.md: kernels "MUST build with kernel-builder", compile against the Python
limited API (ABI3), bind through `TORCH_LIBRARY_EXPAND` in `torch-ext/torch_binding.cpp`,
declare `depends = ["torch"]`, and build with `nix run .#build-and-copy`.

| its requirement | this engine |
|---|---|
| PyTorch C++ extension, `torch::Tensor` throughout | **no Python or PyTorch at runtime** - a standalone C++ server, like the Inkling engine it derives from |
| ABI3 / `TORCH_LIBRARY_EXPAND` bindings | plain C++ call sites, no Python ABI |
| Nix + kernel-builder | CMake + the private CUDA 13.4 toolkit in `.cuda-toolkit/` |
| H100 sm_90, A100 sm_80, T4 sm_75 | **sm_120a** (Blackwell, RTX 5090) - no guide ships for it |
| Kernel Hub distribution via `get_kernel` | kernels compiled into `ingine-serve` |

## The lesson worth keeping

The skill's own headline numbers make the point this project is built around: its
vectorized RMSNorm is **2.67x faster in isolation** but yields only **1.06x end-to-end**,
because RMSNorm is ~5% of the model's compute.

That is the trap to avoid here. Our gap is **2.48x on aggregate throughput at 5
concurrent streams**, and the roofline says it lives in **MoE weight-traffic
amortisation across the batch** (Phase 5), not in elementwise or normalisation kernels.
Optimising a norm kernel to 3x would move our end-to-end number by almost nothing.

**Use the skill for kernel craft; do not let it set the priorities.**
