// src/models/qwen4exp/kernels/qsa_key_bf16.cuh - the indexer's pooled keys are stored as BF16 bits (uint16_t): half the
// bytes the block scores read at long context. Every writer rounds once (to nearest even) from its fp32 value, every
// reader widens to fp32 and does its arithmetic as before.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ uint16_t qsa_key_bits(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float qsa_key_float(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
// four consecutive keys (8-byte aligned) as a float4
__device__ __forceinline__ float4 qsa_key4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}
