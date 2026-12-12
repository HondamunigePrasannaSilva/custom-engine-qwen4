// Phase 1 probe: measure what this GPU actually delivers, so docs/PERFORMANCE.md
// rests on a measurement instead of the spec sheet.
//
//  1. achievable HBM bandwidth (the roofline denominator)
//  2. a strided gather at the PLE table's row size (90 B), which is the access
//     pattern the n-gram table forces on the token path
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 1; } } while(0)

__global__ void stream_read(const float4* __restrict__ src, float4* __restrict__ sink, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  float4 acc = make_float4(0,0,0,0);
  for (; i < n; i += stride) { float4 v = src[i]; acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w; }
  if (acc.x == 1e30f) sink[0] = acc;         // never true; keeps the loads alive
}

// 90-byte rows, like the Q8_0 PLE table (160,003,086 rows).
__global__ void gather_rows(const uint8_t* __restrict__ table, const uint32_t* __restrict__ idx,
                            uint8_t* __restrict__ out, int rows_req, int row_bytes) {
  int r = blockIdx.x;
  if (r >= rows_req) return;
  const uint8_t* src = table + (size_t)idx[r] * row_bytes;
  uint8_t* dst = out + (size_t)r * row_bytes;
  for (int b = threadIdx.x; b < row_bytes; b += blockDim.x) dst[b] = src[b];
}

int main() {
  int dev = 0; cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, dev));
  printf("gpu            %s (sm_%d%d, %.1f GB)\n", p.name, p.major, p.minor, p.totalGlobalMem/1e9);
  // cudaDeviceProp::memoryClockRate was removed in CUDA 13; query the attribute instead.
  int mem_khz = 0;
  CK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
  double spec_gbps = 2.0 * p.memoryBusWidth / 8.0 * (mem_khz * 1e3) / 1e9;
  printf("spec bandwidth %.0f GB/s (%d-bit @ %.0f MHz)\n", spec_gbps, p.memoryBusWidth, mem_khz/1e3);

  // --- 1. streaming read bandwidth ---
  size_t bytes = 8ull<<30;                     // 8 GiB
  size_t n4 = bytes/sizeof(float4);
  float4 *src=nullptr, *sink=nullptr;
  CK(cudaMalloc(&src, bytes)); CK(cudaMalloc(&sink, sizeof(float4)));
  CK(cudaMemset(src, 1, bytes));
  int blocks = p.multiProcessorCount * 32, threads = 256;
  stream_read<<<blocks,threads>>>(src, sink, n4); CK(cudaDeviceSynchronize());
  cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  int iters = 5;
  CK(cudaEventRecord(a));
  for (int i=0;i<iters;i++) stream_read<<<blocks,threads>>>(src, sink, n4);
  CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
  double gbps = (double)bytes*iters/ (ms/1e3) / 1e9;
  printf("\nread bandwidth %.0f GB/s  (%zu GiB x %d in %.1f ms)\n", gbps, bytes>>30, iters, ms);

  // --- 2. 90-byte row gather, PLE-style ---
  const int row_bytes = 90;
  const size_t rows = 20'000'000;                       // 1.8 GB stand-in table
  const int req = 4096;                                 // rows per step
  uint8_t *table=nullptr,*out=nullptr; uint32_t *idx=nullptr;
  CK(cudaMalloc(&table, rows*row_bytes));
  CK(cudaMalloc(&out, (size_t)req*row_bytes));
  CK(cudaMalloc(&idx, req*sizeof(uint32_t)));
  std::vector<uint32_t> h(req);
  for (int i=0;i<req;i++) h[i] = (uint32_t)((i*2654435761u) % rows);   // scattered
  CK(cudaMemcpy(idx, h.data(), req*sizeof(uint32_t), cudaMemcpyHostToDevice));
  gather_rows<<<req,32>>>(table, idx, out, req, row_bytes); CK(cudaDeviceSynchronize());
  int gi = 200;
  CK(cudaEventRecord(a));
  for (int i=0;i<gi;i++) gather_rows<<<req,32>>>(table, idx, out, req, row_bytes);
  CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  CK(cudaEventElapsedTime(&ms,a,b));
  double rows_s = (double)req*gi/(ms/1e3);
  printf("ple-style gather %.1f M rows/s  (%d scattered %d B rows x %d in %.2f ms)\n",
         rows_s/1e6, req, row_bytes, gi, ms);
  printf("  -> %.0f M rows/s per slot with 5 slots; the 20.3 GB Q8_0 PLE table is\n"
         "     160,003,086 rows, so a VRAM-resident table makes this lookup ~free\n", rows_s/5/1e6);

  CK(cudaFree(src)); CK(cudaFree(sink)); CK(cudaFree(table)); CK(cudaFree(out)); CK(cudaFree(idx));
  return 0;
}
