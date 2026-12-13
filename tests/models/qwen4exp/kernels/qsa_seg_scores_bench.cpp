// The decode window's indexer block scores at long context, the case 5 agents x 512K spend most of a QSA layer on:
// NSLOT slots of N_KV cells each (pooled keys n_kv / 4 blocks of 128 BF16 values), ROWS_PER rows a slot. Times
// qsa_block_scores_seg, checks sampled scores (and every row's last two blocks) against a double-precision reference on the
// same BF16 keys, and prints an FNV-1a hash of every live score: a change to the kernel's launch or schedule that keeps
// its arithmetic must leave the hash unchanged (the scores bitwise), on the same inputs (fixed seed).
//   qsa_seg_scores_bench [n_kv=510000] [slots=5] [rows_per=3] [iters=50] [expected_hash]
// Exit 1 when a checked score is off the reference, or expected_hash is given and differs; the time is printed, not judged.
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> static T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <class T> static void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

int main(int argc, char** argv) {
    const int64_t n_kv0 = argc > 1 ? std::atoll(argv[1]) : 510000;
    const int nslot = argc > 2 ? std::atoi(argv[2]) : 5;
    const int rows_per = argc > 3 ? std::atoi(argv[3]) : 3;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 50;
    const k::QsaShapes S = k::qsa_real_shapes();
    const int64_t ID = S.idx_dim, IQ = S.idx_n_head, R = S.idx_block;
    const int64_t max_blocks = (n_kv0 + 7919 * nslot + rows_per) / R + 2;   // the longest slot below
    const int nq = nslot * rows_per;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n) { std::vector<float> h(n); for (auto& x : h) x = nd(rng); return h; };

    std::vector<k::QsaSegSlot> slots(nslot);
    std::vector<uint16_t*> pooled(nslot);
    std::vector<float*> dead(nslot);
    std::vector<std::vector<uint16_t>> h_pooled(nslot);
    std::vector<std::vector<float>> h_dead(nslot);
    auto bf16 = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); };
    for (int i = 0; i < nslot; ++i) {
        pooled[i] = dalloc<uint16_t>((size_t) max_blocks * ID);
        dead[i] = dalloc<float>((size_t) ID);
        const std::vector<float> f = rnd((size_t) max_blocks * ID);
        h_pooled[i].resize(f.size());
        for (size_t j = 0; j < f.size(); ++j) h_pooled[i][j] = bf16(f[j]);
        h_dead[i] = rnd((size_t) ID);
        up(pooled[i], h_pooled[i]);
        up(dead[i], h_dead[i]);
        slots[i].pooled = pooled[i];
        slots[i].dead = dead[i];
        slots[i].pooled_stride = (int32_t) ID;
    }
    // rows: slot i owns rows [i rows_per, (i + 1) rows_per); a slot's rows are consecutive cells, as drafted tokens are
    std::vector<k::QsaSeg> rows(nq), segs(nslot);
    std::vector<int32_t> steps((size_t) nq * k::kStepCount);
    for (int i = 0; i < nslot; ++i) {
        segs[i] = {i, i * rows_per, rows_per, 0};
        for (int r = 0; r < rows_per; ++r) {
            const int q = i * rows_per + r;
            const int64_t n_kv = n_kv0 + 7919 * i + r;   // the slots' lengths differ
            rows[q] = {i, i * rows_per, rows_per, 0};
            int32_t* st = &steps[(size_t) q * k::kStepCount];
            st[k::kStepPos] = (int32_t) (n_kv - 1);
            st[k::kStepNKv] = (int32_t) n_kv;
            st[k::kStepNBid] = (int32_t) (n_kv / R);
            st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, S);
        }
    }
    k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(nslot);
    k::QsaSeg *d_rows = dalloc<k::QsaSeg>(nq), *d_segs = dalloc<k::QsaSeg>(nslot);
    int32_t* d_steps = dalloc<int32_t>(steps.size());
    float* q_idx = dalloc<float>((size_t) nq * IQ * ID);
    float* s_seg = dalloc<float>((size_t) nq * max_blocks);
    const std::vector<float> h_q = rnd((size_t) nq * IQ * ID);
    up(d_slots, slots); up(d_rows, rows); up(d_segs, segs); up(d_steps, steps); up(q_idx, h_q);
    k::QsaSegTable t;
    t.slots = d_slots; t.rows = d_rows; t.segs = d_segs; t.n_rows = nq; t.n_seg = nslot;
    cudaStream_t cs;
    ck(cudaStreamCreate(&cs), "stream");

    k::qsa_block_scores_seg(t, q_idx, d_steps, nq, max_blocks, S, s_seg, cs);
    ck(cudaStreamSynchronize(cs), "run");
    uint64_t hash = 1469598103934665603ull;   // FNV-1a over the live scores (blocks 0..n_bid of each row), in row order
    size_t live = 0;
    {
        std::vector<float> h((size_t) nq * max_blocks);
        ck(cudaMemcpy(h.data(), s_seg, h.size() * 4, cudaMemcpyDeviceToHost), "down");
        for (int q = 0; q < nq; ++q)
            for (int64_t bl = 0; bl <= steps[(size_t) q * k::kStepCount + k::kStepNBid]; ++bl, ++live) {
                uint32_t u;
                std::memcpy(&u, &h[(size_t) q * max_blocks + bl], 4);
                for (int by = 0; by < 4; ++by) { hash ^= (u >> (8 * by)) & 0xffu; hash *= 1099511628211ull; }
            }
        // the reference: relu per head of the dot in double, summed; the dead row at n_bid (+1e9 for a partial block)
        int bad = 0, checked = 0;
        for (int q = 0; q < nq; ++q) {
            const int i = q / rows_per;
            const int32_t* st = &steps[(size_t) q * k::kStepCount];
            const int64_t n_bid = st[k::kStepNBid];
            for (int64_t bl = 0; bl <= n_bid; bl += (bl + 2 >= n_bid ? 1 : 997)) {
                double ref = 0;
                for (int64_t hd = 0; hd < IQ; ++hd) {
                    double dot = 0;
                    for (int64_t d = 0; d < ID; ++d) {
                        float key;
                        if (bl == n_bid) key = h_dead[i][(size_t) d];
                        else { const uint32_t u = (uint32_t) h_pooled[i][(size_t) (bl * ID + d)] << 16; std::memcpy(&key, &u, 4); }
                        dot += (double) key * h_q[(size_t) ((q * IQ + hd) * ID + d)];
                    }
                    ref += dot > 0 ? dot : 0;
                }
                if (bl == n_bid && st[k::kStepNKv] % R != 0) ref += 1e9;
                const double got = h[(size_t) q * max_blocks + bl], tol = 1e-4 * (std::abs(ref) + 1.0);
                ++checked;
                if (std::abs(got - ref) > tol && ++bad <= 5)
                    std::printf("row %d block %lld: %.6f, reference %.6f\n", q, (long long) bl, got, ref);
            }
        }
        std::printf("reference check: %d of %d scores off\n", bad, checked);
        if (bad) return 1;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, cs);
    for (int it = 0; it < iters; ++it) k::qsa_block_scores_seg(t, q_idx, d_steps, nq, max_blocks, S, s_seg, cs);
    cudaEventRecord(e1, cs);
    ck(cudaEventSynchronize(e1), "time");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / iters;
    const double bytes = (double) nslot * (n_kv0 / R) * ID * 2;   // every slot's pooled keys read once
    std::printf("qsa_block_scores_seg: %d slots x %lld cells, %d rows: %.1f us a call, %.0f GB/s of pooled keys; "
                "%zu live scores, hash %016llx\n",
                nslot, (long long) n_kv0, nq, us, bytes / us / 1e3, live, (unsigned long long) hash);
    if (argc > 5 && std::strtoull(argv[5], nullptr, 16) != hash) {
        std::printf("FAIL: expected hash %s\n", argv[5]);
        return 1;
    }
    return 0;
}
