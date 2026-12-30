#pragma once
#include <hip/hip_runtime.h>

namespace muse::vision {
// One block owns 32 queries for one head. Each 32-lane subgroup owns
// four queries, one score per lane and three output channels per query.
// Keep running softmax state in registers. Reuse LDS for keys and values.
template<int Width, int Head>
__global__ __launch_bounds__(256, 2) void flash(const float *q, const float *k, const float *v,
                                              float *out, int n, float scale) {
    static_assert(Head == 96);
    __shared__ float query[32][Head+1], kv[32][Head+1];
    int t = threadIdx.x, lane = t % 32, row = t / 32;
    int start = blockIdx.x * 32, channel = blockIdx.y * Head;
    for (int i=t; i<32*Head; i+=256) {
        int r=i/Head, c=i%Head;
        query[r][c] = start+r<n ? q[(start+r)*Width+channel+c] : 0.f;
    }
    float acc[4][3] = {}, sums[4] = {}, peaks[4] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    for (int base=0; base<n; base+=32) {
        for (int i=t; i<32*Head; i+=256) {
            int r=i/Head, c=i%Head;
            kv[r][c] = base+r<n ? k[(base+r)*Width+channel+c] : 0.f;
        }
        __syncthreads();
        float score[4] = {};
#pragma unroll 4
        for (int c=0; c<Head; ++c) {
            float key = kv[lane][c];
#pragma unroll
            for (int j=0; j<4; ++j)
                score[j] = fmaf(query[row+8*j][c], key, score[j]);
        }
        __syncthreads();
        for (int i=t; i<32*Head; i+=256) {
            int r=i/Head, c=i%Head;
            kv[r][c] = base+r<n ? v[(base+r)*Width+channel+c] : 0.f;
        }
#pragma unroll
        for (int j=0; j<4; ++j) {
            float s = (base + lane < n && isfinite(score[j])) ? score[j] * scale : -INFINITY;
            if (!isfinite(s)) s = -INFINITY;
            float mx = fmaxf(peaks[j], s);
            for (int d=16; d; d/=2) mx = fmaxf(mx,__shfl_xor(mx,d,32));
            float prev = (peaks[j] == -INFINITY || !isfinite(mx)) ? 0.0f : expf(peaks[j] - mx);
            peaks[j] = mx;
            score[j] = (s == -INFINITY || !isfinite(mx)) ? 0.0f : expf(s - mx);
            float sum = score[j];
            for (int d=16; d; d/=2) sum += __shfl_xor(sum,d,32);
            sums[j] = sums[j]*prev + sum;
#pragma unroll
            for (int z=0; z<3; ++z) acc[j][z] *= prev;
        }
        __syncthreads();
#pragma unroll 4
        for (int i=0; i<32; ++i) {
#pragma unroll
            for (int j=0; j<4; ++j) {
                float p = __shfl(score[j],i,32);
#pragma unroll
                for (int z=0; z<3; ++z)
                    acc[j][z] = fmaf(p,kv[i][lane+32*z],acc[j][z]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j=0; j<4; ++j) {
        int r = start+row+8*j;
        if (r<n) {
#pragma unroll
            for (int z=0; z<3; ++z)
                out[r*Width+channel+lane+32*z] = (sums[j] > 0.f && isfinite(sums[j])) ? (acc[j][z] / sums[j]) : 0.f;
        }
    }
}
} // namespace muse::vision
