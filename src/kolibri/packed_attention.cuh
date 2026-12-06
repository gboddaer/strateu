#pragma once
// Single-token Kolibri-1 FP16 attention. Keep the engine's KV-head-major cache:
// each row within a head is contiguous, so no cache conversion is needed.
namespace strata::kolibri::packed_attention {
constexpr int heads = 48, groups = 4, dims = 128, per = 12, tile = 8;
constexpr int tiles_per_group = (per + tile - 1) / tile;
constexpr int packed_heads = groups * tiles_per_group * tile;
#if defined(__HIPCC__)
constexpr auto wave_mask = 0xffffffffull;
#else
constexpr auto wave_mask = 0xffffffffu;
#endif

__device__ inline int slot(int first, int p, int rows, bool ring) {
    return ring ? (first + p) % rows : first + p;
}

// One wave32 per eight positions. Four queries stay in registers per lane;
// the first two shuffle stages exchange pairs of partial dots instead of
// independently reducing each dot across the entire wave.
static __global__ void score_kernel(const float* q, const __half* k, float* score,
                                    int rows, int n, int first, bool ring, float scale) {
    const int lane = threadIdx.x & 31;
    const int p0 = (blockIdx.y * 8 + threadIdx.x / 32) * 8;
    if (p0 >= n) return;
    const int g = blockIdx.x, h0 = g * per + blockIdx.z * 4;
    float4 qr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        qr[j] = reinterpret_cast<const float4*>(q)[(h0 + j) * 32 + lane];
    for (int p = p0; p < min(p0 + 8, n); ++p) {
        const size_t at = (size_t(g) * rows + slot(first, p, rows, ring)) * (dims / 2) + lane * 2;
        const auto* kh = reinterpret_cast<const __half2*>(k);
        const float2 a = __half22float2(kh[at]), b = __half22float2(kh[at + 1]);
        float d[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            d[j] = qr[j].x*a.x + qr[j].y*a.y + qr[j].z*b.x + qr[j].w*b.y;
        const int upper = lane >> 4, pair = (lane >> 3) & 1;
        float x = d[upper * 2] + __shfl_xor_sync(wave_mask, d[(1-upper)*2], 16, 32);
        float y = d[upper * 2 + 1] + __shfl_xor_sync(wave_mask, d[(1-upper)*2+1], 16, 32);
        float z = (pair ? y : x) + __shfl_xor_sync(wave_mask, pair ? x : y, 8, 32);
#pragma unroll
        for (int off = 4; off; off >>= 1) z += __shfl_xor_sync(wave_mask, z, off, 32);
        if ((lane & 7) == 0) score[size_t(h0 + upper*2 + pair)*n + p] = z * scale;
    }
}

static __global__ void softmax_kernel(const float* score, float* packed, int n) {
    const int h = blockIdx.x, t = threadIdx.x;
    const float* src = score + size_t(h) * n;
    __shared__ float sm[256];
    float v = -INFINITY;
    for (int p=t; p<n; p+=256) v=fmaxf(v,src[p]);
    sm[t]=v; __syncthreads();
    for (int d=128; d; d>>=1) { if(t<d) sm[t]=fmaxf(sm[t],sm[t+d]); __syncthreads(); }
    const float mx=sm[0]; __syncthreads();
    v=0;
    for (int p=t; p<n; p+=256) v+=expf(src[p]-mx);
    sm[t]=v; __syncthreads();
    for (int d=128; d; d>>=1) { if(t<d) sm[t]+=sm[t+d]; __syncthreads(); }
    const float inv=1.f/sm[0];
    const int j=h%per;
    float* dst=packed+(size_t(h/per*tiles_per_group+j/tile)*n)*tile+j%tile;
    for (int p=t; p<n; p+=256) dst[size_t(p)*tile]=expf(src[p]-mx)*inv;
}

static __global__ void value_kernel(const __half* v, const float* packed, float* out,
                                    int rows, int n, int first, bool ring) {
    constexpr int shares=16;
    const int lane=threadIdx.x%32, share=threadIdx.x/32;
    const int g=blockIdx.x/4, d=blockIdx.x%4*32+lane, tile_id=blockIdx.y;
    const int live=tile_id ? per-tile : tile;
    const float* wp=packed+size_t(g*tiles_per_group+tile_id)*n*tile;
    const __half* vp=v+size_t(g)*rows*dims+d;
    float acc[tile]={};
    // First eight lanes load adjacent weights and broadcast; inactive tail
    // heads in the second tile never read padding.
    for (int p=share; p<n; p+=shares) {
        const float w=lane<live ? wp[size_t(p)*tile+lane] : 0.f;
        const float val=__half2float(vp[size_t(slot(first,p,rows,ring))*dims]);
#pragma unroll
        for (int j=0; j<tile; ++j) acc[j]+=__shfl_sync(wave_mask,w,j,32)*val;
    }
    __shared__ float partials[tile][shares][32];
#pragma unroll
    for (int j=0; j<tile; ++j) partials[j][share][lane]=acc[j];
    __syncthreads();
    if(share>=live) return;
    float total=0;
    for (int j=0; j<shares; ++j) total+=partials[share][j][lane];
    out[(g*per+tile_id*tile+share)*dims+d]=total;
}

#if defined(__HIPCC__)
using Stream = hipStream_t;
#else
using Stream = cudaStream_t;
#endif
inline void launch(const float* q, const __half* k, const __half* v, float* score, float* packed,
                   float* out, int rows, int n, int first, bool ring, float scale, Stream stream) {
    score_kernel<<<dim3(groups,(n+63)/64,per/4),256,0,stream>>>(q,k,score,rows,n,first,ring,scale);
    softmax_kernel<<<heads,256,0,stream>>>(score,packed,n);
    value_kernel<<<dim3(groups*4,tiles_per_group),512,0,stream>>>(v,packed,out,rows,n,first,ring);
}
} // namespace strata::kolibri::packed_attention
