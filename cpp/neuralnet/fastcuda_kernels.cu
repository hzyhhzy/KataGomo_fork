#include "fastcuda_engine.h"
#include "fastcuda_matmul.h"
#include "activations.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace fc {

namespace {

void checkCuda(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(
      std::string("FastCUDA CUDA error at ") + file + ":" + std::to_string(line) +
      ": " + cudaGetErrorString(err));
  }
}

void checkLt(cublasStatus_t st, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
      std::string("FastCUDA cuBLASLt error at ") + file + ":" + std::to_string(line) +
      ": status=" + std::to_string((int)st));
  }
}

#define FC_CHECK_CUDA(x) checkCuda((x), __FILE__, __LINE__)
#define FC_CHECK_LT(x)   checkLt((x), __FILE__, __LINE__)

// Measure the same workload without graph capture when replay is disabled.
template<typename Fn>
float timeDirect(cudaStream_t stream, cudaEvent_t e0, cudaEvent_t e1, int reps, Fn&& run) {
  run();
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  FC_CHECK_CUDA(cudaEventRecord(e0, stream));
  for (int r = 0; r < reps; r++) run();
  FC_CHECK_CUDA(cudaEventRecord(e1, stream));
  FC_CHECK_CUDA(cudaEventSynchronize(e1));
  float ms = 0.0f;
  FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
  return ms;
}


inline cudaError_t fcGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph) {
#if CUDART_VERSION >= 12000
  return cudaGraphInstantiate(exec, graph, 0);
#else
  return cudaGraphInstantiate(exec, graph, nullptr, nullptr, 0);
#endif
}

// ============================================================================
// Common Device Helpers (SM 8.6 Ampere, SM 8.9 Ada, SM 12.0 Blackwell)
// ============================================================================

__device__ __forceinline__ size_t swz_scale_off(int row, int kb, int K_sb) {
  int r_tile = row >> 7;
  int r_in   = row & 127;
  int r_grp  = r_in >> 5;
  int r_loc  = r_in & 31;
  int k_tile = kb >> 2;
  int k_in   = kb & 3;
  return ((size_t)r_tile * K_sb + k_tile) * 512 + (r_loc * 4 + r_grp) * 4 + k_in;
}

__device__ __forceinline__ uint8_t amax_to_e8m0(float amax, float& inv_scale) {
  float v = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
  int bits = __float_as_int(v);
  int e8 = min(max((bits + 0x007FFFFF) >> 23, 1), 254);
  inv_scale = __int_as_float((254 - e8) << 23);
  return (uint8_t)e8;
}

__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint16_t float2_to_fp8x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t packE4M3x4(half2 a, half2 b) {
  uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ int8_t float_to_int8_sym(float x) {
  int v = __float2int_rn(fminf(fmaxf(x, -127.0f), 127.0f));
  return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t packNormalizedS8x4(float a, float b, float c, float d) {
  // These activations have already been normalized to [-127,127].
  // At 1.5 * 2^23 the spacing is exactly one on both sides. The low
  // byte holds the rounded signed integer, allowing scale+bias to fuse.
  constexpr float bias = 12582912.0f;
  uint32_t r0 = __float_as_uint(a + bias);
  uint32_t r1 = __float_as_uint(b + bias);
  uint32_t r2 = __float_as_uint(c + bias);
  uint32_t r3 = __float_as_uint(d + bias);
  uint32_t lo, hi, res;
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(r0), "r"(r1));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(r2), "r"(r3));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(res) : "r"(lo), "r"(hi));
  return res;
}

__device__ __forceinline__ void transpose4x4_q4_active(
  uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int q4, uint32_t mask
) {
  uint32_t s0 = __shfl_xor_sync(mask, (q4 & 1) ? v0 : v1, 1);
  if (q4 & 1) v0 = s0; else v1 = s0;
  uint32_t s2 = __shfl_xor_sync(mask, (q4 & 1) ? v2 : v3, 1);
  if (q4 & 1) v2 = s2; else v3 = s2;
  uint32_t t0 = __shfl_xor_sync(mask, (q4 & 2) ? v0 : v2, 2);
  if (q4 & 2) v0 = t0; else v2 = t0;
  uint32_t t1 = __shfl_xor_sync(mask, (q4 & 2) ? v1 : v3, 2);
  if (q4 & 2) v1 = t1; else v3 = t1;
}

__device__ __forceinline__ void mma_f16_16816(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(d[0]), "+r"(d[1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_s8_16832(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
__device__ __forceinline__ uint32_t fast_exp2_f16x2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
#endif

__device__ __forceinline__ float fast_tanh(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float2 fast_tanh2_opt(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  __half2 h = __floats2half2_rn(a, b);
  uint32_t u = *reinterpret_cast<uint32_t*>(&h), y;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(y) : "r"(u));
  return __half22float2(*reinterpret_cast<__half2*>(&y));
#else
  return make_float2(fast_tanh(a), fast_tanh(b));
#endif
}

__device__ __forceinline__ uint32_t packS8HalfPairs(half2 a, half2 b, half2 inv) {
  half2 bias = __float2half2_rn(1536.0f);
  half2 x = __hfma2(a, inv, bias);
  half2 y = __hfma2(b, inv, bias);
  return __byte_perm(*reinterpret_cast<uint32_t*>(&x), *reinterpret_cast<uint32_t*>(&y), 0x6420);
}

__device__ __forceinline__ float fast_rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __float22half2_rn(make_float2(a, b));
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t apply_rope_fp16x2(uint32_t v_u, uint32_t cs_u) {
  uint32_t aa, bb_sw, sc;
  asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(aa) : "r"(v_u));
  asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(bb_sw) : "r"(v_u));
  asm("prmt.b32 %0, %1, %1, 0x1032;" : "=r"(sc) : "r"(cs_u));
  bb_sw ^= 0x00008000u;
  __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&aa), *reinterpret_cast<const __half2*>(&cs_u));
  r = __hfma2(*reinterpret_cast<const __half2*>(&bb_sw), *reinterpret_cast<const __half2*>(&sc), r);
  return *reinterpret_cast<uint32_t*>(&r);
}

// A row spans four 16-byte chunks. ldmatrix reads the same chunk
// from eight consecutive rows. Row parity selects the half of the
// shared-memory banks, and the next two bits permute chunks within
// that half. Use the same permutation on the staging and read sides.
__device__ __forceinline__ int bankXor64(int row) {
  return (row >> 1) & 3;
}

__device__ __forceinline__ int swz_off32(int row, int col_half) {
  int chunk = col_half >> 3;
  int swz_chunk = chunk ^ bankXor64(row);
  return (row << 5) | (swz_chunk << 3) | (col_half & 7);
}

__device__ __forceinline__ float apply_activation(float x, int act) {
  if (act == ACTIVATION_SILU) {
    float h = 0.5f * x;
    return fmaf(h, fast_tanh(h), h);
  } else if (act == ACTIVATION_RELU) {
    return fmaxf(x, 0.0f);
  } else if (act == ACTIVATION_MISH) {
    if (x >= 16.0f) return x;
    if (x <= -16.0f) return 0.0f;
    float u = __expf(x);
    float t = fmaf(u, u, 2.0f * u);
    return x * (t / (t + 2.0f));
  } else if (act == ACTIVATION_MISH_SCALE8) {
    if (x >= 2.5f) return x;
    if (x <= -2.5f) return 0.0f;
    float u = __expf(x * 8.0f);
    float t = fmaf(u, u, 2.0f * u);
    return x * (t / (t + 2.0f));
  }
  return x;
}

// ============================================================================
// Setup Kernel: GPU-side Per-Channel Symmetric INT8 Weight Packing (Zero Calib)
// ============================================================================

// One 32-channel head is a 4x4 matrix of half2 pairs. A lane owning
// (2*l, 2*l+8, 2*l+16, 2*l+24) can write it in one vector store. This
// permutation is its own inverse and never separates a rotary pair.
__host__ __device__ constexpr int laneOrder32(int c) {
  return (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2);
}

enum class WeightLayout { Projection, Qkv, DualFfn, Fp8Out, Fp8Down, Fp8Ug, FittedFp8Down };

// Only used when packing TF2 Down. Try a mantissa interval, starting
// from the safe power-of-two scale. Each warp evaluates two candidates.
// The inverse gain can only decrease, preserving the FP16 accumulation
// bound. No calibration data or runtime scan of activations is needed.
__device__ __forceinline__ float fitDownScale(const float* w, int K, float step, float* scratch) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float bestError = FLT_MAX;
  float bestStep = step;
  for(int trial = warp; trial < 16; trial += 8) {
    const float scale = step * (1.0f + trial / 16.0f);
    float err = 0.0f;
    for(int j = lane; j < K; j += 32) {
      const uint8_t q = float_to_fp8_e4m3(w[j] / scale);
      const float restored = __half2float(__nv_cvt_fp8_to_halfraw(q,__NV_E4M3));
      const float diff = w[j] - scale * restored;
      err = fmaf(diff,diff,err);
    }
    for(int i = 16; i > 0; i >>= 1)
      err += __shfl_xor_sync(0xffffffff,err,i);
    if(err < bestError) {
      bestError = err;
      bestStep = scale;
    }
  }
  __syncthreads();
  if(lane == 0) {
    scratch[warp] = bestError;
    scratch[warp + 8] = bestStep;
  }
  __syncthreads();
  int winner = 0;
  #pragma unroll
  for(int i = 1; i < 8; i++)
    if(scratch[i] < scratch[winner])
      winner = i;
  return scratch[winner + 8];
}

__global__ void packWeight8BitKernel(
  const float* __restrict__ W,
  int8_t* __restrict__ W_q,
  float* __restrict__ W_s,
  int N, int K, WeightLayout layout
) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= N) return;

  __shared__ float smem_max[16];
  // Reorder the FP32 source rows once, keeping each per-channel scale
  // next to its matching INT8 row. No extra device buffers are needed.
  int srcRow = laneOrder32(row);
  if (layout == WeightLayout::Qkv) {
    // Q is read as an MMA A fragment, and V cancels the PV output lane
    // permutation. Only K needs the regular projection packing.
    if (row < K || row >= 2 * K) srcRow = row;
  } else if (layout == WeightLayout::DualFfn || layout == WeightLayout::Fp8Ug) {
    // Interleave 64 up rows with their corresponding 64 gate rows.
    srcRow = (row / 128) * 64 + ((row / 64) % 2) * (N / 2) + laneOrder32(row % 64);
  }
  const float* rowPtr = W + (size_t)srcRow * K;
  float mx = 0.0f;
  for (int k = tid; k < K; k += blockDim.x) {
    mx = fmaxf(mx, fabsf(rowPtr[k]));
  }
  mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
  if ((tid & 31) == 0) smem_max[tid >> 5] = mx;
  __syncthreads();

  float rowMax = smem_max[0];
  for (int w = 1; w < (blockDim.x >> 5); w++) rowMax = fmaxf(rowMax, smem_max[w]);
  if (layout == WeightLayout::Fp8Out || layout == WeightLayout::Fp8Down ||
      layout == WeightLayout::Fp8Ug || layout == WeightLayout::FittedFp8Down) {
    // Bound the sum of absolute products for half accumulation. With a
    // nominal L1 norm <= 128, even |A| = 448 leaves headroom for rounding.
    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) sum += fabsf(rowPtr[k]);
    #pragma unroll
    for (int n = 16; n > 0; n >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, n);
    __syncthreads();
    if ((tid & 31) == 0) smem_max[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); w++) sum += smem_max[w];
    float limit = 128.0f / fmaxf(sum, 1e-12f);
    float inv = fminf(1024.0f, __int_as_float(__float_as_int(limit) & 0x7f800000));
    if (layout == WeightLayout::FittedFp8Down)
      inv = 1.0f / fitDownScale(rowPtr,K,1.0f / inv,smem_max);
    // Undo the fixed activation gains used before E4M3 conversion.
    const float gainInv = layout == WeightLayout::Fp8Out ? 0.125f :
                          layout == WeightLayout::Fp8Ug ? 0.0625f : 1.0f;
    if (tid == 0) W_s[row] = gainInv / inv;
    auto* dst = reinterpret_cast<uint8_t*>(W_q) + (size_t)row * K;
    for (int k = tid; k < K; k += blockDim.x)
      dst[k] = float_to_fp8_e4m3(rowPtr[k] * inv);
    return;
  }

  float scale = fmaxf(rowMax, 1e-12f) * (1.0f / 127.0f);
  float inv_s = 1.0f / scale;
  if (tid == 0) W_s[row] = scale;

  int8_t* dstPtr = W_q + (size_t)row * K;
  for (int k = tid; k < K; k += blockDim.x) {
    dstPtr[k] = float_to_int8_sym(rowPtr[k] * inv_s);
  }
}

__global__ void packWeightMxfp8Kernel(
  const float* __restrict__ W,
  uint8_t* __restrict__ W_q,
  uint8_t* __restrict__ W_s,
  int N, int K
) {
  const int warpIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int K_blk = K >> 5;
  const int K_sb = K >> 7;
  const int totalWarps = N * K_blk;
  if (warpIdx >= totalWarps) return;

  const int row = warpIdx / K_blk;
  const int kb = warpIdx - row * K_blk;
  const float v = W[(size_t)row * K + kb * 32 + lane];

  float amax = fabsf(v);
  amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(amax)));

  float inv_s = 0.0f;
  uint8_t e8 = amax_to_e8m0(amax, inv_s);
  W_q[(size_t)row * K + kb * 32 + lane] = float_to_fp8_e4m3(v * inv_s);
  if (lane == 0) {
    W_s[swz_scale_off(row, kb, K_sb)] = e8;
  }
}

// ============================================================================
// Mask Extraction Kernel (19x19, S=361, MASK_WORDS=12)
// ============================================================================

template<bool INPUT_NHWC>
__global__ void __launch_bounds__(256, 4)
extractMask19Kernel(
  const float* __restrict__ spatialIn,
  uint8_t* __restrict__ maskU8,      // [Mp_alloc]
  uint32_t* __restrict__ maskBits,   // [B * 12]
  float* __restrict__ maskSum,       // [B]
  int B
) {
  constexpr int S = 361;
  constexpr int MASK_WORDS = 12;
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int warpCnt = 0;
  #pragma unroll
  for (int base = 0, wBase = 0; base < S; base += 256, wBase += 8) {
    const int xy = base + tid;
    bool valid = false;
    if (xy < S) {
      float mv;
      if constexpr (INPUT_NHWC) {
        mv = spatialIn[((size_t)b * S + xy) * 22];
      } else {
        mv = spatialIn[((size_t)b * 22) * S + xy];
      }
      valid = (mv > 0.5f);
      maskU8[(size_t)b * S + xy] = valid ? 1u : 0u;
    }
    uint32_t wbits = __ballot_sync(0xffffffff, valid);
    if (lane == 0 && (wBase + warp) < MASK_WORDS) {
      maskBits[(size_t)b * MASK_WORDS + wBase + warp] = wbits;
      warpCnt += __popc(wbits);
    }
  }

  __shared__ int s_cnt[8];
  if (lane == 0) s_cnt[warp] = warpCnt;
  __syncthreads();
  if (tid == 0) {
    int total = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] +
                s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
    maskSum[b] = fmaxf((float)total, 1.0f);
  }
}

// ============================================================================
// Stem Pack Kernels: 3x3x22 spatial (198) + 19 global + 7 zero -> [Mp, 224] FP16
// ============================================================================

template<bool INPUT_NHWC, bool HAS_MASK>
__global__ void __launch_bounds__(128, 4)
stemPack19Kernel(
  const float* __restrict__ spatialIn,
  const float* __restrict__ globalIn,
  const uint8_t* __restrict__ maskU8,
  half* __restrict__ stemX,
  int B, int Mp
) {
  constexpr int BOARD_LEN = 19;
  constexpr int S = 361;
  constexpr int K_STEM = 224;
  const int row = blockIdx.x;
  const int t = threadIdx.x; // 0..111 active -> k = 2*t, 2*t+1
  if (row >= Mp || t >= 112) return;
  const int k = t * 2;
  const int M = B * S;

  float v0 = 0.0f, v1 = 0.0f;
  bool live = (row < M);
  if constexpr (HAS_MASK) {
    if (live && maskU8[row] == 0) live = false;
  }
  if (live) {
    const int b = row / S;
    const int xy = row - b * S;
    if (t < 99) {
      const int pIdx = t / 11;
      const int ic = (t - pIdx * 11) * 2;
      const int ky = pIdx / 3;
      const int kx = pIdx - ky * 3;
      const int y = xy / BOARD_LEN;
      const int x = xy - y * BOARD_LEN;
      const int ny = y + ky - 1;
      const int nx = x + kx - 1;
      if ((unsigned)ny < (unsigned)BOARD_LEN && (unsigned)nx < (unsigned)BOARD_LEN) {
        const int nxy = ny * BOARD_LEN + nx;
        if constexpr (INPUT_NHWC) {
          const float2 f = *reinterpret_cast<const float2*>(
            spatialIn + ((size_t)b * S + nxy) * 22 + ic);
          v0 = f.x; v1 = f.y;
        } else {
          v0 = spatialIn[((size_t)b * 22 + ic) * S + nxy];
          v1 = spatialIn[((size_t)b * 22 + ic + 1) * S + nxy];
        }
      }
    } else if (k < 217) {
      const int g0 = k - 198;
      v0 = globalIn[(size_t)b * 19 + g0];
      if (g0 + 1 < 19) v1 = globalIn[(size_t)b * 19 + g0 + 1];
    }
  }
  *reinterpret_cast<__half2*>(stemX + (size_t)row * K_STEM + k) = __floats2half2_rn(v0, v1);
}

// SMEM-board 128-bit coalesced StemPack for 19x19 NHWC (both exact and masked!)
template<int SPLITS, bool HAS_MASK = false>
__global__ void __launch_bounds__(256, 4)
stemPack19SmemKernel(
  const float* __restrict__ spatialIn,
  const float* __restrict__ globalIn,
  const uint8_t* __restrict__ maskU8,
  half* __restrict__ stemX,
  int B, int Mp
) {
  constexpr int BOARD_LEN = 19;
  constexpr int S = 361;
  constexpr int BP = 21;
  constexpr int K_STEM = 224;
  const int b = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;

  if (b >= B) {
    if (split == 0) {
      const int M = B * S;
      const int totalVec = (Mp - M) * (K_STEM / 8);
      for (int i = tid; i < totalVec; i += 256) {
        *reinterpret_cast<uint4*>(stemX + (size_t)M * K_STEM + (size_t)i * 8) = make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }

  __shared__ __align__(16) half sBoard[BP * BP * 22];
  __shared__ __align__(16) half sGlob[32]; // sGlob[6..24] = global[0..18], rest 0

  for (int i = tid; i < BP * 11; i += 256) {
    int c = i / 11, p = i - c * 11;
    *reinterpret_cast<__half2*>(sBoard + (0 * BP + c) * 22 + p * 2) = __float2half2_rn(0.0f);
    *reinterpret_cast<__half2*>(sBoard + ((BP - 1) * BP + c) * 22 + p * 2) = __float2half2_rn(0.0f);
    *reinterpret_cast<__half2*>(sBoard + (c * BP + 0) * 22 + p * 2) = __float2half2_rn(0.0f);
    *reinterpret_cast<__half2*>(sBoard + (c * BP + (BP - 1)) * 22 + p * 2) = __float2half2_rn(0.0f);
  }
  if (tid < 32) {
    int g = tid - 6;
    sGlob[tid] = (g >= 0 && g < 19) ? __float2half_rn(globalIn[(size_t)b * 19 + g]) : __float2half(0.0f);
  }

  const float* spBase = spatialIn + (size_t)b * S * 22;
  constexpr int TOTAL_PAIRS = S * 11;
  for (int i = tid; i < TOTAL_PAIRS; i += 256) {
    int xy = i / 11;
    int pair = i - xy * 11;
    int y = xy / BOARD_LEN;
    int x = xy - y * BOARD_LEN;
    float2 f = *reinterpret_cast<const float2*>(spBase + (size_t)i * 2);
    *reinterpret_cast<__half2*>(sBoard + ((y + 1) * BP + (x + 1)) * 22 + pair * 2) = __floats2half2_rn(f.x, f.y);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane >= 28) return; // 28 * 8 = 224
  const int k0 = lane * 8;
  int off[8];
  if (lane < 24) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      int k = k0 + j;
      int pIdx = k / 22;
      int ic = k - pIdx * 22;
      int ky = pIdx / 3;
      int kx = pIdx - ky * 3;
      off[j] = (ky * BP + kx) * 22 + ic;
    }
  }
  uint4 gVec = make_uint4(0, 0, 0, 0);
  if (lane >= 25) {
    // lane 25 -> k0=200 -> sGlob[8..15]; lane 26 -> k0=208 -> sGlob[16..23]; lane 27 -> k0=216 -> sGlob[24..31]
    gVec = *reinterpret_cast<const uint4*>(sGlob + (k0 - 192));
  }
  half g0 = sGlob[6], g1 = sGlob[7];

  constexpr int ROWS_PER_SPLIT = (S + SPLITS - 1) / SPLITS;
  const int xyStart = split * ROWS_PER_SPLIT;
  const int xyEnd = min(S, xyStart + ROWS_PER_SPLIT);
  for (int xy = xyStart + warp; xy < xyEnd; xy += 8) {
    if constexpr (HAS_MASK) {
      if (maskU8[(size_t)b * S + xy] == 0) {
        *reinterpret_cast<uint4*>(stemX + ((size_t)b * S + xy) * K_STEM + k0) = make_uint4(0, 0, 0, 0);
        continue;
      }
    }
    const int y = xy / BOARD_LEN;
    const int x = xy - y * BOARD_LEN;
    const half* base = sBoard + (y * BP + x) * 22;
    uint4 outVec;
    if (lane < 24) {
      half out8[8];
      #pragma unroll
      for (int j = 0; j < 8; j++) out8[j] = base[off[j]];
      outVec = *reinterpret_cast<const uint4*>(out8);
    } else if (lane == 24) {
      const half* p8 = base + (2 * BP + 2) * 22;
      half out8[8] = {p8[16], p8[17], p8[18], p8[19], p8[20], p8[21], g0, g1};
      outVec = *reinterpret_cast<const uint4*>(out8);
    } else {
      outVec = gVec;
    }
    *reinterpret_cast<uint4*>(stemX + ((size_t)b * S + xy) * K_STEM + k0) = outVec;
  }
}

// ============================================================================
// Outer NBT3 ScaleBias + Activation -> INT8 or FP16 (Warp-per-row, 0 SMEM!)
// ============================================================================

template<int C_DIM, bool HAS_MASK>
__global__ void __launch_bounds__(256, 4)
scaleBiasActInt8WarpKernel(
  const half* __restrict__ X,
  const uint8_t* __restrict__ maskU8,
  const float* __restrict__ scale,
  const float* __restrict__ bias,
  int8_t* __restrict__ Y_q,
  float* __restrict__ rowScale,
  int M, int Mp_alloc, int act
) {
  constexpr int VECS = (C_DIM + 127) / 128; // 6 (768) or 3 (384)
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp_alloc) return;

  int8_t* dst = Y_q + (size_t)row * C_DIM;
  bool zeroRow = (row >= M);
  if constexpr (HAS_MASK) {
    if (!zeroRow && maskU8[row] == 0) zeroRow = true;
  }
  if (zeroRow) {
    #pragma unroll
    for (int v = 0; v < VECS; v++)
      if ((v * 32 + lane) * 4 < C_DIM) *reinterpret_cast<uint32_t*>(dst + (v * 32 + lane) * 4) = 0u;
    if (lane == 0) rowScale[row] = 0.0f;
    return;
  }

  const half* src = X + (size_t)row * C_DIM;
  float vals[VECS][4];
  float mx = 0.0f;
  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    if ((v * 32 + lane) * 4 >= C_DIM) continue;
    int c = (v * 32 + lane) * 4;
    uint2 hraw = *reinterpret_cast<const uint2*>(src + c);
    float4 sv = __ldg(reinterpret_cast<const float4*>(scale + c));
    float4 bv = __ldg(reinterpret_cast<const float4*>(bias + c));
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&hraw.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&hraw.y));
    float y0 = apply_activation(fmaf(a.x, sv.x, bv.x), act);
    float y1 = apply_activation(fmaf(a.y, sv.y, bv.y), act);
    float y2 = apply_activation(fmaf(b.x, sv.z, bv.z), act);
    float y3 = apply_activation(fmaf(b.y, sv.w, bv.w), act);
    vals[v][0] = y0; vals[v][1] = y1; vals[v][2] = y2; vals[v][3] = y3;
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
  }
  mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));

  float mxC = fmaxf(mx, 1e-12f);
  float sc = mxC * (1.0f / 127.0f);
  float inv_s = 127.0f * fast_rcp(mxC);
  if (lane == 0) rowScale[row] = sc;

  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    if ((v * 32 + lane) * 4 >= C_DIM) continue;
    *reinterpret_cast<uint32_t*>(dst + (v * 32 + lane) * 4) =
      packNormalizedS8x4(vals[v][0]*inv_s, vals[v][1]*inv_s, vals[v][2]*inv_s, vals[v][3]*inv_s);
  }
}

template<int C_DIM, bool HAS_MASK>
__global__ void __launch_bounds__(256, 4)
scaleBiasActFp16WarpKernel(
  const half* __restrict__ X,
  const uint8_t* __restrict__ maskU8,
  const float* __restrict__ scale,
  const float* __restrict__ bias,
  half* __restrict__ Y,
  int M, int Mp, int act
) {
  constexpr int VECS = C_DIM / 128; // 6 (768) or 3 (384)
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp) return;

  half* dst = Y + (size_t)row * C_DIM;
  bool zeroRow = (row >= M);
  if constexpr (HAS_MASK) {
    if (!zeroRow && maskU8[row] == 0) zeroRow = true;
  }
  if (zeroRow) {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      *reinterpret_cast<uint2*>(dst + (v * 32 + lane) * 4) = make_uint2(0u, 0u);
    }
    return;
  }

  const half* src = X + (size_t)row * C_DIM;
  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    int c = (v * 32 + lane) * 4;
    uint2 hraw = *reinterpret_cast<const uint2*>(src + c);
    float4 sv = __ldg(reinterpret_cast<const float4*>(scale + c));
    float4 bv = __ldg(reinterpret_cast<const float4*>(bias + c));
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&hraw.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&hraw.y));
    float o0 = apply_activation(fmaf(a.x, sv.x, bv.x), act);
    float o1 = apply_activation(fmaf(a.y, sv.y, bv.y), act);
    float o2 = apply_activation(fmaf(b.x, sv.z, bv.z), act);
    float o3 = apply_activation(fmaf(b.y, sv.w, bv.w), act);
    *reinterpret_cast<uint2*>(dst + c) = make_uint2(pack_h2(o0, o1), pack_h2(o2, o3));
  }
}

// ============================================================================
// Single-Pass Warp-Per-Row RMSNorm(384) -> INT8 (8 rows/CTA, 0 SMEM, 0 sync)
// ============================================================================

// Each warp reads one residual row and produces a per-token INT8 row.
// The fused epilogue supplies the same row from shared memory.
template<int C_DIM, bool FP8 = false, int LANES = 32, bool Rotate = false, bool Variable = false>
__device__ __forceinline__ void rmsnorm8BitRow(
  const half* src, const half* gamma, int8_t* Y, float* rowScale, int row, int M, float eps, int channels = C_DIM
) {
  // Three 4-element vectors per lane at widths 96 and 192. A subgroup
  // can finish in padding while its neighbors still reduce valid rows.
  static_assert(C_DIM % (4*LANES) == 0 && !(Variable && FP8));
  // For a runtime width, C_DIM bounds the registers in a warp. Zero
  // invalid lanes instead of dropping out of a butterfly or reduction.
  constexpr int VECS = C_DIM / (4*LANES);
  const unsigned group = (0xffffffffu >> (32-LANES)) << (threadIdx.x & (32-LANES));
  const int lane = threadIdx.x % LANES;
  int8_t* dst = Y + (size_t)row * channels;
  if (row >= M) {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      const int col = (v * LANES + lane) * 4;
      if (!Variable || col < channels)
        *reinterpret_cast<uint32_t*>(dst + col) = 0u;
    }
    if (!FP8 && lane == 0) rowScale[row] = 0.0f;
    return;
  }

  float vals[VECS][4];
  float ss = 0.0f;
  float mx = 0.0f;
  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    const int col = (v * LANES + lane) * 4;
    uint2 raw = (!Variable || col < channels) ? *reinterpret_cast<const uint2*>(src + col) : make_uint2(0,0);
    float2 a  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 b  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    if constexpr (FP8) {
      ss += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
      vals[v][0] = a.x; vals[v][1] = a.y; vals[v][2] = b.x; vals[v][3] = b.y;
      continue;
    }
    uint2 graw = (!Variable || col < channels) ? __ldg(reinterpret_cast<const uint2*>(gamma + col)) : make_uint2(0,0);
    float2 ga = __half22float2(*reinterpret_cast<const half2*>(&graw.x));
    float2 gb = __half22float2(*reinterpret_cast<const half2*>(&graw.y));
    ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
    float y0 = a.x * ga.x, y1 = a.y * ga.y, y2 = b.x * gb.x, y3 = b.y * gb.y;
    if constexpr (Rotate) {
      // The matching weight rows and gamma were prepared by rotateInputs.
      // Each lane owns four consecutive channels. Adjacent lanes finish
      // the last butterfly without a second pass over the activations.
      static_assert(!FP8 && LANES >= 2);
      const float a0 = y0+y1, a1 = y0-y1, a2 = y2+y3, a3 = y2-y3;
      y0 = a0+a2; y1 = a1+a3; y2 = a0-a2; y3 = a1-a3;
      const float sign = (lane & 1) ? -1.0f : 1.0f;
      y0 = __shfl_xor_sync(group,y0,1,LANES) + sign*y0;
      y1 = __shfl_xor_sync(group,y1,1,LANES) + sign*y1;
      y2 = __shfl_xor_sync(group,y2,1,LANES) + sign*y2;
      y3 = __shfl_xor_sync(group,y3,1,LANES) + sign*y3;
    }
    vals[v][0] = y0; vals[v][1] = y1; vals[v][2] = y2; vals[v][3] = y3;
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
  }
  #pragma unroll
  for (int i = LANES / 2; i > 0; i >>= 1) {
    ss += __shfl_xor_sync(group,ss,i,LANES);
    if constexpr (LANES != 32 && !FP8)
      mx = fmaxf(mx,__shfl_xor_sync(group,mx,i,LANES));
  }
  if constexpr (FP8) {
    // Gamma has already been folded into both FFN matrices.
    const float scale = 16.0f * rsqrtf(ss * (1.0f / (float)channels) + eps);
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      uint32_t lo = float2_to_fp8x2(vals[v][0] * scale, vals[v][1] * scale);
      uint32_t hi = float2_to_fp8x2(vals[v][2] * scale, vals[v][3] * scale);
      *reinterpret_cast<uint32_t*>(dst + (v * LANES + lane) * 4) = __byte_perm(lo, hi, 0x5410);
    }
    return;
  }
  if constexpr (LANES == 32)
    mx = __uint_as_float(__reduce_max_sync(group, __float_as_uint(mx)));

  float rstd = rsqrtf(ss * (1.0f / (float)channels) + eps);
  float mxC = fmaxf(mx * rstd, 1e-12f);
  float sc = mxC * (1.0f / 127.0f);
  float inv_s = (127.0f * fast_rcp(mxC)) * rstd;
  if (lane == 0) rowScale[row] = sc;

  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    const int col = (v * LANES + lane) * 4;
    if (!Variable || col < channels)
      *reinterpret_cast<uint32_t*>(dst + col) =
        packNormalizedS8x4(vals[v][0]*inv_s, vals[v][1]*inv_s, vals[v][2]*inv_s, vals[v][3]*inv_s);
  }
}

template<int C_DIM, bool FP8 = false, int LANES = 32, bool Rotate = false>
__global__ void __launch_bounds__(256, 4)
rmsnorm8BitWarpKernel(
  const half* __restrict__ X,
  const half* __restrict__ gamma,
  int8_t* __restrict__ Y,
  float* __restrict__ rowScale,
  int M, int Mp_alloc, float eps
) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / LANES;
  if (row >= Mp_alloc) return;
  rmsnorm8BitRow<C_DIM, FP8, LANES, Rotate>(X + (size_t)row * C_DIM, gamma, Y, rowScale, row, M, eps);
}

// ============================================================================
// Ultra-Fast Single-Pass Warp-Per-Row FP16 [Mp, K] -> INT8 [Mp, K] + rowScale
// Zero SMEM, zero __syncthreads(), vectorized LDG + FP16 __habs2/__hmax2!
// ============================================================================

template<int K_DIM>
__global__ void __launch_bounds__(256, 4)
fp16ToInt8RowQuantKernel(
  const half* __restrict__ X,
  int8_t* __restrict__ Y,
  float* __restrict__ rowScale,
  int M, int Mp_alloc
) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp_alloc) return;

  int8_t* dstRow = Y + (size_t)row * K_DIM;
  if constexpr (K_DIM == 1152) {
    // 1152 = 4 * 256 + 128 -> 4x 128-bit uint4 + 1x 64-bit uint2 per lane (36 halves/lane!)
    if (row >= M) {
      #pragma unroll
      for (int v = 0; v < 4; v++) *reinterpret_cast<uint2*>(dstRow + (v * 32 + lane) * 8) = make_uint2(0, 0);
      *reinterpret_cast<uint32_t*>(dstRow + 1024 + lane * 4) = 0u;
      if (lane == 0) rowScale[row] = 0.0f;
      return;
    }
    const half* srcRow = X + (size_t)row * K_DIM;
    uint4 r8[4];
    __half2 hmx = __float2half2_rn(0.0f);
    #pragma unroll
    for (int v = 0; v < 4; v++) {
      r8[v] = *reinterpret_cast<const uint4*>(srcRow + (v * 32 + lane) * 8);
      __half2 a = __habs2(*reinterpret_cast<const __half2*>(&r8[v].x));
      __half2 b = __habs2(*reinterpret_cast<const __half2*>(&r8[v].y));
      __half2 c = __habs2(*reinterpret_cast<const __half2*>(&r8[v].z));
      __half2 d = __habs2(*reinterpret_cast<const __half2*>(&r8[v].w));
      hmx = __hmax2(hmx, __hmax2(__hmax2(a, b), __hmax2(c, d)));
    }
    uint2 r4 = *reinterpret_cast<const uint2*>(srcRow + 1024 + lane * 4);
    hmx = __hmax2(hmx, __hmax2(__habs2(*reinterpret_cast<const __half2*>(&r4.x)),
                               __habs2(*reinterpret_cast<const __half2*>(&r4.y))));
    float2 mf = __half22float2(hmx);
    float mx = fmaxf(mf.x, mf.y);
    mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));

    float mxC = fmaxf(mx, 1e-12f);
    float sc = mxC * (1.0f / 127.0f);
    float inv_s = 127.0f * fast_rcp(mxC);
    if (lane == 0) rowScale[row] = sc;

    #pragma unroll
    for (int v = 0; v < 4; v++) {
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r8[v].x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r8[v].y));
      float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r8[v].z));
      float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r8[v].w));
      uint2 out;
      out.x = packNormalizedS8x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
      out.y = packNormalizedS8x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
      *reinterpret_cast<uint2*>(dstRow + (v * 32 + lane) * 8) = out;
    }
    float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&r4.x));
    float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&r4.y));
    *reinterpret_cast<uint32_t*>(dstRow + 1024 + lane * 4) =
      packNormalizedS8x4(t0.x * inv_s, t0.y * inv_s, t1.x * inv_s, t1.y * inv_s);
  } else {
    constexpr int VECS = (K_DIM + 127) / 128; // 3 for 384
    if (row >= M) {
      #pragma unroll
      for (int v = 0; v < VECS; v++)
      if ((v * 32 + lane) * 4 < K_DIM) *reinterpret_cast<uint32_t*>(dstRow + (v * 32 + lane) * 4) = 0u;
      if (lane == 0) rowScale[row] = 0.0f;
      return;
    }
    const half* srcRow = X + (size_t)row * K_DIM;
    uint2 raw[VECS];
    __half2 hmx = __float2half2_rn(0.0f);
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      if ((v * 32 + lane) * 4 >= K_DIM) continue;
      raw[v] = *reinterpret_cast<const uint2*>(srcRow + (v * 32 + lane) * 4);
      __half2 a = __habs2(*reinterpret_cast<const __half2*>(&raw[v].x));
      __half2 b = __habs2(*reinterpret_cast<const __half2*>(&raw[v].y));
      hmx = __hmax2(hmx, __hmax2(a, b));
    }
    float2 mf = __half22float2(hmx);
    float mx = fmaxf(mf.x, mf.y);
    mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));

    float mxC = fmaxf(mx, 1e-12f);
    float sc = mxC * (1.0f / 127.0f);
    float inv_s = 127.0f * fast_rcp(mxC);
    if (lane == 0) rowScale[row] = sc;

    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      if ((v * 32 + lane) * 4 >= K_DIM) continue;
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].y));
      *reinterpret_cast<uint32_t*>(dstRow + (v * 32 + lane) * 4) =
        packNormalizedS8x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
    }
  }
}

// Each lane keeps its share of the softmax denominator across all K tiles.
// All four lanes use identical row maxima, so one reduction at the end suffices.
__device__ __forceinline__ float attentionRowSum(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  x += __shfl_xor_sync(0xffffffff, x, 2);
  return x;
}

__device__ __forceinline__ half2 attentionRowMax(half2 row0, half2 row1) {
  half2 m = __hmax2(__lows2half2(row0, row1), __highs2half2(row0, row1));
  m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 1));
  m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 2));
  return m;
}

// A register holds the two row maxima owned by a lane. Rescale the two
// partial outputs and their denominators by exactly the same factor. For
// unpeeled loops the first iteration rescales zero, avoiding a first-tile
// branch. Keep the denominator accumulators in float across tiles.
template<bool FIRST>
__device__ __forceinline__ void updateAttentionMax(
  half2 tileMax, half2& rowMax, float& sum0, float& sum1, uint32_t acc[4][2]
) {
  const half2 next = __hmax2(rowMax, tileMax);
  if constexpr (!FIRST) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    half2 shift = __hsub2(rowMax, next);
    uint32_t bits = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&shift));
    const half2 alpha = *reinterpret_cast<half2*>(&bits);
    const half2 a0 = __low2half2(alpha), a1 = __high2half2(alpha);
    sum0 *= __low2float(alpha);
    sum1 *= __high2float(alpha);
#else
    // Retain the precision of the running denominator across key tiles.
    const float alpha0 = fast_exp2(__low2float(rowMax) - __low2float(next));
    const float alpha1 = fast_exp2(__high2float(rowMax) - __high2float(next));
    const half2 a0 = __float2half2_rn(alpha0), a1 = __float2half2_rn(alpha1);
    sum0 *= alpha0;
    sum1 *= alpha1;
#endif
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      half2* v = reinterpret_cast<half2*>(acc[nt]);
      v[0] = __hmul2(v[0], a0);
      v[1] = __hmul2(v[1], a1);
    }
  }
  rowMax = next;
}

// ============================================================================
// MEGA-FUSED V3 FP16 Attention (19x19 S=361, H=12, D=32, 2D RoPE, NO QK-Norm)
// OUT_MODE: 1 = FP16 for per-token INT8, 2 = grouped INT8,
//           3 = E4M3 with 8x gain, 4 = INT8 with prebalanced V and OUT.
// ============================================================================

// The CUDA path supplies Q and K after RoPE in BSHD order. The quantized
// stacks instead supply a single buffer in head-major, MMA lane order.
struct NativeQkv {
  const half* q;
  const half* k;
  const half* v;
  const half* mask;
  int queriesPerKV, qStride, kStride, vStride;
};

template<bool V16>
using AttentionInput = std::conditional_t<V16,NativeQkv,const half*>;

template<bool HAS_MASK, int Q_SPLITS, int NWARPS, int MIN_BLKS, int BKV = 64, int Q_OVL = 0, int OUT_MODE = 2, int CHANNELS = 384, bool ROTATED = false, bool V16 = false>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
megaFusedAttn19Fp16Grp32Kernel(
  AttentionInput<V16> QKV,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits, // [B * 12] when HAS_MASK
  void* __restrict__ O_out,              // INT8, E4M3, or FP16 for OUT_MODE == 1
  float* __restrict__ O_grp_scale,       // [heads, Mp_alloc] for OUT_MODE == 2
  int Mp_alloc
) {
  static_assert(!V16 || (ROTATED && OUT_MODE == 1 && CHANNELS == 0));
  constexpr int DV = V16 ? 16 : 32;
  const int C_DIM = CHANNELS != 0 ? CHANNELS : static_cast<int>(gridDim.y) * DV;
  constexpr int QKV_STRIDE = 32;
  constexpr int S = 361;
  constexpr int S_PAD = 384;
  constexpr int NUM_TILES = S_PAD / BKV;   // 6 (BKV=64), 4 (BKV=96), 3 (BKV=128)
  constexpr int WORDS_PER_TILE = BKV / 32; // 2, 3, 4
  constexpr int MASK_WORDS = 12;
  constexpr int D = 32;
  constexpr int NT = BKV / 8;              // 8, 12, 16
  constexpr int NTHREADS = NWARPS * 32;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;

  const int qSplit = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  half* kSmem;
  half* vSmem;
  uint32_t* s_mBits;
  if constexpr (V16) {
    __shared__ __align__(16) half st[(D + DV) * S_PAD];
    __shared__ uint32_t packed[MASK_WORDS];
    kSmem = st;
    vSmem = st + D * S_PAD;
    s_mBits = packed;
  } else if constexpr (!HAS_MASK) {
    __shared__ __align__(16) half st_kv[2 * S_PAD * D]; // 48 KB static
    kSmem = st_kv;
    vSmem = st_kv + S_PAD * D;
    s_mBits = nullptr;
  } else {
    extern __shared__ __align__(16) half dyn_smem[];    // 48 KB + 48 B dynamic
    kSmem = dyn_smem;
    vSmem = dyn_smem + S_PAD * D;
    s_mBits = reinterpret_cast<uint32_t*>(dyn_smem + 2 * S_PAD * D);
    if (tid < MASK_WORDS) s_mBits[tid] = maskBits[(size_t)b * MASK_WORDS + tid];
  }

  const size_t rows = (size_t)gridDim.z * S;
  const half* Qbase;
  const half* Kbase;
  const half* Vbase;
  const half2* ropeHead = nullptr;
  int kStride = D, vStride = DV;
  if constexpr (V16) {
    const int kvHead = h / QKV.queriesPerKV;
    Qbase = QKV.q + (size_t)b * S * QKV.qStride + h * D;
    Kbase = QKV.k + (size_t)b * S * QKV.kStride + kvHead * D;
    Vbase = QKV.v + (size_t)b * S * QKV.vStride + kvHead * DV;
    kStride = QKV.kStride;
    vStride = QKV.vStride;
    if constexpr (HAS_MASK) {
      for (int i = tid; i < S_PAD; i += NTHREADS) {
        bool valid = i < S && __half2float(QKV.mask[b*S+i]) > 0.5f;
        auto word = __ballot_sync(0xffffffff, valid);
        if (lane == 0) s_mBits[i >> 5] = word;
      }
    }
  } else {
    Qbase = QKV + (h * rows + b * S) * D;
    Kbase = Qbase + C_DIM * rows;
    Vbase = Qbase + C_DIM * rows * 2;
    ropeHead = ropeCosSin + (size_t)h * S * 16;
  }
  auto vIndex = [](int r, int c) {
    // Two consecutive V16 rows share one 32-channel bank swizzle.
    if constexpr (V16) return swz_off32(r >> 1, ((r & 1) << 4) + c);
    else return swz_off32(r,c);
  };

  // On Ampere, load K directly into the rotary transform while staging
  // V asynchronously. Other architectures prefetch both matrices.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
  constexpr bool directKey = !ROTATED;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr bool directKey = !ROTATED && CHANNELS == 0;
#else
  constexpr bool directKey = false;
#endif
  if constexpr (!directKey) {
  // Overlap V cp.async behind K RoPE
  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    cp_async16(&kSmem[swz], Kbase + (size_t)row * kStride + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  }
  #pragma unroll
  for (int i = tid; i < S * (DV/8); i += NTHREADS) {
    const int row = i / (DV/8);
    const int col = (i % (DV/8)) * 8;
    cp_async16(&vSmem[vIndex(row,col)],Vbase + (size_t)row * vStride + col);
  }
  asm volatile("cp.async.commit_group;\n");
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2);
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    if (chunk < DV/8)
      *reinterpret_cast<uint4*>(&vSmem[vIndex(row,chunk*8)]) = make_uint4(0, 0, 0, 0);
  }
  if constexpr (!directKey && !ROTATED) {
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
  }

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f; // log2(e) / sqrt(32)
  constexpr int TOTAL_QTILES = 23; // ceil(361 / 16)
  constexpr int QTILES_PER_SPLIT = (TOTAL_QTILES + Q_SPLITS - 1) / Q_SPLITS;
  constexpr int QTILES_PER_WARP = (QTILES_PER_SPLIT + NWARPS - 1) / NWARPS;
  constexpr bool DO_Q_OVL = (Q_OVL == 1) && (QTILES_PER_WARP == 1) && (!HAS_MASK);

  // In-place 128-bit FP16 2D RoPE on kSmem
  if constexpr (!ROTATED) {
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      if (row < S) {
        int swz = (row << 5) | ((q4 ^ bankXor64(row)) << 3);
        uint4 kv;
        if constexpr (directKey)
          kv = __ldg(reinterpret_cast<const uint4*>(Kbase + (size_t)row * QKV_STRIDE + q4 * 8));
        else
          kv = *reinterpret_cast<const uint4*>(&kSmem[swz]);
        uint4 cs_u = __ldg(reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4));
        *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(
          apply_rope_fp16x2(kv.x, cs_u.x), apply_rope_fp16x2(kv.y, cs_u.y),
          apply_rope_fp16x2(kv.z, cs_u.z), apply_rope_fp16x2(kv.w, cs_u.w));
      }
    }
  }

  auto load_q_tile_fn = [&](int qRowStart, uint32_t qA[2][4]) {
    __half2 scH2 = __float2half2_rn(scaleLog2);
    auto load_q_row = [&](int r, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
      const bool live = (r < S);
      const int r_safe = live ? r : 0;
      if constexpr (V16) {
        // Each lane supplies one pair per group of eight columns.
        auto pair = [&](int col) {
          if (!live) return 0u;
          const half2 a = *reinterpret_cast<const half2*>(Qbase + (size_t)r * QKV.qStride + q4*2 + col);
          half2 x = __hmul2(a,scH2);
          return *reinterpret_cast<uint32_t*>(&x);
        };
        o0 = pair(0); o1 = pair(8); o2 = pair(16); o3 = pair(24);
        return;
      }
      uint4 qv  = live ? __ldg(reinterpret_cast<const uint4*>(Qbase + (size_t)r_safe * QKV_STRIDE + q4 * 8)) : make_uint4(0, 0, 0, 0);
      if constexpr (ROTATED) {
        o0 = qv.x; o1 = qv.y; o2 = qv.z; o3 = qv.w;
        return;
      }
      uint4 csu = live ? __ldg(reinterpret_cast<const uint4*>(ropeHead + (C_DIM / 32) * S * 16 + r_safe * 16 + q4 * 4)) : make_uint4(0, 0, 0, 0);
      if (live) {
        __half2 s0 = __hmul2(*reinterpret_cast<__half2*>(&qv.x), scH2);
        __half2 s1 = __hmul2(*reinterpret_cast<__half2*>(&qv.y), scH2);
        __half2 s2 = __hmul2(*reinterpret_cast<__half2*>(&qv.z), scH2);
        __half2 s3 = __hmul2(*reinterpret_cast<__half2*>(&qv.w), scH2);
        o0 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s0), csu.x);
        o1 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s1), csu.y);
        o2 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s2), csu.z);
        o3 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s3), csu.w);
      } else {
        o0 = o1 = o2 = o3 = 0u;
      }
    };
    load_q_row(qRowStart + gr,     qA[0][0], qA[0][2], qA[1][0], qA[1][2]);
    load_q_row(qRowStart + gr + 8, qA[0][1], qA[0][3], qA[1][1], qA[1][3]);
  };

  uint32_t qA_ovl[2][4];
  if constexpr (DO_Q_OVL) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp;
    if (qTileIdx < TOTAL_QTILES) load_q_tile_fn(qTileIdx * 16, qA_ovl);
  }

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();

  #pragma unroll 1
  for (int qt = 0; qt < QTILES_PER_WARP; qt++) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp + qt * NWARPS;
    if (qTileIdx >= TOTAL_QTILES || qTileIdx >= (qSplit + 1) * QTILES_PER_SPLIT) continue;
    int qRowStart = qTileIdx * 16;

    if constexpr (HAS_MASK) {
      uint32_t qMask16 = (s_mBits[qTileIdx >> 1] >> ((qTileIdx & 1) << 4)) & 0xFFFFu;
      if (qMask16 == 0u) {
        auto zero_row = [&](int r) {
          if (r >= S) return;
          int global_row = b * S + r;
          if constexpr (V16) {
            #pragma unroll
            for(int vc = 0; vc < DV; vc += 8)
              *reinterpret_cast<uint32_t*>(static_cast<half*>(O_out) + (size_t)global_row*C_DIM + h*DV + q4*2 + vc) = 0;
          } else if constexpr (OUT_MODE == 1) {
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint4(0, 0, 0, 0);
          } else {
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint2(0, 0);
            if (OUT_MODE == 2 && q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = 0.0f;
          }
        };
        zero_row(qRowStart + gr);
        zero_row(qRowStart + gr + 8);
        continue;
      }
    }

    uint32_t qA[2][4];
    if constexpr (DO_Q_OVL) {
      #pragma unroll
      for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) qA[i][j] = qA_ovl[i][j];
    } else {
      load_q_tile_fn(qRowStart, qA);
    }

    uint32_t oAccH[4][2] = {{0,0},{0,0},{0,0},{0,0}};
    half2 rowMax = __float2half2_rn(-65504.0f);
    float rowSum0 = 0.0f, rowSum1 = 0.0f;

    constexpr bool USE_PEEL_BOTH = (!HAS_MASK) && (QTILES_PER_WARP == 1 || BKV <= 96);
    constexpr bool USE_PV_BPREF  = (!HAS_MASK) && (QTILES_PER_WARP == 1 && BKV <= 96);
    constexpr bool USE_RAW_EP    = (!HAS_MASK) || CHANNELS == 0;

    auto run_tile = [&](int tile, auto firstTag, auto lastTag) {
      constexpr int F_MODE = decltype(firstTag)::value;
      constexpr int L_MODE = decltype(lastTag)::value;
      (void)L_MODE;
      uint32_t anyMask = 0xFFFFFFFFu, allMask = 0xFFFFFFFFu;
      (void)anyMask; (void)allMask;
      if constexpr (HAS_MASK) {
        anyMask = 0u;
        allMask = 0xFFFFFFFFu;
        #pragma unroll
        for (int wi = 0; wi < WORDS_PER_TILE; wi++) {
          uint32_t w = s_mBits[tile * WORDS_PER_TILE + wi];
          anyMask |= w;
          allMask &= w;
        }
        if (anyMask == 0u) return;
      }
      const int kvOff = tile * BKV;
      uint32_t sH[NT][2];
      #pragma unroll
      for (int nt = 0; nt < NT; nt++) { sH[nt][0] = 0u; sH[nt][1] = 0u; }

      #pragma unroll
      for (int kt = 0; kt < 2; kt++) {
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          uint32_t bf[4];
          int kr = kvOff + ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
          int kc = kt * 16 + ((lane >> 3) & 1) * 8;
          ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &kSmem[swz_off32(kr, kc)]);
          mma_f16_16816(sH[2 * ntp], qA[kt], bf);
          mma_f16_16816(sH[2 * ntp + 1], qA[kt], bf + 2);
        }
      }

      __half2 hmax0 = __float2half2_rn(-65504.0f);
      __half2 hmax1 = __float2half2_rn(-65504.0f);
      if constexpr (HAS_MASK) {
        if (allMask != 0xFFFFFFFFu) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w = s_mBits[tile * WORDS_PER_TILE + (nt >> 2)];
            uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
            uint32_t keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xE400E400u & ~keep; // -1024.0f in FP16: finite diff, exact exp2==0!
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
          }
        }
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
          hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
        }
      } else {
        auto do_nomask = [&]() {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        };
        auto do_mask = [&]() {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            int c0 = kvOff + nt * 8 + q4 * 2;
            uint32_t keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xE400E400u & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        };
        if constexpr (L_MODE == 0) do_nomask();
        else if constexpr (L_MODE == 1) do_mask();
        else { if (tile < NUM_TILES - 1) do_nomask(); else do_mask(); }
      }
      updateAttentionMax<F_MODE == 1>(attentionRowMax(hmax0, hmax1), rowMax, rowSum0, rowSum1, oAccH);

      float sum0 = 0.0f, sum1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
      half2 hSum0 = __float2half2_rn(0.0f), hSum1 = __float2half2_rn(0.0f);
      const half2 nm0H = __low2half2(rowMax), nm1H = __high2half2(rowMax);
#else
      const float newMax0 = __low2float(rowMax), newMax1 = __high2float(rowMax);
#endif
      #pragma unroll
      for (int c = 0; c < NT / 4; c++) {
        uint32_t pA[2][4];
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int kt2 = 2 * c + sub;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
          __half2 d0 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2][0]), nm0H);
          __half2 d1 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2][1]), nm1H);
          __half2 d2 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][0]), nm0H);
          __half2 d3 = __hsub2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][1]), nm1H);
          pA[sub][0] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d0));
          pA[sub][1] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d1));
          pA[sub][2] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d2));
          pA[sub][3] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d3));
          hSum0 = __hadd2(hSum0, __hadd2(*reinterpret_cast<__half2*>(&pA[sub][0]), *reinterpret_cast<__half2*>(&pA[sub][2])));
          hSum1 = __hadd2(hSum1, __hadd2(*reinterpret_cast<__half2*>(&pA[sub][1]), *reinterpret_cast<__half2*>(&pA[sub][3])));
#else
          float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2][0]));
          float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2][1]));
          float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][0]));
          float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][1]));
          float p00 = fast_exp2(f00.x - newMax0), p01 = fast_exp2(f00.y - newMax0);
          float p02 = fast_exp2(f01.x - newMax1), p03 = fast_exp2(f01.y - newMax1);
          float p10 = fast_exp2(f10.x - newMax0), p11 = fast_exp2(f10.y - newMax0);
          float p12 = fast_exp2(f11.x - newMax1), p13 = fast_exp2(f11.y - newMax1);
          sum0 += (p00 + p01) + (p10 + p11);
          sum1 += (p02 + p03) + (p12 + p13);
          pA[sub][0] = pack_h2(p00, p01);
          pA[sub][1] = pack_h2(p02, p03);
          pA[sub][2] = pack_h2(p10, p11);
          pA[sub][3] = pack_h2(p12, p13);
#endif
        }
        if constexpr (USE_PV_BPREF && DV == 32) {
          uint32_t vb0[4], vb1[4];
          int vr0 = kvOff + (2 * c) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          int vc0 = ((lane >> 4) & 1) * 8;
          ldmatrix_x4_trans(vb0[0], vb0[1], vb0[2], vb0[3], &vSmem[swz_off32(vr0, vc0)]);
          ldmatrix_x4_trans(vb1[0], vb1[1], vb1[2], vb1[3], &vSmem[swz_off32(vr0, 16 + vc0)]);
          mma_f16_16816(oAccH[0], pA[0], vb0);
          mma_f16_16816(oAccH[1], pA[0], vb0 + 2);
          int vr1 = vr0 + 16;
          ldmatrix_x4_trans(vb0[0], vb0[1], vb0[2], vb0[3], &vSmem[swz_off32(vr1, vc0)]);
          mma_f16_16816(oAccH[2], pA[0], vb1);
          mma_f16_16816(oAccH[3], pA[0], vb1 + 2);
          ldmatrix_x4_trans(vb1[0], vb1[1], vb1[2], vb1[3], &vSmem[swz_off32(vr1, 16 + vc0)]);
          mma_f16_16816(oAccH[0], pA[1], vb0);
          mma_f16_16816(oAccH[1], pA[1], vb0 + 2);
          mma_f16_16816(oAccH[2], pA[1], vb1);
          mma_f16_16816(oAccH[3], pA[1], vb1 + 2);
        } else {
          #pragma unroll
          for (int sub = 0; sub < 2; sub++) {
            int vr = kvOff + (2 * c + sub) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
            int vc = ((lane >> 4) & 1) * 8;
            uint32_t vb[4];
            ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[vIndex(vr,vc)]);
            mma_f16_16816(oAccH[0], pA[sub], vb);
            mma_f16_16816(oAccH[1], pA[sub], vb + 2);
            if constexpr (DV == 32) {
              ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[swz_off32(vr, 16 + vc)]);
              mma_f16_16816(oAccH[2], pA[sub], vb);
              mma_f16_16816(oAccH[3], pA[sub], vb + 2);
            }
          }
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
      {
        float2 hs0 = __half22float2(hSum0), hs1 = __half22float2(hSum1);
        sum0 = hs0.x + hs0.y; sum1 = hs1.x + hs1.y;
      }
#endif
      rowSum0 += sum0;
      rowSum1 += sum1;
    };

    if constexpr (USE_PEEL_BOTH) {
      run_tile(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      #pragma unroll 1
      for (int tile = 1; tile < NUM_TILES - 1; tile++)
        run_tile(tile, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      run_tile(NUM_TILES - 1, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    } else if constexpr (!HAS_MASK) {
      run_tile(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      #pragma unroll 1
      for (int tile = 1; tile < NUM_TILES; tile++)
        run_tile(tile, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
    } else {
      #pragma unroll 1
      for (int tile = 0; tile < NUM_TILES; tile++)
        run_tile(tile, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    }

    int r0 = qRowStart + gr;
    int r1 = r0 + 8;

    auto write_row = [&](int r, float partialSum, int halfIdx) {
      const float rSum = attentionRowSum(partialSum);
      bool live = (r < S) && is_valid_pos(r);
      if constexpr (OUT_MODE != 2) {
        constexpr float gain = OUT_MODE == 3 ? 8.0f : OUT_MODE == 4 ? 32.0f : 1.0f;
        float inv = (live && rSum > 0.0f) ? gain * fast_rcp(rSum) : 0.0f;
        __half2 invH = __float2half2_rn(inv);
        if constexpr (V16) {
          if (r < S) {
            half* out = static_cast<half*>(O_out) + (size_t)(b*S+r)*C_DIM + h*DV + q4*2;
            #pragma unroll
            for(int j=0; j<DV/8; j++)
              *reinterpret_cast<half2*>(out + j*8) = __hmul2(*reinterpret_cast<half2*>(&oAccH[j][halfIdx]),invH);
          }
          return;
        }
        __half2 h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[0][halfIdx]), invH);
        __half2 h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[1][halfIdx]), invH);
        __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[2][halfIdx]), invH);
        __half2 h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[3][halfIdx]), invH);
        if (r < S) {
          const size_t off = (size_t)(b * S + r) * C_DIM + h * 32 + q4 * 8;
          if constexpr (OUT_MODE == 4) {
            auto sat = [&](half2 x) {
              const half2 maxV = __float2half2_rn(127.f);
              return __hmin2(maxV,__hmax2(__hneg2(maxV),x));
            };
            const half2 one = __float2half2_rn(1.f);
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out)+off) =
              make_uint2(packS8HalfPairs(sat(h0),sat(h1),one),packS8HalfPairs(sat(h2),sat(h3),one));
          } else if constexpr (OUT_MODE == 3) {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(O_out) + off) =
              make_uint2(packE4M3x4(h0, h1), packE4M3x4(h2, h3));
          } else {
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(O_out) + off) =
              make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                         *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
          }
        }
      } else {
        __half2 h0, h1, h2, h3;
        float sc, inv_s;
        if constexpr (USE_RAW_EP) {
          h0 = *reinterpret_cast<__half2*>(&oAccH[0][halfIdx]);
          h1 = *reinterpret_cast<__half2*>(&oAccH[1][halfIdx]);
          h2 = *reinterpret_cast<__half2*>(&oAccH[2][halfIdx]);
          h3 = *reinterpret_cast<__half2*>(&oAccH[3][halfIdx]);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          sc = live ? (fmaxf(amax * inv, 1e-12f) * (1.0f / 127.0f)) : 0.0f;
          inv_s = (live && amax > 1e-12f) ? (127.0f * fast_rcp(amax)) : 0.0f;
        } else {
          float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
          __half2 invH = __float2half2_rn(live ? inv : 0.0f);
          h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[0][halfIdx]), invH);
          h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[1][halfIdx]), invH);
          h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[2][halfIdx]), invH);
          h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[3][halfIdx]), invH);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          float mxC = fmaxf(amax, 1e-12f);
          sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
          inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
        }
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
        uint32_t u0 = packNormalizedS8x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
        uint32_t u1 = packNormalizedS8x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        const uint2 out8 = make_uint2(u0, u1);
        if (r < S) {
          int global_row = b * S + r;
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
          if (OUT_MODE == 2 && q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = sc;
        }
      }
    };
    write_row(r0, rowSum0, 0);
    write_row(r1, rowSum1, 1);
  }
}

// ============================================================================
// Mega-Fused 2Q-Tile/Warp 19x19 Attention + 2D RoPE -> Direct Grp32 INT8 or FP16!
// Each warp holds 2 Q-tiles (32 rows) simultaneously in registers:
//   - 2x fewer global K/V reads (with Q_SPLITS=1, NWARPS=12 -> 24 Q-tiles >= 23)
//   - 2x fewer SMEM ldmatrix instructions for BOTH K and V!
// ============================================================================

template<bool HAS_MASK, int Q_SPLITS, int NWARPS, int MIN_BLKS, int BKV = 64, int OUT_MODE = 2, int CHANNELS = 384>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
megaFusedAttn19Fp16_2QKernel(
  const half* __restrict__ QKV,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits,
  void* __restrict__ O_out,
  float* __restrict__ O_grp_scale,
  int Mp_alloc
) {
  const int C_DIM = CHANNELS != 0 ? CHANNELS : static_cast<int>(gridDim.y) * 32;
  constexpr int QKV_STRIDE = 32;
  constexpr int S = 361;
  constexpr int S_PAD = 384;
  constexpr int NUM_TILES = S_PAD / BKV;   // 12 (BKV=32), 6 (BKV=64), 4 (BKV=96)
  constexpr int WORDS_PER_TILE = BKV / 32; // 1, 2, 3
  constexpr int MASK_WORDS = 12;
  constexpr int D = 32;
  constexpr int NT = BKV / 8;              // 4, 8, 12
  constexpr int NTHREADS = NWARPS * 32;
  constexpr int TOTAL_QTILES = 23;
  constexpr int QTILES_PER_SPLIT = (TOTAL_QTILES + Q_SPLITS - 1) / Q_SPLITS;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;

  const int qSplit = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  half* kSmem;
  half* vSmem;
  uint32_t* s_mBits;
  if constexpr (!HAS_MASK) {
    __shared__ __align__(16) half st_kv[2 * S_PAD * D]; // 48 KB static
    kSmem = st_kv;
    vSmem = st_kv + S_PAD * D;
    s_mBits = nullptr;
  } else {
    extern __shared__ __align__(16) half dyn_smem[];    // 48 KB + 48 B dynamic
    kSmem = dyn_smem;
    vSmem = dyn_smem + S_PAD * D;
    s_mBits = reinterpret_cast<uint32_t*>(dyn_smem + 2 * S_PAD * D);
    if (tid < MASK_WORDS) s_mBits[tid] = maskBits[(size_t)b * MASK_WORDS + tid];
  }

  const size_t rows = (size_t)gridDim.z * S;
  const half* Qbase = QKV + (h * rows + b * S) * D;
  const half* Kbase = Qbase + C_DIM * rows;
  const half* Vbase = Qbase + C_DIM * rows * 2;
  const half2* ropeHead = ropeCosSin + (size_t)h * S * 16;

  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2, chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    cp_async16(&kSmem[swz], Kbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2, chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    cp_async16(&vSmem[swz], Vbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2), chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&vSmem[swz]) = make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.wait_group 1;\n");
  __syncthreads();

  // In-place 128-bit FP16 2D RoPE on kSmem (overlapped with V cp.async!)
  {
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      if (row < S) {
        int swz = (row << 5) | ((q4 ^ bankXor64(row)) << 3);
        uint4 kv = *reinterpret_cast<const uint4*>(&kSmem[swz]);
        uint4 cs_u = __ldg(reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4));
        *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(
          apply_rope_fp16x2(kv.x, cs_u.x), apply_rope_fp16x2(kv.y, cs_u.y),
          apply_rope_fp16x2(kv.z, cs_u.z), apply_rope_fp16x2(kv.w, cs_u.w));
      }
    }
  }

  const int qTile0 = qSplit * QTILES_PER_SPLIT + warp * 2;
  const int qTile1 = qTile0 + 1;
  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f;
  __half2 scH2 = __float2half2_rn(scaleLog2);

  auto load_q_tile_fn = [&](int qRowStart, uint32_t qA[2][4]) {
    auto load_q_row = [&](int r, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
      const bool live = (r < S);
      const int r_safe = live ? r : 0;
      uint4 qv  = live ? __ldg(reinterpret_cast<const uint4*>(Qbase + (size_t)r_safe * QKV_STRIDE + q4 * 8)) : make_uint4(0, 0, 0, 0);
      uint4 csu = live ? __ldg(reinterpret_cast<const uint4*>(ropeHead + (C_DIM / 32) * S * 16 + r_safe * 16 + q4 * 4)) : make_uint4(0, 0, 0, 0);
      if (live) {
        __half2 s0 = __hmul2(*reinterpret_cast<__half2*>(&qv.x), scH2);
        __half2 s1 = __hmul2(*reinterpret_cast<__half2*>(&qv.y), scH2);
        __half2 s2 = __hmul2(*reinterpret_cast<__half2*>(&qv.z), scH2);
        __half2 s3 = __hmul2(*reinterpret_cast<__half2*>(&qv.w), scH2);
        o0 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s0), csu.x);
        o1 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s1), csu.y);
        o2 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s2), csu.z);
        o3 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s3), csu.w);
      } else {
        o0 = o1 = o2 = o3 = 0u;
      }
    };
    load_q_row(qRowStart + gr,     qA[0][0], qA[0][2], qA[1][0], qA[1][2]);
    load_q_row(qRowStart + gr + 8, qA[0][1], qA[0][3], qA[1][1], qA[1][3]);
  };

  // Preload BOTH Q-tiles while V cp.async finishes!
  uint32_t qA[2][2][4];
  load_q_tile_fn(qTile0 * 16, qA[0]);
  load_q_tile_fn(qTile1 * 16, qA[1]);

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();

  if (qTile0 >= TOTAL_QTILES) return;

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  if constexpr (HAS_MASK) {
    uint32_t m0 = (qTile0 < TOTAL_QTILES) ? ((s_mBits[qTile0 >> 1] >> ((qTile0 & 1) << 4)) & 0xFFFFu) : 0u;
    uint32_t m1 = (qTile1 < TOTAL_QTILES) ? ((s_mBits[qTile1 >> 1] >> ((qTile1 & 1) << 4)) & 0xFFFFu) : 0u;
    if ((m0 | m1) == 0u) {
      auto zero_row = [&](int r) {
        if (r >= S) return;
        int global_row = b * S + r;
        if constexpr (OUT_MODE == 1) {
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint4(0, 0, 0, 0);
        } else {
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint2(0, 0);
          if (OUT_MODE == 2 && q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = 0.0f;
        }
      };
      zero_row(qTile0 * 16 + gr); zero_row(qTile0 * 16 + gr + 8);
      zero_row(qTile1 * 16 + gr); zero_row(qTile1 * 16 + gr + 8);
      return;
    }
  }

  uint32_t oAccH[2][4][2] = {
    {{0,0},{0,0},{0,0},{0,0}},
    {{0,0},{0,0},{0,0},{0,0}}
  };
  half2 rowMax[2] = {__float2half2_rn(-65504.0f), __float2half2_rn(-65504.0f)};
  float rowSum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

  auto run_tile = [&](int tile, auto firstTag, auto lastTag) {
    constexpr int F_MODE = decltype(firstTag)::value;
    constexpr int L_MODE = decltype(lastTag)::value;
    (void)L_MODE;
    uint32_t anyMask = 0xFFFFFFFFu, allMask = 0xFFFFFFFFu;
    (void)anyMask; (void)allMask;
    if constexpr (HAS_MASK) {
      anyMask = 0u;
      allMask = 0xFFFFFFFFu;
      #pragma unroll
      for (int wi = 0; wi < WORDS_PER_TILE; wi++) {
        uint32_t w = s_mBits[tile * WORDS_PER_TILE + wi];
        anyMask |= w;
        allMask &= w;
      }
      if (anyMask == 0u) return;
    }
    const int kvOff = tile * BKV;
    uint32_t sH0[NT][2], sH1[NT][2];
    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      sH0[nt][0] = 0u; sH0[nt][1] = 0u;
      sH1[nt][0] = 0u; sH1[nt][1] = 0u;
    }

    // Q0*K^T & Q1*K^T sharing every K ldmatrix_x4!
    #pragma unroll
    for (int kt = 0; kt < 2; kt++) {
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        uint32_t bf[4];
        int kr = kvOff + ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
        int kc = kt * 16 + ((lane >> 3) & 1) * 8;
        ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &kSmem[swz_off32(kr, kc)]);
        mma_f16_16816(sH0[2 * ntp],     qA[0][kt], bf);
        mma_f16_16816(sH0[2 * ntp + 1], qA[0][kt], bf + 2);
        mma_f16_16816(sH1[2 * ntp],     qA[1][kt], bf);
        mma_f16_16816(sH1[2 * ntp + 1], qA[1][kt], bf + 2);
      }
    }

    auto mask_and_rescale = [&](uint32_t sH[NT][2], int qi) {
      __half2 hmax0 = __float2half2_rn(-65504.0f);
      __half2 hmax1 = __float2half2_rn(-65504.0f);
      if constexpr (HAS_MASK) {
        if (allMask != 0xFFFFFFFFu) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w = s_mBits[tile * WORDS_PER_TILE + (nt >> 2)];
            uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
            uint32_t keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xE400E400u & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
          }
        }
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
          hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
        }
      } else {
        if constexpr (L_MODE == 0) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        } else {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            int c0 = kvOff + nt * 8 + q4 * 2;
            uint32_t keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xE400E400u & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        }
      }
      updateAttentionMax<F_MODE == 1>(attentionRowMax(hmax0, hmax1), rowMax[qi],
                                      rowSum[qi][0], rowSum[qi][1], oAccH[qi]);
    };
    mask_and_rescale(sH0, 0);
    mask_and_rescale(sH1, 1);

    float sum00 = 0.0f, sum01 = 0.0f, sum10 = 0.0f, sum11 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
    half2 hSum00 = __float2half2_rn(0.0f), hSum01 = __float2half2_rn(0.0f);
    half2 hSum10 = __float2half2_rn(0.0f), hSum11 = __float2half2_rn(0.0f);
    const half2 nm00H = __low2half2(rowMax[0]), nm01H = __high2half2(rowMax[0]);
    const half2 nm10H = __low2half2(rowMax[1]), nm11H = __high2half2(rowMax[1]);
#else
    const float nm00 = __low2float(rowMax[0]), nm01 = __high2float(rowMax[0]);
    const float nm10 = __low2float(rowMax[1]), nm11 = __high2float(rowMax[1]);
#endif
    // P0*V & P1*V sharing every V ldmatrix_x4_trans with single vb[4] (0-spill!)
    #pragma unroll
    for (int c = 0; c < NT / 2; c++) {
      uint32_t pA0[4], pA1[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
      {
        __half2 d0 = __hsub2(*reinterpret_cast<__half2*>(&sH0[2*c][0]), nm00H);
        __half2 d1 = __hsub2(*reinterpret_cast<__half2*>(&sH0[2*c][1]), nm01H);
        __half2 d2 = __hsub2(*reinterpret_cast<__half2*>(&sH0[2*c+1][0]), nm00H);
        __half2 d3 = __hsub2(*reinterpret_cast<__half2*>(&sH0[2*c+1][1]), nm01H);
        pA0[0] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d0));
        pA0[1] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d1));
        pA0[2] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d2));
        pA0[3] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d3));
        hSum00 = __hadd2(hSum00, __hadd2(*reinterpret_cast<__half2*>(&pA0[0]), *reinterpret_cast<__half2*>(&pA0[2])));
        hSum01 = __hadd2(hSum01, __hadd2(*reinterpret_cast<__half2*>(&pA0[1]), *reinterpret_cast<__half2*>(&pA0[3])));
      }
      {
        __half2 d0 = __hsub2(*reinterpret_cast<__half2*>(&sH1[2*c][0]), nm10H);
        __half2 d1 = __hsub2(*reinterpret_cast<__half2*>(&sH1[2*c][1]), nm11H);
        __half2 d2 = __hsub2(*reinterpret_cast<__half2*>(&sH1[2*c+1][0]), nm10H);
        __half2 d3 = __hsub2(*reinterpret_cast<__half2*>(&sH1[2*c+1][1]), nm11H);
        pA1[0] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d0));
        pA1[1] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d1));
        pA1[2] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d2));
        pA1[3] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d3));
        hSum10 = __hadd2(hSum10, __hadd2(*reinterpret_cast<__half2*>(&pA1[0]), *reinterpret_cast<__half2*>(&pA1[2])));
        hSum11 = __hadd2(hSum11, __hadd2(*reinterpret_cast<__half2*>(&pA1[1]), *reinterpret_cast<__half2*>(&pA1[3])));
      }
#else
      {
        float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH0[2*c][0]));
        float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH0[2*c][1]));
        float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH0[2*c+1][0]));
        float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH0[2*c+1][1]));
        float p00 = fast_exp2(f00.x - nm00), p01 = fast_exp2(f00.y - nm00);
        float p02 = fast_exp2(f01.x - nm01), p03 = fast_exp2(f01.y - nm01);
        float p10 = fast_exp2(f10.x - nm00), p11 = fast_exp2(f10.y - nm00);
        float p12 = fast_exp2(f11.x - nm01), p13 = fast_exp2(f11.y - nm01);
        sum00 += (p00 + p01) + (p10 + p11);
        sum01 += (p02 + p03) + (p12 + p13);
        pA0[0] = pack_h2(p00, p01); pA0[1] = pack_h2(p02, p03);
        pA0[2] = pack_h2(p10, p11); pA0[3] = pack_h2(p12, p13);
      }
      {
        float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH1[2*c][0]));
        float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH1[2*c][1]));
        float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH1[2*c+1][0]));
        float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH1[2*c+1][1]));
        float p00 = fast_exp2(f00.x - nm10), p01 = fast_exp2(f00.y - nm10);
        float p02 = fast_exp2(f01.x - nm11), p03 = fast_exp2(f01.y - nm11);
        float p10 = fast_exp2(f10.x - nm10), p11 = fast_exp2(f10.y - nm10);
        float p12 = fast_exp2(f11.x - nm11), p13 = fast_exp2(f11.y - nm11);
        sum10 += (p00 + p01) + (p10 + p11);
        sum11 += (p02 + p03) + (p12 + p13);
        pA1[0] = pack_h2(p00, p01); pA1[1] = pack_h2(p02, p03);
        pA1[2] = pack_h2(p10, p11); pA1[3] = pack_h2(p12, p13);
      }
#endif
      uint32_t vb[4];
      int vr = kvOff + c * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      int vc = ((lane >> 4) & 1) * 8;
      ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[swz_off32(vr, vc)]);
      mma_f16_16816(oAccH[0][0], pA0, vb);
      mma_f16_16816(oAccH[0][1], pA0, vb + 2);
      mma_f16_16816(oAccH[1][0], pA1, vb);
      mma_f16_16816(oAccH[1][1], pA1, vb + 2);
      ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[swz_off32(vr, 16 + vc)]);
      mma_f16_16816(oAccH[0][2], pA0, vb);
      mma_f16_16816(oAccH[0][3], pA0, vb + 2);
      mma_f16_16816(oAccH[1][2], pA1, vb);
      mma_f16_16816(oAccH[1][3], pA1, vb + 2);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
    {
      float2 s00 = __half22float2(hSum00), s01 = __half22float2(hSum01);
      float2 s10 = __half22float2(hSum10), s11 = __half22float2(hSum11);
      sum00 = s00.x + s00.y; sum01 = s01.x + s01.y;
      sum10 = s10.x + s10.y; sum11 = s11.x + s11.y;
    }
#endif
    rowSum[0][0] += sum00; rowSum[0][1] += sum01;
    rowSum[1][0] += sum10; rowSum[1][1] += sum11;
  };

  if constexpr (!HAS_MASK) {
    run_tile(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
    #pragma unroll 1
    for (int tile = 1; tile < NUM_TILES - 1; tile++)
      run_tile(tile, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    run_tile(NUM_TILES - 1, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
  } else {
    #pragma unroll 1
    for (int tile = 0; tile < NUM_TILES; tile++)
      run_tile(tile, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
  }

  auto write_q_tile = [&](int qi, int qRowStart) {
    auto write_row = [&](int r, float partialSum, int halfIdx) {
      const float rSum = attentionRowSum(partialSum);
      bool live = (r < S) && is_valid_pos(r);
      if constexpr (OUT_MODE != 2) {
        constexpr float gain = OUT_MODE == 3 ? 8.0f : OUT_MODE == 4 ? 32.0f : 1.0f;
        float inv = (live && rSum > 0.0f) ? gain * fast_rcp(rSum) : 0.0f;
        __half2 invH = __float2half2_rn(inv);
        __half2 h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][0][halfIdx]), invH);
        __half2 h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][1][halfIdx]), invH);
        __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][2][halfIdx]), invH);
        __half2 h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][3][halfIdx]), invH);
        if (r < S) {
          const size_t off = (size_t)(b * S + r) * C_DIM + h * 32 + q4 * 8;
          if constexpr (OUT_MODE == 4) {
            auto sat = [&](half2 x) {
              const half2 maxV = __float2half2_rn(127.f);
              return __hmin2(maxV,__hmax2(__hneg2(maxV),x));
            };
            const half2 one = __float2half2_rn(1.f);
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out)+off) =
              make_uint2(packS8HalfPairs(sat(h0),sat(h1),one),packS8HalfPairs(sat(h2),sat(h3),one));
          } else if constexpr (OUT_MODE == 3) {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(O_out) + off) =
              make_uint2(packE4M3x4(h0, h1), packE4M3x4(h2, h3));
          } else {
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(O_out) + off) =
              make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                         *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
          }
        }
      } else {
        __half2 h0, h1, h2, h3;
        float sc, inv_s;
        if constexpr (!HAS_MASK) {
          h0 = *reinterpret_cast<__half2*>(&oAccH[qi][0][halfIdx]);
          h1 = *reinterpret_cast<__half2*>(&oAccH[qi][1][halfIdx]);
          h2 = *reinterpret_cast<__half2*>(&oAccH[qi][2][halfIdx]);
          h3 = *reinterpret_cast<__half2*>(&oAccH[qi][3][halfIdx]);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          sc = live ? (fmaxf(amax * inv, 1e-12f) * (1.0f / 127.0f)) : 0.0f;
          inv_s = (live && amax > 1e-12f) ? (127.0f * fast_rcp(amax)) : 0.0f;
        } else {
          float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
          __half2 invH = __float2half2_rn(live ? inv : 0.0f);
          h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][0][halfIdx]), invH);
          h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][1][halfIdx]), invH);
          h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][2][halfIdx]), invH);
          h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[qi][3][halfIdx]), invH);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          float mxC = fmaxf(amax, 1e-12f);
          sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
          inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
        }
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
        uint32_t u0 = packNormalizedS8x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
        uint32_t u1 = packNormalizedS8x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        const uint2 out8 = make_uint2(u0, u1);
        if (r < S) {
          int global_row = b * S + r;
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
          if (OUT_MODE == 2 && q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = sc;
        }
      }
    };
    write_row(qRowStart + gr,     rowSum[qi][0], 0);
    write_row(qRowStart + gr + 8, rowSum[qi][1], 1);
  };
  write_q_tile(0, qTile0 * 16);
  if (qTile1 < TOTAL_QTILES) write_q_tile(1, qTile1 * 16);
}

// ============================================================================
// INT8 MMA GEMM Kernel (Per-Token sA, Per-Channel sW, Optional Residual Add)
// Used for: preConv (768->384), QKV (384->1152), postConv (384->768 +Res)
// ============================================================================

// Check the compiled image as well as the hardware. A binary that only
// contains compute_86 PTX may be JIT-compiled on a more recent GPU.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12080
__device__ __constant__ int compiledWithE4M3 = 1;
#else
__device__ __constant__ int compiledWithE4M3 = 0;
#endif

__device__ __forceinline__ void mma_gemm_16832(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
  mma_s8_16832(d, a, b);
}

__device__ __forceinline__ void mma_gemm_16832(half d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12080
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(*reinterpret_cast<uint32_t*>(d)), "+r"(*reinterpret_cast<uint32_t*>(d + 2))
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  asm volatile("trap;");
#endif
}

// Handle a final 32-channel half tile (e.g. C=96) without extending the
// tensor stride, padding weights, or computing an extra attention head.
// Also used for widths chosen at runtime. K is a multiple of 32, so
// every participating lane still has a complete 16-byte vector to copy.
template<int Rows, int Threads>
__device__ __forceinline__ void loadPartialK64(int8_t* smem, const int8_t* src, int kOff, int K) {
  #pragma unroll
  for(int i = threadIdx.x; i < Rows*4; i += Threads) {
    const int row = i >> 2;
    const int col = i & 3;
    const int k = kOff + col*16;
    int8_t* dst = smem + row*64 + (col ^ bankXor64(row))*16;
    if(k < K)
      cp_async16(dst,src + (size_t)row*K + k);
    else
      *reinterpret_cast<int4*>(dst) = make_int4(0,0,0,0);
  }
}

// A zero template width selects the variable-size stack. The input
// stride is supplied at launch, and an integral grid of output tiles
// determines the output stride. Fixed shapes still unroll at compile time.
template<int FixedK, int FixedN, bool ADD_RES, int BM, int BN, int WM_W, int WN_W, bool SWIZZLE, int MB, int STAGES, bool DIRECT_EP, bool PREF_AB, bool FP8, bool ROTATE = false>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
fusedInt8GemmTileKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, const half2* __restrict__ rope = nullptr, int runtimeK = 0
) {
  const int K_DIM = FixedK ? FixedK : runtimeK;
  const int N_DIM = FixedN ? FixedN : int(gridDim.y) * BN;
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W;
  constexpr int WN = BN / WN_W;
  constexpr int MR = WM / 16;
  constexpr int NT = WN / 8;
  __shared__ __align__(16) union {
    struct {
      int8_t a[STAGES][BM * 64];
      int8_t w[STAGES][BN * 64];
    } main;
    half ep[DIRECT_EP ? 1 : (BM * BN)];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp % WN_W));

  int mTile, nTile;
  if constexpr (FP8) {
    // Consecutive CTAs share an activation tile across the 384 output channels.
    const int numN = N_DIM / BN;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    mTile = linear / numN;
    nTile = linear % numN;
  } else if constexpr (SWIZZLE) {
    constexpr int GROUP_M = 8;
    const int numM = gridDim.x;
    const int numN = N_DIM / BN;
    const int lin = blockIdx.y * numM + blockIdx.x;
    const int grpSz = GROUP_M * numN;
    const int grpId = lin / grpSz;
    const int firstM = grpId * GROUP_M;
    const int gm = min(GROUP_M, numM - firstM);
    const int inGrp = lin - grpId * grpSz;
    mTile = firstM + (inGrp % gm);
    nTile = inGrp / gm;
  } else {
    mTile = blockIdx.x;
    nTile = blockIdx.y;
  }
  const int mBase = mTile * BM;
  const int nBase = nTile * BN;

  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (BN * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH, A_REM = A_VEC % NTH;
  constexpr int W_FULL = W_VEC / NTH, W_REM = W_VEC % NTH;
  auto load_stage = [&](int stage, int kStage) {
    const int kOff = kStage * 64;
    if constexpr (FixedK == 0 || FixedK % 64 != 0) {
      loadPartialK64<BM,NTH>(smem.main.a[stage],A + (size_t)mBase*K_DIM,kOff,K_DIM);
      loadPartialK64<BN,NTH>(smem.main.w[stage],W + (size_t)nBase*K_DIM,kOff,K_DIM);
    } else if constexpr (A_VEC == 512 && W_VEC == 512 && NTH == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.main.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && W_VEC == 512 && NTH == 192) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.main.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
      if (tid < 128) {
        int idx = tid + 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 256 && W_VEC == 512 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx0 = tid + i * 128, r0 = idx0 >> 2, c0 = idx0 & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
        int idx1 = tid + (i + 2) * 128, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.main.a[stage][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.w[stage][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.w[stage][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
      }
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx0 = tid + i * 128, r0 = idx0 >> 2, c0 = idx0 & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
        int idx1 = tid + (i + 2) * 128, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.main.a[stage][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.w[stage][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.a[stage][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.main.a[stage][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      if constexpr (A_REM > 0) {
        if (tid < A_REM) {
          int idx = tid + A_FULL * NTH, r = idx >> 2, c = idx & 3;
          cp_async16(&smem.main.a[stage][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        }
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.main.w[stage][(r << 6) | ((c ^ bankXor64(r)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
      if constexpr (W_REM > 0) {
        if (tid < W_REM) {
          int idx = tid + W_FULL * NTH, r = idx >> 2, c = idx & 3;
          cp_async16(&smem.main.w[stage][(r << 6) | ((c ^ bankXor64(r)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
        }
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  alignas(4) typename std::conditional<FP8, half, int32_t>::type acc[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) acc[mr][nt][k] = 0;

  auto compute_stage = [&](int cur) {
    if constexpr (PREF_AB && MR == 2 && NT == 8) {
      uint32_t aF[2][2][4];
      uint32_t b[2][4];
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = (lane >> 4);
        ldmatrix_x4(aF[0][mr][0], aF[0][mr][1], aF[0][mr][2], aF[0][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
        int bc = ((lane >> 3) & 1);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.main.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        #pragma unroll
        for (int ntp = 0; ntp < 4; ntp++) {
          int c = (kk * 4 + ntp) & 1, nxt = c ^ 1;
          if (ntp + 1 < 4) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7);
            int bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.main.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          } else if (kk == 0) {
            #pragma unroll
            for (int mr = 0; mr < 2; mr++) {
              int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
              int ac = 2 + (lane >> 4);
              ldmatrix_x4(aF[1][mr][0], aF[1][mr][1], aF[1][mr][2], aF[1][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
            }
            int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
            int bc = 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.main.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          }
          mma_gemm_16832(acc[0][2 * ntp],     aF[kk][0], &b[c][0]);
          mma_gemm_16832(acc[1][2 * ntp],     aF[kk][1], &b[c][0]);
          mma_gemm_16832(acc[0][2 * ntp + 1], aF[kk][0], &b[c][2]);
          mma_gemm_16832(acc[1][2 * ntp + 1], aF[kk][1], &b[c][2]);
        }
      }
    } else {
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint32_t aFrag[MR][4];
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          int ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          uint32_t b0[2], b1[2];
          ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.main.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_gemm_16832(acc[mr][2 * ntp], aFrag[mr], b0);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_gemm_16832(acc[mr][2 * ntp + 1], aFrag[mr], b1);
        }
      }
    }
  };

  const int K_STAGES = (K_DIM + 63) / 64;
  if constexpr (STAGES == 3) {
    load_stage(0, 0);
    load_stage(1, 1);
    #pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      if (ks + 1 < K_STAGES) { asm volatile("cp.async.wait_group 1;\n"); }
      else                   { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      if (ks + 2 < K_STAGES) load_stage((ks + 2) % 3, ks + 2);
      compute_stage(ks % 3);
    }
  } else {
    load_stage(0, 0);
    #pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      int cur = ks & 1;
      if (ks + 1 < K_STAGES) {
        load_stage(cur ^ 1, ks + 1);
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncthreads();
      compute_stage(cur);
      if (ks + 1 < K_STAGES || !DIRECT_EP) __syncthreads();
    }
  }

  // For short QKV projections it can be cheaper to do RoPE here once
  // than to reload and rotate every key in each attention split.
  auto rotate = [&](uint4 v, int r, int c) {
    if constexpr (ROTATE) {
      static_assert(!ADD_RES && FixedN == 3*FixedK && DIRECT_EP && !FP8);
      if (c < 2*K_DIM) {
        const int head = (c < K_DIM ? c + K_DIM : c - K_DIM) >> 5;
        const uint4 cs = __ldg(reinterpret_cast<const uint4*>(rope + (head * 361 + r % 361) * 16 + q4 * 4));
        if (c < K_DIM) {
          const half2 gain = __float2half2_rn(0.17677669529663687f * 1.4426950408889634f);
          half2* p = reinterpret_cast<half2*>(&v);
          #pragma unroll
          for (int i = 0; i < 4; i++) p[i] = __hmul2(p[i],gain);
        }
        return make_uint4(apply_rope_fp16x2(v.x,cs.x),apply_rope_fp16x2(v.y,cs.y),
                          apply_rope_fp16x2(v.z,cs.z),apply_rope_fp16x2(v.w,cs.w));
      }
    }
    return v;
  };

  auto address = [&](int row, int col) {
    if constexpr (!ADD_RES && FixedN == 3 * FixedK) {
      // Give each attention CTA a contiguous [M, 32] head.
      return D + (size_t)(col & ~31) * M + row * 32 + (col & 31);
    } else {
      return D + (size_t)row * N_DIM + col;
    }
  };

  if constexpr (FP8 && DIRECT_EP) {
    half2 sw[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const float2 scale = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
      sw[nt] = __float22half2_rn(scale);
    }
    #pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      #pragma unroll
      for (int h = 0; h < 2; h++) {
        const int r = mBase + wm * WM + mr * 16 + gr + h * 8;
        if (r < M) {
          #pragma unroll
          for (int g = 0; g < NT / 4; g++) {
            uint4* dst = reinterpret_cast<uint4*>(address(r, nBase + wn * WN + g * 32 + q4 * 8));
            uint4 val = *dst;
            auto* v = reinterpret_cast<half2*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
              const half2 a = *reinterpret_cast<const half2*>(&acc[mr][4*g+k][2*h]);
              v[k] = __hadd2(__hmul2(a, sw[4*g+k]), v[k]);
            }
            *dst = val;
          }
        }
      }
    }
  } else if constexpr (DIRECT_EP) {
    float2 sw2[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      sw2[nt] = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
    }
    #pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      const int r0 = mBase + wm * WM + mr * 16 + gr;
      const int r1 = r0 + 8;
      const bool live0 = (r0 < M);
      const bool live1 = (r1 < M);
      uint4 cur0[NT / 4], cur1[NT / 4];
      if constexpr (ADD_RES) {
        #pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          cur0[g] = live0 ? *reinterpret_cast<const uint4*>(address(r0, nBase + wn * WN + g * 32 + q4 * 8)) : make_uint4(0, 0, 0, 0);
          cur1[g] = live1 ? *reinterpret_cast<const uint4*>(address(r1, nBase + wn * WN + g * 32 + q4 * 8)) : make_uint4(0, 0, 0, 0);
        }
      }
      if (live0) {
        const float sa0 = FP8 ? 1.0f : ((K_DIM == N_DIM && !sA) ? 1.f : sA[r0]);
        #pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          uint32_t v0 = pack_h2((float)acc[mr][4*g+0][0]*sa0*sw2[4*g+0].x, (float)acc[mr][4*g+0][1]*sa0*sw2[4*g+0].y);
          uint32_t v1 = pack_h2((float)acc[mr][4*g+1][0]*sa0*sw2[4*g+1].x, (float)acc[mr][4*g+1][1]*sa0*sw2[4*g+1].y);
          uint32_t v2 = pack_h2((float)acc[mr][4*g+2][0]*sa0*sw2[4*g+2].x, (float)acc[mr][4*g+2][1]*sa0*sw2[4*g+2].y);
          uint32_t v3 = pack_h2((float)acc[mr][4*g+3][0]*sa0*sw2[4*g+3].x, (float)acc[mr][4*g+3][1]*sa0*sw2[4*g+3].y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          if constexpr (ADD_RES) {
            half2* vh = reinterpret_cast<half2*>(&val);
            const half2* ch = reinterpret_cast<const half2*>(&cur0[g]);
            #pragma unroll
            for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(address(r0, nBase + wn * WN + g * 32 + q4 * 8)) = rotate(val,r0,nBase + wn * WN + g * 32);
        }
      }
      if (live1) {
        const float sa1 = FP8 ? 1.0f : ((K_DIM == N_DIM && !sA) ? 1.f : sA[r1]);
        #pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          uint32_t v0 = pack_h2((float)acc[mr][4*g+0][2]*sa1*sw2[4*g+0].x, (float)acc[mr][4*g+0][3]*sa1*sw2[4*g+0].y);
          uint32_t v1 = pack_h2((float)acc[mr][4*g+1][2]*sa1*sw2[4*g+1].x, (float)acc[mr][4*g+1][3]*sa1*sw2[4*g+1].y);
          uint32_t v2 = pack_h2((float)acc[mr][4*g+2][2]*sa1*sw2[4*g+2].x, (float)acc[mr][4*g+2][3]*sa1*sw2[4*g+2].y);
          uint32_t v3 = pack_h2((float)acc[mr][4*g+3][2]*sa1*sw2[4*g+3].x, (float)acc[mr][4*g+3][3]*sa1*sw2[4*g+3].y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          if constexpr (ADD_RES) {
            half2* vh = reinterpret_cast<half2*>(&val);
            const half2* ch = reinterpret_cast<const half2*>(&cur1[g]);
            #pragma unroll
            for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(address(r1, nBase + wn * WN + g * 32 + q4 * 8)) = rotate(val,r1,nBase + wn * WN + g * 32);
        }
      }
    }
  } else {
    if constexpr (STAGES == 3) __syncthreads();
    constexpr int C8_STRIDE = BN / 8;
    constexpr int SWZ_MASK = ((C8_STRIDE & 7) == 0) ? 7 : 3;
    #pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      #pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        int local_r = wm * WM + mr * 16 + hr * 8 + gr;
        int global_r = mBase + local_r;
        float sa = FP8 ? 1.0f : ((global_r < M) ? ((K_DIM == N_DIM && !sA) ? 1.f : sA[global_r]) : 0.0f);
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          float2 sw = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
          float v0 = (float)acc[mr][nt][hr * 2]     * sa * sw.x;
          float v1 = (float)acc[mr][nt][hr * 2 + 1] * sa * sw.y;
          const int col = (wn * NT + nt) * 8 + q4 * 2;
          const int dstCol = laneOrder32(col);
          const int swz = dstCol ^ ((local_r & SWZ_MASK) * 8);
          *reinterpret_cast<half2*>(&smem.ep[local_r * BN + swz]) = __floats2half2_rn(v0, v1);
        }
      }
    }
    __syncthreads();

    constexpr int EP_VECS = (BM * BN) / 8;
    constexpr int EP_FULL = EP_VECS / NTH, EP_REM = EP_VECS % NTH;
    auto store_ep = [&](int idx) {
      int r = (C8_STRIDE == 8) ? (idx >> 3) : ((C8_STRIDE == 16) ? (idx >> 4) : (idx / C8_STRIDE));
      int c8 = (C8_STRIDE == 8) ? (idx & 7) : ((C8_STRIDE == 16) ? (idx & 15) : (idx - r * C8_STRIDE));
      int gr_out = mBase + r;
      if (gr_out < M) {
        int sc8 = c8 ^ (r & SWZ_MASK);
        uint4 val = *reinterpret_cast<const uint4*>(&smem.ep[r * BN + sc8 * 8]);
        half* dst = address(gr_out, nBase + c8 * 8);
        if constexpr (ADD_RES) {
          uint4 cur = *reinterpret_cast<const uint4*>(dst);
          half2* vh = reinterpret_cast<half2*>(&val);
          const half2* ch = reinterpret_cast<const half2*>(&cur);
          #pragma unroll
          for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        }
        *reinterpret_cast<uint4*>(dst) = val;
      }
    };
    #pragma unroll
    for (int i = 0; i < EP_FULL; i++) store_ep(tid + i * NTH);
    if constexpr (EP_REM > 0) { if (tid < EP_REM) store_ep(tid + EP_FULL * NTH); }
  }
}

// ============================================================================
// FUSED DUAL-FFN INT8 (384 -> 1152x2) + SwiGLU -> Direct Group-64 / Group-128 INT8
// ============================================================================

template<int FixedK, int FixedN, int BM, int WM_W, int MB, int STAGES, bool OVERLAP = false>
__global__ void __launch_bounds__(WM_W * 2 * 32, MB)
dualFfnWmGrp64Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc, int runtimeK = 0
) {
  const int C_DIM = FixedK ? FixedK : runtimeK;
  const int FFN_DIM = FixedN ? FixedN : int(gridDim.y) * 64;
  constexpr int NTH = WM_W * 2 * 32;
  constexpr int WM = BM / WM_W;
  constexpr int MR = WM / 16;
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH;
  constexpr int W_FULL = W_VEC / NTH;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 64;
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (FixedK == 0 || FixedK % 64 != 0) {
      loadPartialK64<BM,NTH>(smem.a[st],A + (size_t)mBase*C_DIM,kOff,C_DIM);
      loadPartialK64<64,NTH>(smem.wu[st],W_up,kOff,C_DIM);
      loadPartialK64<64,NTH>(smem.wg[st],W_gt,kOff,C_DIM);
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw],  A    + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && NTH == 192 && W_VEC == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      if (tid < 64) {
        int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1 * C_DIM + kOff + (c1 << 4));
        cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1 * C_DIM + kOff + (c1 << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[MR][4][4], accG[MR][4][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^ bankXor64(br))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) {
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) {
        int ar = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
      }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
    }
  };

  const int KS = (C_DIM + 63) / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if constexpr (OVERLAP) {
        // The previous stage is free once every warp reaches this barrier.
        // Prefetch while computing instead of taking two barriers per step.
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
        comp(cur);
      } else {
        if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else             { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        comp(cur);
        if (ks + 1 < KS) __syncthreads();
      }
    }
  }

  if constexpr (!OVERLAP) __syncthreads();
  float* s_mx = reinterpret_cast<float*>(smem.a[0]);
  // Stage KS % STAGES precedes the last sync, even when KS is odd.
  half2* pairMax = reinterpret_cast<half2*>(smem.a[KS % STAGES]);
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0 = nTile * 128 + wn*32 + nt*8 + q4*2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  __half2 hp[MR * 2][4];
  half2 prevPeak;
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int ridx = mr * 2 + hr;
      int lr = wm*WM + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float sa = live ? sA[gr_out] : 0.0f;
      __half2 hmx = __float2half2_rn(0.0f);
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
        float2 th = fast_tanh2_opt(h0, h1);
        float su0 = fmaf(h0, th.x, h0), su1 = fmaf(h1, th.y, h1);
        hp[ridx][nt] = live ? __floats2half2_rn(su0 * g0, su1 * g1) : __float2half2_rn(0.0f);
        hmx = __hmax2(hmx, __habs2(hp[ridx][nt]));
      }
      if constexpr (OVERLAP) {
        static_assert(WM == 32);
        if (hr == 0) prevPeak = hmx;
        else {
          half2 m = __hmax2(__lows2half2(prevPeak,hmx),__highs2half2(prevPeak,hmx));
          m = __hmax2(m,__shfl_xor_sync(0xffffffffu,m,1));
          m = __hmax2(m,__shfl_xor_sync(0xffffffffu,m,2));
          if (q4 == 0) pairMax[wm*32 + mr*16 + gr*2 + wn] = m;
        }
      } else {
        float2 mf = __half22float2(hmx);
        float mx = fmaxf(mf.x, mf.y);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        if (q4 == 0) s_mx[wn * BM + lr] = mx;
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int ridx = mr * 2 + hr;
      int lr = wm*WM + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float mx;
      if constexpr (OVERLAP) {
        const half2* peak = pairMax + wm*32 + mr*16 + gr*2;
        half2 both = __hmax2(peak[0],peak[1]);
        mx = hr == 0 ? __low2float(both) : __high2float(both);
      } else
        mx = fmaxf(s_mx[lr], s_mx[BM + lr]);
      float mxC = fmaxf(mx, 1e-12f);
      float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
      float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
      float2 f0 = __half22float2(hp[ridx][0]), f1 = __half22float2(hp[ridx][1]);
      float2 f2 = __half22float2(hp[ridx][2]), f3 = __half22float2(hp[ridx][3]);
      uint32_t u0 = packNormalizedS8x4(f0.x*inv_s, f0.y*inv_s, f1.x*inv_s, f1.y*inv_s);
      uint32_t u1 = packNormalizedS8x4(f2.x*inv_s, f2.y*inv_s, f3.x*inv_s, f3.y*inv_s);
      const uint2 out8 = make_uint2(u0, u1);
      if (gr_out < Mp_alloc) {
        *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn*32 + q4*8) = out8;
        if (wn == 0 && q4 == 0) sP_col[(size_t)nTile * Mp_alloc + gr_out] = sc;
      }
    }
  }
}

template<int C_DIM, int FFN_DIM, int BM, int WM_W, int MB, int STAGES>
__global__ void __launch_bounds__(WM_W * 32, MB)
dualFfnGrp64Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc
) {
  constexpr int NTH = WM_W * 32;
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH;
  constexpr int W_FULL = W_VEC / NTH;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 64;
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw],  A    + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[8][4], accG[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; nt++)
    #pragma unroll
    for (int k = 0; k < 4; k++) { accU[nt][k] = 0; accG[nt][k] = 0; }

  auto comp = [&](int cur) {
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t aF[4];
      {
        int ar = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[0], aF[1], aF[2], aF[3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
      uint32_t bu0[2], bu1[2], bg0[2], bg1[2];
      {
        int br = (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        int sw = (br << 6) | ((bc ^ bankXor64(br)) << 4);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < 4; ntp++) {
        mma_s8_16832(accU[2*ntp], aF, bu0);
        mma_s8_16832(accU[2*ntp+1], aF, bu1);
        if (ntp + 1 < 4) {
          int br = (2*(ntp+1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
        }
        mma_s8_16832(accG[2*ntp], aF, bg0);
        mma_s8_16832(accG[2*ntp+1], aF, bg1);
        if (ntp + 1 < 4) {
          int br = (2*(ntp+1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
        }
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  #pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    int global_r = mBase + warp * 16 + hr * 8 + gr;
    bool live = (global_r < M);
    float sa = live ? sA[global_r] : 0.0f;
    float p[16];
    float mx = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      int c0 = nTile * 128 + nt * 8 + q4 * 2;
      float2 wu = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
      float2 wg = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
      float u0 = (float)accU[nt][hr*2] * sa * wu.x, u1 = (float)accU[nt][hr*2+1] * sa * wu.y;
      float g0 = (float)accG[nt][hr*2] * sa * wg.x, g1 = (float)accG[nt][hr*2+1] * sa * wg.y;
      float h0 = 0.5f * u0, h1 = 0.5f * u1;
      float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
      float v0 = live ? (su0 * g0) : 0.0f;
      float v1 = live ? (su1 * g1) : 0.0f;
      p[2*nt] = v0; p[2*nt+1] = v1;
      mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    float mxC = fmaxf(mx, 1e-12f);
    float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
    float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;

    uint32_t x[4];
    #pragma unroll
    for (int k = 0; k < 4; k++)
      x[k] = packNormalizedS8x4(p[4*k]*inv_s, p[4*k+1]*inv_s, p[4*k+2]*inv_s, p[4*k+3]*inv_s);
    const uint2 lo8 = make_uint2(x[0], x[1]);
    const uint2 hi8 = make_uint2(x[2], x[3]);
    if (global_r < Mp_alloc) {
      int8_t* dst = P_i8 + (size_t)global_r * FFN_DIM + nBase;
      *reinterpret_cast<uint2*>(dst + q4 * 8)      = lo8;
      *reinterpret_cast<uint2*>(dst + 32 + q4 * 8) = hi8;
      if (q4 == 0) sP_col[(size_t)nTile * Mp_alloc + global_r] = sc;
    }
  }
}

template<int C_DIM, int FFN_DIM>
__global__ void __launch_bounds__(256, 2)
dualFfnGrp128Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc
) {
  __shared__ __align__(16) struct {
    int8_t a[2][64 * 64];
    int8_t wu[2][128 * 64];
    int8_t wg[2][128 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * 64, nBase = nTile * 128;

  const int8_t* W_base = W_ug + (size_t)(2 * nTile) * 128 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
    const int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
    cp_async16(&smem.a[st][sw0],  A      + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wu[st][sw0], W_base + (size_t)(r0      ) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wg[st][sw0], W_base + (size_t)(r0 +  64) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wu[st][sw1], W_base + (size_t)(r0 + 128) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wg[st][sw1], W_base + (size_t)(r0 + 192) * C_DIM + kOff + (c0 << 4));
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[2][4][4], accG[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*32 + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^ bankXor64(br))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      { int br = wn*32 + (2+(lane>>4))*8 + (lane&7), bc = kk*2+((lane>>3)&1); ldmatrix_x4(bu0[0],bu0[1],bu1[0],bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]); }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      { int br = wn*32 + (2+(lane>>4))*8 + (lane&7), bc = kk*2+((lane>>3)&1); ldmatrix_x4(bg0[0],bg0[1],bg1[0],bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]); }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) { int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2+((lane>>3)&1); ldmatrix_x4(bu0[0],bu0[1],bu1[0],bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]); }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) { int ar = wm*32 + ((lane>>3)&1)*8 + (lane&7), ac = 2+(lane>>4); ldmatrix_x4(aF[0][0],aF[0][1],aF[0][2],aF[0][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]); }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*32 + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2+(lane>>4);
        ldmatrix_x4(aF[1][0],aF[1][1],aF[1][2],aF[1][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2+((lane>>3)&1);
        ldmatrix_x4(bg0[0],bg0[1],bg1[0],bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  ld(0, 0);
  #pragma unroll
  for (int ks = 0; ks < KS; ks++) {
    int cur = ks & 1;
    if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
    else             { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();
    comp(cur);
    if (ks + 1 < KS) __syncthreads();
  }
  __syncthreads();

  float* s_amax = reinterpret_cast<float*>(&smem.a[0][0]);
  const int subT = 2 * nTile + (wn >> 1);
  const int subW = wn & 1;
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0_ = subT * 128 + subW * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_ + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  uint32_t hp[2][2][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int lr = wm*32 + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float sa = live ? sA[gr_out] : 0.0f;
      half2 peak = __float2half2_rn(0.0f);
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
        float2 th = fast_tanh2_opt(h0, h1);
        float su0 = fmaf(h0, th.x, h0), su1 = fmaf(h1, th.y, h1);
        float v0 = live ? fminf(fmaxf(su0 * g0, -65000.0f), 65000.0f) : 0.0f;
        float v1 = live ? fminf(fmaxf(su1 * g1, -65000.0f), 65000.0f) : 0.0f;
        hp[mr][hr][nt] = pack_h2(v0, v1);
        peak = __hmax2(peak,__habs2(*reinterpret_cast<half2*>(&hp[mr][hr][nt])));
      }
      float amax = fmaxf(__low2float(peak), __high2float(peak));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      if (q4 == 0) s_amax[lr * 4 + wn] = amax;
    }
  }
  __syncthreads();
  float* sColOut = sP_col + (size_t)nTile * Mp_alloc;
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int lr = wm*32 + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float amax = fmaxf(fmaxf(s_amax[lr*4+0], s_amax[lr*4+1]), fmaxf(s_amax[lr*4+2], s_amax[lr*4+3]));
      float mxC = fmaxf(amax, 1e-12f);
      float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
      float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
      float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&hp[mr][hr][0]));
      float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&hp[mr][hr][1]));
      float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&hp[mr][hr][2]));
      float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&hp[mr][hr][3]));
      uint32_t u0 = packNormalizedS8x4(p0.x*inv_s, p0.y*inv_s, p1.x*inv_s, p1.y*inv_s);
      uint32_t u1 = packNormalizedS8x4(p2.x*inv_s, p2.y*inv_s, p3.x*inv_s, p3.y*inv_s);
      const uint2 out8 = make_uint2(u0, u1);
      if (gr_out < Mp_alloc) {
        *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn*32 + q4*8) = out8;
        if (wn == 0 && q4 == 0) sColOut[gr_out] = sc;
      }
    }
  }
}

// ============================================================================
// High-Throughput Warp-M-Tiled Dual-FFN Grp128 Kernel (BM=128/96/64, BN=128)
// 175 OPS/byte (+33% vs Grp64!), branchless cp.async16, STAGES=2 or 3!
// ============================================================================

template<int C_DIM, int FFN_DIM, int BM, int WM_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * 4 * 32, MB)
dualFfnWmGrp128Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc
) {
  constexpr int WN_W = 4;
  constexpr int NTH = WM_W * WN_W * 32; // 512 (BM=128), 384 (BM=96), 256 (BM=64)
  union SmemU {
    struct {
      int8_t a[STAGES][BM * 64];
      int8_t wu[STAGES][128 * 64];
      int8_t wg[STAGES][128 * 64];
    } main;
    float amax[BM * 4];
  };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemU& smem = *reinterpret_cast<SmemU*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  const int lin=blockIdx.y*gridDim.x+blockIdx.x;
  const int mTile=lin/(FFN_DIM/128), nTile=lin%(FFN_DIM/128);
  const int mBase = mTile * BM, nBase = nTile * 128;
  const int8_t* W_base = W_ug + (size_t)(2 * nTile) * 128 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && NTH == 512) {
      const int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
      const int ru = (r & 63) + ((r >> 6) << 7);
      cp_async16(&smem.main.a[st][sw],  A      + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      cp_async16(&smem.main.wu[st][sw], W_base + (size_t)(ru       ) * C_DIM + kOff + (c << 4));
      cp_async16(&smem.main.wg[st][sw], W_base + (size_t)(ru + 64  ) * C_DIM + kOff + (c << 4));
    } else if constexpr (BM == 96 && NTH == 384) {
      const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      const int ru0 = (r0 & 63) + ((r0 >> 6) << 7);
      cp_async16(&smem.main.a[st][sw0],  A      + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.main.wu[st][sw0], W_base + (size_t)(ru0       ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.main.wg[st][sw0], W_base + (size_t)(ru0 + 64  ) * C_DIM + kOff + (c0 << 4));
      if (tid < 128) {
        const int r1 = 96 + (tid >> 2), sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
        const int ru1 = (r1 & 63) + 128;
        cp_async16(&smem.main.wu[st][sw1], W_base + (size_t)(ru1     ) * C_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.wg[st][sw1], W_base + (size_t)(ru1 + 64) * C_DIM + kOff + (c0 << 4));
      }
    } else {
      // BM == 64, NTH == 256
      const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      const int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.main.a[st][sw0],  A      + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.main.wu[st][sw0], W_base + (size_t)(r0        ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.main.wg[st][sw0], W_base + (size_t)(r0 + 64   ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.main.wu[st][sw1], W_base + (size_t)(r0 + 128  ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.main.wg[st][sw1], W_base + (size_t)(r0 + 192  ) * C_DIM + kOff + (c0 << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[2][4][4], accG[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = (lane >> 4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
    }
    {
      int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = ((lane >> 3) & 1), sw = (br << 6) | ((bc ^ bankXor64(br)) << 4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.main.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.main.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      { int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1); ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.main.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]); }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      { int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1); ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.main.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]); }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) { int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1); ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.main.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]); }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) { int ar = wm * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4); ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]); }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm * 32 + 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.main.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 1 < KS) ld(cur ^ 1,ks+1);
      comp(cur);
    }
  }
  __shared__ float amaxBuf[BM*2];

  const int subT = 2 * nTile + (wn >> 1);
  const int subW = wn & 1;
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0_ = subT * 128 + subW * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_ + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  half2 hp[2][2][4];
  half2 prev;
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int gr_out = mBase + wm * 32 + mr * 16 + hr * 8 + gr;
      float sa = sA[gr_out];
      half2 peak = __float2half2_rn(0.0f);
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * swg[nt].y;
        float2 th = fast_tanh2_opt(h0, h1);
        float su0 = fmaf(h0, th.x, h0), su1 = fmaf(h1, th.y, h1);
        float v0 = su0 * g0;
        float v1 = su1 * g1;
        half2 val = __floats2half2_rn(v0, v1);
        val = __hmin2(__hmax2(val,__float2half2_rn(-65504.0f)),__float2half2_rn(65504.0f));
        hp[mr][hr][nt] = val;
        peak = __hmax2(peak, __habs2(val));
      }
      if(hr==0) prev = peak;
      else {
        half2 m=__hmax2(__lows2half2(prev,peak),__highs2half2(prev,peak));
        m=__hmax2(m,__shfl_xor_sync(0xffffffff,m,1));
        m=__hmax2(m,__shfl_xor_sync(0xffffffff,m,2));
        if(q4==0)reinterpret_cast<half2*>(amaxBuf)[(wm*16+mr*8+gr)*4+wn]=m;
      }
    }
  }
  __syncthreads();
  float* sColOut = sP_col + (size_t)nTile * Mp_alloc;
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int lr = wm * 32 + mr * 16 + hr * 8 + gr;
      int gr_out = mBase + lr;

      const auto* a=reinterpret_cast<const half2*>(amaxBuf)+(wm*16+mr*8+gr)*4;
      half2 max2=__hmax2(__hmax2(a[0],a[1]),__hmax2(a[2],a[3]));
      float amax = hr ? __high2float(max2) : __low2float(max2);
      float mxC = fmaxf(amax, 0.001953125f);
      float sc = mxC * (1.0f / 127.0f);
      float inv_s = 127.f * fast_rcp(mxC);
      half2 inv = __float2half2_rn(inv_s);
      const half2* pairs = hp[mr][hr];
      uint32_t u0 = packS8HalfPairs(pairs[0], pairs[1], inv);
      uint32_t u1 = packS8HalfPairs(pairs[2], pairs[3], inv);
      const uint2 out8 = make_uint2(u0, u1);
      if (gr_out < Mp_alloc) {
        *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) = out8;
        if (wn == 0 && q4 == 0) sColOut[gr_out] = sc * sA[gr_out];
      }
    }
  }
}

// ============================================================================
// ZERO-SMEM, ZERO-BARRIER Dual-FFN Kernels (BN=128 & BN=64):
//   OUT_KIND == 1: Direct FP16 [M, 1152] (feeds fp16ToInt8RowQuant + PerTok Down)
//   OUT_KIND == 2: Direct MXFP8 [Mp, 1152] + SWIZZLE_32_4_4 UE8M0 (SM 12.0!)
// ============================================================================

template<int C_DIM, int FFN_DIM, int BM, int WM_W, int STAGES, int MB, int OUT_KIND>
__global__ void __launch_bounds__(WM_W * 4 * 32, MB)
dualFfnWm128OutKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  void* __restrict__ P_out,     // half* (OUT_KIND==1) or uint8_t* MXFP8 (2) or E4M3 (3)
  uint8_t* __restrict__ P_swz,  // SWIZZLE_32_4_4 scale (OUT_KIND==2 only)
  int M, int Mp
) {
  constexpr int WN_W = 4;
  constexpr int NTH = WM_W * WN_W * 32;
  struct SmemS {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][128 * 64];
    int8_t wg[STAGES][128 * 64];
  };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemS& smem = *reinterpret_cast<SmemS*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 128;
  const int8_t* W_base = W_ug + (size_t)(2 * nTile) * 128 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && NTH == 512) {
      const int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
      const int ru = (r & 63) + ((r >> 6) << 7);
      cp_async16(&smem.a[st][sw],  A      + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      cp_async16(&smem.wu[st][sw], W_base + (size_t)(ru       ) * C_DIM + kOff + (c << 4));
      cp_async16(&smem.wg[st][sw], W_base + (size_t)(ru + 64  ) * C_DIM + kOff + (c << 4));
    } else if constexpr (BM == 96 && NTH == 384) {
      const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      const int ru0 = (r0 & 63) + ((r0 >> 6) << 7);
      cp_async16(&smem.a[st][sw0],  A      + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_base + (size_t)(ru0       ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_base + (size_t)(ru0 + 64  ) * C_DIM + kOff + (c0 << 4));
      if (tid < 128) {
        const int r1 = 96 + (tid >> 2), sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
        const int ru1 = (r1 & 63) + 128;
        cp_async16(&smem.wu[st][sw1], W_base + (size_t)(ru1     ) * C_DIM + kOff + (c0 << 4));
        cp_async16(&smem.wg[st][sw1], W_base + (size_t)(ru1 + 64) * C_DIM + kOff + (c0 << 4));
      }
    } else {
      const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      const int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0],  A      + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_base + (size_t)(r0        ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_base + (size_t)(r0 + 64   ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw1], W_base + (size_t)(r0 + 128  ) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw1], W_base + (size_t)(r0 + 192  ) * C_DIM + kOff + (c0 << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[2][4][4], accG[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = (lane >> 4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
    }
    {
      int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = ((lane >> 3) & 1), sw = (br << 6) | ((bc ^ bankXor64(br)) << 4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      { int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1); ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]); }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      { int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1); ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]); }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) { int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1); ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]); }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) { int ar = wm * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4); ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]); }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm * 32 + 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // ZERO-SMEM, ZERO-BARRIER Epilogue!
  const int subT = 2 * nTile + (wn >> 1);
  const int subW = wn & 1;
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0_ = subT * 128 + subW * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_ + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  constexpr int K_SB = FFN_DIM / 128;

  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int gr_out = mBase + wm * 32 + mr * 16 + hr * 8 + gr;
      const bool live = (gr_out < M);
      const float sa = live ? sA[gr_out] : 0.0f;
      if constexpr (OUT_KIND == 1) {
        uint32_t v[4];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
          float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
          float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
          float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
          float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
          v[nt] = live ? pack_h2(fminf(fmaxf(su0 * g0, -65000.0f), 65000.0f),
                                 fminf(fmaxf(su1 * g1, -65000.0f), 65000.0f)) : 0u;
        }
        if (live) {
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(P_out) + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) =
            make_uint4(v[0], v[1], v[2], v[3]);
        }
      } else {
        float p[8];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
          float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
          float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
          float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
          float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
          p[2*nt]   = live ? (su0 * g0) : 0.0f;
          p[2*nt+1] = live ? (su1 * g1) : 0.0f;
        }
        float inv_s = 1.0f;
        uint8_t e8 = 0;
        if constexpr (OUT_KIND == 2) {
          float amax = fmaxf(fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3]))),
                             fmaxf(fmaxf(fabsf(p[4]), fabsf(p[5])), fmaxf(fabsf(p[6]), fabsf(p[7]))));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
        }
        uint32_t b0 = live ? float2_to_fp8x2(p[0]*inv_s, p[1]*inv_s) : 0u;
        uint32_t b1 = live ? float2_to_fp8x2(p[2]*inv_s, p[3]*inv_s) : 0u;
        uint32_t b2 = live ? float2_to_fp8x2(p[4]*inv_s, p[5]*inv_s) : 0u;
        uint32_t b3 = live ? float2_to_fp8x2(p[6]*inv_s, p[7]*inv_s) : 0u;
        uint2 out8;
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
        if (gr_out < Mp) {
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(P_out) + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) = out8;
          if (OUT_KIND == 2 && q4 == 0) P_swz[swz_scale_off(gr_out, (nBase + wn * 32) >> 5, K_SB)] = e8;
        }
      }
    }
  }
}

template<int C_DIM, int FFN_DIM, int BM, int WM_W, int STAGES, int MB, int OUT_KIND, bool FP8_INPUT = false>
__global__ void __launch_bounds__(WM_W * 2 * 32, MB)
dualFfnWm64OutKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  void* __restrict__ P_out,     // half* (OUT_KIND==1) or uint8_t* MXFP8 (2) or E4M3 (3)
  uint8_t* __restrict__ P_swz,  // SWIZZLE_32_4_4 scale (OUT_KIND==2 only)
  int M, int Mp
) {
  constexpr int NTH = WM_W * 2 * 32;
  constexpr int WM = BM / WM_W;
  constexpr int MR = WM / 16;
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  static_assert(!FP8_INPUT || OUT_KIND == 3);
  constexpr int numN = FFN_DIM / 64;
  const int numM = gridDim.x;
  const int lin = blockIdx.y * numM + blockIdx.x;
  int mTile, nTile;
  if constexpr (FP8_INPUT) {
    mTile = lin / numN;
    nTile = lin % numN;
  } else {
    constexpr int GROUP_M = 8;
    const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
    const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
    mTile = firstM + (inGrp % gm);
    nTile = inGrp / gm;
  }
  const int mBase = mTile * BM, nBase = nTile * 64;
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw],  A    + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      if (tid < 64) {
        int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1 * C_DIM + kOff + (c1 << 4));
        cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1 * C_DIM + kOff + (c1 << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  alignas(4) std::conditional_t<FP8_INPUT, half, int32_t> accU[MR][4][4], accG[MR][4][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^ bankXor64(br))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_gemm_16832(accU[0][0], aF[0], bu0); mma_gemm_16832(accU[0][1], aF[0], bu1);
      mma_gemm_16832(accU[1][0], aF[1], bu0); mma_gemm_16832(accU[1][1], aF[1], bu1);
      { int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1); ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]); }
      mma_gemm_16832(accG[0][0], aF[0], bg0); mma_gemm_16832(accG[0][1], aF[0], bg1);
      mma_gemm_16832(accG[1][0], aF[1], bg0); mma_gemm_16832(accG[1][1], aF[1], bg1);
      { int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1); ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]); }
      mma_gemm_16832(accU[0][2], aF[0], bu0); mma_gemm_16832(accU[0][3], aF[0], bu1);
      mma_gemm_16832(accU[1][2], aF[1], bu0); mma_gemm_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) { int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1); ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^ bankXor64(br))<<4)]); }
      mma_gemm_16832(accG[0][2], aF[0], bg0); mma_gemm_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) { int ar = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4); ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]); }
      mma_gemm_16832(accG[1][2], aF[1], bg0); mma_gemm_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // ZERO-SMEM, ZERO-BARRIER Epilogue!
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0 = nTile * 128 + wn * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  constexpr int K_SB = FFN_DIM / 128;

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int gr_out = mBase + wm * WM + mr * 16 + hr * 8 + gr;
      const bool live = (gr_out < M);
      const float sa = (!FP8_INPUT && live) ? sA[gr_out] : 0.0f;
      if constexpr (FP8_INPUT) {
        half2 v[4];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          half2 h = __hmul2(*reinterpret_cast<const half2*>(&accU[mr][nt][hr*2]), __float22half2_rn(swu[nt]));
          half2 g = __hmul2(*reinterpret_cast<const half2*>(&accG[mr][nt][hr*2]), __float22half2_rn(swg[nt]));
          half2 t;
          asm("tanh.approx.f16x2 %0, %1;" : "=r"(*reinterpret_cast<uint32_t*>(&t)) : "r"(*reinterpret_cast<uint32_t*>(&h)));
          v[nt] = __hmul2(__hfma2(h, t, h), g);
        }
        if (live)
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(P_out) + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) =
            make_uint2(packE4M3x4(v[0], v[1]), packE4M3x4(v[2], v[3]));
      } else if constexpr (OUT_KIND == 1) {
        uint32_t v[4];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
          float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
          float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
          float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
          float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
          v[nt] = live ? pack_h2(fminf(fmaxf(su0 * g0, -65000.0f), 65000.0f),
                                 fminf(fmaxf(su1 * g1, -65000.0f), 65000.0f)) : 0u;
        }
        if (live) {
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(P_out) + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) =
            make_uint4(v[0], v[1], v[2], v[3]);
        }
      } else {
        float p[8];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
          float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
          float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
          float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
          float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
          p[2*nt]   = live ? (su0 * g0) : 0.0f;
          p[2*nt+1] = live ? (su1 * g1) : 0.0f;
        }
        float inv_s = 1.0f;
        uint8_t e8 = 0;
        if constexpr (OUT_KIND == 2) {
          float amax = fmaxf(fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3]))),
                             fmaxf(fmaxf(fabsf(p[4]), fabsf(p[5])), fmaxf(fabsf(p[6]), fabsf(p[7]))));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
        }
        uint32_t b0 = live ? float2_to_fp8x2(p[0]*inv_s, p[1]*inv_s) : 0u;
        uint32_t b1 = live ? float2_to_fp8x2(p[2]*inv_s, p[3]*inv_s) : 0u;
        uint32_t b2 = live ? float2_to_fp8x2(p[4]*inv_s, p[5]*inv_s) : 0u;
        uint32_t b3 = live ? float2_to_fp8x2(p[6]*inv_s, p[7]*inv_s) : 0u;
        uint2 out8;
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
        if (gr_out < Mp) {
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(P_out) + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) = out8;
          if (OUT_KIND == 2 && q4 == 0) P_swz[swz_scale_off(gr_out, (nBase + wn * 32) >> 5, K_SB)] = e8;
        }
      }
    }
  }
}

// ============================================================================
// Group-32 INT8 OUT GEMM (+Residual), Group-64 & Group-128 INT8 DOWN GEMM (+Residual)
// ============================================================================

template<int FixedK, int FixedN, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB = 2, int UNR = 4, bool OVERLAP = false>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmOutGrp32Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc, int runtimeK = 0
) {
  const int K_DIM = FixedK ? FixedK : runtimeK;
  const int N_DIM = FixedN ? FixedN : int(gridDim.y) * BN;
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 64) / 16, W_VEC = (BN * 64) / 16;
  __shared__ __align__(16) struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][BN * 64]; } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (FixedK == 0 || FixedK % 64 != 0) {
      loadPartialK64<BM,NTH>(smem.a[st],A + (size_t)mBase*K_DIM,kOff,K_DIM);
      loadPartialK64<BN,NTH>(smem.w[st],W + (size_t)nBase*K_DIM,kOff,K_DIM);
    } else if constexpr (A_VEC == 512 && NTH == 256 && W_VEC == 512) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 256 && W_VEC == 512 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 384 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && W_VEC == 256 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else {
      #pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.w[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    if constexpr (MR == 2 && NT == 4) {
      int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        if constexpr (FixedK == 0 || FixedK % 64 != 0) if (ks * 2 + kk >= K_DIM / 32) continue;
        const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
        float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
        float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
        float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
        float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
        uint32_t a0[4], a1[4], b[2][4];
        {
          int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          int ar1 = ar0 + 16;
          ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | ((ac ^ bankXor64(ar0)) << 4)]);
          ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | ((ac ^ bankXor64(ar1)) << 4)]);
          int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br0 << 6) | ((bc ^ bankXor64(br0)) << 4)]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int c = ntp & 1, nxt = c ^ 1;
          if (ntp + 1 < NT / 2) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          }
          int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
          mma_s8_16832(t00, a0, &b[c][0]); mma_s8_16832(t01, a0, &b[c][2]);
          mma_s8_16832(t10, a1, &b[c][0]); mma_s8_16832(t11, a1, &b[c][2]);
          accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
          accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
          accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
          accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
          accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
          accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
          accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
          accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
          accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
          accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
          accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
          accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
          accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
          accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
          accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
          accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
        }
      }
    } else {
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        if constexpr (FixedK == 0 || FixedK % 64 != 0) if (ks * 2 + kk >= K_DIM / 32) continue;
        const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
        uint32_t aF[MR][4];
        float sa0[MR], sa1[MR];
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = kk*2 + (lane>>4);
          ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
          int gr0 = mBase + wm*WM + mr*16 + gr;
          sa0[mr] = (gr0 < M) ? __ldg(sCol + gr0) : 0.0f;
          sa1[mr] = (gr0 + 8 < M) ? __ldg(sCol + gr0 + 8) : 0.0f;
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int br = wn*WN + (2*ntp + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
          uint32_t b0[2], b1[2];
          ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) {
            int32_t t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0};
            mma_s8_16832(t0, aF[mr], b0);
            mma_s8_16832(t1, aF[mr], b1);
            accF[mr][2*ntp][0]   = fmaf((float)t0[0], sa0[mr], accF[mr][2*ntp][0]);
            accF[mr][2*ntp][1]   = fmaf((float)t0[1], sa0[mr], accF[mr][2*ntp][1]);
            accF[mr][2*ntp][2]   = fmaf((float)t0[2], sa1[mr], accF[mr][2*ntp][2]);
            accF[mr][2*ntp][3]   = fmaf((float)t0[3], sa1[mr], accF[mr][2*ntp][3]);
            accF[mr][2*ntp+1][0] = fmaf((float)t1[0], sa0[mr], accF[mr][2*ntp+1][0]);
            accF[mr][2*ntp+1][1] = fmaf((float)t1[1], sa0[mr], accF[mr][2*ntp+1][1]);
            accF[mr][2*ntp+1][2] = fmaf((float)t1[2], sa1[mr], accF[mr][2*ntp+1][2]);
            accF[mr][2*ntp+1][3] = fmaf((float)t1[3], sa1[mr], accF[mr][2*ntp+1][3]);
          }
        }
      }
    }
  };

  const int KS = (K_DIM + 63) / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if constexpr (OVERLAP) {
        // The previous stage is free once every warp reaches this barrier.
        // Prefetch while computing instead of taking two barriers per step.
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
        comp(cur, ks);
      } else {
        if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else             { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        comp(cur, ks);
        if (ks + 1 < KS) __syncthreads();
      }
    }
  }

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    #pragma unroll
    for (int g = 0; g < NT / 4; g++) {
      const int colBase = nBase + wn*WN + g*32;
      float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
      float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
      float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
      float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
      if (r0 < M) {
        uint4 cur0 = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*sw0.x, accF[mr][4*g+0][1]*sw0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*sw1.x, accF[mr][4*g+1][1]*sw1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*sw2.x, accF[mr][4*g+2][1]*sw2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*sw3.x, accF[mr][4*g+3][1]*sw3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur0);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
      if (r1 < M) {
        uint4 cur1 = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*sw0.x, accF[mr][4*g+0][3]*sw0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*sw1.x, accF[mr][4*g+1][3]*sw1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*sw2.x, accF[mr][4*g+2][3]*sw2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*sw3.x, accF[mr][4*g+3][3]*sw3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur1);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

template<int C>
__global__ void __launch_bounds__(512, 1)
gemmOutGrp32W16Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  __shared__ __align__(16) struct { int8_t a[3][128 * 64]; int8_t w[3][128 * 64]; } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = C / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * 128, nBase = (inGrp / gm) * 128;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
    cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * C + kOff + (c << 4));
    cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * C + kOff + (c << 4));
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    int r00 = mBase + wm * 32 + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      uint32_t a0[4], a1[4], b0[4], b1[4];
      {
        int ar0 = wm * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        int ar1 = ar0 + 16;
        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | ((ac ^ bankXor64(ar0)) << 4)]);
        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | ((ac ^ bankXor64(ar1)) << 4)]);
      }
      {
        int br0 = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        int br1 = br0 + 16;
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0 << 6) | ((bc ^ bankXor64(br0)) << 4)]);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br1 << 6) | ((bc ^ bankXor64(br1)) << 4)]);
      }
      auto dp = [&](int ntp, const uint32_t b[4]) {
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        mma_s8_16832(t00, a0, &b[0]); mma_s8_16832(t01, a0, &b[2]);
        mma_s8_16832(t10, a1, &b[0]); mma_s8_16832(t11, a1, &b[2]);
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      };
      dp(0, b0); dp(1, b1);
    }
  };

  constexpr int KS = C / 64;
  ld(0, 0); ld(1, 1);
  #pragma unroll
  for (int ks = 0; ks < KS; ks++) {
    if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
    else             asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
    comp(ks % 3, ks);
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * 32 + mr * 16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * C + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0]*w0.x, accF[mr][0][1]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0]*w1.x, accF[mr][1][1]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0]*w2.x, accF[mr][2][1]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0]*w3.x, accF[mr][3][1]*w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * C + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * C + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2]*w0.x, accF[mr][0][3]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2]*w1.x, accF[mr][1][3]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2]*w2.x, accF[mr][2][3]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2]*w3.x, accF[mr][3][3]*w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * C + colBase + q4 * 8) = val;
    }
  }
}

template<int FixedK, int FixedN, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB = 2, int UNR = 18, bool OVERLAP = false>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmDnGrp64Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc, int runtimeK = 0
) {
  const int K_DIM = FixedK ? FixedK : runtimeK;
  const int N_DIM = FixedN ? FixedN : int(gridDim.y) * BN;
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 64) / 16, W_VEC = (BN * 64) / 16;
  __shared__ __align__(16) struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][BN * 64]; } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 512 && NTH == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 256 && W_VEC == 512 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 384 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 384 && W_VEC == 256 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else {
      #pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.w[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    const float* sCol = sA_col + (size_t)ks * Mp_alloc;
    if constexpr (MR == 2 && NT == 4) {
      int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ar1 = ar0 + 16, ac_hi = (lane >> 4);
      int bc_lo = ((lane >> 3) & 1);
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        uint32_t a0[4], a1[4], b[2][4];
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br << 6) | ((bc_lo ^ bankXor64(br)) << 4)]);
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | (((kk * 2 + ac_hi) ^ bankXor64(ar0)) << 4)]);
          ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | (((kk * 2 + ac_hi) ^ bankXor64(ar1)) << 4)]);
          if (kk == 0) {
            ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], &smem.w[cur][(br << 6) | (((2 + bc_lo) ^ bankXor64(br)) << 4)]);
          }
          mma_s8_16832(t00, a0, &b[kk][0]); mma_s8_16832(t01, a0, &b[kk][2]);
          mma_s8_16832(t10, a1, &b[kk][0]); mma_s8_16832(t11, a1, &b[kk][2]);
        }
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      }
    } else {
      #pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        uint32_t aF[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = kk*2 + (lane>>4);
          ldmatrix_x4(aF[kk][0], aF[kk][1], aF[kk][2], aF[kk][3], &smem.a[cur][(ar<<6)|((ac^ bankXor64(ar))<<4)]);
        }
        int gr0 = mBase + wm*WM + mr*16 + gr;
        float sa0 = (gr0 < M) ? __ldg(sCol + gr0) : 0.0f;
        float sa1 = (gr0 + 8 < M) ? __ldg(sCol + gr0 + 8) : 0.0f;
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int32_t t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0};
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            int br = wn*WN + (2*ntp + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
            uint32_t b0[2], b1[2];
            ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br<<6)|((bc^ bankXor64(br))<<4)]);
            mma_s8_16832(t0, aF[kk], b0);
            mma_s8_16832(t1, aF[kk], b1);
          }
          accF[mr][2*ntp][0]   = fmaf((float)t0[0], sa0, accF[mr][2*ntp][0]);
          accF[mr][2*ntp][1]   = fmaf((float)t0[1], sa0, accF[mr][2*ntp][1]);
          accF[mr][2*ntp][2]   = fmaf((float)t0[2], sa1, accF[mr][2*ntp][2]);
          accF[mr][2*ntp][3]   = fmaf((float)t0[3], sa1, accF[mr][2*ntp][3]);
          accF[mr][2*ntp+1][0] = fmaf((float)t1[0], sa0, accF[mr][2*ntp+1][0]);
          accF[mr][2*ntp+1][1] = fmaf((float)t1[1], sa0, accF[mr][2*ntp+1][1]);
          accF[mr][2*ntp+1][2] = fmaf((float)t1[2], sa1, accF[mr][2*ntp+1][2]);
          accF[mr][2*ntp+1][3] = fmaf((float)t1[3], sa1, accF[mr][2*ntp+1][3]);
        }
      }
    }
  };

  const int KS = K_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if constexpr (OVERLAP) {
        // The previous stage is free once every warp reaches this barrier.
        // Prefetch while computing instead of taking two barriers per step.
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
        comp(cur, ks);
      } else {
        if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else             { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        comp(cur, ks);
        if (ks + 1 < KS) __syncthreads();
      }
    }
  }

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*w0.x, accF[mr][4*g+0][1]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*w1.x, accF[mr][4*g+1][1]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*w2.x, accF[mr][4*g+2][1]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*w3.x, accF[mr][4*g+3][1]*w3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
    }
    if (r1 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*w0.x, accF[mr][4*g+0][3]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*w1.x, accF[mr][4*g+1][3]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*w2.x, accF[mr][4*g+2][3]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*w3.x, accF[mr][4*g+3][3]*w3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

template<int K_DIM, int N_DIM>
__global__ void __launch_bounds__(512, 1)
gemmDnGrp64W16Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  __shared__ __align__(16) struct { int8_t a[3][128 * 64]; int8_t w[3][128 * 64]; } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * 128, nBase = (inGrp / gm) * 128;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
    cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
    cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    const float* sCol = sA_col + (size_t)ks * Mp_alloc;
    int r00 = mBase + wm * 32 + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
    float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
    float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
    float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
    float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
    uint32_t aF[2][2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; kk++)
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
    uint32_t b0[4], b1[4];
    {
      int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br << 6) | ((bc0 ^ bankXor64(br)) << 4)]);
    }
    #pragma unroll
    for (int ntp = 0; ntp < 2; ntp++) {
      int br = wn * 32 + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
      ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br << 6) | ((bc1 ^ bankXor64(br)) << 4)]);
      int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
      mma_s8_16832(t00, aF[0][0], &b0[0]); mma_s8_16832(t01, aF[0][0], &b0[2]);
      mma_s8_16832(t10, aF[0][1], &b0[0]); mma_s8_16832(t11, aF[0][1], &b0[2]);
      if (ntp == 0) {
        int brN = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(brN << 6) | ((bc0 ^ bankXor64(brN)) << 4)]);
      }
      mma_s8_16832(t00, aF[1][0], &b1[0]); mma_s8_16832(t01, aF[1][0], &b1[2]);
      mma_s8_16832(t10, aF[1][1], &b1[0]); mma_s8_16832(t11, aF[1][1], &b1[2]);
      accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
      accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
      accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
      accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
      accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
      accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
      accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
      accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
      accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
      accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
      accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
      accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
      accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
      accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
      accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
      accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
    }
  };

  constexpr int KS = K_DIM / 64;
  ld(0, 0); ld(1, 1);
  #pragma unroll 18
  for (int ks = 0; ks < KS; ks++) {
    if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
    else             asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
    comp(ks % 3, ks);
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * 32 + mr * 16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0]*w0.x, accF[mr][0][1]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0]*w1.x, accF[mr][1][1]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0]*w2.x, accF[mr][2][1]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0]*w3.x, accF[mr][3][1]*w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2]*w0.x, accF[mr][0][3]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2]*w1.x, accF[mr][1][3]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2]*w2.x, accF[mr][2][3]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2]*w3.x, accF[mr][3][3]*w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8) = val;
    }
  }
}

template<int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmDnGrp128Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W;
  __shared__ __align__(16) struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][BN * 64]; } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && BN == 128 && NTH == 512) {
      int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
      cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    } else if constexpr (BM == 96 && BN == 128 && NTH == 384) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      if (tid < 128) {
        int r1 = 96 + (tid >> 2), sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
      }
    } else if constexpr (BM == 64 && BN == 128 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 128 && BN == 64 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 64 && BN == 96 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int r1 = (tid + 192) >> 2, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
      if (tid < 64) cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 96 && BN == 64 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int r1 = (tid + 192) >> 2, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;
  int32_t accI[2][4][4];
  const int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
  constexpr int KS = K_DIM / 64;

  auto comp_k64 = [&](int cur) {
    uint32_t aF[2][4], b0[4], b1[4];
    {
      int ar0 = wm*WM + ((lane>>3)&1)*8 + (lane&7), ar1 = ar0 + 16, ac = (lane>>4);
      ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar0<<6)|((ac^ bankXor64(ar0))<<4)]);
      ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar1<<6)|((ac^ bankXor64(ar1))<<4)]);
      int br0 = wn*WN + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0<<6)|((bc^ bankXor64(br0))<<4)]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      {
        int br1 = wn*WN + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br1<<6)|((bc^ bankXor64(br1))<<4)]);
      }
      mma_s8_16832(accI[0][0], aF[0], &b0[0]); mma_s8_16832(accI[0][1], aF[0], &b0[2]);
      mma_s8_16832(accI[1][0], aF[1], &b0[0]); mma_s8_16832(accI[1][1], aF[1], &b0[2]);
      if (kk == 0) {
        int br0 = wn*WN + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0<<6)|((bc^ bankXor64(br0))<<4)]);
      }
      mma_s8_16832(accI[0][2], aF[0], &b1[0]); mma_s8_16832(accI[0][3], aF[0], &b1[2]);
      if (kk == 0) {
        int ar0 = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar0<<6)|((ac^ bankXor64(ar0))<<4)]);
      }
      mma_s8_16832(accI[1][2], aF[1], &b1[0]); mma_s8_16832(accI[1][3], aF[1], &b1[2]);
      if (kk == 0) {
        int ar1 = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar1<<6)|((ac^ bankXor64(ar1))<<4)]);
      }
    }
  };

  auto flush128 = [&](int g128) {
    const float* sCol = sA_col + (size_t)g128 * Mp_alloc;
    float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
    float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
    float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
    float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      accF[0][nt][0] = fmaf((float)accI[0][nt][0], sa00, accF[0][nt][0]);
      accF[0][nt][1] = fmaf((float)accI[0][nt][1], sa00, accF[0][nt][1]);
      accF[0][nt][2] = fmaf((float)accI[0][nt][2], sa01, accF[0][nt][2]);
      accF[0][nt][3] = fmaf((float)accI[0][nt][3], sa01, accF[0][nt][3]);
      accF[1][nt][0] = fmaf((float)accI[1][nt][0], sa10, accF[1][nt][0]);
      accF[1][nt][1] = fmaf((float)accI[1][nt][1], sa10, accF[1][nt][1]);
      accF[1][nt][2] = fmaf((float)accI[1][nt][2], sa11, accF[1][nt][2]);
      accF[1][nt][3] = fmaf((float)accI[1][nt][3], sa11, accF[1][nt][3]);
    }
  };

  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll 9
    for (int g = 0; g < KS / 2; g++) {
      #pragma unroll
      for (int mr = 0; mr < 2; mr++)
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
          #pragma unroll
          for (int k = 0; k < 4; k++) accI[mr][nt][k] = 0;
      int ks0 = 2 * g, ks1 = ks0 + 1;
      asm volatile("cp.async.wait_group 1;\n");
      __syncthreads();
      if (ks0 + 2 < KS) ld((ks0 + 2) % 3, ks0 + 2);
      comp_k64(ks0 % 3);

      if (ks1 + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else              asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks1 + 2 < KS) ld((ks1 + 2) % 3, ks1 + 2);
      comp_k64(ks1 % 3);
      flush128(g);
    }
  } else {
    ld(0, 0);
    #pragma unroll 9
    for (int g = 0; g < KS / 2; g++) {
      #pragma unroll
      for (int mr = 0; mr < 2; mr++)
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
          #pragma unroll
          for (int k = 0; k < 4; k++) accI[mr][nt][k] = 0;
      int ks0 = 2 * g, ks1 = ks0 + 1;
      ld(1, ks1); asm volatile("cp.async.wait_group 1;\n");
      __syncthreads();
      comp_k64(0);
      __syncthreads();
      if (ks1 + 1 < KS) { ld(0, ks1 + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else              { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp_k64(1);
      flush128(g);
      if (ks1 + 1 < KS) __syncthreads();
    }
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * WM + mr * 16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0]*w0.x, accF[mr][0][1]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0]*w1.x, accF[mr][1][1]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0]*w2.x, accF[mr][2][1]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0]*w3.x, accF[mr][3][1]*w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2]*w0.x, accF[mr][0][3]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2]*w1.x, accF[mr][1][3]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2]*w2.x, accF[mr][2][3]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2]*w3.x, accF[mr][3][3]*w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8) = val;
    }
  }
}

// ============================================================================
// 0-Spill BK=128 Group-128 INT8 DOWN GEMM (+Residual):
//   - Holds full 128 K-elements in SMEM -> ZERO accI[2][4][4] register bloat!
//   - 9 K-stages instead of 18 -> HALF the I2F+FFMA & HALF the barriers!
//   - 0 bytes register spill on ALL 3 archs (sm_86, sm_89, sm_120a)!
// ============================================================================

template<int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmDnGrp128Bk128Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 128) / 16, W_VEC = (BN * 128) / 16;
  struct SmemS { int8_t a[2][BM * 128]; int8_t w[2][BN * 128]; };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemS& smem = *reinterpret_cast<SmemS*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 128;
    #pragma unroll
    for (int idx = tid; idx < A_VEC; idx += NTH) {
      int r = idx >> 3, c = idx & 7;
      cp_async16(&smem.a[st][(r << 7) | ((c ^ (r & 7)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
    }
    #pragma unroll
    for (int idx = tid; idx < W_VEC; idx += NTH) {
      int r = idx >> 3, c = idx & 7;
      cp_async16(&smem.w[st][(r << 7) | ((c ^ (r & 7)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  const int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;

  auto comp = [&](int cur, int ks) {
    const float* sCol = sA_col + (size_t)ks * Mp_alloc;
    float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
    float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
    float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
    float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
    int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ar1 = ar0 + 16, ac_hi = (lane >> 4);
    int bc_lo = ((lane >> 3) & 1);
    #pragma unroll
    for (int ntp = 0; ntp < NT / 2; ntp++) {
      int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
      int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
      uint32_t a0[4], a1[4], b[2][4];
      ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br << 7) | ((bc_lo ^ (br & 7)) << 4)]);
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        int c = kk & 1, nxt = c ^ 1;
        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 7) | (((kk * 2 + ac_hi) ^ (ar0 & 7)) << 4)]);
        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 7) | (((kk * 2 + ac_hi) ^ (ar1 & 7)) << 4)]);
        if (kk < 3) {
          ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.w[cur][(br << 7) | ((((kk + 1) * 2 + bc_lo) ^ (br & 7)) << 4)]);
        }
        mma_s8_16832(t00, a0, &b[c][0]); mma_s8_16832(t01, a0, &b[c][2]);
        mma_s8_16832(t10, a1, &b[c][0]); mma_s8_16832(t11, a1, &b[c][2]);
      }
      accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
      accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
      accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
      accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
      accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
      accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
      accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
      accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
      accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
      accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
      accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
      accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
      accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
      accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
      accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
      accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
    }
  };

  constexpr int KS = K_DIM / 128;
  ld(0, 0);
  #pragma unroll 1
  for (int ks = 0; ks < KS; ks++) {
    int cur = ks & 1;
    if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
    else             { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();
    comp(cur, ks);
    if (ks + 1 < KS) __syncthreads();
  }

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*w0.x, accF[mr][4*g+0][1]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*w1.x, accF[mr][4*g+1][1]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*w2.x, accF[mr][4*g+2][1]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*w3.x, accF[mr][4*g+3][1]*w3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
    }
    if (r1 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*w0.x, accF[mr][4*g+0][3]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*w1.x, accF[mr][4*g+1][3]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*w2.x, accF[mr][4*g+2][3]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*w3.x, accF[mr][4*g+3][3]*w3.y);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

#if CUDART_VERSION >= 12080
template<int BID>
__device__ __forceinline__ void mma_mxf8_16832(
  float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if constexpr (BID == 0) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sa),"r"(sb));
  } else if constexpr (BID == 1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {1,0}, %11, {1,0};\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sa),"r"(sb));
  } else if constexpr (BID == 2) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {2,0}, %11, {2,0};\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sa),"r"(sb));
  } else {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {3,0}, %11, {3,0};\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sa),"r"(sb));
  }
#else
  (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

// High-Occupancy SM 12.0 Custom Tiled MXFP8 DownProj (+FP16 Residual Add, BK=128)
// Beats cuBLASLt by -9% at B <= 16 (zero wave-quantization tail on 170 SMs, bit-exact!)
template<int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmMxfp8DownTileKernel(
  const uint8_t* __restrict__ A,
  const uint8_t* __restrict__ SA,
  const uint8_t* __restrict__ W,
  const uint8_t* __restrict__ SW,
  half* __restrict__ D,
  int M
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int K_SB = K_DIM / 128;
  constexpr int A_VEC = (BM * 128) / 16, W_VEC = (BN * 128) / 16;
  struct SmemS { uint8_t a[2][BM * 128]; uint8_t w[2][BN * 128]; };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemS& smem = *reinterpret_cast<SmemS*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 128;
    #pragma unroll
    for (int idx = tid; idx < A_VEC; idx += NTH) {
      int r = idx >> 3, c = idx & 7;
      cp_async16(&smem.a[st][(r << 7) | ((c ^ (r & 7)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
    }
    #pragma unroll
    for (int idx = tid; idx < W_VEC; idx += NTH) {
      int r = idx >> 3, c = idx & 7;
      cp_async16(&smem.w[st][(r << 7) | ((c ^ (r & 7)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float acc[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) acc[mr][nt][k] = 0.0f;

  const uint32_t* SA32 = reinterpret_cast<const uint32_t*>(SA);
  const uint32_t* SW32 = reinterpret_cast<const uint32_t*>(SW);
  size_t saBase[MR];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    int rA = mBase + wm * WM + mr * 16 + gr + (q4 & 1) * 8;
    int r_tile = rA >> 7, r_in = rA & 127, r_grp = r_in >> 5, r_loc = r_in & 31;
    saBase[mr] = ((size_t)r_tile * K_SB) * 128 + (r_loc * 4 + r_grp);
  }
  size_t swBase[NT];
  #pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    int cB = nBase + wn * WN + nt * 8 + gr;
    int r_tile = cB >> 7, r_in = cB & 127, r_grp = r_in >> 5, r_loc = r_in & 31;
    swBase[nt] = ((size_t)r_tile * K_SB) * 128 + (r_loc * 4 + r_grp);
  }

  auto comp = [&](int cur, int ks) {
    uint32_t sa[MR], sb[NT];
    #pragma unroll
    for (int mr = 0; mr < MR; mr++) sa[mr] = __ldg(SA32 + saBase[mr] + (size_t)ks * 128);
    #pragma unroll
    for (int nt = 0; nt < NT; nt++) sb[nt] = __ldg(SW32 + swBase[nt] + (size_t)ks * 128);
    auto do_kk = [&](auto bidTag) {
      constexpr int kk = decltype(bidTag)::value;
      uint32_t aF[MR][4];
      #pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar << 7) | ((ac ^ (ar & 7)) << 4)]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
        int bc = kk * 2 + ((lane >> 3) & 1);
        uint32_t b0[2], b1[2];
        ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br << 7) | ((bc ^ (br & 7)) << 4)]);
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          mma_mxf8_16832<kk>(acc[mr][2 * ntp],     aF[mr], b0, sa[mr], sb[2 * ntp]);
          mma_mxf8_16832<kk>(acc[mr][2 * ntp + 1], aF[mr], b1, sa[mr], sb[2 * ntp + 1]);
        }
      }
    };
    do_kk(std::integral_constant<int, 0>{});
    do_kk(std::integral_constant<int, 1>{});
    do_kk(std::integral_constant<int, 2>{});
    do_kk(std::integral_constant<int, 3>{});
  };

  ld(0, 0);
  #pragma unroll 1
  for (int ks = 0; ks < K_SB; ks++) {
    int cur = ks & 1;
    if (ks + 1 < K_SB) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
    else               { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();
    comp(cur, ks);
    if (ks + 1 < K_SB) __syncthreads();
  }

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm * WM + mr * 16 + gr, r1 = r0 + 8;
    const uint32_t m0 = __ballot_sync(0xffffffff, r0 < M);
    const uint32_t m1 = __ballot_sync(0xffffffff, r1 < M);
    if (r0 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        half* dst = D + (size_t)r0 * N_DIM + nBase + wn * WN + g * 32 + q4 * 8;
        uint4 cur = *reinterpret_cast<const uint4*>(dst);
        uint32_t v0 = pack_h2(acc[mr][4*g+0][0], acc[mr][4*g+0][1]);
        uint32_t v1 = pack_h2(acc[mr][4*g+1][0], acc[mr][4*g+1][1]);
        uint32_t v2 = pack_h2(acc[mr][4*g+2][0], acc[mr][4*g+2][1]);
        uint32_t v3 = pack_h2(acc[mr][4*g+3][0], acc[mr][4*g+3][1]);
        transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(dst) = val;
      }
    }
    if (r1 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        half* dst = D + (size_t)r1 * N_DIM + nBase + wn * WN + g * 32 + q4 * 8;
        uint4 cur = *reinterpret_cast<const uint4*>(dst);
        uint32_t v0 = pack_h2(acc[mr][4*g+0][2], acc[mr][4*g+0][3]);
        uint32_t v1 = pack_h2(acc[mr][4*g+1][2], acc[mr][4*g+1][3]);
        uint32_t v2 = pack_h2(acc[mr][4*g+2][2], acc[mr][4*g+2][3]);
        uint32_t v3 = pack_h2(acc[mr][4*g+3][2], acc[mr][4*g+3][3]);
        transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(dst) = val;
      }
    }
  }
}
#endif

// ============================================================================
// FUSED OutGrp32 / DnGrp64 / DnGrp128 + Residual + Next RMSNorm(384) -> INT8!
// GRP_SIZE = 32, 64, or 128! Deletes 55 standalone RMSNorm launches per forward!
// ============================================================================

template<int K_DIM, int C_DIM, int GRP_SIZE, int BM, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmGrpResRmsKernel(
  const int8_t* A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  const half* __restrict__ nextGamma,
  int8_t* Y_q,
  float* __restrict__ rowScale,
  int M, int Mp_alloc, float eps
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = C_DIM / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 64) / 16, W_VEC = (C_DIM * 64) / 16;
  constexpr int G_PER_W = NT / 4; // 1 (WN=32) or 2 (WN=64)
  union SmemLayout {
    struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][C_DIM * 64]; } main;
    struct {
      uint4 h[BM * (C_DIM / 8)];
    } ep;
  };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemLayout& smem = *reinterpret_cast<SmemLayout*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp / WN_W;
  const int wn = warp - wm * WN_W;
  const int mBase = blockIdx.x * BM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && C_DIM == 384 && NTH == 768) {
      if (tid < 512) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 768, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (BM == 96 && C_DIM == 384 && NTH == 576) {
      if (tid < 384) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 576, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
      if (tid < 384) {
        int idx = tid + 1152, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (BM == 64 && C_DIM == 384 && NTH == 384) {
      if (tid < 256) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else {
      #pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.main.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.main.w[st][(r << 6) | ((c ^ bankXor64(r)) << 4)], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  constexpr int KS = K_DIM / 64;
  const int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;

  auto comp = [&](int cur, int ks) {
    if constexpr (GRP_SIZE == 32) {
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
        float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
        float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
        float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
        float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
        uint32_t a0[4], a1[4], b[2][4];
        {
          int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.main.a[cur][(ar0 << 6) | ((ac ^ bankXor64(ar0)) << 4)]);
          int ar1 = ar0 + 16;
          ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.main.a[cur][(ar1 << 6) | ((ac ^ bankXor64(ar1)) << 4)]);
          int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.main.w[cur][(br0 << 6) | ((bc ^ bankXor64(br0)) << 4)]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int c = ntp & 1, nxt = c ^ 1;
          if (ntp + 1 < NT / 2) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.main.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          }
          int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
          mma_s8_16832(t00, a0, &b[c][0]); mma_s8_16832(t01, a0, &b[c][2]);
          mma_s8_16832(t10, a1, &b[c][0]); mma_s8_16832(t11, a1, &b[c][2]);
          accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
          accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
          accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
          accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
          accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
          accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
          accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
          accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
          accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
          accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
          accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
          accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
          accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
          accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
          accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
          accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
        }
      }
    } else {
      const int gIdx = (GRP_SIZE == 128) ? (ks >> 1) : ks;
      const float* sCol = sA_col + (size_t)gIdx * Mp_alloc;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      uint32_t aF[2][2][4];
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        #pragma unroll
        for (int mr = 0; mr < 2; mr++) {
          int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        }
      uint32_t b0[4], b1[4];
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(br << 6) | ((bc0 ^ bankXor64(br)) << 4)]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.main.w[cur][(br << 6) | ((bc1 ^ bankXor64(br)) << 4)]);
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        mma_s8_16832(t00, aF[0][0], &b0[0]); mma_s8_16832(t01, aF[0][0], &b0[2]);
        mma_s8_16832(t10, aF[0][1], &b0[0]); mma_s8_16832(t11, aF[0][1], &b0[2]);
        if (ntp + 1 < NT / 2) {
          int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
          ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(brN << 6) | ((bc0 ^ bankXor64(brN)) << 4)]);
        }
        mma_s8_16832(t00, aF[1][0], &b1[0]); mma_s8_16832(t01, aF[1][0], &b1[2]);
        mma_s8_16832(t10, aF[1][1], &b1[0]); mma_s8_16832(t11, aF[1][1], &b1[2]);
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      }
    }
  };

  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur, ks);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      const bool live = (gr_out < M);
      #pragma unroll
      for (int g = 0; g < G_PER_W; g++) {
        const int colBase = wn * WN + g * 32;
        if (live) {
          float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
          float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
          float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
          float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
          uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)gr_out * C_DIM + colBase + q4*8);
          uint32_t v0 = pack_h2(accF[mr][4*g+0][hr*2]*sw0.x, accF[mr][4*g+0][hr*2+1]*sw0.y);
          uint32_t v1 = pack_h2(accF[mr][4*g+1][hr*2]*sw1.x, accF[mr][4*g+1][hr*2+1]*sw1.y);
          uint32_t v2 = pack_h2(accF[mr][4*g+2][hr*2]*sw2.x, accF[mr][4*g+2][hr*2+1]*sw2.y);
          uint32_t v3 = pack_h2(accF[mr][4*g+3][hr*2]*sw3.x, accF[mr][4*g+3][hr*2+1]*sw3.y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          half2* vh = reinterpret_cast<half2*>(&val);
          const half2* ch = reinterpret_cast<const half2*>(&cur);
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(D + (size_t)gr_out * C_DIM + colBase + q4*8) = val;
          smem.ep.h[lr * (C_DIM / 8) + (colBase >> 3) + q4] = val;
        }
      }
    }
  }
  __syncthreads();
  // Reuse the GEMM tile for the residual. Each warp now owns a row,
  // so neither row sums nor maxima need a second CTA-wide reduction.
  #pragma unroll 1
  for (int lr = warp; lr < BM; lr += NTH / 32) {
    const int row = mBase + lr;
    if (row < Mp_alloc)
      rmsnorm8BitRow<C_DIM>(reinterpret_cast<const half*>(smem.ep.h) + (size_t)lr * C_DIM,
                            nextGamma, Y_q, rowScale, row, M, eps);
  }
}

// ============================================================================
// FUSED preConv (768->384, Per-Token INT8) + Write d_x_inner + L0 RMSNorm -> INT8
// Deletes 11 standalone rmsnorm8BitWarpKernel calls & 11 d_x_inner DRAM reads!
// NOTE: A (scrI8) and Y_q (d_qbuf) MUST be disjoint buffers!
// ============================================================================

template<int K_DIM, int C_DIM, int BM, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmTokRmsKernel(
  const int8_t* __restrict__ A,
  const float*  sA,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  const half* __restrict__ nextGamma,
  int8_t* __restrict__ Y_q,
  float* rowScale,
  int M, int Mp_alloc, float eps
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = C_DIM / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int G_PER_W = NT / 4;
  union SmemLayout {
    struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][C_DIM * 64]; } main;
    struct {
      uint4 h[BM * (C_DIM / 8)];
    } ep;
  };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemLayout& smem = *reinterpret_cast<SmemLayout*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp / WN_W;
  const int wn = warp - wm * WN_W;
  const int mBase = blockIdx.x * BM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && C_DIM == 384 && NTH == 768) {
      if (tid < 512) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 768, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (BM == 96 && C_DIM == 384 && NTH == 576) {
      if (tid < 384) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 576, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
      if (tid < 384) {
        int idx = tid + 1152, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (BM == 32 && C_DIM == 384 && NTH == 384) {
      if (tid < 128) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else {
      if (tid < 256) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t acc[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) acc[mr][nt][k] = 0;

  auto comp = [&](int cur) {
    uint32_t aF[2][2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; kk++)
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
    uint32_t b0[4], b1[4];
    {
      int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(br << 6) | ((bc0 ^ bankXor64(br)) << 4)]);
    }
    #pragma unroll
    for (int ntp = 0; ntp < NT / 2; ntp++) {
      int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
      ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.main.w[cur][(br << 6) | ((bc1 ^ bankXor64(br)) << 4)]);
      mma_s8_16832(acc[0][2*ntp],   aF[0][0], &b0[0]); mma_s8_16832(acc[0][2*ntp+1], aF[0][0], &b0[2]);
      mma_s8_16832(acc[1][2*ntp],   aF[0][1], &b0[0]); mma_s8_16832(acc[1][2*ntp+1], aF[0][1], &b0[2]);
      if (ntp + 1 < NT / 2) {
        int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(brN << 6) | ((bc0 ^ bankXor64(brN)) << 4)]);
      }
      mma_s8_16832(acc[0][2*ntp],   aF[1][0], &b1[0]); mma_s8_16832(acc[0][2*ntp+1], aF[1][0], &b1[2]);
      mma_s8_16832(acc[1][2*ntp],   aF[1][1], &b1[0]); mma_s8_16832(acc[1][2*ntp+1], aF[1][1], &b1[2]);
    }
  };

  constexpr int KS = K_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // Read sA for our 4 rows BEFORE any CTA writes rowScale (same rows, 1:1!)
  float sa_r[4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int gr_out = mBase + wm * WM + mr * 16 + hr * 8 + gr;
      sa_r[mr * 2 + hr] = (gr_out < M) ? sA[gr_out] : 0.0f;
    }
  __syncthreads();

  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int ridx = mr * 2 + hr;
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      const bool live = (gr_out < M);
      const float sa = sa_r[ridx];
      #pragma unroll
      for (int g = 0; g < G_PER_W; g++) {
        const int colBase = wn * WN + g * 32;
        if (live) {
          float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
          float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
          float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
          float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
          uint32_t v0 = pack_h2((float)acc[mr][4*g+0][hr*2]*sa*sw0.x, (float)acc[mr][4*g+0][hr*2+1]*sa*sw0.y);
          uint32_t v1 = pack_h2((float)acc[mr][4*g+1][hr*2]*sa*sw1.x, (float)acc[mr][4*g+1][hr*2+1]*sa*sw1.y);
          uint32_t v2 = pack_h2((float)acc[mr][4*g+2][hr*2]*sa*sw2.x, (float)acc[mr][4*g+2][hr*2+1]*sa*sw2.y);
          uint32_t v3 = pack_h2((float)acc[mr][4*g+3][hr*2]*sa*sw3.x, (float)acc[mr][4*g+3][hr*2+1]*sa*sw3.y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          *reinterpret_cast<uint4*>(D + (size_t)gr_out * C_DIM + colBase + q4 * 8) = val;
          smem.ep.h[lr * (C_DIM / 8) + (colBase >> 3) + q4] = val;
        }
      }
    }
  }
  __syncthreads();
  // Reuse the GEMM tile for the residual. Each warp now owns a row,
  // so neither row sums nor maxima need a second CTA-wide reduction.
  #pragma unroll 1
  for (int lr = warp; lr < BM; lr += NTH / 32) {
    const int row = mBase + lr;
    if (row < Mp_alloc)
      rmsnorm8BitRow<C_DIM>(reinterpret_cast<const half*>(smem.ep.h) + (size_t)lr * C_DIM,
                            nextGamma, Y_q, rowScale, row, M, eps);
  }
}

// ============================================================================
// FUSED L2.Down (1152->384, Grp64/Grp128) + innerRes + postBN+SiLU -> INT8!
// Deletes 11 scaleBiasActInt8WarpKernel<384> launches AND skips d_x_inner writeback!
// ============================================================================

template<int K_DIM, int C_DIM, int GRP_SIZE, bool HAS_MASK, int BM, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmGrpResPostBnActInt8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  const half*   __restrict__ D_res,
  const uint8_t* __restrict__ maskU8,
  const float*  __restrict__ postScale,
  const float*  __restrict__ postBias,
  int8_t* __restrict__ Y_q,
  float*  __restrict__ rowScale,
  int M, int Mp_alloc, int postAct
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = C_DIM / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int G_PER_W = NT / 4;
  union SmemLayout {
    struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][C_DIM * 64]; } main;
    struct {
      uint4 h[BM * (C_DIM / 8)];
      float mx[BM][WN_W];
    } ep;
  };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemLayout& smem = *reinterpret_cast<SmemLayout*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp / WN_W;
  const int wn = warp - wm * WN_W;
  const int mBase = blockIdx.x * BM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && C_DIM == 384 && NTH == 768) {
      if (tid < 512) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 768, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (BM == 96 && C_DIM == 384 && NTH == 576) {
      if (tid < 384) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 576, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
      if (tid < 384) {
        int idx = tid + 1152, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (BM == 32 && C_DIM == 384 && NTH == 384) {
      if (tid < 128) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    } else {
      if (tid < 256) {
        int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = tid + i * 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.main.w[st][sw], W + (size_t)r * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  constexpr int KS = K_DIM / 64;
  const int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;

  auto comp = [&](int cur, int ks) {
    const int gIdx = (GRP_SIZE == 128) ? (ks >> 1) : ks;
    const float* sCol = sA_col + (size_t)gIdx * Mp_alloc;
    float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
    float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
    float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
    float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
    uint32_t aF[2][2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; kk++)
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
    uint32_t b0[4], b1[4];
    {
      int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(br << 6) | ((bc0 ^ bankXor64(br)) << 4)]);
    }
    #pragma unroll
    for (int ntp = 0; ntp < NT / 2; ntp++) {
      int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
      ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.main.w[cur][(br << 6) | ((bc1 ^ bankXor64(br)) << 4)]);
      int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
      mma_s8_16832(t00, aF[0][0], &b0[0]); mma_s8_16832(t01, aF[0][0], &b0[2]);
      mma_s8_16832(t10, aF[0][1], &b0[0]); mma_s8_16832(t11, aF[0][1], &b0[2]);
      if (ntp + 1 < NT / 2) {
        int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(brN << 6) | ((bc0 ^ bankXor64(brN)) << 4)]);
      }
      mma_s8_16832(t00, aF[1][0], &b1[0]); mma_s8_16832(t01, aF[1][0], &b1[2]);
      mma_s8_16832(t10, aF[1][1], &b1[0]); mma_s8_16832(t11, aF[1][1], &b1[2]);
      accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
      accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
      accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
      accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
      accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
      accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
      accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
      accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
      accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
      accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
      accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
      accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
      accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
      accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
      accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
      accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
    }
  };

  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll 2
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll 2
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur, ks);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  __syncthreads();
  // Preload postScale & postBias for our 8*G_PER_W contiguous columns
  float4 pSc0[G_PER_W], pSc1[G_PER_W], pBi0[G_PER_W], pBi1[G_PER_W];
  #pragma unroll
  for (int g = 0; g < G_PER_W; g++) {
    int cBase = wn * WN + g * 32 + q4 * 8;
    pSc0[g] = __ldg(reinterpret_cast<const float4*>(postScale + cBase));
    pSc1[g] = __ldg(reinterpret_cast<const float4*>(postScale + cBase + 4));
    pBi0[g] = __ldg(reinterpret_cast<const float4*>(postBias  + cBase));
    pBi1[g] = __ldg(reinterpret_cast<const float4*>(postBias  + cBase + 4));
  }

  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      const bool inB = (gr_out < M);
      const bool live = inB && (!HAS_MASK || (__ldg(maskU8 + gr_out) != 0));
      float mx = 0.0f;
      #pragma unroll
      for (int g = 0; g < G_PER_W; g++) {
        const int colBase = wn * WN + g * 32;
        if (inB) {
          float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
          float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
          float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
          float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
          uint4 cur = *reinterpret_cast<const uint4*>(D_res + (size_t)gr_out * C_DIM + colBase + q4 * 8);
          uint32_t v0 = pack_h2(accF[mr][4*g+0][hr*2]*sw0.x, accF[mr][4*g+0][hr*2+1]*sw0.y);
          uint32_t v1 = pack_h2(accF[mr][4*g+1][hr*2]*sw1.x, accF[mr][4*g+1][hr*2+1]*sw1.y);
          uint32_t v2 = pack_h2(accF[mr][4*g+2][hr*2]*sw2.x, accF[mr][4*g+2][hr*2+1]*sw2.y);
          uint32_t v3 = pack_h2(accF[mr][4*g+3][hr*2]*sw3.x, accF[mr][4*g+3][hr*2+1]*sw3.y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          const half2* vh = reinterpret_cast<const half2*>(&val);
          const half2* ch = reinterpret_cast<const half2*>(&cur);
          if (live) {
            float2 f0 = __half22float2(__hadd2(ch[0], vh[0]));
            float2 f1 = __half22float2(__hadd2(ch[1], vh[1]));
            float2 f2 = __half22float2(__hadd2(ch[2], vh[2]));
            float2 f3 = __half22float2(__hadd2(ch[3], vh[3]));
            float a0 = apply_activation(fmaf(f0.x, pSc0[g].x, pBi0[g].x), postAct);
            float a1 = apply_activation(fmaf(f0.y, pSc0[g].y, pBi0[g].y), postAct);
            float a2 = apply_activation(fmaf(f1.x, pSc0[g].z, pBi0[g].z), postAct);
            float a3 = apply_activation(fmaf(f1.y, pSc0[g].w, pBi0[g].w), postAct);
            float a4 = apply_activation(fmaf(f2.x, pSc1[g].x, pBi1[g].x), postAct);
            float a5 = apply_activation(fmaf(f2.y, pSc1[g].y, pBi1[g].y), postAct);
            float a6 = apply_activation(fmaf(f3.x, pSc1[g].z, pBi1[g].z), postAct);
            float a7 = apply_activation(fmaf(f3.y, pSc1[g].w, pBi1[g].w), postAct);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
            smem.ep.h[lr * (C_DIM / 8) + (colBase >> 3) + q4] = make_uint4(pack_h2(a0, a1), pack_h2(a2, a3), pack_h2(a4, a5), pack_h2(a6, a7));
          } else {
            smem.ep.h[lr * (C_DIM / 8) + (colBase >> 3) + q4] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      if (q4 == 0) smem.ep.mx[lr][wn] = mx;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      if (gr_out >= Mp_alloc) continue;
      if (gr_out >= M) {
        #pragma unroll
        for (int g = 0; g < G_PER_W; g++)
          *reinterpret_cast<uint2*>(Y_q + (size_t)gr_out * C_DIM + wn * WN + g * 32 + q4 * 8) = make_uint2(0u, 0u);
        if (wn == 0 && q4 == 0) rowScale[gr_out] = 0.0f;
        continue;
      }
      float mx_tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < WN_W; w++) mx_tot = fmaxf(mx_tot, smem.ep.mx[lr][w]);
      float sc = (mx_tot > 0.0f) ? (fmaxf(mx_tot, 1e-12f) * (1.0f / 127.0f)) : 0.0f;
      float inv_s = (mx_tot > 0.0f) ? (127.0f * fast_rcp(fmaxf(mx_tot, 1e-12f))) : 0.0f;
      if (wn == 0 && q4 == 0) rowScale[gr_out] = sc;
      #pragma unroll
      for (int g = 0; g < G_PER_W; g++) {
        const int colVec = (wn * WN + g * 32) >> 3;
        uint4 aval = smem.ep.h[lr * (C_DIM / 8) + colVec + q4];
        const half2* ah = reinterpret_cast<const half2*>(&aval);
        float2 f0 = __half22float2(ah[0]);
        float2 f1 = __half22float2(ah[1]);
        float2 f2 = __half22float2(ah[2]);
        float2 f3 = __half22float2(ah[3]);
        uint2 out;
        out.x = packNormalizedS8x4(f0.x*inv_s, f0.y*inv_s, f1.x*inv_s, f1.y*inv_s);
        out.y = packNormalizedS8x4(f2.x*inv_s, f2.y*inv_s, f3.x*inv_s, f3.y*inv_s);
        *reinterpret_cast<uint2*>(Y_q + (size_t)gr_out * C_DIM + wn * WN + g * 32 + q4 * 8) = out;
      }
    }
  }
}

// ============================================================================
// Go v17 Fused Policy (2-ch + 2-layer Pass MLP) + Value Head Kernel
// p1=96, g1=96, v1=192, v2=192, PGV=384, p2=2, pass=288->96->2, v3=3, sv3=6
// ============================================================================

template<bool HAS_MASK>
__global__ void __launch_bounds__(512, 2)
fusedGoV17PolicyValueHeadKernel(
  const half* __restrict__ pgv,          // [M, 384] FP16 (p1:96, g1:96, v1:192)
  const uint8_t* __restrict__ maskU8,    // [M] when HAS_MASK
  const float* __restrict__ maskSum,     // [B] when HAS_MASK
  const float* __restrict__ g1Scale,     // [96]
  const float* __restrict__ g1BiasBn,    // [96]
  const float* __restrict__ wGpoolToBias,// [288, 96]
  const float* __restrict__ p1Scale,     // [96]
  const float* __restrict__ p1BiasBn,    // [96]
  const float* __restrict__ wP2,         // [2, 96]
  const float* __restrict__ wGpoolToPass1,// [288, 96]
  const float* __restrict__ bGpoolToPass1,// [96]
  const float* __restrict__ wGpoolToPass2,// [96, 2]
  const float* __restrict__ v1Scale,     // [192]
  const float* __restrict__ v1BiasBn,    // [192]
  const float* __restrict__ wOwn,        // [192]
  const float* __restrict__ wV2,         // [576, 192]
  const float* __restrict__ bV2,         // [192]
  const float* __restrict__ wV3,         // [192, 3]
  const float* __restrict__ bV3,         // [3]
  const float* __restrict__ wSV3,        // [192, 6]
  const float* __restrict__ bSV3,        // [6]
  float* __restrict__ outPolicy,         // [B, 2, 362]
  float* __restrict__ outValue,          // [B, 3]
  float* __restrict__ outScoreValue,     // [B, 6]
  float* __restrict__ outOwnership,      // [B, 361]
  int g1Act, int p1Act, int passAct, int v1Act, int v2Act
) {
  constexpr int S = 361;
  constexpr int NWARPS = 16;
  constexpr int P1 = 96;
  constexpr int G1 = 96;
  constexpr int V1 = 192;
  constexpr int V2 = 192;
  constexpr int PGV = 384;
  constexpr int POL_STRIDE = 362;
  constexpr int POL_SAMPLE = 724;

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint8_t* m_b = HAS_MASK ? (maskU8 + (size_t)b * S) : nullptr;
  const float div = HAS_MASK ? maskSum[b] : 361.0f;
  const float sqrtdiv = HAS_MASK ? sqrtf(div) : 19.0f;

  __shared__ union {
    struct {
      float gSc[96], gBi[96], pSc[96], pBi[96], wP2_0[96], wP2_1[96], bPass1[96];
      float gSum[NWARPS][96], gMx[NWARPS][96];
      float gpool[288], g1Bias[96], passHid[96];
    } pol;
    struct {
      float sc[192], bi[192], wo[192];
      float vSum[NWARPS][192];
      float vp[576], v2[192];
    } val;
  } sh;

  if (blockIdx.y == 0) {
    // ---- POLICY HEAD (regular + optimistic + 2-layer pass MLP) ----
    const half* pgv_b = pgv + (size_t)b * S * PGV;
    if (tid < 96) {
      sh.pol.gSc[tid]    = g1Scale[tid];
      sh.pol.gBi[tid]    = g1BiasBn[tid];
      sh.pol.pSc[tid]    = p1Scale[tid];
      sh.pol.pBi[tid]    = p1BiasBn[tid];
      sh.pol.wP2_0[tid]  = wP2[tid];
      sh.pol.wP2_1[tid]  = wP2[96 + tid];
      sh.pol.bPass1[tid] = bGpoolToPass1[tid];
    }
    __syncthreads();

    float rGSc[3], rGBi[3], gSum[3], gMx[3];
    #pragma unroll
    for (int p = 0; p < 3; p++) {
      int c = p * 32 + lane;
      rGSc[p] = sh.pol.gSc[c];
      rGBi[p] = sh.pol.gBi[c];
      gSum[p] = 0.0f;
      gMx[p]  = -1.0f;
    }
    for (int xy = warp; xy < S; xy += NWARPS) {
      if constexpr (HAS_MASK) { if (m_b[xy] == 0) continue; }
      const half* row = pgv_b + (size_t)xy * PGV + P1;
      #pragma unroll
      for (int p = 0; p < 3; p++) {
        int c = p * 32 + lane;
        float v = apply_activation(fmaf(__half2float(__ldg(row + c)), rGSc[p], rGBi[p]), g1Act);
        gSum[p] += v;
        gMx[p] = fmaxf(gMx[p], v);
      }
    }
    #pragma unroll
    for (int p = 0; p < 3; p++) {
      int c = p * 32 + lane;
      sh.pol.gSum[warp][c] = gSum[p];
      sh.pol.gMx[warp][c]  = gMx[p];
    }
    __syncthreads();

    if (tid < 96) {
      float sum = 0.0f, mx = -1.0f;
      #pragma unroll
      for (int w = 0; w < NWARPS; w++) {
        sum += sh.pol.gSum[w][tid];
        mx = fmaxf(mx, sh.pol.gMx[w][tid]);
      }
      float mean = sum / div;
      sh.pol.gpool[tid]       = mean;
      sh.pol.gpool[96 + tid]  = mean * (sqrtdiv - 14.0f) * 0.1f;
      sh.pol.gpool[192 + tid] = mx;
    }
    __syncthreads();

    // Parallel gpoolToBias (288->96, tid 0..191) and gpoolToPass1 (288->96, tid 192..383)
    if (tid < 192) {
      const int sp = tid / 96;
      const int cOut = tid - sp * 96;
      const int k0 = sp * 144, k1 = k0 + 144;
      float acc = 0.0f;
      for (int k = k0; k < k1; k++) acc = fmaf(sh.pol.gpool[k], __ldg(wGpoolToBias + (size_t)k * 96 + cOut), acc);
      sh.pol.gSum[sp][cOut] = acc;
    } else if (tid < 384) {
      const int t2 = tid - 192;
      const int sp = t2 / 96;
      const int cOut = t2 - sp * 96;
      const int k0 = sp * 144, k1 = k0 + 144;
      float acc = (sp == 0) ? sh.pol.bPass1[cOut] : 0.0f;
      for (int k = k0; k < k1; k++) acc = fmaf(sh.pol.gpool[k], __ldg(wGpoolToPass1 + (size_t)k * 96 + cOut), acc);
      sh.pol.gSum[2 + sp][cOut] = acc;
    }
    __syncthreads();

    if (tid < 96) {
      sh.pol.g1Bias[tid]  = sh.pol.gSum[0][tid] + sh.pol.gSum[1][tid];
      sh.pol.passHid[tid] = apply_activation(sh.pol.gSum[2][tid] + sh.pol.gSum[3][tid], passAct);
    }
    __syncthreads();

    if (tid < 2) {
      float acc = 0.0f;
      for (int k = 0; k < 96; k++) acc = fmaf(sh.pol.passHid[k], __ldg(wGpoolToPass2 + (size_t)k * 2 + tid), acc);
      outPolicy[(size_t)b * POL_SAMPLE + (size_t)tid * POL_STRIDE + S] = acc;
    }

    float rPSc[3], rPBi[3], rGB[3], rWP0[3], rWP1[3];
    #pragma unroll
    for (int p = 0; p < 3; p++) {
      int c = p * 32 + lane;
      rPSc[p] = sh.pol.pSc[c];
      rPBi[p] = sh.pol.pBi[c];
      rGB[p]  = sh.pol.g1Bias[c];
      rWP0[p] = sh.pol.wP2_0[c];
      rWP1[p] = sh.pol.wP2_1[c];
    }
    for (int xy = warp; xy < S; xy += NWARPS) {
      if constexpr (HAS_MASK) {
        if (m_b[xy] == 0) {
          if (lane == 0) {
            outPolicy[(size_t)b * POL_SAMPLE + 0 * POL_STRIDE + xy] = 0.0f;
            outPolicy[(size_t)b * POL_SAMPLE + 1 * POL_STRIDE + xy] = 0.0f;
          }
          continue;
        }
      }
      const half* row = pgv_b + (size_t)xy * PGV;
      float acc0 = 0.0f, acc1 = 0.0f;
      #pragma unroll
      for (int p = 0; p < 3; p++) {
        int c = p * 32 + lane;
        float h = apply_activation(fmaf(__half2float(__ldg(row + c)) + rGB[p], rPSc[p], rPBi[p]), p1Act);
        acc0 = fmaf(h, rWP0[p], acc0);
        acc1 = fmaf(h, rWP1[p], acc1);
      }
      acc0 += __shfl_xor_sync(0xffffffff, acc0, 16);
      acc0 += __shfl_xor_sync(0xffffffff, acc0, 8);
      acc0 += __shfl_xor_sync(0xffffffff, acc0, 4);
      acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
      acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
      acc1 += __shfl_xor_sync(0xffffffff, acc1, 16);
      acc1 += __shfl_xor_sync(0xffffffff, acc1, 8);
      acc1 += __shfl_xor_sync(0xffffffff, acc1, 4);
      acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
      acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
      if (lane == 0) {
        outPolicy[(size_t)b * POL_SAMPLE + 0 * POL_STRIDE + xy] = acc0;
        outPolicy[(size_t)b * POL_SAMPLE + 1 * POL_STRIDE + xy] = acc1;
      }
    }
  } else {
    // ---- VALUE + OWNERSHIP HEAD ----
    const half* base = pgv + (size_t)b * S * PGV + (P1 + G1);
    const float s1 = (sqrtdiv - 14.0f) * 0.1f;
    const float s2 = (sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f;
    if (tid < V1) {
      sh.val.sc[tid] = v1Scale[tid];
      sh.val.bi[tid] = v1BiasBn[tid];
      sh.val.wo[tid] = wOwn[tid];
    }
    __syncthreads();

    float rSc[6], rBi[6], rWo[6], cSum[6];
    #pragma unroll
    for (int p = 0; p < 6; p++) {
      int c = p * 32 + lane;
      rSc[p]  = sh.val.sc[c];
      rBi[p]  = sh.val.bi[c];
      rWo[p]  = sh.val.wo[c];
      cSum[p] = 0.0f;
    }
    for (int xy = warp; xy < S; xy += NWARPS) {
      if constexpr (HAS_MASK) {
        if (m_b[xy] == 0) {
          if (lane == 0) outOwnership[(size_t)b * S + xy] = 0.0f;
          continue;
        }
      }
      const half* row = base + (size_t)xy * PGV;
      float own = 0.0f;
      #pragma unroll
      for (int p = 0; p < 6; p++) {
        int c = p * 32 + lane;
        float v = apply_activation(fmaf(__half2float(__ldg(row + c)), rSc[p], rBi[p]), v1Act);
        cSum[p] += v;
        own = fmaf(v, rWo[p], own);
      }
      own += __shfl_xor_sync(0xffffffff, own, 16);
      own += __shfl_xor_sync(0xffffffff, own, 8);
      own += __shfl_xor_sync(0xffffffff, own, 4);
      own += __shfl_xor_sync(0xffffffff, own, 2);
      own += __shfl_xor_sync(0xffffffff, own, 1);
      if (lane == 0) outOwnership[(size_t)b * S + xy] = own;
    }
    #pragma unroll
    for (int p = 0; p < 6; p++) {
      int c = p * 32 + lane;
      sh.val.vSum[warp][c] = cSum[p];
    }
    __syncthreads();

    if (tid < V1) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < NWARPS; w++) tot += sh.val.vSum[w][tid];
      float mean = tot / div;
      sh.val.vp[tid]       = mean;
      sh.val.vp[V1 + tid]  = mean * s1;
      sh.val.vp[2*V1 + tid]= mean * s2;
    }
    __syncthreads();

    // 576 -> 192 split across 2 splits (384 threads)
    if (tid < 384) {
      const int sp = tid / 192;
      const int cOut = tid - sp * 192;
      const int k0 = sp * 288, k1 = k0 + 288;
      float acc = (sp == 0) ? bV2[cOut] : 0.0f;
      for (int k = k0; k < k1; k++) acc = fmaf(sh.val.vp[k], __ldg(wV2 + (size_t)k * V2 + cOut), acc);
      sh.val.vSum[sp][cOut] = acc;
    }
    __syncthreads();
    if (tid < V2) {
      sh.val.v2[tid] = apply_activation(sh.val.vSum[0][tid] + sh.val.vSum[1][tid], v2Act);
    }
    __syncthreads();

    if (tid < 3) {
      float acc = bV3[tid];
      for (int k = 0; k < V2; k++) acc = fmaf(sh.val.v2[k], __ldg(wV3 + (size_t)k * 3 + tid), acc);
      outValue[(size_t)b * 3 + tid] = acc;
    } else if (tid < 9) {
      int sv = tid - 3;
      float acc = bSV3[sv];
      for (int k = 0; k < V2; k++) acc = fmaf(sh.val.v2[k], __ldg(wSV3 + (size_t)k * 6 + sv), acc);
      outScoreValue[(size_t)b * 6 + sv] = acc;
    }
  }
}

// ============================================================================
// Pseudo-random Incompressible Buffer Seeding (Defeats Zero/Delta Compression)
// ============================================================================
__global__ void seedPseudoRandomKernel(
  half* __restrict__ xOuter, size_t nOuter,
  half* __restrict__ xInner, size_t nInner,
  half* __restrict__ scratch, size_t nScratch,
  int8_t* __restrict__ qbuf, size_t nQbuf,
  float* __restrict__ rowScale, size_t nRowScale,
  float* __restrict__ grpScale, size_t nGrpScale,
  uint8_t* __restrict__ mxScale, size_t nMxScale
) {
  auto hash32 = [](uint32_t x) -> uint32_t {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  };
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < nOuter; i += stride) {
    uint32_t h = hash32((uint32_t)i ^ 0x11111111u);
    xOuter[i] = __float2half_rn(((float)(int)(h & 0x3FFu) - 512.0f) * (1.0f / 512.0f));
  }
  for (size_t i = tid; i < nInner; i += stride) {
    uint32_t h = hash32((uint32_t)i ^ 0x22222222u);
    xInner[i] = __float2half_rn(((float)(int)(h & 0x3FFu) - 512.0f) * (1.0f / 512.0f));
  }
  for (size_t i = tid; i < nScratch; i += stride) {
    uint32_t h = hash32((uint32_t)i ^ 0x33333333u);
    scratch[i] = __float2half_rn(((float)(int)(h & 0x3FFu) - 512.0f) * (1.0f / 512.0f));
  }
  for (size_t i = tid; i < nQbuf; i += stride) {
    uint32_t h = hash32((uint32_t)i ^ 0x44444444u);
    // Keep strictly inside [-120, 120] \ {0, -1} -> valid non-zero INT8 AND finite FP8 E4M3 (no 0x7F/0xFF NaN!)
    int v = (int)(h % 241u) - 120;
    qbuf[i] = (int8_t)((v == 0 || v == -1) ? 1 : v);
  }
  for (size_t i = tid; i < nRowScale; i += stride) {
    uint32_t h = hash32((uint32_t)i ^ 0x55555555u);
    rowScale[i] = 0.008f + (float)(h & 0xFFu) * (0.012f / 255.0f);
  }
  for (size_t i = tid; i < nGrpScale; i += stride) {
    uint32_t h = hash32((uint32_t)i ^ 0x66666666u);
    grpScale[i] = 0.008f + (float)(h & 0xFFu) * (0.012f / 255.0f);
  }
  if (mxScale != nullptr) {
    for (size_t i = tid; i < nMxScale; i += stride) {
      mxScale[i] = (uint8_t)127u; // UE8M0 2^0 = 1.0f
    }
  }
}

// ============================================================================
// cuBLASLt plans are specific to a CUDA device. Guard them with the
// corresponding GoPlans mutex, sharing only integer choices across cards.
// ============================================================================

struct LtPlans {
  std::map<std::tuple<int, int, int, int, int, int, TuneMode>, cublasLtMatmulAlgo_t> dense;
  std::map<std::tuple<int, int, int, int, int, TuneMode>, cublasLtMatmulAlgo_t> block;
};

inline int bucketBatchSize(int B) {
  if (B <= 1)  return 1;
  if (B <= 4)  return 4;
  if (B <= 8)  return 8;
  if (B <= 16) return 16;
  if (B <= 32) return 32;
  if (B <= 64) return 64;
  return ((B + 31) / 32) * 32;
}

struct DenseGemmPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool initialized = false;
  bool scaleFp16 = false;
  float betaVal = 0.0f;

  // The b11 stem and heads use FP32 accumulation with transposed weights.
  // Plan batches lazily so the maximum batch need not be known here.
  bool fixedFp32(cublasLtHandle_t lt, int K, int N) {
    constexpr int rows = ((gemmQueryBatch * 361 + 127) / 128) * 128;
    cublasLtMatrixLayoutOpaque_t x, y;
    if (cublasLtMatrixLayoutInit(&x, CUDA_R_16F, K, rows, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutInit(&y, CUDA_R_16F, N, rows, N) != CUBLAS_STATUS_SUCCESS)
      return false;
    return selectGemm(lt, desc, layA, &x, &y, algo, [&](auto valid) { return valid(layB, layC); });
  }

  // Caller holds the device group planning mutex.
  void initLocked(int gpuIdx, cublasLtHandle_t lt, void* ws, size_t wsSize,
                  int M, int N, int K, float beta,
                  void* dummyA, void* dummyB, void* dummyC,
                  cublasComputeType_t computeType, TuneMode policy, const TimingCache& disk) {
    destroy();
    betaVal = beta;
    scaleFp16 = (computeType == CUBLAS_COMPUTE_16F);
    FC_CHECK_LT(cublasLtMatmulDescCreate(&desc, computeType, scaleFp16 ? CUDA_R_16F : CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layA, CUDA_R_16F, K, N, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layB, CUDA_R_16F, K, M, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layC, CUDA_R_16F, N, M, N));

    const int bucketB = scaleFp16 ? bucketBatchSize(std::max(1, M / 361)) : 0;
    auto cacheKey = std::make_tuple(gpuIdx, bucketB, N, K, (int)(beta > 0.5f), (int)computeType, policy);
    auto& cache = disk.group<LtPlans>().dense;
    auto it = cache.find(cacheKey);
    if (it != cache.end()) {
      cublasLtMatmulHeuristicResult_t chk{};
      if (cublasLtMatmulAlgoCheck(lt, desc, layA, layB, layC, layC, &it->second, &chk) == CUBLAS_STATUS_SUCCESS &&
          chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (scaleFp16 ? wsSize : 0)) {
        algo = it->second;
        initialized = true;
        return;
      }
    }

    if (!scaleFp16 && fixedFp32(lt, K, N)) {
      cache[cacheKey] = algo;
      initialized = true;
      return;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    FC_CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    FC_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    const int kMax = 16;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nRes = 0;
    FC_CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, kMax, res, &nRes));

    float alphaF = 1.0f, betaF = beta;
    __half alphaH = __float2half(1.0f), betaH = __float2half(beta);
    const void* aPtr = scaleFp16 ? (const void*)&alphaH : (const void*)&alphaF;
    const void* bPtr = scaleFp16 ? (const void*)&betaH  : (const void*)&betaF;
    float bestMs = 1e9f;
    int bestIdx = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));

    const auto tag = "dense-" + std::to_string(bucketB) + "-" + std::to_string(N) + "-" +
      std::to_string(K) + "-" + std::to_string((int)computeType) + "-" + std::to_string(beta > 0.5f);
    const auto saved = disk.read(tag, {nRes});
    bool hit = false;
    for (int pass = saved.empty() ? 0 : -1; pass < nRes; pass++) {
      const int i = pass < 0 ? saved[0] : pass;
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      if (res[i].workspaceSize > wsSize) continue;
      if (policy == TuneMode::Preset || pass < 0) { bestIdx = i; hit = pass < 0; break; }
      if (cublasLtMatmul(lt, desc, aPtr, dummyB, layA, dummyA, layB, bPtr, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS)
        continue;
      FC_CHECK_CUDA(cudaStreamSynchronize(st));
      FC_CHECK_CUDA(cudaEventRecord(e0, st));
      for (int r = 0; r < 8; r++)
        FC_CHECK_LT(cublasLtMatmul(lt, desc, aPtr, dummyB, layA, dummyA, layB, bPtr, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
      FC_CHECK_CUDA(cudaEventRecord(e1, st));
      FC_CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < bestMs) { bestMs = ms; bestIdx = i; }
    }

    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
    FC_CHECK_CUDA(cudaStreamDestroy(st));
    cublasLtMatmulPreferenceDestroy(pref);

    if (bestIdx < 0) {
      if (computeType == CUBLAS_COMPUTE_16F) {
        initLocked(gpuIdx, lt, ws, wsSize, M, N, K, beta, dummyA, dummyB, dummyC, CUBLAS_COMPUTE_32F, policy, disk);
        return;
      }
      throw std::runtime_error("FastCUDA DenseGemmPlan: no valid cuBLASLt heuristic found (M=" +
        std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
        " nRes=" + std::to_string(nRes) + ")");
    }
    if (!hit) disk.save(tag, {bestIdx});
    algo = res[bestIdx].algo;
    // A fallback chosen for this batch must not replace the fixed plan.
    if (scaleFp16) cache[cacheKey] = algo;
    initialized = true;
  }

  void run(cublasLtHandle_t lt, void* ws, size_t wsSize,
           const void* A, const void* W, void* D, cudaStream_t stream) const {
    float alphaF = 1.0f, betaF = betaVal;
    __half alphaH = __float2half(1.0f), betaH = __float2half(betaVal);
    const void* aPtr = scaleFp16 ? (const void*)&alphaH : (const void*)&alphaF;
    const void* bPtr = scaleFp16 ? (const void*)&betaH  : (const void*)&betaF;
    FC_CHECK_LT(cublasLtMatmul(lt, desc, aPtr, W, layA, A, layB, bPtr, D, layC, D, layC, &algo, ws, wsSize, stream));
  }

  void destroy() noexcept {
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    desc = nullptr; layA = layB = layC = nullptr;
    initialized = false;
  }
};

#if CUDART_VERSION >= 12080
struct BlkGemmPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool initialized = false;
  float betaVal = 0.0f;

  // Caller holds the device group planning mutex.
  void initLocked(int gpuIdx, cublasLtHandle_t lt, void* ws, size_t wsSize,
                  int Mp, int N, int K, float beta,
                  void* dummyA, void* dummyB, void* dummySA, void* dummySB, void* dummyC, TuneMode policy, const TimingCache& disk) {
    destroy();
    betaVal = beta;
    FC_CHECK_LT(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummySB, sizeof(dummySB)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummySA, sizeof(dummySA)));

    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, N, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, Mp, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layC, CUDA_R_16F,     N, Mp, N));

    const int bucketB = bucketBatchSize(std::max(1, Mp / 361));
    auto cacheKey = std::make_tuple(gpuIdx, bucketB, N, K, (int)(beta > 0.5f), policy);
    auto& cache = disk.group<LtPlans>().block;
    auto it = cache.find(cacheKey);
    if (it != cache.end()) {
      cublasLtMatmulHeuristicResult_t chk{};
      if (cublasLtMatmulAlgoCheck(lt, desc, layA, layB, layC, layC, &it->second, &chk) == CUBLAS_STATUS_SUCCESS &&
          chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= wsSize) {
        algo = it->second;
        initialized = true;
        return;
      }
    }

    cublasLtMatmulPreference_t pref = nullptr;
    FC_CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    FC_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    const int kMax = 64;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nRes = 0;
    FC_CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, kMax, res, &nRes));

    float alpha = 1.0f;
    float bestMs = 1e9f;
    int bestIdx = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));

    const auto tag = "block-" + std::to_string(bucketB) + "-" + std::to_string(N) + "-" + std::to_string(K);
    const auto saved = disk.read(tag, {nRes});
    bool hit = false;
    for (int pass = saved.empty() ? 0 : -1; pass < nRes; pass++) {
      const int i = pass < 0 ? saved[0] : pass;
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      if (res[i].workspaceSize > wsSize) continue;
      if (policy == TuneMode::Preset || pass < 0) { bestIdx = i; hit = pass < 0; break; }
      if (cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &betaVal, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS)
        continue;
      if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); continue; }
      if (!disk.useCudaGraphs) {
        const float ms = timeDirect(st, e0, e1, 3, [&]() {
          for (int r = 0; r < 6; r++)
            FC_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &betaVal, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
        });
        if (ms < bestMs) { bestMs = ms; bestIdx = i; }
        continue;
      }
      cudaGraph_t g = nullptr;
      cudaGraphExec_t inst = nullptr;
      if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { (void)cudaGetLastError(); continue; }
      bool capOk = true;
      for (int r = 0; r < 6; r++) {
        if (cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &betaVal, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS) {
          capOk = false;
          break;
        }
      }
      if (cudaStreamEndCapture(st, &g) != cudaSuccess || !capOk || g == nullptr) {
        (void)cudaGetLastError();
        if (g) (void)cudaGraphDestroy(g);
        continue;
      }
      if (fcGraphInstantiate(&inst, g) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaGraphDestroy(g);
        continue;
      }
      FC_CHECK_CUDA(cudaGraphLaunch(inst, st));
      FC_CHECK_CUDA(cudaStreamSynchronize(st));
      FC_CHECK_CUDA(cudaEventRecord(e0, st));
      for (int r = 0; r < 3; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, st));
      FC_CHECK_CUDA(cudaEventRecord(e1, st));
      FC_CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < bestMs) { bestMs = ms; bestIdx = i; }
      FC_CHECK_CUDA(cudaGraphExecDestroy(inst));
      FC_CHECK_CUDA(cudaGraphDestroy(g));
    }

    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
    FC_CHECK_CUDA(cudaStreamDestroy(st));
    cublasLtMatmulPreferenceDestroy(pref);

    if (bestIdx < 0) {
      destroy();
      return;
    }
    if (!hit) disk.save(tag, {bestIdx});
    algo = res[bestIdx].algo;
    cache[cacheKey] = algo;
    initialized = true;
  }

  void run(cublasLtHandle_t lt, void* ws, size_t wsSize,
           const void* A, const void* sA, const void* W, const void* sW,
           void* D, cudaStream_t stream) const {
    float alpha = 1.0f;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sW, sizeof(sW)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sA, sizeof(sA)));
    FC_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, W, layA, A, layB, &betaVal, D, layC, D, layC, &algo, ws, wsSize, stream));
  }

  void destroy() noexcept {
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    desc = nullptr; layA = layB = layC = nullptr;
    initialized = false;
  }
};
#endif

template<typename T>
T* allocAndUpload(const std::vector<T>& vec, std::vector<void*>& owned) {
  T* ptr = nullptr;
  size_t bytes = vec.size() * sizeof(T);
  if (bytes == 0) return nullptr;
  FC_CHECK_CUDA(cudaMalloc(&ptr, bytes));
  owned.push_back(ptr);
  FC_CHECK_CUDA(cudaMemcpy(ptr, vec.data(), bytes, cudaMemcpyHostToDevice));
  return ptr;
}

half* allocAndUploadHalf(const std::vector<float>& vec, std::vector<void*>& owned) {
  if (vec.empty()) return nullptr;
  std::vector<half> h(vec.size());
  for (size_t i = 0; i < vec.size(); i++) h[i] = __float2half_rn(vec[i]);
  return allocAndUpload(h, owned);
}

half2* allocAndUploadHalf2(const std::vector<float>& vec, std::vector<void*>& owned) {
  if (vec.empty()) return nullptr;
  std::vector<half2> h(vec.size() / 2);
  for (size_t i = 0; i < h.size(); i++) h[i] = __floats2half2_rn(vec[2 * i], vec[2 * i + 1]);
  return allocAndUpload(h, owned);
}

void packMatrix8BitOnGpu(
  const std::vector<float>& wHost, int N, int K,
  int8_t*& d_q, float*& d_s, std::vector<void*>& owned, cudaStream_t stream,
  WeightLayout layout = WeightLayout::Projection
) {
  float* d_tmp = nullptr;
  FC_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  FC_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  FC_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  FC_CHECK_CUDA(cudaMalloc(&d_s, (size_t)N * sizeof(float)));
  owned.push_back(d_s);

  packWeight8BitKernel<<<N, 256, 0, stream>>>(d_tmp, d_q, d_s, N, K, layout);
  FC_CHECK_CUDA(cudaPeekAtLastError());
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  FC_CHECK_CUDA(cudaFree(d_tmp));
}

void packMatrixMxfp8OnGpu(
  const std::vector<float>& wHost, int N, int K,
  uint8_t*& d_q, uint8_t*& d_s, std::vector<void*>& owned, cudaStream_t stream
) {
  float* d_tmp = nullptr;
  FC_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  FC_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  FC_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  const size_t sBytes = (size_t)(N / 128) * (K / 128) * 512;
  FC_CHECK_CUDA(cudaMalloc(&d_s, sBytes));
  owned.push_back(d_s);
  FC_CHECK_CUDA(cudaMemsetAsync(d_s, 0, sBytes, stream));

  const int totalWarps = N * (K / 32);
  const int blocks = (totalWarps + 7) / 8;
  packWeightMxfp8Kernel<<<blocks, 256, 0, stream>>>(d_tmp, d_q, d_s, N, K);
  FC_CHECK_CUDA(cudaPeekAtLastError());
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  FC_CHECK_CUDA(cudaFree(d_tmp));
}

// Zero-calibration exact mathematical channel balancing:
// W1 [C, K1] rows scaled by a_c, W2 [N2, C] cols scaled by 1/a_c (exact FP32 identity!).
void balancePairEx(
  float* W1, int C, int K1,
  float* W2, int N2,
  float power, bool useL2, float maxClamp
) {
  if (power == 0.0f) return;
  const float minClamp = 1.0f / maxClamp;
  for (int c = 0; c < C; c++) {
    float n1 = 1e-8f, n2 = 1e-8f;
    if (useL2) {
      double s1 = 0.0, s2 = 0.0;
      for (int k = 0; k < K1; k++) { float v = W1[(size_t)c * K1 + k]; s1 += (double)v * v; }
      for (int n = 0; n < N2; n++) { float v = W2[(size_t)n * C + c]; s2 += (double)v * v; }
      n1 = sqrtf((float)(s1 / K1) + 1e-12f);
      n2 = sqrtf((float)(s2 / N2) + 1e-12f);
    } else {
      for (int k = 0; k < K1; k++) n1 = std::max(n1, fabsf(W1[(size_t)c * K1 + k]));
      for (int n = 0; n < N2; n++) n2 = std::max(n2, fabsf(W2[(size_t)n * C + c]));
    }
    float a = powf(n2 / n1, power);
    a = std::min(std::max(a, minClamp), maxClamp);
    const float invA = 1.0f / a;
    for (int k = 0; k < K1; k++) W1[(size_t)c * K1 + k] *= a;
    for (int n = 0; n < N2; n++) W2[(size_t)n * C + c] *= invA;
  }
}

struct DeviceInnerLayer {
  bool fp8Out = false;
  bool fp8Ug = false;
  bool fp8Down = false;
  bool staticOut = false;
  half*    norm1_gamma  = nullptr;
  float    norm1_eps    = 1e-6f;
  half2*   rope_cos_sin = nullptr;
  int8_t*  w_qkv        = nullptr; float*   s_qkv      = nullptr;
  int8_t*  w_out        = nullptr; float*   s_out      = nullptr;
  half*    norm2_gamma  = nullptr;
  float    norm2_eps    = 1e-6f;
  int8_t*  w_ug         = nullptr; float*   s_ug       = nullptr;
  int8_t*  w_down       = nullptr; float*   s_down     = nullptr;
  uint8_t* w_down_mx8   = nullptr; uint8_t* s_down_mx8 = nullptr;
};

struct DeviceOuterBlock {
  float*  pre_scale = nullptr;
  float*  pre_bias  = nullptr;
  int     pre_act   = 3;
  int8_t* w_pre_i8  = nullptr; float* s_pre_i8 = nullptr;
  half*   w_pre_h   = nullptr;

  std::vector<DeviceInnerLayer> inner;

  float*  post_scale = nullptr;
  float*  post_bias  = nullptr;
  int     post_act   = 3;
  int8_t* w_post_i8  = nullptr; float* s_post_i8 = nullptr;
  half*   w_post_h   = nullptr;
};

struct SharedDeviceWeights {
  int gpuIdx = 0;
  bool fp16Outer = false;
  std::vector<void*> owned;

  half* d_w_stem = nullptr; // [768, 224]
  std::vector<DeviceOuterBlock> blocks;
  std::vector<const DeviceInnerLayer*> allInner; // flat list for autotuning

  // Trunk tip & Heads
  float* d_tip_scale = nullptr;
  float* d_tip_bias  = nullptr;
  int    tipAct      = 3;
  half*  d_w_pgv     = nullptr; // [384, 768]

  float *d_g1_scale = nullptr, *d_g1_bias = nullptr, *d_w_gpool_to_bias = nullptr;
  float *d_p1_scale = nullptr, *d_p1_bias = nullptr, *d_w_p2 = nullptr;
  float *d_w_pass1 = nullptr, *d_b_pass1 = nullptr, *d_w_pass2 = nullptr;
  float *d_v1_scale = nullptr, *d_v1_bias = nullptr, *d_w_own = nullptr;
  float *d_w_v2 = nullptr, *d_b_v2 = nullptr;
  float *d_w_v3 = nullptr, *d_b_v3 = nullptr;
  float *d_w_sv3 = nullptr, *d_b_sv3 = nullptr;
  int g1Act = 3, p1Act = 3, passAct = 3, v1Act = 3, v2Act = 3;

  ~SharedDeviceWeights() {
    (void)cudaSetDevice(gpuIdx);
    for (void* p : owned) if (p) (void)cudaFree(p);
    owned.clear();
  }
};

std::map<std::tuple<int, const void*, int>, std::weak_ptr<SharedDeviceWeights>> g_sharedWeightsCache;

// SwiGLU computes SiLU(U) * G. Rescale only the linear G branch and
// compensate in the corresponding Down column, before packing either
// weight. With RMS-normalized inputs, the two gamma-weighted row norms
// bound |U*G| / C. This keeps SiLU(U)*G in range for E4M3 without
// activation calibration or a separate scale tensor in the hot path.
void balanceFp8Gate(
  std::vector<float>& ug, std::vector<float>& down, const std::vector<float>& gamma
) {
  const int C = static_cast<int>(gamma.size());
  const int F = static_cast<int>(down.size() / C);
  auto norm = [&](const float* w) {
    double sum = 0.0;
    for (int j = 0; j < C; j++) {
      const double z = static_cast<double>(w[j]) * gamma[j];
      sum += z * z;
    }
    return static_cast<float>(std::sqrt(sum + 1e-20));
  };
  for (int c = 0; c < F; c++) {
    const float* u = ug.data() + c * C;
    float* g = ug.data() + (F + c) * C;
    const float factor = std::exp2(std::floor(std::log2(0.5f / (norm(u) * norm(g)))));
    const float scale = std::max(1.0f / 4096.0f, std::min(4096.0f, factor));
    for (int j = 0; j < C; j++) {
      g[j] *= scale;
      down[j * F + c] /= scale;
    }
  }
}

void uploadBlocks(
  SharedDeviceWeights* W, const std::vector<HostOuterBlockDesc>& blocks,
  int C, int F, const ProjectionPolicy& policy, bool fp16Outer, bool enableMxfp8, cudaStream_t stream
) {
  W->blocks.resize(blocks.size());
  for (size_t b = 0; b < blocks.size(); b++) {
    const HostOuterBlockDesc& srcB = blocks[b];
    DeviceOuterBlock& dstB = W->blocks[b];
    dstB.pre_scale  = allocAndUpload(srcB.preScale, W->owned);
    dstB.pre_bias   = allocAndUpload(srcB.preBias, W->owned);
    dstB.pre_act    = srcB.preAct;
    dstB.post_scale = allocAndUpload(srcB.postScale, W->owned);
    dstB.post_bias  = allocAndUpload(srcB.postBias, W->owned);
    dstB.post_act   = srcB.postAct;

    if (fp16Outer) {
      dstB.w_pre_h  = allocAndUploadHalf(srcB.wPre, W->owned);
      dstB.w_post_h = allocAndUploadHalf(srcB.wPost, W->owned);
    } else if (!srcB.wPre.empty()) {
      packMatrix8BitOnGpu(srcB.wPre,  C, (2 * C), dstB.w_pre_i8,  dstB.s_pre_i8,  W->owned, stream);
      packMatrix8BitOnGpu(srcB.wPost, (2 * C), C, dstB.w_post_i8, dstB.s_post_i8, W->owned, stream);
    }

    dstB.inner.resize(srcB.inner.size());
    for (size_t i = 0; i < srcB.inner.size(); i++) {
      const HostInnerLayerDesc& srcL = srcB.inner[i];
      DeviceInnerLayer& dstL = dstB.inner[i];
      dstL.norm1_gamma  = allocAndUploadHalf(srcL.norm1Gamma, W->owned);
      dstL.norm1_eps    = srcL.norm1Eps;
      // K is contiguous, Q is in lane order. Keep the two table layouts
      // together, shared across all batch sizes and inference streams.
      const size_t ropeSize = srcL.ropeCosSin19.size();
      std::vector<float> rope = srcL.ropeCosSin19;
      rope.resize(2 * ropeSize);
      for (size_t j = 0; j < ropeSize; j++)
        rope[ropeSize + j] = srcL.ropeCosSin19[laneOrder32(static_cast<int>(j))];
      dstL.rope_cos_sin = allocAndUploadHalf2(rope, W->owned);
      dstL.norm2_gamma  = allocAndUploadHalf(srcL.norm2Gamma, W->owned);
      dstL.norm2_eps    = srcL.norm2Eps;

      std::vector<float> wQkvBal = srcL.wQkv;
      std::vector<float> wOutBal = srcL.wOut;
      // For static OUT, approximate the V channel's standard deviation
      // by the L2 norm of its gamma-weighted row. Fold the inverse
      // change of scale into OUT. Attention multiplies by 32 before
      // rounding, so the half-valued V tensor stays near unit scale.
      const unsigned bit = 1u << (i % 32);
      dstL.staticOut = (policy.staticOut & bit) != 0;
      if (dstL.staticOut) {
        for (int c = 0; c < C; c++) {
          float* v = wQkvBal.data() + ((2 * C) + c) * C;
          double ss = 0.0;
          for (int k = 0; k < C; k++) {
            float w = v[k] * srcL.norm1Gamma[k];
            ss += w * w;
          }
          const float step = std::max(1e-8f, static_cast<float>(std::sqrt(ss)) * policy.clip / 127.0f);
          for (int k = 0; k < C; k++) {
            v[k] /= 32.0f * step;
            wOutBal[k * C + c] *= step;
          }
        }
      } else {
        balancePairEx(wQkvBal.data() + (size_t)(2 * C) * C, C, C, wOutBal.data(), C, 0.5f, true, 4.0f);
      }

      packMatrix8BitOnGpu(wQkvBal, 3 * C, C, dstL.w_qkv, dstL.s_qkv, W->owned, stream, WeightLayout::Qkv);
      dstL.fp8Out = (policy.fp8Out & bit) != 0;
      dstL.fp8Ug = (policy.fp8Ug & bit) != 0;
      dstL.fp8Down = (policy.fp8Down & bit) != 0;
      packMatrix8BitOnGpu(wOutBal, C, C, dstL.w_out, dstL.s_out, W->owned, stream,
                          dstL.fp8Out ? WeightLayout::Fp8Out : WeightLayout::Projection);
      if (dstL.fp8Down) {
        std::vector<float> ug = srcL.wUg;
        std::vector<float> down = srcL.wDown;
        balanceFp8Gate(ug, down, srcL.norm2Gamma);
        if (dstL.fp8Ug) {
          // Normalize activations before E4M3 conversion. Apply gamma
          // here, leaving the RMS kernel free of per-channel loads.
          for (size_t j = 0; j < ug.size(); j++) ug[j] *= srcL.norm2Gamma[j % C];
        }
        packMatrix8BitOnGpu(ug, (2 * F), C, dstL.w_ug, dstL.s_ug, W->owned, stream,
                            dstL.fp8Ug ? WeightLayout::Fp8Ug : WeightLayout::DualFfn);
        packMatrix8BitOnGpu(down, C, F, dstL.w_down, dstL.s_down, W->owned, stream,
                            policy.fitDown ? WeightLayout::FittedFp8Down : WeightLayout::Fp8Down);
      } else {
        packMatrix8BitOnGpu(srcL.wUg, (2 * F), C, dstL.w_ug, dstL.s_ug, W->owned, stream, WeightLayout::DualFfn);
        packMatrix8BitOnGpu(srcL.wDown, C, F, dstL.w_down, dstL.s_down, W->owned, stream);
      }
      if (enableMxfp8) {
        packMatrixMxfp8OnGpu(srcL.wDown, C, F, dstL.w_down_mx8, dstL.s_down_mx8, W->owned, stream);
      }
    }
  }
  for (const auto& B : W->blocks)
    for (const auto& L : B.inner) W->allInner.push_back(&L);
}

std::shared_ptr<SharedDeviceWeights> getOrCreateSharedWeights(
  int gpuIdx, int smVersion, FastCudaMode mode, bool enableMxfp8, const HostModelData& model, cudaStream_t stream
) {
  // Shared weights and tuning results must agree on all projection layouts.
  const bool fp16Outer = mode == FastCudaMode::INT8_FP16_OUTER;
  const bool useFastFp8 = mode == FastCudaMode::FAST_FP8;
  const bool useMixedFp8 = mode == FastCudaMode::MIXED_FP8 || useFastFp8;
  // The GPU index in the cache key also fixes the architecture.
  const bool adaMixed = smVersion == 89 && mode == FastCudaMode::MIXED_FP8;
  const bool useStaticOut = mode == FastCudaMode::STATIC_INT8 || adaMixed;
  static std::mutex weightsMutex;
  std::lock_guard<std::mutex> lock(weightsMutex);
  auto key = std::make_tuple(gpuIdx, model.modelIdentity, (static_cast<int>(mode) << 1) | int(enableMxfp8));
  auto it = g_sharedWeightsCache.find(key);
  if (it != g_sharedWeightsCache.end()) {
    if (auto sp = it->second.lock()) return sp;
  }

  FC_CHECK_CUDA(cudaSetDevice(gpuIdx));
  auto W = std::make_shared<SharedDeviceWeights>();
  W->gpuIdx = gpuIdx;
  W->fp16Outer = fp16Outer;
  W->d_w_stem = allocAndUploadHalf(model.wStem, W->owned);

  ProjectionPolicy policy;
  policy.staticOut = useStaticOut ? 6u : 0u;
  policy.fp8Out = useFastFp8 ? 7u : useMixedFp8 && !adaMixed ? 2u : 0u;
  policy.fp8Ug = useFastFp8 ? 7u : adaMixed ? 5u : 0u;
  policy.fp8Down = useMixedFp8 ? 7u : 0u;
  uploadBlocks(W.get(), model.blocks, 384, 1152, policy, fp16Outer, enableMxfp8, stream);

  W->d_tip_scale = allocAndUpload(model.tipScale, W->owned);
  W->d_tip_bias  = allocAndUpload(model.tipBias, W->owned);
  W->tipAct      = model.tipAct;

  // Concatenated PGV [384, 768] FP16: p1(96) + g1(96) + v1(192)
  std::vector<float> wPgv;
  wPgv.reserve((size_t)384 * 768);
  wPgv.insert(wPgv.end(), model.wP1.begin(), model.wP1.end());
  wPgv.insert(wPgv.end(), model.wG1.begin(), model.wG1.end());
  wPgv.insert(wPgv.end(), model.wV1.begin(), model.wV1.end());
  W->d_w_pgv = allocAndUploadHalf(wPgv, W->owned);

  W->d_g1_scale        = allocAndUpload(model.g1Scale, W->owned);
  W->d_g1_bias         = allocAndUpload(model.g1Bias, W->owned);
  W->d_w_gpool_to_bias = allocAndUpload(model.wGpoolToBias, W->owned);
  W->d_p1_scale        = allocAndUpload(model.p1Scale, W->owned);
  W->d_p1_bias         = allocAndUpload(model.p1Bias, W->owned);
  W->d_w_p2            = allocAndUpload(model.wP2, W->owned);
  W->d_w_pass1         = allocAndUpload(model.wGpoolToPass1, W->owned);
  W->d_b_pass1         = allocAndUpload(model.bGpoolToPass1, W->owned);
  W->d_w_pass2         = allocAndUpload(model.wGpoolToPass2, W->owned);
  W->d_v1_scale        = allocAndUpload(model.v1Scale, W->owned);
  W->d_v1_bias         = allocAndUpload(model.v1Bias, W->owned);
  W->d_w_own           = allocAndUpload(model.wOwn, W->owned);
  W->d_w_v2            = allocAndUpload(model.wV2, W->owned);
  W->d_b_v2            = allocAndUpload(model.bV2, W->owned);
  W->d_w_v3            = allocAndUpload(model.wV3, W->owned);
  W->d_b_v3            = allocAndUpload(model.bV3, W->owned);
  W->d_w_sv3           = allocAndUpload(model.wSV3, W->owned);
  W->d_b_sv3           = allocAndUpload(model.bSV3, W->owned);
  W->g1Act   = model.g1Act;
  W->p1Act   = model.p1Act;
  W->passAct = model.passAct;
  W->v1Act   = model.v1Act;
  W->v2Act   = model.v2Act;

  g_sharedWeightsCache[key] = W;
  return W;
}

struct TunedVariantSet {
  bool valid = false;
  int outMode = 0;         // 0 = Grp32 INT8, 1 = Attn->FP16 + RowQuant<384> + PerTok INT8 OutProj
  int attnVar = 0;         // OUT_MODE=2 (Grp32)
  int attnFp16Var = 0;     // OUT_MODE=1 (FP16)
  int i8PreVar = 1;
  bool useFusedPreRms = false;
  int i8PreRmsVar = 0;
  int i8PostVar = 1;
  int i8QkvVar = 1;
  int i8OutGrpVar = 0;
  int i8OutTokVar = 1;
  bool useFusedOutRms = true;
  int i8OutRmsVar = 0;
  int ffnMode = 2;         // 1 = Grp64, 2 = Grp128, 4 = SM120 HW MXFP8, 5 = E4M3
  int fp8DualVar = 4;    // INT8 up/gate, E4M3 result
  int fp8UgVar = 0;      // E4M3 up/gate and result
  int fp8DownVar = 1;
  int i8DualGrp64Var = 0;
  int i8DualGrp128Var = 1;
  int i8DualMx8Var = 0;
  bool useCustomMx8Dn = false;
  int i8DnGrp64Var = 0;
  int i8DnGrp128Var = 6;
  bool useFusedDn64Rms = true;
  int i8Dn64RmsVar = 0;
  bool useFusedDn128Rms = true;
  int i8Dn128RmsVar = 0;
  bool useFusedDn64PostBn = false;
  int i8Dn64PostBnVar = 0;
  bool useFusedDn128PostBn = false;
  int i8Dn128PostBnVar = 0;
};

// Serialize the first sweep and publication only within one GPU type.
// The fast launch path does not need this lock once its graph exists.
struct GoPlans {
  std::mutex mutex;
  std::map<int, int> activeHandles;
  std::map<std::tuple<int, int, int, int, TuneMode>, int> chunks;
  std::map<std::tuple<int, int, int, int, TuneMode, bool>, TunedVariantSet> variants;
};

struct BatchPlanEntry {
  // A raw chunk plan may be used by a larger batch even when the same
  // number of rows run in smaller pieces as a standalone request.
  bool chunkPlanReady = false;
  int chunkB = 0; // 0 = unplanned, actualB = monolithic, otherwise split
  DenseGemmPlan planStem;
  DenseGemmPlan planHead;
  DenseGemmPlan planPreFp16;
  DenseGemmPlan planPostFp16;
#if CUDART_VERSION >= 12080
  BlkGemmPlan   planDnMx8;
#endif
  TunedVariantSet tv;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;

  void destroy() noexcept {
    if (graphExec) { (void)cudaGraphExecDestroy(graphExec); graphExec = nullptr; }
    if (graph)     { (void)cudaGraphDestroy(graph);         graph = nullptr; }
    planStem.destroy();
    planHead.destroy();
    planPreFp16.destroy();
    planPostFp16.destroy();
#if CUDART_VERSION >= 12080
    planDnMx8.destroy();
#endif
    chunkPlanReady = false;
    chunkB = 0;
  }
};

} // namespace

// ============================================================================
// Mode Parsing
// ============================================================================

const char* modeToString(FastCudaMode mode) {
  switch (mode) {
    case FastCudaMode::STATIC_INT8:     return "static-int8";
    case FastCudaMode::FAST_FP8:        return "fp8fast";
    case FastCudaMode::MIXED_FP8:       return "mixed";
    case FastCudaMode::AUTO:            return "auto";
    case FastCudaMode::INT8_ALL:        return "int8";
    case FastCudaMode::INT8_FP16_OUTER: return "fp16outer";
    default:                            return "unknown";
  }
}

FastCudaMode parseModeString(const std::string& s, bool& ok) {
  ok = true;
  if (s == "auto") return FastCudaMode::AUTO;
  if (s == "fp8fast") return FastCudaMode::FAST_FP8;
  if (s == "int8" || s == "int8_all") return FastCudaMode::INT8_ALL;
  if (s == "fp16outer" || s == "int8_fp16_outer") return FastCudaMode::INT8_FP16_OUTER;
  ok = false;
  return FastCudaMode::AUTO;
}

// ============================================================================
// FastCudaFullEngineImpl
// ============================================================================

struct FastCudaFullEngineImpl {
  static constexpr int S = 361;
  static constexpr int OUTER_C = 768;
  static constexpr int INNER_C = 384;
  static constexpr int FFN_DIM = 1152;
  static constexpr int H_DIM = 12;

  int gpuIdx = 0;
  int smVersion = 86;
  int l2CacheBytes = 0;
  TuneMode policy = TuneMode::Cached;
  GoPlans* plans = nullptr;
  TimingCache disk;
  int initConcurrentStreams = 1;
  bool registeredHandle = false;
  int maxBatchSize = 1;
  int maxM = 361;
  int maxMp = 384;
  int maxMp_alloc = 512;
  bool inputsUseNHWC = true;
  bool hasMask = false;
  bool multiStream = false;
  bool fp16Outer = false;
  bool useMixedFp8 = false;
  bool useFastFp8 = false;
  bool useStaticOut = false;
  bool enableMxfp8 = false;
  FastCudaMode mode = FastCudaMode::INT8_ALL;

  cudaStream_t stream = nullptr;
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t wsSize = 8 * 1024 * 1024;

  std::shared_ptr<SharedDeviceWeights> weights;
  std::vector<void*> owned;

  // Device I/O buffers
  float*    d_in_spatial    = nullptr;
  float*    d_in_global     = nullptr;
  uint8_t*  d_mask_u8       = nullptr;
  uint32_t* d_mask_bits     = nullptr;
  float*    d_mask_sum      = nullptr;

  float*    d_out_blob      = nullptr;
  size_t    outBlobBytes    = 0;
  float*    d_out_policy    = nullptr; // [maxB, 724]
  float*    d_out_value     = nullptr; // [maxB, 3]
  float*    d_out_scoreVal  = nullptr; // [maxB, 6]
  float*    d_out_ownership = nullptr; // [maxB, 361]

  // Activation workspace
  half*     d_x_outer   = nullptr; // [maxMp_alloc, 768]
  half*     d_x_inner   = nullptr; // [maxMp_alloc, 384]
  half*     d_scratch   = nullptr; // [maxMp_alloc, 1152]
  int8_t*   d_qbuf      = nullptr; // [maxMp_alloc, 1152]
  float*    d_row_scale = nullptr; // [maxMp_alloc]
  float*    d_grp_scale = nullptr; // [18, maxMp_alloc]
  uint8_t*  d_mx_scale  = nullptr; // SWIZZLE_32_4_4 UE8M0 scales for SM 12.0 MXFP8
  size_t    mxScaleBytes = 0;

  std::vector<BatchPlanEntry> batchPlans; // indexed by actualB [1..maxBatchSize]
  std::string lastSummary;

  // ---- Kernel Attribute Setup ----
  template<bool MSK, int OUT_MODE>
  void prepareAttn19Attrs() const {
    constexpr size_t smem19 = (size_t)2 * 384 * 32 * sizeof(half) + (MSK ? (size_t)12 * sizeof(uint32_t) : 0);
    auto setAttr = [&](auto fn) {
      if constexpr (MSK)
        FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem19));
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1,  8, 2,  64, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 12, 2,  64, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  6, 2,  64, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  4, 2,  64, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1,  8, 2, 128, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 12, 2, 128, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  6, 2, 128, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  8, 2, 128, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 3,  8, 2,  64, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 3,  8, 2, 128, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 2, 12, 2,  64, 1, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 2, 12, 2,  96, 1, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 12, 2,  96, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 23, 1,  64, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 23, 1,  96, 0, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16_2QKernel  <MSK, 1, 12, 1,  64, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16_2QKernel  <MSK, 1, 12, 2,  32, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16_2QKernel  <MSK, 2,  6, 2,  64, OUT_MODE>);
    setAttr(megaFusedAttn19Fp16_2QKernel  <MSK, 1, 12, 1,  96, OUT_MODE>);
  }

  template<bool MSK, int OUT_MODE>
  void launchAttn19(int variant, int B, const DeviceInnerLayer& L, void* O_out, cudaStream_t s) const {
    constexpr size_t smem19 = MSK ? ((size_t)2 * 384 * 32 * sizeof(half) + (size_t)12 * sizeof(uint32_t)) : 0;
    if      (variant == 0)  megaFusedAttn19Fp16Grp32Kernel<MSK, 1,  8, 2,  64, 0, OUT_MODE><<<dim3(1, 12, B), 256, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 1)  megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 12, 2,  64, 0, OUT_MODE><<<dim3(1, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 2)  megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  6, 2,  64, 0, OUT_MODE><<<dim3(2, 12, B), 192, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 3)  megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  4, 2,  64, 0, OUT_MODE><<<dim3(2, 12, B), 128, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 4)  megaFusedAttn19Fp16Grp32Kernel<MSK, 1,  8, 2, 128, 0, OUT_MODE><<<dim3(1, 12, B), 256, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 5)  megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 12, 2, 128, 0, OUT_MODE><<<dim3(1, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 6)  megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  6, 2, 128, 0, OUT_MODE><<<dim3(2, 12, B), 192, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 7)  megaFusedAttn19Fp16Grp32Kernel<MSK, 2,  8, 2, 128, 0, OUT_MODE><<<dim3(2, 12, B), 256, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 8)  megaFusedAttn19Fp16Grp32Kernel<MSK, 3,  8, 2,  64, 0, OUT_MODE><<<dim3(3, 12, B), 256, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 9)  megaFusedAttn19Fp16Grp32Kernel<MSK, 3,  8, 2, 128, 0, OUT_MODE><<<dim3(3, 12, B), 256, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 10) megaFusedAttn19Fp16Grp32Kernel<MSK, 2, 12, 2,  64, 1, OUT_MODE><<<dim3(2, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 11) megaFusedAttn19Fp16Grp32Kernel<MSK, 2, 12, 2,  96, 1, OUT_MODE><<<dim3(2, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 12) megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 12, 2,  96, 0, OUT_MODE><<<dim3(1, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 13) megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 23, 1,  64, 0, OUT_MODE><<<dim3(1, 12, B), 736, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 14) megaFusedAttn19Fp16Grp32Kernel<MSK, 1, 23, 1,  96, 0, OUT_MODE><<<dim3(1, 12, B), 736, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 15) megaFusedAttn19Fp16_2QKernel  <MSK, 1, 12, 1,  64, OUT_MODE>   <<<dim3(1, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 16) megaFusedAttn19Fp16_2QKernel  <MSK, 1, 12, 2,  32, OUT_MODE>   <<<dim3(1, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else if (variant == 17) megaFusedAttn19Fp16_2QKernel  <MSK, 2,  6, 2,  64, OUT_MODE>   <<<dim3(2, 12, B), 192, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
    else                    megaFusedAttn19Fp16_2QKernel  <MSK, 1, 12, 1,  96, OUT_MODE>   <<<dim3(1, 12, B), 384, smem19, s>>>(d_scratch, L.rope_cos_sin, d_mask_bits, O_out, d_grp_scale, maxMp_alloc);
  }

  void launchAttention(int variant, int batch, const DeviceInnerLayer& L, bool perToken, cudaStream_t s) const {
    if (L.staticOut) {
      if (hasMask) launchAttn19<true,  4>(variant, batch, L, d_qbuf, s);
      else         launchAttn19<false, 4>(variant, batch, L, d_qbuf, s);
    } else if (L.fp8Out) {
      if (hasMask) launchAttn19<true,  3>(variant, batch, L, d_qbuf, s);
      else         launchAttn19<false, 3>(variant, batch, L, d_qbuf, s);
    } else if (perToken) {
      if (hasMask) launchAttn19<true,  1>(variant, batch, L, d_qbuf, s);
      else         launchAttn19<false, 1>(variant, batch, L, d_qbuf, s);
    } else {
      if (hasMask) launchAttn19<true,  2>(variant, batch, L, d_qbuf, s);
      else         launchAttn19<false, 2>(variant, batch, L, d_qbuf, s);
    }
  }

  template<int K_DIM, int N_DIM, bool ADD_RES, bool FP8 = false>
  void prepareInt8GemmAttrs() const {
    auto c100 = [](auto fn) { (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    if constexpr ((N_DIM % 128) == 0) {
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, false, 2, 2, false, false, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  false, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  false, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 2, 4, true,  2, 2, false, false, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64, 128, 2, 2, true,  3, 2, false, false, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  96, 128, 3, 2, true,  2, 3, true,  true, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  true, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  true, FP8>);
    }
    if constexpr ((N_DIM % 96) == 0) {
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  96, 4, 2, true,  2, 2, false, false, FP8>);
      c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  96, 2, 3, true,  3, 2, false, false, FP8>);
    }
    c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  64, 2, 2, true,  3, 2, false, false, FP8>);
    c100(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  64, 2, 2, true,  4, 2, false, false, FP8>);
  }

  template<int K_DIM, int N_DIM, bool ADD_RES, bool FP8 = false>
  void launchInt8Gemm(int variant, int M, const int8_t* A, const float* sA, const int8_t* W, const float* sW, half* D, cudaStream_t s) const {
    auto g = [&](int bm, int bn) { return dim3((M + bm - 1) / bm, N_DIM / bn); };
    if constexpr ((N_DIM % 128) == 0) {
      if      (variant == 0)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, false, 2, 2, false, false, FP8><<<g(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 1)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  false, FP8><<<g(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 2)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  false, FP8><<<g(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 3)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 2, 4, true,  2, 2, false, false, FP8><<<g(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 7)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64, 128, 2, 2, true,  3, 2, false, false, FP8><<<g( 64, 128), 128, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 9)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  96, 128, 3, 2, true,  2, 3, true,  true, FP8><<<g( 96, 128), 192, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 10) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  true, FP8><<<g(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 11) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  true, FP8><<<g(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
    }
    if constexpr ((N_DIM % 96) == 0) {
      if      (variant == 4)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  96, 4, 2, true,  2, 2, false, false, FP8><<<g(128,  96), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 5)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  96, 2, 3, true,  3, 2, false, false, FP8><<<g( 64,  96), 192, 0, s>>>(A, sA, W, sW, D, M);
    }
    if      (variant == 6) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  64, 2, 2, true,  3, 2, false, false, FP8><<<g(128,  64), 128, 0, s>>>(A, sA, W, sW, D, M);
    else if (variant == 8) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  64, 2, 2, true,  4, 2, false, false, FP8><<<g( 64,  64), 128, 0, s>>>(A, sA, W, sW, D, M);
  }

  void prepareOutGrp32Attrs() const {
    auto c100 = [](auto fn) { (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    c100(gemmOutGrp32Kernel<384, 384, 128, 128, 4, 2, 2, 2, 1>);
    c100(gemmOutGrp32Kernel<384, 384, 128,  64, 4, 2, 3, 2, 4>);
    c100(gemmOutGrp32Kernel<384, 384,  64, 128, 2, 4, 3, 2, 4>);
    c100(gemmOutGrp32Kernel<384, 384,  64,  64, 2, 2, 3, 2, 4>);
    c100(gemmOutGrp32W16Kernel<384>);
    c100(gemmOutGrp32Kernel<384, 384,  64,  96, 2, 3, 3, 2, 4>);
    c100(gemmOutGrp32Kernel<384, 384,  96,  64, 3, 2, 3, 2, 4>);
    c100(gemmOutGrp32Kernel<384, 384, 128, 128, 4, 2, 3, 2, 4>);
  }

  void launchOutGrp32(int variant, int M, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW, half* D, cudaStream_t s) const {
    auto g = [&](int bm, int bn) { return dim3((M + bm - 1) / bm, 384 / bn); };
    if      (variant == 0) gemmOutGrp32Kernel<384, 384, 128, 128, 4, 2, 2, 2, 1><<<g(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 1) gemmOutGrp32Kernel<384, 384, 128,  64, 4, 2, 3, 2, 4><<<g(128,  64), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 2) gemmOutGrp32Kernel<384, 384,  64, 128, 2, 4, 3, 2, 4><<<g( 64, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 3) gemmOutGrp32Kernel<384, 384,  64,  64, 2, 2, 3, 2, 4><<<g( 64,  64), 128, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 4) gemmOutGrp32W16Kernel<384>                           <<<g(128, 128), 512, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 5) gemmOutGrp32Kernel<384, 384,  64,  96, 2, 3, 3, 2, 4><<<g( 64,  96), 192, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 6) gemmOutGrp32Kernel<384, 384,  96,  64, 3, 2, 3, 2, 4><<<g( 96,  64), 192, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else                   gemmOutGrp32Kernel<384, 384, 128, 128, 4, 2, 3, 2, 4><<<g(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
  }

  template<int K_DIM, int GRP_SIZE>
  void prepareGrpResRmsAttrs() const {
    auto setSm = [](auto fn, size_t sm) {
      FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setSm(gemmGrpResRmsKernel<K_DIM, 384, GRP_SIZE, 64, 2,  6, 3, 1>, 3 * (64 + 384) * 64);
    setSm(gemmGrpResRmsKernel<K_DIM, 384, GRP_SIZE, 64, 2,  6, 2, 1>, 2 * (64 + 384) * 64);
    setSm(gemmGrpResRmsKernel<K_DIM, 384, GRP_SIZE, 32, 1, 12, 2, 1>, 2 * (32 + 384) * 64);
  }

  template<int K_DIM, int GRP_SIZE>
  void launchGrpResRms(
    int variant, int M, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW,
    half* D, const half* nextGamma, int8_t* Y_q, float* rowScale, float eps, cudaStream_t s
  ) const {
    if      (variant == 0) gemmGrpResRmsKernel<K_DIM, 384, GRP_SIZE, 64, 2,  6, 3, 1><<<(M + 63) / 64, 384, 3 * (64 + 384) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, maxMp_alloc, eps);
    else if (variant == 1) gemmGrpResRmsKernel<K_DIM, 384, GRP_SIZE, 64, 2,  6, 2, 1><<<(M + 63) / 64, 384, 2 * (64 + 384) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, maxMp_alloc, eps);
    else                   gemmGrpResRmsKernel<K_DIM, 384, GRP_SIZE, 32, 1, 12, 2, 1><<<(M + 31) / 32, 384, 2 * (32 + 384) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, maxMp_alloc, eps);
  }

  void preparePreRmsAttrs() const {
    auto setSm = [](auto fn, size_t sm) {
      FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setSm(gemmTokRmsKernel<768, 384, 64, 2,  6, 3, 1>, 3 * (64 + 384) * 64);
    setSm(gemmTokRmsKernel<768, 384, 64, 2,  6, 2, 1>, 2 * (64 + 384) * 64);
    setSm(gemmTokRmsKernel<768, 384, 32, 1, 12, 2, 1>, 2 * (32 + 384) * 64);
  }

  void launchPreRms(
    int variant, int M, const int8_t* A, const float* sA, const int8_t* W, const float* sW,
    half* D, const half* nextGamma, int8_t* Y_q, float* rowScale, float eps, cudaStream_t s
  ) const {
    if      (variant == 0) gemmTokRmsKernel<768, 384, 64, 2,  6, 3, 1><<<(M + 63) / 64, 384, 3 * (64 + 384) * 64, s>>>(A, sA, W, sW, D, nextGamma, Y_q, rowScale, M, maxMp_alloc, eps);
    else if (variant == 1) gemmTokRmsKernel<768, 384, 64, 2,  6, 2, 1><<<(M + 63) / 64, 384, 2 * (64 + 384) * 64, s>>>(A, sA, W, sW, D, nextGamma, Y_q, rowScale, M, maxMp_alloc, eps);
    else                   gemmTokRmsKernel<768, 384, 32, 1, 12, 2, 1><<<(M + 31) / 32, 384, 2 * (32 + 384) * 64, s>>>(A, sA, W, sW, D, nextGamma, Y_q, rowScale, M, maxMp_alloc, eps);
  }

  template<int GRP_SIZE, bool MSK>
  void prepareDnPostBnAttrs() const {
    auto setSm = [](auto fn, size_t sm) {
      FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setSm(gemmGrpResPostBnActInt8Kernel<1152, 384, GRP_SIZE, MSK, 64, 2,  6, 3, 1>, 3 * (64 + 384) * 64);
    setSm(gemmGrpResPostBnActInt8Kernel<1152, 384, GRP_SIZE, MSK, 64, 2,  6, 2, 1>, 2 * (64 + 384) * 64);
    setSm(gemmGrpResPostBnActInt8Kernel<1152, 384, GRP_SIZE, MSK, 32, 1, 12, 2, 1>, 2 * (32 + 384) * 64);
  }

  template<int GRP_SIZE, bool MSK>
  void launchDnPostBn(
    int variant, int M, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW,
    const half* D_res, const uint8_t* mU8, const float* pScale, const float* pBias,
    int8_t* Y_q, float* rowScale, int pAct, cudaStream_t s
  ) const {
    if      (variant == 0) gemmGrpResPostBnActInt8Kernel<1152, 384, GRP_SIZE, MSK, 64, 2,  6, 3, 1><<<(M + 63) / 64, 384, 3 * (64 + 384) * 64, s>>>(A, sA_col, W, sW, D_res, mU8, pScale, pBias, Y_q, rowScale, M, maxMp_alloc, pAct);
    else if (variant == 1) gemmGrpResPostBnActInt8Kernel<1152, 384, GRP_SIZE, MSK, 64, 2,  6, 2, 1><<<(M + 63) / 64, 384, 2 * (64 + 384) * 64, s>>>(A, sA_col, W, sW, D_res, mU8, pScale, pBias, Y_q, rowScale, M, maxMp_alloc, pAct);
    else                   gemmGrpResPostBnActInt8Kernel<1152, 384, GRP_SIZE, MSK, 32, 1, 12, 2, 1><<<(M + 31) / 32, 384, 2 * (32 + 384) * 64, s>>>(A, sA_col, W, sW, D_res, mU8, pScale, pBias, Y_q, rowScale, M, maxMp_alloc, pAct);
  }

  void prepareDualFfnGrp64Attrs() const {
    auto c100 = [](auto fn) { (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    c100(dualFfnWmGrp64Int8Kernel<384, 1152, 128, 4, 2, 3>);
    c100(dualFfnWmGrp64Int8Kernel<384, 1152,  96, 3, 2, 3>);
    c100(dualFfnWmGrp64Int8Kernel<384, 1152,  64, 2, 4, 2>);
    c100(dualFfnGrp64Int8Kernel  <384, 1152, 128, 8, 2, 3>);
    c100(dualFfnGrp64Int8Kernel  <384, 1152,  64, 4, 2, 3>);
    c100(dualFfnGrp64Int8Kernel  <384, 1152,  64, 4, 4, 2>);
  }

  void launchDualFfnGrp64(int variant, int M, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug, int8_t* P_i8, float* sP_col, cudaStream_t s) const {
    auto g = [&](int bm) { return dim3((M + bm - 1) / bm, 1152 / 64); };
    if      (variant == 0) dualFfnWmGrp64Int8Kernel<384, 1152, 128, 4, 2, 3><<<g(128), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 1) dualFfnWmGrp64Int8Kernel<384, 1152,  96, 3, 2, 3><<<g( 96), 192, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 2) dualFfnWmGrp64Int8Kernel<384, 1152,  64, 2, 4, 2><<<g( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 3) dualFfnGrp64Int8Kernel  <384, 1152, 128, 8, 2, 3><<<g(128), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 4) dualFfnGrp64Int8Kernel  <384, 1152,  64, 4, 2, 3><<<g( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else                   dualFfnGrp64Int8Kernel  <384, 1152,  64, 4, 4, 2><<<g( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
  }

  void prepareDnGrp64Attrs() const {
    auto c100 = [](auto fn) { (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    c100(gemmDnGrp64Kernel<1152, 384, 128, 128, 4, 2, 2, 2, 1>);
    c100(gemmDnGrp64Kernel<1152, 384, 128, 128, 4, 2, 3, 2, 1>);
    c100(gemmDnGrp64Kernel<1152, 384,  64, 128, 2, 4, 3, 2, 1>);
    c100(gemmDnGrp64Kernel<1152, 384, 128,  64, 4, 2, 3, 2, 1>);
    c100(gemmDnGrp64W16Kernel<1152, 384>);
    c100(gemmDnGrp64Kernel<1152, 384,  64,  96, 2, 3, 3, 2, 1>);
    c100(gemmDnGrp64Kernel<1152, 384,  96,  64, 3, 2, 3, 2, 1>);
  }

  void launchDnGrp64(int variant, int M, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW, half* D, cudaStream_t s) const {
    auto g = [&](int bm, int bn) { return dim3((M + bm - 1) / bm, 384 / bn); };
    if      (variant == 0) gemmDnGrp64Kernel<1152, 384, 128, 128, 4, 2, 2, 2, 1> <<<g(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 1) gemmDnGrp64Kernel<1152, 384, 128, 128, 4, 2, 3, 2, 1> <<<g(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 2) gemmDnGrp64Kernel<1152, 384,  64, 128, 2, 4, 3, 2, 1> <<<g( 64, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 3) gemmDnGrp64Kernel<1152, 384, 128,  64, 4, 2, 3, 2, 1> <<<g(128,  64), 256, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 4) gemmDnGrp64W16Kernel<1152, 384>                       <<<g(128, 128), 512, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 5) gemmDnGrp64Kernel<1152, 384,  64,  96, 2, 3, 3, 2, 1> <<<g( 64,  96), 192, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else                   gemmDnGrp64Kernel<1152, 384,  96,  64, 3, 2, 3, 2, 1> <<<g( 96,  64), 192, 0, s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
  }

  void prepareDnGrp128Attrs() const {
    auto c100 = [](auto fn) { (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    auto setSm = [](auto fn, size_t sm) {
      FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    c100(dualFfnGrp128Int8Kernel<384, 1152>);
    setSm(dualFfnWmGrp128Int8Kernel<384, 1152, 128, 4, 3, 1>, 3 * (128 + 256) * 64);
    setSm(dualFfnWmGrp128Int8Kernel<384, 1152,  96, 3, 3, 1>, 3 * ( 96 + 256) * 64);
    setSm(dualFfnWmGrp128Int8Kernel<384, 1152,  64, 2, 3, 1>, 3 * ( 64 + 256) * 64);
    setSm(dualFfnWmGrp128Int8Kernel<384, 1152,  64, 2, 2, 2>, 2 * ( 64 + 256) * 64);
    c100(gemmDnGrp128Kernel<1152, 384,  64, 128, 2, 4, 3, 2>);
    c100(gemmDnGrp128Kernel<1152, 384, 128,  64, 4, 2, 3, 2>);
    c100(gemmDnGrp128Kernel<1152, 384,  96,  64, 3, 2, 3, 2>);
    c100(gemmDnGrp128Kernel<1152, 384,  64,  96, 2, 3, 3, 2>);
    c100(gemmDnGrp128Kernel<1152, 384, 128, 128, 4, 4, 3, 1>);
    c100(gemmDnGrp128Kernel<1152, 384,  96, 128, 3, 4, 3, 1>);
    setSm(gemmDnGrp128Bk128Kernel<1152, 384,  64, 128, 2, 4, 2>, 2 * ( 64 + 128) * 128);
    setSm(gemmDnGrp128Bk128Kernel<1152, 384, 128,  64, 4, 2, 2>, 2 * (128 +  64) * 128);
    setSm(gemmDnGrp128Bk128Kernel<1152, 384, 128, 128, 4, 4, 1>, 2 * (128 + 128) * 128);
  }

  void launchDualFfnGrp128(int variant, int M, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug, int8_t* P_i8, float* sP_col, cudaStream_t s) const {
    auto g = [&](int bm) { return dim3((M + bm - 1) / bm, 1152 / 128); };
    if      (variant == 0) dualFfnGrp128Int8Kernel  <384, 1152>                 <<<g( 64), 256, 0,                    s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 1) dualFfnWmGrp128Int8Kernel<384, 1152, 128, 4, 3, 1>   <<<g(128), 512, 3 * (128 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 2) dualFfnWmGrp128Int8Kernel<384, 1152,  96, 3, 3, 1>   <<<g( 96), 384, 3 * ( 96 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else if (variant == 3) dualFfnWmGrp128Int8Kernel<384, 1152,  64, 2, 3, 1>   <<<g( 64), 256, 3 * ( 64 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
    else                   dualFfnWmGrp128Int8Kernel<384, 1152,  64, 2, 2, 2>   <<<g( 64), 256, 2 * ( 64 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, maxMp_alloc);
  }

  void launchDnGrp128(int variant, int M, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW, half* D, cudaStream_t s) const {
    auto g = [&](int bm, int bn) { return dim3((M + bm - 1) / bm, 384 / bn); };
    if      (variant == 0) gemmDnGrp128Kernel     <1152, 384,  64, 128, 2, 4, 3, 2><<<g( 64, 128), 256, 0,                  s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 1) gemmDnGrp128Kernel     <1152, 384, 128,  64, 4, 2, 3, 2><<<g(128,  64), 256, 0,                  s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 2) gemmDnGrp128Kernel     <1152, 384,  96,  64, 3, 2, 3, 2><<<g( 96,  64), 192, 0,                  s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 3) gemmDnGrp128Kernel     <1152, 384,  64,  96, 2, 3, 3, 2><<<g( 64,  96), 192, 0,                  s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 4) gemmDnGrp128Kernel     <1152, 384, 128, 128, 4, 4, 3, 1><<<g(128, 128), 512, 0,                  s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 5) gemmDnGrp128Kernel     <1152, 384,  96, 128, 3, 4, 3, 1><<<g( 96, 128), 384, 0,                  s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 6) gemmDnGrp128Bk128Kernel<1152, 384,  64, 128, 2, 4, 2>   <<<g( 64, 128), 256, 2 * ( 64 + 128)*128,s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else if (variant == 7) gemmDnGrp128Bk128Kernel<1152, 384, 128,  64, 4, 2, 2>   <<<g(128,  64), 256, 2 * (128 +  64)*128,s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
    else                   gemmDnGrp128Bk128Kernel<1152, 384, 128, 128, 4, 4, 1>   <<<g(128, 128), 512, 2 * (128 + 128)*128,s>>>(A, sA_col, W, sW, D, M, maxMp_alloc);
  }

#if CUDART_VERSION >= 12080
  void prepareCustomMx8DnAttrs() const {
    constexpr size_t sm = 2 * (128 + 64) * 128;
    FC_CHECK_CUDA(cudaFuncSetAttribute(gemmMxfp8DownTileKernel<1152, 384, 128, 64, 4, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
    (void)cudaFuncSetAttribute(gemmMxfp8DownTileKernel<1152, 384, 128, 64, 4, 2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  }

  void launchCustomMx8Dn(int M, const uint8_t* A, const uint8_t* SA, const uint8_t* W, const uint8_t* SW, half* D, cudaStream_t s) const {
    constexpr size_t sm = 2 * (128 + 64) * 128;
    gemmMxfp8DownTileKernel<1152, 384, 128, 64, 4, 2, 2><<<dim3((M + 127) / 128, 384 / 64), 256, sm, s>>>(A, SA, W, SW, D, M);
  }
#endif

  template<int OUT_KIND>
  void prepareDualFfnOutAttrs() const {
    auto c100 = [](auto fn) { (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    auto setSm = [](auto fn, size_t sm) {
      FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setSm(dualFfnWm128OutKernel<384, 1152, 128, 4, 3, 1, OUT_KIND>, 3 * (128 + 256) * 64);
    setSm(dualFfnWm128OutKernel<384, 1152, 128, 4, 2, 1, OUT_KIND>, 2 * (128 + 256) * 64);
    setSm(dualFfnWm128OutKernel<384, 1152,  96, 3, 3, 1, OUT_KIND>, 3 * ( 96 + 256) * 64);
    setSm(dualFfnWm128OutKernel<384, 1152,  64, 2, 2, 2, OUT_KIND>, 2 * ( 64 + 256) * 64);
    c100(dualFfnWm64OutKernel  <384, 1152, 128, 4, 3, 2, OUT_KIND>);
    c100(dualFfnWm64OutKernel  <384, 1152,  96, 3, 3, 2, OUT_KIND>);
    c100(dualFfnWm64OutKernel  <384, 1152,  64, 2, 2, 4, OUT_KIND>);
  }

  template<int OUT_KIND>
  void launchDualFfnOut(
    int variant, int M, int Mp, const int8_t* A, const float* sA,
    const int8_t* W_ug, const float* sW_ug, void* P_out, uint8_t* P_swz, cudaStream_t s,
    bool fp8Input = false
  ) const {
    // For MXFP8 (OUT_KIND==2), cover full Mp so all padding rows [M, Mp) get cleanly zeroed in P_out & P_swz!
    const int mCov = (OUT_KIND == 2) ? Mp : M;
    auto g128 = [&](int bm) { return dim3((mCov + bm - 1) / bm, 1152 / 128); };
    auto g64  = [&](int bm) { return dim3((mCov + bm - 1) / bm, 1152 / 64); };
    if constexpr (OUT_KIND == 3) {
      if (fp8Input) {
        const dim3 grid = g64(128);
        if (variant == 0)
          dualFfnWm64OutKernel<384, 1152, 128, 4, 2, 3, 3, true><<<grid, 256, 0, s>>>(A, nullptr, W_ug, sW_ug, P_out, nullptr, M, Mp);
        else if (variant == 1)
          dualFfnWm64OutKernel<384, 1152, 128, 4, 3, 2, 3, true><<<grid, 256, 0, s>>>(A, nullptr, W_ug, sW_ug, P_out, nullptr, M, Mp);
        else
          dualFfnWm64OutKernel<384, 1152, 128, 4, 2, 2, 3, true><<<grid, 256, 0, s>>>(A, nullptr, W_ug, sW_ug, P_out, nullptr, M, Mp);
        return;
      }
    }
    if      (variant == 0) dualFfnWm128OutKernel<384, 1152, 128, 4, 3, 1, OUT_KIND><<<g128(128), 512, 3 * (128 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
    else if (variant == 1) dualFfnWm128OutKernel<384, 1152, 128, 4, 2, 1, OUT_KIND><<<g128(128), 512, 2 * (128 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
    else if (variant == 2) dualFfnWm128OutKernel<384, 1152,  96, 3, 3, 1, OUT_KIND><<<g128( 96), 384, 3 * ( 96 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
    else if (variant == 3) dualFfnWm128OutKernel<384, 1152,  64, 2, 2, 2, OUT_KIND><<<g128( 64), 256, 2 * ( 64 + 256) * 64, s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
    else if (variant == 4) dualFfnWm64OutKernel <384, 1152, 128, 4, 3, 2, OUT_KIND><<<g64 (128), 256, 0,                    s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
    else if (variant == 5) dualFfnWm64OutKernel <384, 1152,  96, 3, 3, 2, OUT_KIND><<<g64 ( 96), 192, 0,                    s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
    else                   dualFfnWm64OutKernel <384, 1152,  64, 2, 2, 4, OUT_KIND><<<g64 ( 64), 128, 0,                    s>>>(A, sA, W_ug, sW_ug, P_out, P_swz, M, Mp);
  }

  // ---- Core Outer+Inner Block Pipeline (shared by Stage-2 Autotuner & Production Forward!) ----
  void enqueueOuterBlocks(
    int curB, const BatchPlanEntry& bp, const TunedVariantSet& tv, int nBlocks, cudaStream_t s
  ) const {
    const int M = curB * S;
    const int Mp = ((M + 127) / 128) * 128;
    const int Mp_pad = Mp + 128;
    const dim3 gridWarp((Mp_pad + 7) / 8);
    int8_t* scrI8 = reinterpret_cast<int8_t*>(d_scratch);

    for (int bi = 0; bi < nBlocks; bi++) {
      const DeviceOuterBlock& B = weights->blocks[(size_t)bi];

      // 2a. preBN + SiLU + preConv (768 -> 384) -> d_x_inner (+ optional fused L0 RMSNorm!)
      bool skipNextNorm1 = false;
      if (fp16Outer) {
        if (hasMask) scaleBiasActFp16WarpKernel<768, true ><<<gridWarp, 256, 0, s>>>(d_x_outer, d_mask_u8, B.pre_scale, B.pre_bias, d_scratch, M, Mp, B.pre_act);
        else         scaleBiasActFp16WarpKernel<768, false><<<gridWarp, 256, 0, s>>>(d_x_outer, nullptr,   B.pre_scale, B.pre_bias, d_scratch, M, Mp, B.pre_act);
        bp.planPreFp16.run(lt, ws, wsSize, d_scratch, B.w_pre_h, d_x_inner, s);
      } else if (tv.useFusedPreRms && !B.inner.empty()) {
        if (hasMask) scaleBiasActInt8WarpKernel<768, true ><<<gridWarp, 256, 0, s>>>(d_x_outer, d_mask_u8, B.pre_scale, B.pre_bias, scrI8, d_row_scale, M, Mp_pad, B.pre_act);
        else         scaleBiasActInt8WarpKernel<768, false><<<gridWarp, 256, 0, s>>>(d_x_outer, nullptr,   B.pre_scale, B.pre_bias, scrI8, d_row_scale, M, Mp_pad, B.pre_act);
        launchPreRms(tv.i8PreRmsVar, M, scrI8, d_row_scale, B.w_pre_i8, B.s_pre_i8, d_x_inner, B.inner[0].norm1_gamma, d_qbuf, d_row_scale, B.inner[0].norm1_eps, s);
        skipNextNorm1 = true;
      } else {
        if (hasMask) scaleBiasActInt8WarpKernel<768, true ><<<gridWarp, 256, 0, s>>>(d_x_outer, d_mask_u8, B.pre_scale, B.pre_bias, d_qbuf, d_row_scale, M, Mp_pad, B.pre_act);
        else         scaleBiasActInt8WarpKernel<768, false><<<gridWarp, 256, 0, s>>>(d_x_outer, nullptr,   B.pre_scale, B.pre_bias, d_qbuf, d_row_scale, M, Mp_pad, B.pre_act);
        launchInt8Gemm<768, 384, false>(tv.i8PreVar, M, d_qbuf, d_row_scale, B.w_pre_i8, B.s_pre_i8, d_x_inner, s);
      }

      // 2b. 3 Inner Transformer Layers (M=384, H=12, D=32, FFN=1152)
      bool skipPostBn = false;
      const size_t nInner = B.inner.size();
      for (size_t i = 0; i < nInner; i++) {
        const DeviceInnerLayer& L = B.inner[i];

        if (!skipNextNorm1) {
          rmsnorm8BitWarpKernel<384><<<gridWarp, 256, 0, s>>>(d_x_inner, L.norm1_gamma, d_qbuf, d_row_scale, M, Mp_pad, L.norm1_eps);
        }
        skipNextNorm1 = false;

        launchInt8Gemm<384, 1152, false>(tv.i8QkvVar, M, d_qbuf, d_row_scale, L.w_qkv, L.s_qkv, d_scratch, s);

        bool skipNorm2 = false;
        launchAttention(tv.outMode == 1 ? tv.attnFp16Var : tv.attnVar, curB, L, tv.outMode == 1, s);
        if (L.staticOut) {
          launchInt8Gemm<384, 384, true>(tv.i8OutTokVar, M, d_qbuf, nullptr, L.w_out, L.s_out, d_x_inner, s);
        } else if (L.fp8Out) {
          launchInt8Gemm<384, 384, true, true>(tv.i8OutTokVar, M, d_qbuf, nullptr, L.w_out, L.s_out, d_x_inner, s);
        } else if (tv.outMode == 1) {
          half* qbufH = reinterpret_cast<half*>(d_qbuf);
          fp16ToInt8RowQuantKernel<384><<<gridWarp, 256, 0, s>>>(qbufH, scrI8, d_row_scale, M, Mp_pad);
          launchInt8Gemm<384, 384, true>(tv.i8OutTokVar, M, scrI8, d_row_scale, L.w_out, L.s_out, d_x_inner, s);
        } else {
          if (tv.useFusedOutRms) {
            launchGrpResRms<384, 32>(tv.i8OutRmsVar, M, d_qbuf, d_grp_scale, L.w_out, L.s_out, d_x_inner, L.norm2_gamma, d_qbuf, d_row_scale, L.norm2_eps, s);
            skipNorm2 = true;
          } else {
            launchOutGrp32(tv.i8OutGrpVar, M, d_qbuf, d_grp_scale, L.w_out, L.s_out, d_x_inner, s);
          }
        }

        if (L.fp8Ug) {
          rmsnorm8BitWarpKernel<384, true><<<gridWarp, 256, 0, s>>>(d_x_inner, nullptr, d_qbuf, nullptr, M, Mp_pad, L.norm2_eps);
        } else if (!skipNorm2) {
          rmsnorm8BitWarpKernel<384><<<gridWarp, 256, 0, s>>>(d_x_inner, L.norm2_gamma, d_qbuf, d_row_scale, M, Mp_pad, L.norm2_eps);
        }

        const bool hasNextInner = (i + 1 < nInner);
        if (tv.ffnMode == 5) {
          launchDualFfnOut<3>(L.fp8Ug ? tv.fp8UgVar : tv.fp8DualVar, M, Mp, d_qbuf, d_row_scale,
                              L.w_ug, L.s_ug, scrI8, nullptr, s, L.fp8Ug);
          launchInt8Gemm<1152, 384, true, true>(tv.fp8DownVar, M, scrI8, nullptr, L.w_down, L.s_down, d_x_inner, s);
        } else if (tv.ffnMode == 4) {
#if CUDART_VERSION >= 12080
          uint8_t* scrU8 = reinterpret_cast<uint8_t*>(d_scratch);
          launchDualFfnOut<2>(tv.i8DualMx8Var, M, Mp, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrU8, d_mx_scale, s);
          if (tv.useCustomMx8Dn) {
            launchCustomMx8Dn(M, scrU8, d_mx_scale, L.w_down_mx8, L.s_down_mx8, d_x_inner, s);
          } else {
            bp.planDnMx8.run(lt, ws, wsSize, scrU8, d_mx_scale, L.w_down_mx8, L.s_down_mx8, d_x_inner, s);
          }
#endif
        } else if (tv.ffnMode == 2) {
          launchDualFfnGrp128(tv.i8DualGrp128Var, M, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrI8, d_grp_scale, s);
          if (hasNextInner && tv.useFusedDn128Rms) {
            const DeviceInnerLayer& Ln = B.inner[i + 1];
            launchGrpResRms<1152, 128>(tv.i8Dn128RmsVar, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, Ln.norm1_gamma, d_qbuf, d_row_scale, Ln.norm1_eps, s);
            skipNextNorm1 = true;
          } else if (!hasNextInner && !fp16Outer && tv.useFusedDn128PostBn) {
            if (hasMask) launchDnPostBn<128, true >(tv.i8Dn128PostBnVar, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, d_mask_u8, B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, s);
            else         launchDnPostBn<128, false>(tv.i8Dn128PostBnVar, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, nullptr,   B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, s);
            skipPostBn = true;
          } else {
            launchDnGrp128(tv.i8DnGrp128Var, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, s);
          }
        } else {
          launchDualFfnGrp64(tv.i8DualGrp64Var, M, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrI8, d_grp_scale, s);
          if (hasNextInner && tv.useFusedDn64Rms) {
            const DeviceInnerLayer& Ln = B.inner[i + 1];
            launchGrpResRms<1152, 64>(tv.i8Dn64RmsVar, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, Ln.norm1_gamma, d_qbuf, d_row_scale, Ln.norm1_eps, s);
            skipNextNorm1 = true;
          } else if (!hasNextInner && !fp16Outer && tv.useFusedDn64PostBn) {
            if (hasMask) launchDnPostBn<64, true >(tv.i8Dn64PostBnVar, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, d_mask_u8, B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, s);
            else         launchDnPostBn<64, false>(tv.i8Dn64PostBnVar, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, nullptr,   B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, s);
            skipPostBn = true;
          } else {
            launchDnGrp64(tv.i8DnGrp64Var, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, s);
          }
        }
      }

      // 2c. postBN + SiLU + postConv (384 -> 768) + outer residual -> d_x_outer
      if (fp16Outer) {
        if (hasMask) scaleBiasActFp16WarpKernel<384, true ><<<gridWarp, 256, 0, s>>>(d_x_inner, d_mask_u8, B.post_scale, B.post_bias, d_scratch, M, Mp, B.post_act);
        else         scaleBiasActFp16WarpKernel<384, false><<<gridWarp, 256, 0, s>>>(d_x_inner, nullptr,   B.post_scale, B.post_bias, d_scratch, M, Mp, B.post_act);
        bp.planPostFp16.run(lt, ws, wsSize, d_scratch, B.w_post_h, d_x_outer, s);
      } else {
        if (!skipPostBn) {
          if (hasMask) scaleBiasActInt8WarpKernel<384, true ><<<gridWarp, 256, 0, s>>>(d_x_inner, d_mask_u8, B.post_scale, B.post_bias, d_qbuf, d_row_scale, M, Mp_pad, B.post_act);
          else         scaleBiasActInt8WarpKernel<384, false><<<gridWarp, 256, 0, s>>>(d_x_inner, nullptr,   B.post_scale, B.post_bias, d_qbuf, d_row_scale, M, Mp_pad, B.post_act);
        }
        launchInt8Gemm<384, 768, true>(tv.i8PostVar, M, d_qbuf, d_row_scale, B.w_post_i8, B.s_post_i8, d_x_outer, s);
      }
    }
  }

  // ---- Two-Stage Bias-Free Autotuner (called under plans->mutex!) ----
  void seedSyntheticWorkspace(int actualB) {
    const int M = actualB * S;
    const int Mp_pad = (((M + 127) / 128) * 128) + 128;
    seedPseudoRandomKernel<<<512, 256, 0, stream>>>(
      d_x_outer,   (size_t)Mp_pad * OUTER_C,
      d_x_inner,   (size_t)Mp_pad * INNER_C,
      d_scratch,   (size_t)Mp_pad * FFN_DIM,
      d_qbuf,      (size_t)Mp_pad * FFN_DIM,
      d_row_scale, (size_t)Mp_pad,
      d_grp_scale, (size_t)18 * maxMp_alloc,
      d_mx_scale,  mxScaleBytes
    );
    FC_CHECK_CUDA(cudaMemsetAsync(d_mask_u8,   1,    (size_t)Mp_pad, stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_mask_bits, 0xFF, (size_t)actualB * 12 * sizeof(uint32_t), stream));
    std::vector<float> hSum((size_t)actualB, 361.0f);
    FC_CHECK_CUDA(cudaMemcpyAsync(d_mask_sum, hSum.data(), (size_t)actualB * sizeof(float), cudaMemcpyHostToDevice, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  void clearWorkspaceAfterTune() {
    FC_CHECK_CUDA(cudaMemsetAsync(d_x_outer,   0, (size_t)maxMp_alloc * OUTER_C * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_x_inner,   0, (size_t)maxMp_alloc * INNER_C * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_scratch,   0, (size_t)maxMp_alloc * FFN_DIM * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_qbuf,      0, (size_t)maxMp_alloc * FFN_DIM, stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_row_scale, 0, (size_t)maxMp_alloc * sizeof(float), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_grp_scale, 0, (size_t)18 * maxMp_alloc * sizeof(float), stream));
    if (d_mx_scale != nullptr && mxScaleBytes > 0) {
      FC_CHECK_CUDA(cudaMemsetAsync(d_mx_scale, 0, mxScaleBytes, stream));
    }
    FC_CHECK_CUDA(cudaMemsetAsync(d_mask_u8,   0, (size_t)maxMp_alloc, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  template<typename Fn>
  float timeGraphInnerLayers(Fn&& fn, cudaEvent_t e0, cudaEvent_t e1, int reps = 3) {
    const int nL = std::min((int)weights->allInner.size(), 9);
    for (int l = 0; l < std::min(nL, 3); l++) fn(*weights->allInner[(size_t)l]);
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t inst = nullptr;
    if (!disk.useCudaGraphs)
      return timeDirect(stream, e0, e1, reps, [&]() {
        for (int l = 0; l < nL; l++) fn(*weights->allInner[(size_t)l]);
      });
    FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < nL; l++) fn(*weights->allInner[(size_t)l]);
    FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
    FC_CHECK_CUDA(fcGraphInstantiate(&inst, g));
    FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    FC_CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int r = 0; r < reps; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaEventRecord(e1, stream));
    FC_CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    FC_CHECK_CUDA(cudaGraphExecDestroy(inst));
    FC_CHECK_CUDA(cudaGraphDestroy(g));
    return ms;
  }

  template<typename Fn>
  float timeGraphOuterBlocks(Fn&& fn, cudaEvent_t e0, cudaEvent_t e1, int reps = 3) {
    const int nB = std::min((int)weights->blocks.size(), 8);
    for (int b = 0; b < std::min(nB, 3); b++) fn(weights->blocks[(size_t)b]);
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t inst = nullptr;
    if (!disk.useCudaGraphs)
      return timeDirect(stream, e0, e1, reps, [&]() {
        for (int b = 0; b < nB; b++) fn(weights->blocks[(size_t)b]);
      });
    FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int b = 0; b < nB; b++) fn(weights->blocks[(size_t)b]);
    FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
    FC_CHECK_CUDA(fcGraphInstantiate(&inst, g));
    FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    FC_CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int r = 0; r < reps; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaEventRecord(e1, stream));
    FC_CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    FC_CHECK_CUDA(cudaGraphExecDestroy(inst));
    FC_CHECK_CUDA(cudaGraphDestroy(g));
    return ms;
  }

  float timePipelineBlocks(int curB, const BatchPlanEntry& bp, const TunedVariantSet& tv, int nBlocks, cudaEvent_t e0, cudaEvent_t e1, int reps = 4) {
    const int nb = std::min(nBlocks, (int)weights->blocks.size());
    cudaGraph_t g = nullptr;
    cudaGraphExec_t inst = nullptr;
    enqueueOuterBlocks(curB, bp, tv, 1, stream);
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!disk.useCudaGraphs)
      return timeDirect(stream, e0, e1, reps, [&]() {
        enqueueOuterBlocks(curB, bp, tv, nb, stream);
      });
    FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    enqueueOuterBlocks(curB, bp, tv, nb, stream);
    FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
    FC_CHECK_CUDA(fcGraphInstantiate(&inst, g));
    FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    FC_CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int r = 0; r < reps; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaEventRecord(e1, stream));
    FC_CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    FC_CHECK_CUDA(cudaGraphExecDestroy(inst));
    FC_CHECK_CUDA(cudaGraphDestroy(g));
    return ms;
  }

  static std::vector<int> pickTopK(const std::vector<std::pair<float, int>>& scored, int k) {
    auto v = scored;
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<int> out;
    for (int i = 0; i < (int)v.size() && i < k; i++) out.push_back(v[(size_t)i].second);
    return out;
  }

  // Preserve the uploaded precision layout. Select only tile/fusion variants
  // that the corresponding SM86, SM89 and SM120 tuners can use.
  TunedVariantSet presetForBatch(int batch) const {
    TunedVariantSet tv;
    tv.valid = true;
    const bool single = batch == 1;
    if (useStaticOut) {
      // B11, RTX 3080, two streams. Variant zero of DualGrp128 has
      // different gate rounding, so keep the same warp family as AUTO.
      tv.attnVar = single ? 8 : batch <= 16 ? 10 : 1;
      tv.i8PreVar = single ? 8 : batch <= 4 ? 5 : batch <= 16 ? 2 : 6;
      tv.i8PostVar = single ? 8 : batch <= 8 ? 9 : batch <= 16 ? 11 : 1;
      tv.i8QkvVar = single ? 6 : batch <= 4 ? 1 : batch <= 8 ? 10 : 2;
      tv.i8OutTokVar = single ? 8 : batch <= 4 ? 5 : batch <= 16 ? 1 : 2;
      tv.i8DualGrp128Var = 4;
      tv.i8DnGrp128Var = batch <= 8 ? 2 : 0;
      tv.useFusedDn128Rms = false;
    }
    else if (useMixedFp8) {
      const bool ada = smVersion == 89;
      tv.outMode = 1;
      tv.useFusedOutRms = false;
      tv.ffnMode = 5;
      tv.attnFp16Var = single ? (ada ? 10 : 8) : (ada ? 1 : 10);
      tv.i8PreVar = single ? (ada ? 7 : 8) : (ada ? 2 : 1);
      tv.i8PostVar = single && !ada ? 8 : 11;
      tv.i8QkvVar = single ? (ada ? 5 : 8) : (ada ? 10 : 1);
      tv.i8OutTokVar = single ? (ada ? 5 : 8) : 11;
      tv.fp8DualVar = single ? (ada ? 4 : 6) : (ada ? 3 : 4);
      tv.fp8UgVar = ada ? 2 : 0;
      tv.fp8DownVar = single ? (ada ? 5 : 8) : (ada ? 10 : 11);
    }
    else {
      if (const char* out = std::getenv("KATAGO_FASTCUDA_OUT_MODE"))
        tv.outMode = std::atoi(out) == 1 ? 1 : 0;
      if (const char* group = std::getenv("KATAGO_FASTCUDA_FFN_GRP")) {
        if (std::atoi(group) == 64) tv.ffnMode = 1;
        if (std::atoi(group) == 8 && enableMxfp8) tv.ffnMode = 4;
      }
    }
    return tv;
  }

  TunedVariantSet autotuneForBatchLocked(int actualB, const BatchPlanEntry& bp) {
    const int bucketB = bucketBatchSize(actualB);
    auto cacheKey = std::make_tuple(gpuIdx, bucketB, (int)hasMask, (int)mode, policy, multiStream);
    if (auto it = plans->variants.find(cacheKey); it != plans->variants.end()) {
      return it->second;
    }

    const std::string tag = "tiles-" + std::to_string(bucketB);
    const auto values = disk.read(tag, {
      2,19,19,12,2,3,12,12,8,12,2,3,6,7,3,12,6,5,7,2,7,9,2,3,2,3,2,3,2,3
    });
    if (!values.empty()) {
      TunedVariantSet tv;
      tv.outMode = values[0];
      tv.attnVar = values[1];
      tv.attnFp16Var = values[2];
      tv.i8PreVar = values[3];
      tv.useFusedPreRms = values[4];
      tv.i8PreRmsVar = values[5];
      tv.i8PostVar = values[6];
      tv.i8QkvVar = values[7];
      tv.i8OutGrpVar = values[8];
      tv.i8OutTokVar = values[9];
      tv.useFusedOutRms = values[10];
      tv.i8OutRmsVar = values[11];
      tv.ffnMode = values[12];
      tv.fp8DualVar = values[13];
      tv.fp8UgVar = values[14];
      tv.fp8DownVar = values[15];
      tv.i8DualGrp64Var = values[16];
      tv.i8DualGrp128Var = values[17];
      tv.i8DualMx8Var = values[18];
      tv.useCustomMx8Dn = values[19];
      tv.i8DnGrp64Var = values[20];
      tv.i8DnGrp128Var = values[21];
      tv.useFusedDn64Rms = values[22];
      tv.i8Dn64RmsVar = values[23];
      tv.useFusedDn128Rms = values[24];
      tv.i8Dn128RmsVar = values[25];
      tv.useFusedDn64PostBn = values[26];
      tv.i8Dn64PostBnVar = values[27];
      tv.useFusedDn128PostBn = values[28];
      tv.i8Dn128PostBnVar = values[29];
      // Tile indices must agree with the weight layout and available instructions.
      const bool mixed = tv.ffnMode == 5 && tv.outMode == 1 && !tv.useFusedOutRms;
      const bool int8 = tv.ffnMode == 1 || tv.ffnMode == 2 || (tv.ffnMode == 4 && enableMxfp8);
      if ((useMixedFp8 ? mixed : int8) &&
          (!useStaticOut || (tv.outMode == 0 && tv.ffnMode == 2 && tv.i8DualGrp128Var > 0))) {
        tv.valid = true;
        plans->variants[cacheKey] = tv;
        return tv;
      }
    }

    const int M = actualB * S;
    const int Mp = ((M + 127) / 128) * 128;
    int8_t* scrI8 = reinterpret_cast<int8_t*>(d_scratch);
    TunedVariantSet tv;

    // Warmup and all whole-pipeline trials must use the uploaded layout.
    if (useMixedFp8) {
      tv.outMode = 1;
      tv.useFusedOutRms = false;
      tv.ffnMode = 5;
    }

    // 0. Seed incompressible non-zero pseudo-random tensors & scales
    seedSyntheticWorkspace(actualB);

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));

    // Clock stabilization warmup (~100-180ms) so v=0 never gets unfair cold-boost clock!
    {
      float warmMs = 0.0f;
      int warmIters = 0;
      while (warmMs < 120.0f && warmIters < 8) {
        warmMs += timePipelineBlocks(actualB, bp, tv, 4, e0, e1, 2);
        warmIters++;
      }
      seedSyntheticWorkspace(actualB);
    }

    // ---- STAGE 1: Coarse Per-Kernel Sweep (collect Top-K candidates!) ----
    auto sweepInt8Gemm = [&](int N_DIM, bool isOuter, auto&& launchFn) -> std::vector<int> {
      const bool div96  = (N_DIM % 96)  == 0;
      const bool div128 = (N_DIM % 128) == 0;
      std::vector<std::pair<float, int>> sc;
      for (int v = 0; v < 12; v++) {
        if ((v == 0 || v == 1 || v == 2 || v == 3 || v == 7 || v == 9 || v == 10 || v == 11) && !div128) continue;
        if ((v == 4 || v == 5) && !div96) continue;
        float ms = isOuter
          ? timeGraphOuterBlocks([&](const DeviceOuterBlock& B) { launchFn(v, M, &B, nullptr); }, e0, e1)
          : timeGraphInnerLayers([&](const DeviceInnerLayer& L) { launchFn(v, M, nullptr, &L); }, e0, e1);
        sc.push_back({ms, v});
      }
      return pickTopK(sc, 3);
    };

    // 1. Match the projection formats used by each actual inner layer.
    // Keep a single softmax reduction schedule across batch buckets in
    // the default profiles. The two-query kernels (15 and 17) also tile
    // 64 keys but can round differently from the single-query family.
    // Explicit legacy modes retain their original search space.
    std::vector<int> topAttn, topAttnFp16;
    {
      std::vector<std::pair<float, int>> sc;
      std::vector<int> candidates = {0, 1, 2, 3, 8, 10, 13};
      if (!useMixedFp8) {
        if (!useStaticOut) {
          candidates.clear();
          for (int v = 0; v < 19; v++) candidates.push_back(v);
        }
        for (int v : candidates) {
          float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
            launchAttention(v, actualB, L, false, stream);
          }, e0, e1);
          sc.push_back({ms, v});
        }
        topAttn = pickTopK(sc, 3);
        tv.attnVar = topAttn[0];
        if (!useStaticOut) {
          candidates = pickTopK(sc, 5);
          for (int v : {0, 1, 2, 5, 10, 11, 12, 13, 14, 15, 16, 17, 18}) {
            if (std::find(candidates.begin(), candidates.end(), v) == candidates.end()) candidates.push_back(v);
          }
        }
      }
      sc.clear();
      for (int v : candidates) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchAttention(v, actualB, L, true, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topAttnFp16 = pickTopK(sc, 3);
      tv.attnFp16Var = topAttnFp16[0];
    }

    // 2. Outer Pre/Post + Fused PreRms
    std::vector<int> topPre, topPost;
    if (!fp16Outer) {
      topPre = sweepInt8Gemm(384, true, [&](int v, int m, const DeviceOuterBlock* B, const DeviceInnerLayer*) {
        launchInt8Gemm<768, 384, false>(v, m, d_qbuf, d_row_scale, B->w_pre_i8, B->s_pre_i8, d_x_inner, stream);
      });
      tv.i8PreVar = topPre[0];
      topPost = sweepInt8Gemm(768, true, [&](int v, int m, const DeviceOuterBlock* B, const DeviceInnerLayer*) {
        launchInt8Gemm<384, 768, true>(v, m, d_qbuf, d_row_scale, B->w_post_i8, B->s_post_i8, d_x_outer, stream);
      });
      tv.i8PostVar = topPost[0];
      std::vector<std::pair<float, int>> scPr;
      for (int v = 0; v < 3; v++) {
        float ms = timeGraphOuterBlocks([&](const DeviceOuterBlock& B) {
          launchPreRms(v, M, scrI8, d_row_scale, B.w_pre_i8, B.s_pre_i8, d_x_inner, B.inner[0].norm1_gamma, d_qbuf, d_row_scale, B.inner[0].norm1_eps, stream);
        }, e0, e1);
        scPr.push_back({ms, v});
      }
      tv.i8PreRmsVar = pickTopK(scPr, 1)[0];
    }

    // 3. Inner QKV Top-3
    std::vector<int> topQkv = sweepInt8Gemm(1152, false, [&](int v, int m, const DeviceOuterBlock*, const DeviceInnerLayer* L) {
      launchInt8Gemm<384, 1152, false>(v, m, d_qbuf, d_row_scale, L->w_qkv, L->s_qkv, d_scratch, stream);
    });
    tv.i8QkvVar = topQkv[0];

    // 4. Inner OutProj: Grp32 Top-2, Fused OutRms Top-2, AND Pure Per-Token INT8 Top-2
    std::vector<int> topOutSep, topOutRms, topOutTok;
    if (!useMixedFp8) {
      std::vector<std::pair<float, int>> sc;
      for (int v = 0; v < 8; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchOutGrp32(v, M, d_qbuf, d_grp_scale, L.w_out, L.s_out, d_x_inner, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topOutSep = pickTopK(sc, 2);
      tv.i8OutGrpVar = topOutSep[0];

      sc.clear();
      for (int v = 0; v < 3; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchGrpResRms<384, 32>(v, M, d_qbuf, d_grp_scale, L.w_out, L.s_out, d_x_inner, L.norm2_gamma, d_qbuf, d_row_scale, L.norm2_eps, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topOutRms = pickTopK(sc, 2);
      tv.i8OutRmsVar = topOutRms[0];
    }
    {
      topOutTok = sweepInt8Gemm(384, false, [&](int v, int m, const DeviceOuterBlock*, const DeviceInnerLayer* L) {
        if (L->staticOut)
          launchInt8Gemm<384, 384, true>(v, m, d_qbuf, nullptr, L->w_out, L->s_out, d_x_inner, stream);
        else if (L->fp8Out)
          launchInt8Gemm<384, 384, true, true>(v, m, d_qbuf, nullptr, L->w_out, L->s_out, d_x_inner, stream);
        else
          launchInt8Gemm<384, 384, true>(v, m, scrI8, d_row_scale, L->w_out, L->s_out, d_x_inner, stream);
      });
      tv.i8OutTokVar = topOutTok[0];
    }

    // 5. Inner FFN: Grp64, Grp128 (incl. 0-spill BK=128!), AND (SM 12.0) Native HW MXFP8!
    std::vector<int> topDual64, topDn64, topDual128, topDn128, topDualMx8;
    const bool hasMx8Plan = enableMxfp8
#if CUDART_VERSION >= 12080
      && bp.planDnMx8.initialized
#else
      && false
#endif
      ;
    std::vector<int> topDualFp8, topUgFp8, topDownFp8;
    if (useMixedFp8) {
      // Tune the two input types separately. The same output representation
      // feeds Down in both cases. Never benchmark with a mismatched layout.
      auto tuneDual = [&](bool fp8Input) {
        std::vector<std::pair<float, int>> scores;
        const int variants = fp8Input ? 3 : 7;
        for (int v = 0; v < variants; v++) {
          float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
            if (L.fp8Ug == fp8Input)
              launchDualFfnOut<3>(v, M, Mp, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrI8, nullptr, stream, fp8Input);
          }, e0, e1);
          scores.push_back({ms, v});
        }
        return pickTopK(scores, 2);
      };
      if (!useFastFp8) {
        topDualFp8 = tuneDual(false);
        tv.fp8DualVar = topDualFp8[0];
      }
      if (useFastFp8 || smVersion == 89) {
        topUgFp8 = tuneDual(true);
        tv.fp8UgVar = topUgFp8[0];
      }
      topDownFp8 = sweepInt8Gemm(384, false, [&](int v, int m, const DeviceOuterBlock*, const DeviceInnerLayer* L) {
        launchInt8Gemm<1152, 384, true, true>(v, m, scrI8, nullptr, L->w_down, L->s_down, d_x_inner, stream);
      });
      tv.fp8DownVar = topDownFp8[0];
    } else {
      std::vector<std::pair<float, int>> sc;
      for (int v = 0; v < 6; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchDualFfnGrp64(v, M, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrI8, d_grp_scale, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topDual64 = pickTopK(sc, 2);
      tv.i8DualGrp64Var = topDual64[0];

      sc.clear();
      for (int v = 0; v < 7; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchDnGrp64(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topDn64 = pickTopK(sc, 2);
      tv.i8DnGrp64Var = topDn64[0];

      sc.clear();
      for (int v = 0; v < 3; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchGrpResRms<1152, 64>(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, L.norm1_gamma, d_qbuf, d_row_scale, L.norm1_eps, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      tv.i8Dn64RmsVar = pickTopK(sc, 1)[0];

      sc.clear();
      // Variant 0 folds the token scale into Gate before rounding the
      // intermediate to half. The warp variants apply it after quantizing.
      // Keep the same rounding order across all automatic SM86 batch sizes.
      for (int v = useStaticOut ? 1 : 0; v < 5; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchDualFfnGrp128(v, M, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrI8, d_grp_scale, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topDual128 = pickTopK(sc, 2);
      tv.i8DualGrp128Var = topDual128[0];

      sc.clear();
      for (int v = 0; v < 9; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchDnGrp128(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      topDn128 = pickTopK(sc, 3);
      tv.i8DnGrp128Var = topDn128[0];

      sc.clear();
      for (int v = 0; v < 3; v++) {
        float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
          launchGrpResRms<1152, 128>(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, L.norm1_gamma, d_qbuf, d_row_scale, L.norm1_eps, stream);
        }, e0, e1);
        sc.push_back({ms, v});
      }
      tv.i8Dn128RmsVar = pickTopK(sc, 1)[0];

      // SM 12.0 DualFFN -> Direct MXFP8 (7 variants)
      if (hasMx8Plan) {
        sc.clear();
        uint8_t* scrU8 = reinterpret_cast<uint8_t*>(d_scratch);
        for (int v = 0; v < 7; v++) {
          float ms = timeGraphInnerLayers([&](const DeviceInnerLayer& L) {
            launchDualFfnOut<2>(v, M, Mp, d_qbuf, d_row_scale, L.w_ug, L.s_ug, scrU8, d_mx_scale, stream);
          }, e0, e1);
          sc.push_back({ms, v});
        }
        topDualMx8 = pickTopK(sc, 3);
        tv.i8DualMx8Var = topDualMx8[0];
      }

      if (!fp16Outer) {
        sc.clear();
        for (int v = 0; v < 3; v++) {
          float ms = timeGraphOuterBlocks([&](const DeviceOuterBlock& B) {
            const DeviceInnerLayer& L = B.inner.back();
            if (hasMask) launchDnPostBn<64, true >(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, d_mask_u8, B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, stream);
            else         launchDnPostBn<64, false>(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, nullptr,   B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, stream);
          }, e0, e1);
          sc.push_back({ms, v});
        }
        tv.i8Dn64PostBnVar = pickTopK(sc, 1)[0];

        sc.clear();
        for (int v = 0; v < 3; v++) {
          float ms = timeGraphOuterBlocks([&](const DeviceOuterBlock& B) {
            const DeviceInnerLayer& L = B.inner.back();
            if (hasMask) launchDnPostBn<128, true >(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, d_mask_u8, B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, stream);
            else         launchDnPostBn<128, false>(v, M, scrI8, d_grp_scale, L.w_down, L.s_down, d_x_inner, nullptr,   B.post_scale, B.post_bias, d_qbuf, d_row_scale, B.post_act, stream);
          }, e0, e1);
          sc.push_back({ms, v});
        }
        tv.i8Dn128PostBnVar = pickTopK(sc, 1)[0];
      }
    }

    // ---- STAGE 2: Real 4-Block Full-Pipeline CUDA Graph A-B-B-A Playoffs! ----
    // Defeats ALL L2 cache illusions & clock drift!
    seedSyntheticWorkspace(actualB);
    auto abbaBeats = [&](const TunedVariantSet& base, const TunedVariantSet& chal) -> bool {
      float tA1 = timePipelineBlocks(actualB, bp, base, 4, e0, e1, 3);
      float tB1 = timePipelineBlocks(actualB, bp, chal, 4, e0, e1, 3);
      float tB2 = timePipelineBlocks(actualB, bp, chal, 4, e0, e1, 3);
      float tA2 = timePipelineBlocks(actualB, bp, base, 4, e0, e1, 3);
      return (tB1 + tB2) < (tA1 + tA2);
    };

    // 2.1 Attention Grp32 Top-3 full-pipeline playoff
    for (size_t i = 1; i < topAttn.size(); i++) {
      TunedVariantSet chal = tv;
      chal.attnVar = topAttn[i];
      if (abbaBeats(tv, chal)) tv = chal;
    }

    // 2.2 QKV Top-2 full-pipeline playoff
    if (topQkv.size() >= 2) {
      TunedVariantSet chal = tv;
      chal.i8QkvVar = topQkv[1];
      if (abbaBeats(tv, chal)) tv = chal;
    }

    // 2.3 OutProj Full-Pipeline Playoff: Grp32 (sep vs fused RMS) vs Per-Token INT8 (Attn->FP16 + RowQuant + PerTok GEMM)
    {
      int forceOut = -1;
      if (const char* envO = std::getenv("KATAGO_FASTCUDA_OUT_MODE")) forceOut = std::atoi(envO);

      if (useMixedFp8) forceOut = 1;
      // The batch tuner may choose a tile or fuse an epilogue, but switching
      // activation groups as the queue fills changes the quantized model.
      if (useStaticOut) forceOut = 0;
      TunedVariantSet grpBest = tv;
      grpBest.outMode = 0;
      if (forceOut != 1) {
        TunedVariantSet sep = grpBest; sep.useFusedOutRms = false; sep.i8OutGrpVar = topOutSep[0];
        if (topOutSep.size() >= 2) {
          TunedVariantSet sep2 = sep; sep2.i8OutGrpVar = topOutSep[1];
          if (abbaBeats(sep, sep2)) sep = sep2;
        }
        TunedVariantSet fus = grpBest; fus.useFusedOutRms = true; fus.i8OutRmsVar = topOutRms[0];
        if (topOutRms.size() >= 2) {
          TunedVariantSet fus2 = fus; fus2.i8OutRmsVar = topOutRms[1];
          if (abbaBeats(fus, fus2)) fus = fus2;
        }
        grpBest = abbaBeats(sep, fus) ? fus : sep;
      }

      TunedVariantSet tokBest = tv;
      tokBest.outMode = 1;
      tokBest.useFusedOutRms = false;
      tokBest.attnFp16Var = topAttnFp16[0];
      tokBest.i8OutTokVar = topOutTok[0];
      if (forceOut != 0) {
        for (size_t i = 1; i < topAttnFp16.size(); i++) {
          TunedVariantSet c = tokBest; c.attnFp16Var = topAttnFp16[i];
          if (abbaBeats(tokBest, c)) tokBest = c;
        }
        if (topOutTok.size() >= 2) {
          TunedVariantSet c = tokBest; c.i8OutTokVar = topOutTok[1];
          if (abbaBeats(tokBest, c)) tokBest = c;
        }
      }

      if (useStaticOut && topOutTok.size() >= 2) {
        TunedVariantSet alt = grpBest;
        alt.i8OutTokVar = topOutTok[1];
        if (abbaBeats(grpBest, alt)) grpBest = alt;
      }
      if (forceOut == 0)      tv = grpBest;
      else if (forceOut == 1) tv = tokBest;
      else                    tv = abbaBeats(grpBest, tokBest) ? tokBest : grpBest;
    }

    // 2.4 FFN Chain Full-Pipeline Playoff (Grp64 vs Grp128 vs FP16+PerTok INT8 vs SM120 HW MXFP8!)
    if (useMixedFp8) {
      for (size_t i = 1; i < topDualFp8.size(); i++) {
        TunedVariantSet c = tv;
        c.fp8DualVar = topDualFp8[i];
        if (abbaBeats(tv, c)) tv = c;
      }
      for (size_t i = 1; i < topUgFp8.size(); i++) {
        TunedVariantSet c = tv;
        c.fp8UgVar = topUgFp8[i];
        if (abbaBeats(tv, c)) tv = c;
      }
      for (size_t i = 1; i < topDownFp8.size(); i++) {
        TunedVariantSet c = tv;
        c.fp8DownVar = topDownFp8[i];
        if (abbaBeats(tv, c)) tv = c;
      }
    } else {
      int forceFfn = -1;
      if (const char* envF = std::getenv("KATAGO_FASTCUDA_FFN_GRP")) forceFfn = std::atoi(envF);

      if (useStaticOut) forceFfn = 128;
      TunedVariantSet bestFfn = tv;
      bool haveBest = false;
      auto considerFfn = [&](const TunedVariantSet& cand) {
        if (!haveBest) { bestFfn = cand; haveBest = true; }
        else if (abbaBeats(bestFfn, cand)) { bestFfn = cand; }
      };

      if (forceFfn == -1 || forceFfn == 64) {
        TunedVariantSet g64 = tv;
        g64.ffnMode = 1;
        g64.useFusedDn64Rms = false;
        if (topDual64.size() >= 2) {
          TunedVariantSet c = g64; c.i8DualGrp64Var = topDual64[1];
          if (abbaBeats(g64, c)) g64 = c;
        }
        if (topDn64.size() >= 2) {
          TunedVariantSet c = g64; c.i8DnGrp64Var = topDn64[1];
          if (abbaBeats(g64, c)) g64 = c;
        }
        TunedVariantSet g64Fus = g64; g64Fus.useFusedDn64Rms = true;
        if (abbaBeats(g64, g64Fus)) g64 = g64Fus;
        considerFfn(g64);
      }

      if (forceFfn == -1 || forceFfn == 128) {
        TunedVariantSet g128 = tv;
        g128.ffnMode = 2;
        g128.useFusedDn128Rms = false;
        if (topDual128.size() >= 2) {
          TunedVariantSet c = g128; c.i8DualGrp128Var = topDual128[1];
          if (abbaBeats(g128, c)) g128 = c;
        }
        for (size_t i = 1; i < topDn128.size(); i++) {
          TunedVariantSet c = g128; c.i8DnGrp128Var = topDn128[i];
          if (abbaBeats(g128, c)) g128 = c;
        }
        TunedVariantSet g128Fus = g128; g128Fus.useFusedDn128Rms = true;
        if (abbaBeats(g128, g128Fus)) g128 = g128Fus;
        considerFfn(g128);
      }

      if (hasMx8Plan && (forceFfn == -1 || forceFfn == 8)) {
        TunedVariantSet fMx8 = tv;
        fMx8.ffnMode = 4;
        fMx8.useCustomMx8Dn = false;
        fMx8.i8DualMx8Var = topDualMx8[0];
        for (size_t i = 1; i < topDualMx8.size(); i++) {
          TunedVariantSet c = fMx8; c.i8DualMx8Var = topDualMx8[i];
          if (abbaBeats(fMx8, c)) fMx8 = c;
        }
        // Test our custom bit-exact SM120 BK=128 MXFP8 kernel (faster at B<=16!) vs cuBLASLt!
        {
          TunedVariantSet c = fMx8; c.useCustomMx8Dn = true;
          if (abbaBeats(fMx8, c)) fMx8 = c;
        }
        considerFfn(fMx8);
      }

      if (haveBest) tv = bestFfn;
    }

    // 2.5 Outer Fusions (PreRms & PostBn) + Pre/Post Top-2
    if (!fp16Outer) {
      if (topPre.size() >= 2) {
        TunedVariantSet c = tv; c.useFusedPreRms = false; c.i8PreVar = topPre[1];
        if (abbaBeats(tv, c)) tv = c;
      }
      {
        TunedVariantSet c = tv; c.useFusedPreRms = true;
        if (abbaBeats(tv, c)) tv = c;
      }
      if (topPost.size() >= 2) {
        TunedVariantSet c = tv; c.i8PostVar = topPost[1];
        if (abbaBeats(tv, c)) tv = c;
      }
      if (tv.ffnMode == 1 || tv.ffnMode == 2) {
        TunedVariantSet c = tv;
        if (tv.ffnMode == 2) c.useFusedDn128PostBn = true;
        else                 c.useFusedDn64PostBn  = true;
        if (abbaBeats(tv, c)) tv = c;
      }
    }

    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
    clearWorkspaceAfterTune();

    tv.valid = true;
    disk.save(tag, {
      tv.outMode, tv.attnVar, tv.attnFp16Var, tv.i8PreVar,
      tv.useFusedPreRms, tv.i8PreRmsVar, tv.i8PostVar, tv.i8QkvVar,
      tv.i8OutGrpVar, tv.i8OutTokVar, tv.useFusedOutRms, tv.i8OutRmsVar,
      tv.ffnMode, tv.fp8DualVar, tv.fp8UgVar, tv.fp8DownVar,
      tv.i8DualGrp64Var, tv.i8DualGrp128Var, tv.i8DualMx8Var, tv.useCustomMx8Dn,
      tv.i8DnGrp64Var, tv.i8DnGrp128Var, tv.useFusedDn64Rms, tv.i8Dn64RmsVar,
      tv.useFusedDn128Rms, tv.i8Dn128RmsVar, tv.useFusedDn64PostBn, tv.i8Dn64PostBnVar,
      tv.useFusedDn128PostBn, tv.i8Dn128PostBnVar
    });
    plans->variants[cacheKey] = tv;
    if (const char* envV = std::getenv("KATAGO_FASTCUDA_VERBOSE")) {
      if (envV[0] == '1') {
        std::fprintf(stderr,
          "[FC_GO_TUNE] gpu=%d SM%d L2=%dMB B=%d(bkt=%d) mask=%d streams=%d fp16O=%d outM=%d(aG=%d,aF=%d,oG=%d,oT=%d,fO=%d:%d) pre=%d(f=%d:%d) post=%d qkv=%d ffnM=%d(du64=%d,dn64=%d | du128=%d,dn128=%d | duMx8=%d,custDn=%d | duFp8=%d,ugFp8=%d,dnFp8=%d)\n",
          gpuIdx, smVersion, l2CacheBytes / (1024 * 1024), actualB, bucketB, (int)hasMask,
          std::max(initConcurrentStreams, plans->activeHandles[gpuIdx]), (int)fp16Outer,
          tv.outMode, tv.attnVar, tv.attnFp16Var, tv.i8OutGrpVar, tv.i8OutTokVar, (int)tv.useFusedOutRms, tv.i8OutRmsVar,
          tv.i8PreVar, (int)tv.useFusedPreRms, tv.i8PreRmsVar, tv.i8PostVar, tv.i8QkvVar,
          tv.ffnMode,
          tv.i8DualGrp64Var, tv.i8DnGrp64Var,
          tv.i8DualGrp128Var, tv.i8DnGrp128Var,
          tv.i8DualMx8Var, (int)tv.useCustomMx8Dn,
          tv.fp8DualVar, tv.fp8UgVar, tv.fp8DownVar);
      }
    }
    return tv;
  }

  void ensureSingleChunkPlanLocked(int curB) {
    BatchPlanEntry& bp = batchPlans[(size_t)curB];
    if (bp.chunkPlanReady) return;

    const int M = curB * S;
    const int Mp = ((M + 127) / 128) * 128;

    bp.planStem.initLocked(gpuIdx, lt, ws, wsSize, Mp, OUTER_C, 224, 0.0f, d_scratch, weights->d_w_stem, d_x_outer, CUBLAS_COMPUTE_32F, policy, disk);
    bp.planHead.initLocked(gpuIdx, lt, ws, wsSize, Mp, 384, OUTER_C, 0.0f, d_scratch, weights->d_w_pgv, d_x_inner, CUBLAS_COMPUTE_32F, policy, disk);
    if (fp16Outer) {
      bp.planPreFp16.initLocked (gpuIdx, lt, ws, wsSize, Mp, INNER_C, OUTER_C, 0.0f, d_scratch, weights->blocks[0].w_pre_h,  d_x_inner, CUBLAS_COMPUTE_16F, policy, disk);
      bp.planPostFp16.initLocked(gpuIdx, lt, ws, wsSize, Mp, OUTER_C, INNER_C, 1.0f, d_scratch, weights->blocks[0].w_post_h, d_x_outer, CUBLAS_COMPUTE_16F, policy, disk);
    }
#if CUDART_VERSION >= 12080
    if (enableMxfp8 && !weights->allInner.empty() && weights->allInner[0]->w_down_mx8 != nullptr) {
      // Seed valid finite FP8 E4M3 data & UE8M0 scales before cuBLASLt MXFP8 heuristic timing!
      seedSyntheticWorkspace(curB);
      bp.planDnMx8.initLocked(
        gpuIdx, lt, ws, wsSize, Mp, INNER_C, FFN_DIM, 1.0f,
        d_qbuf, weights->allInner[0]->w_down_mx8,
        d_mx_scale, weights->allInner[0]->s_down_mx8, d_x_inner, policy, disk);
    }
#endif
    bp.tv = policy != TuneMode::Preset ? autotuneForBatchLocked(curB, bp) : presetForBatch(curB);
    bp.chunkPlanReady = true;
  }

  void ensureBatchPlansLocked(int actualB) {
    BatchPlanEntry& bp = batchPlans[(size_t)actualB];
    if (bp.chunkB > 0) return;

    const int liveStreams = std::max(initConcurrentStreams, plans->activeHandles[gpuIdx]);
    multiStream = (liveStreams >= 2);

    // Determine L2-resident micro-batch chunkB (portable across ALL GPUs via prop.l2CacheSize!)
    int chosenChunkB = actualB;
    const char* envChunk = std::getenv("KATAGO_FASTCUDA_CHUNKB");
    if (envChunk != nullptr && envChunk[0] != '\0') {
      int req = std::atoi(envChunk);
      if (req > 0 && req < actualB) chosenChunkB = req;
    } else if ((multiStream || policy != TuneMode::Preset) && actualB >= 32 && l2CacheBytes >= 16 * 1024 * 1024) {
      // Multi-stream chunk sizes use a static L2 rule, not a timing sweep.
      auto ck = std::make_tuple(gpuIdx, actualB, (int)hasMask, ((int)mode << 4) | std::min(liveStreams, 8), policy);
      if (auto it = plans->chunks.find(ck); it != plans->chunks.end()) {
        chosenChunkB = it->second;
      } else if (liveStreams >= 2) {
        // Multi-stream: each concurrent stream shares L2 -> cap chunkB so liveStreams * workingSet fits in L2!
        // Inner active working set ~= 1.53 MB/sample + 4 MB shared weights.
        // 96 MB L2 @ 2s -> effL2MB = 46 >= 40 -> capB = 32; 36 MB L2 @ 2s -> effL2MB = 16 -> capB = 16.
        const int effL2MB = std::max(1, (l2CacheBytes / (1024 * 1024) - 4) / liveStreams);
        int capB = 16;
        if      (effL2MB >= 40) capB = 32;
        else if (effL2MB >= 24) capB = 16;
        else                    capB = 16;
        if (actualB > capB && (actualB % capB) == 0) chosenChunkB = capB;
        plans->chunks[ck] = chosenChunkB;
      } else {
        // Single-stream: directly A-B-B-A benchmark monolithic vs L2-friendly chunk candidates!
        std::vector<int> cands = {actualB};
        if (actualB > 64 && (actualB % 64) == 0) cands.push_back(64);
        if (actualB > 32 && (actualB % 32) == 0) cands.push_back(32);
        if (actualB > 16 && (actualB % 16) == 0 && l2CacheBytes <= 64 * 1024 * 1024) cands.push_back(16);
        const std::string tag = "chunk-" + std::to_string(actualB);
        const auto saved = disk.read(tag, {(int)cands.size()});
        if (!saved.empty()) {
          chosenChunkB = cands[saved[0]];
        } else if (cands.size() > 1) {
          for (int cb : cands) ensureSingleChunkPlanLocked(cb);
          seedSyntheticWorkspace(actualB);
          cudaEvent_t e0 = nullptr, e1 = nullptr;
          FC_CHECK_CUDA(cudaEventCreate(&e0));
          FC_CHECK_CUDA(cudaEventCreate(&e1));
          auto timeChunked = [&](int cb) {
            cudaGraph_t g = nullptr; cudaGraphExec_t inst = nullptr;
            auto runAll = [&]() {
              for (int bOff = 0; bOff < actualB; bOff += cb) {
                int curB = std::min(cb, actualB - bOff);
                enqueueForwardChunk(bOff, curB, batchPlans[(size_t)curB], stream);
              }
            };
            runAll(); FC_CHECK_CUDA(cudaStreamSynchronize(stream));
            if (!disk.useCudaGraphs) return timeDirect(stream, e0, e1, 3, runAll);
            FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            runAll();
            FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
            FC_CHECK_CUDA(fcGraphInstantiate(&inst, g));
            FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
            FC_CHECK_CUDA(cudaStreamSynchronize(stream));
            FC_CHECK_CUDA(cudaEventRecord(e0, stream));
            for (int r = 0; r < 3; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
            FC_CHECK_CUDA(cudaEventRecord(e1, stream));
            FC_CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            FC_CHECK_CUDA(cudaGraphExecDestroy(inst)); FC_CHECK_CUDA(cudaGraphDestroy(g));
            return ms;
          };
          int bestCb = cands[0];
          for (size_t i = 1; i < cands.size(); i++) {
            float tA1 = timeChunked(bestCb), tB1 = timeChunked(cands[i]);
            float tB2 = timeChunked(cands[i]), tA2 = timeChunked(bestCb);
            if ((tB1 + tB2) < (tA1 + tA2) * 0.992f) bestCb = cands[i];
          }
          chosenChunkB = bestCb;
          disk.save(tag, {(int)(std::find(cands.begin(), cands.end(), bestCb) - cands.begin())});
          FC_CHECK_CUDA(cudaEventDestroy(e0));
          FC_CHECK_CUDA(cudaEventDestroy(e1));
          clearWorkspaceAfterTune();
        }
        plans->chunks[ck] = chosenChunkB;
      }
      if (const char* envV = std::getenv("KATAGO_FASTCUDA_VERBOSE")) {
        if (envV[0] == '1') {
          std::fprintf(stderr, "[FC_GO_CHUNK] gpu=%d B=%d streams=%d L2=%dMB -> chunkB=%d\n",
                       gpuIdx, actualB, liveStreams, l2CacheBytes / (1024 * 1024), chosenChunkB);
        }
      }
    }

    ensureSingleChunkPlanLocked(chosenChunkB);
    const int rem = actualB % chosenChunkB;
    if (rem > 0) ensureSingleChunkPlanLocked(rem);
    bp.chunkB = chosenChunkB;
  }

  void enqueueForwardChunk(int bOff, int curB, const BatchPlanEntry& bp, cudaStream_t s) const {
    const int M = curB * S;
    const int Mp = ((M + 127) / 128) * 128;
    const int Mp_pad = Mp + 128;
    const dim3 gridWarp((Mp_pad + 7) / 8);

    const float* inSp = d_in_spatial + (size_t)bOff * 22 * S;
    const float* inGl = d_in_global  + (size_t)bOff * 19;
    float* outPol = d_out_policy    + (size_t)bOff * FastCudaFullEngine::POLICY_ELTS_PER_SAMPLE;
    float* outVal = d_out_value     + (size_t)bOff * 3;
    float* outSv  = d_out_scoreVal  + (size_t)bOff * 6;
    float* outOwn = d_out_ownership + (size_t)bOff * S;

    // 0. Extract mask if HAS_MASK
    if (hasMask) {
      if (inputsUseNHWC) extractMask19Kernel<true ><<<curB, 256, 0, s>>>(inSp, d_mask_u8, d_mask_bits, d_mask_sum, curB);
      else               extractMask19Kernel<false><<<curB, 256, 0, s>>>(inSp, d_mask_u8, d_mask_bits, d_mask_sum, curB);
    }

    // 1. Stem: [M, 224] FP16 -> d_x_outer [Mp, 768] FP16
    if (inputsUseNHWC) {
      if (hasMask) {
        if      (curB >= 48) stemPack19SmemKernel<1, true ><<<dim3(curB + 1, 1), 256, 0, s>>>(inSp, inGl, d_mask_u8, d_scratch, curB, Mp);
        else if (curB >= 24) stemPack19SmemKernel<2, true ><<<dim3(curB + 1, 2), 256, 0, s>>>(inSp, inGl, d_mask_u8, d_scratch, curB, Mp);
        else if (curB >= 12) stemPack19SmemKernel<6, true ><<<dim3(curB + 1, 6), 256, 0, s>>>(inSp, inGl, d_mask_u8, d_scratch, curB, Mp);
        else                 stemPack19Kernel<true,  true ><<<Mp, 128, 0, s>>>(inSp, inGl, d_mask_u8, d_scratch, curB, Mp);
      } else {
        if      (curB >= 48) stemPack19SmemKernel<1, false><<<dim3(curB + 1, 1), 256, 0, s>>>(inSp, inGl, nullptr, d_scratch, curB, Mp);
        else if (curB >= 24) stemPack19SmemKernel<2, false><<<dim3(curB + 1, 2), 256, 0, s>>>(inSp, inGl, nullptr, d_scratch, curB, Mp);
        else if (curB >= 12) stemPack19SmemKernel<6, false><<<dim3(curB + 1, 6), 256, 0, s>>>(inSp, inGl, nullptr, d_scratch, curB, Mp);
        else                 stemPack19Kernel<true,  false><<<Mp, 128, 0, s>>>(inSp, inGl, nullptr,   d_scratch, curB, Mp);
      }
    } else {
      if (hasMask) stemPack19Kernel<false, true ><<<Mp, 128, 0, s>>>(inSp, inGl, d_mask_u8, d_scratch, curB, Mp);
      else         stemPack19Kernel<false, false><<<Mp, 128, 0, s>>>(inSp, inGl, nullptr,   d_scratch, curB, Mp);
    }
    bp.planStem.run(lt, ws, wsSize, d_scratch, weights->d_w_stem, d_x_outer, s);

    // 2. All 11 Outer NBT3 Blocks (33 inner Transformer layers)
    enqueueOuterBlocks(curB, bp, bp.tv, (int)weights->blocks.size(), s);

    // 3. TrunkTip BN+SiLU -> Combined PGV (768 -> 384) -> Fused Go v17 Policy+Value Head
    if (hasMask) scaleBiasActFp16WarpKernel<768, true ><<<gridWarp, 256, 0, s>>>(d_x_outer, d_mask_u8, weights->d_tip_scale, weights->d_tip_bias, d_scratch, M, Mp, weights->tipAct);
    else         scaleBiasActFp16WarpKernel<768, false><<<gridWarp, 256, 0, s>>>(d_x_outer, nullptr,   weights->d_tip_scale, weights->d_tip_bias, d_scratch, M, Mp, weights->tipAct);
    bp.planHead.run(lt, ws, wsSize, d_scratch, weights->d_w_pgv, d_x_inner, s);

    if (hasMask) {
      fusedGoV17PolicyValueHeadKernel<true><<<dim3(curB, 2), 512, 0, s>>>(
        d_x_inner, d_mask_u8, d_mask_sum,
        weights->d_g1_scale, weights->d_g1_bias, weights->d_w_gpool_to_bias,
        weights->d_p1_scale, weights->d_p1_bias, weights->d_w_p2,
        weights->d_w_pass1, weights->d_b_pass1, weights->d_w_pass2,
        weights->d_v1_scale, weights->d_v1_bias, weights->d_w_own,
        weights->d_w_v2, weights->d_b_v2, weights->d_w_v3, weights->d_b_v3,
        weights->d_w_sv3, weights->d_b_sv3,
        outPol, outVal, outSv, outOwn,
        weights->g1Act, weights->p1Act, weights->passAct, weights->v1Act, weights->v2Act);
    } else {
      fusedGoV17PolicyValueHeadKernel<false><<<dim3(curB, 2), 512, 0, s>>>(
        d_x_inner, nullptr, nullptr,
        weights->d_g1_scale, weights->d_g1_bias, weights->d_w_gpool_to_bias,
        weights->d_p1_scale, weights->d_p1_bias, weights->d_w_p2,
        weights->d_w_pass1, weights->d_b_pass1, weights->d_w_pass2,
        weights->d_v1_scale, weights->d_v1_bias, weights->d_w_own,
        weights->d_w_v2, weights->d_b_v2, weights->d_w_v3, weights->d_b_v3,
        weights->d_w_sv3, weights->d_b_sv3,
        outPol, outVal, outSv, outOwn,
        weights->g1Act, weights->p1Act, weights->passAct, weights->v1Act, weights->v2Act);
    }
  }

  void enqueueForward(int actualB, const BatchPlanEntry& bp, cudaStream_t s) const {
    const int cb = (bp.chunkB > 0 && bp.chunkB < actualB) ? bp.chunkB : actualB;
    for (int bOff = 0; bOff < actualB; bOff += cb) {
      const int curB = std::min(cb, actualB - bOff);
      enqueueForwardChunk(bOff, curB, batchPlans[(size_t)curB], s);
    }
  }

  void init(
    int gpu, int maxB, bool nhwcIn, bool maskFlag, FastCudaMode reqMode,
    const HostModelData& model, int concurrentStreams, const TuneSettings& tune
  ) {
    gpuIdx = gpu;
    maxBatchSize = maxB;
    inputsUseNHWC = nhwcIn;
    hasMask = maskFlag;
    policy = tune.mode;
    initConcurrentStreams = std::max(1, concurrentStreams);
    multiStream = (initConcurrentStreams >= 2);

    mode = (reqMode == FastCudaMode::AUTO) ? FastCudaMode::INT8_ALL : reqMode;
    fp16Outer = (mode == FastCudaMode::INT8_FP16_OUTER);

    FC_CHECK_CUDA(cudaSetDevice(gpuIdx));
    cudaDeviceProp prop{};
    FC_CHECK_CUDA(cudaGetDeviceProperties(&prop, gpuIdx));
    smVersion = prop.major * 10 + prop.minor;
    l2CacheBytes = prop.l2CacheSize;
    if (smVersion < 80) {
      throw std::runtime_error(
        "FastCUDA Go backend requires Ampere/Ada/Blackwell GPU (SM >= 8.0), got SM " +
        std::to_string(prop.major) + "." + std::to_string(prop.minor));
    }
    // Explicit legacy modes and tuning overrides require the original
    // INT8 layouts. Never select kernels by device name, batch or L2 size.
    const bool allowOptimized =
      !std::getenv("KATAGO_FASTCUDA_FFN_GRP") && !std::getenv("KATAGO_FASTCUDA_OUT_MODE");
    useFastFp8 = reqMode == FastCudaMode::FAST_FP8;
    useStaticOut = allowOptimized && smVersion == 86 &&
      (reqMode == FastCudaMode::AUTO || reqMode == FastCudaMode::STATIC_INT8);
#if CUDART_VERSION >= 12080
    if (allowOptimized && (smVersion == 89 || smVersion == 120) &&
        (reqMode == FastCudaMode::AUTO || reqMode == FastCudaMode::MIXED_FP8 || useFastFp8)) {
      int compiled = 0;
      FC_CHECK_CUDA(cudaMemcpyFromSymbol(&compiled, compiledWithE4M3, sizeof(compiled)));
      useMixedFp8 = compiled != 0;
    }
    enableMxfp8 = (smVersion >= 120 && !useMixedFp8);
#else
    enableMxfp8 = false;
#endif
    if (useFastFp8 && !useMixedFp8)
      throw std::runtime_error("FastCUDA fp8fast requires native SM89/SM120 E4M3 kernels without FFN_GRP/OUT_MODE overrides");
    if (useMixedFp8) mode = useFastFp8 ? FastCudaMode::FAST_FP8 : FastCudaMode::MIXED_FP8;
    else if (useStaticOut) mode = FastCudaMode::STATIC_INT8;
    else if (!fp16Outer) mode = FastCudaMode::INT8_ALL;
    disk = TimingCache(tune, gpuIdx, "b11", {
      (int)mode, (int)hasMask, (int)inputsUseNHWC, (int)enableMxfp8, initConcurrentStreams
    });
    plans = &disk.group<GoPlans>();
    wsSize = enableMxfp8 ? (16 * 1024 * 1024) : (8 * 1024 * 1024);

    {
      std::lock_guard<std::mutex> lock(plans->mutex);
      plans->activeHandles[gpuIdx] += 1;
      registeredHandle = true;
    }

    maxM = maxBatchSize * S;
    maxMp = ((maxM + 127) / 128) * 128;
    maxMp_alloc = maxMp + 128;

    FC_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    FC_CHECK_LT(cublasLtCreate(&lt));
    FC_CHECK_CUDA(cudaMalloc(&ws, wsSize));
    owned.push_back(ws);

    // Prepare static kernel attributes once
    if (hasMask) {
      if (useStaticOut || (useMixedFp8 && smVersion == 89)) prepareAttn19Attrs<true, 4>();
      prepareAttn19Attrs<true, 2>();
      prepareAttn19Attrs<true, 1>();
    } else {
      if (useStaticOut || (useMixedFp8 && smVersion == 89)) prepareAttn19Attrs<false, 4>();
      prepareAttn19Attrs<false, 2>();
      prepareAttn19Attrs<false, 1>();
    }
    if (useMixedFp8) {
      if (hasMask) prepareAttn19Attrs<true, 3>();
      else         prepareAttn19Attrs<false, 3>();
      prepareInt8GemmAttrs<384, 384, true, true>();
      prepareInt8GemmAttrs<1152, 384, true, true>();
      prepareDualFfnOutAttrs<3>();
    }
    prepareInt8GemmAttrs<384, 1152, false>();
    prepareInt8GemmAttrs<384,  384, true >();
    if (!fp16Outer) {
      prepareInt8GemmAttrs<768, 384, false>();
      prepareInt8GemmAttrs<384, 768, true>();
      preparePreRmsAttrs();
      if (hasMask) {
        prepareDnPostBnAttrs<64, true>();
        prepareDnPostBnAttrs<128, true>();
      } else {
        prepareDnPostBnAttrs<64, false>();
        prepareDnPostBnAttrs<128, false>();
      }
    }
    prepareOutGrp32Attrs();
    prepareGrpResRmsAttrs<384, 32>();
    prepareDualFfnGrp64Attrs();
    prepareDnGrp64Attrs();
    prepareDnGrp128Attrs();
    prepareGrpResRmsAttrs<1152, 64>();
    prepareGrpResRmsAttrs<1152, 128>();
#if CUDART_VERSION >= 12080
    if (enableMxfp8) {
      prepareDualFfnOutAttrs<2>();
      prepareCustomMx8DnAttrs();
    }
#endif

    // Acquire or upload shared device weights (shared across all streams on same GPU)
    weights = getOrCreateSharedWeights(gpuIdx, smVersion, mode, enableMxfp8, model, stream);

    // Allocate per-handle I/O and activation workspace
    auto allocOwned = [&](auto*& ptr, size_t bytes) {
      FC_CHECK_CUDA(cudaMalloc(&ptr, bytes));
      owned.push_back(ptr);
    };
    allocOwned(d_in_spatial, (size_t)maxBatchSize * 22 * S * sizeof(float));
    allocOwned(d_in_global,  (size_t)maxBatchSize * 19 * sizeof(float));
    allocOwned(d_mask_u8,    (size_t)maxMp_alloc);
    allocOwned(d_mask_bits,  (size_t)maxBatchSize * 12 * sizeof(uint32_t));
    allocOwned(d_mask_sum,   (size_t)maxBatchSize * sizeof(float));
    FC_CHECK_CUDA(cudaMemsetAsync(d_mask_u8, 0, (size_t)maxMp_alloc, stream));

    const size_t polElts = (size_t)maxBatchSize * FastCudaFullEngine::POLICY_ELTS_PER_SAMPLE;
    const size_t valElts = (size_t)maxBatchSize * 3;
    const size_t svElts  = (size_t)maxBatchSize * 6;
    const size_t ownElts = (size_t)maxBatchSize * S;
    outBlobBytes = (polElts + valElts + svElts + ownElts) * sizeof(float);
    allocOwned(d_out_blob, outBlobBytes);
    d_out_policy    = d_out_blob;
    d_out_value     = d_out_policy + polElts;
    d_out_scoreVal  = d_out_value + valElts;
    d_out_ownership = d_out_scoreVal + svElts;

    allocOwned(d_x_outer,   (size_t)maxMp_alloc * OUTER_C * sizeof(half));
    allocOwned(d_x_inner,   (size_t)maxMp_alloc * INNER_C * sizeof(half));
    allocOwned(d_scratch,   (size_t)maxMp_alloc * FFN_DIM * sizeof(half));
    allocOwned(d_qbuf,      (size_t)maxMp_alloc * FFN_DIM);
    allocOwned(d_row_scale, (size_t)maxMp_alloc * sizeof(float));
    allocOwned(d_grp_scale, (size_t)18 * maxMp_alloc * sizeof(float));
    if (enableMxfp8) {
      mxScaleBytes = (size_t)(maxMp_alloc / 128) * (FFN_DIM / 128) * 512;
      allocOwned(d_mx_scale, mxScaleBytes);
      FC_CHECK_CUDA(cudaMemsetAsync(d_mx_scale, 0, mxScaleBytes, stream));
    }

    FC_CHECK_CUDA(cudaMemsetAsync(d_x_outer,   0, (size_t)maxMp_alloc * OUTER_C * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_x_inner,   0, (size_t)maxMp_alloc * INNER_C * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_scratch,   0, (size_t)maxMp_alloc * FFN_DIM * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_qbuf,      0, (size_t)maxMp_alloc * FFN_DIM, stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_row_scale, 0, (size_t)maxMp_alloc * sizeof(float), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_grp_scale, 0, (size_t)18 * maxMp_alloc * sizeof(float), stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));

    batchPlans.resize((size_t)(maxBatchSize + 1));
    if (policy != TuneMode::Preset) {
      // A chunk-size comparison can run a complete forward pass before
      // the first input upload. Provide a valid empty board for it.
      FC_CHECK_CUDA(cudaMemsetAsync(d_in_spatial, 0, (size_t)maxBatchSize * 22 * S * sizeof(float), stream));
      FC_CHECK_CUDA(cudaMemsetAsync(d_in_global, 0, (size_t)maxBatchSize * 19 * sizeof(float), stream));
      FC_CHECK_CUDA(cudaStreamSynchronize(stream));
      // A single worker owns the entire sweep for this device type. Visit
      // large shapes first so the top of each bucket represents that bucket,
      // independent of the first search. Other cards install their local
      // Lt plans from the shared choices. Graph capture remains per worker.
      std::lock_guard<std::mutex> lock(plans->mutex);
      for (int b = maxBatchSize; b >= 1; --b)
        ensureBatchPlansLocked(b);
      FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    }
  }

  void launchForwardAsync(int actualB, bool isWarmup) {
    BatchPlanEntry& bp = batchPlans[(size_t)actualB];
    if (bp.graphExec != nullptr && !isWarmup) {
      FC_CHECK_CUDA(cudaGraphLaunch(bp.graphExec, stream));
      return;
    }

    FC_CHECK_CUDA(cudaSetDevice(gpuIdx));
    if (bp.chunkB == 0) {
      // Only mode 1 defers static selection until a batch is first used.
      std::lock_guard<std::mutex> lock(plans->mutex);
      ensureBatchPlansLocked(actualB);
    }
    // After planning, the graph, stream and scratch buffers are worker-local.

    if (isWarmup || !disk.useCudaGraphs) {
      enqueueForward(actualB, bp, stream);
      return;
    }
    if (bp.graphExec == nullptr) {
      // Warmup once uncaptured, then capture exact batchSize CUDA Graph
      enqueueForward(actualB, bp, stream);
      FC_CHECK_CUDA(cudaStreamSynchronize(stream));
      FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      enqueueForward(actualB, bp, stream);
      FC_CHECK_CUDA(cudaStreamEndCapture(stream, &bp.graph));
      FC_CHECK_CUDA(fcGraphInstantiate(&bp.graphExec, bp.graph));
    }
    FC_CHECK_CUDA(cudaGraphLaunch(bp.graphExec, stream));
  }

  void destroy() noexcept {
    if (registeredHandle) {
      std::lock_guard<std::mutex> lock(plans->mutex);
      auto it = plans->activeHandles.find(gpuIdx);
      if (it != plans->activeHandles.end() && it->second > 0) it->second -= 1;
      registeredHandle = false;
    }
    (void)cudaSetDevice(gpuIdx);
    for (auto& bp : batchPlans) bp.destroy();
    batchPlans.clear();
    weights.reset();
    for (void* p : owned) if (p) (void)cudaFree(p);
    owned.clear();
    if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
    if (lt)     { (void)cublasLtDestroy(lt);       lt = nullptr; }
  }

  ~FastCudaFullEngineImpl() { destroy(); }
};

// ============================================================================
// Public FastCudaFullEngine Wrapper
// ============================================================================

FastCudaFullEngine::FastCudaFullEngine() : impl(new FastCudaFullEngineImpl()) {}
FastCudaFullEngine::~FastCudaFullEngine() { delete impl; impl = nullptr; }

void FastCudaFullEngine::init(
  int gpuIdx, int maxBatchSize, bool inputsUseNHWC, bool hasMask,
  FastCudaMode mode, const HostModelData& model, int concurrentStreams, const TuneSettings& tune
) {
  impl->init(gpuIdx, maxBatchSize, inputsUseNHWC, hasMask, mode, model, concurrentStreams, tune);
}

void FastCudaFullEngine::uploadGlobalAsync(int actualBatchSize, const float* hostGlobal) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global, hostGlobal,
    (size_t)actualBatchSize * 19 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::uploadSpatialSliceAsync(int bOff, int bCount, const float* hostSpatialSlice) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial + (size_t)bOff * 22 * 361, hostSpatialSlice,
    (size_t)bCount * 22 * 361 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::uploadInputsAsync(int actualBatchSize, const float* hostSpatial, const float* hostGlobal) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial, hostSpatial,
    (size_t)actualBatchSize * 22 * 361 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global, hostGlobal,
    (size_t)actualBatchSize * 19 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::launchForwardAsync(int actualBatchSize, bool isWarmup) {
  impl->launchForwardAsync(actualBatchSize, isWarmup);
}

void FastCudaFullEngine::downloadOutputsAsync(
  int actualBatchSize,
  float* hostPolicy, float* hostValue, float* hostScoreValue, float* hostOwnership
) {
  FC_CHECK_CUDA(cudaMemcpyAsync(hostPolicy, impl->d_out_policy, (size_t)actualBatchSize * POLICY_ELTS_PER_SAMPLE * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostValue, impl->d_out_value, (size_t)actualBatchSize * 3 * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostScoreValue, impl->d_out_scoreVal, (size_t)actualBatchSize * 6 * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostOwnership, impl->d_out_ownership, (size_t)actualBatchSize * 361 * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
}

void FastCudaFullEngine::downloadOutputsBlobAsync(float* hostOutBlob, size_t totalBytes) {
  FC_CHECK_CUDA(cudaMemcpyAsync(hostOutBlob, impl->d_out_blob, totalBytes, cudaMemcpyDeviceToHost, impl->stream));
}

void FastCudaFullEngine::synchronizeStream() {
  FC_CHECK_CUDA(cudaStreamSynchronize(impl->stream));
}

cudaStream_t FastCudaFullEngine::getStream() const { return impl->stream; }
int FastCudaFullEngine::getMaxBatchSize() const { return impl->maxBatchSize; }
size_t FastCudaFullEngine::getOutputBlobBytes() const { return impl->outBlobBytes; }
FastCudaMode FastCudaFullEngine::getMode() const { return impl->mode; }
bool FastCudaFullEngine::isMasked() const { return impl->hasMask; }
std::string FastCudaFullEngine::getConfigSummary() const { return impl->lastSummary; }

#ifdef KATAGO_FASTCUDA
#include "fastcuda_stack.inc"
#endif

} // namespace fc
