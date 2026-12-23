#if defined(USE_FASTCUDA_BACKEND) || defined(KATAGO_FASTCUDA)
#include "fastcuda_dispatch.h"
#include "fastcuda_tuning.inc"

#include "../neuralnet/nninterface.h"
#include "../neuralnet/fastcuda_engine.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/nninputs.h"

#include <cuda_runtime.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace std;

namespace {

void computeMergedBN(const BatchNormLayerDesc& bn, vector<float>& mergedScale, vector<float>& mergedBias) {
  const int C = bn.numChannels;
  mergedScale.resize((size_t)C);
  mergedBias.resize((size_t)C);
  for(int c = 0; c < C; c++) {
    const float s = bn.scale[c] / sqrtf(bn.variance[c] + bn.epsilon);
    mergedScale[c] = s;
    mergedBias[c] = bn.bias[c] - s * bn.mean[c];
  }
}

void transposeMatMulToOutIn(const MatMulLayerDesc& mm, vector<float>& dst, size_t dstRowOffset, int stride = 0) {
  const int inC = mm.inChannels;
  const int outC = mm.outChannels;
  if(!stride) stride = inC;
  testAssert(stride >= inC);
  for(int oc = 0; oc < outC; oc++) {
    for(int ic = 0; ic < inC; ic++) {
      dst[(dstRowOffset + (size_t)oc) * (size_t)stride + (size_t)ic] =
        mm.weights[(size_t)ic * (size_t)outC + (size_t)oc];
    }
  }
}

} // namespace

bool fc::matchesPair(const TransformerAttentionDesc& a, const TransformerFFNDesc& f, int C, int F) {
  const auto square = [C](const MatMulLayerDesc& m) { return m.inChannels == C && m.outChannels == C; };
  return a.numHeads*32 == C && a.numKVHeads == a.numHeads && a.qHeadDim == 32 && a.vHeadDim == 32 &&
    a.preLN.numChannels == C && f.preLN.numChannels == C &&
    square(a.qProj) && square(a.kProj) && square(a.vProj) && square(a.outProj) &&
    f.numChannels == C && f.ffnChannels == F && f.useSwiGLU &&
    f.linear1.inChannels == C && f.linear1.outChannels == F &&
    f.linearGate.inChannels == C && f.linearGate.outChannels == F &&
    f.linear2.inChannels == F && f.linear2.outChannels == C;
}

bool fc::matchesNested(const NestedBottleneckResidualBlockDesc& nb, int outer, int C, int F, int depth) {
  const auto pointwise = [](const ConvLayerDesc& conv, int inputs, int outputs) {
    return conv.convXSize == 1 && conv.convYSize == 1 && conv.dilationX == 1 && conv.dilationY == 1 &&
      conv.inChannels == inputs && conv.outChannels == outputs;
  };
  if(!pointwise(nb.preConv,outer,C) || !pointwise(nb.postConv,C,outer) ||
     nb.preBN.numChannels != outer || nb.postBN.numChannels != C ||
     depth < 1 || nb.blocks.size() != (size_t)depth*2)
    return false;
  for(size_t i = 0; i < nb.blocks.size(); i += 2) {
    const auto& a = nb.blocks[i];
    const auto& f = nb.blocks[i+1];
    if(a.first != TRANSFORMER_ATTENTION_BLOCK_KIND || f.first != TRANSFORMER_FFN_BLOCK_KIND ||
       !static_cast<const TransformerAttentionDesc*>(a.second.get())->useRope ||
       !matchesPair(*static_cast<const TransformerAttentionDesc*>(a.second.get()),
                    *static_cast<const TransformerFFNDesc*>(f.second.get()),C,F))
      return false;
  }
  return true;
}

fc::HostInnerLayerDesc fc::packPair(
  const TransformerAttentionDesc* attn, const TransformerFFNDesc* ffn, int paddedFfn
) {
  constexpr int S = 361;
  const int C = ffn->numChannels;
  const int F = paddedFfn ? paddedFfn : ffn->ffnChannels;
  testAssert(F >= ffn->ffnChannels);
  const int heads = attn->numHeads;
  fc::HostInnerLayerDesc L;
  L.norm1Gamma = attn->preLN.weight;
  L.norm1Eps   = attn->preLN.epsilon;
  L.norm2Gamma = ffn->preLN.weight;
  L.norm2Eps   = ffn->preLN.epsilon;

  L.wQkv.resize((size_t)(3 * C) * C);
  transposeMatMulToOutIn(attn->qProj, L.wQkv, 0);
  transposeMatMulToOutIn(attn->kProj, L.wQkv, C);
  transposeMatMulToOutIn(attn->vProj, L.wQkv, 2 * C);

  L.wOut.resize((size_t)C * C);
  transposeMatMulToOutIn(attn->outProj, L.wOut, 0);

  // The exporter may prune the same hidden channels from Up, Gate and
  // Down. Leave their padding zero on all three sides, including between
  // the Up and Gate rows. No runtime padding or activation copy is needed.
  L.wUg.resize((size_t)(2 * F) * C);
  transposeMatMulToOutIn(ffn->linear1, L.wUg, 0);
  transposeMatMulToOutIn(ffn->linearGate, L.wUg, F);

  L.wDown.resize((size_t)C * F);
  transposeMatMulToOutIn(ffn->linear2, L.wDown, 0, F);

  // Precompute 19x19 2D RoPE cos/sin table laid out as [H, S=361, 16, 2]
  vector<float> cosTab, sinTab;
  if(attn->useRope)
    attn->computeRopeCosSin(19, 19, S, cosTab, sinTab);
  else {
    // The same kernel handles plain attention with the identity rotation.
    cosTab.assign(S * 16,1.0f);
    sinTab.assign(S * 16,0.0f);
  }
  L.ropeCosSin19.resize((size_t)heads * S * 16 * 2);
  for(int h = 0; h < heads; h++) {
    for(int row = 0; row < S; row++) {
      for(int p = 0; p < 16; p++) {
        const size_t srcIdx = attn->useRope && attn->learnableRope
          ? (((size_t)h * 16 + (size_t)p) * (size_t)S + (size_t)row)
          : ((size_t)p * (size_t)S + (size_t)row);
        const size_t dstIdx = (((size_t)h * (size_t)S + (size_t)row) * 16 + (size_t)p) * 2;
        L.ropeCosSin19[dstIdx]     = cosTab[srcIdx];
        L.ropeCosSin19[dstIdx + 1] = sinTab[srcIdx];
      }
    }
  }
  return L;
}

fc::HostOuterBlockDesc fc::packNested(const NestedBottleneckResidualBlockDesc& nb) {
  fc::HostOuterBlockDesc dstB;
  computeMergedBN(nb.preBN, dstB.preScale, dstB.preBias);
  dstB.preAct = nb.preActivation.activation;
  dstB.wPre = nb.preConv.weights;

  computeMergedBN(nb.postBN, dstB.postScale, dstB.postBias);
  dstB.postAct = nb.postActivation.activation;
  dstB.wPost = nb.postConv.weights;
  dstB.inner.reserve(nb.blocks.size()/2);
  for(size_t i = 0; i < nb.blocks.size(); i += 2) {
    const auto* attn = static_cast<const TransformerAttentionDesc*>(nb.blocks[i].second.get());
    const auto* ffn = static_cast<const TransformerFFNDesc*>(nb.blocks[i+1].second.get());
    dstB.inner.emplace_back(packPair(attn,ffn));
  }
  return dstB;
}

namespace {

void buildHostModelData(const ModelDesc& desc, const void* identity, fc::HostModelData& out) {
  const TrunkDesc& trunk = desc.trunk;
  if(desc.modelVersion != 17)
    throw StringError("FastCUDA Go backend requires modelVersion == 17 (tf3), got " + Global::intToString(desc.modelVersion));
  if(desc.numInputChannels != 22 || desc.numInputGlobalChannels != 19 || desc.numInputMetaChannels != 0)
    throw StringError("FastCUDA Go backend requires 22 spatial, 19 global, 0 meta input channels");

  const int C = trunk.trunkNumChannels;
  if(C != 768)
    throw StringError("FastCUDA Go backend requires outer trunkNumChannels == 768 (tf3-b11c768), got " + Global::intToString(C));
  if(trunk.trunkNormKind != TRUNK_NORM_KIND_STANDARD)
    throw StringError("FastCUDA Go backend requires standard trunkTipBN");

  if(trunk.initialConv.convXSize != 3 || trunk.initialConv.convYSize != 3 ||
     trunk.initialConv.inChannels != 22 || trunk.initialConv.outChannels != 768 ||
     trunk.initialConv.dilationX != 1 || trunk.initialConv.dilationY != 1)
    throw StringError("FastCUDA Go backend requires 3x3 dilation=1 initialConv (22 -> 768)");
  if(trunk.initialMatMul.inChannels != 19 || trunk.initialMatMul.outChannels != 768)
    throw StringError("FastCUDA Go backend requires initialMatMul (19 -> 768)");
  if(trunk.blocks.empty())
    throw StringError("FastCUDA Go backend requires at least 1 nested_bottleneck_block");

  out = fc::HostModelData();
  out.modelIdentity = identity;
  out.numInputChannels = 22;
  out.numGlobalChannels = 19;
  out.outerChannels = 768;
  out.innerChannels = 384;
  out.numHeads = 12;
  out.headDim = 32;
  out.ffnChannels = 1152;

  // Pack stem: [768, 224] where [0..197] = 3x3 conv (ky, kx, ic), [198..216] = 19 global, [217..223] = 0
  out.wStem.assign((size_t)768 * 224, 0.0f);
  for(int oc = 0; oc < 768; oc++) {
    for(int ky = 0; ky < 3; ky++) {
      for(int kx = 0; kx < 3; kx++) {
        for(int ic = 0; ic < 22; ic++) {
          const int k = (ky * 3 + kx) * 22 + ic;
          out.wStem[(size_t)oc * 224 + (size_t)k] =
            trunk.initialConv.weights[(((size_t)oc * 22 + (size_t)ic) * 3 + (size_t)ky) * 3 + (size_t)kx];
        }
      }
    }
    for(int g = 0; g < 19; g++) {
      out.wStem[(size_t)oc * 224 + (size_t)(198 + g)] =
        trunk.initialMatMul.weights[(size_t)g * 768 + (size_t)oc];
    }
  }

  out.blocks.reserve(trunk.blocks.size());
  for(const auto& block : trunk.blocks) {
    if(block.first != NESTED_BOTTLENECK_BLOCK_KIND)
      throw StringError("FastCUDA requires nested bottleneck blocks");
    const auto& nb = *static_cast<const NestedBottleneckResidualBlockDesc*>(block.second.get());
    if(!fc::matchesNested(nb,768,384,1152,3))
      throw StringError("FastCUDA b11 requires three paired 384x1152 transformer layers per block");
    out.blocks.emplace_back(fc::packNested(nb));
  }

  // Trunk tip BN + activation
  computeMergedBN(trunk.trunkTipBN, out.tipScale, out.tipBias);
  out.tipAct = trunk.trunkTipActivation.activation;

  // Policy head
  const PolicyHeadDesc& ph = desc.policyHead;
  if(ph.p1Conv.convXSize != 1 || ph.p1Conv.convYSize != 1 || ph.p1Conv.outChannels != 96 ||
     ph.g1Conv.convXSize != 1 || ph.g1Conv.convYSize != 1 || ph.g1Conv.outChannels != 96 ||
     ph.p2Conv.convXSize != 1 || ph.p2Conv.convYSize != 1 || ph.p2Conv.outChannels != 2 ||
     ph.policyOutChannels != 2 ||
     ph.gpoolToPassMul.outChannels != 96 || ph.gpoolToPassMul2.outChannels != 2)
    throw StringError("FastCUDA Go backend requires tf3-b11c768 policy head (p1=96, g1=96, p2=2, pass=288->96->2)");

  out.p1Channels         = ph.p1Conv.outChannels;
  out.g1Channels         = ph.g1Conv.outChannels;
  out.policyOutChannels  = ph.policyOutChannels;
  out.passHiddenChannels = ph.gpoolToPassMul.outChannels;
  out.wP1                = ph.p1Conv.weights;
  out.wG1                = ph.g1Conv.weights;
  computeMergedBN(ph.g1BN, out.g1Scale, out.g1Bias);
  out.g1Act              = ph.g1Activation.activation;
  out.wGpoolToBias       = ph.gpoolToBiasMul.weights;
  computeMergedBN(ph.p1BN, out.p1Scale, out.p1Bias);
  out.p1Act              = ph.p1Activation.activation;
  out.wP2                = ph.p2Conv.weights; // [2, 96]
  out.wGpoolToPass1      = ph.gpoolToPassMul.weights;
  out.bGpoolToPass1      = ph.gpoolToPassBias.weights;
  out.passAct            = ph.passActivation.activation;
  out.wGpoolToPass2      = ph.gpoolToPassMul2.weights;

  // Value head
  const ValueHeadDesc& vh = desc.valueHead;
  if(vh.v1Conv.convXSize != 1 || vh.v1Conv.convYSize != 1 || vh.v1Conv.outChannels != 192 ||
     vh.vOwnershipConv.convXSize != 1 || vh.vOwnershipConv.convYSize != 1 || vh.vOwnershipConv.outChannels != 1 ||
     vh.v2Mul.outChannels != 192 || desc.numValueChannels != 3 || desc.numScoreValueChannels != 6)
    throw StringError("FastCUDA Go backend requires tf3-b11c768 value head (v1=192, v2=192, v3=3, sv3=6, own=1)");

  out.v1Channels            = vh.v1Conv.outChannels;
  out.v2Channels            = vh.v2Mul.outChannels;
  out.numValueChannels      = desc.numValueChannels;
  out.numScoreValueChannels = desc.numScoreValueChannels;
  out.wV1                   = vh.v1Conv.weights;
  computeMergedBN(vh.v1BN, out.v1Scale, out.v1Bias);
  out.v1Act                 = vh.v1Activation.activation;
  out.wOwn                  = vh.vOwnershipConv.weights;
  out.wV2                   = vh.v2Mul.weights;
  out.bV2                   = vh.v2Bias.weights;
  out.v2Act                 = vh.v2Activation.activation;
  out.wV3                   = vh.v3Mul.weights;
  out.bV3                   = vh.v3Bias.weights;
  out.wSV3                  = vh.sv3Mul.weights;
  out.bSV3                  = vh.sv3Bias.weights;
}

// Fast bit-exact sequential-write + runtime-dispatched AVX-512/AVX2 22-ch symmetry copy
struct Cell22 { float v[22]; };

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static inline void copyCell22Avx512(float* __restrict__ d, const float* __restrict__ s) {
  __m512 a = _mm512_loadu_ps(s);
  __m128 b = _mm_loadu_ps(s + 16);
  uint64_t c;
  std::memcpy(&c, s + 20, 8);
  _mm512_storeu_ps(d, a);
  _mm_storeu_ps(d + 16, b);
  std::memcpy(d + 20, &c, 8);
}

__attribute__((target("avx2")))
static inline void copyCell22Avx2(float* __restrict__ d, const float* __restrict__ s) {
  __m256 a = _mm256_loadu_ps(s);
  __m256 b = _mm256_loadu_ps(s + 8);
  __m128 c = _mm_loadu_ps(s + 16);
  uint64_t e;
  std::memcpy(&e, s + 20, 8);
  _mm256_storeu_ps(d, a);
  _mm256_storeu_ps(d + 8, b);
  _mm_storeu_ps(d + 16, c);
  std::memcpy(d + 20, &e, 8);
}

__attribute__((target("avx512f")))
static void copySpatialNHWC22Avx512(const float* __restrict__ src, float* __restrict__ dst, int N, int sym) {
  const bool tr = (sym & 0x4) != 0;
  bool fx = (sym & 0x2) != 0;
  bool fy = (sym & 0x1) != 0;
  if(tr) std::swap(fx, fy);
  const int rowF = N * 22;
  if(!tr && !fx && fy) {
    for(int dh = 0; dh < N; dh++)
      std::memcpy(dst + (size_t)dh * (size_t)rowF, src + (size_t)(N - 1 - dh) * (size_t)rowF, (size_t)rowF * sizeof(float));
    return;
  }
  if(!tr) {
    for(int dh = 0; dh < N; dh++) {
      const int sh = fy ? (N - 1 - dh) : dh;
      const float* sr = src + (size_t)sh * (size_t)rowF;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      for(int dw = 0; dw < N; dw++) copyCell22Avx512(dr + dw * 22, sr + (N - 1 - dw) * 22);
    }
  } else {
    for(int dh = 0; dh < N; dh++) {
      const int sw = fy ? (N - 1 - dh) : dh;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      if(!fx) {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((dw + 2) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx512(dr + dw * 22, src + (size_t)(dw * N + sw) * 22);
        }
      } else {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((N - 3 - dw) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx512(dr + dw * 22, src + (size_t)((N - 1 - dw) * N + sw) * 22);
        }
      }
    }
  }
}

__attribute__((target("avx2")))
static void copySpatialNHWC22Avx2(const float* __restrict__ src, float* __restrict__ dst, int N, int sym) {
  const bool tr = (sym & 0x4) != 0;
  bool fx = (sym & 0x2) != 0;
  bool fy = (sym & 0x1) != 0;
  if(tr) std::swap(fx, fy);
  const int rowF = N * 22;
  if(!tr && !fx && fy) {
    for(int dh = 0; dh < N; dh++)
      std::memcpy(dst + (size_t)dh * (size_t)rowF, src + (size_t)(N - 1 - dh) * (size_t)rowF, (size_t)rowF * sizeof(float));
    return;
  }
  if(!tr) {
    for(int dh = 0; dh < N; dh++) {
      const int sh = fy ? (N - 1 - dh) : dh;
      const float* sr = src + (size_t)sh * (size_t)rowF;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      for(int dw = 0; dw < N; dw++) copyCell22Avx2(dr + dw * 22, sr + (N - 1 - dw) * 22);
    }
  } else {
    for(int dh = 0; dh < N; dh++) {
      const int sw = fy ? (N - 1 - dh) : dh;
      float* dr = dst + (size_t)dh * (size_t)rowF;
      if(!fx) {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((dw + 2) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx2(dr + dw * 22, src + (size_t)(dw * N + sw) * 22);
        }
      } else {
        for(int dw = 0; dw < N; dw++) {
          if(dw + 2 < N) _mm_prefetch(reinterpret_cast<const char*>(src + (size_t)((N - 3 - dw) * N + sw) * 22), _MM_HINT_T0);
          copyCell22Avx2(dr + dw * 22, src + (size_t)((N - 1 - dw) * N + sw) * 22);
        }
      }
    }
  }
}
#endif

static inline void copySpatialInputFast19(
  const float* src, float* dst, int hSize, int wSize, bool useNHWC, int symmetry
) {
  if(hSize == 19 && wSize == 19) {
    if(symmetry == 0) {
      std::memcpy(dst, src, (size_t)361 * 22 * sizeof(float));
      return;
    }
    if(!useNHWC) {
      SymmetryHelpers::copyInputsWithSymmetry(src, dst, 1, 19, 19, 22, false, symmetry);
      return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const int kSimdLevel = []() {
      __builtin_cpu_init();
      if(__builtin_cpu_supports("avx512f")) return 2;
      if(__builtin_cpu_supports("avx2"))    return 1;
      return 0;
    }();
    if(kSimdLevel == 2) { copySpatialNHWC22Avx512(src, dst, 19, symmetry); return; }
    if(kSimdLevel == 1) { copySpatialNHWC22Avx2  (src, dst, 19, symmetry); return; }
#endif
    const Cell22* __restrict__ sc = reinterpret_cast<const Cell22*>(src);
    Cell22* __restrict__ dc = reinterpret_cast<Cell22*>(dst);
    const bool tr = (symmetry & 0x4) != 0;
    bool fx = (symmetry & 0x2) != 0;
    bool fy = (symmetry & 0x1) != 0;
    if(tr) std::swap(fx, fy);
    if(!tr && !fx && fy) {
      for(int dh = 0; dh < 19; dh++)
        std::memcpy(dc + (size_t)dh * 19, sc + (size_t)(18 - dh) * 19, 19 * sizeof(Cell22));
      return;
    }
    if(!tr) {
      for(int dh = 0; dh < 19; dh++) {
        const int sh = fy ? (18 - dh) : dh;
        const Cell22* sr = sc + (size_t)sh * 19;
        Cell22* dr = dc + (size_t)dh * 19;
        for(int dw = 0; dw < 19; dw++) dr[dw] = sr[18 - dw];
      }
    } else {
      for(int dh = 0; dh < 19; dh++) {
        const int sw = fy ? (18 - dh) : dh;
        Cell22* dr = dc + (size_t)dh * 19;
        if(!fx) { for(int dw = 0; dw < 19; dw++) dr[dw] = sc[(size_t)dw * 19 + (size_t)sw]; }
        else    { for(int dw = 0; dw < 19; dw++) dr[dw] = sc[(size_t)(18 - dw) * 19 + (size_t)sw]; }
      }
    }
    return;
  }

  // Sub-19x19 NN buffer: apply symmetry on native hSize x wSize, then embed into top-left of 19x19 (mask=0 outside)
  float tmp[361 * 22];
  SymmetryHelpers::copyInputsWithSymmetry(src, tmp, 1, hSize, wSize, 22, useNHWC, symmetry);
  std::memset(dst, 0, (size_t)361 * 22 * sizeof(float));
  if(useNHWC) {
    for(int y = 0; y < hSize; y++) {
      std::memcpy(dst + (size_t)(y * 19) * 22, tmp + (size_t)(y * wSize) * 22, (size_t)wSize * 22 * sizeof(float));
    }
  } else {
    const int hw = hSize * wSize;
    for(int c = 0; c < 22; c++) {
      for(int y = 0; y < hSize; y++) {
        std::memcpy(dst + (size_t)c * 361 + (size_t)y * 19, tmp + (size_t)c * hw + (size_t)y * wSize, (size_t)wSize * sizeof(float));
      }
    }
  }
}

static inline void copyPlaneOutputFast(
  const float* __restrict__ src19, float* __restrict__ dst, int hSize, int wSize, int symmetry
) {
  if(hSize == 19 && wSize == 19) {
    if(symmetry == 0) {
      std::memcpy(dst, src19, 361 * sizeof(float));
      return;
    }
    const int invSym = SymmetryHelpers::invert(symmetry);
    const bool tr = (invSym & 0x4) != 0;
    bool fx = (invSym & 0x2) != 0;
    bool fy = (invSym & 0x1) != 0;
    if(tr) std::swap(fx, fy);
    if(!tr && !fx && fy) {
      for(int dh = 0; dh < 19; dh++)
        std::memcpy(dst + (size_t)dh * 19, src19 + (size_t)(18 - dh) * 19, 19 * sizeof(float));
      return;
    }
    if(!tr) {
      for(int dh = 0; dh < 19; dh++) {
        const int sh = fy ? (18 - dh) : dh;
        const float* sr = src19 + (size_t)sh * 19;
        float* dr = dst + (size_t)dh * 19;
        for(int dw = 0; dw < 19; dw++) dr[dw] = sr[18 - dw];
      }
    } else {
      for(int dh = 0; dh < 19; dh++) {
        const int sw = fy ? (18 - dh) : dh;
        float* dr = dst + (size_t)dh * 19;
        if(!fx) { for(int dw = 0; dw < 19; dw++) dr[dw] = src19[(size_t)dw * 19 + (size_t)sw]; }
        else    { for(int dw = 0; dw < 19; dw++) dr[dw] = src19[(size_t)(18 - dw) * 19 + (size_t)sw]; }
      }
    }
    return;
  }

  float crop[361];
  for(int y = 0; y < hSize; y++)
    std::memcpy(crop + (size_t)y * wSize, src19 + (size_t)y * 19, (size_t)wSize * sizeof(float));
  SymmetryHelpers::copyOutputsWithSymmetry(crop, dst, 1, hSize, wSize, symmetry);
}

} // namespace

//------------------------------------------------------------------------------

#ifdef KATAGO_FASTCUDA
namespace fc::b11 {
#else
struct LoadedModel {
  ModelDesc modelDesc;
  string modelFile;
  fc::HostModelData hostData;

  LoadedModel(const string& fileName, const string& expectedSha256)
    : modelFile(fileName) {
    ModelDesc::loadFromFileMaybeGZipped(fileName, modelDesc, expectedSha256);
    buildHostModelData(modelDesc, static_cast<const void*>(this), hostData);
  }

  LoadedModel() = delete;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
};

#endif

struct ComputeContext {
#ifdef KATAGO_FASTCUDA
  fc::HostModelData hostData;
#endif
  int nnXLen;
  int nnYLen;
  fc::FastCudaMode mode;
  fc::TuneSettings tuning;
  map<int, int> streamsPerGpu;

  ComputeContext(const vector<int>& gpuIdxs, int xLen, int yLen, Logger* logger, ConfigParser& cfg, const string& home)
    : nnXLen(xLen), nnYLen(yLen), mode(fc::FastCudaMode::AUTO) {
    if(nnXLen <= 0 || nnYLen <= 0 || nnXLen > 19 || nnYLen > 19)
      throw StringError("FastCUDA Go backend requires nnXLen <= 19 and nnYLen <= 19");

    tuning = fc::tuneSettings(fc::readTuneMode(cfg),home);
    std::set<int> distinctGpus;
    for(int g : gpuIdxs) {
      const int idx = (g < 0) ? 0 : g;
      streamsPerGpu[idx] += 1;
      distinctGpus.insert(idx);
    }
    if(cfg.contains("numNNServerThreadsPerModel")) {
      const int totalThreads = cfg.getInt("numNNServerThreadsPerModel", 1, 1024);
      const int nDev = std::max(1, (int)distinctGpus.size());
      const int perGpu = std::max(1, (totalThreads + nDev - 1) / nDev);
      for(int idx : distinctGpus) {
        if(streamsPerGpu[idx] < perGpu)
          streamsPerGpu[idx] = perGpu;
      }
    }

    const char* envMode = std::getenv("KATAGO_FASTCUDA_MODE");
    if(envMode != nullptr && envMode[0] != '\0') {
      bool ok = false;
      mode = fc::parseModeString(string(envMode), ok);
      if(!ok)
        throw StringError(string("FastCUDA Go backend: invalid KATAGO_FASTCUDA_MODE=") + envMode);
    }

    if(logger != nullptr) {
      logger->write(
        "FastCUDA Go backend context created: nnBuf=" + Global::intToString(nnXLen) + "x" + Global::intToString(nnYLen) +
        " mode=" + string(fc::modeToString(mode))
      );
    }
  }
};

struct ComputeHandle {
  const ComputeContext* context;
  int maxBatchSize;
  int nnXLen;
  int nnYLen;
  bool requireExactNNLen;
  bool inputsUseNHWC;
  int gpuIdx;
  mutable bool isWarmup;

  unique_ptr<fc::FastCudaFullEngine> engine;

  ComputeHandle(
    const ComputeContext* ctx,
    const fc::HostModelData& host,
    Logger* logger,
    int maxBatchSz,
    bool exactLen,
    bool nhwcIn,
    int gpuIdxForThisThread
  ) :
    context(ctx),
    maxBatchSize(maxBatchSz),
    nnXLen(ctx->nnXLen),
    nnYLen(ctx->nnYLen),
    requireExactNNLen(exactLen),
    inputsUseNHWC(nhwcIn),
    gpuIdx(gpuIdxForThisThread < 0 ? 0 : gpuIdxForThisThread),
    isWarmup(false)
  {
    if(maxBatchSize <= 0)
      throw StringError("FastCUDA Go backend requires positive maxBatchSize");

    // If NN buffer is smaller than 19x19, we embed into 19x19 with mask enabled
    bool hasMask = !requireExactNNLen || (nnXLen != 19) || (nnYLen != 19);
    const char* envMask = std::getenv("KATAGO_FASTCUDA_FORCE_MASK");
    if(envMask != nullptr && std::strcmp(envMask, "1") == 0)
      hasMask = true;

    int concurrentStreams = 1;
    auto it = ctx->streamsPerGpu.find(gpuIdx);
    if(it != ctx->streamsPerGpu.end() && it->second > 1)
      concurrentStreams = it->second;

    engine = make_unique<fc::FastCudaFullEngine>();
    engine->init(
      gpuIdx,
      maxBatchSize,
      inputsUseNHWC,
      hasMask,
      ctx->mode,
      host,
      concurrentStreams,
      ctx->tuning
    );

    if(logger != nullptr) {
      cudaDeviceProp prop{};
      (void)cudaGetDeviceProperties(&prop, gpuIdx);
      logger->write(
        "FastCUDA SM" + Global::intToString(prop.major) + Global::intToString(prop.minor) +
        " (" + string(prop.name) + ") initialized: gpu=" + Global::intToString(gpuIdx) +
        " nnBuf=" + Global::intToString(nnXLen) + "x" + Global::intToString(nnYLen) +
        " tuneMode=" + Global::intToString((int)ctx->tuning.mode) +
        " maxB=" + Global::intToString(maxBatchSize) +
        " streams=" + Global::intToString(concurrentStreams) +
        " mask=" + string(engine->isMasked() ? "1" : "0") +
        " mode=" + string(fc::modeToString(engine->getMode())) +
        " nhwc=" + string(inputsUseNHWC ? "1" : "0")
      );
    }
  }
};

struct InputBuffers {
  int maxBatchSize;

  // Always staged in 19x19 (361) slots for the 19x19 FastCUDA engine
  static constexpr size_t singleInputElts = 22 * 361;
  static constexpr size_t singleInputBytes = singleInputElts * sizeof(float);
  static constexpr size_t singleInputGlobalElts = 19;
  static constexpr size_t singleInputGlobalBytes = singleInputGlobalElts * sizeof(float);
  static constexpr size_t singlePolicyElts = fc::FastCudaFullEngine::POLICY_ELTS_PER_SAMPLE; // 2 * 362 = 724
  static constexpr size_t singleValueElts = 3;
  static constexpr size_t singleScoreValueElts = 6;
  static constexpr size_t singleOwnershipElts = 361;

  float* userInputBuffer;
  float* userInputGlobalBuffer;
  float* outputBlob;
  size_t outputBlobBytes;
  float* policyResults;     // [maxBatchSize, 2, 362]
  float* valueResults;      // [maxBatchSize, 3]
  float* scoreValueResults; // [maxBatchSize, 6]
  float* ownershipResults;  // [maxBatchSize, 361]

  vector<void*> pinnedPtrs;
  vector<void*> pageablePtrs;

  InputBuffers(int maxBatchSz) : maxBatchSize(maxBatchSz) {
    userInputBuffer = nullptr;
    userInputGlobalBuffer = nullptr;
    outputBlob = nullptr;
    outputBlobBytes = 0;
    policyResults = nullptr;
    valueResults = nullptr;
    scoreValueResults = nullptr;
    ownershipResults = nullptr;

    try {
      pinnedPtrs.reserve(4);
      pageablePtrs.reserve(4);
      userInputBuffer       = mallocPinned(singleInputElts * (size_t)maxBatchSize, true);
      userInputGlobalBuffer = mallocPinned(singleInputGlobalElts * (size_t)maxBatchSize, true);
      const size_t polElts  = singlePolicyElts * (size_t)maxBatchSize;
      const size_t valElts  = singleValueElts * (size_t)maxBatchSize;
      const size_t svElts   = singleScoreValueElts * (size_t)maxBatchSize;
      const size_t ownElts  = singleOwnershipElts * (size_t)maxBatchSize;
      const size_t totElts  = polElts + valElts + svElts + ownElts;
      outputBlobBytes       = totElts * sizeof(float);
      outputBlob            = mallocPinned(totElts, false);
      policyResults         = outputBlob;
      valueResults          = policyResults + polElts;
      scoreValueResults     = valueResults + valElts;
      ownershipResults      = scoreValueResults + svElts;
    } catch(...) {
      freeBuffers();
      throw;
    }
  }

  float* mallocPinned(size_t numFloats, bool writeCombined = false) {
    void* buf = nullptr;
    unsigned int flags = cudaHostAllocPortable | (writeCombined ? cudaHostAllocWriteCombined : 0u);
    if(cudaHostAlloc(&buf, numFloats * sizeof(float), flags) == cudaSuccess) {
      pinnedPtrs.push_back(buf);
      return static_cast<float*>(buf);
    }
    (void)cudaGetLastError();
    if(writeCombined && cudaHostAlloc(&buf, numFloats * sizeof(float), cudaHostAllocPortable) == cudaSuccess) {
      pinnedPtrs.push_back(buf);
      return static_cast<float*>(buf);
    }
    (void)cudaGetLastError();
    buf = std::malloc(numFloats * sizeof(float));
    if(buf == nullptr)
      throw StringError("FastCUDA InputBuffers: out of host memory");
    pageablePtrs.push_back(buf);
    return static_cast<float*>(buf);
  }

  void freeBuffers() noexcept {
    for(void* ptr : pinnedPtrs)
      (void)cudaFreeHost(ptr);
    for(void* ptr : pageablePtrs)
      std::free(ptr);
    pinnedPtrs.clear();
    pageablePtrs.clear();
  }

  ~InputBuffers() { freeBuffers(); }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;
};

//------------------------------------------------------------------------------
// NeuralNet Interface Implementation
//------------------------------------------------------------------------------

static NeuralNet::WarmupConfig makeWarmupConfig(int maxBatchSize) {
  const int graphMax = std::min(maxBatchSize, 64);
  NeuralNet::WarmupConfig config;
  config.normal.warmupModeMaxBatchSize = 1;
  config.normal.ordinaryMaxBatchSize = 0;
  config.forTiming.warmupModeMaxBatchSize = std::max(1, graphMax);
  config.forTiming.ordinaryMaxBatchSize = graphMax;
  return config;
}

#ifndef KATAGO_FASTCUDA
void NeuralNet::globalInitialize() {}
void NeuralNet::globalCleanup() {}

void NeuralNet::printDevices() {
  int numDevices = 0;
  if(cudaGetDeviceCount(&numDevices) != cudaSuccess)
    return;
  for(int i = 0; i < numDevices; i++) {
    cudaDeviceProp prop{};
    if(cudaGetDeviceProperties(&prop, i) != cudaSuccess)
      continue;
    cout << "Found FastCUDA device " << i << ": " << prop.name
         << " (SM " << prop.major << "." << prop.minor << ")" << endl;
  }
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  (void)cfg;
  return std::string();
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  (void)cfg;
  return NeuralNet::BatchPolicy::Dynamic;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  (void)cfg;
  std::set<int> distinctDevices;
  for(int gpuIdx : gpuIdxByServerThread)
    distinctDevices.insert(gpuIdx == -1 ? 0 : gpuIdx);
  return std::max(1, (int)distinctDevices.size());
}

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  return new LoadedModel(file, expectedSha256);
}
void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) { delete loadedModel; }
const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) { return loadedModel->modelDesc; }

ComputeContext* NeuralNet::createComputeContext(
  const vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg
) {
  (void)useFP16Mode;
  (void)loadedModel;
  return new ComputeContext(gpuIdxs, nnXLen, nnYLen, logger, cfg, homeDataDirOverride);
}
void NeuralNet::freeComputeContext(ComputeContext* computeContext) { delete computeContext; }

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool requireExactNNLen,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  (void)serverThreadIdx;
  return new ComputeHandle(context, loadedModel->hostData, logger, maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread);
}
void NeuralNet::freeComputeHandle(ComputeHandle* computeHandle) { delete computeHandle; }

bool NeuralNet::isUsingFP16(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  return true;
}

bool NeuralNet::setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) {
  bool prev = computeHandle->isWarmup;
  computeHandle->isWarmup = isWarmup;
  return prev;
}

NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle* computeHandle) {
  return makeWarmupConfig(computeHandle->maxBatchSize);
}

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  (void)loadedModel; (void)nnXLen; (void)nnYLen;
  return new InputBuffers(maxBatchSize);
}
void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) { delete inputBuffers; }

void NeuralNet::getOutput(
#else
static void getOutput(
#endif
  ComputeHandle* gpuHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  testAssert(numBatchEltsFilled > 0);
  testAssert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  testAssert((int)outputs.size() == numBatchEltsFilled);

  const int batchSize = numBatchEltsFilled;
  const int nnXLen = gpuHandle->nnXLen;
  const int nnYLen = gpuHandle->nnYLen;
  const bool useNHWC = gpuHandle->inputsUseNHWC;

  auto packGlobalRange = [&](int bStart, int bEnd) {
    for(int nIdx = bStart; nIdx < bEnd; nIdx++) {
      testAssert(!inputBufs[nIdx]->hasRowMeta);
      float* dst = inputBuffers->userInputGlobalBuffer + (size_t)nIdx * InputBuffers::singleInputGlobalElts;
      std::memcpy(dst, inputBufs[nIdx]->rowGlobalBuf.data(), InputBuffers::singleInputGlobalBytes);
    }
  };
  auto packSpatialRange = [&](int bStart, int bEnd) {
    for(int nIdx = bStart; nIdx < bEnd; nIdx++) {
      float* dst = inputBuffers->userInputBuffer + (size_t)nIdx * InputBuffers::singleInputElts;
      copySpatialInputFast19(
        inputBufs[nIdx]->rowSpatialBuf.data(),
        dst,
        nnYLen,
        nnXLen,
        useNHWC,
        inputBufs[nIdx]->symmetry
      );
    }
  };

  const bool fullBatch = (batchSize == inputBuffers->maxBatchSize &&
                          inputBuffers->outputBlobBytes == gpuHandle->engine->getOutputBlobBytes());

  if(batchSize >= 16) {
    // Sliced H2D overlap: overlap CPU symmetry packing with PCIe DMA
    packGlobalRange(0, batchSize);
    gpuHandle->engine->uploadGlobalAsync(batchSize, inputBuffers->userInputGlobalBuffer);
    const int nSlices = (batchSize >= 48) ? 4 : 2;
    for(int sl = 0; sl < nSlices; sl++) {
      const int b0 = (sl * batchSize) / nSlices;
      const int b1 = ((sl + 1) * batchSize) / nSlices;
      if(b1 <= b0) continue;
      packSpatialRange(b0, b1);
      gpuHandle->engine->uploadSpatialSliceAsync(
        b0, b1 - b0,
        inputBuffers->userInputBuffer + (size_t)b0 * InputBuffers::singleInputElts
      );
    }
  } else {
    packGlobalRange(0, batchSize);
    packSpatialRange(0, batchSize);
    gpuHandle->engine->uploadInputsAsync(
      batchSize,
      inputBuffers->userInputBuffer,
      inputBuffers->userInputGlobalBuffer
    );
  }

  gpuHandle->engine->launchForwardAsync(batchSize, gpuHandle->isWarmup);

  if(fullBatch) {
    gpuHandle->engine->downloadOutputsBlobAsync(inputBuffers->outputBlob, inputBuffers->outputBlobBytes);
  } else {
    gpuHandle->engine->downloadOutputsAsync(
      batchSize,
      inputBuffers->policyResults,
      inputBuffers->valueResults,
      inputBuffers->scoreValueResults,
      inputBuffers->ownershipResults
    );
  }
  gpuHandle->engine->synchronizeStream();

  // Unpack Go v17 outputs with policy optimism mixing + inverse symmetry
  float mixedPolicy19[361];
  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[(size_t)row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);

    const float policyOptimism = (float)inputBufs[row]->policyOptimism;
    const float* polBase = inputBuffers->policyResults + (size_t)row * InputBuffers::singlePolicyElts;
    const float* polCh0  = polBase;
    const float* polCh1  = polBase + fc::FastCudaFullEngine::POLICY_STRIDE_PER_CH;

    if(policyOptimism == 0.0f) {
      copyPlaneOutputFast(polCh0, output->policyProbs, nnYLen, nnXLen, inputBufs[row]->symmetry);
      output->policyProbs[nnXLen * nnYLen] = polCh0[361];
    } else {
      for(int i = 0; i < 361; i++) {
        mixedPolicy19[i] = polCh0[i] + (polCh1[i] - polCh0[i]) * policyOptimism;
      }
      copyPlaneOutputFast(mixedPolicy19, output->policyProbs, nnYLen, nnXLen, inputBufs[row]->symmetry);
      output->policyProbs[nnXLen * nnYLen] = polCh0[361] + (polCh1[361] - polCh0[361]) * policyOptimism;
    }

    const float* val = inputBuffers->valueResults + (size_t)row * InputBuffers::singleValueElts;
    output->whiteWinProb      = val[0];
    output->whiteLossProb     = val[1];
    output->whiteNoResultProb = val[2];

    if(output->whiteOwnerMap != NULL) {
      const float* own19 = inputBuffers->ownershipResults + (size_t)row * InputBuffers::singleOwnershipElts;
      copyPlaneOutputFast(own19, output->whiteOwnerMap, nnYLen, nnXLen, inputBufs[row]->symmetry);
    }

    const float* sv = inputBuffers->scoreValueResults + (size_t)row * InputBuffers::singleScoreValueElts;
    output->whiteScoreMean        = sv[0];
    output->whiteScoreMeanSq      = sv[1];
    output->whiteLead             = sv[2];
    output->varTimeLeft           = sv[3];
    output->shorttermWinlossError = sv[4];
    output->shorttermScoreError   = sv[5];
  }
}

//------------------------------------------------------------------------------
#ifdef KATAGO_FASTCUDA
struct Worker {
  ComputeHandle handle;
  InputBuffers inputs;
  Worker(const ComputeContext& ctx, Logger* logger, int maxBatch, bool exact, bool nhwc, int gpu) :
    handle(&ctx, ctx.hostData, logger, maxBatch, exact, nhwc, gpu), inputs(maxBatch) {}
};

std::shared_ptr<ComputeContext> prepare(
  const ModelDesc& desc, const std::vector<int>& gpus, int x, int y, Logger* logger, ConfigParser& cfg, const string& home
) {
  auto ctx = std::make_shared<ComputeContext>(gpus, x, y, logger, cfg, home);
  buildHostModelData(desc, &desc, ctx->hostData);
  return ctx;
}

std::shared_ptr<Worker> createWorker(
  const ComputeContext& ctx, Logger* logger, int maxBatch, bool exact, bool nhwc, int gpu
) {
  return std::make_shared<Worker>(ctx, logger, maxBatch, exact, nhwc, gpu);
}

void evaluate(Worker& worker, int batch, NNResultBuf** inputs, std::vector<NNOutput*>& outputs) {
  getOutput(&worker.handle, &worker.inputs, batch, inputs, outputs);
}

bool setWarmup(Worker& worker, bool warmup) {
  bool prev = worker.handle.isWarmup;
  worker.handle.isWarmup = warmup;
  return prev;
}

NeuralNet::WarmupConfig warmupConfig(const Worker& worker) {
  return makeWarmupConfig(worker.handle.maxBatchSize);
}
} // namespace fc::b11
#else
// Optional Unit Test Hooks (not used by FastCUDA)
//------------------------------------------------------------------------------

bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)outputBuffer; return false; }

bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer,
  const vector<float>& maskBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer; return false; }

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer,
  const vector<float>& maskBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer; return false; }

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen,
  bool useFP16, bool useNHWC, const vector<float>& inputBuffer,
  const vector<float>& maskBuffer, vector<float>& outputBuffer
) { (void)desc; (void)batchSize; (void)nnXLen; (void)nnYLen; (void)useFP16; (void)useNHWC; (void)inputBuffer; (void)maskBuffer; (void)outputBuffer; return false; }

#endif
#endif // USE_FASTCUDA_BACKEND || KATAGO_FASTCUDA
