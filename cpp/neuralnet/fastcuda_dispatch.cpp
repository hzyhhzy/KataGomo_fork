#include "fastcuda_dispatch.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

namespace fc {
namespace {

bool matchesB11Heads(const ModelDesc& d) {
  const auto& p = d.policyHead;
  const auto& v = d.valueHead;
  auto conv = [](const ConvLayerDesc& c, int in, int out) {
    return c.convXSize == 1 && c.convYSize == 1 && c.dilationX == 1 && c.dilationY == 1 &&
      c.inChannels == in && c.outChannels == out;
  };
  auto mat = [](const MatMulLayerDesc& m, int in, int out) {
    return m.inChannels == in && m.outChannels == out;
  };
  return d.trunk.trunkTipBN.numChannels == 768 &&
    conv(p.p1Conv,768,96) && conv(p.g1Conv,768,96) && conv(p.p2Conv,96,2) &&
    p.p1BN.numChannels == 96 && p.g1BN.numChannels == 96 && p.policyOutChannels == 2 &&
    mat(p.gpoolToBiasMul,288,96) && mat(p.gpoolToPassMul,288,96) &&
    p.gpoolToPassBias.numChannels == 96 && mat(p.gpoolToPassMul2,96,2) &&
    conv(v.v1Conv,768,192) && conv(v.vOwnershipConv,192,1) && v.v1BN.numChannels == 192 &&
    mat(v.v2Mul,576,192) && mat(v.v3Mul,192,3) && mat(v.sv3Mul,192,6) &&
    v.v2Bias.numChannels == 192 && v.v3Bias.numChannels == 3 && v.sv3Bias.numChannels == 6 &&
    d.numValueChannels == 3 && d.numScoreValueChannels == 6 && d.numOwnershipChannels == 1;
}

bool matchesNestedNet(const TrunkDesc& t, int blocks, int outer, int ffn, int depth) {
  if(t.blocks.size() != (size_t)blocks || t.trunkNumChannels != outer)
    return false;
  for(const auto& block : t.blocks) {
    if(block.first != NESTED_BOTTLENECK_BLOCK_KIND ||
       !matchesNested(*static_cast<const NestedBottleneckResidualBlockDesc*>(block.second.get()),
                      outer,outer/2,ffn,depth))
      return false;
  }
  return true;
}

} // namespace

Profile selectProfile(const ModelDesc& desc, int x, int y, ConfigParser& cfg) {
  const char* env = std::getenv("KATAGO_FASTCUDA_PATH");
  const std::string path = env && *env ? env :
    (cfg.contains("fastcudaPath") ? cfg.getString("fastcudaPath") : "auto");
  if(path == "native")
    return Profile::Native;
  if(path == "generic")
    return Profile::Generic;
  if(path != "auto")
    throw StringError("fastcudaPath / KATAGO_FASTCUDA_PATH must be auto, generic or native");

  const TrunkDesc& t = desc.trunk;
  const ConvLayerDesc& stem = t.initialConv;
  if(desc.modelVersion != 17 || desc.numInputChannels != 22 || desc.numInputGlobalChannels != 19 ||
     desc.numInputMetaChannels != 0 || stem.convXSize != 3 || stem.convYSize != 3 ||
     stem.dilationX != 1 || stem.dilationY != 1 || stem.inChannels != 22 ||
     stem.outChannels != t.trunkNumChannels || t.initialMatMul.inChannels != 19 ||
     t.initialMatMul.outChannels != t.trunkNumChannels)
    return Profile::Generic;
  if(x <= 19 && y <= 19 && t.trunkNormKind == TRUNK_NORM_KIND_STANDARD &&
     matchesNestedNet(t,11,768,1152,3) && matchesB11Heads(desc))
    return Profile::TF3_768;
  if(x == 19 && y == 19 && t.trunkNormKind == TRUNK_NORM_KIND_RMSNORM && t.trunkTipRMSNorm.spatial) {
    if(matchesNestedNet(t,10,512,768,3))
      return Profile::TF3_512;
    if(matchesNestedNet(t,10,384,512,2))
      return Profile::TF2_384;
  }
  return Profile::Generic;
}

const char* profileName(Profile profile) {
  switch(profile) {
    case Profile::TF3_768: return "tf3-b11c768";
    case Profile::TF3_512: return "tf3-b10c512";
    case Profile::TF2_384: return "tf2-b10c384";
    case Profile::Generic: return "generic";
    default: return "native CUDA";
  }
}

bool supportsFastKernels(int major, int minor) {
  return (major == 8 && (minor == 6 || minor == 9)) || (major == 12 && (minor == 0 || minor == 1));
}

namespace {
using Blocks = std::vector<std::pair<int,unique_ptr_void>>;
const NestedBottleneckResidualBlockDesc& nestedBlock(const Blocks::value_type& b) {
  return *static_cast<const NestedBottleneckResidualBlockDesc*>(b.second.get());
}

// Insert the same orthogonal change of basis on both sides of the dot
// product. For a row x after RMS normalization and a projection row w,
// (x D H) (w D H)^T = x w^T, since H H^T = 8 I and D^2 = I / 8.
// Fold D into gamma, so the only runtime work before INT8 quantization
// is the 8-point Hadamard transform in rmsnorm8BitRow. Nothing is
// changed in the residual stream or the attention head layout.
void rotateInputs(std::vector<float>& w, std::vector<float>& gamma) {
  const size_t channels = gamma.size();
  testAssert(channels > 0 && channels % 8 == 0 && w.size() % channels == 0);
  std::vector<float> diagonal(channels);
  // Fixed signs break correlations among neighboring channels. Keep
  // packing independent of the model filename, device and thread order.
  uint32_t state = 0x9e3779b9u;
  constexpr float scale = 0.3535533905932738f;
  for(size_t i = 0; i < channels; i++) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    diagonal[i] = (state >> 31) ? -scale : scale;
    gamma[i] *= diagonal[i];
  }
  for(size_t row = 0; row < w.size(); row += channels) {
    float* x = w.data() + row;
    for(size_t i = 0; i < channels; i++)
      x[i] *= diagonal[i];
    for(size_t step = 1; step < 8; step *= 2) {
      for(size_t block = 0; block < channels; block += step * 2) {
        for(size_t i = block; i < block + step; i++) {
          const float a = x[i];
          const float b = x[i+step];
          x[i] = a+b;
          x[i+step] = a-b;
        }
      }
    }
  }
}

StackPlan choosePlan(Profile profile, int sm, int C, int F, bool nested) {
  StackPlan p{C,F,sm,nested,{}};
  // Generic stacks keep all scales dynamic, even when they happen to
  // share an inner dimension with an official network.
  if(!nested)
    return p;

  // Bit i applies to pair i in every bottleneck, starting from bit 0.
  if((sm == 89 || sm >= 120) && supportsE4M3()) {
    p.policy.fp8Down = profile == Profile::TF2_384 ? 3u : 7u;
    p.policy.fitDown = profile == Profile::TF2_384;
  }
  if(profile == Profile::TF3_512 && sm < 120) {
    p.policy.staticOut = sm == 86 ? 6u : 7u;
    p.policy.clip = sm == 86 ? 3.6f : 3.2f;
  }
  return p;
}
} // namespace

std::shared_ptr<Stack> makeStack(
  Profile profile, int sm, int channels, const Blocks& blocks,
  int start, int& consumed, cudaStream_t stream, Logger* logger
) {
  consumed = 0;
  const bool nested = blocks[start].first == NESTED_BOTTLENECK_BLOCK_KIND;
  int C = channels;
  int F;
  if(nested) {
    // Only the two profiles checked by matchesNestedNet may replace the
    // outer projections. For other models CUDA does those in FP16 and
    // calls back into makeStack with the list of inner blocks.
    if(start != 0 || (profile != Profile::TF2_384 && profile != Profile::TF3_512))
      return {};
    C = channels / 2;
    F = profile == Profile::TF2_384 ? 512 : 768;
    consumed = static_cast<int>(blocks.size());
  }
  else {
    if(blocks[start].first != TRANSFORMER_ATTENTION_BLOCK_KIND || start+1 >= (int)blocks.size() ||
       blocks[start+1].first != TRANSFORMER_FFN_BLOCK_KIND)
      return {};
    F = stackFfnWidth(C,static_cast<const TransformerFFNDesc*>(blocks[start+1].second.get())->ffnChannels);
    if(!F)
      return {};
    // The opening attention/FFN pair is sensitive in narrow, plain
    // transformers. Keep it in CUDA FP16. Two-pair bottlenecks already
    // have FP16 outer projections.
    if(C == 96 && start == 0 && blocks.size() > 4)
      return {};

    // Combine a contiguous run, leaving every other block in a mixed
    // model to the original CUDA backend.
    for(size_t i = start; i + 1 < blocks.size(); i += 2) {
      const auto& a = blocks[i];
      const auto& f = blocks[i+1];
      if(a.first != TRANSFORMER_ATTENTION_BLOCK_KIND || f.first != TRANSFORMER_FFN_BLOCK_KIND)
        break;
      const auto& ff = *static_cast<const TransformerFFNDesc*>(f.second.get());
      if(stackFfnWidth(C,ff.ffnChannels) != F ||
         !matchesPair(*static_cast<const TransformerAttentionDesc*>(a.second.get()),ff,C,ff.ffnChannels))
        break;
      consumed += 2;
    }
    if(consumed == 0)
      return {};
  }

  // Descriptors live at least as long as their inference handles. Pack only
  // once for workers on the same GPU, keeping stream scratch private.
  static std::mutex mutex;
  static std::map<std::tuple<int,const void*,Profile>,std::weak_ptr<Stack>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  int gpu = 0;
  if(cudaGetDevice(&gpu) != cudaSuccess)
    throw StringError("FastCUDA could not determine current device");
  for(auto i = cache.begin(); i != cache.end(); ) {
    if(i->second.expired()) i = cache.erase(i);
    else ++i;
  }
  auto& entry = cache[std::make_tuple(gpu,blocks[start].second.get(),profile)];
  if(auto existing = entry.lock())
    return existing;
  const auto plan = choosePlan(profile,sm,C,F,nested);
  std::vector<HostOuterBlockDesc> data;
  if(nested) {
    data.reserve(blocks.size());
    for(const auto& block : blocks)
      data.emplace_back(packNested(nestedBlock(block)));
  }
  else {
    data.emplace_back();
    for(int i = start; i < start + consumed; i += 2)
      data[0].inner.emplace_back(packPair(
        static_cast<const TransformerAttentionDesc*>(blocks[i].second.get()),
        static_cast<const TransformerFFNDesc*>(blocks[i+1].second.get()),F));
  }
  if(plan.usesHadamard()) {
    for(auto& layer : data[0].inner) {
      rotateInputs(layer.wQkv,layer.norm1Gamma);
      rotateInputs(layer.wUg,layer.norm2Gamma);
    }
  }
  auto result = uploadStack(plan,data,stream);
  if(logger)
    logger->write("FastCUDA stack sm=" + std::to_string(sm) + " C=" + std::to_string(C) +
      " F=" + std::to_string(F) + " staticOut=" + std::to_string(plan.policy.staticOut) +
      " fp8Down=" + std::to_string(plan.policy.fp8Down) +
      (plan.policy.fitDown ? " (fitted)" : "") +
      (plan.usesHadamard() ? " Hadamard=8" : "") +
      (usesVariableStack(*result) ? " variable width" : ""));
  entry = result;
  return result;
}
} // namespace fc
