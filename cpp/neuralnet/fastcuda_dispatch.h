#ifndef NEURALNET_FASTCUDA_DISPATCH_H_
#define NEURALNET_FASTCUDA_DISPATCH_H_

#include "nninterface.h"
#include "fastcuda_engine.h"
#include <memory>

namespace fc {

bool matchesPair(const TransformerAttentionDesc& a, const TransformerFFNDesc& f, int C, int F);
bool matchesNested(const NestedBottleneckResidualBlockDesc& nb, int outer, int C, int F, int depth);
HostInnerLayerDesc packPair(const TransformerAttentionDesc* attn, const TransformerFFNDesc* ffn, int paddedFfn = 0);
HostOuterBlockDesc packNested(const NestedBottleneckResidualBlockDesc& block);

// Only the complete, recognized networks are eligible for the aggressive presets.
// Generic stacks still go through CUDA's model loader, heads and board handling.
enum class Profile { Native, Generic, TF2_384, TF3_512, TF3_768 };
Profile selectProfile(const ModelDesc& desc, int nnXLen, int nnYLen, ConfigParser& cfg);
const char* profileName(Profile profile);
bool supportsFastKernels(int major, int minor);
std::string startupGroup(const ::ComputeContext* context, int gpu);

namespace b11 {
struct ComputeContext;
struct Worker;
std::shared_ptr<ComputeContext> prepare(
  const ModelDesc& desc, const std::vector<int>& gpus, int x, int y, Logger* logger, ConfigParser& cfg, const std::string& home);
std::shared_ptr<Worker> createWorker(
  const ComputeContext& ctx, Logger* logger, int maxBatch, bool exact, bool nhwc, int gpu);
void evaluate(Worker& worker, int batch, NNResultBuf** inputs, std::vector<NNOutput*>& outputs);
bool setWarmup(Worker& worker, bool warmup);
NeuralNet::WarmupConfig warmupConfig(const Worker& worker);
}

struct Stack;
std::shared_ptr<Stack> makeStack(
  Profile profile, int sm, int channels, const std::vector<std::pair<int,unique_ptr_void>>& blocks,
  int start, int& consumed, cudaStream_t stream, Logger* logger);
size_t workspaceBytes(const Stack& stack, int batch);
void evaluateStack(
  const Stack& stack, cudaStream_t stream, int batch, void* trunk, const void* mask, void* workspace);
}

#endif
