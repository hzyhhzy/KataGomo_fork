#ifndef NEURALNET_FASTCUDA_ENGINE_H_
#define NEURALNET_FASTCUDA_ENGINE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include "fastcuda_tuning.h"
#include <string>
#include <vector>

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

namespace fc {

enum class FastCudaMode {
  AUTO = 0,             // Select by hardware capability and available device code.
  INT8_ALL = 1,         // INT8 projections, FP16 attention.
  INT8_FP16_OUTER = 2,  // FP16 outer projections.
  MIXED_FP8 = 3,        // Resolved AUTO mode with native E4M3 projections.
  STATIC_INT8 = 4,      // Resolved AUTO mode on Ampere RTX.
  FAST_FP8 = 5          // Opt-in E4M3 FFN and OUT. Higher loss than AUTO.
};

const char* modeToString(FastCudaMode mode);
FastCudaMode parseModeString(const std::string& s, bool& ok);

// C is the inner width and F is the FFN width.
struct HostInnerLayerDesc {
  std::vector<float> norm1Gamma; // [C]
  float norm1Eps = 1e-6f;
  std::vector<float> norm2Gamma; // [C]
  float norm2Eps = 1e-6f;

  // Row-major [outC, inC] FP32 weights (transposed from KataGo's [inC, outC])
  std::vector<float> wQkv;   // [3*C, C]
  std::vector<float> wOut;   // [C, C]
  std::vector<float> wUg;    // [2*F, C] (linear1 followed by linearGate)
  std::vector<float> wDown;  // [C, F]

  // Precomputed 19x19 2D RoPE [H=C/32, S=361, 16, 2] (cos, sin)
  std::vector<float> ropeCosSin19;
};

struct HostOuterBlockDesc {
  std::vector<float> preScale;  // [2*C] merged preBN scale
  std::vector<float> preBias;   // [2*C] merged preBN bias
  int preAct = 3;
  std::vector<float> wPre;      // [C, 2*C] row-major [outC, inC]

  std::vector<HostInnerLayerDesc> inner;

  std::vector<float> postScale; // [C] merged postBN scale
  std::vector<float> postBias;  // [C] merged postBN bias
  int postAct = 3;
  std::vector<float> wPost;     // [2*C, C] row-major [outC, inC]
};

// Inner index masks repeat within each nested block. A zero-initialized
// policy uses dynamic INT8 scales throughout. No activation calibration.
struct ProjectionPolicy {
  unsigned staticOut = 0;
  unsigned fp8Out = 0;
  unsigned fp8Ug = 0;
  unsigned fp8Down = 0;
  float clip = 4.0f;
  bool fitDown = false;
};

#ifdef KATAGO_FASTCUDA
struct Stack;
void evaluateV16(
  const void* q, const void* k, const void* v, const void* mask, void* out,
  int batch, int qHeads, int kvHeads, int qStride, int kStride, int vStride, cudaStream_t stream
);

struct StackPlan {
  int channels;
  int ffn;
  int sm;
  bool nested;
  ProjectionPolicy policy;

  // Use the same decision when packing the weights and launching RMSNorm.
  // The original basis was more reliable on narrow networks.
  bool usesHadamard() const { return !nested && channels >= 192; }
};

bool supportsE4M3();
int stackFfnWidth(int channels, int ffn);
bool usesVariableStack(const Stack& stack);
std::shared_ptr<Stack> uploadStack(
  const StackPlan& plan, const std::vector<HostOuterBlockDesc>& blocks, cudaStream_t stream);
#endif

struct HostModelData {
  // Unique identity token for sharing device weights across streams on the same GPU
  const void* modelIdentity = nullptr;

  int numInputChannels = 22;
  int numGlobalChannels = 19;
  int outerChannels = 768;
  int innerChannels = 384;
  int numHeads = 12;
  int headDim = 32;
  int ffnChannels = 1152;

  // Stem combined [768, 224] FP32 (0..197 = 3x3x22 conv patch, 198..216 = 19 global, 217..223 = 0)
  std::vector<float> wStem; // [768 * 224]

  // Outer NBT3 blocks (11 blocks for tf3-b11c768)
  std::vector<HostOuterBlockDesc> blocks;

  // Trunk tip BN + activation
  std::vector<float> tipScale; // [768]
  std::vector<float> tipBias;  // [768]
  int tipAct = 3;

  // Go v17 Policy head (2 output channels: regular + optimistic, 2-layer pass MLP)
  int p1Channels = 96;
  int g1Channels = 96;
  int policyOutChannels = 2;
  int passHiddenChannels = 96;
  std::vector<float> wP1;           // [96, 768]
  std::vector<float> wG1;           // [96, 768]
  std::vector<float> g1Scale;       // [96]
  std::vector<float> g1Bias;        // [96]
  int g1Act = 3;
  std::vector<float> wGpoolToBias;  // [288, 96] (inC x outC)
  std::vector<float> p1Scale;       // [96]
  std::vector<float> p1Bias;        // [96]
  int p1Act = 3;
  std::vector<float> wP2;           // [2, 96] (outC x inC)
  std::vector<float> wGpoolToPass1; // [288, 96] (inC x outC)
  std::vector<float> bGpoolToPass1; // [96]
  int passAct = 3;
  std::vector<float> wGpoolToPass2; // [96, 2] (inC x outC)

  // Go v17 Value head
  int v1Channels = 192;
  int v2Channels = 192;
  int numValueChannels = 3;
  int numScoreValueChannels = 6;
  std::vector<float> wV1;     // [192, 768]
  std::vector<float> v1Scale; // [192]
  std::vector<float> v1Bias;  // [192]
  int v1Act = 3;
  std::vector<float> wOwn;    // [192]
  std::vector<float> wV2;     // [576, 192] (inC x outC)
  std::vector<float> bV2;     // [192]
  int v2Act = 3;
  std::vector<float> wV3;     // [192, 3] (inC x outC)
  std::vector<float> bV3;     // [3]
  std::vector<float> wSV3;    // [192, 6] (inC x outC)
  std::vector<float> bSV3;    // [6]
};

struct FastCudaFullEngineImpl;

class FastCudaFullEngine {
 public:
  static constexpr int BOARD_LEN = 19;
  static constexpr int BOARD_AREA = 361;
  static constexpr int POLICY_CH = 2;
  static constexpr int POLICY_STRIDE_PER_CH = 362; // 361 board + 1 pass
  static constexpr int POLICY_ELTS_PER_SAMPLE = POLICY_CH * POLICY_STRIDE_PER_CH; // 724

  FastCudaFullEngine();
  ~FastCudaFullEngine();

  FastCudaFullEngine(const FastCudaFullEngine&) = delete;
  FastCudaFullEngine& operator=(const FastCudaFullEngine&) = delete;

  void init(
    int gpuIdx,
    int maxBatchSize,
    bool inputsUseNHWC,
    bool hasMask,
    FastCudaMode mode,
    const HostModelData& model,
    int concurrentStreams = 1,
    const TuneSettings& tuning = TuneSettings{}
  );

  void uploadGlobalAsync(int actualBatchSize, const float* hostGlobal);
  void uploadSpatialSliceAsync(int bOff, int bCount, const float* hostSpatialSlice);
  void uploadInputsAsync(int actualBatchSize, const float* hostSpatial, const float* hostGlobal);

  // Launches forward pass for actualBatchSize (uses per-batch-size CUDA Graph when !isWarmup)
  void launchForwardAsync(int actualBatchSize, bool isWarmup);

  void downloadOutputsAsync(
    int actualBatchSize,
    float* hostPolicy,      // [actualBatchSize, 2, 362]
    float* hostValue,       // [actualBatchSize, 3]
    float* hostScoreValue,  // [actualBatchSize, 6]
    float* hostOwnership    // [actualBatchSize, 361]
  );

  void downloadOutputsBlobAsync(float* hostOutBlob, size_t totalBytes);
  void synchronizeStream();

  cudaStream_t getStream() const;
  int getMaxBatchSize() const;
  size_t getOutputBlobBytes() const;
  FastCudaMode getMode() const;
  bool isMasked() const;
  std::string getConfigSummary() const;

 private:
  FastCudaFullEngineImpl* impl;
};

} // namespace fc

#endif // NEURALNET_FASTCUDA_ENGINE_H_
