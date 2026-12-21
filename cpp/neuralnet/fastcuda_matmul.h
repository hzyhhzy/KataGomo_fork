#ifndef NEURALNET_FASTCUDA_MATMUL_H_
#define NEURALNET_FASTCUDA_MATMUL_H_

#include <algorithm>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fc {

// A different GEMM reduction order can change the rounding of an FP16 output
// even with an FP32 accumulator and no split-K. Query a single problem size,
// then validate on the real dimensions. No runtime padding to the query size.
inline constexpr int gemmQueryBatch = 16;

template<typename Accept>
bool selectGemm(
  cublasLtHandle_t handle, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t w,
  cublasLtMatrixLayout_t x, cublasLtMatrixLayout_t y, cublasLtMatmulAlgo_t& algo, Accept accept
) {
  cublasLtMatmulPreferenceOpaque_t pref;
  cublasLtMatmulHeuristicResult_t choices[8];
  int count = 0;
  if(cublasLtMatmulPreferenceInit(&pref) != CUBLAS_STATUS_SUCCESS ||
     cublasLtMatmulAlgoGetHeuristic(handle,desc,w,x,y,y,&pref,8,choices,&count) != CUBLAS_STATUS_SUCCESS)
    return false;
  for(int i = 0; i < count; i++) {
    const auto& r = choices[i];
    unsigned split = 0;
    size_t written = 0;
    if(r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize != 0 ||
       cublasLtMatmulAlgoConfigGetAttribute(&r.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                           &split,sizeof(split),&written) != CUBLAS_STATUS_SUCCESS || split > 1)
      continue;
    auto valid = [&](cublasLtMatrixLayout_t input, cublasLtMatrixLayout_t output) {
      cublasLtMatmulHeuristicResult_t check{};
      return cublasLtMatmulAlgoCheck(handle,desc,w,input,output,output,&r.algo,&check) == CUBLAS_STATUS_SUCCESS &&
        check.state == CUBLAS_STATUS_SUCCESS && check.workspaceSize == 0;
    };
    if(accept(valid)) {
      algo = r.algo;
      return true;
    }
  }
  return false;
}

// Native CUDA layers store their weights as [input, output]. Plans are
// prepared before graph capture and shared by all layers of the same shape.
class TokenGemms {
  struct Batch {
    cublasLtMatrixLayoutOpaque_t x, y;
  };

 public:
  struct Plan {
    cublasLtMatrixLayoutOpaque_t w;
    cublasLtMatmulAlgo_t algo;
    std::vector<Batch> batches;
  };

 private:
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulDescOpaque_t desc;
  std::map<std::pair<int,int>, Plan> plans;
  int maxBatch = 0;
  static constexpr int area = 361;
  bool available = false;

  bool init(Plan& p, int k, int n) {
    if(cublasLtMatrixLayoutInit(&p.w,CUDA_R_16F,n,k,n) != CUBLAS_STATUS_SUCCESS)
      return false;
    p.batches.resize(std::max(maxBatch,gemmQueryBatch)+1);
    for(size_t i = 1; i < p.batches.size(); i++) {
      if(cublasLtMatrixLayoutInit(&p.batches[i].x,CUDA_R_16F,k,i*area,k) != CUBLAS_STATUS_SUCCESS ||
         cublasLtMatrixLayoutInit(&p.batches[i].y,CUDA_R_16F,n,i*area,n) != CUBLAS_STATUS_SUCCESS)
        return false;
    }
    Batch& b = p.batches[gemmQueryBatch];
    return selectGemm(handle,&desc,&p.w,&b.x,&b.y,p.algo,[&](auto valid) {
      for(int j = 1; j <= maxBatch; j++) {
        Batch& a = p.batches[j];
        if(!valid(&a.x,&a.y))
          return false;
      }
      available = true;
      return true;
    });
  }

 public:
  TokenGemms() = default;
  TokenGemms(const TokenGemms&) = delete;
  TokenGemms& operator=(const TokenGemms&) = delete;
  ~TokenGemms() { if(handle) (void)cublasLtDestroy(handle); }

  void enable(int batch) {
    if(cublasLtMatmulDescInit(&desc,CUBLAS_COMPUTE_16F,CUDA_R_16F) == CUBLAS_STATUS_SUCCESS &&
       cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS)
      maxBatch = batch;
  }

  bool hasPlans() const { return available; }

  // The cache outlives the layers. A null plan keeps the native cuBLAS call.
  Plan* prepare(int k, int n) {
    if(maxBatch == 0 || k % 8 || n % 8)
      return nullptr;
    auto entry = plans.try_emplace(std::make_pair(k,n));
    Plan& p = entry.first->second;
    if(entry.second && !init(p,k,n))
      p.batches.clear();
    return p.batches.empty() ? nullptr : &p;
  }

  bool apply(Plan* p, int rows, const void* w, const void* x, void* y, bool accumulate, cudaStream_t stream) {
    if(!p || rows <= 0 || rows % area || rows / area > maxBatch)
      return false;
    Batch& b = p->batches[rows / area];
    const half alpha = __float2half(1.0f);
    const half beta = __float2half(accumulate ? 1.0f : 0.0f);
    const auto rc = cublasLtMatmul(handle,&desc,&alpha,w,&p->w,x,&b.x,&beta,y,&b.y,y,&b.y,&p->algo,nullptr,0,stream);
    if(rc == CUBLAS_STATUS_NOT_SUPPORTED || rc == CUBLAS_STATUS_ARCH_MISMATCH)
      return false;
    if(rc != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("FastCUDA projection failed, cuBLASLt status " + std::to_string(int(rc)));
    return true;
  }

  // Some original transformer layers share one input across the QKV or
  // SwiGLU projections. The combined QKV layout is a single matrix. For
  // separate outputs, use the same prepared plan on each matrix slice.
  bool applyPacked(int k, int n, int rows, int count, const void* w, const void* x,
                   void* y, long long stride, cudaStream_t stream) {
    auto it = plans.find({k,n});
    if(it == plans.end() || it->second.batches.empty())
      return false;
    for(int i = 0; i < count; i++) {
      const half* matrix = static_cast<const half*>(w) + (size_t)i*k*n;
      half* output = static_cast<half*>(y) + i*stride;
      if(!apply(&it->second,rows,matrix,x,output,false,stream))
        return false;
    }
    return true;
  }
};

} // namespace fc

#endif
