// Included in a private copy of nneval.cpp by validate.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace {
struct Tf3Validation {
  static constexpr int samples = 4096;
  std::vector<uint8_t> spatial;
  std::vector<float> global, policy, value, weight, policyWeight, valueWeight;

  explicit Tf3Validation(const char* path) {
    if(!path)
      throw std::runtime_error("Set KATAGO_VAL_BIN to the converted 4096-row validation file");
    std::ifstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t header[4];
    f.read(reinterpret_cast<char*>(header), sizeof(header));
    if(header[0] != 0x474f5631 || header[1] != samples || header[2] != 19 || header[3] != 22)
      throw std::runtime_error("Unexpected TF3 validation header");
    auto read = [&](auto& dest, size_t size) {
      dest.resize(size);
      f.read(reinterpret_cast<char*>(dest.data()), static_cast<std::streamsize>(size * sizeof(dest[0])));
    };
    read(spatial, samples * 361 * 22);
    read(global, samples * 19);
    read(policy, samples * 362);
    read(value, samples * 3);
    read(weight, samples);
    read(policyWeight, samples);
    read(valueWeight, samples);
  }

  static double crossEntropy(const float* scores, const float* targets, int count) {
    const double maxScore = *std::max_element(scores, scores + count);
    double mass = 0.0;
    for(int i = 0; i < count; i++)
      mass += std::exp(static_cast<double>(scores[i]) - maxScore);
    const double logSumExp = maxScore + std::log(mass);
    double loss = 0.0;
    for(int i = 0; i < count; i++)
      loss += static_cast<double>(targets[i]) * (logSumExp - scores[i]);
    return loss;
  }

  void evaluate(ComputeHandle* handle, InputBuffers* inputs, int thread,
                std::vector<NNResultBuf*>& reqs, std::vector<NNOutput*>& outputs) const {
    const char* n = std::getenv("PROBE_ROWS");
    const int rows = n ? std::min(std::atoi(n), samples) : samples;
    if(rows <= 0)
      return;
    const char* raw = std::getenv("PROBE_RAW");
    std::ofstream dump;
    if(raw && thread == 0) {
      dump.exceptions(std::ios::badbit | std::ios::failbit);
      dump.open(raw, std::ios::binary);
    }
    const int batch = static_cast<int>(reqs.size());
    double p = 0, v = 0, total = 0;
    for(int start = 0; start < rows; start += batch) {
      // Keep the timed shape on the final, partial batch. Discard padding scores.
      for(int i = 0; i < batch; i++) {
        const int row = std::min(start + i, rows - 1);
        NNResultBuf& req = *reqs[i];
        if(req.rowSpatialBuf.size() != 361 * 22 || req.rowGlobalBuf.size() != 19)
          throw std::runtime_error("The TF3 probe requires NHWC 19x19 v7 features");
        std::copy_n(spatial.data() + row * 361 * 22, 361 * 22, req.rowSpatialBuf.data());
        std::copy_n(global.data() + row * 19, 19, req.rowGlobalBuf.data());
        req.symmetry = 0;
        req.policyOptimism = 0.0;
      }
      NeuralNet::getOutput(handle, inputs, batch, reqs.data(), outputs);
      for(int i = 0; i < batch && start + i < rows; i++) {
        const int row = start + i;
        const NNOutput& out = *outputs[i];
        const float logits[3] = {out.whiteWinProb, out.whiteLossProb, out.whiteNoResultProb};
        auto check = [&](const float* ptr, int len) {
          for(int k = 0; k < len; k++)
            if(!std::isfinite(ptr[k]))
              throw std::runtime_error("Nonfinite output");
          if(dump.is_open())
            dump.write(reinterpret_cast<const char*>(ptr), len*sizeof(float));
        };
        check(out.policyProbs, 362);
        check(logits, 3);
        const float extra[4] = {out.whiteScoreMean,out.whiteScoreMeanSq,out.whiteLead,out.varTimeLeft};
        check(extra, 4);
        if(out.whiteOwnerMap)
          check(out.whiteOwnerMap,361);
        const double w = weight[row];
        p += w * policyWeight[row] * crossEntropy(out.policyProbs, policy.data() + row * 362, 362);
        v += 1.20 * w * valueWeight[row] * crossEntropy(logits, value.data() + row * 3, 3);
        total += w;
      }
    }
    p /= total;
    v /= total;
    std::fprintf(stderr, "[TF_CHECK] thread=%d B=%d N=%d p0=%.9f v=%.9f\n",thread, batch, rows, p, v);
    if(!(std::isfinite(p) && std::isfinite(v)))
      throw std::runtime_error("Invalid loss");
  }
};
}
