#ifndef PROGRAM_FASTCUDACONFIG_H_
#define PROGRAM_FASTCUDACONFIG_H_

#include "../core/config_parser.h"
#include <algorithm>
#include <vector>

// A logical server is one configured GPU slot. Resolve its device before
// replication, so no extra ThreadN keys are needed for additional streams.
struct FastCudaConfig {
#if defined(USE_FASTCUDA_BACKEND) || defined(KATAGO_FASTCUDA)
  static constexpr bool enabled = true;
#else
  static constexpr bool enabled = false;
#endif
  const int gpus;
  const int streams;
  const int fixedBatch;

  explicit FastCudaConfig(ConfigParser& cfg)
    : gpus(enabled && cfg.contains("numNNServerThreadsPerModel") ? cfg.getInt("numNNServerThreadsPerModel",1,1024) : 1),
      streams(enabled && cfg.contains("fastcudaNumStreams") ? cfg.getInt("fastcudaNumStreams",1,1024) : 2),
      fixedBatch(enabled && cfg.contains("nnMaxBatchSize") ? cfg.getInt("nnMaxBatchSize",1,65535) : 0) {
    if(gpus * streams > 1024)
      throw StringError("FastCUDA: numNNServerThreadsPerModel * fastcudaNumStreams must not exceed 1024");
  }

  void expand(std::vector<int>& mapping) const {
    if(!enabled || streams == 1)
      return;
    const std::vector<int> devices = mapping;
    mapping.reserve(devices.size() * streams);
    for(int i = 1; i < streams; i++)
      mapping.insert(mapping.end(),devices.begin(),devices.end());
  }

  int batchFor(int threads) const {
    if(fixedBatch > 0)
      return fixedBatch;
    const int rows = (threads - 4 * gpus) / (streams * gpus + 1);
    return std::max(4, (rows / 2) * 2);
  }

  // Benchmark sweeps supply their own thread counts. Do not turn the
  // no-config GTP default into a fixed cap for those sweeps.
  void fillMissing(ConfigParser& cfg, bool gtp) const {
    if(!enabled)
      return;
    const char* key = "numSearchThreads";
    // Go loads a single unindexed config. Accept the legacy player-0 key as a fallback.
    if(!cfg.contains(key) && cfg.contains("numSearchThreads0"))
      cfg.overrideKey(key,cfg.getString("numSearchThreads0"));
    if(!cfg.contains(key)) {
      const int threads = (streams * gpus + 1) * (fixedBatch > 0 ? fixedBatch : 16) + 4 * gpus;
      if(gtp && threads > 4096)
        throw StringError("FastCUDA: derived numSearchThreads exceeds 4096, set it explicitly");
      cfg.overrideKey("numSearchThreads", std::to_string(std::min(4096,threads)));
      if(gtp && fixedBatch == 0)
        cfg.overrideKey("nnMaxBatchSize","16");
    }
    else if(gtp && fixedBatch == 0)
      cfg.overrideKey("nnMaxBatchSize",std::to_string(batchFor(cfg.getInt(key,1,4096))));
  }
};

#endif
