// Host implementation, included once by fastcudabackend.cpp.
#include "fastcuda_tuning.h"
#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/logger.h"
#include "../core/makedir.h"
#include "../core/sha2.h"
#include "../dataio/homedata.h"

#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>

namespace fc {

TuneMode readTuneMode(ConfigParser& cfg) {
  if(cfg.contains("fastcudaTuneMode")) {
    if(cfg.contains("fastcudaAutoTune"))
      (void)cfg.getString("fastcudaAutoTune");
    return static_cast<TuneMode>(cfg.getInt("fastcudaTuneMode",1,3));
  }
  if(cfg.contains("fastcudaAutoTune")) {
    const auto value = cfg.getString("fastcudaAutoTune");
    if(value == "1" || value == "2" || value == "3")
      return static_cast<TuneMode>(cfg.getInt("fastcudaAutoTune",1,3));
    return cfg.getBool("fastcudaAutoTune") ? TuneMode::Always : TuneMode::Preset;
  }
  return TuneMode::Cached;
}

TuneSettings tuneSettings(TuneMode mode, const std::string& home, Logger* logger) {
  TuneSettings settings;
  settings.mode = mode;
  settings.logger = logger;
  if(mode == TuneMode::Cached) {
    try {
      const std::string dir = HomeData::getHomeDataDir(true,home) + "/fastcudacache";
      MakeDir::make(dir);
      if(!FileUtils::isDirectory(dir))
        throw StringError("not a directory");
      settings.directory = dir;
    }
    catch(const std::exception& e) {
      if(logger)
        logger->write(std::string("FastCUDA timing cache unavailable, tuning in memory: ") + e.what());
    }
  }
  return settings;
}

namespace {
struct ProcessChoices {
  std::mutex mutex;
  std::map<std::string,std::vector<int>> records;
};

std::string timingDigest(const std::string& value) {
  char digest[65];
  SHA2::get256(reinterpret_cast<const uint8_t*>(value.data()),value.size(),digest);
  return digest;
}
void traceTiming(Logger* logger, const char* action, const std::string& key) {
  const char* verbose = std::getenv("KATAGO_FASTCUDA_VERBOSE");
  if(logger && verbose && verbose[0] == '1')
    logger->write(std::string("[FC_CACHE] ") + action + " " + key);
}
}

TimingCache::TimingCache(
  const TuneSettings& settings, int gpu, const std::string& profile, std::initializer_list<int> shape
) : useCudaGraphs(settings.useCudaGraphs), logger(settings.logger) {
  // If device identification fails, fall back to per-ordinal isolation.
  // Direct launches and graph replay can favor different kernels.
  const char* suffix = useCudaGraphs ? "" : "-direct";
  deviceKey = "gpu-" + std::to_string(gpu) + suffix;
  if(!settings.enabled())
    return;
  cudaDeviceProp prop{};
  int driver = 0, runtime = 0;
  if(cudaGetDeviceProperties(&prop,gpu) != cudaSuccess ||
     cudaDriverGetVersion(&driver) != cudaSuccess || cudaRuntimeGetVersion(&runtime) != cudaSuccess) {
    if(logger)
      logger->write("FastCUDA timing cache disabled, could not identify GPU " + std::to_string(gpu));
    return;
  }
  // Bump the schema when candidate numbering, layouts or search spaces change.
  // Device ordinal is deliberately absent so identical cards can reuse choices.
  std::ostringstream desc;
  desc << prop.name << '|' << prop.major << '.' << prop.minor
       << '|' << prop.multiProcessorCount << '|' << prop.l2CacheSize << '|' << prop.sharedMemPerBlockOptin;
  deviceKey = desc.str() + suffix;
  desc.str("");
  desc << "v1|" << profile << '|' << deviceKey
       << '|' << CUDART_VERSION << '|' << driver << '|' << runtime << '|' << cublasLtGetVersion();
  for(int dim: shape)
    desc << '|' << dim;
  for(const char* key: {"OUT_MODE","FFN_GRP","CHUNKB","HYBRID","FORCE_I8OUT","FORCE_GRP32",
                        "FORCE_GRP64","NV4_EDGE","QKV_EDGE"}) {
    const char* val = std::getenv(("KATAGO_FASTCUDA_"+std::string(key)).c_str());
    if(val)
      desc << '|' << key << '=' << std::atoi(val);
  }
  if(settings.mode == TuneMode::Cached)
    directory = settings.directory;
  identity = profile + "-v1-" + timingDigest(desc.str()).substr(0,32);
}

std::vector<int> TimingCache::read(const std::string& tag, std::initializer_list<int> bounds) const {
  if(identity.empty())
    return {};
  const std::string key = identity + "-" + tag;
  if(directory.empty()) {
    auto& memory = group<ProcessChoices>();
    std::lock_guard<std::mutex> lock(memory.mutex);
    const auto it = memory.records.find(key);
    if(it == memory.records.end() || it->second.size() != bounds.size())
      return {};
    size_t i = 0;
    for(int limit: bounds) {
      const int value = it->second[i++];
      if(value < 0 || value >= limit)
        return {};
    }
    traceTiming(logger,"reuse",key);
    return it->second;
  }
  const std::string path = directory + "/" + key + ".timing";
  try {
    std::ifstream in;
    if(!FileUtils::tryOpen(in,path,std::ios::binary)) {
      if(logger)
        logger->write("Creating new FastCUDA timing cache at " + path);
      return {};
    }
    char buf[2048];
    in.read(buf,sizeof(buf));
    if(in.bad() || !in.eof() || in.gcount() < 66)
      throw StringError("invalid size");
    const std::string data(buf,static_cast<size_t>(in.gcount()));
    const std::string payload = data.substr(64);
    if(data.substr(0,64) != timingDigest(key + payload))
      throw StringError("checksum mismatch");
    std::istringstream input(payload);
    std::vector<int> values;
    for(int limit: bounds) {
      int value;
      if(!(input >> value) || value < 0 || value >= limit)
        throw StringError("invalid variant");
      values.push_back(value);
    }
    input >> std::ws;
    if(!input.eof())
      throw StringError("unexpected fields");
    if(logger)
      logger->write("Using existing FastCUDA timing cache at " + path);
    return values;
  }
  catch(const std::exception& e) {
    if(logger)
      logger->write("Ignoring FastCUDA timing cache " + path + ": " + e.what());
    return {};
  }
}

void TimingCache::save(const std::string& tag, std::initializer_list<int> values) const {
  if(identity.empty())
    return;
  const std::string key = identity + "-" + tag;
  if(directory.empty()) {
    auto& memory = group<ProcessChoices>();
    std::lock_guard<std::mutex> lock(memory.mutex);
    memory.records[key] = values;
    traceTiming(logger,"publish",key);
    return;
  }
  const std::string path = directory + "/" + key + ".timing";
  std::string tmp;
  try {
    std::string payload;
    for(int value: values)
      payload += " " + std::to_string(value);
    payload += "\n";
    // One independent record per shape. Concurrent processes cannot truncate
    // a live record or discard entries for other shapes.
    std::random_device random;
    tmp = path + "." + std::to_string(random()) + "." + std::to_string(random()) + ".tmp";
    std::ofstream out;
    FileUtils::open(out,tmp,std::ios::binary);
    out << timingDigest(key + payload) << payload;
    out.close();
    if(!out)
      throw StringError("write failed");
    FileUtils::rename(tmp,path);
    if(logger)
      logger->write("Saved FastCUDA timing cache to " + path);
  }
  catch(const std::exception& e) {
    if(!tmp.empty())
      FileUtils::tryRemoveFile(tmp);
    if(logger)
      logger->write("Could not save FastCUDA timing cache " + path + ": " + e.what());
  }
}
}
