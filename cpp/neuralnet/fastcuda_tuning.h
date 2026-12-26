#pragma once

#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

class ConfigParser;
class Logger;

namespace fc {
enum class TuneMode { Preset = 1, Cached = 2, Always = 3 };
TuneMode readTuneMode(ConfigParser& cfg);

struct TuneSettings {
  bool useCudaGraphs = false;
  TuneMode mode = TuneMode::Cached;
  std::string directory;
  Logger* logger = nullptr;
  bool enabled() const { return mode != TuneMode::Preset; }
};
TuneSettings tuneSettings(TuneMode mode, const std::string& home, Logger* logger);

// Persist only bounded integer choices. Never reload device handles, pointers,
// opaque library descriptors or executable graphs from disk.
struct TimingCache {
  bool useCudaGraphs = false;
  std::string directory;
  Logger* logger = nullptr;
  std::string identity;
  std::string deviceKey;

  // Stable nodes, one lock/cache set per kind of GPU. Only the registry
  // lookup is serialized across unrelated devices, never their timing loops.
  template<typename State>
  State& group() const {
    static std::mutex registryMutex;
    static std::map<std::string, State> groups;
    std::lock_guard<std::mutex> lock(registryMutex);
    return groups[deviceKey];
  }

  TimingCache() = default;
  TimingCache(const TuneSettings& settings, int gpu, const std::string& profile,
              std::initializer_list<int> shape);
  std::vector<int> read(const std::string& tag, std::initializer_list<int> bounds) const;
  void save(const std::string& tag, std::initializer_list<int> values) const;
};
}
