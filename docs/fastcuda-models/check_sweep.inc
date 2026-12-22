// Included in benchmarkPureForward's worker loop in a temporary translation unit.
int barrierCount = 0;
auto barrier = [&]() {
  barrierCount += numThreadsToUse;
  arrived.fetch_add(1);
  while(arrived.load() < barrierCount && !anyError.load())
    std::this_thread::yield();
  if(anyError.load())
    throw StringError("Stopping sweep after a worker error");
};
for(int pass = 0; pass < passes; pass++) {
  for(size_t i = 0; i < scan.size(); i++) {
    // Run the same list in reverse on alternate passes.
    const int b = scan[pass % 2 == 0 ? i : scan.size()-1-i];
    const int count = b * numThreadsToUse;
    const int n = std::min(450, std::max(5, (target - 1) / count + 1));
    barrier();
    std::vector<NNOutput*> out(outputs.begin(), outputs.begin()+b);
    for(int j = 0; j < std::min(16, std::max(3, n/6)); j++)
      NeuralNet::getOutput(gpuHandle, serverBuf->inputBuffers, b, resultBufs.data(), out);
    barrier();
    begins[threadIdx] = std::chrono::steady_clock::now();
    for(int j = 0; j < n; j++)
      NeuralNet::getOutput(gpuHandle, serverBuf->inputBuffers, b, resultBufs.data(), out);
    ends[threadIdx] = std::chrono::steady_clock::now();
    barrier();
    if(threadIdx == 0) {
      auto elapsed = *std::max_element(ends.begin(), ends.end()) - *std::min_element(begins.begin(), begins.end());
      const double seconds = std::chrono::duration<double>(elapsed).count();
      std::fprintf(stderr, "[TF_TUNE] b=%d s=%d pass=%d rows=%d seconds=%.10f\n",
                   b, numThreadsToUse, pass, count * n, seconds);
    }
  }
}
barrier();
