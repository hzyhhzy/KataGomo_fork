"""Scan batches on one GPU. Recheck the shortlist with benchmark.py.

Requires the same Linux CMake Unix Makefiles build as validate.py. Uses a
private executable. Model setup and timing warmups are outside each trial.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile

from validate import build_probe


def instrument(source, dest):
    s = source.read_text(encoding="utf-8")
    i = s.index("NNEvalBenchmarkResult NNEvaluator::benchmarkPureForward")
    body = s[i:]
    before = "  std::atomic<int> readyCount(0);"
    after = "          threadEndTimes[threadIdx] = std::chrono::steady_clock::now();"
    if body.count(before) != 1 or body.count(after) != 1:
        raise RuntimeError("benchmarkPureForward changed. Check the two insertion points.")
    prelude = """  // The largest batch is warmed up by the ordinary benchmarknn loop.
  std::vector<int> scan;
  for(const auto& t : Global::split(std::getenv("KATAGO_TUNE_BATCHES"), ',')) {
    int b = Global::stringToInt(t);
    if(b < 1 || b > batchSize)
      throw StringError("Unexpected sweep batch");
    scan.push_back(b);
  }
  const int target = Global::stringToInt(std::getenv("KATAGO_TUNE_POSITIONS"));
  const int passes = Global::stringToInt(std::getenv("KATAGO_TUNE_ROUNDS"));
  std::vector<std::chrono::steady_clock::time_point> begins(numThreadsToUse), ends(numThreadsToUse);
  std::atomic<int> arrived(0);
"""
    body = body.replace(before, prelude + before)
    body = body.replace(after, after + '\n#include "check_sweep.inc"\n')
    dest.write_text('#include <cstdio>\n#include <cstdlib>\n#include <algorithm>\n' + s[:i] + body, encoding="utf-8")


def scan(exe, model, work, path, batches, streams, rounds, positions):
    cfg = work / "tune.cfg"
    cfg.write_text(f"""numNNServerThreadsPerModel = {streams}
fastcudaNumStreams = 1
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 16
nnMutexPoolSizePowerOfTwo = 14
nnRandomize = false
inputsUseNHWC = true
cudaUseNHWC = true
useFP16 = true
""" + "".join(f"gpuToUseThread{i} = 0\n" for i in range(streams)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("KATAGO_FASTCUDA_")}
    env.update(KATAGO_TUNE_BATCHES=",".join(map(str, batches)), KATAGO_TUNE_ROUNDS=str(rounds),
               KATAGO_TUNE_POSITIONS=str(positions), NVIDIA_TF32_OVERRIDE="0", KATAGO_FASTCUDA_PATH=path)
    cmd = [str(exe), "benchmarknn", "-model", str(model), "-config", str(cfg),
           "-boardsize", "19", "-require-exact-nnlen", "-batch-size", str(max(batches)),
           "-iterations", "5", "-warmup", "5", "-json"]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr + proc.stdout)
    info = json.loads(proc.stdout)
    pattern = r"\[TF_TUNE\] b=(\d+) s=(\d+) pass=(\d+) rows=(\d+) seconds=([\d.]+)"
    entries = re.findall(pattern, proc.stderr)
    results = {(int(b), int(r)): int(rows) / float(sec) for b, s, r, rows, sec in entries if int(s) == streams}
    expected = {(b, r) for b in batches for r in range(rounds)}
    if (info["numThreads"] != streams or info["batchSize"] != max(batches) or not info["usingFP16"]
            or not info["requireExactNNLen"] or set(results) != expected or len(entries) != len(expected)):
        raise RuntimeError("Incomplete batch scan\n" + proc.stderr)
    return {b: [results[b, i] for i in range(rounds)] for b in batches}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--path", choices=("auto", "generic", "native"), default="auto")
    ap.add_argument("--batches", nargs="+", type=int, default=list(range(8, 65, 8)))
    ap.add_argument("--streams", nargs="+", type=int, default=[2])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--positions", type=int, default=1024,
                    help="approximate positions per trial. Clamped to 5..450 iterations")
    args = ap.parse_args()
    if (not 1 <= min(args.batches) <= max(args.batches) <= 64 or not 1 <= min(args.streams) <= max(args.streams) <= 4
            or not 1 <= args.rounds <= 100 or not 1 <= args.positions <= 100000000
            or len(set(args.batches)) != len(args.batches) or len(set(args.streams)) != len(args.streams)):
        ap.error("Use unique batches in [1,64], unique stream counts in [1,4] and positive trial sizes")
    random.Random(39901).shuffle(args.batches)
    with tempfile.TemporaryDirectory(prefix="katago-tune-") as tmp:
        work = Path(tmp).resolve()
        exe = build_probe(args.build.resolve(), work, instrument)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["model", "path", "batch", "streams", "median"] +
                        [f"pass{i+1}" for i in range(args.rounds)])
        for s in args.streams:
            rates = scan(exe, args.model.resolve(), work, args.path, args.batches, s, args.rounds, args.positions)
            for b, vs in sorted(rates.items(), key=lambda r: statistics.median(r[1]), reverse=True):
                writer.writerow([args.model.name, args.path, b, s, statistics.median(vs), *vs])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
