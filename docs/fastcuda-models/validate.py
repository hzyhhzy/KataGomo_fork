"""Check a 4096-position Go validation shard against FP32 on one GPU.

Run after a Linux CMake build (Unix Makefiles). A temporary executable uses
the real engine's object files and a private copy of nneval.cpp that evaluates
the validation shard on every worker after timing. No source, object file,
configuration or production executable in the build is overwritten.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile


def convert(source, dest):
    """Unpack v7 spatial planes in NHWC order and normalize policy channel 0."""
    import numpy as np

    n = 4096
    with np.load(source, allow_pickle=False) as z:
        planes = z["binaryInputNCHWPacked"]
        x = z["globalInputNC"]
        targets = z["globalTargetsNC"]
        policy = z["policyTargetsNCMove"][:, 0, :].astype("<f4")
        if (planes.shape != (n, 22, 46) or x.shape != (n, 19)
                or targets.shape[0] != n or targets.shape[1] < 36
                or policy.shape != (n, 362)):
            raise ValueError("Expected 4096 rows of Go v7 inputs and 19x19 targets")
        bits = np.unpackbits(planes, axis=2)[:, :, :361]
        if not np.all(bits[:, 0] == 1):
            raise ValueError("This exact-board check requires full 19x19 positions")
        sums = policy.sum(axis=1, keepdims=True)
        if not np.all(sums > 0) or not np.all(policy >= 0):
            raise ValueError("Invalid policy target")
        arrays = (x, policy / sums, targets[:, :3], targets[:, 25],
                  targets[:, 26], 1 - targets[:, 35])
        if any(not np.isfinite(a).all() for a in arrays) or targets[:, 25].sum() <= 0:
            raise ValueError("Invalid targets or global inputs")
        with dest.open("wb") as f:
            f.write(struct.pack("<4I", 0x474F5631, n, 19, 22))
            f.write(bits.transpose(0, 2, 1).tobytes())
            for a in arrays:
                f.write(np.asarray(a, dtype="<f4").tobytes())


def instrument(source, dest):
    s = source.read_text(encoding="utf-8")
    i = s.index("NNEvalBenchmarkResult NNEvaluator::benchmarkPureForward")
    body = s[i:]
    before = "  std::atomic<int> readyCount(0);"
    after = "          threadEndTimes[threadIdx] = std::chrono::steady_clock::now();"
    if body.count(before) != 1 or body.count(after) != 1:
        raise RuntimeError("benchmarkPureForward changed. Check the two insertion points.")
    body = body.replace(before, """  if(!inputsUseNHWC || nnXLen != 19 || nnYLen != 19)
    throw std::runtime_error("Validation requires 19x19 NHWC");
  const Tf3Validation val(std::getenv("KATAGO_VAL_BIN"));
  std::atomic<int> checkReady(0);
""" + before)
    body = body.replace(after, after + """
          // No worker starts the extra work while any worker is still timed.
          checkReady.fetch_add(1);
          while(checkReady.load() < numThreadsToUse && !anyError.load())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          if(!anyError.load()) {
            // Keep the same GPU handle, warmed graphs and maximum batch,
            // as in search where the number of live requests varies.
            const size_t first = std::getenv("KATAGO_VAL_ALL_BATCHES") ? 1 : resultBufs.size();
            for(size_t b = first; b <= resultBufs.size(); b++) {
              std::vector<NNResultBuf*> batchInputs(resultBufs.begin(), resultBufs.begin() + b);
              std::vector<NNOutput*> batchOutputs(outputs.begin(), outputs.begin() + b);
              val.evaluate(gpuHandle, serverBuf->inputBuffers, threadIdx, batchInputs, batchOutputs);
            }
          }
""")
    dest.write_text(s[:i] + '#include "check_loss.inc"\n\n' + body, encoding="utf-8")


def build_probe(build, work, add_checks=instrument):
    target = build / "CMakeFiles/katago.dir"
    cache = (build / "CMakeCache.txt").read_text()
    compiler = re.search(r"(?m)^CMAKE_CXX_COMPILER:[^=]+=(.+)$", cache)[1]
    src = Path(re.search(r"(?m)^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", cache)[1]) / "neuralnet"
    flags = (target / "flags.make").read_text()
    args = []
    for part in ("DEFINES", "INCLUDES", "FLAGS"):
        args.extend(shlex.split(re.search(r"(?m)^CXX_" + part + r" = *(.*)$", flags)[1]))
    cpp = work / "nneval_checked.cpp"
    obj = work / "nneval_checked.o"
    exe = work / "katago-validate"
    add_checks(src / "nneval.cpp", cpp)
    subprocess.run([compiler, *args, "-I", str(src), "-I", str(Path(__file__).resolve().parent),
                    "-c", str(cpp), "-o", str(obj)], cwd=build, check=True)
    link = shlex.split((target / "link.txt").read_text())
    original = "CMakeFiles/katago.dir/neuralnet/nneval.cpp.o"
    if link.count(original) != 1 or link.count("-o") != 1:
        raise RuntimeError("Expected a single Unix Makefiles link command for katago")
    link[link.index(original)] = str(obj)
    link[link.index("-o") + 1] = str(exe)
    subprocess.run(link, cwd=build, check=True)
    return exe


def measure(exe, work, model, path, batch, streams, iterations, all_batches=False):
    ref = path == "fp32"
    cfg = work / "benchmark.cfg"
    cfg.write_text(f"""numNNServerThreadsPerModel = {streams}
fastcudaNumStreams = 1
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 16
nnMutexPoolSizePowerOfTwo = 14
nnRandomize = false
inputsUseNHWC = true
cudaUseNHWC = true
useFP16 = {'false' if ref else 'true'}
""" + "".join(f"gpuToUseThread{i} = 0\n" for i in range(streams)))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KATAGO_FASTCUDA_", "PROBE_", "KATAGO_VAL_"))}
    env.update(KATAGO_VAL_BIN=str(work / "val.bin"), NVIDIA_TF32_OVERRIDE="0",
               KATAGO_FASTCUDA_PATH="native" if ref else path)
    if all_batches:
        env["KATAGO_VAL_ALL_BATCHES"] = "1"
    cmd = [str(exe), "benchmarknn", "-model", str(model), "-config", str(cfg),
           "-boardsize", "19", "-require-exact-nnlen", "-batch-size", str(batch),
           "-iterations", str(iterations), "-warmup", str(max(5, min(36, iterations // 5))), "-json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode:
        raise RuntimeError(proc.stderr + proc.stdout)
    info = json.loads(proc.stdout)
    rows = re.findall(r"\[TF_CHECK\] thread=(\d+) B=(\d+) N=4096 p0=([\d.]+) v=([\d.]+)", proc.stderr)
    sizes = range(1, batch + 1) if all_batches else [batch]
    wanted = {(i, b) for b in sizes for i in range(streams)}
    outputs = {(int(i), int(b)): (float(p), float(v)) for i, b, p, v in rows}
    if (info["numThreads"] != streams or info["batchSize"] != batch or info["usingFP16"] == ref
            or not info["requireExactNNLen"] or len(rows) != len(wanted) or set(outputs) != wanted):
        raise RuntimeError("Missing validation worker or wrong inference path\n" + proc.stderr)

    def losses(b):
        vals = [outputs[i, b] for i in range(streams)]
        return dict(batch=b, p0loss=max(v[0] for v in vals), vloss=max(v[1] for v in vals),
                    identical_worker_losses=len(set(vals)) == 1)

    result = dict(path=path, streams=streams, speed=info["actualWallNNEvalsPerSec"], **losses(batch),
                  routing=sorted({line for line in proc.stderr.splitlines() if "FastCUDA" in line}))
    if all_batches:
        result["by_batch"] = [losses(b) for b in sizes]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path, help="CMake build directory (Linux Unix Makefiles)")
    ap.add_argument("model", type=Path)
    ap.add_argument("validation", type=Path, help="4096-row .npz")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--all-batches", action="store_true",
                    help="also validate 1 through --batch on the same worker(s). Only --batch is timed")
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=64)
    ap.add_argument("--paths", nargs="+", choices=("native", "auto", "generic"), default=["auto"])
    args = ap.parse_args()
    if not 1 <= args.batch <= 64 or args.streams < 1 or args.iterations < 1:
        ap.error("Use a batch in [1, 64], positive worker count and positive iteration count")
    with tempfile.TemporaryDirectory(prefix="go-validate-") as tmp:
        work = Path(tmp).resolve()
        convert(args.validation, work / "val.bin")
        exe = build_probe(args.build.resolve(), work)
        result = {"model": args.model.name,
                  "validation_sha256": hashlib.sha256(args.validation.read_bytes()).hexdigest()}
        ref = measure(exe, work, args.model.resolve(), "fp32", 32, 1, 5)
        result["fp32"] = ref
        for path in args.paths:
            row = measure(exe, work, args.model.resolve(), path, args.batch, args.streams, args.iterations,
                          args.all_batches)
            for item in [row, *row.get("by_batch", [])]:
                item["dp0loss"] = item["p0loss"] - ref["p0loss"]
                item["dvloss"] = item["vloss"] - ref["vloss"]
            result[path] = row
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
