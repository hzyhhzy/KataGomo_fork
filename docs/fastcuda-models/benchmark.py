"""Run production benchmarknn in forward/reverse order at specified batch x thread counts."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


def parse_case(case):
    try:
        path, size = case.split("=", 1)
        batch, threads = (int(x) for x in size.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected e.g. auto=32x2") from exc
    if path not in ("native", "auto", "generic", "baseline", "previous"):
        raise argparse.ArgumentTypeError("Choose native, auto, generic, baseline or previous")
    if not 1 <= batch <= 64 or not 1 <= threads <= 4:
        raise argparse.ArgumentTypeError("Use 1..64 for batch and 1..4 for threads")
    return path, batch, threads


def measure(exe, model, case, steps, warmup, work, baseline_generic=False):
    path, batch, threads = case
    cfg = work / "speed.cfg"
    cfg.write_text(f"""numNNServerThreadsPerModel = {threads}
fastcudaNumStreams = 1
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 16
nnMutexPoolSizePowerOfTwo = 14
nnRandomize = false
inputsUseNHWC = true
cudaUseNHWC = true
useFP16 = true
""" + "".join(f"gpuToUseThread{i} = 0\n" for i in range(threads)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("KATAGO_FASTCUDA_")}
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    if path in ("native", "generic", "auto"):
        env["KATAGO_FASTCUDA_PATH"] = path
    elif path == "baseline" and baseline_generic:
        env["KATAGO_FASTCUDA_PATH"] = "generic"
    command = [str(exe.resolve()), "benchmarknn", "-config", str(cfg), "-model", str(model),
               "-boardsize", "19", "-require-exact-nnlen", "-batch-size", str(batch),
               "-warmup", str(warmup), "-iterations", str(steps), "-json"]
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr + result.stdout)
    if (path == "generic" or (path == "baseline" and baseline_generic)) and "FastCUDA profile: generic" not in result.stderr:
        raise RuntimeError("The requested generic path did not run. Check the executable and device.")
    row = json.loads(result.stdout)
    if (row["numThreads"] != threads or row["batchSize"] != batch
            or not row["usingFP16"] or not row["requireExactNNLen"]):
        raise RuntimeError(f"Unexpected configuration {row}")
    return row["actualWallNNEvalsPerSec"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("cases", type=parse_case, nargs="+", metavar="PATH=BxS")
    ap.add_argument("--baseline", type=Path, help="optional separate CUDA executable")
    ap.add_argument("--baseline-generic", action="store_true",
                    help="force the generic path in a FastCUDA baseline, e.g. for the H8 comparison")
    ap.add_argument("--previous", type=Path, help="optional separate original b11 executable")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=24)
    args = ap.parse_args()
    if args.baseline_generic and (not args.baseline or not any(k == "baseline" for k, _, _ in args.cases)):
        ap.error("--baseline-generic requires --baseline and a baseline=BxS case")
    engines = {"baseline": args.baseline, "previous": args.previous}
    if any(not engines.get(path, args.engine) for path, _, _ in args.cases):
        ap.error("Set --baseline or --previous for separate engine cases")
    if min(args.rounds, args.iterations, args.warmup) < 1:
        ap.error("Use positive counts")
    values = {case: [] for case in args.cases}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "path", "batch", "threads", "round", "rows_per_second"))
    with tempfile.TemporaryDirectory(prefix="katago-speed-") as tmp:
        for r in range(args.rounds):
            for case in args.cases[::(-1)**r]:
                rate = measure(engines.get(case[0], args.engine), args.model, case,
                               args.iterations, args.warmup,
                               Path(tmp), args.baseline_generic)
                values[case].append(rate)
                writer.writerow((args.model.name, *case, r + 1, rate))
                sys.stdout.flush()
    for case, rates in values.items():
        writer.writerow((args.model.name, *case, "median", statistics.median(rates)))


if __name__ == "__main__":
    main()
