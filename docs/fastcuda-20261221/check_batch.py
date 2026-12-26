"""Run FastCUDA GTP and benchmark config regressions with a matching model."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def check(engine, model, work, verbose):
    board = 19
    rule = "rules = tromp-taylor"
    cfg = work / "test.cfg"
    sgf = work / "test.sgf"
    moves = ";B[hh];W[hg];B[ig];W[gh]"
    sgf.write_text(f"(;GM[1]FF[4]SZ[{board}]{moves})\n")
    base = dict(defaultBoardSize=board, fastcudaTuneMode=1, nnCacheSizePowerOfTwo=14,
                nnMutexPoolSizePowerOfTwo=10, maxVisits=24, logToStderr="true",
                logAllGTPCommunication="false", logSearchInfo="false", ponderingEnabled="false", nnRandomize="false",
                homeDataDir=work.as_posix(), cudaDeviceToUseThread0=0)

    def run(mode, settings, *args):
        cfg.write_text(rule + "\n" + "".join(f"{k} = {v}\n" for k, v in {**base, **settings}.items()))
        cmd = [engine, mode, "-config", str(cfg), "-model", model, *args]
        p = subprocess.run(cmd, input="play b H8\ngenmove w\nquit\n" if mode == "gtp" else "",
                           capture_output=True, text=True, errors="replace", timeout=240)
        log = p.stdout + "\n" + p.stderr
        if verbose or p.returncode or re.search(r"^\?", p.stdout, re.M):
            print(log[-2400:])
        assert p.returncode == 0 and not re.search(r"^\?", p.stdout, re.M), (mode, settings)
        assert "Unused key 'fastcudaNumStreams'" not in log
        return log

    def gtp(t, b, workers=2, **settings):
        log = run("gtp", settings)
        if "stream" in settings:
            assert "Unused key 'stream'" in log, log[-1800:]
        assert f"Using {t} CPU thread(s) for search" in log, log[-1800:]
        lines = [x for x in log.splitlines() if "FastCUDA SM" in x and "initialized:" in x]
        assert len(lines) == workers, lines
        graphs = "true" if settings.get("cudaUseCudaGraphs") == "true" else "false"
        assert all(f"cudaUseCudaGraphs={graphs} " in x for x in lines), lines
        assert all(f"streams={workers} " in x and re.search(rf"\b(?:max)?B={b}\b", x) for x in lines), lines
        print("GTP", settings, "=>", t, b, workers, "OK", flush=True)

    gtp(52, 16)
    gtp(76, 24, nnMaxBatchSize=24, cudaUseCudaGraphs="true")
    gtp(64, 20, numSearchThreads=64, cudaUseCudaGraphs="false")
    gtp(20, 4, numSearchThreads=20, cudaUseCudaGraphs="auto")
    gtp(20, 32, 1, fastcudaNumStreams=1, numSearchThreads=20, nnMaxBatchSize=32)
    gtp(48, 8, 4, fastcudaNumStreams=2, numNNServerThreadsPerModel=2, cudaDeviceToUseThread1=0, nnMaxBatchSize=8)
    gtp(29, 6, 3, fastcudaNumStreams=3, numSearchThreads0=29)
    gtp(52, 16, stream=1)  # The retired key must leave the default unchanged.

    def bench(settings, batches, *flags):
        log = run("benchmark", settings, "-sgf", str(sgf), "-t", "12,34,64", "-v", "48", "-n", "1", *flags)
        pairs = re.findall(r"FastCUDA numSearchThreads=(\d+) nnMaxBatchSize=(\d+)", log)
        assert [(int(t), int(b)) for t, b in pairs] == list(zip([12, 34, 64], batches)), log[-2000:]
        print("benchmark", settings, flags, "=>", pairs, "OK", flush=True)

    bench({}, [4, 10, 20])
    bench({"fastcudaNumStreams": 1}, [4, 14, 30])
    bench({"nnMaxBatchSize": 8}, [8, 8, 8])
    bench({"nnMaxBatchSize": 8}, [6, 6, 6], "-fixed-batch-size", "6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        check(args.engine, args.model, Path(tmp), args.verbose)
