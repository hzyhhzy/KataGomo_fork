"""Exercise FastCUDA routing with the three bundled transformer fixtures on one RTX GPU."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

SHIPPED = {
    "c96": ("b7c96h3tfrs-test5-cnorm", "C=96 F=256"),
    "c256": ("b4c256h4nbttflrs-fson-silu-rsnh", "C=128 F=384"),
    "gqa": ("b7c96h6kv3qk32v16tflrs-fson-bnh", "FP16 V16 attention"),
}
SPECIAL = {"tf2-b10c384": "C=192 F=512", "tf3-b10c512": "C=256 F=768", "tf3-b11c768": None}


def invoke(cmd, env):
    res = subprocess.run(cmd, text=True, errors="replace", capture_output=True, env=env)
    if res.returncode:
        raise RuntimeError(res.stdout + res.stderr)
    return res


def check(engine, model, cfg, env, path, profile, stack=None, *,
          nhwc=True, fp16=True, sizes="19,13,9", option=""):
    cfg.write_text(f"""numNNServerThreadsPerModel = 2
fastcudaNumStreams = 1
nnCacheSizePowerOfTwo = 14
nnMutexPoolSizePowerOfTwo = 10
nnRandomize = false
cudaDeviceToUse = 0
cudaInputsUseNHWC = {str(nhwc).lower()}
cudaUseFP16 = {str(fp16).lower()}
fastcudaPath = {path}
{option}
""")
    res = invoke([engine, "benchmarknn", "-model", model, "-config", cfg, "-boardsize", sizes,
                  "-batch-size", "7", "-iterations", "3", "-warmup", "2", "-json"], env)
    data = json.loads(res.stdout)
    profiles = re.findall(r"FastCUDA profile: ([^\n]+)", res.stderr)
    if (not profiles or set(profiles) != {profile} or (stack and stack not in res.stderr)
            or data["usingFP16"] != fp16 or data["numThreads"] != 2 or data["batchSize"] != 7):
        raise RuntimeError(f"Expected {profile} {stack}\n{res.stdout}\n{res.stderr}")
    print(model.name, sizes, path, profile, "NHWC" if nhwc else "NCHW", "OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("--fixtures", type=Path, default=Path(__file__).resolve().parents[2] / "cpp/tests/models")
    ap.add_argument("--full", action="store_true", help="also run the engine's batching and symmetry tests")
    ap.add_argument("--variable", type=Path, help="optional variable-width model, e.g. make_shape.py c288")
    for profile in SPECIAL:
        ap.add_argument("--" + profile, dest=profile, type=Path, help="optional official model")
    args = ap.parse_args()
    exe = args.engine.resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("KATAGO_FASTCUDA_")}
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    with tempfile.TemporaryDirectory(prefix="katago-smoke-") as tmp:
        cfg = Path(tmp) / "smoke.cfg"
        models = []
        for name, stack in SHIPPED.values():
            model = args.fixtures / (name + ".bin.gz")
            models.append(model)
            check(exe, model, cfg, env, "auto", "generic", stack)
            check(exe, model, cfg, env, "generic", "generic", stack, nhwc=False)
        check(exe, models[0], cfg, env, "auto", "generic", "using native CUDA", sizes="13,9")
        check(exe, models[0], cfg, env, "auto", "native CUDA", fp16=False)
        check(exe, models[1], cfg, env, "native", "native CUDA")
        for profile, stack in SPECIAL.items():
            model = getattr(args, profile)
            if not model:
                continue
            models.append(model)
            check(exe, model, cfg, env, "auto", profile, stack)
            check(exe, model, cfg, env, "generic", "generic", stack or "C=384 F=1152", nhwc=False)
        if args.variable:
            models.append(args.variable)
            check(exe, args.variable, cfg, env, "auto", "generic", "variable width")
            check(exe, args.variable, cfg, env, "generic", "generic", "variable width", nhwc=False)
            check(exe, args.variable, cfg, env, "auto", "generic", "using native CUDA", sizes="13,9")
        if args.full:
            check(exe, models[0], cfg, env, "auto", "native CUDA", option="cudaUseMmaAttention = false")
            check(exe, models[2], cfg, env, "generic", "native CUDA", option="cudaMmaAttentionFP16Accum = false")
            check(exe, models[2], cfg, env, "generic", "generic", "FP16 V16 attention",
                  option="cudaCombineQKV = false")
            check(exe, models[1], cfg, {**env, "KATAGO_FASTCUDA_PATH": "native"}, "auto", "native CUDA")
            for model in models:
                for test in ("runnnbatchingtest", "runnnsymmetriestest"):
                    invoke([exe, test, model, "true", "true", "true"], env)
                    print(model.name, test, "OK", flush=True)


if __name__ == "__main__":
    main()
