"""Widen the two tested b10 bottleneck networks without changing the real-valued function.

This generates stress cases, not new trained networks. Parse only the two
exact exports below. Keep the outer trunk (including its input and heads)
and the original layer count. Replicate and permute the inner channels,
the attention heads and the SwiGLU hidden units independently.
"""
import argparse
import gzip
import hashlib
import io
import math
from pathlib import Path

import numpy as np


# (inner width, FFN hidden width, number of attention/FFN pairs per block)
MODELS = {
    "8015d49bdf45854c94e5f9e22b2b70e8738d3e56a6edca730e5b82509998a5b5": (192, 512, 2),
    "c04db4a503721d948bb720324f3cbdac6088cc9eb243632f020e4b6846f58995": (256, 768, 3),
}


def mapping(rng, old, new):
    """Each original coordinate occurs at least once. No zero-only heads."""
    idx = np.concatenate([rng.permutation(old) for _ in range(math.ceil(new / old))])[:new]
    rng.shuffle(idx)
    return idx, np.bincount(idx)[idx].astype("<f4")


def widen(data, shape, width, hidden, seed):
    c, f, depth = shape
    rng = np.random.default_rng(seed)
    reader = io.BytesIO(data)
    writer = io.BytesIO()

    def replace(old, new=None):
        if reader.read(len(old)) != old:
            raise ValueError(f"Unexpected model field at {reader.tell() - len(old)}")
        writer.write(old if new is None else new)

    def fields(head, old=(), new=None):
        def encode(t):
            return (head + "\n" + "".join(f"{a}\n" for a in t)).encode("ascii")
        replace(encode(old), encode(new) if new is not None else None)

    def weights(*dims):
        if reader.read(5) != b"@BIN@":
            raise ValueError("Expected binary float array")
        a = np.frombuffer(reader.read(4 * math.prod(dims)), "<f4").reshape(dims)
        if reader.read(1) != b"\n":
            raise ValueError("Expected end of array")
        return a

    def emit(a):
        writer.write(b"@BIN@" + a.astype("<f4", copy=False).tobytes() + b"\n")

    def copy_until(marker):
        start = reader.tell()
        stop = data.index(marker.encode("ascii"), start)
        writer.write(reader.read(stop - start))

    # The residual mapping R replicates each channel n times with a
    # 1/sqrt(n) multiplier. R R^T = I. After widening, the mean square
    # changes by the factor c/width. Scale epsilon by the same factor
    # and gamma by its square root to retain norm(xR) = norm(x) R.
    def norm(name):
        fields(name, (c, "1e-06"), (width, 1e-6 * c / width))
        emit(weights(c)[idx] * math.sqrt(c / width))

    def mat(name, rows, cols, src, dst, scale):
        fields(name, (rows, cols), (len(src), len(dst)))
        emit(weights(rows, cols)[np.ix_(src, dst)] * scale)

    reader.readline()
    writer.write(f"expanded-b10c{2*c}-inner{width}-seed{seed}\n".encode("ascii"))
    for outer in range(10):
        block = f"model.blocks.{outer}."
        idx, count = mapping(rng, c, width)
        root = np.sqrt(count)
        copy_until(block + "normactconvp.conv\n")
        fields(block + "normactconvp.conv", (1, 1, 2*c, c, 1, 1), (1, 1, 2*c, width, 1, 1))
        emit(weights(2*c, c)[:, idx] / root)
        for layer in range(depth):
            # Replicate entire 32-dimensional heads, including their
            # learned RoPE frequencies. Average replicas at the output.
            h = c // 32
            nh = width // 32
            hi, hc = mapping(rng, h, nh)
            heads = (hi[:, None]*32 + np.arange(32)).ravel()
            copies = np.repeat(hc, 32)
            a = block + f"blockstack.{2*layer}"
            fields("transformer_attention_block\n" + a, (h, h, 32, 32, 1, 1), (nh, nh, 32, 32, 1, 1))
            norm(a + ".norm1")
            for name in ("q_proj", "k_proj", "v_proj"):
                mat(a + "." + name, c, c, idx, heads, 1/root[:, None])
            mat(a + ".out_proj", c, c, heads, idx, 1/(copies[:, None]*root))
            fields(a + ".rope_freqs", (h, 16, 2), (nh, 16, 2))
            emit(weights(h, 16, 2)[hi])

            n = hidden[layer % len(hidden)]
            units, uc = mapping(rng, f, n)
            b = block + f"blockstack.{2*layer+1}"
            fields("transformer_ffn_block\n" + b, (c, f, 1), (width, n, 1))
            norm(b + ".norm")
            for name in ("ffn_linear1", "ffn_linear_gate"):
                mat(b + "." + name, c, f, idx, units, 1/root[:, None])
            mat(b + ".ffn_linear2", f, c, units, idx, 1/(uc[:, None]*root))

        # Undo the residual scaling before the pointwise activation.
        b = block + "normactconvq."
        fields(b + "norm", (c, "1e-20", 1, 1), (width, "1e-20", 1, 1))
        emit(weights(c)[idx] / root)
        emit(weights(c)[idx])
        emit(weights(c)[idx] * root)
        emit(weights(c)[idx])
        copy_until(b + "conv\n")
        fields(b + "conv", (1, 1, c, 2*c, 1, 1), (1, 1, width, 2*c, 1, 1))
        emit(weights(c, 2*c)[idx, :] / count[:, None])
    writer.write(reader.read())
    return writer.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--channels", type=int, required=True)
    ap.add_argument("--hidden", type=int, nargs="+", required=True, help="one or more FFN widths, cycled per block")
    ap.add_argument("--seed", type=int, default=39901)
    a = ap.parse_args()
    source = a.input.read_bytes()
    shape = MODELS.get(hashlib.sha256(source).hexdigest())
    if not shape:
        ap.error("Expected the exact b10c384 or b10c512 model listed in weights.csv")
    if a.channels % 32 or not shape[0] <= a.channels <= 1024:
        ap.error("Use a multiple of 32 at least as wide as the original inner width and at most 1024")
    if len(a.hidden) > shape[2] or not all(shape[1] <= f <= 8192 for f in a.hidden):
        ap.error("Use up to one width per FFN in a block, between the original hidden width and 8192")
    data = widen(gzip.decompress(source), shape, a.channels, a.hidden, a.seed)
    with gzip.open(a.output, "xb", compresslevel=1) as out:
        out.write(data)


if __name__ == "__main__":
    main()
