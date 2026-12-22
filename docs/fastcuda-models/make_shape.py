"""Export one randomly initialized compatibility fixture, never a strength reference."""
import argparse
import gzip
import logging
from pathlib import Path
import random
import runpy
import shutil
import sys
import tempfile

import numpy as np
import torch

TRAIN = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(TRAIN))

from katago.train import modelconfigs
from katago.train.model_pytorch import Model, TransformerAttentionBlock, TransformerFFNBlock

CUSTOM = {
    "c224": (224, 640), "c320": (320, 896), "c96t": (96, 320),
    "c160": (160, 448), "c192t": (192, 576), "c320t": (320, 960),
    "c448": (448, 1280), "c640": (640, 1920), "c768plain": (768, 2304),
    "c288": (288, 832), "c64": (64, 192), "c192cut": (192, 176),
    "c96x4": (96, 384), "c128x4": (128, 512), "c160x4": (160, 640),
    "c256x4": (256, 1024), "c352": (352, 976), "c576": (576, 1536),
    "c800": (800, 2224), "c1024plain": (1024, 3072), "c384x4": (384, 1536),
    # Just inside and outside the variable and fixed kernel bounds.
    "c96lo": (96, 128), "c96hi": (96, 8192), "c128lo": (128, 127), "c128hi": (128, 8193),
    "c192edge": (192, 319), "c224edge": (224, 400), "c992odd": (992, 161), "c1056": (1056, 160),
}

# Trunk, query heads, KV heads, value head width. Q and K are 32 wide.
ATTENTION = {
    "gqa3": (192, 12, 4, 16), "mqa": (96, 6, 1, 16),
    "gqa32": (192, 6, 2, 32), "plainv16": (96, 6, 6, 16),
}

# These three plain, fixed-RoPE presets were present in v1.19.0
# (c246917) and later removed from modelconfigs.py. Recreate the trunk
# and all head widths from that revision using a current exporter.
LEGACY = {
    # depth, width, hidden, pool/p1/g1, v1/v2/sbv2
    "legacy192": (22, 192, 512, 48, 96),
    "legacy256": (16, 256, 768, 48, 96),
    "legacy384": (21, 384, 1024, 64, 128),
}

# small, fixed and gqa are the trained networks in cpp/tests/models.
PRESETS = {
    "med": "b6c384h6nbttflrs", "mid512": "b15c512h8nbttflrs",
    "wide": "b13c1024h16nbttflrs", "tiny": "b5c192h3nbttfrs",
    "plain": "b14c192h6tfrs", "plain384": "b21c384h12tflrs",
    "mix": "b2b13c192h6tfrs", "mixnb": "b2b5c384h6nbttflrs",
    "mix44": "b4b4c384h6nbttflrs", "lrope192": "b14c192h6tflrs",
    "legacy512": "b15c512h8nbttflrs",
    "sw16": "b5c48h3tfr", "h64": "b14c192h6tfrs",
    **dict.fromkeys(ATTENTION, "b14c192h6tfrs"),
    **dict.fromkeys(LEGACY, "b14c192h6tfrs"),
    **dict.fromkeys(CUSTOM, "b14c192h6tfrs"), "mixpair": "b14c192h6tfrs",
    "pruned": "b14c192h6tfrs", "prunednb": "b10c384h6nbttflrs",
    "norope": "b14c192h6tfrs",
    "c128odd": "b4c256h4nbttflrs", "c96plain": "b8c96h3tfrs",
    "c96mix": "b2b10c96h3tfrs", "c384b5": "b5c384h6nbttflrs",
    "c384b7": "b7c384h6nbttflrs", "c768b9": "b9c768h12nbttflrs",
    "c768b14": "b14c768h12nbt3tflrs", "c1024b15": "b15c1024h16nbt3tflrs",
    "deep": "b45c384h12tflrs", "plain512": "b30c512h16tflrs",
}


def configure(name, preset):
    cfg = modelconfigs.base_config_of_name[preset]
    if name == "sw16":
        # Preserve the 16-wide heads and use the SwiGLU version supported by CUDA.
        cfg["block_kind"] = [[a, "ffnsg" if b == "ffng" else b] for a, b in cfg["block_kind"]]
    elif name == "h64":
        cfg.update(transformer_heads=3, transformer_kv_heads=3, block_kind=cfg["block_kind"][:8])
    elif name in ATTENTION:
        width, q, kv, vdim = ATTENTION[name]
        cfg.update(trunk_num_channels=width, mid_num_channels=width, transformer_ffn_channels=width * 8 // 3,
                   transformer_heads=q, transformer_kv_heads=kv, attention_query_head_dim=32,
                   attention_value_head_dim=vdim, learnable_rope=name == "mqa", block_kind=cfg["block_kind"][:8])
    elif name == "legacy512":
        # b14c512h8nbttflrs in v1.19.0 uses this exact 14-block prefix.
        cfg["block_kind"] = cfg["block_kind"][:14]
    elif name in LEGACY:
        depth, width, hidden, pool, value = LEGACY[name]
        cfg.update(trunk_num_channels=width, mid_num_channels=width, transformer_ffn_channels=hidden,
                   transformer_heads=width // 32, transformer_kv_heads=width // 32,
                   gpool_num_channels=pool, p1_num_channels=pool, g1_num_channels=pool,
                   v1_num_channels=value, sbv2_num_channels=value, v2_size=value,
                   block_kind=[part for i in range(1, depth + 1)
                               for part in [[f"attn{i}", "attnrope"], [f"ffn{i}", "ffnsg"]]])
    elif name in CUSTOM:
        width, ffn = CUSTOM[name]
        cfg.update(trunk_num_channels=width, mid_num_channels=width, transformer_ffn_channels=ffn,
                   transformer_heads=width // 32, transformer_kv_heads=width // 32,
                   block_kind=cfg["block_kind"][:4 if width >= 800 or ffn >= 8192 else 8])
    elif name == "mixpair":
        cfg["block_kind"] = [
            ["attn1", "attnrope"], ["ffn1", "ffnsg"], ["attn2", "attnrope"], ["ffn2", "ffnsg"],
            ["conv3", "regular"], ["attn4", "attnrope"], ["ffn4", "ffnsg"],
            ["attn5", "attnrope"], ["ffn5", "ffnsg"],
        ]
    elif name == "c128odd":
        cfg.update(transformer_ffn_channels=336)
    elif name == "norope" or name.startswith("pruned"):
        original = Model.initialize

        def initialize(self):
            original(self)
            if name == "norope":
                for block in self.modules():
                    if isinstance(block, TransformerAttentionBlock):
                        block.use_rope = block.learnable_rope = False
                return
            # The upstream pruner can export different FFN widths in the same trunk.
            ffn = [b for b in self.modules() if isinstance(b, TransformerFFNBlock)]
            with torch.no_grad():
                for b in ffn[1::2]:
                    b.ffn_linear1.weight[320:].zero_()
                    b.ffn_linear_gate.weight[320:].zero_()
                    b.ffn_linear2.weight[:, 320:].zero_()

        Model.initialize = initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=PRESETS)
    parser.add_argument("output", type=Path, help="new .bin.gz file")
    args = parser.parse_args()
    preset = PRESETS[args.name]
    configure(args.name, preset)
    config = preset + "-fson-silu-rsnh"
    random.seed(39901)
    np.random.seed(39901)
    torch.manual_seed(39901)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        exporter = TRAIN / "export_model_pytorch.py"
        sys.argv = [str(exporter), "-export-random-initialized-model", config, "-export-dir", tmp,
                    "-filename-prefix", args.name, "-model-name", "synthetic-" + config]
        if args.name.startswith("pruned"):
            sys.argv.append("-prune-dead-ffn-channels")
        try:
            runpy.run_path(str(exporter), run_name="__main__")
        finally:
            # Close the exporter log before cleaning the directory on Windows.
            logging.shutdown()
        with (Path(tmp) / (args.name + ".bin")).open("rb") as src, gzip.open(args.output, "xb", 1) as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)


if __name__ == "__main__":
    main()
