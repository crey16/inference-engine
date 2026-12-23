#!/usr/bin/env python3
"""Convert an exported model directory to float16 weights.

Reads <in>/model.bin (float32), rounds every weight matrix to float16, and
writes <out>/model.bin with float16 matrices (norm weights stay float32), plus
a new <out>/reference.bin computed by PyTorch from the ROUNDED weights with
float32 arithmetic. That is exactly what the engine computes, so `engine
verify` can hold float16 models to the same tolerance as float32 ones.
tokenizer.bin and tokenizer/ are copied. No download is needed.

Usage:
  python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-f16
  python tools/convert_model.py --in tests/fixtures/tiny --out tests/fixtures/tiny-f16
"""
import argparse
import shutil
from pathlib import Path

import torch

import export_weights as ew


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    model = ew.load_model(args.src / "model.bin")
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.copy_(p.half().float())  # round to the nearest float16
    _, ref = ew.read_container(args.src / "reference.bin")
    prompts = []
    while f"prompt{len(prompts)}/input_ids" in ref:
        prompts.append(ref[f"prompt{len(prompts)}/input_ids"].tolist())

    args.out.mkdir(parents=True, exist_ok=True)
    ew.export_model(model, args.out, f16=True)
    ew.export_reference(model, prompts, args.out)
    if (args.src / "tokenizer.bin").exists():
        shutil.copy(args.src / "tokenizer.bin", args.out / "tokenizer.bin")
    if (args.src / "tokenizer").is_dir():
        shutil.copytree(args.src / "tokenizer", args.out / "tokenizer", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
