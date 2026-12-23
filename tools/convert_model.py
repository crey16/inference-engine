#!/usr/bin/env python3
"""Convert an exported model directory to float16 or 8-bit (Q8_0) weights.

Reads <in>/model.bin (float32), rounds every weight matrix to float16 (or to
Q8_0 with --q8), and writes <out>/model.bin (norm weights stay float32), plus
a new <out>/reference.bin computed by PyTorch from the ROUNDED weights. That
is exactly what the engine computes, so `engine verify` can hold converted
models to the same tolerance as float32 ones. For Q8_0 the reference also
quantizes each linear layer's input, as the engine does (docs/int8.md).
tokenizer.bin and tokenizer/ are copied. No download is needed.

Usage:
  python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-f16
  python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-q8 --q8
  python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-q4 --q4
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
    ap.add_argument("--q8", action="store_true", help="Q8_0 instead of float16")
    ap.add_argument("--q4", action="store_true", help="Q4_0 (embedding table Q8_0) instead of float16")
    args = ap.parse_args()
    quantized = args.q8 or args.q4

    model = ew.load_model(args.src / "model.bin")
    if quantized:
        original = {n: p.detach().clone() for n, p in model.named_parameters() if p.dim() == 2}
        (ew.quantize_model_q4_0 if args.q4 else ew.quantize_model_q8_0)(model)
    else:
        with torch.no_grad():
            for p in model.parameters():
                if p.dim() == 2:
                    p.copy_(p.half().float())  # round to the nearest float16
    _, ref = ew.read_container(args.src / "reference.bin")
    prompts = []
    while f"prompt{len(prompts)}/input_ids" in ref:
        prompts.append(ref[f"prompt{len(prompts)}/input_ids"].tolist())

    args.out.mkdir(parents=True, exist_ok=True)
    if quantized:
        # Quantize the ORIGINAL weights for the file, then check that reading
        # the file back gives exactly the weights the reference used.
        with torch.no_grad():
            saved = {n: p.detach().clone() for n, p in model.named_parameters() if p.dim() == 2}
            for n, p in model.named_parameters():
                if n in original:
                    p.copy_(original[n])
            ew.export_model(model, args.out, q8=args.q8, q4=args.q4)
            for n, p in model.named_parameters():
                if n in saved:
                    p.copy_(saved[n])
        _, back = ew.read_container(args.out / "model.bin")
        for n, t in back.items():
            if n in saved and not torch.equal(torch.from_numpy(t.copy()), saved[n]):
                raise RuntimeError(f"{n}: file does not hold the reference's weights")
        print("note: real 8-bit and 4-bit models are checked with `engine compare` against float32, not\n"
              "      `engine verify` (rounding to 8 or 4 bits makes logit-by-logit comparison\n"
              "      meaningless; see docs/int8.md). The tiny fixture does pass verify.")
    else:
        ew.export_model(model, args.out, f16=True)
    ew.export_reference(model, prompts, args.out)
    if (args.src / "tokenizer.bin").exists():
        shutil.copy(args.src / "tokenizer.bin", args.out / "tokenizer.bin")
    if (args.src / "tokenizer").is_dir():
        shutil.copytree(args.src / "tokenizer", args.out / "tokenizer", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
