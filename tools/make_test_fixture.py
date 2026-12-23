#!/usr/bin/env python3
"""Create the tiny random model used by the unit tests.

It has the same architecture as the real models (including fewer key/value
heads than query heads) but is a few hundred kilobytes, so it lives in git and
the tests run without downloading anything.

Usage:
  python tools/make_test_fixture.py        # rewrites tests/fixtures/tiny/
  python tools/make_test_fixture.py --q8   # rewrites tests/fixtures/tiny-q8/
  python tools/make_test_fixture.py --q4   # rewrites tests/fixtures/tiny-q4/

The Q8_0 fixture needs layer sizes that are multiples of 32 (the block size),
so it is a separate tiny model (hidden 64, intermediate 160).
"""
import argparse
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import export_weights as ew

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT = FIXTURES / "tiny"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--q4", action="store_true")
    a = ap.parse_args()
    q8, q4 = a.q8, a.q4
    torch.manual_seed(0)
    sizes = dict(hidden_size=64, intermediate_size=160, num_attention_heads=4) if q8 or q4 else \
        dict(hidden_size=48, intermediate_size=112, num_attention_heads=6)
    cfg = LlamaConfig(
        vocab_size=320, num_hidden_layers=3, num_key_value_heads=2, max_position_embeddings=128,
        rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, **sizes,
    )
    model = LlamaForCausalLM(cfg).eval()
    # Default init is tiny (std 0.02) and norm weights are all 1, which would
    # hide bugs. Use larger random values everywhere.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / (p.shape[1] ** 0.5))
    ew.check_supported(cfg)

    gen = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, cfg.vocab_size, (n,), generator=gen).tolist() for n in (1, 5, 17)]

    if q8 or q4:
        # Export float32 to a temporary directory, then convert it exactly as
        # real models are converted (tools/convert_model.py --q8).
        import subprocess, sys
        with tempfile.TemporaryDirectory() as tmp:
            ew.export_model(model, Path(tmp))
            ew.export_reference(model, prompts, Path(tmp))
            out = FIXTURES / ("tiny-q4" if q4 else "tiny-q8")
            subprocess.run([sys.executable, str(Path(__file__).parent / "convert_model.py"),
                            "--in", tmp, "--out", str(out), "--q4" if q4 else "--q8"], check=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ew.export_model(model, OUT)
    ew.export_reference(model, prompts, OUT)


if __name__ == "__main__":
    main()
