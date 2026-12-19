#!/usr/bin/env python3
"""Create the tiny random model used by the unit tests.

It has the same architecture as the real models (including fewer key/value
heads than query heads) but is a few hundred kilobytes, so it lives in git and
the tests run without downloading anything.

Usage:
  python tools/make_test_fixture.py        # rewrites tests/fixtures/tiny/
"""
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import export_weights as ew

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tiny"


def main() -> None:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=320, hidden_size=48, intermediate_size=112, num_hidden_layers=3,
        num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=128,
        rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2,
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

    OUT.mkdir(parents=True, exist_ok=True)
    ew.export_model(model, OUT)
    ew.export_reference(model, prompts, OUT)


if __name__ == "__main__":
    main()
