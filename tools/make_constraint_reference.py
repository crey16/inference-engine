#!/usr/bin/env python3
"""Reference outputs for constrained generation (choose one of a list).

Runs Hugging Face `generate(..., prefix_allowed_tokens_fn=...)` with greedy
decoding, using a token trie over the choices: at each step only tokens that
continue some choice are allowed, and end-of-text is allowed where a choice is
complete. The C++ engine must pick the same tokens.

The models are loaded from the engine's own model.bin files (load_model), so
the reference uses exactly the weights the C++ tests use.

Usage:
  python tools/make_constraint_reference.py           # tiny model (always)
                                                      # + SmolLM2-135M if models/smollm2-135m exists
Writes:
  tests/fixtures/tiny/constraint_cases.tsv
  tests/fixtures/smollm2-135m-constraint.tsv
"""
from pathlib import Path

import numpy as np
import torch

import export_weights as ew

ROOT = Path(__file__).resolve().parent.parent


def build_trie(choices):
    """Nested dicts: token id -> child; key None marks the end of a choice (its index)."""
    root = {}
    for index, ids in enumerate(choices):
        node = root
        for t in ids:
            node = node.setdefault(t, {})
        node[None] = index
    return root


@torch.no_grad()
def constrained_greedy(model, prompt_ids, choices, eos):
    """Greedy generation restricted to the choices. Returns (generated ids, choice index)."""
    trie = build_trie(choices)
    n_prompt = len(prompt_ids)

    def allowed(_batch_id, input_ids):
        node = trie
        for t in input_ids[n_prompt:].tolist():
            node = node[t]
        out = [t for t in node if t is not None]
        if None in node:
            out.append(eos)
        return out

    ids = torch.tensor([prompt_ids], dtype=torch.long)
    out = model.generate(
        ids, attention_mask=torch.ones_like(ids), do_sample=False,
        max_new_tokens=max(len(c) for c in choices) + 1,
        prefix_allowed_tokens_fn=allowed, eos_token_id=eos, pad_token_id=eos,
    )[0, n_prompt:].tolist()
    if out and out[-1] == eos:
        out = out[:-1]
    node = trie
    for t in out:
        node = node[t]
    return out, node[None]


def tiny_cases():
    model = ew.load_model(ROOT / "tests/fixtures/tiny/model.bin")
    eos = model.config.eos_token_id
    rng = np.random.default_rng(3)
    choice_sets = [
        [[10], [20], [30]],                        # single tokens
        [[40, 41], [40, 42], [43]],                # shared first token
        [[50], [50, 51], [50, 51, 52]],            # each a prefix of the next
        [[100, 101, 102, 103], [100, 101, 104], [200]],
    ]
    for _ in range(8):                             # random sets
        n = int(rng.integers(2, 6))
        s = set()
        while len(s) < n:
            length = int(rng.integers(1, 5))
            c = tuple(int(x) for x in rng.integers(3, 320, length))
            s.add(c)
        choice_sets.append([list(c) for c in sorted(s)])
    lines = ["# prompt ids\tchoices (ids, ';' between choices)\tgenerated ids\tchoice index"]
    for choices in choice_sets:
        for n_prompt in (1, 6, 15):
            prompt = [int(x) for x in rng.integers(0, 320, n_prompt)]
            out, index = constrained_greedy(model, prompt, choices, eos)
            lines.append("\t".join([
                " ".join(map(str, prompt)),
                ";".join(" ".join(map(str, c)) for c in choices),
                " ".join(map(str, out)), str(index)]))
    path = ROOT / "tests/fixtures/tiny/constraint_cases.tsv"
    path.write_text("\n".join(lines) + "\n")
    print(f"{path}: {len(lines) - 1} cases")


SMOL_CASES = [
    ("Question: Is Paris the capital of France?\nAnswer:", [" Yes", " No"]),
    ("The color of the sky on a clear day is", [" blue", " green", " red"]),
    ("Player action:", [" fold", " call", " raise 6", " raise 12"]),
    ("Bet size:", [" raise 6", " raise 60", " raise 600"]),
    ("Pick a number between 1 and 100:", [" 7", " 42", " 99"]),
    ("2 + 2 =", [" 3", " 4", " 5"]),
    ("The opposite of hot is", [" cold", " warm", " cool"]),
    ("Choose a fruit: ", ["apple", "banana", "cherry"]),
    ("def add(a, b):\n    return", [" a + b", " a - b", " a * b"]),
    ("The French word for coffee shop is", [" café", " cafe", " bistro"]),
]


def smol_cases():
    model_dir = ROOT / "models/smollm2-135m"
    if not (model_dir / "model.bin").exists():
        print("models/smollm2-135m not found; skipping the SmolLM2 cases")
        return
    from tokenizers import Tokenizer

    model = ew.load_model(model_dir / "model.bin")
    tok = Tokenizer.from_file(str(model_dir / "tokenizer/tokenizer.json"))
    eos = model.config.eos_token_id
    lines = ["# prompt (UTF-8 hex)\tchoices (hex, ',' between)\tgenerated ids\tchoice index"]
    for prompt, choices in SMOL_CASES:
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        choice_ids = [tok.encode(c, add_special_tokens=False).ids for c in choices]
        out, index = constrained_greedy(model, prompt_ids, choice_ids, eos)
        print(f"  {prompt!r} -> {choices[index]!r}")
        lines.append("\t".join([
            prompt.encode().hex(), ",".join(c.encode().hex() for c in choices),
            " ".join(map(str, out)), str(index)]))
    path = ROOT / "tests/fixtures/smollm2-135m-constraint.tsv"
    path.write_text("\n".join(lines) + "\n")
    print(f"{path}: {len(lines) - 1} cases")


if __name__ == "__main__":
    tiny_cases()
    smol_cases()
