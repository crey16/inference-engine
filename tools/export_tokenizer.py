#!/usr/bin/env python3
"""Convert a Hugging Face byte-level BPE tokenizer.json into tokenizer.bin.

The C++ engine has no JSON parser, so this writes the vocabulary and merge
rules in a small binary format (docs/tokenizer.md). Tokens are stored as their
real bytes, so the C++ side never sees GPT-2's byte-to-unicode encoding.

With --cases it also writes test cases: texts and the token ids Hugging Face
produces for them, which tests/tokenizer_test.cpp must reproduce exactly.

Usage:
  python tools/export_tokenizer.py --tokenizer models/smollm2-135m/tokenizer \
      --out models/smollm2-135m/tokenizer.bin
  python tools/export_tokenizer.py --tokenizer models/smollm2-135m/tokenizer \
      --out tests/fixtures/smollm2-tokenizer/tokenizer.bin \
      --cases tests/fixtures/smollm2-tokenizer/cases.tsv
"""
import argparse
import json
import random
import struct
from pathlib import Path

MAGIC = b"ITOK"
VERSION = 1


def bytes_to_unicode() -> dict:
    """GPT-2's table from each byte value to a printable character.

    Byte-level BPE stores tokens in JSON as strings of these characters, so
    that every possible byte has a visible, non-whitespace stand-in. We invert
    it to recover each token's real bytes.
    """
    keep = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1)))
    chars = keep[:]
    n = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + n)
            n += 1
    return dict(zip(keep, map(chr, chars)))


def load(tokenizer_json: Path):
    t = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = t["model"]
    if model["type"] != "BPE":
        raise SystemExit(f"unsupported tokenizer model {model['type']!r}")
    pre = t["pre_tokenizer"]
    if not (pre and pre["type"] == "ByteLevel" and pre.get("use_regex", True)
            and not pre.get("add_prefix_space")):
        raise SystemExit(f"unsupported pre-tokenizer {pre!r}")
    if t.get("normalizer"):
        raise SystemExit("tokenizers with a normalizer are not supported")
    if model.get("byte_fallback") or model.get("ignore_merges") or model.get("unk_token"):
        raise SystemExit("byte_fallback / ignore_merges / unk_token are not supported")
    for a in t["added_tokens"]:
        if a["lstrip"] or a["rstrip"] or a["single_word"] or a["normalized"]:
            raise SystemExit(f"unsupported added-token options: {a}")
    return t


def convert(t) -> tuple:
    """Returns (token bytes by id, merges as (left, right, merged) ids, special ids)."""
    byte_of = {c: b for b, c in bytes_to_unicode().items()}
    vocab = dict(t["model"]["vocab"])
    for a in t["added_tokens"]:
        vocab.setdefault(a["content"], a["id"])
    n = max(vocab.values()) + 1
    if sorted(vocab.values()) != list(range(n)):
        raise SystemExit("token ids are not contiguous")

    special = {a["id"] for a in t["added_tokens"]}
    tokens = [b""] * n
    for text, i in vocab.items():
        # Special tokens are matched as literal text, so store their UTF-8.
        tokens[i] = text.encode("utf-8") if i in special else bytes(byte_of[c] for c in text)

    # Some byte values have no token of their own (SmolLM2 lacks 21, mostly bytes
    # that never occur in valid UTF-8). With no unk_token, Hugging Face silently
    # drops such a byte, and the C++ encoder does the same.
    singles = {tok for i, tok in enumerate(tokens) if len(tok) == 1 and i not in special}
    missing = 256 - len(singles)
    if missing:
        print(f"note: {missing} byte values have no token and will be dropped when encoding")

    merges = []
    for m in t["model"]["merges"]:
        left, right = m.split(" ") if isinstance(m, str) else m
        merges.append((vocab[left], vocab[right], vocab[left + right]))
    return tokens, merges, sorted(special)


def write_bin(path: Path, tokens, merges, special) -> None:
    out = bytearray(MAGIC + struct.pack("<I", VERSION))
    out += struct.pack("<I", len(tokens))
    for tok in tokens:
        out += struct.pack("<I", len(tok)) + tok
    out += struct.pack("<I", len(merges))
    for left, right, merged in merges:
        out += struct.pack("<III", left, right, merged)
    out += struct.pack("<I", len(special))
    for i in special:
        out += struct.pack("<I", i)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


# Hand-picked texts, each aimed at one rule of the pre-tokenizer or BPE.
HAND_CASES = [
    "", "a", " ", "  ", "Hello world", "Hello, world!", "The capital of France is",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)\n",
    "don't I'll we've they're she'd it's I'm", "DON'T IT'S", "'s 's' 'tis", "rock'n'roll",
    "12345 3.14159 1,000,000 -42 x2 2x", "  leading", "trailing  ", "a  b   c    d",
    "tab\there", "line\nbreak", "windows\r\nline", "\n\n\nthree newlines", "end\n",
    " \n \n", "multiple   \n  mixed", "héllo naïve café", "Straße", "日本語のテキスト",
    "中文 测试", "Привет, мир!", "مرحبا بالعالم", "हिन्दी", "😀 emoji 👍🏽 family 👨‍👩‍👧",
    "non breaking", "em space", "zero​width", "Ⅻ roman ½ ² ٣",
    "<|endoftext|>", "Hello<|endoftext|>World", "<|im_start|>user\nHi<|im_end|>\n",
    "<|im_start|><|im_end|>", "<|endoftext", "< |endoftext|>", "<reponame>x<filename>y",
    "!!!???...,,,;;;", "--->>> <<<---", "a.b.c", "email@example.com", "https://x.org/a?b=c",
    "ÿÿÿ", "~`!@#$%^&*()_+-=[]{}|;':\",./<>?", "\t\t\tindent", "    def f():\n        pass",
    "a\x04b", "!\x04!", "\x04", "\x04\x04 z", chr(0x40000) + "z", "\x00null", "\x7f",
    "x" * 300, " " * 50 + "x", "ab" * 100,
]

ALPHABET = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            + list(" " * 12) + list("\n\t\r") + list(".,;:!?'\"-_()[]{}<>/@#$%^&*+=|~`")
            + list("éñüßçøåЖжλΩ日本中文한글") + ["😀", "👍🏽", " ", " ", "'s", "'t", "'re",
                                                "<|endoftext|>", "<|im_start|>"])


def random_cases(n: int, seed: int = 0) -> list:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 60))) for _ in range(n)]


def write_cases(path: Path, tokenizer_json: Path, extra_texts: list) -> int:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    texts = HAND_CASES + extra_texts + random_cases(400)
    with path.open("w", encoding="ascii") as f:
        f.write("# text (UTF-8, hex)\ttoken ids from Hugging Face tokenizers\n")
        for text in texts:
            ids = tok.encode(text).ids
            f.write(text.encode("utf-8").hex() + "\t" + " ".join(map(str, ids)) + "\n")
    return len(texts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True, type=Path,
                    help="directory containing tokenizer.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cases", type=Path, help="also write test cases here")
    args = ap.parse_args()

    tj = args.tokenizer / "tokenizer.json"
    tokens, merges, special = convert(load(tj))
    write_bin(args.out, tokens, merges, special)
    print(f"{args.out}: {len(tokens)} tokens, {len(merges)} merges, {len(special)} special")

    if args.cases:
        # Real-world text too: this repo's own docs and source.
        root = Path(__file__).resolve().parent.parent
        extra = [p.read_text(encoding="utf-8") for p in
                 [root / "README.md", root / "docs/forward-pass.md", root / "src/ops.cpp"]]
        n = write_cases(args.cases, tj, extra)
        print(f"{args.cases}: {n} cases")


if __name__ == "__main__":
    main()
