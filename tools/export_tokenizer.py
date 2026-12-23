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
FLAG_SPLIT_DIGITS = 1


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
    split_digits(t)  # raises if the pre-tokenizer is not supported
    if t.get("normalizer"):
        raise SystemExit("tokenizers with a normalizer are not supported")
    if model.get("byte_fallback") or model.get("ignore_merges") or model.get("unk_token"):
        raise SystemExit("byte_fallback / ignore_merges / unk_token are not supported")
    for a in t["added_tokens"]:
        if a["lstrip"] or a["rstrip"] or a["single_word"] or a["normalized"]:
            raise SystemExit(f"unsupported added-token options: {a}")
    return t


def split_digits(t) -> bool:
    """True if the pre-tokenizer isolates every digit before the GPT-2 split.

    Supported: ByteLevel alone (SmolLM2 base), or Sequence[Digits(individual),
    ByteLevel] (SmolLM2-Instruct)."""
    pre = t["pre_tokenizer"]
    parts = pre["pretokenizers"] if pre and pre["type"] == "Sequence" else [pre]
    digits = False
    if len(parts) == 2 and parts[0] and parts[0]["type"] == "Digits":
        if not parts[0].get("individual_digits"):
            raise SystemExit("Digits pre-tokenizer without individual_digits is not supported")
        digits = True
        parts = parts[1:]
    byte_level = parts[0] if len(parts) == 1 else None
    if not (byte_level and byte_level["type"] == "ByteLevel"
            and byte_level.get("use_regex", True) and not byte_level.get("add_prefix_space")):
        raise SystemExit(f"unsupported pre-tokenizer {pre!r}")
    return digits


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


def write_bin(path: Path, tokens, merges, special, split_digits: bool = False) -> None:
    # Version 1 has no flags. Version 2 adds a flags word (bit 0: split digits);
    # it is only written when a flag is set, so version 1 files stay unchanged.
    if split_digits:
        out = bytearray(MAGIC + struct.pack("<II", 2, FLAG_SPLIT_DIGITS))
    else:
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


# Numbers of all kinds next to spaces and newlines: the inputs where splitting
# digits first changes the result (SmolLM2-Instruct).
DIGIT_ALPHABET = list("0123456789") * 3 + list("  \n\t.,-$%abxyz") + [
    "²", "½", "٣", "١", "௧", "Ⅻ", "１", "\u00a0", "  ", " \n"]


def digit_cases(n: int, seed: int = 1) -> list:
    rng = random.Random(seed)
    return ["".join(rng.choice(DIGIT_ALPHABET) for _ in range(rng.randint(1, 30))) for _ in range(n)]


def random_cases(n: int, seed: int = 0) -> list:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 60))) for _ in range(n)]


def write_cases(path: Path, tokenizer_json: Path, extra_texts: list, n_digit: int = 0) -> int:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    texts = HAND_CASES + extra_texts + random_cases(400) + digit_cases(n_digit)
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
    ap.add_argument("--digit-cases", type=int, default=0,
                    help="add this many random number-heavy cases")
    args = ap.parse_args()

    tj = args.tokenizer / "tokenizer.json"
    t = load(tj)
    tokens, merges, special = convert(t)
    write_bin(args.out, tokens, merges, special, split_digits(t))
    print(f"{args.out}: {len(tokens)} tokens, {len(merges)} merges, {len(special)} special, "
          f"split digits: {split_digits(t)}")

    if args.cases:
        # Real-world text too: this repo's own docs and source.
        root = Path(__file__).resolve().parent.parent
        extra = [p.read_text(encoding="utf-8") for p in
                 [root / "README.md", root / "docs/forward-pass.md", root / "src/ops.cpp"]]
        n = write_cases(args.cases, tj, extra, args.digit_cases)
        print(f"{args.cases}: {n} cases")


if __name__ == "__main__":
    main()
