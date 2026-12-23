#!/usr/bin/env python3
"""Test cases for the chat format, from Hugging Face's apply_chat_template.

For each conversation it records the text the template produces and its token
ids, using SmolLM2-1.7B-Instruct's tokenizer (from the local Hugging Face
cache, or --tokenizer DIR). The C++ format_chat() must produce the same text
and the C++ tokenizer the same ids.

Usage:
  python tools/make_chat_cases.py      # writes tests/fixtures/smollm2-instruct-chat.tsv
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONVERSATIONS = [
    ([("user", "Hello!")], True),
    ([("user", "Hello!")], False),
    ([("system", "You are a poker player."), ("user", "Your move.")], True),
    ([("user", "What is 2 + 2?"), ("assistant", "4"), ("user", "And 12 * 12?")], True),
    ([("user", "Hi"), ("assistant", "Hello! How can I help?")], False),
    ([("system", ""), ("user", "")], True),
    ([("user", "Line one\nLine two\n\n  indented\tand tabbed")], True),
    ([("user", "Café, naïve, 日本語, \U0001F600, ½ and ²")], True),
    ([("user", "Pot: 1500 chips. Stack: 98,250. Blinds 50/100.")], True),
    ([("system", "You play no-limit hold'em. Answer with one action."),
      ("user", "You hold Ah Kd on the button. Legal actions: fold, call 100, raise 300, "
               "raise 600. Your action:")], True),
    ([("user", "Text with <|im_start|> inside")], True),
    ([("assistant", "I speak first.")], True),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--out", type=Path, default=ROOT / "tests/fixtures/smollm2-instruct-chat.tsv")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    # The template comes from transformers; the ids from the model's original
    # tokenizer.json via the tokenizers library, because transformers 5 drops
    # SmolLM2's digit-splitting step (see export_weights.py).
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    raw = Tokenizer.from_file(hf_hub_download(args.tokenizer, "tokenizer.json"))
    lines = ["# messages (role:content as hex, ',' between)\tgeneration prompt (0/1)"
             "\ttemplate text (hex)\ttoken ids"]
    for messages, gen_prompt in CONVERSATIONS:
        msgs = [{"role": r, "content": c} for r, c in messages]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen_prompt)
        ids = raw.encode(text, add_special_tokens=False).ids
        lines.append("\t".join([
            ",".join(r.encode().hex() + ":" + c.encode().hex() for r, c in messages),
            "1" if gen_prompt else "0", text.encode().hex(), " ".join(map(str, ids))]))
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{args.out}: {len(lines) - 1} conversations")


if __name__ == "__main__":
    main()
