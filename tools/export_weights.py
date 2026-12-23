#!/usr/bin/env python3
"""Export a Hugging Face Llama-architecture model into files the C++ engine reads.

Writes into --out:
  model.bin       config + every weight tensor, as float32
  reference.bin   token ids, logits and hidden states from the reference
                  implementation, used to test the C++ engine
  tokenizer/      the tokenizer files, copied for later use
  tokenizer.bin   the tokenizer in the engine's format (tools/export_tokenizer.py)

File layout is described in docs/weight-format.md.

Usage:
  python tools/export_weights.py --model HuggingFaceTB/SmolLM2-135M --out models/smollm2-135m
"""
import argparse
import struct
from pathlib import Path

import numpy as np
import torch

MAGIC = b"IENG"
VERSION = 1
ALIGN = 64          # tensor data starts on 64-byte boundaries
DTYPE_F32 = 0
DTYPE_I32 = 1
DTYPE_F16 = 2

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village by the sea,",
]
GREEDY_NEW_TOKENS = 32


def write_container(path: Path, config_bytes: bytes, tensors: dict) -> None:
    """Write header, tensor table, then aligned tensor data."""
    entries = []
    for name, arr in tensors.items():
        if arr.dtype == np.float32:
            dtype = DTYPE_F32
        elif arr.dtype == np.int32:
            dtype = DTYPE_I32
        elif arr.dtype == np.float16:
            dtype = DTYPE_F16
        else:
            raise TypeError(f"{name}: unsupported dtype {arr.dtype}")
        entries.append((name.encode("utf-8"), dtype, arr))

    # Size of everything before the data section, so offsets can be absolute.
    header_size = 4 + 4 + 4 + len(config_bytes) + 4
    for name_b, _, arr in entries:
        header_size += 4 + len(name_b) + 4 + 4 + 8 * arr.ndim + 8 + 8

    def align(n: int) -> int:
        return (n + ALIGN - 1) // ALIGN * ALIGN

    offsets = []
    cursor = align(header_size)
    for _, _, arr in entries:
        offsets.append(cursor)
        cursor = align(cursor + arr.nbytes)

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<I", len(config_bytes)))
        f.write(config_bytes)
        f.write(struct.pack("<I", len(entries)))
        for (name_b, dtype, arr), offset in zip(entries, offsets):
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<II", dtype, arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}Q", *arr.shape))
            f.write(struct.pack("<QQ", offset, arr.nbytes))
        for (_, _, arr), offset in zip(entries, offsets):
            f.write(b"\x00" * (offset - f.tell()))
            f.write(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes())


def read_container(path: Path):
    """Inverse of write_container: returns (config_bytes, {name: numpy array})."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a model file")
    pos = 8
    (config_len,) = struct.unpack_from("<I", data, pos); pos += 4
    config_bytes = data[pos:pos + config_len]; pos += config_len
    (count,) = struct.unpack_from("<I", data, pos); pos += 4
    tensors = {}
    for _ in range(count):
        (name_len,) = struct.unpack_from("<I", data, pos); pos += 4
        name = data[pos:pos + name_len].decode("utf-8"); pos += name_len
        dtype, ndim = struct.unpack_from("<II", data, pos); pos += 8
        shape = struct.unpack_from(f"<{ndim}Q", data, pos); pos += 8 * ndim
        offset, nbytes = struct.unpack_from("<QQ", data, pos); pos += 16
        np_dtype = {DTYPE_F32: np.dtype("<f4"), DTYPE_I32: np.dtype("<i4"),
                    DTYPE_F16: np.dtype("<f2")}[dtype]
        tensors[name] = np.frombuffer(data, np_dtype, nbytes // np_dtype.itemsize,
                                      offset).reshape(shape)
    return config_bytes, tensors


def load_model(path: Path):
    """Load a model.bin back into a Hugging Face LlamaForCausalLM (float32).

    Used to produce reference outputs for exactly the weights the C++ tests use,
    independent of how (or with which library versions) the file was made."""
    from transformers import LlamaConfig, LlamaForCausalLM

    config_bytes, tensors = read_container(path)
    (vocab, hidden, layers, heads, kv_heads, inter, max_pos, eps, theta, bos, eos,
     tied) = struct.unpack("<7I2f3I", config_bytes)
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=hidden, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads, intermediate_size=inter,
        max_position_embeddings=max_pos, rms_norm_eps=eps, rope_theta=theta,
        bos_token_id=bos, eos_token_id=eos, tie_word_embeddings=bool(tied),
    )
    model = LlamaForCausalLM(cfg).eval()
    # float16 tensors are widened to float32: PyTorch then computes exactly
    # what the engine computes (float16 weights, float32 arithmetic).
    state = {k: torch.from_numpy(v.astype(np.float32)) for k, v in tensors.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"lm_head.weight"} if tied else set()
    if set(missing) - allowed_missing or unexpected:
        raise ValueError(f"{path}: missing {missing}, unexpected {unexpected}")
    if tied:
        model.tie_weights()
    return model


def rope_settings(cfg):
    """Return (theta, type). The field moved between transformers versions."""
    params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    theta = params.get("rope_theta", getattr(cfg, "rope_theta", 10000.0))
    return float(theta), params.get("rope_type", "default")


def is_tied(model) -> bool:
    """True if the output layer shares its weights with the token embedding."""
    sd = model.state_dict()
    return torch.equal(sd["lm_head.weight"], sd["model.embed_tokens.weight"])


def pack_config(cfg, tied: bool) -> bytes:
    """Fixed 48-byte config block. Must match ModelConfig in src/weights.h."""
    n_kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    return struct.pack(
        "<7I2f3I",
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        n_kv_heads,
        cfg.intermediate_size,
        cfg.max_position_embeddings,
        float(cfg.rms_norm_eps),
        rope_settings(cfg)[0],
        cfg.bos_token_id if cfg.bos_token_id is not None else 0,
        cfg.eos_token_id if cfg.eos_token_id is not None else 0,
        1 if tied else 0,
    )


def check_supported(cfg) -> None:
    """Fail loudly on anything the C++ engine does not implement."""
    problems = []
    if cfg.model_type != "llama":
        problems.append(f"model_type is {cfg.model_type!r}, expected 'llama'")
    if getattr(cfg, "hidden_act", "silu") != "silu":
        problems.append(f"hidden_act is {cfg.hidden_act!r}, expected 'silu'")
    if getattr(cfg, "attention_bias", False):
        problems.append("attention layers have bias terms")
    if getattr(cfg, "mlp_bias", False):
        problems.append("MLP layers have bias terms")
    if rope_settings(cfg)[1] != "default":
        problems.append(f"rope_type is {rope_settings(cfg)[1]!r}, expected 'default'")
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim and head_dim * cfg.num_attention_heads != cfg.hidden_size:
        problems.append("head_dim * num_attention_heads != hidden_size")
    if problems:
        raise SystemExit("Unsupported model:\n  " + "\n  ".join(problems))


def export_model(model, out_dir: Path, f16: bool = False) -> None:
    """With f16, weight matrices (2-D tensors) are stored as float16; norm
    weights stay float32 (they are tiny and sensitive)."""
    cfg = model.config
    tied = is_tied(model)
    tensors = {}
    for name, param in model.state_dict().items():
        if name == "lm_head.weight" and tied:
            continue  # same data as model.embed_tokens.weight
        arr = param.detach().to(torch.float32).cpu().numpy()
        tensors[name] = arr.astype(np.float16) if f16 and arr.ndim == 2 else arr
    write_container(out_dir / "model.bin", pack_config(cfg, tied), tensors)
    total = sum(t.size for t in tensors.values())
    print(f"model.bin: {len(tensors)} tensors, {total / 1e6:.1f}M parameters")


@torch.no_grad()
def export_reference(model, prompts_ids: list, out_dir: Path) -> None:
    """prompts_ids: one list of token ids per prompt."""
    tensors = {}
    for i, prompt_ids in enumerate(prompts_ids):
        ids = torch.tensor([prompt_ids], dtype=torch.long)
        # Capture each layer's output with hooks. (output_hidden_states is not
        # used because whether its last entry includes the final norm differs
        # between transformers versions.)
        captured = []
        hooks = []
        if i == 0:
            def grab(_module, _inputs, output):
                captured.append(output[0] if isinstance(output, tuple) else output)
            hooks.append(model.model.embed_tokens.register_forward_hook(grab))
            hooks += [layer.register_forward_hook(grab) for layer in model.model.layers]
        out = model(ids)
        for hook in hooks:
            hook.remove()

        tensors[f"prompt{i}/input_ids"] = ids[0].numpy().astype(np.int32)
        # Logits for every position: shape [tokens, vocab].
        tensors[f"prompt{i}/logits"] = out.logits[0].to(torch.float32).numpy()
        # hidden/0 is the embedding output; hidden/k is the output of layer
        # k-1. The last one is BEFORE the final norm.
        for k, h in enumerate(captured):
            tensors[f"prompt0/hidden/{k}"] = h[0].to(torch.float32).numpy()

        # Plain greedy decoding with no cache: recompute everything each step.
        gen = ids
        for _ in range(GREEDY_NEW_TOKENS):
            next_id = model(gen).logits[0, -1].argmax()
            gen = torch.cat([gen, next_id.view(1, 1)], dim=1)
        tensors[f"prompt{i}/greedy_ids"] = gen[0].numpy().astype(np.int32)

    write_container(out_dir / "reference.bin", b"", tensors)
    print(f"reference.bin: {len(prompts_ids)} prompts, {len(tensors)} tensors")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    check_supported(model.config)

    export_model(model, args.out)
    export_reference(model, [tokenizer(p)["input_ids"] for p in PROMPTS], args.out)
    tokenizer.save_pretrained(args.out / "tokenizer")
    # Keep the model's ORIGINAL tokenizer.json. transformers 5 re-creates
    # SmolLM2's tokenizer as a plain GPT-2 tokenizer and drops its "Digits"
    # pre-tokenizer step when saving, which changes the ids of text with
    # numbers (found 2026-12-23).
    import shutil
    from huggingface_hub import hf_hub_download
    shutil.copy(hf_hub_download(args.model, "tokenizer.json"), args.out / "tokenizer" / "tokenizer.json")

    import export_tokenizer
    tok_json = args.out / "tokenizer" / "tokenizer.json"
    t = export_tokenizer.load(tok_json)
    export_tokenizer.write_bin(args.out / "tokenizer.bin", *export_tokenizer.convert(t),
                               export_tokenizer.split_digits(t))

    for i, prompt in enumerate(PROMPTS):
        print(f"prompt{i}: {prompt!r} -> {tokenizer(prompt)['input_ids']}")


if __name__ == "__main__":
    main()
