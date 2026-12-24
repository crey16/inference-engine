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
import mmap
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
DTYPE_Q8_0 = 3
DTYPE_Q4_0 = 4
Q8_BLOCK = 32

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village by the sea,",
]
GREEDY_NEW_TOKENS = 32


def np_roundf(v: np.ndarray) -> np.ndarray:
    """C's roundf (halves away from zero), elementwise, without the
    0.49999997 + 0.5 trap of floor(v + 0.5). Same as llama.cpp's gguf-py."""
    a = np.abs(v)
    floored = np.floor(a)
    return np.sign(v) * (floored + np.floor(2 * (a - floored)))


class Q8Tensor:
    """A weight matrix quantized to Q8_0 (see docs/int8.md): for each run of 32
    values, a float16 scale d = max|w| / 127 and 32 int8 values round(w / d).
    Same rule and byte layout as llama.cpp's Q8_0, so the C++ quantizer and
    this one agree bit for bit."""

    def __init__(self, arr: np.ndarray):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] % Q8_BLOCK:
            raise ValueError(f"Q8_0 needs a 2-D tensor with rows a multiple of 32, got {arr.shape}")
        self.shape = arr.shape
        self.ndim = 2
        blocks = arr.reshape(-1, Q8_BLOCK)
        d = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(127)
        with np.errstate(divide="ignore"):
            inv = np.where(d == 0, np.float32(0), np.float32(1) / d).astype(np.float32)
        self.q = np_roundf(blocks * inv).astype(np.int8)
        self.d = d.astype(np.float16)
        self.nbytes = self.q.shape[0] * (2 + Q8_BLOCK)

    def tobytes(self) -> bytes:
        rows = np.concatenate([self.d.astype("<f2").view(np.uint8), self.q.view(np.uint8)], axis=1)
        return rows.tobytes()

    def dequantize(self) -> np.ndarray:
        return (self.q.astype(np.float32) * self.d.astype(np.float32)).reshape(self.shape)


class Q4Tensor:
    """A weight matrix quantized to Q4_0 (docs/int4.md), llama.cpp's rule and
    layout: per 32 values, d = (value with the largest |w|) / -8 as float16,
    and v = min(15, trunc(w / d + 8.5)); byte j holds value j (low 4 bits)
    and value j + 16 (high 4 bits). Weight = d * (v - 8)."""

    def __init__(self, arr: np.ndarray):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] % Q8_BLOCK:
            raise ValueError(f"Q4_0 needs a 2-D tensor with rows a multiple of 32, got {arr.shape}")
        self.shape = arr.shape
        self.ndim = 2
        blocks = arr.reshape(-1, Q8_BLOCK)
        idx = np.abs(blocks).argmax(axis=1)  # first index of the largest |w|, as in C
        mx = blocks[np.arange(len(blocks)), idx][:, None]
        d = (mx / np.float32(-8)).astype(np.float32)
        with np.errstate(divide="ignore"):
            inv = np.where(d == 0, np.float32(0), np.float32(1) / d).astype(np.float32)
        v = np.trunc(blocks * inv + np.float32(8.5)).astype(np.int32)  # (int8_t) cast truncates
        self.v = np.minimum(15, v).astype(np.uint8)
        self.d = d.astype(np.float16)
        self.nbytes = self.v.shape[0] * (2 + Q8_BLOCK // 2)

    def tobytes(self) -> bytes:
        packed = (self.v[:, :16] | (self.v[:, 16:] << 4)).astype(np.uint8)
        rows = np.concatenate([self.d.astype("<f2").view(np.uint8), packed], axis=1)
        return rows.tobytes()

    def dequantize(self) -> np.ndarray:
        return ((self.v.astype(np.float32) - 8) * self.d.astype(np.float32)).reshape(self.shape)


class StoredAs:
    """A weight matrix to be stored as float16, Q8_0 or Q4_0. Converted only
    while it is written, so a large model never needs a second copy in memory."""

    def __init__(self, arr: np.ndarray, dtype: int):
        self.arr = arr
        self.dtype = dtype
        self.shape = arr.shape
        self.ndim = arr.ndim
        if dtype == DTYPE_F16:
            self.nbytes = arr.size * 2
        else:
            if arr.ndim != 2 or arr.shape[1] % Q8_BLOCK:
                raise ValueError(f"needs a 2-D tensor with rows a multiple of 32, got {arr.shape}")
            self.nbytes = arr.size // Q8_BLOCK * (2 + (Q8_BLOCK if dtype == DTYPE_Q8_0 else Q8_BLOCK // 2))

    def tobytes(self) -> bytes:
        if self.dtype == DTYPE_F16:
            return self.arr.astype("<f2").tobytes()
        return (Q8Tensor if self.dtype == DTYPE_Q8_0 else Q4Tensor)(self.arr).tobytes()


def dequantize_q4_0(raw: np.ndarray, shape) -> np.ndarray:
    blocks = raw.reshape(-1, 2 + Q8_BLOCK // 2)
    d = blocks[:, :2].copy().view("<f2").astype(np.float32)
    packed = blocks[:, 2:]
    v = np.concatenate([packed & 0x0F, packed >> 4], axis=1).astype(np.float32)
    return ((v - 8) * d).reshape(shape)


def dequantize_q8_0(raw: np.ndarray, shape) -> np.ndarray:
    blocks = raw.reshape(-1, 2 + Q8_BLOCK)
    d = blocks[:, :2].copy().view("<f2").astype(np.float32)
    q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(shape)


def write_container(path: Path, config_bytes: bytes, tensors: dict) -> None:
    """Write header, tensor table, then aligned tensor data."""
    entries = []
    for name, arr in tensors.items():
        if isinstance(arr, StoredAs):
            dtype = arr.dtype
        elif arr.dtype == np.float32:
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
            if isinstance(arr, StoredAs):
                data = arr.tobytes()
                if len(data) != arr.nbytes:
                    raise RuntimeError(f"wrote {len(data)} bytes, expected {arr.nbytes}")
                f.write(data)
            else:
                f.write(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes())


def read_config(path: Path) -> bytes:
    with open(path, "rb") as f:
        head = f.read(12)
        return f.read(struct.unpack_from("<I", head, 8)[0])


def read_container(path: Path):
    """Inverse of write_container: returns (config_bytes, {name: numpy array}).
    Q8_0 and Q4_0 tensors come back dequantized to float32."""
    return read_config(path), dict(iter_container(path))


def iter_container(path: Path):
    """Yields (name, numpy array) one tensor at a time. The file is
    memory-mapped: the arrays are views of it, read from disk when used, so a
    model larger than the free memory can be processed."""
    with open(path, "rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a model file")
    pos = 8
    (config_len,) = struct.unpack_from("<I", data, pos); pos += 4
    pos += config_len
    (count,) = struct.unpack_from("<I", data, pos); pos += 4
    for _ in range(count):
        (name_len,) = struct.unpack_from("<I", data, pos); pos += 4
        name = data[pos:pos + name_len].decode("utf-8"); pos += name_len
        dtype, ndim = struct.unpack_from("<II", data, pos); pos += 8
        shape = struct.unpack_from(f"<{ndim}Q", data, pos); pos += 8 * ndim
        offset, nbytes = struct.unpack_from("<QQ", data, pos); pos += 16
        if dtype in (DTYPE_Q8_0, DTYPE_Q4_0):
            raw = np.frombuffer(data, np.uint8, nbytes, offset)
            yield name, (dequantize_q8_0 if dtype == DTYPE_Q8_0 else dequantize_q4_0)(raw, shape)
            continue
        np_dtype = {DTYPE_F32: np.dtype("<f4"), DTYPE_I32: np.dtype("<i4"),
                    DTYPE_F16: np.dtype("<f2")}[dtype]
        yield name, np.frombuffer(data, np_dtype, nbytes // np_dtype.itemsize,
                                  offset).reshape(shape)


def load_model(path: Path):
    """Load a model.bin back into a Hugging Face LlamaForCausalLM (float32).

    Used to produce reference outputs for exactly the weights the C++ tests use,
    independent of how (or with which library versions) the file was made."""
    from transformers import LlamaConfig, LlamaForCausalLM

    config_bytes = read_config(path)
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
    # Copied one tensor at a time, so only one full model is in memory.
    params = model.state_dict()
    missing, unexpected = set(params), []
    with torch.no_grad():
        for k, v in iter_container(path):
            if k not in params:
                unexpected.append(k)
                continue
            if tuple(params[k].shape) != tuple(v.shape):
                raise ValueError(f"{path}: {k} has shape {v.shape}, expected {tuple(params[k].shape)}")
            params[k].copy_(torch.from_numpy(v.astype(np.float32)))
            missing.discard(k)
    allowed_missing = {"lm_head.weight"} if tied else set()
    if missing - allowed_missing or unexpected:
        raise ValueError(f"{path}: missing {missing}, unexpected {unexpected}")
    if tied:
        model.tie_weights()
    return model


def fake_quantize_q8_0(x: torch.Tensor) -> torch.Tensor:
    """Quantize and dequantize along the last dimension in blocks of 32, with
    exactly the engine's rule for layer inputs (float32 math, roundf, float16
    scale). Used to make PyTorch compute what the engine computes for Q8_0."""
    shape = x.shape
    b = x.to(torch.float32).reshape(-1, Q8_BLOCK)
    d = b.abs().amax(dim=1, keepdim=True) / 127.0
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    v = b * inv
    a = v.abs()
    fl = torch.floor(a)
    q = torch.sign(v) * (fl + torch.floor(2 * (a - fl)))
    return (q * d.half().float()).reshape(shape)


Q4_KEEP_Q8 = {"model.embed_tokens.weight", "lm_head.weight"}


def quantize_model_q4_0(model) -> None:
    """As quantize_model_q8_0, but weight matrices take their Q4_0 values
    (the embedding / output table its Q8_0 values). Inputs to every linear
    layer are still quantized to Q8_0, as the engine does."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:
                q = Q8Tensor if name in Q4_KEEP_Q8 else Q4Tensor
                p.copy_(torch.from_numpy(q(p.detach().numpy()).dequantize()))
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_pre_hook(lambda _m, args: (fake_quantize_q8_0(args[0]),))


def quantize_model_q8_0(model) -> None:
    """Make a float32 model compute what the engine computes with Q8_0 weights:
    every weight matrix becomes its dequantized Q8_0 value, and every linear
    layer's input is quantized the same way first (a forward pre-hook). The
    embedding lookup uses the dequantized table without input quantization."""
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.copy_(torch.from_numpy(Q8Tensor(p.detach().numpy()).dequantize()))
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_pre_hook(lambda _m, args: (fake_quantize_q8_0(args[0]),))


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


def export_model(model, out_dir: Path, f16: bool = False, q8: bool = False, q4: bool = False,
                 values: dict = None) -> None:
    """Stores the model's weights, or for names in `values` those arrays.
    With f16, weight matrices (2-D tensors) are stored as float16; with q8,
    as Q8_0; with q4, as Q4_0 except the embedding table (also the output
    layer when tied), which stays Q8_0. Norm weights stay float32."""
    cfg = model.config
    tied = is_tied(model)
    tensors = {}
    for name, param in model.state_dict().items():
        if name == "lm_head.weight" and tied:
            continue  # same data as model.embed_tokens.weight
        arr = param.detach().to(torch.float32).cpu().numpy()
        if values is not None and name in values:
            arr = values[name]
        if q4 and arr.ndim == 2:
            tensors[name] = StoredAs(arr, DTYPE_Q8_0 if name in Q4_KEEP_Q8 else DTYPE_Q4_0)
        elif q8 and arr.ndim == 2:
            tensors[name] = StoredAs(arr, DTYPE_Q8_0)
        else:
            tensors[name] = StoredAs(arr, DTYPE_F16) if f16 and arr.ndim == 2 else arr
    write_container(out_dir / "model.bin", pack_config(cfg, tied), tensors)
    total = sum(int(np.prod(t.shape)) for t in tensors.values())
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
