#!/usr/bin/env bash
# Benchmark this engine against llama.cpp on an NVIDIA GPU, under matching
# conditions: float16 weights, float32 KV cache, everything on the GPU, the same
# prompt length and context. The two programs take turns, because the clock and
# the desktop's own GPU use drift; the ranges show how much.
#
# Needs: ./build-cuda/engine, llama.cpp built with -DGGML_CUDA=ON, and a float16
# GGUF of the same model (docs/benchmarks.md, "Making the GGUF", --outtype f16).
#
# Usage: tools/bench_cuda.sh <engine model dir> <gguf> [prompt] [gen] [rounds]
#   LLAMA_BENCH=path/to/llama-bench (default ~/llama.cpp/build/bin/llama-bench)
set -euo pipefail
MODEL="$1"; GGUF="$2"; PROMPT="${3:-512}"; GEN="${4:-128}"; ROUNDS="${5:-3}"
BENCH="${LLAMA_BENCH:-$HOME/llama.cpp/build/bin/llama-bench}"
LLAMA=("$BENCH" -m "$GGUF" -ngl 99 -ctk f32 -ctv f32 -r 3 -o jsonl)
OUT="$(mktemp)"; trap 'rm -f "$OUT"' EXIT

llama() {  # name, then llama-bench arguments
    local name="$1"; shift
    "${LLAMA[@]}" "$@" 2>/dev/null | python3 -c '
import sys, json
for line in sys.stdin:
    if line.startswith("{"):
        r = json.loads(line)
        print(sys.argv[1], "prefill" if r["n_prompt"] else "decode", r["avg_ts"])
' "$name" >> "$OUT"
}

for _ in $(seq "$ROUNDS"); do
    ./build-cuda/engine bench "$MODEL" --prompt "$PROMPT" --gen "$GEN" --device cuda | tail -1 |
        sed -E 's/.*prefill +([0-9.]+).*decode +([0-9.]+).*/this-engine prefill \1\nthis-engine decode \2/' >> "$OUT"
    for fa in 0 1; do  # without and with flash attention, its fused attention kernel
        llama "llama.cpp-fa$fa" -fa "$fa" -p "$PROMPT" -n 0
        llama "llama.cpp-fa$fa" -fa "$fa" -p 0 -n "$GEN" -d "$PROMPT"
    done
done
python3 - "$OUT" "$MODEL" "$PROMPT" "$GEN" <<'REPORT'
import sys, collections, statistics
runs = collections.defaultdict(list)
for line in open(sys.argv[1]):
    name, kind, value = line.split()
    runs[kind, name].append(float(value))
print(f"{sys.argv[2]}: {sys.argv[3]}-token prompt, {sys.argv[4]} generated, tokens/s: median (range)")
for (kind, name), v in sorted(runs.items(), reverse=True):
    print(f"  {kind:8}{name:15}{statistics.median(v):9.1f}  ({min(v):.1f} - {max(v):.1f}, {len(v)} rounds)")
REPORT
