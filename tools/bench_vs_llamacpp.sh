#!/usr/bin/env bash
# Benchmark this engine against llama.cpp on the CPU, under matching conditions:
# float32 weights and KV cache, a 64-token prompt, 64 generated tokens after it.
#
# Needs: `brew install llama.cpp`, a built engine (./build/engine), the exported
# model in models/smollm2-135m, and a float32 GGUF of the same model (see
# docs/benchmarks.md, "Making the GGUF").
#
# Usage: tools/bench_vs_llamacpp.sh [threads] [gguf path] [engine model dir]
set -euo pipefail
THREADS="${1:-6}"
GGUF="${2:-models/gguf/smollm2-135m-f32.gguf}"
MODEL_DIR="${3:-models/smollm2-135m}"
COMMON=(-m "$GGUF" -ngl 0 -dev none -ctk f32 -ctv f32 -r 5 -t "$THREADS" -o jsonl)

report() {  # label, then llama-bench arguments
    local label="$1"; shift
    llama-bench "${COMMON[@]}" "$@" 2>/dev/null | python3 -c '
import sys, json
for line in sys.stdin:
    if line.startswith("{"):
        r = json.loads(line)
        kind = "prefill" if r["n_prompt"] else "decode "
        ts, sd = r["avg_ts"], r["stddev_ts"]
        print(f"llama.cpp   {kind} {ts:8.1f} tokens/s (+/- {sd:.1f})  {sys.argv[1]}")
' "$label"
}

echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m), $THREADS threads, load: $(uptime | sed 's/.*averages*: //')"
report "with Apple Accelerate (default)" -p 64 -n 0
report "plain CPU code (ubatch 16, below Accelerate's 32-token threshold)" -p 64 -n 0 -ub 16
report "64 tokens of context" -p 0 -n 64 -d 64
./build/engine bench "$MODEL_DIR" --prompt 64 --gen 64 --runs 5 --threads "$THREADS" | tail -1 | sed 's/^/this engine /'
