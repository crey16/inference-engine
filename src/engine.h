// The engine's public API: load a model once, then run generation requests.
//
// This is what other programs (the CLI, a future HTTP server, PotLuck through
// that server) use. It knows nothing about any application: callers send a
// prompt and settings and get text back.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "chat.h"
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "weights.h"

namespace engine {

struct GenerateRequest {
    std::string prompt;                 // used when prompt_ids and messages are empty
    std::vector<ChatMessage> messages;  // a conversation, laid out with format_chat (src/chat.h)
    std::vector<int32_t> prompt_ids;    // already-tokenized prompt (takes precedence)
    size_t max_tokens = 32;
    SamplerConfig sampling;             // temperature 0 (the default) = greedy
    std::vector<std::string> stop;      // stop when any appears; it is not included in the text
    bool stop_at_eos = true;            // stop at the model's end-of-text token

    // Constrained output: if non-empty, the output is exactly one of these
    // strings (see src/constraint.h). max_tokens is then ignored: generation
    // takes at most as many steps as the longest choice has tokens.
    // A leading space belongs in the choice (" fold") if the model would write one.
    std::vector<std::string> choices;
    std::vector<std::vector<int32_t>> choice_ids;  // already-tokenized choices (takes precedence)

    // Called with each new piece of text as soon as it is safe to show: never
    // part of a multi-byte character, never part of a stop string. The pieces
    // concatenate to GenerateResult::text. Return false to stop early (then
    // GenerateResult::text may also hold a few bytes that were never sent).
    std::function<bool(const std::string& piece)> on_text;
};

enum class FinishReason { Length, EndOfText, StopString, Cancelled, Choice };
const char* to_string(FinishReason reason);

struct GenerateResult {
    std::string text;                   // generated text only, without the prompt or stop string
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> ids;           // generated token ids (end-of-text not included)
    FinishReason finish = FinishReason::Length;
    int choice = -1;                    // index of the chosen choice (constrained output), else -1
    double prefill_seconds = 0.0;       // prompt processing, up to the first chosen token
    double decode_seconds = 0.0;        // everything after that
};

class Engine {
public:
    // A directory containing model.bin and tokenizer.bin.
    explicit Engine(const std::string& model_dir);
    Engine(const std::string& model_path, const std::string& tokenizer_path);

    // REVIEW(api-state): All per-request state (token ids, KV cache, sampler)
    // lives in local variables of generate(); the weights are shared and
    // read-only. What is NOT per-request is the thread pool that the math
    // runs on: it serves one caller at a time. So generate() takes a lock,
    // and calls from several threads run one after another, never at the same
    // time. Running many requests truly together is batching (milestone M13):
    // one forward pass over several sequences, each with its own KV cache.
    // Do not call generate() from inside on_text (it would wait on itself).
    GenerateResult generate(const GenerateRequest& request) const;

    const Model& model() const { return model_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }

private:
    WeightFile weights_;   // must be declared before model_: the model points into it
    Model model_;
    Tokenizer tokenizer_;
    mutable std::mutex run_mutex_;  // one generate() at a time (see above)
};

}  // namespace engine
