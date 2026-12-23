// The engine's public API: load a model once, then run generation requests.
//
// This is what other programs (the CLI, a future HTTP server, PotLuck through
// that server) use. It knows nothing about any application: callers send a
// prompt and settings and get text back.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "chat.h"
#include "constraint.h"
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

class Engine;

// REVIEW(sequence-state): One request in progress. Everything that belongs to
// a single request (its token ids, KV cache, sampler, constraint, text and
// streaming position) lives here, so any number of requests can advance
// together, one token each per forward pass. generate(), generate_batch() and
// the Scheduler all drive Sequences; the per-token rules (stop strings,
// end-of-text, constraints, streaming) exist only once, in accept().
class Sequence {
public:
    // Tokenizes and checks the request; throws std::runtime_error if it is
    // invalid. The engine must outlive the Sequence.
    Sequence(const Engine& engine, GenerateRequest request);

    bool done() const { return done_; }
    // Tokens to feed in the next forward pass (the prompt, then one token).
    const std::vector<int32_t>& pending() const { return pending_; }
    KVCache& cache() { return cache_; }
    // Takes the logits for the last pending token: picks the next token,
    // updates text, stop strings, constraint and streaming; may finish.
    void accept(const float* logits, size_t n_vocab);
    // Stops early (as if on_text returned false).
    void cancel();
    // Starts the clock for prefill_seconds (set at construction; call again
    // when the sequence actually starts running, e.g. after waiting in a queue).
    void start_time_now();
    // The result; only once done().
    GenerateResult take_result();

private:
    void finish(FinishReason reason);

    const Engine& engine_;
    GenerateRequest req_;
    GenerateResult result_;
    std::optional<ChoiceConstraint> constraint_;
    Sampler sampler_;
    KVCache cache_;
    std::vector<int32_t> pending_;
    std::vector<float> masked_;  // logits with forbidden tokens set to -infinity
    size_t max_steps_ = 0;
    size_t steps_ = 0;
    size_t longest_stop_ = 0;
    size_t emitted_ = 0;         // bytes of result_.text already passed to on_text
    bool done_ = false;
    double start_ = 0.0, first_token_ = 0.0;  // seconds, steady clock
};

class Engine {
public:
    // A directory containing model.bin and tokenizer.bin.
    explicit Engine(const std::string& model_dir);
    Engine(const std::string& model_path, const std::string& tokenizer_path);

    // REVIEW(api-state): All per-request state lives in a Sequence; the
    // weights are shared and read-only. What is NOT per-request is the thread
    // pool that the math runs on: it serves one caller at a time. So each
    // forward pass (step) takes a lock, and calls from several threads take
    // turns step by step. To run requests truly together, batch them
    // (generate_batch, or the Scheduler for requests that arrive over time).
    // Do not call generate() from inside on_text (it would wait on itself).
    GenerateResult generate(const GenerateRequest& request) const;

    // Runs several requests together: one forward pass per step for all of
    // those still running. Each result is identical to generate() on that
    // request alone; only the speed differs. Callbacks run on this thread.
    std::vector<GenerateResult> generate_batch(const std::vector<GenerateRequest>& requests) const;

    // One forward pass for every sequence in `seqs` (none may be done), then
    // each accepts its next token. Used by generate_batch and the Scheduler.
    void step(const std::vector<Sequence*>& seqs) const;

    const Model& model() const { return model_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }

private:
    WeightFile weights_;   // must be declared before model_: the model points into it
    Model model_;
    Tokenizer tokenizer_;
    mutable std::mutex run_mutex_;  // one generate() at a time (see above)
};

}  // namespace engine
