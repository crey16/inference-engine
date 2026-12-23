#include "engine.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>

#include "constraint.h"
#include "unicode.h"

namespace engine {

const char* to_string(FinishReason reason) {
    switch (reason) {
        case FinishReason::Length: return "length";
        case FinishReason::EndOfText: return "end_of_text";
        case FinishReason::StopString: return "stop_string";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::Choice: return "choice";
    }
    return "unknown";
}

Engine::Engine(const std::string& model_dir)
    : Engine(model_dir + "/model.bin", model_dir + "/tokenizer.bin") {}

// REVIEW(member-init-order): Members are constructed in the order they are
// DECLARED in the class, not the order written here. model_ keeps pointers
// into weights_, so weights_ must be declared (and therefore built) first,
// and it is destroyed last.
Engine::Engine(const std::string& model_path, const std::string& tokenizer_path)
    : weights_(model_path), model_(weights_), tokenizer_(tokenizer_path) {
    if (tokenizer_.vocab_size() < model_.config().vocab_size)
        throw std::runtime_error("tokenizer has fewer tokens than the model");
}

GenerateResult Engine::generate(const GenerateRequest& req) const {
    using Clock = std::chrono::steady_clock;
    GenerateResult result;
    if (!req.prompt_ids.empty()) result.prompt_ids = req.prompt_ids;
    else if (!req.messages.empty()) result.prompt_ids = tokenizer_.encode(format_chat(req.messages));
    else result.prompt_ids = tokenizer_.encode(req.prompt);
    if (result.prompt_ids.empty()) throw std::runtime_error("the prompt is empty");
    for (const std::string& s : req.stop)
        if (s.empty()) throw std::runtime_error("stop strings must not be empty");

    const ModelConfig& cfg = model_.config();
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id);

    std::optional<ChoiceConstraint> constraint;
    if (!req.choice_ids.empty() || !req.choices.empty()) {
        std::vector<std::vector<int32_t>> ids = req.choice_ids;
        if (ids.empty())
            for (const std::string& c : req.choices) ids.push_back(tokenizer_.encode(c));
        for (const std::vector<int32_t>& c : ids)
            for (int32_t id : c)
                if (id < 0 || static_cast<uint32_t>(id) >= cfg.vocab_size || id == eos)
                    throw std::runtime_error("a choice contains a token the model cannot produce");
        constraint.emplace(ids);
    }
    const size_t max_steps = constraint ? constraint->longest() : req.max_tokens;

    const size_t n_prompt = result.prompt_ids.size();
    if (n_prompt + max_steps > cfg.max_position_embeddings)
        throw std::runtime_error("prompt plus max_tokens is longer than the model supports");

    Sampler sampler(req.sampling);
    KVCache cache(cfg, n_prompt + max_steps);
    std::vector<float> masked;  // logits with forbidden tokens set to -infinity

    size_t longest_stop = 0;
    for (const std::string& s : req.stop) longest_stop = std::max(longest_stop, s.size());

    std::string& text = result.text;
    size_t emitted = 0;  // bytes of `text` already passed to on_text
    bool cancelled = false;

    // Sends text[emitted, end) to the callback.
    auto emit_until = [&](size_t end) {
        if (end <= emitted) return;
        if (req.on_text && !req.on_text(text.substr(emitted, end - emitted))) cancelled = true;
        emitted = end;
    };

    const std::lock_guard<std::mutex> lock(run_mutex_);
    const auto start = Clock::now();
    auto first_token_time = start;
    Matrix logits = model_.forward(result.prompt_ids, cache, /*last_only=*/true);

    for (size_t step = 0; step < max_steps; ++step) {
        const float* scores = logits.row(0);
        if (constraint) {
            // REVIEW(logit-masking): Forbidden tokens get a logit of minus
            // infinity, so after softmax their probability is exactly 0.
            // Masking happens BEFORE temperature, top-k and top-p, as in
            // Hugging Face: the model's preferences among the allowed tokens
            // are kept, and sampling settings still apply to them. At the end
            // of a choice that a longer choice continues, end-of-text is
            // allowed too: the model decides whether to stop there.
            masked.assign(logits.cols, -std::numeric_limits<float>::infinity());
            for (int32_t a : constraint->allowed()) masked[static_cast<size_t>(a)] = scores[a];
            if (constraint->at_choice_end()) masked[static_cast<size_t>(eos)] = scores[eos];
            scores = masked.data();
        }
        const int32_t id = sampler.sample(scores, logits.cols);
        if (step == 0) first_token_time = Clock::now();

        if (constraint && id == eos) {  // only allowed at the end of a choice
            result.finish = FinishReason::Choice;
            result.choice = constraint->matched_choice();
            break;
        }
        if (req.stop_at_eos && id == eos) {
            result.finish = FinishReason::EndOfText;
            break;
        }
        result.ids.push_back(id);
        const size_t before = text.size();
        text += tokenizer_.token_bytes(id);
        if (constraint) constraint->advance(id);

        // REVIEW(stop-strings): A stop string can arrive split across tokens
        // ("\n" then "\n"), so after each token we search the new bytes plus
        // the longest_stop - 1 bytes before them. For streaming, the last
        // longest_stop - 1 bytes are held back: they might be the start of a
        // stop string that the next token completes, and once printed they
        // cannot be taken back.
        if (longest_stop > 0) {
            const size_t from = before >= longest_stop - 1 ? before - (longest_stop - 1) : 0;
            size_t cut = std::string::npos;
            for (const std::string& s : req.stop) cut = std::min(cut, text.find(s, from));
            if (cut != std::string::npos) {
                text.resize(cut);
                result.finish = FinishReason::StopString;
                break;
            }
        }

        size_t safe = complete_utf8_prefix(text);
        if (longest_stop > 1) safe = std::min(safe, text.size() - std::min(text.size(), longest_stop - 1));
        emit_until(safe);
        if (cancelled) {
            result.finish = FinishReason::Cancelled;
            break;
        }

        if (constraint && constraint->finished()) {
            result.finish = FinishReason::Choice;
            result.choice = constraint->matched_choice();
            break;
        }

        if (step + 1 < max_steps) logits = model_.forward({id}, cache, /*last_only=*/true);
    }

    if (!cancelled) emit_until(text.size());  // whatever was held back
    const auto end = Clock::now();
    if (result.ids.empty() && result.finish != FinishReason::EndOfText) first_token_time = end;
    result.prefill_seconds = std::chrono::duration<double>(first_token_time - start).count();
    result.decode_seconds = std::chrono::duration<double>(end - first_token_time).count();
    return result;
}

}  // namespace engine
