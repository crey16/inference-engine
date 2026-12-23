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

namespace {
double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int32_t> prompt_ids_of(const Tokenizer& tok, const GenerateRequest& req) {
    if (!req.prompt_ids.empty()) return req.prompt_ids;
    if (!req.messages.empty()) return tok.encode(format_chat(req.messages));
    return tok.encode(req.prompt);
}
}  // namespace

Sequence::Sequence(const Engine& engine, GenerateRequest request)
    : engine_(engine),
      req_(std::move(request)),
      sampler_(req_.sampling),
      cache_(engine.model().config(), 1) {
    const Tokenizer& tok = engine_.tokenizer();
    result_.prompt_ids = prompt_ids_of(tok, req_);
    if (result_.prompt_ids.empty()) throw std::runtime_error("the prompt is empty");
    for (const std::string& s : req_.stop) {
        if (s.empty()) throw std::runtime_error("stop strings must not be empty");
        longest_stop_ = std::max(longest_stop_, s.size());
    }
    const ModelConfig& cfg = engine_.model().config();
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id);
    if (!req_.choice_ids.empty() || !req_.choices.empty()) {
        std::vector<std::vector<int32_t>> ids = req_.choice_ids;
        if (ids.empty())
            for (const std::string& c : req_.choices) ids.push_back(tok.encode(c));
        for (const std::vector<int32_t>& c : ids)
            for (int32_t id : c)
                if (id < 0 || static_cast<uint32_t>(id) >= cfg.vocab_size || id == eos)
                    throw std::runtime_error("a choice contains a token the model cannot produce");
        constraint_.emplace(ids);
    }
    max_steps_ = constraint_ ? constraint_->longest() : req_.max_tokens;
    const size_t n_prompt = result_.prompt_ids.size();
    if (n_prompt + max_steps_ > cfg.max_position_embeddings)
        throw std::runtime_error("prompt plus max_tokens is longer than the model supports");
    cache_ = KVCache(cfg, n_prompt + max_steps_);
    pending_ = result_.prompt_ids;
    start_time_now();
    if (max_steps_ == 0) finish(FinishReason::Length);
}

void Sequence::finish(FinishReason reason) {
    result_.finish = reason;
    done_ = true;
    pending_.clear();
}

void Sequence::start_time_now() {
    start_ = now_seconds();
    first_token_ = start_;
}

void Sequence::cancel() {
    if (!done_) finish(FinishReason::Cancelled);
}

void Sequence::accept(const float* scores, size_t n_vocab) {
    if (done_) throw std::runtime_error("accept() on a finished sequence");
    const int32_t eos = static_cast<int32_t>(engine_.model().config().eos_token_id);
    if (constraint_) {
        // REVIEW(logit-masking): Forbidden tokens get a logit of minus
        // infinity, so after softmax their probability is exactly 0.
        // Masking happens BEFORE temperature, top-k and top-p, as in
        // Hugging Face: the model's preferences among the allowed tokens
        // are kept, and sampling settings still apply to them. At the end
        // of a choice that a longer choice continues, end-of-text is
        // allowed too: the model decides whether to stop there.
        masked_.assign(n_vocab, -std::numeric_limits<float>::infinity());
        for (int32_t a : constraint_->allowed()) masked_[static_cast<size_t>(a)] = scores[a];
        if (constraint_->at_choice_end()) masked_[static_cast<size_t>(eos)] = scores[eos];
        scores = masked_.data();
    }
    const int32_t id = sampler_.sample(scores, n_vocab);
    if (steps_ == 0) first_token_ = now_seconds();
    ++steps_;

    if (constraint_ && id == eos) {  // only allowed at the end of a choice
        result_.choice = constraint_->matched_choice();
        return finish(FinishReason::Choice);
    }
    if (req_.stop_at_eos && id == eos) return finish(FinishReason::EndOfText);

    std::string& text = result_.text;
    result_.ids.push_back(id);
    const size_t before = text.size();
    text += engine_.tokenizer().token_bytes(id);
    if (constraint_) constraint_->advance(id);

    // REVIEW(stop-strings): A stop string can arrive split across tokens
    // ("\n" then "\n"), so after each token we search the new bytes plus
    // the longest_stop - 1 bytes before them. For streaming, the last
    // longest_stop - 1 bytes are held back: they might be the start of a
    // stop string that the next token completes, and once printed they
    // cannot be taken back.
    if (longest_stop_ > 0) {
        const size_t from = before >= longest_stop_ - 1 ? before - (longest_stop_ - 1) : 0;
        size_t cut = std::string::npos;
        for (const std::string& s : req_.stop) cut = std::min(cut, text.find(s, from));
        if (cut != std::string::npos) {
            text.resize(cut);
            return finish(FinishReason::StopString);
        }
    }

    size_t safe = complete_utf8_prefix(text);
    if (longest_stop_ > 1) safe = std::min(safe, text.size() - std::min(text.size(), longest_stop_ - 1));
    if (safe > emitted_) {
        const bool keep_going = !req_.on_text || req_.on_text(text.substr(emitted_, safe - emitted_));
        emitted_ = safe;
        if (!keep_going) return finish(FinishReason::Cancelled);
    }

    if (constraint_ && constraint_->finished()) {
        result_.choice = constraint_->matched_choice();
        return finish(FinishReason::Choice);
    }
    if (steps_ >= max_steps_) return finish(FinishReason::Length);
    pending_.assign(1, id);
}

GenerateResult Sequence::take_result() {
    if (!done_) throw std::runtime_error("take_result() before the sequence finished");
    std::string& text = result_.text;
    // Whatever was held back (not after a cancel: the caller asked to stop).
    if (result_.finish != FinishReason::Cancelled && emitted_ < text.size() && req_.on_text)
        req_.on_text(text.substr(emitted_));
    emitted_ = text.size();
    const double end = now_seconds();
    if (steps_ == 0) first_token_ = end;
    result_.prefill_seconds = first_token_ - start_;
    result_.decode_seconds = end - first_token_;
    return std::move(result_);
}

void Engine::step(const std::vector<Sequence*>& seqs) const {
    if (seqs.empty()) return;
    std::vector<BatchItem> items;
    for (Sequence* s : seqs) {
        if (s->done()) throw std::runtime_error("step() on a finished sequence");
        items.push_back({s->pending().data(), s->pending().size(), &s->cache()});
    }
    Matrix logits;
    {
        const std::lock_guard<std::mutex> lock(run_mutex_);
        logits = model_.forward_batch(items);
    }
    for (size_t i = 0; i < seqs.size(); ++i) seqs[i]->accept(logits.row(i), logits.cols);
}

GenerateResult Engine::generate(const GenerateRequest& req) const {
    return std::move(generate_batch({req})[0]);
}

std::vector<GenerateResult> Engine::generate_batch(const std::vector<GenerateRequest>& requests) const {
    std::vector<std::unique_ptr<Sequence>> seqs;
    for (const GenerateRequest& r : requests) seqs.push_back(std::make_unique<Sequence>(*this, r));
    for (auto& s : seqs) s->start_time_now();
    for (;;) {
        std::vector<Sequence*> active;
        for (auto& s : seqs)
            if (!s->done()) active.push_back(s.get());
        if (active.empty()) break;
        step(active);
    }
    std::vector<GenerateResult> results;
    for (auto& s : seqs) results.push_back(s->take_result());
    return results;
}

}  // namespace engine
