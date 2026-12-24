#include "verify.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace engine {

namespace {

float max_abs_diff(const Matrix& ours, const TensorView& ref) {
    if (ref.shape.size() != 2 || ref.shape[0] != ours.rows || ref.shape[1] != ours.cols)
        throw std::runtime_error("reference tensor has a different shape");
    return max_abs_diff(ours.data.data(), ref.f32(), ours.data.size());
}

}  // namespace

float max_abs_diff(const float* a, const float* b, size_t n) {
    float worst = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d)) return d;
        worst = std::max(worst, d);
    }
    return worst;
}

bool VerifyReport::passed(float logit_tolerance) const {
    if (prompts.empty()) return false;
    for (const PromptReport& p : prompts) {
        if (!(p.max_logit_diff <= logit_tolerance)) return false;
        if (p.argmax_mismatches != 0) return false;
        if (p.greedy_matched != p.greedy_checked) return false;
    }
    return true;
}

VerifyReport verify(const Model& model, const WeightFile& reference, size_t greedy_tokens) {
    VerifyReport report;
    for (size_t i = 0;; ++i) {
        const std::string p = "prompt" + std::to_string(i) + "/";
        if (!reference.contains(p + "input_ids")) break;

        const TensorView& ids_t = reference.get(p + "input_ids");
        std::vector<int32_t> ids(ids_t.i32(), ids_t.i32() + ids_t.num_elements());

        PromptReport pr;
        pr.n_tokens = ids.size();

        std::vector<Matrix> hidden;
        Matrix logits = model.forward(ids, /*last_only=*/false, &hidden);

        const TensorView& ref_logits = reference.get(p + "logits");
        pr.max_logit_diff = max_abs_diff(logits, ref_logits);
        for (size_t t = 0; t < logits.rows; ++t) {
            const float* ref_row = ref_logits.f32() + t * logits.cols;
            if (argmax(logits.row(t), logits.cols) != argmax(ref_row, logits.cols))
                ++pr.argmax_mismatches;
        }

        for (size_t k = 0; k < hidden.size(); ++k) {
            const std::string name = p + "hidden/" + std::to_string(k);
            if (!reference.contains(name)) break;
            pr.hidden_diffs.push_back(max_abs_diff(hidden[k], reference.get(name)));
        }

        const TensorView& greedy_t = reference.get(p + "greedy_ids");
        const size_t available = greedy_t.num_elements() - ids.size();
        pr.greedy_checked = available < greedy_tokens ? available : greedy_tokens;
        std::vector<int32_t> ours = model.generate_greedy(ids, pr.greedy_checked);
        for (size_t j = 0; j < pr.greedy_checked; ++j) {
            if (ours[ids.size() + j] != greedy_t.i32()[ids.size() + j]) break;
            ++pr.greedy_matched;
        }

        if (!std::isnan(report.max_logit_diff) && !(pr.max_logit_diff <= report.max_logit_diff))
            report.max_logit_diff = pr.max_logit_diff;
        report.prompts.push_back(std::move(pr));
    }
    return report;
}

std::string format_report(const VerifyReport& report) {
    std::string out;
    char line[256];
    for (size_t i = 0; i < report.prompts.size(); ++i) {
        const PromptReport& p = report.prompts[i];
        std::snprintf(line, sizeof line,
                      "prompt %zu: %zu tokens | max logit diff %.3g | top-token mismatches %zu | "
                      "greedy %zu/%zu match\n",
                      i, p.n_tokens, p.max_logit_diff, p.argmax_mismatches,
                      p.greedy_matched, p.greedy_checked);
        out += line;
        if (!p.hidden_diffs.empty()) {
            out += "  max hidden-state diff by layer:";
            for (size_t k = 0; k < p.hidden_diffs.size(); ++k) {
                std::snprintf(line, sizeof line, " %.2g", p.hidden_diffs[k]);
                out += line;
            }
            out += "\n";
        }
    }
    return out;
}

namespace {
// Natural-log softmax of one row of logits, in double.
std::vector<double> log_softmax(const float* logits, size_t n) {
    double max = logits[0];
    for (size_t i = 1; i < n; ++i) max = std::max(max, static_cast<double>(logits[i]));
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(logits[i] - max);
    const double log_sum = max + std::log(sum);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = logits[i] - log_sum;
    return out;
}
}  // namespace

CompareReport compare_models(const Model& a, const Model& b, const std::vector<int32_t>& ids) {
    if (ids.size() < 2) throw std::runtime_error("compare_models: need at least 2 tokens");
    const Matrix la = a.forward(ids);
    const Matrix lb = b.forward(ids);
    if (la.cols != lb.cols) throw std::runtime_error("compare_models: vocabularies differ");
    CompareReport r;
    double nll_a = 0.0, nll_b = 0.0, kl_sum = 0.0;
    size_t agree = 0;
    for (size_t t = 0; t + 1 < ids.size(); ++t) {
        const std::vector<double> pa = log_softmax(la.row(t), la.cols);
        const std::vector<double> pb = log_softmax(lb.row(t), lb.cols);
        double kl = 0.0;
        size_t top_a = 0, top_b = 0;
        for (size_t v = 0; v < pa.size(); ++v) {
            kl += std::exp(pa[v]) * (pa[v] - pb[v]);
            if (pa[v] > pa[top_a]) top_a = v;
            if (pb[v] > pb[top_b]) top_b = v;
        }
        kl_sum += kl;
        r.max_kl = std::max(r.max_kl, kl);
        agree += top_a == top_b ? 1 : 0;
        const size_t next = static_cast<size_t>(ids[t + 1]);
        nll_a -= pa[next];
        nll_b -= pb[next];
    }
    r.positions = ids.size() - 1;
    const double n = static_cast<double>(r.positions);
    r.perplexity_a = std::exp(nll_a / n);
    r.perplexity_b = std::exp(nll_b / n);
    r.mean_kl = kl_sum / n;
    r.top1_agreement = static_cast<double>(agree) / n;
    return r;
}

}  // namespace engine
