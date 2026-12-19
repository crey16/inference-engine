// Command-line entry point.
//   engine inspect <file.bin>                  print the config and tensor table
//   engine verify <model.bin> <reference.bin>  compare our output with the reference
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>

#include "model.h"
#include "verify.h"
#include "weights.h"

using engine::DType;
using engine::WeightFile;

static int inspect(const std::string& path) {
    WeightFile file(path);

    if (file.has_config()) {
        const auto& c = file.config();
        std::printf("config:\n");
        std::printf("  vocab_size        %u\n", c.vocab_size);
        std::printf("  hidden_size       %u\n", c.hidden_size);
        std::printf("  n_layers          %u\n", c.n_layers);
        std::printf("  n_heads           %u\n", c.n_heads);
        std::printf("  n_kv_heads        %u\n", c.n_kv_heads);
        std::printf("  intermediate_size %u\n", c.intermediate_size);
        std::printf("  max_positions     %u\n", c.max_position_embeddings);
        std::printf("  rms_norm_eps      %g\n", c.rms_norm_eps);
        std::printf("  rope_theta        %g\n", c.rope_theta);
        std::printf("  bos/eos           %u / %u\n", c.bos_token_id, c.eos_token_id);
        std::printf("  tied embeddings   %s\n", c.tie_word_embeddings ? "yes" : "no");
    }

    uint64_t total = 0;
    std::printf("tensors:\n");
    for (const auto& name : file.names()) {
        const auto& t = file.get(name);
        std::string shape;
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) shape += " x ";
            shape += std::to_string(t.shape[i]);
        }
        std::printf("  %-48s %s  [%s]", name.c_str(),
                    t.dtype == DType::F32 ? "f32" : "i32", shape.c_str());
        // Print the first values so they can be compared by eye with Python.
        uint64_t n = t.num_elements() < 3 ? t.num_elements() : 3;
        std::printf("  first:");
        for (uint64_t i = 0; i < n; ++i) {
            if (t.dtype == DType::F32) std::printf(" %.6g", t.f32()[i]);
            else std::printf(" %d", t.i32()[i]);
        }
        std::printf("\n");
        if (t.dtype == DType::F32) total += t.num_elements();
    }
    std::printf("%zu tensors, %.1fM float parameters\n", file.names().size(), total / 1e6);
    return 0;
}

// Largest logit difference we accept. Our sums run in a different order from
// PyTorch's, so float rounding differs slightly; real bugs are far larger.
static const float kLogitTolerance = 1e-2f;
static const size_t kGreedyTokens = 8;

static int verify_cmd(const std::string& model_path, const std::string& reference_path) {
    WeightFile weights(model_path);
    WeightFile reference(reference_path);
    engine::Model model(weights);

    const auto start = std::chrono::steady_clock::now();
    engine::VerifyReport report = engine::verify(model, reference, kGreedyTokens);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

    std::printf("%s", engine::format_report(report).c_str());
    const bool ok = report.passed(kLogitTolerance);
    std::printf("%s (tolerance %.0e, %.1f s)\n", ok ? "PASS" : "FAIL", kLogitTolerance,
                elapsed.count());
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        const std::string cmd = argc > 1 ? argv[1] : "";
        if (cmd == "inspect" && argc == 3) return inspect(argv[2]);
        if (cmd == "verify" && argc == 4) return verify_cmd(argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr,
                 "usage: engine inspect <file.bin>\n"
                 "       engine verify <model.bin> <reference.bin>\n");
    return 2;
}
