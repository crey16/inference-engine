// Command-line entry point.
//   engine inspect <file.bin>                  print the config and tensor table
//   engine verify <model.bin> <reference.bin>  compare our output with the reference
//   engine tokenize <tokenizer.bin> <text>     show the token ids and pieces of a text
//   engine generate <model dir> <prompt> [n] [--temp T] [--top-k K] [--top-p P] [--seed S]
//                                              [--stop STR]... [--choice STR]... [--chat]
//                                              [--system STR] [--threads N]
//                                              continue a prompt with n tokens (default 32);
//                                              greedy unless --temp is above 0
//   engine bench <model dir> [--prompt N] [--gen N] [--runs R] [--compare] [--threads N]
//                                              time prefill and decode (--compare: also without the KV cache)
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "engine.h"
#include "server.h"
#include "model.h"
#include "ops.h"
#include "tokenizer.h"
#include "unicode.h"
#include "verify.h"
#include "weights.h"

using engine::DType;

// Default thread count: the performance cores. On Apple silicon the
// efficiency cores are much slower, and with work split evenly every thread
// waits for the slowest one, so using them makes things slower, not faster.
static size_t default_threads() {
#if defined(__APPLE__)
    int perf = 0;
    size_t len = sizeof perf;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0)
        return static_cast<size_t>(perf);
#endif
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? n : 1;
}
using engine::WeightFile;

// The device every command runs the model on: --device cpu (default) or cuda.
static std::string g_device = "cpu";
static std::shared_ptr<engine::Backend> device() {
    static const std::shared_ptr<engine::Backend> backend = engine::make_backend(g_device);
    return backend;
}

// Removes "--device X" from the arguments, so each command does not have to
// parse it again.
static void take_device_option(int& argc, char** argv) {
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--device") {
            if (i + 1 >= argc) throw std::runtime_error("--device needs a value (cpu or cuda)");
            g_device = argv[++i];
        } else {
            argv[out++] = argv[i];
        }
    }
    argc = out;
}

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

    uint64_t total = 0, bytes = 0;
    std::printf("tensors:\n");
    for (const auto& name : file.names()) {
        const auto& t = file.get(name);
        std::string shape;
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) shape += " x ";
            shape += std::to_string(t.shape[i]);
        }
        static const char* kNames[] = {"f32", "i32", "f16", "q8_0", "q4_0"};
        std::printf("  %-48s %-4s  [%s]", name.c_str(), kNames[static_cast<int>(t.dtype)], shape.c_str());
        // Print the first values so they can be compared by eye with Python.
        uint64_t n = t.num_elements() < 3 ? t.num_elements() : 3;
        std::printf("  first:");
        if (t.dtype == DType::I32) {
            for (uint64_t i = 0; i < n; ++i) std::printf(" %d", t.i32()[i]);
        } else if (t.shape.size() == 2) {
            std::vector<float> row(t.shape[1]);
            engine::WeightRef ref;
            if (t.dtype == DType::F32) ref = engine::WeightRef(t.f32());
            else if (t.dtype == DType::F16) ref = engine::WeightRef(t.f16());
            else if (t.dtype == DType::Q8_0) ref = engine::WeightRef(t.q8_0());
            else ref = engine::WeightRef(t.q4_0());
            engine::weight_row(ref, 0, row.size(), row.data());
            for (uint64_t i = 0; i < n; ++i) std::printf(" %.6g", row[i]);
        } else if (t.dtype == DType::F32) {
            for (uint64_t i = 0; i < n; ++i) std::printf(" %.6g", t.f32()[i]);
        }
        std::printf("\n");
        if (t.dtype != DType::I32) total += t.num_elements();
        bytes += t.nbytes;
    }
    std::printf("%zu tensors, %.1fM parameters, %.1f MB\n", file.names().size(), total / 1e6, bytes / 1e6);
    return 0;
}

static int verify_cmd(const std::string& model_path, const std::string& reference_path) {
    WeightFile weights(model_path);
    WeightFile reference(reference_path);
    engine::Model model(weights, device());

    const auto start = std::chrono::steady_clock::now();
    engine::VerifyReport report = engine::verify(model, reference, engine::kGreedyTokens);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

    std::printf("%s", engine::format_report(report).c_str());
    const bool ok = report.passed(engine::kLogitTolerance);
    std::printf("%s (tolerance %.0e, %.1f s)\n", ok ? "PASS" : "FAIL", engine::kLogitTolerance,
                elapsed.count());
    return ok ? 0 : 1;
}

static int tokenize_cmd(const std::string& tokenizer_path, const std::string& text) {
    engine::Tokenizer tok(tokenizer_path);
    const std::vector<int32_t> ids = tok.encode(text);
    for (int32_t id : ids) {
        // Show each piece with invisible characters made visible.
        const std::string& bytes = tok.token_bytes(id);
        bool valid = true;
        for (size_t pos = 0; pos < bytes.size();) {
            const engine::DecodedChar c = engine::decode_utf8(bytes, pos);
            if (c.code_point == engine::kInvalidCodePoint) valid = false;
            pos += c.length;
        }
        std::string shown;
        if (!valid) {  // part of a multi-byte character: show the raw bytes
            char hex[8];
            for (unsigned char b : bytes) {
                std::snprintf(hex, sizeof hex, "<%02X>", b);
                shown += hex;
            }
        }
        for (char c : valid ? bytes : std::string()) {
            if (c == ' ') shown += "\u2423";        // ␣
            else if (c == '\n') shown += "\\n";
            else if (c == '\t') shown += "\\t";
            else shown += c;
        }
        std::printf("%6d  %s\n", id, shown.c_str());
    }
    std::printf("%zu tokens\n", ids.size());
    return 0;
}

static int generate_cmd(const std::string& dir, engine::GenerateRequest req) {
    engine::Sampler check(req.sampling);  // rejects bad settings before the model loads
    const engine::Engine eng(dir, device());

    std::printf("%s", req.messages.empty() ? req.prompt.c_str() : engine::format_chat(req.messages).c_str());
    std::fflush(stdout);
    req.on_text = [](const std::string& piece) {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        return true;
    };
    const engine::GenerateResult r = eng.generate(req);

    const double total = r.prefill_seconds + r.decode_seconds;
    std::fprintf(stderr,
                 "\n[%zu prompt tokens, %zu generated in %.1f s, %.2f tokens/s; "
                 "first token after %.0f ms; stopped: %s]\n",
                 r.prompt_ids.size(), r.ids.size(), total,
                 total > 0 ? r.ids.size() / total : 0.0, r.prefill_seconds * 1e3,
                 engine::to_string(r.finish));
    if (req.sampling.temperature > 0.0f)
        std::fprintf(stderr, "[temp %g, top-k %zu, top-p %g, seed %llu]\n", req.sampling.temperature,
                     req.sampling.top_k, req.sampling.top_p,
                     static_cast<unsigned long long>(req.sampling.seed));
    return 0;
}

// Turns a backslash followed by n or t, as typed on the command line, into a
// real newline or tab, so --stop '\n\n' works from a shell.
static std::string unescape(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == 't')) {
            out += s[i + 1] == 'n' ? '\n' : '\t';
            ++i;
        } else {
            out += s[i];
        }
    }
    return out;
}

// Parses: <model dir> <prompt> [n] [--temp T] [--top-k K] [--top-p P] [--seed S]
//         [--stop STR]... [--choice STR]... [--chat] [--system STR] [--threads N]
static int generate_main(int argc, char** argv) {
    std::vector<std::string> positional;
    engine::GenerateRequest req;
    bool seed_given = false;
    bool chat = false;      // wrap the prompt as a user message (instruct models)
    std::string system;     // optional system message for --chat
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--temp") req.sampling.temperature = std::stof(value());
        else if (a == "--top-k") req.sampling.top_k = std::stoul(value());
        else if (a == "--top-p") req.sampling.top_p = std::stof(value());
        else if (a == "--seed") { req.sampling.seed = std::stoull(value()); seed_given = true; }
        else if (a == "--stop") req.stop.push_back(unescape(value()));
        else if (a == "--choice") req.choices.push_back(unescape(value()));
        else if (a == "--chat") chat = true;
        else if (a == "--system") system = unescape(value());
        else if (a == "--threads") engine::set_num_threads(std::stoul(value()));
        else if (a.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + a);
        else positional.push_back(a);
    }
    if (positional.size() < 2 || positional.size() > 3)
        throw std::runtime_error("usage: engine generate <model dir> <prompt> [n_tokens] [options]");
    // No seed given: pick one, and print it so an interesting run can be repeated.
    if (!seed_given) req.sampling.seed = std::random_device{}();
    req.prompt = positional[1];
    if (chat) {
        if (!system.empty()) req.messages.push_back({"system", system});
        req.messages.push_back({"user", positional[1]});
    } else if (!system.empty()) {
        throw std::runtime_error("--system needs --chat");
    }
    req.max_tokens = positional.size() == 3 ? std::stoul(positional[2]) : 32;
    return generate_cmd(positional[0], std::move(req));
}

// REVIEW(benchmarking): Rules followed here: (1) one untimed warm-up run,
// so the OS has paged the weights in from disk and caches are warm; (2) several
// timed runs, reporting the median, which ignores a single run disturbed by
// other programs; (3) prefill and decode timed separately, because they are
// limited by different things (arithmetic versus memory bandwidth);
// (4) a steady clock, which never jumps when the system time changes.
namespace {
std::atomic<bool> g_stop{false};
extern "C" void on_signal(int) { g_stop = true; }
}  // namespace

// The HTTP API (docs/server.md).
static int serve_cmd(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error("usage: engine serve <model dir> [options]");
    engine::ServerOptions opt;
    size_t prefix_cache_mb = 512;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--host") opt.host = value();
        else if (a == "--port") opt.port = std::stoi(value());
        else if (a == "--max-batch") opt.max_batch = std::stoul(value());
        else if (a == "--max-waiting") opt.max_waiting = std::stoul(value());
        else if (a == "--prefix-cache-mb") prefix_cache_mb = std::stoul(value());
        else if (a == "--threads") engine::set_num_threads(std::stoul(value()));
        else if (a == "--api-key-env") {
            const std::string name = value();
            const char* key = std::getenv(name.c_str());
            if (!key || !*key) throw std::runtime_error("environment variable " + name + " is not set");
            opt.api_key = key;
        } else throw std::runtime_error("unknown option " + a);
    }
    if (opt.host != "127.0.0.1" && opt.api_key.empty())
        std::fprintf(stderr, "warning: listening on %s without an API key; anyone who can reach "
                             "this address can use the model (see --api-key-env)\n", opt.host.c_str());
    engine::Engine eng(argv[2], device());
    eng.enable_prefix_cache(prefix_cache_mb << 20);
    // Read every weight once so the first request does not pay for loading
    // the file from disk (measured: 2.6 s cold vs 0.56 s warm on 1.7B).
    {
        engine::GenerateRequest warm;
        warm.prompt_ids = {static_cast<int32_t>(eng.model().config().bos_token_id)};
        warm.max_tokens = 1;
        eng.generate(warm);
    }
    engine::Server server(eng, opt);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);  // a vanished client must not kill the server
    std::fprintf(stderr, "serving %s on http://%s:%d (max batch %zu, %zu threads%s); Ctrl-C stops\n",
                 argv[2], opt.host.c_str(), server.port(), opt.max_batch, engine::num_threads(),
                 opt.api_key.empty() ? "" : ", API key required");
    server.run(g_stop);
    std::fprintf(stderr, "stopped\n");
    return 0;
}

// Two versions of one model (e.g. float32 and Q8_0) on the same text.
static int compare_cmd(int argc, char** argv) {
    if (argc < 5)
        throw std::runtime_error("usage: engine compare <model dir A> <model dir B> <text file> [--tokens N]");
    const std::string dir_a = argv[2], dir_b = argv[3];
    size_t max_tokens = 1024;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) max_tokens = std::stoul(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) engine::set_num_threads(std::stoul(argv[++i]));
        else throw std::runtime_error("unknown option " + a);
    }
    std::ifstream in(argv[4], std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot read ") + argv[4]);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const engine::Tokenizer tok(dir_a + "/tokenizer.bin");
    std::vector<int32_t> ids = tok.encode(text);
    if (ids.size() > max_tokens) ids.resize(max_tokens);
    engine::WeightFile wa(dir_a + "/model.bin"), wb(dir_b + "/model.bin");
    const engine::Model ma(wa, device()), mb(wb, device());
    const engine::CompareReport r = engine::compare_models(ma, mb, ids);
    std::printf("%zu positions\n", r.positions);
    std::printf("perplexity   A %.4f | B %.4f (%+.2f%%)\n", r.perplexity_a, r.perplexity_b,
                100.0 * (r.perplexity_b / r.perplexity_a - 1.0));
    std::printf("KL(A||B)     mean %.6f | max %.6f nats\n", r.mean_kl, r.max_kl);
    std::printf("top token    same at %.2f%% of positions\n", 100.0 * r.top1_agreement);
    return 0;
}

// Decode throughput with `batch` sequences generating together: all prompts
// are processed in one pass, then every step makes one token for each.
static int bench_batch(const std::string& dir, size_t n_prompt, size_t n_gen, size_t runs,
                       size_t batch) {
    const engine::Engine eng(dir, device());
    const std::vector<int32_t> text = eng.tokenizer().encode(
        "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the hills. ");
    std::vector<engine::GenerateRequest> reqs(batch);
    for (size_t b = 0; b < batch; ++b) {
        for (size_t i = 0; i < n_prompt; ++i) reqs[b].prompt_ids.push_back(text[(i + b) % text.size()]);
        reqs[b].max_tokens = n_gen;
        reqs[b].stop_at_eos = false;
    }
    std::printf("model %s: batch %zu, prompt %zu tokens each, generate %zu each, %zu runs (median), %zu threads\n",
                dir.c_str(), batch, n_prompt, n_gen, runs, engine::num_threads());
    eng.generate_batch(reqs);  // warm-up
    std::vector<double> prefill, decode;
    for (size_t r = 0; r < runs; ++r) {
        const std::vector<engine::GenerateResult> res = eng.generate_batch(reqs);
        prefill.push_back(res[0].prefill_seconds);
        decode.push_back(res[0].decode_seconds);
    }
    std::sort(prefill.begin(), prefill.end());
    std::sort(decode.begin(), decode.end());
    const double pf = prefill[runs / 2], dc = decode[runs / 2];
    std::printf("batch %-3zu   time to first token %8.1f ms | decode %7.1f tokens/s in total, %6.2f per sequence\n",
                batch, pf * 1e3, batch * (n_gen - 1) / dc, (n_gen - 1) / dc);
    return 0;
}

static int bench_cmd(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error("usage: engine bench <model dir> [options]");
    const std::string dir = argv[2];
    size_t n_prompt = 64, n_gen = 64, runs = 3, batch = 1;
    bool compare = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> size_t {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return std::stoul(argv[++i]);
        };
        if (a == "--prompt") n_prompt = value();
        else if (a == "--gen") n_gen = value();
        else if (a == "--runs") runs = value();
        else if (a == "--compare") compare = true;
        else if (a == "--batch") batch = value();
        else if (a == "--threads") engine::set_num_threads(value());
        else throw std::runtime_error("unknown option " + a);
    }
    if (n_prompt == 0 || n_gen == 0 || runs == 0 || batch == 0)
        throw std::runtime_error("values must be > 0");
    if (batch > 1) return bench_batch(dir, n_prompt, n_gen, runs, batch);

    WeightFile weights(dir + "/model.bin");
    engine::Model model(weights, device());
    engine::Tokenizer tok(dir + "/tokenizer.bin");

    // A prompt of exactly n_prompt tokens: ordinary English, repeated.
    const std::vector<int32_t> text = tok.encode(
        "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the hills. ");
    std::vector<int32_t> prompt;
    while (prompt.size() < n_prompt) prompt.push_back(text[prompt.size() % text.size()]);

    using Clock = std::chrono::steady_clock;
    auto seconds = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // One run with the cache: returns {prefill seconds, decode seconds}.
    auto cached_run = [&]() {
        engine::KVCache cache(model.config(), n_prompt + n_gen, model.backend());
        engine::Sampler greedy(engine::SamplerConfig{});
        const auto t0 = Clock::now();
        engine::Matrix logits = model.forward(prompt, cache, /*last_only=*/true);
        int32_t next = greedy.sample(logits.row(0), logits.cols);
        const auto t1 = Clock::now();
        for (size_t i = 1; i < n_gen; ++i) {
            logits = model.forward({next}, cache, true);
            next = greedy.sample(logits.row(0), logits.cols);
        }
        const auto t2 = Clock::now();
        return std::make_pair(seconds(t0, t1), seconds(t1, t2));
    };

    std::printf("model %s: %u layers, hidden %u; prompt %zu tokens, generate %zu, %zu runs (median), %zu threads\n",
                dir.c_str(), model.config().n_layers, model.config().hidden_size, n_prompt, n_gen,
                runs, engine::num_threads());
    cached_run();  // warm-up
    std::vector<double> prefill, decode;
    for (size_t r = 0; r < runs; ++r) {
        const auto [p, d] = cached_run();
        prefill.push_back(p);
        decode.push_back(d);
    }
    const double pf = median(prefill), dc = median(decode);
    std::printf("KV cache    time to first token %8.1f ms | prefill %7.1f tokens/s | decode %6.2f tokens/s\n",
                pf * 1e3, n_prompt / pf, (n_gen - 1) / dc);

    if (compare) {
        // The old loop: every token reruns the whole sequence. One run; it is slow.
        std::vector<int32_t> ids = prompt;
        engine::Sampler greedy(engine::SamplerConfig{});
        const auto t0 = Clock::now();
        double first = 0.0;
        for (size_t i = 0; i < n_gen; ++i) {
            const engine::Matrix logits = model.forward(ids, true);
            ids.push_back(greedy.sample(logits.row(0), logits.cols));
            if (i == 0) first = seconds(t0, Clock::now());
        }
        const double total = seconds(t0, Clock::now());
        std::printf("no cache    time to first token %8.1f ms | %32s decode %6.2f tokens/s\n",
                    first * 1e3, "", (n_gen - 1) / (total - first));
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        take_device_option(argc, argv);
        const std::string cmd = argc > 1 ? argv[1] : "";
        engine::set_num_threads(default_threads());  // --threads overrides
        if (cmd == "inspect" && argc == 3) return inspect(argv[2]);
        if (cmd == "verify" && argc == 4) return verify_cmd(argv[2], argv[3]);
        if (cmd == "tokenize" && argc == 4) return tokenize_cmd(argv[2], argv[3]);
        if (cmd == "generate") return generate_main(argc, argv);
        if (cmd == "bench") return bench_cmd(argc, argv);
        if (cmd == "compare") return compare_cmd(argc, argv);
        if (cmd == "serve") return serve_cmd(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr,
                 "usage: engine inspect <file.bin>\n"
                 "       engine verify <model.bin> <reference.bin>\n"
                 "       engine tokenize <tokenizer.bin> <text>\n"
                 "       engine generate <model dir> <prompt> [n_tokens]\n"
                 "                       [--temp T] [--top-k K] [--top-p P] [--seed S] [--stop STR]... [--choice STR]...\n"
                 "                       [--chat] [--system STR]\n"
                 "                       [--threads N]\n"
                 "       engine bench <model dir> [--prompt N] [--gen N] [--runs R] [--compare] [--batch B]\n"
                 "                    [--threads N]\n"
                 "       engine compare <model dir A> <model dir B> <text file> [--tokens N]\n"
                 "       engine serve <model dir> [--host IP] [--port N] [--max-batch B] [--max-waiting N]\n"
                 "                    [--prefix-cache-mb MB] [--api-key-env VAR] [--threads N]\n"
                 "  Every command that runs the model also takes --device cpu|cuda (default cpu).\n"
                 "  Threads default to the number of performance cores.\n");
    return 2;
}
