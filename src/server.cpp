#include "server.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>

namespace engine {

namespace {

const std::set<std::string> kFields = {"prompt", "messages", "max_tokens", "temperature", "top_k",
                                       "top_p", "seed", "stop", "choices", "stop_at_eos", "stream"};

size_t whole_number(const Json& v, const char* what, double lo, double hi) {
    const double d = v.as_number(what);
    if (d != std::floor(d) || d < lo || d > hi)
        throw std::runtime_error(std::string(what) + " must be a whole number from " +
                                 std::to_string(static_cast<long long>(lo)) + " to " +
                                 std::to_string(static_cast<long long>(hi)));
    return static_cast<size_t>(d);
}

std::vector<std::string> string_list(const Json& v, const char* what, size_t max_items) {
    std::vector<std::string> out;
    for (const Json& e : v.as_array(what)) out.push_back(e.as_string(what));
    if (out.size() > max_items)
        throw std::runtime_error(std::string(what) + " may have at most " + std::to_string(max_items) + " items");
    return out;
}

Json error_json(const std::string& message) { return Json(Json::Object{{"error", Json(message)}}); }

std::string json_response(int code, const Json& body) {
    return http_response(code, "application/json", body.dump() + "\n");
}

// REVIEW(constant-time-compare): Comparing a secret with == stops at the
// first differing byte, so response timing leaks how many leading bytes were
// right. This loop always looks at every byte.
bool same_secret(const std::string& a, const std::string& b) {
    unsigned char diff = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size(); ++i)
        diff |= static_cast<unsigned char>(a[i] ^ (i < b.size() ? b[i] : 0));
    return diff == 0;
}

}  // namespace

GenerateRequest request_from_json(const Json& body, const ServerOptions& options, bool* stream) {
    const Json::Object& obj = body.as_object("the request body");
    for (const auto& [key, value] : obj)
        if (!kFields.count(key)) throw std::runtime_error("unknown field \"" + key + "\"");

    GenerateRequest req;
    const Json* prompt = body.find("prompt");
    const Json* messages = body.find("messages");
    if ((prompt != nullptr) == (messages != nullptr))
        throw std::runtime_error("give exactly one of \"prompt\" or \"messages\"");
    if (prompt) {
        req.prompt = prompt->as_string("prompt");
        if (req.prompt.empty()) throw std::runtime_error("prompt must not be empty");
    } else {
        for (const Json& m : messages->as_array("messages")) {
            m.as_object("each message");
            for (const auto& [key, value] : m.as_object())
                if (key != "role" && key != "content")
                    throw std::runtime_error("unknown message field \"" + key + "\"");
            const Json* role = m.find("role");
            const Json* content = m.find("content");
            if (!role || !content) throw std::runtime_error("each message needs \"role\" and \"content\"");
            const std::string& r = role->as_string("role");
            if (r != "system" && r != "user" && r != "assistant")
                throw std::runtime_error("role must be system, user or assistant");
            req.messages.push_back({r, content->as_string("content")});
        }
        if (req.messages.empty()) throw std::runtime_error("messages must not be empty");
    }
    if (const Json* v = body.find("max_tokens"))
        req.max_tokens = whole_number(*v, "max_tokens", 1, static_cast<double>(options.max_tokens_limit));
    if (const Json* v = body.find("temperature")) {
        const double t = v->as_number("temperature");
        if (t < 0 || t > 10) throw std::runtime_error("temperature must be from 0 to 10");
        req.sampling.temperature = static_cast<float>(t);
    }
    if (const Json* v = body.find("top_k")) req.sampling.top_k = whole_number(*v, "top_k", 0, 1e9);
    if (const Json* v = body.find("top_p")) {
        const double p = v->as_number("top_p");
        if (!(p > 0 && p <= 1)) throw std::runtime_error("top_p must be above 0 and at most 1");
        req.sampling.top_p = static_cast<float>(p);
    }
    if (const Json* v = body.find("seed")) req.sampling.seed = whole_number(*v, "seed", 0, 9007199254740991.0);
    if (const Json* v = body.find("stop")) req.stop = string_list(*v, "stop", 16);
    if (const Json* v = body.find("choices")) {
        req.choices = string_list(*v, "choices", 256);
        if (req.choices.empty()) throw std::runtime_error("choices must not be empty");
        for (const std::string& c : req.choices)
            if (c.empty()) throw std::runtime_error("choices must not contain an empty string");
    }
    if (const Json* v = body.find("stop_at_eos")) req.stop_at_eos = v->as_bool("stop_at_eos");
    *stream = false;
    if (const Json* v = body.find("stream")) *stream = v->as_bool("stream");
    return req;
}

Json result_to_json(const GenerateResult& r) {
    Json::Object o;
    o["text"] = Json(r.text);
    o["finish_reason"] = Json(to_string(r.finish));
    o["choice"] = r.choice >= 0 ? Json(r.choice) : Json();
    o["prompt_tokens"] = Json(r.prompt_ids.size());
    o["generated_tokens"] = Json(r.ids.size());
    o["cached_tokens"] = Json(r.cached_prompt_tokens);
    o["prefill_seconds"] = Json(r.prefill_seconds);
    o["decode_seconds"] = Json(r.decode_seconds);
    return Json(o);
}

Server::Server(const Engine& engine, ServerOptions options)
    : engine_(engine),
      options_(std::move(options)),
      scheduler_(engine, options_.max_batch),
      http_(options_.host, options_.port) {}

void Server::run(const std::atomic<bool>& stop) {
    http_.serve([this](const HttpRequest& req, HttpConnection& conn) { handle(req, conn); }, stop);
}

void Server::handle(const HttpRequest& req, HttpConnection& conn) {
    if (!options_.api_key.empty()) {
        const auto it = req.headers.find("authorization");
        if (it == req.headers.end() || !same_secret(it->second, "Bearer " + options_.api_key)) {
            conn.write(json_response(401, error_json("missing or wrong API key")));
            return;
        }
    }
    if (req.path == "/health") {
        if (req.method != "GET") {
            conn.write(json_response(405, error_json("use GET")));
            return;
        }
        const ModelConfig& cfg = engine_.model().config();
        Json::Object o{{"status", Json("ok")},
                       {"load", Json(scheduler_.load())},
                       {"max_batch", Json(options_.max_batch)},
                       {"layers", Json(static_cast<size_t>(cfg.n_layers))},
                       {"hidden_size", Json(static_cast<size_t>(cfg.hidden_size))}};
        conn.write(json_response(200, Json(o)));
        return;
    }
    if (req.path == "/generate") {
        if (req.method != "POST") {
            conn.write(json_response(405, error_json("use POST")));
            return;
        }
        generate(req, conn);
        return;
    }
    conn.write(json_response(404, error_json("no such endpoint")));
}

namespace {

// Text pieces travel from the scheduler thread to the connection thread.
// The scheduler never writes to a socket: a slow or vanished client must not
// hold up the batch. If the client is gone, on_text returns false and the
// request is cancelled at the next step.
struct Stream {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> pieces;
    std::atomic<bool> client_gone{false};
};

}  // namespace

void Server::generate(const HttpRequest& http, HttpConnection& conn) {
    GenerateRequest req;
    bool stream = false;
    try {
        req = request_from_json(Json::parse(http.body), options_, &stream);
    } catch (const std::runtime_error& e) {
        conn.write(json_response(400, error_json(e.what())));
        return;
    }
    if (scheduler_.load() >= options_.max_waiting) {
        conn.write(json_response(503, error_json("busy, try again later")));
        return;
    }

    auto state = std::make_shared<Stream>();
    if (stream) {
        req.on_text = [state](const std::string& piece) {
            {
                const std::lock_guard<std::mutex> lock(state->mutex);
                state->pieces.push_back(piece);
            }
            state->ready.notify_one();
            return !state->client_gone.load();
        };
    }
    std::future<GenerateResult> future;
    try {
        future = scheduler_.submit(std::move(req));
    } catch (const std::runtime_error& e) {
        conn.write(json_response(400, error_json(e.what())));
        return;
    }

    if (!stream) {
        try {
            conn.write(json_response(200, result_to_json(future.get())));
        } catch (const std::exception& e) {
            conn.write(json_response(500, error_json(e.what())));
        }
        return;
    }

    // REVIEW(server-sent-events): Streaming uses Server-Sent Events: a
    // response that stays open, made of "data: <json>\n\n" events, one per
    // text piece, then a final "event: done" carrying the full result.
    // Browsers and HTTP clients can read it line by line as it arrives.
    conn.write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
               "Connection: close\r\n\r\n");
    auto drain = [&] {
        std::deque<std::string> batch;
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            batch.swap(state->pieces);
        }
        for (const std::string& piece : batch) {
            if (state->client_gone) break;
            const Json event(Json::Object{{"text", Json(piece)}});
            if (!conn.write("data: " + event.dump() + "\n\n")) state->client_gone = true;
        }
    };
    while (future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        {
            std::unique_lock<std::mutex> lock(state->mutex);
            state->ready.wait_for(lock, std::chrono::milliseconds(20), [&] { return !state->pieces.empty(); });
        }
        drain();
    }
    drain();  // pieces sent while finishing
    try {
        const GenerateResult result = future.get();
        if (!state->client_gone) conn.write("event: done\ndata: " + result_to_json(result).dump() + "\n\n");
    } catch (const std::exception& e) {
        if (!state->client_gone) conn.write("event: error\ndata: " + error_json(e.what()).dump() + "\n\n");
    }
}

}  // namespace engine
