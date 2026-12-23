// The HTTP API: POST /generate and GET /health, on top of the
// continuous-batching Scheduler. Application-agnostic: callers send prompts
// (or chat messages), sampling settings, stop strings and choices.
// The request and response formats are documented in docs/server.md.
#pragma once

#include <atomic>
#include <cstddef>
#include <string>

#include "engine.h"
#include "http.h"
#include "json.h"
#include "scheduler.h"

namespace engine {

struct ServerOptions {
    std::string host = "127.0.0.1";  // only this machine by default
    int port = 8080;                 // 0 = any free port
    size_t max_batch = 8;            // requests generating together
    size_t max_waiting = 64;         // queued + running; beyond that, 503
    size_t max_tokens_limit = 1024;  // largest max_tokens a client may ask for
    std::string api_key;             // if set, clients must send "Authorization: Bearer <key>"
};

// Builds a request from the JSON body of POST /generate. Throws
// std::runtime_error with a message for the client if anything is wrong,
// including unknown fields (a typo should not be silently ignored).
// `stream` receives the "stream" field.
GenerateRequest request_from_json(const Json& body, const ServerOptions& options, bool* stream);
Json result_to_json(const GenerateResult& result);

class Server {
public:
    Server(const Engine& engine, ServerOptions options);
    int port() const { return http_.port(); }
    // Serves until `stop` becomes true.
    void run(const std::atomic<bool>& stop);

private:
    void handle(const HttpRequest& req, HttpConnection& conn);
    void generate(const HttpRequest& req, HttpConnection& conn);

    const Engine& engine_;
    ServerOptions options_;
    Scheduler scheduler_;
    HttpServer http_;
};

}  // namespace engine
