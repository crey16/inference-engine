// A minimal HTTP/1.1 server: enough to serve a JSON API to one application.
// One request per connection (the response ends with "Connection: close").
// POSIX sockets (macOS, Linux, WSL).
#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <map>
#include <string>

namespace engine {

struct HttpRequest {
    std::string method;                          // "GET", "POST", ...
    std::string path;                            // "/generate" (query string removed)
    std::map<std::string, std::string> headers;  // names in lower case
    std::string body;
};

// REVIEW(http-parsing): An HTTP request is text lines ending in "\r\n": the
// request line ("POST /generate HTTP/1.1"), header lines ("Name: value"), an
// empty line, then exactly Content-Length bytes of body. Bytes arrive from
// the network in arbitrary pieces, so the parser is called again with the
// whole buffer each time more arrives, until it says Done or Error.
struct HttpParse {
    enum class Status { Incomplete, Done, Error };
    Status status = Status::Incomplete;
    HttpRequest request;  // when Done
    int error_code = 0;   // when Error: the HTTP status to answer with (400, 413, ...)
    std::string error;
};
HttpParse parse_http_request(const std::string& buffer, size_t max_header_bytes = 16 * 1024,
                             size_t max_body_bytes = 1024 * 1024);

const char* http_status_text(int code);
// A complete response with Content-Length and Connection: close.
std::string http_response(int code, const std::string& content_type, const std::string& body);

// The client side of one accepted connection.
class HttpConnection {
public:
    explicit HttpConnection(int fd) : fd_(fd) {}
    // Sends all bytes. Returns false if the client has gone away.
    bool write(const std::string& data);
    bool closed() const { return closed_; }

private:
    int fd_;
    bool closed_ = false;
};

class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest&, HttpConnection&)>;

    // Binds and listens; throws std::runtime_error on failure. Port 0 picks a
    // free port (see port()).
    HttpServer(const std::string& host, int port, size_t max_connections = 64);
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    int port() const { return port_; }

    // REVIEW(thread-per-connection): Each accepted connection gets its own
    // thread, which reads the request, calls `handler`, and closes. Simple,
    // and fine for tens of clients; thousands would need an event loop
    // (epoll/kqueue). Over max_connections, new clients get 503 at once.
    // Returns when `stop` becomes true, after open connections finish.
    void serve(const Handler& handler, const std::atomic<bool>& stop);

private:
    int listen_fd_ = -1;
    int port_ = 0;
    size_t max_connections_;
};

}  // namespace engine
