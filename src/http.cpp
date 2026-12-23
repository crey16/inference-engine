#include "http.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <list>
#include <memory>
#include <stdexcept>
#include <thread>

namespace engine {

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

HttpParse error(int code, const std::string& why) {
    HttpParse p;
    p.status = HttpParse::Status::Error;
    p.error_code = code;
    p.error = why;
    return p;
}

}  // namespace

HttpParse parse_http_request(const std::string& buffer, size_t max_header_bytes,
                             size_t max_body_bytes) {
    const size_t header_end = buffer.find("\r\n\r\n");
    if (header_end == std::string::npos) {
        if (buffer.size() > max_header_bytes) return error(431, "headers too large");
        return {};
    }
    if (header_end > max_header_bytes) return error(431, "headers too large");

    HttpRequest req;
    size_t line_start = 0;
    bool first = true;
    while (line_start < header_end) {
        size_t line_end = buffer.find("\r\n", line_start);
        if (line_end == std::string::npos || line_end > header_end) line_end = header_end;
        const std::string line = buffer.substr(line_start, line_end - line_start);
        line_start = line_end + 2;
        if (first) {
            first = false;
            const size_t a = line.find(' ');
            const size_t b = line.find(' ', a == std::string::npos ? a : a + 1);
            if (a == std::string::npos || b == std::string::npos) return error(400, "bad request line");
            req.method = line.substr(0, a);
            std::string target = line.substr(a + 1, b - a - 1);
            const std::string version = line.substr(b + 1);
            if (version != "HTTP/1.1" && version != "HTTP/1.0") return error(505, "unsupported HTTP version");
            if (req.method.empty() || target.empty() || target[0] != '/') return error(400, "bad request line");
            req.path = target.substr(0, target.find('?'));
            continue;
        }
        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) return error(400, "bad header line");
        const std::string name = lower(line.substr(0, colon));
        if (name.find_first_of(" \t") != std::string::npos) return error(400, "bad header name");
        if (req.headers.count(name) && name == "content-length") return error(400, "duplicate Content-Length");
        req.headers[name] = trim(line.substr(colon + 1));
    }
    if (first) return error(400, "empty request");

    if (req.headers.count("transfer-encoding")) return error(501, "chunked request bodies are not supported");
    size_t length = 0;
    const auto it = req.headers.find("content-length");
    if (it != req.headers.end()) {
        const std::string& v = it->second;
        if (v.empty() || v.size() > 12 || v.find_first_not_of("0123456789") != std::string::npos)
            return error(400, "bad Content-Length");
        length = std::stoull(v);
        if (length > max_body_bytes) return error(413, "body too large");
    } else if (req.method == "POST" || req.method == "PUT") {
        return error(411, "Content-Length required");
    }
    const size_t body_start = header_end + 4;
    if (buffer.size() < body_start + length) return {};  // the body has not all arrived yet
    req.body = buffer.substr(body_start, length);
    HttpParse done;
    done.status = HttpParse::Status::Done;
    done.request = std::move(req);
    return done;
}

const char* http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        default: return "Unknown";
    }
}

std::string http_response(int code, const std::string& content_type, const std::string& body) {
    std::string r = "HTTP/1.1 " + std::to_string(code) + " " + http_status_text(code) + "\r\n";
    r += "Content-Type: " + content_type + "\r\n";
    r += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    r += "Connection: close\r\n\r\n";
    r += body;
    return r;
}

bool HttpConnection::write(const std::string& data) {
    size_t sent = 0;
    while (!closed_ && sent < data.size()) {
#if defined(MSG_NOSIGNAL)
        const ssize_t n = ::send(fd_, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(fd_, data.data() + sent, data.size() - sent, 0);
#endif
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) closed_ = true;
        else sent += static_cast<size_t>(n);
    }
    return !closed_;
}

HttpServer::HttpServer(const std::string& host, int port, size_t max_connections)
    : max_connections_(max_connections) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
    const int yes = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(listen_fd_);
        throw std::runtime_error("bad host address " + host + " (use an IPv4 address)");
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 ||
        ::listen(listen_fd_, 64) != 0) {
        const std::string why = std::strerror(errno);
        ::close(listen_fd_);
        throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port) + ": " + why);
    }
    socklen_t len = sizeof addr;
    ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
    port_ = ntohs(addr.sin_port);
}

HttpServer::~HttpServer() {
    if (listen_fd_ >= 0) ::close(listen_fd_);
}

namespace {

void handle_connection(int fd, const HttpServer::Handler& handler) {
#if defined(SO_NOSIGPIPE)
    const int yes = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof yes);
#endif
    // A client that sends nothing for 10 s is dropped (it would hold a thread).
    timeval timeout{10, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    HttpConnection conn(fd);
    std::string buffer;
    char chunk[4096];
    for (;;) {
        const HttpParse p = parse_http_request(buffer);
        if (p.status == HttpParse::Status::Done) {
            try {
                handler(p.request, conn);
            } catch (const std::exception& e) {
                conn.write(http_response(500, "text/plain", std::string("internal error: ") + e.what()));
            }
            break;
        }
        if (p.status == HttpParse::Status::Error) {
            conn.write(http_response(p.error_code, "text/plain", p.error + "\n"));
            break;
        }
        const ssize_t n = ::recv(fd, chunk, sizeof chunk, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && !buffer.empty())
                conn.write(http_response(408, "text/plain", "timed out\n"));
            break;
        }
        buffer.append(chunk, static_cast<size_t>(n));
    }
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
}

}  // namespace

void HttpServer::serve(const Handler& handler, const std::atomic<bool>& stop) {
    struct Worker {
        std::thread thread;
        std::atomic<bool> finished{false};
    };
    std::list<std::unique_ptr<Worker>> workers;
    auto reap = [&] {
        for (auto it = workers.begin(); it != workers.end();) {
            if ((*it)->finished) {
                (*it)->thread.join();
                it = workers.erase(it);
            } else {
                ++it;
            }
        }
    };
    while (!stop) {
        pollfd pfd{listen_fd_, POLLIN, 0};
        const int ready = ::poll(&pfd, 1, 100);  // wake every 100 ms to check `stop`
        reap();
        if (ready <= 0) continue;
        const int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) continue;
        if (workers.size() >= max_connections_) {
            HttpConnection(fd).write(http_response(503, "text/plain", "too many connections\n"));
            ::close(fd);
            continue;
        }
        auto w = std::make_unique<Worker>();
        Worker* raw = w.get();
        raw->thread = std::thread([fd, &handler, raw] {
            handle_connection(fd, handler);
            raw->finished = true;
        });
        workers.push_back(std::move(w));
    }
    for (auto& w : workers) w->thread.join();
}

}  // namespace engine
