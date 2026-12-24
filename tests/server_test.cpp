// Tests for the HTTP layer and the API server (src/http.*, src/server.*).
// The end-to-end tests start a real server on a free port and talk to it over
// a socket, then compare with the library API: the server must not change
// results.
#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"
#include "http.h"
#include "json.h"
#include "ops.h"
#include "server.h"
#include "test_paths.h"

using namespace engine;

namespace {

const Engine& tiny_engine() {
    static const Engine eng(test::kTinyModel, test::kTokenizer, test::backend());
    return eng;
}

int connect_to(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

void send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return;
        sent += static_cast<size_t>(n);
    }
}

std::string read_all(int fd) {
    std::string out;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

struct Response {
    int status = 0;
    std::string head, body;
};

Response call(int port, const std::string& method, const std::string& path, const std::string& body = "",
              const std::string& extra_headers = "") {
    const int fd = connect_to(port);
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra_headers;
    if (method == "POST") req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n" + body;
    send_all(fd, req);
    const std::string raw = read_all(fd);
    ::close(fd);
    Response r;
    const size_t split = raw.find("\r\n\r\n");
    r.head = raw.substr(0, split);
    r.body = split == std::string::npos ? "" : raw.substr(split + 4);
    if (raw.size() > 12) r.status = std::stoi(raw.substr(9, 3));
    return r;
}

// A server on a free port, running on its own thread for one test.
class TestServer {
public:
    explicit TestServer(ServerOptions opt = {}) {
        opt.port = 0;
        server_ = std::make_unique<Server>(tiny_engine(), opt);
        thread_ = std::thread([this] { server_->run(stop_); });
    }
    ~TestServer() {
        stop_ = true;
        thread_.join();
    }
    int port() const { return server_->port(); }

private:
    std::atomic<bool> stop_{false};
    std::unique_ptr<Server> server_;
    std::thread thread_;
};

// Prompts made of single bytes, which the tiny model (ids < 320) can read.
GenerateResult solo(const std::string& prompt, size_t max_tokens, float temperature = 0.0f,
                    uint64_t seed = 0) {
    GenerateRequest r;
    r.prompt = prompt;
    r.max_tokens = max_tokens;
    r.sampling.temperature = temperature;
    r.sampling.seed = seed;
    return tiny_engine().generate(r);
}

}  // namespace

// ---- HTTP parsing ----

TEST(HttpParse, GetAndPostInPieces) {
    HttpParse p = parse_http_request("GET /health?x=1 HTTP/1.1\r\nHost: a\r\nX-Thing:  v \r\n\r\n");
    ASSERT_EQ(p.status, HttpParse::Status::Done);
    EXPECT_EQ(p.request.method, "GET");
    EXPECT_EQ(p.request.path, "/health");
    EXPECT_EQ(p.request.headers.at("x-thing"), "v");  // lower-case name, trimmed value

    const std::string full = "POST /generate HTTP/1.1\r\nContent-Length: 11\r\n\r\nhello world";
    for (size_t cut = 0; cut < full.size(); ++cut)
        EXPECT_EQ(parse_http_request(full.substr(0, cut)).status, HttpParse::Status::Incomplete) << cut;
    p = parse_http_request(full);
    ASSERT_EQ(p.status, HttpParse::Status::Done);
    EXPECT_EQ(p.request.body, "hello world");
}

TEST(HttpParse, Errors) {
    auto code = [](const std::string& s) {
        const HttpParse p = parse_http_request(s, 1024, 100);
        return p.status == HttpParse::Status::Error ? p.error_code : 0;
    };
    EXPECT_EQ(code("POST /g HTTP/1.1\r\n\r\n"), 411);
    EXPECT_EQ(code("POST /g HTTP/1.1\r\nContent-Length: 101\r\n\r\n"), 413);
    EXPECT_EQ(code("POST /g HTTP/1.1\r\nContent-Length: -1\r\n\r\n"), 400);
    EXPECT_EQ(code("POST /g HTTP/1.1\r\nContent-Length: 1\r\ncontent-length: 1\r\n\r\nx"), 400);
    EXPECT_EQ(code("POST /g HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"), 501);
    EXPECT_EQ(code("GET /g HTTP/2.0\r\n\r\n"), 505);
    EXPECT_EQ(code("GET\r\n\r\n"), 400);
    EXPECT_EQ(code("GET nopath HTTP/1.1\r\n\r\n"), 400);
    EXPECT_EQ(code("GET / HTTP/1.1\r\nno colon\r\n\r\n"), 400);
    EXPECT_EQ(code("GET / HTTP/1.1\r\nX: " + std::string(2000, 'a')), 431);  // never ends
}

// ---- JSON to request ----

TEST(RequestFromJson, MapsEveryField) {
    bool stream = false;
    const GenerateRequest r = request_from_json(
        Json::parse(R"({"prompt":"hi","max_tokens":5,"temperature":0.7,"top_k":40,"top_p":0.9,
                        "seed":7,"stop":["\n"],"choices":[" fold"," call"],"stop_at_eos":false,
                        "stream":true})"),
        ServerOptions{}, &stream);
    EXPECT_EQ(r.prompt, "hi");
    EXPECT_EQ(r.max_tokens, 5u);
    EXPECT_FLOAT_EQ(r.sampling.temperature, 0.7f);
    EXPECT_EQ(r.sampling.top_k, 40u);
    EXPECT_FLOAT_EQ(r.sampling.top_p, 0.9f);
    EXPECT_EQ(r.sampling.seed, 7u);
    EXPECT_EQ(r.stop, std::vector<std::string>{"\n"});
    EXPECT_EQ(r.choices, (std::vector<std::string>{" fold", " call"}));
    EXPECT_FALSE(r.stop_at_eos);
    EXPECT_TRUE(stream);

    const GenerateRequest m = request_from_json(
        Json::parse(R"({"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}]})"),
        ServerOptions{}, &stream);
    ASSERT_EQ(m.messages.size(), 2u);
    EXPECT_EQ(m.messages[1].role, "user");
    EXPECT_EQ(m.messages[1].content, "u");
    EXPECT_FALSE(stream);
}

TEST(RequestFromJson, RejectsBadRequests) {
    for (const char* bad : {
             R"([])", R"({})", R"({"prompt":"a","messages":[]})", R"({"prompt":""})",
             R"({"prompt":"a","max_tokenz":3})", R"({"prompt":"a","max_tokens":0})",
             R"({"prompt":"a","max_tokens":2.5})", R"({"prompt":"a","max_tokens":100000})",
             R"({"prompt":"a","temperature":-1})", R"({"prompt":"a","top_p":0})",
             R"({"prompt":"a","choices":[]})", R"({"prompt":"a","choices":[""]})",
             R"({"prompt":"a","stop":"x"})", R"({"prompt":5})", R"({"messages":[]})",
             R"({"messages":[{"role":"robot","content":"x"}]})",
             R"({"messages":[{"role":"user"}]})", R"({"messages":[{"role":"user","content":"x","n":1}]})"}) {
        bool stream;
        EXPECT_THROW(request_from_json(Json::parse(bad), ServerOptions{}, &stream), std::runtime_error) << bad;
    }
}

// ---- End to end ----

TEST(ServerE2E, HealthAndErrors) {
    TestServer server;
    Response r = call(server.port(), "GET", "/health");
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(Json::parse(r.body).find("status")->as_string(), "ok");
    EXPECT_EQ(call(server.port(), "GET", "/nope").status, 404);
    EXPECT_EQ(call(server.port(), "GET", "/generate").status, 405);
    r = call(server.port(), "POST", "/generate", "{not json");
    EXPECT_EQ(r.status, 400);
    EXPECT_NE(Json::parse(r.body).find("error")->as_string().find("invalid JSON"), std::string::npos);
    r = call(server.port(), "POST", "/generate", R"({"prompt":"a","max_tokenz":3})");
    EXPECT_EQ(r.status, 400);
    EXPECT_EQ(Json::parse(r.body).find("error")->as_string(), "unknown field \"max_tokenz\"");
}

TEST(ServerE2E, GenerateEqualsLibrary) {
    TestServer server;
    const Response r = call(server.port(), "POST", "/generate",
                            R"({"prompt":"a b!?","max_tokens":20,"temperature":0.8,"seed":3})");
    ASSERT_EQ(r.status, 200) << r.body;
    const Json j = Json::parse(r.body);
    const GenerateResult expected = solo("a b!?", 20, 0.8f, 3);
    // The JSON writer replaces invalid UTF-8 (gibberish from the tiny model) with U+FFFD.
    EXPECT_EQ(j.find("text")->as_string(), Json::parse(Json(expected.text).dump()).as_string());
    EXPECT_EQ(j.find("generated_tokens")->as_number(), static_cast<double>(expected.ids.size()));
    EXPECT_EQ(j.find("finish_reason")->as_string(), to_string(expected.finish));
}

TEST(ServerE2E, ChoicesReturnTheIndex) {
    TestServer server;
    const Response r = call(server.port(), "POST", "/generate",
                            R"({"prompt":"a b!?","choices":["a","b","c"]})");
    ASSERT_EQ(r.status, 200) << r.body;
    const Json j = Json::parse(r.body);
    EXPECT_EQ(j.find("finish_reason")->as_string(), "choice");
    const int index = static_cast<int>(j.find("choice")->as_number());
    ASSERT_GE(index, 0);
    ASSERT_LT(index, 3);
    EXPECT_EQ(j.find("text")->as_string(), std::string(1, static_cast<char>('a' + index)));
}

// Streamed pieces, concatenated, equal the final text and the library's text.
TEST(ServerE2E, StreamingAddsUp) {
    TestServer server;
    const Response r = call(server.port(), "POST", "/generate",
                            R"({"prompt":"a b!?","max_tokens":25,"stream":true})");
    ASSERT_EQ(r.status, 200);
    EXPECT_NE(r.head.find("text/event-stream"), std::string::npos);
    std::string streamed, final_text;
    size_t pos = 0, events = 0;
    bool done = false;
    while ((pos = r.body.find("data: ", pos)) != std::string::npos) {
        const size_t end = r.body.find("\n\n", pos);
        const Json event = Json::parse(r.body.substr(pos + 6, end - pos - 6));
        const bool is_done = pos >= 7 && r.body.compare(pos - 12, 12, "event: done\n") == 0;
        if (is_done) {
            final_text = event.find("text")->as_string();
            done = true;
        } else {
            streamed += event.find("text")->as_string();
            ++events;
        }
        pos = end;
    }
    EXPECT_TRUE(done);
    EXPECT_GT(events, 1u);
    EXPECT_EQ(streamed, final_text);
    EXPECT_EQ(final_text, Json::parse(Json(solo("a b!?", 25).text).dump()).as_string());
}

// Several clients at once (batched together by the scheduler) get exactly
// what each would get alone.
TEST(ServerE2E, ConcurrentClientsGetSoloResults) {
    set_num_threads(4);
    TestServer server;
    std::vector<std::string> got(8);
    std::vector<std::thread> clients;
    for (size_t i = 0; i < got.size(); ++i)
        clients.emplace_back([&, i] {
            const std::string body = R"({"prompt":"a b!?","max_tokens":15,"temperature":1.0,"seed":)" +
                                     std::to_string(i) + "}";
            got[i] = Json::parse(call(server.port(), "POST", "/generate", body).body).find("text")->as_string();
        });
    for (std::thread& t : clients) t.join();
    for (size_t i = 0; i < got.size(); ++i)
        EXPECT_EQ(got[i], Json::parse(Json(solo("a b!?", 15, 1.0f, i).text).dump()).as_string()) << i;
    set_num_threads(1);
}

TEST(ServerE2E, ApiKey) {
    ServerOptions opt;
    opt.api_key = "s3cret";
    TestServer server(opt);
    EXPECT_EQ(call(server.port(), "GET", "/health").status, 401);
    EXPECT_EQ(call(server.port(), "GET", "/health", "", "Authorization: Bearer wrong\r\n").status, 401);
    EXPECT_EQ(call(server.port(), "GET", "/health", "", "Authorization: Bearer s3cret\r\n").status, 200);
}

// A client that disconnects mid-stream cancels its request; the server keeps
// working and its queue empties.
TEST(ServerE2E, ClientDisconnectCancels) {
    TestServer server;
    const int fd = connect_to(server.port());
    const std::string body = R"({"prompt":"a b!?","max_tokens":100,"stream":true,"stop_at_eos":false})";
    send_all(fd, "POST /generate HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    char buf[64];
    ASSERT_GT(::recv(fd, buf, sizeof buf, 0), 0);  // the stream has started
    ::close(fd);
    for (int i = 0; i < 200; ++i) {
        const Json h = Json::parse(call(server.port(), "GET", "/health").body);
        if (h.find("load")->as_number() == 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(Json::parse(call(server.port(), "GET", "/health").body).find("load")->as_number(), 0.0);
    EXPECT_EQ(call(server.port(), "POST", "/generate", R"({"prompt":"a","max_tokens":3})").status, 200);
}
