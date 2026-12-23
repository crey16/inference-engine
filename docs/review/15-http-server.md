# Review 15: the HTTP server

Read `docs/server.md`, then `src/http.cpp` (parse_http_request, HttpServer::serve,
handle_connection), `src/json.cpp` (the Parser class), and `src/server.cpp`. Search for
`REVIEW(` (new spots: `json`, `recursive-descent`, `surrogates`, `http-parsing`,
`thread-per-connection`, `constant-time-compare`, `server-sent-events`).

## What to understand
1. **What HTTP is on the wire:** request line, headers, blank line, Content-Length bytes. Why the
   parser must cope with data arriving in pieces.
2. **Sockets:** socket, bind, listen, accept, recv, send, close. What SIGPIPE is and why the
   server ignores it.
3. **Recursive-descent parsing:** one function per grammar rule; why the depth limit exists.
4. **UTF-8 and UTF-16 surrogates** in JSON strings.
5. **Threads in the server:** connection threads vs the scheduler thread; why the scheduler
   never writes to a socket (streaming queue, client_gone flag).
6. **Defensive limits:** body and header sizes, timeouts, connection cap, queue cap. What each
   one prevents.
7. **Security basics:** localhost by default, API key from the environment, constant-time
   comparison, why there is no TLS here and what to put in front.
8. **The bug the tests found:** the scheduler's load count was only updated when requests
   joined, so after the first request the server would have reported itself busy forever.

## Questions an interviewer could ask
- Walk through what happens from `curl` to the generated text coming back.
- How does streaming work (SSE vs WebSockets vs chunked encoding)?
- Thread-per-connection vs an event loop (epoll/kqueue): trade-offs?
- How would you add backpressure, timeouts, or request cancellation?
- Why compare API keys in constant time?
- Why does batching not help 4 short-answer requests here, and what would? (prefix caching)

## Try it
- `./build/engine serve models/smollm2-135m` and use the curl lines in `docs/server.md`.
- `curl -N` with `"stream": true` and press Ctrl-C half way: watch `/health` go back to load 0.
