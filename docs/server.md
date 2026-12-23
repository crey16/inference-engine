# HTTP server (M14)

`engine serve` puts the engine behind a small JSON API so another program (for example a web
backend in Python) can use it over HTTP. Everything is hand-written: the HTTP/1.1 parser and
socket server (`src/http.*`), the JSON parser and writer (`src/json.*`) and the API
(`src/server.*`). Requests run on the continuous-batching `Scheduler` (`docs/batching.md`).

```sh
./build/engine serve models/smollm2-1.7b-instruct-q8 --port 8080
curl -s localhost:8080/generate -d '{"prompt":"The capital of France is","max_tokens":12}'
```

Options: `--host IP` (default `127.0.0.1`: only this machine), `--port N`, `--max-batch B`
(requests generating together, default 8), `--max-waiting N` (queued + running before new
requests get 503, default 64), `--prefix-cache-mb MB` (reuse the shared start of prompts,
default 512, 0 = off; `docs/prefix-cache.md`), `--api-key-env VAR` (require `Authorization: Bearer <value of
VAR>`), `--threads N`. At start-up the server runs one token through the model so the weights
are read from disk before the first real request (a cold 1.7B start costs ~2 s more).
Ctrl-C (SIGINT) or SIGTERM stops it after open connections finish.

## `POST /generate`
Body: a JSON object. Unknown fields are rejected (400), so a typo is never silently ignored.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `prompt` | string | | Plain text prompt. Give exactly one of `prompt` / `messages`. |
| `messages` | array of `{role, content}` | | A chat (`system`, `user`, `assistant`), laid out with the model's chat format. |
| `max_tokens` | integer 1-1024 | 32 | Most tokens to generate. |
| `temperature` | number 0-10 | 0 | 0 = greedy. |
| `top_k` | integer | 0 | 0 = no limit. |
| `top_p` | number (0, 1] | 1 | 1 = no limit. |
| `seed` | integer | 0 | Same seed and settings, same output. |
| `stop` | array of strings (max 16) | | Stop when any appears; not included in the text. |
| `choices` | array of strings (max 256) | | Output is exactly one of these (`docs/constrained-output.md`). |
| `stop_at_eos` | bool | true | Stop at the end-of-text token. |
| `stream` | bool | false | Stream the text as Server-Sent Events. |

Response (200):
```json
{"text":" Paris.","finish_reason":"end_of_text","choice":null,"prompt_tokens":6,
 "generated_tokens":2,"cached_tokens":0,"prefill_seconds":0.031,"decode_seconds":0.012}
```
`finish_reason` is one of `length`, `end_of_text`, `stop_string`, `cancelled`, `choice`.
With `choices`, `choice` is the index of the chosen string. Text that ends inside a multi-byte
character (possible with `max_tokens`) has the broken bytes replaced by U+FFFD, so the JSON is
always valid.

### Streaming
With `"stream": true` the response is `text/event-stream`: one event per piece of text, as soon
as it is safe to show (never part of a character or of a stop string), then a final `done`
event with the same object as the non-streaming response:
```
data: {"text":" Paris"}

data: {"text":"."}

event: done
data: {"text":" Paris.","finish_reason":"end_of_text",...}
```
If the client disconnects, its request is cancelled at the next step. The batch thread never
writes to a socket: pieces go through a per-connection queue, so a slow client cannot slow the
others.

## `GET /health`
`{"status":"ok","load":0,"max_batch":8,"layers":24,"hidden_size":2048}`; `load` is the number of
requests waiting or running.

## Errors
JSON `{"error": "..."}` with status 400 (bad JSON or field, with a message naming it), 401
(API key), 404, 405, 411/413/431 (missing length, body over 1 MB, headers over 16 KB), 503
(over `--max-waiting` or too many connections), 500 (unexpected).

## Example client (Python, standard library only)
```python
import json, urllib.request
body = {"messages": [{"role": "user", "content": "Pick one: red or blue?"}],
        "choices": ["red", "blue"]}
req = urllib.request.Request("http://127.0.0.1:8080/generate", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["text"])
```

## Security
- Listens on `127.0.0.1` by default. With `--host 0.0.0.0` it prints a warning unless an API
  key is set.
- The API key is read from an environment variable (not the command line, where other users
  could see it in the process list) and compared in constant time.
- There is no TLS. To reach it over the internet, put it behind a reverse proxy or tunnel that
  provides HTTPS, and set an API key.
- Limits: 1 MB bodies, 16 KB headers, 10 s to send a request, 64 connections, JSON nesting 64,
  `max_tokens` up to 1024, at most 64 requests waiting.

## Design
- **Thread per connection.** Each connection is read, answered and closed by its own thread
  (one request per connection, `Connection: close`). Simple and fine for tens of clients.
- **One scheduler thread** runs all generation (`docs/batching.md`). Connection threads only
  parse, submit, wait on the `std::future`, and write.
- **Parsing is separate from sockets** (`parse_http_request` works on a string), so it is tested
  on strings: requests arriving in pieces, every error code.

## Tests
`tests/server_test.cpp`: HTTP parsing (pieces, 10 error cases), JSON-to-request mapping (every
field, 18 bad requests), and end to end over real sockets on a free port: health and errors,
results equal to the library's, choices, streaming (pieces add up to the final text),
8 concurrent clients equal to solo runs, API key, and a client that disconnects mid-stream
(its request is cancelled, the queue empties, the server keeps working). ThreadSanitizer clean.

## Measured (1.7B Q8_0, 6 threads, poker-style chat prompt of ~70 tokens with 3 choices)
| Clients at once | All answered after | Fastest / slowest reply |
|---|---|---|
| 1 | 0.31 s | 0.31 s |
| 4 | 1.20 s | 0.30 / 1.20 s |
| 8 | 2.40 s | 0.31 / 2.40 s |

These requests are almost all prompt and only 1-2 generated tokens. Prompt processing is
already compute-bound, so batching cannot speed it up (batching helps generation, see
`docs/batching.md`). What helps is reusing the part of the prompt that every request shares
(system message, chat template): with the prefix cache, 4 clients take 0.69 s on the first
round and 0.13 s when prompts repeat (`docs/prefix-cache.md`).
