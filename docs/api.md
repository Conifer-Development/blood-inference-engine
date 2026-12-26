# HTTP API

`bie serve MODEL.gguf` answers the parts of OpenAI's API listed here. The base URL is
`http://127.0.0.1:8080/v1` unless you change `--host` or `--port`. `--api-key-file FILE` makes every request but
`/health` need `Authorization: Bearer KEY`, with the key in that file. Without it, any key is accepted.

| Method and path | Does |
|---|---|
| `POST /v1/chat/completions` | Answers a list of messages |
| `POST /v1/completions` | Continues a text |
| `GET /v1/models` | Lists the one loaded model |
| `GET /v1/models/{name}` | Describes it, or 404 |
| `GET /metrics` | Counters and histograms for Prometheus |
| `GET /health` | Returns `{"status":"ok"}` while the server is up |

## Request fields

| Field | Values | Default |
|---|---|---|
| `messages` | Chat only, required. Roles `system`, `developer` (read as `system`), `user`, `assistant`. Content is a string or an array of `text` parts | |
| `prompt` | Completions only, required. One string | |
| `model` | The loaded model's name. Any other name is a 404 | the loaded model |
| `max_tokens` | 1 or more. Values above `--ctx` are lowered to it | chat: until the context is full. Completions: 16 |
| `max_completion_tokens` | Chat only. Wins over `max_tokens` | |
| `temperature` | 0 to 2. 0 always takes the likeliest token | 1 |
| `top_p` | 0 to 1 | 1 |
| `top_k` | 0 or more, 0 for all. Not part of OpenAI's API | 0 |
| `min_p` | 0 to 1. Drops tokens less likely than this share of the likeliest one. Not part of OpenAI's API | 0 |
| `presence_penalty`, `frequency_penalty` | -2 to 2. Lower the score of tokens the reply already has, once or per use | 0 |
| `repetition_penalty` | Above 0, up to 2. Also counts the prompt. Not part of OpenAI's API | 1 |
| `logit_bias` | `{"TOKEN ID": BIAS}`, up to 1024 tokens, each from -100 to 100 | none |
| `chat_template_kwargs` | Chat only. `{"enable_thinking": false}` turns off the thinking of Qwen3 and SmolLM3. Not part of OpenAI's API | thinking on |
| `n` | 1 to 128, and no more than `--slots` and `--queue` together. The prompt is computed once, unless the server runs with `--isolate` | 1 |
| `seed` | A 64-bit integer. With `n`, each choice gets its own | random |
| `stop` | A string, or up to 4 of them, each up to 1024 bytes. The reply ends before the stop string | none |
| `stream` | `true` sends server-sent events | `false` |
| `stream_options` | `{"include_usage": true}` adds a last chunk with token counts. Needs `stream` | |

`null` means the default.

Labels such as `user` and `metadata` are accepted and ignored. Fields for features this server lacks, such as
`tools`, `logprobs` and `response_format`, are accepted only with a value that asks for
nothing (`[]`, `false`, `{"type": "text"}`). Any other value, and any unknown field, is an error, so you
never get a reply that quietly ignored part of your request.

Two details about prompts:

- **Chat** text is always plain text. `<|im_end|>` inside a message is not a control token.
- **Completions** text is raw. `<|im_start|>` in it is a control token, and no chat template is applied.

If the first message isn't a `system` message, the model's own template may add one. Qwen2.5's does.

## Streaming

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Say hi."}],
  "temperature": 0,
  "max_tokens": 1,
  "stream": true,
  "stream_options": {"include_usage": true}
}'
```

```text
data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"length"}],"usage":null}

data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[],"usage":{"prompt_tokens":32,"completion_tokens":1,"total_tokens":33}}

data: [DONE]
```

An error after the stream has started comes as an event with an `error` object.

## Errors

Errors have OpenAI's shape:

```json
{"error":{"message":"'tools' isn't supported by this server.","type":"invalid_request_error","param":"tools","code":"unsupported_parameter"}}
```

| Status | When |
|---|---|
| 400 | The body isn't valid, a field isn't supported, or the prompt doesn't fit the context (`context_length_exceeded`) |
| 401 | The key is missing or wrong |
| 403 | A web page of another origin sent it, or its `Host` isn't this machine (see below) |
| 404 | No such path, or no such model (`model_not_found`) |
| 405 | Wrong method for the path |
| 408 | The request took over 10 seconds to arrive |
| 413 | The body is over 1 MiB, or `--max-body` |
| 429 | Every slot is busy and the queue is full. `Retry-After` is set |
| 500 | The engine couldn't run the request, for example when the model's chat template isn't known |

## Web pages

A browser lets any page send requests to servers on your machine, so the server turns pages away unless you allow
them. `--cors https://example.com` lets pages of that origin use the API, and `--cors '*'` lets all of them.

Pages from this machine, on any port, are let in, but a browser shows them the reply only with `--cors`.

Without an API key, a server on `127.0.0.1` also refuses requests whose `Host` isn't a name for this machine. If a reverse
proxy passes on its own host name, use an API key or have the proxy send `Host: localhost`.

## Load and shutdown

- `--slots` requests run at once and `--queue` more wait. The next one gets a 429.
- A client that disconnects cancels its request and frees its slot.
- `SIGINT` (Ctrl-C) and `SIGTERM` stop new connections. Open requests get up to 30 seconds to finish.
