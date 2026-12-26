# HTTP API

`bie serve MODEL.gguf` answers the parts of OpenAI's API listed here. The base URL is
`http://127.0.0.1:8080/v1` unless you change `--host` or `--port`. API keys are ignored.

| Method and path | Does |
|---|---|
| `POST /v1/chat/completions` | Answers a list of messages |
| `POST /v1/completions` | Continues a text |
| `GET /v1/models` | Lists the one loaded model |
| `GET /health` | Returns `{"status":"ok"}` while the server is up |

## Request fields

| Field | Values | Default |
|---|---|---|
| `messages` | Chat only, required. Roles `system`, `developer` (read as `system`), `user`, `assistant`. Content is a string or an array of `text` parts | |
| `prompt` | Completions only, required. One string | |
| `model` | The loaded model's name. Any other name is an error | the loaded model |
| `max_tokens` | 1 or more. Values above `--ctx` are lowered to it | chat: until the context is full. Completions: 16 |
| `max_completion_tokens` | Chat only. Wins over `max_tokens` | |
| `temperature` | 0 to 2. 0 always takes the likeliest token | 1 |
| `top_p` | 0 to 1 | 1 |
| `top_k` | 0 or more, 0 for all. Not part of OpenAI's API | 0 |
| `seed` | A 64-bit integer | random |
| `stop` | A string, or up to 4 of them. The reply ends before the stop string | none |
| `stream` | `true` sends server-sent events | `false` |
| `stream_options` | `{"include_usage": true}` adds a last chunk with token counts. Needs `stream` | |

`null` means the default. `n` must be 1.

Labels such as `user` and `metadata` are accepted and ignored. Fields for features this server lacks, such as
`tools`, `logprobs`, `response_format` and `presence_penalty`, are accepted only with a value that asks for
nothing (`[]`, `false`, `{"type": "text"}`, `0`). Any other value, and any unknown field, is an error, so you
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
| 400 | The body isn't valid, a field isn't supported, the model name is wrong, or the prompt doesn't fit the context (`context_length_exceeded`) |
| 404 | No such path |
| 405 | Wrong method for the path |
| 413 | The body is over 1 MiB |
| 429 | Every slot is busy and the queue is full. `Retry-After` is set |
| 500 | The engine couldn't run the request, for example when the model has no ChatML template |

## Load and shutdown

- `--slots` requests run at once and `--queue` more wait. The next one gets a 429.
- A client that disconnects cancels its request and frees its slot.
- `SIGINT` (Ctrl-C) and `SIGTERM` stop new connections. Open requests get up to 30 seconds to finish.
