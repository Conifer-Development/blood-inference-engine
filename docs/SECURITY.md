# Security

What an attacker can reach, what is still open, and what held when we attacked it. The review covers the
tree at `4c27b30`, and the fixes came after it. The audio endpoints are newer: their tests are listed at the end.

## Who is trusted

- **The model file is not.** It may come from anyone. A bad one must end in an error, never in a trap, a hang or
  memory out of proportion to its size.
- **HTTP clients are not**, and neither are they trusted with each other's text.
- **There is no TLS and no limit per client,** and no key unless you set `--api-key-file`. The default address is
  `127.0.0.1`. Before you use `--host 0.0.0.0`, set a key and put a reverse proxy in front that limits rates and buffers
  slow requests.
- **`/v1/completions` reads control tokens** such as `<|im_end|>` in the prompt, as raw completion APIs do. Whoever
  builds a prompt there from someone else's text must use `/v1/chat/completions` instead.
- Any trap ends the whole process, and every client's request with it.

## Open findings

### A few hundred slow connections can fill the server

The server holds at most 256 connections by default (more with many slots) and resets the rest. A client has 10 seconds
to send a request, or 60 on a server with `--asr`, and may start again at once, so somebody who keeps 256 connections open can keep others out. Memory
stays bounded. A limit per address needs a proxy or a change to the `http` package.

### Shortening the model file kills the server

The file stays mapped, so reading a page past its new end raises `SIGBUS`. `cp new.gguf model.gguf` over a file in use is
enough. Replace a model by renaming a new file over it, or stop the server first.

### Response time tells whether someone else sent a prompt

A slot's cache is reused for any client whose prompt starts the same way. No text crosses over, but the time saved shows:
on SmolLM2-135M Q8_0 a 900-word prompt that another client had sent took 17 ms, a new one 483 ms. Use `--isolate` when
clients don't trust each other. It turns that reuse off, and conversations then compute their whole history every turn.

### Recordings take memory

A server with `--asr` holds up to four recordings of the largest size (`--max-audio`, 25 MiB) at once, or as many bytes of
smaller ones, and answers the rest with a 429. They grow when they are unpacked to 16 kHz: 16-bit sound at 16 kHz to twice
its size, and 8-bit sound at 4 kHz, the worst case, to 16 times. One recording is at most 20 minutes, 77 MB. So with the
defaults, hostile clients can make the server use about 1.7 GB. Lower `--max-audio` if that is too much.

### A voice can be made to say anything

The server says whatever text a client sends, in one of the model's own voices. It adds no watermark. It can't copy a
voice from a recording.

### Some chat formats mark turns with plain text

Mistral v0.1 (`[INST]`) and TinyLlama (`<|user|>`) have no control tokens for this, so a message can imitate a turn.
The formats of Qwen, Llama 3 and SmolLM have them, and there it can't.

## Fixed since the review

| Finding | Fix |
|---|---|
| 64 prompts of 1 MB stopped every stream for 11 s | A thread of its own tokenizes, shortest prompt first, and a prompt with too many bytes for the context is refused unread |
| 256 idle connections locked everyone out for a minute | 10 seconds instead of 60. See above for what is left |
| Files that mark `<\|im_start\|>` as user-defined let a message forge a system turn | Tokens that structure a chat are always control tokens |
| A 1 MB file could claim any amount of memory | The cache is compared with the memory that is free, and refused with a message |
| A 40,000-byte token made encoding quadratic | Such a file is refused |
| Stop strings cost the square of the text they hold back | A linear search, and at most 1024 bytes per stop string |
| Web pages could use a server on localhost | Requests from another origin or with a foreign `Host` get a 403, unless `--cors` or an API key is set |
| `inspect` printed a file's terminal codes | Control characters are replaced |

## What held

| Attack | Result |
|---|---|
| Lengths, counts, offsets and dimensions at 0, just past the end and `2^64 - 1`; overflowing products; alignment 0, 1 and `2^31`; nested arrays; repeated names; truncation | Refused with an error, about 3 MB of memory |
| A metadata array of 3 million tiny strings | 196 MB for a 25 MB file, in 0.2 s |
| Weights that are NaN, infinite, denormal or random bits, in all four formats; zero, NaN and infinite RoPE factors | Runs to the end |
| A config that disagrees with its tensors | Refused |
| A vocabulary larger or smaller than the embedding | Runs, or refuses the prompt. Such a file would be better refused at loading |
| `Content-Length` with `Transfer-Encoding`, repeated, signed, hex or overflowing lengths, folded headers, bare LF, chunk tricks | `4xx` or `501`, and the connection closes. Nothing after it is read as a request |
| 100 KB headers and paths, 2000 headers, bodies over 1 MB, chunked or not | `431`, `414`, `413` |
| JSON nested 500,000 deep, bad UTF-8, `1e999`, `NaN`, 900,000-digit numbers, 70,000 keys | `400` or a correct answer, in 10 ms or less |
| 30 pipelined completions | Answered in order, each with its own text |
| 3000 connections; 2000 requests dropped as soon as they were sent | Bounded memory, and the server answers 0.2 s after the drops |
| Control tokens in chat messages, for files that mark them as control | Encoded as plain text |
| 1 MB of combining marks, Hangul, spaces, digits or near misses of `<tool_call>` | 0.02 to 0.28 s |
| One client getting another's text through a reused slot | Not found. `any interleaving gives each request what it would get alone` checks it |
| 1,500 mutated upload forms, 1,150 WAV headers with odd rates, channels and sizes, 50 odd texts and fields, on a real voice server | `200`, `400` or `404`, and the server stays up |
| 40 clients that never read their speech, 60 that hang up in the middle of an upload, 40 that send 20 minutes at 4 kHz | Later requests are answered. Memory grew by 1.8 GB for the last |
| The encoder, talker and speech decoder with 310 damaged headers, and with NaN, infinite and random weights | Refused, or runs to the end |
| Secrets in errors | They repeat the client's own input and the model's id. No paths, no other request's text |

One oddity: a client that closes its sending side before the reply gets no completion, because the server takes it for a
hang-up.

## Tests

For sound: `src/audio/wav_tests.blood` (damaged, endless and NaN files), `src/server/audio_tests.blood` and `src/codec` and
`src/quant` with damaged model files. For the rest, `src/app/hostile_fuzz_tests.blood`, `src/server/wire_abuse_tests.blood` and `src/sched/stops_abuse_tests.blood`, next to the
older mutation tests for the parser and the vocabulary. `src/server/e2e.py` has the slow, hostile and foreign clients.
