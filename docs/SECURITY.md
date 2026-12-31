# Security

What an attacker can reach, what is still open, and what held when we attacked it. The review covers the
tree at `4c27b30`, and the fixes came after it. The audio endpoints are newer: their tests are listed at the end.

## Who is trusted

- **The model file is not.** It may come from anyone. A bad one must end in an error, never in a trap, a hang or
  memory out of proportion to its size.
- **A PyTorch checkpoint can't run anything here.** Loading one in Python can, because its pickle is a program. `bie` never runs it: it
  reads the few operations that describe plain tensors, and refuses a file that asks for anything else, with the name of what it asked for.
- **HTTP clients are not**, and neither are they trusted with each other's text.
- **There is no TLS,** and no key unless you set `--api-key-file`. One address gets at most half of the connections, but there is no limit on
  how often it asks. The default address is `127.0.0.1`. Before you use `--host 0.0.0.0`, set a key and put a reverse proxy in front that limits rates.
  See [Running it in production](production.md).
- **`/v1/completions` reads control tokens** such as `<|im_end|>` in the prompt, as raw completion APIs do. Whoever
  builds a prompt there from someone else's text must use `/v1/chat/completions` instead.
- A trap, which is a bug, ends every client's request. The server then [starts again by itself](production.md#what-happens-when-it-fails). Somebody who
  knows a request that traps can still keep it down: the pauses between starts grow to 30 seconds.

## Open findings

### Many addresses together can fill the server

The server holds at most 256 connections by default (more with many slots). One address gets half of them, and a whole /64 network of IPv6 counts as one, but
two addresses can hold all. A client has 10 seconds to send a request, or 60 on a server with `--asr`, and may start again at once. Memory
stays bounded. Behind a reverse proxy all clients share the proxy's address, so the limit must be the proxy's.

### Shortening the model file ends every request

The file stays mapped, so reading a page past its new end raises `SIGBUS`. `cp new.gguf model.gguf` over a file in use is
enough. The server says so and starts again, but only once the file is whole. Replace a model by renaming a new file over it. Every listener in a folder, Kokoro and the English Kitten voices are safe
from this once the server listens, because they read nothing of their files any more. Another Kitten language reads its two files once, when somebody
first asks for it.

### Response time tells whether someone else sent a prompt

A slot's cache is reused for any client whose prompt starts the same way. No text crosses over, but the time saved shows:
on SmolLM2-135M Q8_0 a 900-word prompt that another client had sent took 17 ms, a new one 483 ms. Use `--isolate` when
clients don't trust each other. It turns that reuse off, and conversations then compute their whole history every turn.

### Recordings take memory

A server with `--asr` holds up to four recordings of the largest size (`--max-audio`, 25 MiB) at once, or as many bytes of
smaller ones, and answers the rest with a 429. A small MP3 or FLAC can unpack to hundreds of times its size, so the
server also stops unpacking while 307 MB of samples, four recordings of 20 minutes, wait for the model. The others wait as they came, except WAV and MP3 files
that can't unpack to much, going by their size: they may take 77 MB more, so that a sentence doesn't wait for the hours of others. Those that
can't unpack to much go first, and a FLAC, which could be anything, last, but the oldest is passed over at most three times in a row. Requests for
text or speech have a thread of their own and don't wait for recordings to be unpacked, but other
recordings do: the slowest file we could build, a FLAC of 1.4 MB, holds them up for 7 seconds.

### Live connections take memory and threads

A server with `--asr` and SpeedASR holds up to 12 live connections for each thread, 96 with 8 threads. A hostile one can make it keep a message of 1 MiB in pieces and
another one behind it, 21 seconds of sound that wait, or 11 from before a turn, and the 20 seconds that the model looks at: about 5 MB, so 480 MB in all. The same clients can keep half of the threads busy, or all of
them if nothing else is asked for. 96 idle ones that answer pings and send an event every 30 seconds keep others from connecting, though not from the other endpoints, and one address may hold them all
unless `--per-address` is lower than that. While less than three quarters of the places are taken, an event every ten minutes is enough.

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
| 256 idle connections locked everyone out for a minute | 10 seconds instead of 60, and one address gets half of them. See above for what is left |
| A trap, `SIGBUS` or the out-of-memory killer ended the server for good | A second process starts it again. A server that hangs is ended and started again too |
| Bodies that never end took memory on every connection | Those on their way may announce 8 of the largest in all, or 256 MiB if that is more, and one address half of that |
| A client could read its reply a byte at a time and keep it in memory for hours | It has 30 seconds and what the reply's size allows at 16 kB/s |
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
| 24 FLACs of 110 KB at once, each 20 minutes of a tone, on a server with Phonon and Kitten Pico | 993 MiB at most, and a spoken reply takes 34 ms meanwhile |
| 40 clients that never read their speech, 60 that hang up in the middle of an upload, 40 that send 20 minutes at 4 kHz | Later requests are answered. Memory grew by 1.8 GB for the last |
| Kitten voices: 4,096 characters of digits, commas, combining marks or `a. `, other scripts, emoji, and 432 clients that hang up while a long text is made | `200` or `400`, the same sound for those who stay, and 141 MB at most |
| Kitten voices in four languages: 2,808 clients that hang up before, while and after a language loads, beside 936 that stay; a language's files cut, emptied, removed or swapped under a running server; `bie speak` with 120 damaged copies | The same sound for those who stay, and 208 MB at most. `500` without a path for the damaged language, which works again once its files do. English isn't affected. 110 copies were refused in one line, and 10 with one flipped bit were spoken with |
| SpeedASR's checkpoint with 2,800 damaged copies of the real file, and a small one damaged 60,000 times: other operations, names, lengths, offsets and zip entries | Refused with a message, or the damage was in a weight |
| SpeedASR: 66 uploads cut short and 222 clients that hang up, beside four that stay | Those who stay get the right text, and memory stays under 640 MB |
| Phonon's folder with 71 damaged copies of its two files: flipped bits, cuts, additions; also a folder or a pipe in place of a file | Refused in one line, since only the published files load |
| Phonon: 66 uploads cut short and 222 clients that hang up, beside four that stay; its files cut to nothing under a running server | Those who stay get the right text, and memory stays under 700 MB |
| The encoder, talker and speech decoder with 310 damaged headers, and with NaN, infinite and random weights | Refused, or runs to the end |
| WebSocket: frames without a mask, with reserved bits, unknown types, lengths in the long form or up to `2^64 - 1`, pings in pieces, text that isn't UTF-8, 3,000 random starts | The connection ends with the code that the standard has for it. A length over 1 MiB is refused before the message comes |
| Live connections that hang up in the middle of a sentence, flood the server without reading, or send a flood of pings | Their streams are gone at once, the others get their text, and a flood gets no more than 64 KiB of answers ahead |
| Secrets in errors | They repeat the client's own input and the model's id. No paths, no other request's text |

One oddity: a client that closes its sending side before the reply gets no completion, because the server takes it for a
hang-up.

## Tests

For sound: `src/audio/wav_tests.blood` (damaged, endless and NaN files), `src/server/audio_tests.blood` and `src/codec` and
`src/quant` with damaged model files, `src/app/kitten_tests.blood` and `src/app/tongues_tests.blood` with damaged folders, `src/safe/torch_tests.blood` with damaged checkpoints, `src/app/speedasr_tests.blood`, `src/app/phonon_tests.blood`, `src/app/beside_tests.blood` and `src/parakeet/pool_tests.blood`. For the rest, `src/app/hostile_fuzz_tests.blood`, `src/server/wire_abuse_tests.blood`, `src/server/socket_tests.blood`, `src/server/turns_tests.blood`, `src/server/live_abuse_tests.blood` and `src/sched/stops_abuse_tests.blood`, next to the
older mutation tests for the parser and the vocabulary. `src/server/e2e.py` has the slow, hostile and foreign clients. `src/server/porter_tests.blood` has the limits
for one address. `tests/crash.py` makes a server with a fake engine crash, hang and stop in every way we know, and `tests/survive_real.py` does it to the real one.
