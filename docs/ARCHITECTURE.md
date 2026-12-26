# Architecture

One package, `bie`, pinned to Blood 0.0.23. The engine is all Blood: no C, no FFI, no ML library. The
only dependency is Blood's own `http` package, for the server. Proofs in [Rattle](#the-rattle-track) sit
beside it and are never needed to build or run it.

| Module | Namespace | Files | Job |
|---|---|---|---|
| Kernels | `bie.kernel` | `src/kernel/` | Block formats, SIMD dot products, threaded matmul, norms, softmax |
| GGUF | `bie.gguf` | `src/gguf/` | Parse metadata and tensor tables from a mapped file |
| Tokenizer | `bie.tok` | `src/tok/` | Byte-level and SentencePiece BPE, special tokens, streaming UTF-8, chat templates |
| Model | `bie.model` | `src/model/` | Qwen2, Qwen3 and Llama forward pass: GQA, RoPE, KV cache |
| Sampling | `bie.sample` | `src/sample/` | Greedy, temperature, top-k, top-p, seeded |
| Scheduler | `bie.sched` | `src/sched/` | Continuous batching over KV cache slots |
| Server | `bie.server` | `src/server/` | OpenAI-compatible HTTP API |
| Commands | `bie.app` | `src/app/` | `inspect`, `tokenize`, `generate`, `bench`, `serve`, and the closure that joins server and scheduler |
| Entry point | `bie` | `src/main.blood` | Reads the arguments, prints errors |

## Rules that cross modules

- **The model file stays mapped.** `bie.app.run` owns the `std.ReadMap` and lends `data: [u8]` down. Modules
  store byte offsets and lengths, never views, so no struct borrows the file.
- **A file is untrusted input.** Bad GGUF bytes return an error. They never trap, over-allocate from
  a length field, or index past the end.
- **`Tasks` is the only authority compute code needs.** `main` provides `std.tasks.PoolTasks`.
- **No allocation per token** in the forward pass once buffers are warm.
- **Kernels have a scalar twin.** Each SIMD kernel is tested against plain scalar code.

## Interfaces

The calls that cross a module boundary. The code has the full documentation.

### `bie.kernel`

`DType`, `BLOCK`, `DType.from_ggml/block_len/block_bytes/row_bytes` are in `src/kernel/dtype.blood`.

```blood
/// Reusable buffers for `matmul` (quantized activations, partial results).
pub struct Scratch { .. }
pub fn Scratch.new() -> Scratch

/// `y[i * rows + r] = dot(w.row(r), x.row(i))` for `n` input rows of `cols` floats.
/// `w` is `rows` rows of `cols` weights in format `t`. Splits work across `Tasks`.
pub fn matmul(t: DType, w: [u8], rows: u64, cols: u64, x: [f32], n: u64, mut y: [f32], mut s: Scratch)
    needs { std.tasks.Tasks }

pub fn dequantize(t: DType, src: [u8], mut out: [f32])
pub fn dot(a: [f32], b: [f32]) -> f32
pub fn axpy(a: f32, x: [f32], mut y: [f32])
pub fn softmax(mut x: [f32])
/// `out = x / sqrt(mean(x^2) + eps) * weight`
pub fn rms_norm(x: [f32], weight: [f32], eps: f32, mut out: [f32])
/// `gate = silu(gate) * up`
pub fn silu_mul(mut gate: [f32], up: [f32])
```

GGUF stores dims innermost first: a weight of dims `[cols, rows]` is `rows` rows of `cols`.

### `bie.gguf`

```blood
pub struct TensorInfo { pub name: str, pub dims: Vec<u64>, pub dtype: bie.kernel.DType, pub offset: u64, pub bytes: u64 }
pub struct File { .. }                       // owns metadata and tensor table, no views of the input
pub fn parse(bytes: [u8]) -> File fails { Error }   // `offset` is absolute and checked against the file size
pub fn File.get_u64(f: File, key: str) -> Option<u64>      // any integer type that fits
pub fn File.get_f32(f: File, key: str) -> Option<f32>
pub fn File.get_bool(f: File, key: str) -> Option<bool>
pub fn File.get_str(f: File, key: str) -> Option<view str>
pub fn File.get_strs(f: File, key: str) -> Option<view Vec<Vec<u8>>>   // token text isn't always UTF-8
pub fn File.get_i32s(f: File, key: str) -> Option<view Vec<i32>>
pub fn File.tensor(f: File, name: str) -> Option<view TensorInfo>
pub fn File.tensors(f: File) -> [TensorInfo]
pub fn File.metadata_keys(f: File) -> [str]
pub fn File.describe(f: File, key: str) -> Option<str>       // a value as text, for `inspect`
```

A tensor whose type isn't in `DType` fails with an error that names the tensor and the type id.

### `bie.tok`

```blood
pub struct Tokenizer { .. }
pub fn Tokenizer.from_gguf(f: bie.gguf.File) -> Tokenizer fails { Error }
/// With `parse_special`, text such as `<|im_start|>` becomes its control token. Without it, that
/// text is encoded as ordinary bytes. Never adds BOS.
pub fn Tokenizer.encode(t: Tokenizer, text: str, parse_special: bool) -> Vec<u32>
pub fn Tokenizer.piece(t: Tokenizer, id: u32) -> [u8]          // decoded bytes, empty for control tokens
pub fn Tokenizer.is_eog(t: Tokenizer, id: u32) -> bool         // end of turn or end of text
pub fn Tokenizer.bos(t: Tokenizer) -> Option<u32>              // for raw prompts, if the model wants one
pub fn Tokenizer.vocab_size(t: Tokenizer) -> u64

/// Holds back an incomplete UTF-8 sequence until its last byte arrives.
pub struct StreamDecoder { .. }
pub fn StreamDecoder.new() -> StreamDecoder
pub fn StreamDecoder.push(mut d: StreamDecoder, bytes: [u8]) -> str
pub fn StreamDecoder.finish(mut d: StreamDecoder) -> str       // U+FFFD for a truncated tail

pub struct ChatMessage { pub role: str, pub content: str }
/// Token ids for a chat, ending with the assistant header. Message text is encoded without
/// `parse_special`, so a user can't inject control tokens.
pub fn Tokenizer.encode_chat(t: Tokenizer, messages: [ChatMessage], o: ChatOptions) -> Vec<u32> fails { Error }
/// `thinking` turns the thoughts of Qwen3 and SmolLM3 on or off, and `date` is for templates that print it.
pub struct ChatOptions { pub thinking: bool = true, pub date: Option<Date> = .None }
pub struct Date { pub year: u32, pub month: u32, pub day: u32 }
```

The chat format comes from the file's own template. `bie.tok` has no Jinja interpreter: it knows ChatML, Qwen3,
SmolLM3, Llama 3, Mistral and Zephyr templates by the expressions in them, and refuses a chat for any other.

### `bie.model`

```blood
pub struct Config { arch, vocab, dim, layers, heads, kv_heads, head_dim, ffn_dim, ctx_train, rope_base, rms_eps }
pub struct Model { pub config: Config, .. }                    // byte ranges, not views
pub fn Model.load(f: bie.gguf.File) -> Model fails { Error }

pub struct Cache { .. }
pub fn Cache.new(c: Config, slots: u64, ctx: u64) -> Cache     // a slot is one sequence

@derive(Copy) pub struct Step { pub token: u32, pub pos: u32, pub slot: u32, pub logits: bool }
/// Runs every step, writing each key and value to `(slot, pos)`. A step sees positions `0..=pos` of its own
/// slot, so steps of one slot are in rising `pos` order. Replaces `out` with `vocab` floats for each step
/// with `logits` set, in batch order.
pub fn Model.forward(m: Model, data: [u8], mut c: Cache, mut w: Workspace, batch: [Step], mut out: Vec<f32>)
    needs { std.tasks.Tasks }
pub struct Workspace { .. }
pub fn Workspace.new() -> Workspace
```

A batch goes through the layers one matrix product at a time, and each product is a parallel section of its own.
A single token takes another path, `src/model/solo.blood`, with the same bits. Its products are so short that
starting a section, about 7 us with 7 threads, costs as much as some of them. So all layers form one section. The
threads claim chunks from atomic counters, share results through atomic cells, and wait for each other by looking
at a counter, about 1 us a phase. They only read the cache, and the new position goes in after the last layer.

### `bie.sample`

```blood
@derive(Copy) pub struct Params { temperature, top_k, top_p, min_p, seed, repetition_penalty, presence_penalty, frequency_penalty }
pub struct Sampler { .. }
pub fn Sampler.new(p: Params, prompt: [u32], biases: [(u32, f32)]) -> Sampler
pub fn Sampler.pick(mut s: Sampler, logits: [f32]) -> u32      // temperature 0 is greedy, NaN never wins
pub fn Sampler.accept(mut s: Sampler, id: u32)                 // counts a generated token for the penalties
```

### `bie.sched`

```blood
pub struct Request { pub id: u64, pub prompt: Vec<u32>, pub max_tokens: u64, pub params: bie.sample.Params, pub stops: Vec<str> }
@derive(Copy, Eq, Show) pub enum Finish { Stop, Length, Cancelled }
pub enum Event {
    Text { id: u64, text: str }
    Done { id: u64, finish: Finish, prompt_tokens: u64, cached_tokens: u64, completion_tokens: u64 }
}
pub struct Engine { .. }
pub fn Engine.new(slots: u64, ctx: u64, max_batch: u64, vocab: u64) -> Engine
pub fn Engine.submit(mut e: Engine, move r: Request) fails { Refused }   // empty prompt, or prompt >= ctx
pub fn Engine.cancel(mut e: Engine, id: u64)
pub fn Engine.has_work(e: Engine) -> bool
/// One scheduling round: admit waiting requests to free slots, build one batch that mixes prompt chunks
/// with one decode step per running sequence, run it, sample, and append events. `forward` first copies
/// the cache ranges it is given: prompts that start alike are computed once.
pub fn Engine.step(mut e: Engine, t: bie.tok.Tokenizer, mut events: Vec<Event>, forward: ([CacheCopy], [bie.model.Step], mut Vec<f32>) -> ())
```

### `bie.server`

```blood
pub struct Options { host, port, slots, ctx, model_id, max_queue, drain_ms, api_key, cors, max_body, max_prompt }
/// Serves until SIGINT or SIGTERM. `engine` runs on the calling thread, once per scheduling round.
/// `tokenize` runs on a thread of its own.
pub fn serve(o: Options, tokenize: (Input) -> Result<Vec<u32>, Refusal>, engine: (mut Turn) -> ()) fails { std.sys.IoError }
pub struct Turn { pub cancels: Vec<u64>, pub jobs: Vec<Job>, pub replies: Vec<Reply>, pub busy: bool }
```

The server knows nothing about tokenizers or models. `bie.app` gives it the closures that do.

`GET /health`, `GET /metrics`, `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions` and
`POST /v1/completions`, with and without `"stream": true`. Errors use OpenAI's
`{"error": {"message", "type", "param", "code"}}` shape. The `http` package refuses malformed requests by
itself in plain text, so a layer over `std.sys.Net` turns those into the same JSON. With an API key set,
everything but `/health` needs it.

Requests go from the HTTP reactor to a reader thread, which tokenizes, and on to the one thread that owns
the engine, all over channels. The reactor never blocks on the engine, and no client can make the engine
wait. A request for `n` choices becomes `n` jobs. A client that disconnects cancels its jobs and frees
their slots. `http` closes the connection after a stream. Other replies keep it open.

## Platforms

Linux comes first. No module may depend on macOS, Metal or a GPU.

| Target | Level |
|---|---|
| Linux x86-64 with AVX2 (`linux-x64`) | Built, tested and benchmarked |
| Linux x86-64 with AVX-512 VNNI or AVX-VNNI | Same source, `BLOOD_CPU=native`, benchmarked |
| Linux x86-64 without AVX2 (`BLOOD_CPU=generic`) | Must build and give the same tokens |
| Linux arm64 (`linux-arm64`) with dot-product instructions | CI runs every test, benchmarked on a Neoverse N2 |
| macOS arm64 | Should build, since Blood supports it. Not a release target yet |

SIMD goes through `std.simd`, which has a portable form on every target.

## Performance target

Beat llama.cpp on the same CPU, GGUF file, thread count and prompt. We compare against a current release
build with its default CPU optimizations on, runs interleaved, and report medians:

1. Decode tokens per second, one sequence.
2. Prefill tokens per second, 512-token prompt.
3. Total tokens per second with 1, 4, 16 and 32 concurrent requests.
4. Time to first token under that load, and peak memory.

This is a goal, not a result. The README claims a win only for a row we measured, and lists the losses too.

## The Rattle track

[Rattle](https://github.com/anthropics/rattle) is a Rust-like language whose contracts are proved. It's a
research preview for x86-64 Linux, so the engine doesn't depend on it. It lives in `rattle/` and covers
code where a bug is silent or a hostile file could reach it:

| Piece | Contract |
|---|---|
| Q8_0 and Q4_0 integer dot products | The vector code equals the exact integer sum, and no lane overflows for any input |
| GGUF tensor ranges | Every accepted range lies inside the file, for any bytes, with no overflow |
| KV slot allocator | A position belongs to at most one sequence, and freed slots are reusable |

- **First use: an oracle.** The proved code runs on the same inputs as the Blood code, and any difference fails.
  A proof of the Rattle version is not a proof of the Blood version, and the docs say so.
- **Second use: linked in, optional.** Only if it links into a Blood binary cleanly and isn't slower than the
  Blood kernel. Rattle's theorem doesn't cover an executable that foreign code calls into, so a linked build
  can't be called verified end to end.
