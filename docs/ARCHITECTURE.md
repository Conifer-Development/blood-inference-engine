# Architecture

One package, `bie`, pinned to Blood 0.0.23. Everything is Blood: no C, no FFI, no ML library. The
only dependency is Blood's own `http` package, for the server.

| Module | Namespace | Files | Job |
|---|---|---|---|
| Kernels | `bie.kernel` | `src/kernel/` | Block formats, SIMD dot products, threaded matmul, norms, softmax |
| GGUF | `bie.gguf` | `src/gguf/` | Parse metadata and tensor tables from a mapped file |
| Tokenizer | `bie.tok` | `src/tok/` | Byte-level BPE, special tokens, streaming UTF-8, chat templates |
| Model | `bie.model` | `src/model/` | Qwen2 and Llama forward pass: GQA, RoPE, KV cache |
| Sampling | `bie.sample` | `src/sample/` | Greedy, temperature, top-k, top-p, seeded |
| Scheduler | `bie.sched` | `src/sched/` | Continuous batching over KV cache slots |
| Server | `bie.server` | `src/server/` | OpenAI-compatible HTTP API |
| CLI | `bie` | `src/main.blood` | `inspect`, `tokenize`, `generate`, `bench`, `serve` |

## Rules that cross modules

- **The model file stays mapped.** `main` owns the `std.ReadMap` and lends `data: [u8]` down. Modules
  store byte offsets and lengths, never views, so no struct borrows the file.
- **A file is untrusted input.** Bad GGUF bytes return an error. They never trap, over-allocate from
  a length field, or index past the end.
- **`Tasks` is the only authority compute code needs.** `main` provides `std.tasks.PoolTasks`.
- **No allocation per token** in the forward pass once buffers are warm.
- **Kernels have a scalar twin.** Each SIMD kernel is tested against plain scalar code.

## Interfaces

These signatures are fixed. Change one only with the lead's agreement, since other modules are
written against them. Add whatever else a module needs.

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
pub fn File.tensors(f: File) -> view [TensorInfo]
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
pub fn Tokenizer.bos(t: Tokenizer) -> Option<u32>              // set only when add_bos_token is true
pub fn Tokenizer.vocab_size(t: Tokenizer) -> u64

/// Holds back an incomplete UTF-8 sequence until its last byte arrives.
pub struct StreamDecoder { .. }
pub fn StreamDecoder.new() -> StreamDecoder
pub fn StreamDecoder.push(mut d: StreamDecoder, bytes: [u8]) -> str
pub fn StreamDecoder.finish(mut d: StreamDecoder) -> str       // U+FFFD for a truncated tail

pub struct ChatMessage { pub role: str, pub content: str }
/// Token ids for a chat, ending with the assistant header. Message text is encoded without
/// `parse_special`, so a user can't inject control tokens.
pub fn Tokenizer.encode_chat(t: Tokenizer, messages: [ChatMessage]) -> Vec<u32> fails { Error }
```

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

### `bie.sample`

```blood
@derive(Copy) pub struct Params { pub temperature: f32 = 0.0, pub top_k: u32 = 0, pub top_p: f32 = 1.0, pub seed: u64 = 0 }
pub struct Sampler { .. }
pub fn Sampler.new(p: Params) -> Sampler
pub fn Sampler.pick(mut s: Sampler, logits: [f32]) -> u32      // temperature 0 is greedy, NaN never wins
```

### `bie.sched`

```blood
pub struct Request { pub id: u64, pub prompt: Vec<u32>, pub max_tokens: u64, pub params: bie.sample.Params, pub stops: Vec<str> }
@derive(Copy, Eq, Show) pub enum Finish { Stop, Length, Cancelled }
pub enum Event {
    Text { id: u64, text: str }
    Done { id: u64, finish: Finish, prompt_tokens: u64, completion_tokens: u64 }
}
pub struct Engine { .. }
pub fn Engine.new(slots: u64, ctx: u64, max_batch: u64, vocab: u64) -> Engine
pub fn Engine.submit(mut e: Engine, move r: Request) fails { Refused }   // empty prompt, or prompt >= ctx
pub fn Engine.cancel(mut e: Engine, id: u64)
pub fn Engine.has_work(e: Engine) -> bool
/// One scheduling round: admit waiting requests to free slots, build one batch that mixes prompt chunks
/// with one decode step per running sequence, run it, sample, and append events.
pub fn Engine.step(mut e: Engine, t: bie.tok.Tokenizer, mut events: Vec<Event>, forward: ([bie.model.Step], mut Vec<f32>) -> ())
```

### `bie.server`

```blood
pub struct Options { pub host: str = "127.0.0.1", pub port: u16 = 8080, pub slots: u64 = 4, pub ctx: u64 = 2048, pub model_id: str }
```

`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/completions`, with and
without `"stream": true`. Errors use OpenAI's `{"error": {"message", "type", "param", "code"}}` shape.
One thread owns the engine. The HTTP reactor hands it requests over a channel and never blocks on it.
A client that disconnects cancels its request and frees the slot.
