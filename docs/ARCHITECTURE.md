# Architecture

One package, `bie`, pinned to Blood 0.0.23. The engine is all Blood: no C, no FFI, no ML library. The
only dependency is Blood's own `http` package, for the server. A second version of a few
functions in [Rattle](#the-rattle-track) sits beside it and is never needed to build or run it.

| Module | Namespace | Files | Job |
|---|---|---|---|
| Kernels | `bie.kernel` | `src/kernel/` | Block formats, SIMD dot products, threaded matmul, norms, softmax |
| GGUF | `bie.gguf` | `src/gguf/` | Parse metadata and tensor tables from a mapped file |
| Tokenizer | `bie.tok` | `src/tok/` | Byte-level and SentencePiece BPE, special tokens, streaming UTF-8, chat templates |
| Model | `bie.model` | `src/model/` | Forward pass of Qwen2, Qwen3, Qwen3.5, Gemma 4 and Llama: GQA, RoPE, KV cache |
| Sampling | `bie.sample` | `src/sample/` | Greedy, temperature, top-k, top-p, seeded |
| Scheduler | `bie.sched` | `src/sched/` | Continuous batching over KV cache slots |
| Audio | `bie.audio` | `src/audio/` | WAV, FLAC and MP3 files, resampling, the mel spectrogram, and Qwen3-ASR's audio encoder |
| Listening | `bie.listen` | `src/listen/` | Cuts recordings into parts, and transcribes them through the scheduler |
| Speaking | `bie.speech` | `src/speech/` | Batches texts through Qwen3-TTS, one 80 ms frame per round |
| Sound decoder | `bie.codec` | `src/codec/` | Turns the frames' codes into a 24 kHz wave |
| Kitten voices | `bie.say` | `src/say/` | Cuts text into pieces, and speaks many texts at once with KittenTTS 2 |
| Phonemes | `bie.phon` | `src/phon/` | Turns text in each of its languages into the phonemes that KittenTTS 2 reads |
| Kitten networks | `bie.kitten` | `src/kitten/` | Turns phonemes into a 24 kHz wave |
| Kokoro voices | `bie.kokoro` | `src/kokoro/` | Phonemes and network of Kokoro-82M, spoken through the pool of `bie.say` |
| Layers of both | `bie.styletts` | `src/styletts/` | What the Kitten and Kokoro networks share: encoder, LSTM, filters, Fourier transform, 8-bit layers |
| Transcription pool | `bie.hear` | `src/hear/` | Schedules parts for every listener but Qwen3-ASR, puts results in order and formats timed transcripts |
| SpeedASR's and TinyASR's networks | `bie.zipasr` | `src/zipasr/` | The Zipformer and Zapformer encoders in 8 bits, and TinyLID |
| SpeedASR and TinyASR | `bie.zipfront` | `src/zipfront/` | Features before the network and text after it |
| Phonon and Parakeet | `bie.parakeet` | `src/parakeet/` | One FastConformer and decoder with 4-bit or 8-bit matrices |
| Whisper | `bie.whisper` | `src/whisper/` | Windows of 30 seconds, language, segment times and translation |
| Cohere Transcribe | `bie.cohere` | `src/cohere/` | Encoder, decoder and the alignment that gives word times |
| Speech or noise | `bie.vad` | `src/vad/` | A small network that tells how likely somebody talks, for live turns |
| Tensor files | `bie.safe` | `src/safe/` | Finds the tensors in a safetensors file or a PyTorch checkpoint |
| Quantizer | `bie.quant` | `src/quant/` | Rewrites a GGUF file with Q4_0 weights |
| Server | `bie.server` | `src/server/` | OpenAI-compatible HTTP API |
| Commands | `bie.app` | `src/app/` | The commands, and the closures that join the server and the engines |
| Entry point | `bie` | `src/main.blood` | Reads the arguments, prints errors |

## Rules that cross modules

- **A GGUF file stays mapped.** `bie.app.run` owns the `std.ReadMap` and lends `data: [u8]` down. Modules
  store byte offsets and lengths, never views, so no struct borrows the file. Phonon and Parakeet copy what they need and close theirs.
- **The matrices that every token multiplies are copied once.** `Model.arrange` and `Speaker.arrange` in
  `src/model/tiles.blood` put them into tiles of 16 rows in the order the layers use them, and then the file's pages
  are given back to the system as the copy grows, so the two never stand in memory side by side. Every thread copies, while others
  read the tokenizer and the sound decoder. If the machine is short of memory, the weights stay in the file, and `bie` says
  so. Embeddings, norms and formats without a tile always stay there. Because the copy touches every weight, a server needs no
  request to warm it up: one that did so was no faster for its first client, and took 0.4 s longer to start.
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
/// `thinking` turns the thoughts of a model that has them on or off, `.None` leaves that to its template, and `date` is for templates that print it.
pub struct ChatOptions { pub thinking: Option<bool> = .None, pub date: Option<Date> = .None }
pub struct Date { pub year: u32, pub month: u32, pub day: u32 }
```

The chat format comes from the file's own template. `bie.tok` has no Jinja interpreter: it knows ChatML, Qwen3, Qwen3.5,
Gemma 4, SmolLM3, Llama 3, Mistral and Zephyr templates by the expressions in them, and refuses a chat for any other.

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

A large batch goes through the layers one matrix product at a time, and each product is a parallel section of its own.
Up to 32 tokens take another path, `src/model/crew.blood`, with the same bits. Their products are so short that
starting a section, about 7 us with 7 threads, costs as much as some of them. So all layers form one section. The
threads claim chunks from atomic counters, share results through atomic cells, and wait for each other by looking
at a counter, about 1 us a phase. They only read the cache, and the new positions go in after the last layer. Each thread first takes the share it had
the last time, so that its weights are often still in its core's own cache.

The predictor of the speaking model runs 15 times for each frame. For up to 32 frames, `src/model/together.blood` makes all
15 passes, with the choice of each code, in one section. Otherwise threads fall asleep between the passes and wake up on other cores.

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

### Transcribing: `bie.audio` and `bie.listen`

```blood
pub fn parse_wav(bytes: [u8]) -> Sound fails { Error }                        // mono, any rate
pub fn resample(x: [f32], from: u32, to: u32) -> Vec<f32> fails { Error }
pub fn Encoder.load(f: bie.gguf.File) -> Encoder fails { Error }
/// Appends one row of `dim()` numbers for every 80 ms of `x`, at 16 kHz.
pub fn Encoder.encode(e: Encoder, data: [u8], x: [f32], mut w: Workspace, mut out: Vec<f32>)

pub struct Request { id, samples, language, context }
pub enum Event { Text { id, text }, Done { id, text, languages, prompt_tokens, completion_tokens } }
pub fn Engine.step(mut e: Engine, data: [u8], sound: [u8], mut events: Vec<Event>)
```

1. A recording over 40 seconds is cut at the quietest 400 ms between 15 and 40 seconds. Each part is a prompt of its own.
2. Each round encodes the sound of at most one part, so that a long recording doesn't stop the others.
3. The encoder's rows stand in the prompt where the words of a chat would. They have token ids past the vocabulary, each
   used once, so `bie.sched` batches parts like any other prompts and never takes two sounds for the same text.
4. The model writes `language English<asr_text>` and then the words. The language goes to the caller apart from the text.
   Text that repeats itself without end is cut back to one copy.

### Speaking: `bie.speech` and `bie.codec`

```blood
pub struct Request { id, opening, pieces, voice, language, params, max_frames, hurry }
pub enum Event { Sound { id, samples }, Done { id, finish, prompt_tokens, frames } }
/// One round: the next 80 ms of every piece that runs. `sound` decodes one text's codes.
pub fn Engine.step(mut e: Engine, data: [u8], mut events: Vec<Event>, sound: (u64, bool, [u16], mut Vec<f32>) -> ())

pub fn Codec.load(f: bie.gguf.File, data: [u8]) -> Codec fails { Error }
/// Appends 1,920 samples for every 16 codes. `v` is what came before, so any cut gives the same bits.
pub fn Codec.decode(c: Codec, data: [u8], mut v: Voice, mut w: Workspace, codes: [u16], mut out: Vec<f32>)
```

1. A text is split between sentences into pieces of about equal length, a few sentences each. They are heard one after the
   other, but made side by side while slots are free, since four pieces take the networks hardly longer than one. Someone who
   listens along gets one piece in advance, and a file all of them. A new text takes the slot of the piece that is furthest ahead.
   Every piece has its own seed, so the sound is the same bits either way.
2. The prompt starts with the directions, the language and the voice. If any slot still has the same
   start in its cache, that part isn't computed again. Each round, the talker (28 layers) reads the last frame of every piece and picks the first of 16 codes.
3. The predictor, a small network of 5 layers, picks the other 15, one after the other. It takes most of the time.
4. The sound decoder turns codes into samples. A new text's first frames are decoded one by one, for a quick start, and
   later ones a few at a time, which is cheaper.
5. With 4 threads or more, workers decode sound while the networks make the next frames. The engine's first and second half of a round
   run the networks, `Engine.take_bursts` hands out the codes that are ready, and `Workers` in `src/app/workers.blood` takes them.
   - Workers divide the available decoding threads among independent pieces. A burst can get several threads when there are few pieces.
     Any worker can take any piece, but a piece's bursts are decoded in order, and first sounds come first.
   - `Workers.share` splits the CPUs before each round: as many for decoding as it takes to catch up within a few rounds, and the rest for
     the networks. Workers give a CPU back after at most four frames, or sooner if they run out of sound.
   - Every burst gets one answer, also one that nobody wants any more. `Reel` puts the pieces of a file in order. When the
     networks have nothing to do, or only first sounds are waited for, decoding gets every CPU.

   With fewer threads, `Engine.step` does both in turn.

### Kitten voices: `bie.say`, `bie.phon` and `bie.kitten`

```blood
pub fn Cutter.next(mut c: Cutter, text: str) -> Option<Piece>                  // the next piece, and the pause after it
pub fn Speaker.load(f: Files) -> Speaker fails { Error }
/// Appends the sound of `p` and of the pause after it. The same bits for any number of threads.
pub fn Speaker.say(s: Speaker, mut w: bie.kitten.Workspace, p: Piece, voice: u64, speed: f32, mut out: Vec<f32>) fails { Error }

pub fn Pool.open(p: Pool, id: u64, voice: u64, speed: f32)                     // a text, whose pieces come with `add`
pub fn Pool.add(p: Pool, id: u64, pieces: [Piece], whole: bool)
pub fn Pool.events(p: Pool, wait_ns: u64) -> Vec<Event>                        // Sound { id, bytes }, Done { id }, Failed { id, message }
pub fn Pool.run(p: Pool, s: Speaker)                                           // the work, on a task of its own until `close`

pub fn Pool.want(p: Pool, speaker: u64) -> Ready                               // Yes, Soon, or No(why): asks for another language's speaker
pub fn Pool.open_as(p: Pool, id: u64, speaker: u64, voice: u64, speed: f32)    // `open` for a speaker that is ready
pub fn Pool.fetch(p: Pool, load: (u64) -> Result<Speaker, Error>)              // loads what is wanted, on another task until `close`
```

The networks make the sound of a whole piece at once, and give each piece an intonation of its own. So the module decides where to cut.

1. A piece is a sentence, or a few short ones. A long first sentence is cut after a comma, because someone waits for it. A piece never
   has more than 200 letters, since the memory for it grows with its length.
2. The networks put about half a second of near silence around a piece. It is cut off, and the pause that fits the mark goes in its place.
3. `Pool` has a hand for every thread, and each hand takes one piece at a time. Every piece may use all threads. That made as much sound over HTTP
   as dividing the threads between the pieces, for 1, 4 and 16 clients.
4. The text that has had the least so far is next. A text gets one hand until its first piece comes back. In a server, one hand
   in every group of four stays available for other texts. With fewer than four hands a single text can use them all.
5. Workspaces are bounded by the letters they are made for, not by their number. A piece that finds no room waits, and the others behind it.
6. The width of `Tasks` can change while a piece is made: a server gives threads to a chat or a transcript while one runs.

7. Each language has a `Speaker` of its own, and all of them share the hands, the workspaces and the turns. `run` gets the first one. The
   others are loaded one at a time when somebody asks, and stay. Loading takes the place of one hand.

`src/app/kitten.blood` opens the folder and joins the pool to the commands. The files are only mapped while they load. `src/app/tongues.blood` finds out
which languages a folder has and which language and voice a request means. It takes the languages from `config.json` and `bie.phon`, so a new one there
needs no change in the app.

Whether a text has anything to say is only known once its language is loaded. Until then the job is in `Turn.later`: the client gets no
status yet, so the answer can still be a 400 or a 500. `Turn.opened` or a refusal ends the wait.

`src/kitten/MEASUREMENTS.md` has the speed of the networks.

### Timed transcription with `bie.hear`

Every listener but Qwen3-ASR uses the same `bie.hear.Pool`. Each hand takes a part with its original sample range. The board holds completed parts
until their turn, then appends their words in the same order as their text. A silent part has no words but still advances the clock.

Only a request with `timed` set keeps a list of words, the token scores and the spans of sound. Before returning the samples, `Clock.listen`
finds peaks in 10 ms blocks and bridges quiet gaps up to 320 ms. SpeedASR reuses the live word grouper. Phonon and Parakeet start words at SentencePiece
spaces and can emit several labels on the same frame. A word starts at its first spoken label, shifted by +130 ms for SpeedASR and −30 ms for
Phonon and Parakeet (calibrated on SpeedASR and Phonon). `Clock.place` moves starts out of silence, separates tied frames
and leaves up to 320 ms after the last label, stopping at the next word, a pause or the part's end. At the end of a sound, a word
stays if it closes a clause, which its comma or full stop tells, and else goes to the next sound. `Format.render` makes cues once the
recording is complete. The command and server use the same formatter. Plain text and streaming never request these lists.

The offsets come from [LibriSpeech test-clean with Montreal Forced Aligner word times](https://huggingface.co/datasets/gilkeyio/librispeech-alignments/tree/0daa1eb43dda38ee6ce752e785555380e5628f5c)
(CC BY 4.0, alignments shared by Loren Lugosch and packaged by Kim Gilkey). Keep rows with words and at most 19 seconds of sound. In Python, shuffle the sorted speaker IDs
as strings with `random.Random(8214)`, then use that same generator to sample eight rows per speaker in shuffle order, from each speaker's rows
in file order. The first 20 speakers set the offsets and the last 20 test them. Match lowercased words stripped of everything outside `[a-z0-9]`
with `difflib.SequenceMatcher` and `autojunk=False`. Measure only exact matches. The offsets are for both boundaries and all languages,
though the reference recordings are English.

`src/app/listeners.blood` is the one place in the app that tells these models apart: `Family` finds the one in a folder and checks a client's hints, and
`Listener` is a loaded one. A new model that listens gets a case in each function there. `Hints` travel with a recording to every `Part`, and a model that
finds the language puts it in its `Transcript`.

### SpeedASR: `bie.zipfront`, `bie.zipasr` and `bie.safe`

```blood
pub fn Front.load(config: [u8], weights: [u8], tokens: [u8]) -> Front fails { Error }
pub fn Encoder.load(config: [u8], weights: [u8]) -> Encoder fails { Error }
pub fn Pool.submit(p: Pool, move r: Request)                                   // { id, samples }, at 16 kHz
pub fn Pool.events(p: Pool, wait_ns: u64) -> Vec<Event>                        // Text { id, text }, Done { id, text, .. }, Failed { id, message }
pub fn Pool.run(p: Pool, front: Front, encoder: bie.zipasr.Encoder, weights: [u8])

pub fn open(data: [u8]) -> bie.safe.File fails { Error }                       // names, types, shapes and offsets
```

1. A recording over 20 seconds is cut at the quietest 400 ms between 12 and 20 seconds. Parts don't know of each other.
2. A part becomes 80 numbers for every 10 ms, the network makes one row of them for every 40 ms, and a small decoder picks at most one
   token for each row. Markers among the tokens say where capitals and punctuation go.
3. `Pool` has lanes that each take one part at a time. The first part of a recording goes before the later parts of others. The text of a
   part goes out when it is ready and those before it are out.
4. The weights are turned into 8 bits while they load, with a fixed rule, so the text is the same for any number of threads and lanes.
5. The model is published as a PyTorch checkpoint: a zip archive with a pickle, which is a program for a small stack machine, and the
   numbers beside it, not compressed. `src/safe/torch.blood` runs no such program. It knows the operations that spell out dictionaries, tuples and numbers, and the names of an
   ordered dictionary, a tensor and six number types. It refuses everything else by name, and then gives the offsets of the tensors in the mapped file.

**What the listeners never get to see.** `silent` and `wordless` (`src/hear/steady.blood`) hold back parts that are quiet, steady or shorter than a
word, for which a recognizer makes up "Thank you." And the networks often mistake a first word without a pause before it, as in a clip from a push-to-talk
button. So SpeedASR and TinyASR get 300 ms of silence before a recording that begins with speech (`src/hear/lead.blood`), and Phonon and Parakeet 0.32 s of
faint noise on both sides of a part that begins or ends loudly (`src/parakeet/edge.blood`). `Clock.place` and `Scratch.lead` take it off the times again.

`src/app/speedasr.blood` opens the folder and joins the pool to the commands. `src/zipasr/MEASUREMENTS.md` has the speed of the network.

### Phonon and Parakeet in `bie.parakeet`

```blood
pub fn load(config: [u8], fd: std.os.Fd) -> (Front, Encoder) needs { std.tasks.Tasks, std.sys.Fs } fails { Error }
pub fn original(config: [u8], fd: std.os.Fd, tokenizer: [u8]) -> (Front, Encoder) needs { std.tasks.Tasks, std.sys.Fs } fails { Error }
pub fn run_pool(p: bie.hear.Pool, front: Front, encoder: Encoder) needs { std.tasks.Tasks }
```

1. Each loader takes one release only. The weights are read in pieces, not mapped, so the file never fills the memory. Every piece has its own
   SHA-256, and no model is returned until all of them match. `load` reads Phonon. `original` reads NVIDIA's safetensors
   and quantizes each weight row to signed bytes. Only the latter encoder uses the full range of each
   input row and a separate zero point per row. Both share the position cache, projection kernels and decoder.
2. A recording over 25.6 seconds is cut near balanced splits of about 16 seconds, in a quiet 400 ms. Parts don't know of each other.
3. A part takes up to a second on one thread, too long for others to wait. So parts don't keep their threads. `Gate` is a layer of `Tasks` whose
   width others change, and a hand whose width is 0 stops where the network asks for it next, until it gets threads again.
4. The first parts of recordings share all threads but one, in the order they came, and the last one goes on with a later part. When nobody waits for
   first words, the later parts share all threads, and the recording that has had the fewest parts is next. With fewer than four threads, one
   later part follows every four first ones instead.
5. Four hands more than threads are ready for first parts while others are stopped. A stopped part keeps its workspace, so they cost memory.
6. A result belongs to the arrival of a recording, not to its id, which a client may use again.

`src/app/phonon.blood` opens the folder, checks the language and joins the pool to the commands.
`PARAKEET.md` has the network, its licence and its speed.

### Sharing the CPU: `src/app/beside.blood`

Kitten and Kokoro voices, and every listener but Qwen3-ASR, work in a pool of their own. In a server with any of them, the models that go in rounds, a language model
and Qwen3-ASR, run on a task of their own too (`Rounds`). The server's thread only carries requests and results, so neither a new recording nor a finished sound
waits for a long prompt.

`shares` divides the threads whenever something comes or goes. Each kind that has work counts once, and a pool in which someone still waits for the
first words or the first sound counts three times. An assistant's delay is the sum of these waits, while an answer that is being written is ahead of its reader.
Beside Qwen's voice, which has its own workers, such a listener gets half of the threads, and a quarter while somebody waits for a first sound and nobody for
first words.

### `bie.server`

```blood
pub struct Options { host, port, slots, ctx, model_id, listener_id, speaker_id, max_queue, drain_ms, api_key, cors, max_body, max_audio, max_prompt, speeds }
/// Serves until SIGINT or SIGTERM. `engine` runs on the calling thread, once per scheduling round.
/// `read` turns what a client sent into work, on a thread of its own.
pub fn serve(o: Options, read: (Input) -> Result<Work, Refusal>, engine: (mut Turn) -> ()) fails { std.sys.IoError }
pub struct Turn { pub cancels: Vec<u64>, pub jobs: Vec<Job>, pub replies: Vec<Reply>, pub busy: bool }
/// Like `serve`, for a server that can also transcribe while someone talks.
pub fn serve_live(..) needs { .., LiveEars }
```

The server knows nothing about tokenizers or models. `bie.app` gives it the closures that do. The one exception is `Options.voices`, a `bie.vad.Net`: it
is part of finding turns, and quick enough for the task that serves the sockets.

`GET /health`, `/health/live` and `/health/ready`, `GET /metrics`, `GET /v1/models`, `GET /v1/models/{id}`, and `POST` to `/v1/chat/completions`,
`/v1/completions`, `/v1/audio/transcriptions` and `/v1/audio/speech`. Errors use OpenAI's
`{"error": {"message", "type", "param", "code"}}` shape. The `http` package refuses malformed requests by
itself in plain text, so a layer over `std.sys.Net` turns those into the same JSON. With an API key set,
everything but the `/health` paths needs it.

Requests go from the HTTP reactor to one of two reader threads, one that tokenizes texts and one that unpacks recordings, and on to the one
thread that owns the engine, all over channels. The reactor never blocks on the engine, and no client can make the engine
wait. A request for `n` choices becomes `n` jobs. A client that disconnects cancels its jobs and frees
their slots. `http` closes the connection after a stream. Other replies keep it open.

`Porter` (`porter.blood`) counts connections and unfinished bodies by address. It sits between `http` and the sockets, as a layer over `std.sys.Net` and `std.sys.Poll`. Blood
has no call for a peer's address, so it looks it up in `/proc/net/tcp`, but only when an address could be over its share.

`bie serve` is two processes. `keep` (`src/app/keeper.blood`) runs the program again as a worker, with what it knows as a first argument, `--worker=…`, and waits. The worker loads the models and
serves. When it ends, `judge` says whether that was a crash. The worker's standard output tells the keeper that it is ready, and its standard input, a pipe, tells the
worker that the keeper is gone. A new worker listens before it reads its models, so clients wait for those instead of being refused. A socket can only be inherited from systemd or the
like, because Blood closes its own when it starts a program. In the worker a thread outside the pool watches for hangs (`watch.blood`): it counts how often the engine asks for `Tasks.width()`, and if that stops while jobs wait, whether any thread
still runs, waits for a CPU or reads from the disk.

`/v1/realtime` is a WebSocket, and nothing of the above touches it once it is open. The reactor checks the handshake, answers it and hands the socket to a
task of its own, `run_live` in `live.blood`, which serves all of them with one `Poller`. `Wire` (`socket.blood`) turns bytes into messages and back and knows nothing of
sockets, and `Session` (`realtime.blood`) turns messages into calls of `LiveEars` and what those hear into events. `TurnFinder` (`turns.blood`) tells a `Session` when somebody begins
and stops talking, going by how loud each 20 ms are, and the `Session` opens and commits items accordingly. With `--vad`, the network of `bie.vad` says whether they are
speech instead ([src/vad/SILERO.md](../src/vad/SILERO.md)): each `TurnFinder` then has a `Voice`, what the network remembers of its stream. All three are tested without a socket.
A client is read on only while the server has room for what it sends, so what waits for it stays bounded in both directions.

`LiveEars` is the service behind it. In `bie.app` it is `LivePool` (`src/app/live.blood`): a stream is a `Live` with a `Resampler` and the sound that waits, and a few workers,
each with one `LiveScratch`, take the stream that has been due longest. A worker takes all the whole steps that wait, so a stream that fell behind catches
up in one look instead of several. A step runs on one thread: more hardly shorten it and cost several times the work. While other models work, at
most half of the threads take steps, and the others are told how many the steps have kept busy lately.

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
research preview for x86-64 Linux, so the engine never depends on it. `rattle/` has a second version of the code
where a bug is silent or a hostile file could reach it: the Q8_0 and Q4_0 integer dot products, and the ranges of
GGUF tensors.

- **Used now: a second implementation.** The Rattle code ran over 1,042 blocks and 600 GGUF files, 400 of them
  damaged. The Blood tests compare with its output.
- **Not proved.** 62 supporting lemmas are checked. The contracts on the code itself are not, since the Rattle
  compiler takes hours to build and hasn't run on them. [rattle/README.md](../rattle/README.md) lists each one.
- **What a proof would mean.** It would be about the Rattle version. It would not prove the Blood code, and Rattle's
  theorem doesn't cover an executable that foreign code calls into.
