<img src="assets/icon.svg" width="64" height="64" alt="">

# blood-inference-engine

`bie` runs Qwen2 and Llama-style language models from GGUF files on a CPU. It has a command line and an
OpenAI-compatible HTTP server. It is written in [Blood](https://blood-lang.org), from the matrix kernels to
the server, and uses no C, no PyTorch, no llama.cpp and no other ML library.

- Reads GGUF files with Q8_0, Q4_0, F16 and F32 weights.
- Runs several requests in one batch, and lets new ones join while others are running.
- Streams replies, and works with the `openai` Python package.
- Reuses the start of an earlier prompt that is still in the cache.
- With temperature 0 or a fixed seed, gives the same text for any thread count or batch.

It is young software. Read [Limits](#limits) before you depend on it.

```console
$ ./bie generate qwen2.5-0.5b-instruct-q8_0.gguf "Name three primary colors."
Three primary colors are red, blue, and yellow.
34 prompt tokens, 12 generated, first text after 100.6 ms, 0.3 s in all
$ ./bie generate qwen2.5-0.5b-instruct-q8_0.gguf "The capital of France is" --raw -n 6
 Paris. It is the largest
5 prompt tokens, 6 generated, first text after 40.0 ms, 0.1 s in all
$ ./bie bench qwen2.5-0.5b-instruct-q8_0.gguf --repeat 3 -n 64
4 threads
prompt of 512: 709.1 tokens/s (707.6 to 782.3, 3 runs)
64 tokens for 1 at once: 70.3 tokens/s (67.5 to 76.5, 3 runs)
```

This is real output from a virtual machine with 4 vCPUs (AMD EPYC with AVX-512). Your times will differ.

## Install

You need 64-bit Linux and about 2.5 GB of disk. These steps start from a bare Ubuntu 24.04 with `sudo`.

**1. Install Clang, LLD and Blood 0.0.23.** Blood compiles through Clang, version 16 or newer.

```bash
sudo apt-get update
sudo apt-get install -y clang lld curl git
curl -fsSLO https://raw.githubusercontent.com/anomalyco/blood/v0.0.23/tools/install/install.sh
sh install.sh --version 0.0.23
export PATH="$HOME/.blood/bin:$PATH"
```

Add the last line to your `~/.profile` to keep it.

**2. Get the source and build it.** Replace `OWNER` with this repository's owner.

```bash
git clone https://github.com/Conifer-Development/blood-inference-engine
cd blood-inference-engine
blood pkg fetch
BLOOD_CPU=native blood build --release --lto full -o bie
```

**3. Download a model and run it.** This one is 645 MB.

```bash
curl -fLO https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf
./bie generate qwen2.5-0.5b-instruct-q8_0.gguf "Name three primary colors."
```

### Build flags

Both flags in step 2 affect speed, not the output.

- **`BLOOD_CPU=native`** builds for the CPU you are on. Without it, Blood targets any x86-64 CPU with AVX2 and
  can't use AVX-512 VNNI, whose instructions do the 8-bit products that most of the work consists of. A native
  binary may crash on another CPU, so leave the variable out for a binary you want to copy to other machines.
  For a CPU without AVX2, use `BLOOD_CPU=generic`.
- **`--lto full`** optimizes the whole program at once. Without it, small functions in the inner loops stay as
  calls, which slows down generation.

[docs/benchmarks.md](docs/benchmarks.md#build-flags) has measurements of both.

## Models

A file must match one entry in each row:

| | Supported |
|---|---|
| Architecture (`general.architecture`) | `qwen2`, `llama` |
| Tokenizer (`tokenizer.ggml.pre`) | `qwen2`, `smollm` |
| Weights | `Q8_0`, `Q4_0`, `F16`, `F32`, mixed in any way |
| Chat template | ChatML (`<\|im_start\|>`). Without one, use `--raw` or `/v1/completions` |
| Container | GGUF version 2 or 3, little-endian, one file |

These files are tested against llama.cpp. The scores for the next token (logits) are close to llama.cpp's but not
identical, so a long reply can take a different turn:

| Model | File |
|---|---|
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | `qwen2.5-0.5b-instruct-q8_0.gguf`, `qwen2.5-0.5b-instruct-q4_0.gguf` |
| [SmolLM2-135M-Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | `SmolLM2-135M-Instruct-Q8_0.gguf` |

Other Qwen2, Qwen2.5 and SmolLM2 sizes in these formats should load, but we have not tested them. Meta's Llama
files don't load yet, because their tokenizer isn't supported. Neither do `Q4_K_M` and the other K-quants.
A file that can't run stops with a message that says why.

## Server

```bash
./bie serve qwen2.5-0.5b-instruct-q8_0.gguf
```

It prints `Listening on http://127.0.0.1:8080`. Then, from another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Name three primary colors."}],
    "temperature": 0
  }'
```

The reply, with line breaks added:

```json
{
  "id": "chatcmpl-28c3bd105e8c4f0c00000001",
  "object": "chat.completion",
  "created": 1798274875,
  "model": "qwen2.5-0.5b-instruct-q8_0",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Three primary colors are red, blue, and yellow.",
        "refusal": null
      },
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 34,
    "completion_tokens": 12,
    "total_tokens": 46
  }
}
```

With the [`openai`](https://pypi.org/project/openai/) package (`pip install openai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
stream = client.chat.completions.create(
    model="qwen2.5-0.5b-instruct-q8_0",
    messages=[{"role": "user", "content": "Name three primary colors."}],
    temperature=0,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

The model's name is the file's name without `.gguf`, unless you set `--id`. [docs/api.md](docs/api.md) lists
every endpoint, field and error.

The server has no TLS and no API keys. It listens on `127.0.0.1` unless you pass `--host`. Put a reverse proxy
in front of it before you open it to a network.

## Commands and options

```text
usage: bie <command> MODEL.gguf [text] [options]

commands
  inspect    print the file's metadata and tensors
  tokenize   print the token ids of the text
  generate   answer the text as a chat message
  bench      measure prompt processing and generation
  serve      run an OpenAI-compatible HTTP server

generate
  -n N              most tokens to generate (256)
  --temperature X   0 always takes the likeliest token (0)
  --top-k N         sample among the N likeliest tokens, 0 for all (0)
  --top-p X         sample among the likeliest tokens that add up to X (1)
  --seed N          (0)
  --raw             continue the text instead of answering it

bench
  --prompt N        tokens in the prompt (512)
  -n N              tokens to generate (256)
  --parallel N      sequences generated at once (1)
  --repeat N        measurements of each (5)

serve
  --host ADDRESS    (127.0.0.1)
  --port N          0 picks a free one (8080)
  --slots N         requests that run at once (4)
  --queue N         requests that may wait (64)
  --id NAME         the model's name in the API (the file's name)

all
  --ctx N           positions per sequence (4096, or the model's own limit if lower)
  --batch N         most tokens in one forward pass (512)

One thread runs per CPU the process may use. `taskset` lowers that.
```

- The command line defaults to temperature 0. The API defaults to 1, as OpenAI's does.
- To use fewer CPUs, run `taskset -c 0-3 ./bie ...`.
- `--ctx` and `--slots` set the size of the KV cache. Each position of each slot takes
  `layers × kv_heads × head_dim × 8` bytes. For Qwen2.5-0.5B that is 24 KiB, so a full slot of 4096 positions
  takes 96 MiB. Memory is only used once a position is.

## How it works

![A request goes from the server thread to the engine thread. The engine repeats five steps: admit, batch, forward pass, sample, text. The text returns to the server thread.](assets/how-it-works.svg)

1. **Load.** The GGUF file is mapped into memory, not read into it. `bie` checks the metadata and the place
   and shape of every tensor. A damaged file gives an error.
2. **Admit.** A request becomes token ids and waits for a free slot, which is its part of the KV cache. If a
   slot still holds an earlier prompt with the same start, that part is not computed again.
3. **Batch.** Each round runs one batch. Every sequence that is generating puts in one token. Prompts fill the
   rest, up to `--batch` tokens. So a long prompt doesn't stop the replies that are already running.
4. **Forward pass.** The batch goes through the layers together. Activations are rounded to 8 bits and
   multiplied with the 8-bit or 4-bit weights as integers. For more than two inputs, 16 rows of weights are first
   interleaved into a tile, so that one vector instruction works on many rows. Threads split the rows.
5. **Sample and send.** Each sequence that is past its prompt gets its next token. Its text goes to the client
   as soon as it is complete UTF-8 and can't be the start of a stop string.

`bie generate` runs the same loop with one slot and no server. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
has the modules and their interfaces.

## Benchmarks

<!-- BENCHMARKS START: the lead fills this table from measured results. Keep the losses. -->

> **Not filled in yet.** No speed comparison is claimed until this table has measured numbers.

Machine: _to fill_. bie commit: _to fill_. llama.cpp version: _to fill_. Median tokens per second:

| Model | Threads | Test | bie, native | bie, portable | llama.cpp |
|---|---|---|---|---|---|
| Qwen2.5-0.5B Q8_0 | | Prompt, 512 tokens | | | |
| Qwen2.5-0.5B Q8_0 | | Generation, 1 sequence | | | |
| Qwen2.5-0.5B Q4_0 | | Prompt, 512 tokens | | | |
| Qwen2.5-0.5B Q4_0 | | Generation, 1 sequence | | | |

<!-- BENCHMARKS END -->

Both engines run on the same machine, with the same file, threads and prompt length, in alternating runs. The
table includes the rows we lose. [docs/benchmarks.md](docs/benchmarks.md) has the full method and the commands.

## Limits

- **CPU only.** There is no GPU support.
- **Linux only, for now.** x86-64 is what we develop on. CI is set up to test arm64 as well. macOS is untested.
- **Few models.** See [Models](#models). There is no mixture of experts, and no RoPE scaling except linear and
  the factors stored in the file.
- **One model per process,** loaded from a local file. `bie` doesn't download models.
- **Text only.** No tools, JSON mode, log probabilities, embeddings, images, penalties, or `n` above 1. The
  server refuses a request that asks for one of these, instead of ignoring it.
- **No TLS, no API keys, IPv4 only.**
- **Context defaults to 4096 positions** per request, prompt and reply together. Raise it with `--ctx`, up to
  the model's own limit. A prompt that doesn't fit is refused, not cut.
- **Small test models.** The models we test have 0.5 billion parameters or fewer. They often get facts wrong.

## Contributing

```bash
scripts/setup.sh   # Clang, Blood and the test models (1.2 GB)
blood test
```

[docs/contributing.md](docs/contributing.md) has the rules, the checks to run and how the tests work.

## License

[MIT](LICENSE)
