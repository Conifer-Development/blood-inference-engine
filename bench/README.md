# The benchmark that decides our claims

```sh
scripts/bench.sh ~/models/qwen2.5-0.5b-instruct-q8_0.gguf --out /tmp/q8
```

This builds bie and a llama.cpp release for the CPU it runs on, compares them, and writes `/tmp/q8.json` and
`/tmp/q8.md`. It needs Python 3.9, CMake and a C++ compiler, and no Python packages. Five rounds take about
15 minutes on a quiet machine and an hour on a noisy one, and `--resume` adds rounds to an earlier result. For a look in two minutes:
`--rounds 1 --clients 1,16`. `python3 -m unittest discover -s bench` tests the benchmark itself.

`bench.py` compares any servers: repeat `--engine 'NAME=bie:BINARY ARGS'` or `--engine 'NAME=llama:BIN_DIR ARGS'`
to try options or two builds of bie against each other. The first is judged against the second.

## What it measures

| Measure | How |
|---|---|
| Prefill, decode | `bie bench` and `llama-bench`: no tokenizer, sampler or HTTP. Median of 3 in each round |
| Generated tokens/s | All tokens over the time from the first request to the last answer |
| Time to first token | From opening the connection to the first piece of text, as the client sees it |
| Time between tokens | Gaps between pieces of text. The p99 shows how long new prompts stall the answers already running |
| Peak memory | `VmHWM` of the server. It counts mapped file pages, so the private part is listed too |

Each of N clients sends its next request when the last one ends. Prompts have about 60 to 1000 tokens. Each
request has its own fixed answer length, 0.5 to 1.5 times `--output-tokens`.

## What keeps it fair

- Same file, thread count, CPUs, positions per request, prompts and answer lengths. The client has a CPU of its own.
- One slot per client, and a fresh server for every run. Both servers get the same warm-up first.
- The order flips every round. A win or a loss needs every round to agree, and at least four of them.
- A run is thrown out and repeated if more than 5 ticks a second were stolen, or other processes
  used more than 0.3 CPUs. Every run stays in the JSON. Steal doesn't show everything: a neighbour can also
  take memory bandwidth, which is why rounds alternate and spreads are listed.
- Rounds go on until each test has enough valid ones. Only noise decides that, never who is ahead.
- Claimed tokens are checked against the pieces of text received, and counted again with llama.cpp's tokenizer.
  Both engines must count the same tokens in each prompt.
- Every prompt opens differently, so neither prefix cache can skip more than the chat template.

llama.cpp's settings, chosen by trying them on an 8 vCPU Ryzen 9950X with Qwen2.5-0.5B Q8_0:

- `--kv-unified -b 512`: more tokens per second at 16 clients than its defaults (129.9 against 106.7) and about
  the same at 32 (76.7 against 74.1). One run each, so it's a choice of settings and not a result.
- `--cache-ram 0`: that cache keeps finished prompts in case they come back. Ours never do, so it would only cost
  llama.cpp time and memory.
- `-DGGML_NATIVE=ON`, and otherwise its defaults: OpenMP, weight repacking, automatic flash attention, `f16` cache.

## Results

`results/` has the runs behind the README. `epyc-server` is a server-class EPYC (family 26, model 2), and
`epyc-desktop` is one built like a desktop CPU, with much less memory bandwidth. Virtual machines call both "AMD EPYC".
The `portable` files measure `bie` without `BLOOD_CPU=native`. `ryzen-9950x-6t-...-q8-defaults` compares with
llama.cpp's default settings, at an older commit of `bie`.

The `voice` files are from `hear.py` and `speak.py`, on 8 vCPU virtual machines. `voice-speak-desktop`, `voice-speak-desktop-2` and the transcription
of sentences ran on family 26, model 68, `voice-speak-server` and `voice-hear-long-2` on family 26, model 2, and the other `voice-speak` files on
family 25, model 160, with an earlier `bie`. `bie-before` is commit `4258107`. The `voice-speak-desktop` files
with a number of clients in their name are from v0.2.0; `-desktop`, `-desktop-2` and `-server` have v0.3.0 or a build shortly before it, and v0.2.0 next to it. The `-server` one is from
before the work on memory and start-up. In them `bie-4t` runs with
`--threads 4`, and `qwentts.cpp-8t` is qwentts.cpp changed in one line to use every CPU. `voice-speak-4-bit`,
`voice-speak-long` and `voice-hear-cuts` say in the file how they were made.

`live-low.json` is from `live.py`, which measures [live transcription](../docs/benchmarks.md#live-transcription). It holds back nothing on a noisy machine, so look at
`stolen_cpus` in each run. `turns.json` is from `turns.py`, which measures [how well the server finds the end of a turn](../docs/benchmarks.md#the-end-of-a-turn), on recordings that
`turn_set.py` makes from public ones.

## What still favours one side

- **For bie: temperature 0.** bie then only looks for the largest logit. Above 0 it runs a softmax over the whole
  vocabulary for each sequence, one after another. `--temperature 0.7` samples on both sides: at 16 clients
  that changed little in the two rounds we ran.
- **For bie: short contexts.** Its cache holds `f32` and takes memory page by page as positions fill.
  llama.cpp's holds `f16`, half the size, and is allocated whole at the start. So bie looks good in the memory rows
  while contexts are mostly empty, and falls behind when they are full: with 4 slots and about 1600 of 2048
  positions used, private memory was 223 MB against 206 MB.
- **For bie: a build for this very CPU.** Someone who downloads llama.cpp gets the best code path for their CPU,
  chosen at run time. bie's portable build stops at AVX2. `BLOOD_CPU= scripts/bench.sh ...` measures that one.
- **For bie: prompts five times as long as the answers.** Prefill is where bie gains most with Q8_0. Raise `--output-tokens`
  for the other case.
- **For bie: `--kv-unified -b 512`, in one row.** With llama.cpp's defaults the p95 of time between tokens at 16 clients
  is less than half as long, close to bie's, and its p99 is longer. `results/` has a run against the defaults.
- **For neither: all clients start at once.** The first wave of prompts makes time to first token look worse than
  under a steady trickle of requests.
