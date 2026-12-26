# Benchmarks

The results are in the [README](../README.md#benchmarks). This page is how we get them.

## Method

1. **Same everything.** Same machine, GGUF file, thread count, prompt length and number of generated tokens for
   both engines.
2. **Both at their best.** `bie` is built with `BLOOD_CPU=native` and `--lto full`. llama.cpp is a current release
   build with its default CPU optimizations. The portable `bie` build gets its own column, because that is what a
   prebuilt binary gives you.
3. **Alternating runs.** The engines take turns, so that a slow minute on a shared machine hits both.
4. **Medians,** over all rounds.
5. **Stolen time is checked.** On a virtual machine, other guests can take CPU time. It is field 9 of the first
   line of `/proc/stat`, in ticks of 10 ms. If it grows by more than a few hundred ticks a minute, we discard the
   run and use another machine.
6. **Losses are listed.** Every row we measure goes in, whoever wins.
7. **Enough to repeat it.** Each table names the CPU, vCPU count, `bie` commit, llama.cpp version, model file and
   command.

## Run it

```bash
BLOOD_CPU=native blood build --release --lto full -o /tmp/bie
scripts/bench.sh /tmp/bie LLAMA_BIN_DIR ~/models/qwen2.5-0.5b-instruct-q8_0.gguf
```

`LLAMA_BIN_DIR` is the folder with llama.cpp's `llama-bench`. The script needs `jq`. `THREADS=1` sets the thread
count, and the default is every CPU. It runs each engine twice in turn, 3 measurements each time, with a prompt
of 512 tokens and 128 generated tokens. For `bie` it prints the median of the 3 and for llama.cpp the mean, since
that is what `llama-bench` reports.

`bie bench` alone measures one build:

```bash
/tmp/bie bench ~/models/qwen2.5-0.5b-instruct-q8_0.gguf --prompt 512 -n 128 --repeat 5
```

It times forward passes over made-up tokens. Sampling, tokenizing and HTTP are not included. A first round
warms the caches and isn't counted. `--parallel N` generates N sequences at once.

## Build flags

What the two flags in the README do, measured with `bie bench` at commit `4c27b30`. Machine: 4 vCPU AMD EPYC with
AVX-512 VNNI. Model: Qwen2.5-0.5B-Instruct. Median tokens per second.

`BLOOD_CPU=native` against the portable AVX2 build, both with `--lto full`. 4 threads, 3 alternating rounds,
`--prompt 512 -n 48 --repeat 2`:

| | Native | Portable |
|---|---|---|
| Q8_0 prompt | 567.6 | 370.6 |
| Q8_0 generation | 68.9 | 64.7 |
| Q4_0 prompt | 597.1 | 293.8 |
| Q4_0 generation | 74.8 | 65.3 |

The Q8_0 generation runs overlap, so that difference is not established.

`--lto full` against no `--lto`, both native. 1 thread, 3 alternating rounds, `--prompt 256 -n 16 --repeat 2`:

| | `--lto full` | Without |
|---|---|---|
| Q8_0 prompt | 291.2 | 282.7 |
| Q8_0 generation | 39.2 | 31.1 |
| Q4_0 prompt | 289.9 | 286.0 |
| Q4_0 generation | 40.7 | 35.1 |

LTO speeds up generation. The prompt differences are within the noise. With 4 threads this machine was too noisy to
show an effect either way.
