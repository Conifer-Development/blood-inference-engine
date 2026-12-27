# Benchmarks

The results are in the [README](../README.md#benchmarks). [bench/README.md](../bench/README.md) says what each
number means, what keeps the comparison fair, and what still favours one side.

## Run it

```bash
scripts/bench.sh ~/models/qwen2.5-0.5b-instruct-q8_0.gguf --out /tmp/q8
```

This builds `bie` and a llama.cpp release for the CPU it runs on. It then sends the same requests to both servers
from 1, 4, 16 and 32 clients at once, and also times each engine without a server. It writes every run to
`/tmp/q8.json` and the table to `/tmp/q8.md`. Use a machine with nothing else running.

`bie bench` alone measures one build. It times forward passes over made-up tokens, without sampling, tokenizing or
HTTP:

```bash
./bie bench ~/models/qwen2.5-0.5b-instruct-q8_0.gguf --prompt 512 -n 128 --repeat 5
```

## Voice

The two voice benchmarks run every server at once and let them take turns every few sentences, so that a noisy machine
hits all of them alike. Each needs Python 3.9 and nothing else.

```bash
bench/hear.py RECORDINGS --asr Qwen3-ASR-0.6B-Q8_0.gguf --mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
  --engine bie=bie:./bie --engine llama.cpp=llama:LLAMA_BUILD/bin

bench/speak.py --tts qwen-talker-0.6b-customvoice-Q8_0.gguf --codec qwen-tokenizer-12hz-Q8_0.gguf \
  --asr Qwen3-ASR-0.6B-Q8_0.gguf --mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
  --engine bie=bie:./bie --engine qwentts.cpp=qwentts:QWENTTS_BUILD
```

- **The recordings** are 40 from [LibriSpeech](https://www.openslr.org/12) `test-clean` (CC BY 4.0): the middle sentence of
  the first chapter of each of its 40 speakers, 353 seconds in all. `RECORDINGS` holds them as WAV files, and
  `refs.json` with what is said in each. The long ones are the first 14 sentences of the first chapter of speakers 1089,
  1188 and 121, joined.
- **Wrong words** are the fewest to change, add or drop, over the words in the reference. Case and punctuation don't
  count, and numbers are spelled out, the same way for every engine.
- **Speech** is 8 lines of two Harvard sentences each, in four voices. Voices are sampled, so engines say a line a little
  differently, and times are compared per second of speech. Then `bie` transcribes what every engine said.

### Smaller speech models

`bie quantize IN.gguf OUT.gguf` makes a Q4_0 file of any model but the speech decoder (`--codec`). For the 0.6B speech model it saves memory but hardly any time:

| 0.6B speech model, 1 client | Q8_0 | Predictor in Q4_0 | All in Q4_0 |
|---|---|---|---|
| Times real time | 1.93 | 1.98 | 2.10 |
| Peak memory | 1.08 GiB | 1.09 GiB | 0.88 GiB |
| Wrong words, of 131 | 2 | 7 | 2 |

Both were faster than Q8_0 in only 5 of 8 turns, so the speed difference isn't established. "Predictor" is
`--only code_pred.`. This is one run at commit `59741a3` plus the faster sound decoder.

Quantize from the F32 file if you can: these were made from Q8_0, which rounds twice.

## Threads and memory

Generating one token reads every weight once, so the speed of a single reply depends on how fast memory is. On the
server-class EPYC of the README, 7 threads read about 180 GB/s, and more threads keep helping. Qwen2.5-0.5B Q8_0,
commit `04793da`, `--prompt 512 -n 64`, median tokens per second of 5 alternating rounds:

| Threads | bie prompt | llama.cpp prompt | bie generation | llama.cpp generation |
|---|---|---|---|---|
| 1 | 484 | 190 | 71 | 55 |
| 2 | 853 | 359 | 125 | 75 |
| 4 | 1,384 | 675 | 169 | 131 |
| 7 | 1,876 | 935 | 237 | 179 |

On a desktop-class CPU a few cores already use all the memory bandwidth. There, both engines stop gaining at about
2 threads for a single reply, and the difference between them is small. A prompt, or several replies at once, uses
each weight many times per read, so there the kernels decide on any machine. The `epyc-desktop` files in
[bench/results](../bench/results) are from such a CPU.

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
