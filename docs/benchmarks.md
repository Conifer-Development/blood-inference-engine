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
  `refs.json` with what is said in each. The long ones are the start of the last chapter of the first
  speakers by number with at least 100 seconds of it, sentences joined up to two minutes.
- **Wrong words** are the fewest to change, add or drop, over the words in the reference. Case and punctuation don't
  count, and numbers are spelled out, the same way for every engine.
- **Speech** is 8 lines of two Harvard sentences each, in four voices. Voices are sampled, so engines say a line a little
  differently, and times are compared per second of speech. Then `bie` transcribes what every engine said.

### Smaller speech models

`bie quantize IN.gguf OUT.gguf` makes a Q4_0 file of any model but the speech decoder (`--codec`). On a desktop-class CPU,
where memory is the limit, a 4-bit speech model is about one and a half times as fast. But it speaks less clearly: a
transcriber got two to four times as many words wrong. So stay with Q8_0 unless speed matters more to you than clear words.

| 0.6B speech model | Words wrong, of 784 | Speed against Q8_0 |
|---|---|---|
| Q8_0 | 21 | 1 |
| Only the predictor in Q4_0 (`--only code_pred.`), from F32 | 35 | not measured |
| Only the predictor in Q4_0, from Q8_0 | 35 | 1.5 |
| Q4_K_M, as published | 46 | 1.6 |
| Q4_0, from F32 | 67 | 1.4 |
| Q4_0, from Q8_0 | 92 | 1.6 |

The words are 24 Harvard sentences, each said four times with other voices and seeds. The speeds are medians of 6 rounds, and 14 for
"Q4_0, from F32", with one client and the models taking turns. Raw results: `bench/results/voice-speak-4-bit.json`. On a
server-class CPU, which has more memory bandwidth, an earlier run found hardly any gain in speed.

If you quantize, start from the F32 file. Starting from Q8_0 rounds twice.

### Kitten voices

```bash
bench/kitten.py --clients 1,16 --seconds 12 pico=./bie=kitten-tts-2-pico pico-fast=./bie=kitten-tts-2-pico+--fast-voice \
  nano=./bie=kitten-tts-2-nano nano-fast=./bie=kitten-tts-2-nano+--fast-voice \
  qwen=./bie=qwen-talker-0.6b-customvoice-Q8_0.gguf=qwen-tokenizer-12hz-Q8_0.gguf
```

Every client asks for a Harvard sentence, and for the next one when it has heard the first. The client runs on the same machine.
The five ran at once on a virtual machine with 8 vCPUs (AMD EPYC, family 25, model 97, 96 MiB of L3 cache, native build), and took turns
for 5 rounds with one client and 4 with 16. The ranges are those of the rounds.

| | Times real time | First sound, and 95% under | Peak memory |
|---|---|---|---|
| Pico, 1 client | 81 (75 to 87) | 24 and 28 ms | 69 MiB |
| Pico, `--fast-voice` | 110 (108 to 124) | 18 and 20 ms | 69 MiB |
| Nano, 1 client | 45 (44 to 50) | 55 and 59 ms | 141 MiB |
| Nano, `--fast-voice` | 80 (76 to 86) | 31 and 34 ms | 142 MiB |
| Qwen3-TTS 0.6B Q8_0, 1 client | 1.7 (1.5 to 2.0) | 54 and 56 ms | 949 MiB |
| Pico, 16 clients | 195 (184 to 202) | 158 and 192 ms | 123 MiB |
| Pico, `--fast-voice` | 359 (320 to 381) | 84 and 110 ms | 113 MiB |
| Nano, 16 clients | 72 (65 to 78) | 538 and 636 ms | 152 MiB |
| Nano, `--fast-voice` | 150 (126 to 162) | 263 and 319 ms | 148 MiB |
| Qwen3-TTS 0.6B Q8_0, 16 clients | 7.4 (6.4 to 7.7) | 173 and 230 ms | 1,569 MiB |

**These machines are shared, and that matters.** On another of them (family 26, 32 MiB of L3) one run gave Pico 85 and Nano 42 times real time, and a run
half an hour later 61 and 31, with every engine slower by about as much.

**Against KittenML's own C++ engine**, `multimodal.cpp` v0.1.5, for one sentence over HTTP on 8 vCPUs of family 26 (`bench/against_tts.py` with `--texts sentence`, 8 or 12 rounds in turns, medians in ms):

| | `bie` | `bie --fast-voice` | KittenML, the faster of F32 and INT8 |
|---|---|---|---|
| Nano, 1 thread | 289 | **96** | 194 |
| Nano, 8 threads | 70 | **37** | 64 |
| Pico, 1 thread | 110 | **50** | 96 |
| Pico, 8 threads | 30 | **20** | 44 |

So without `--fast-voice` KittenML's engine is the faster one on a single thread, and with Nano also a little on eight. Its clips are 0.3 to 0.6 seconds longer, mostly silence.

These numbers for longer texts are from an older build. With texts of 12 sentences, Pico made 142 seconds of speech a second for 1 client in 134 MB, and 161 for 16 clients in 171 MB. While three
clients had texts of 4,096 characters read, the first sound of a short sentence took 101 ms in the median and 142 ms at most, instead of 25 ms.

Does a cut after a comma harm? Ten sentences of 16 to 25 words were said by two Pico voices, with the first sentence cut and whole. A
transcriber got all 444 words right both ways. The level before and after the first pause differed by 0.4 dB with cuts and 0.2 dB
without, the pause took 180 ms in the median both ways, and no step from one sample to the next was larger with cuts.

**Several languages.** On a virtual machine with 8 vCPUs (AMD EPYC, native build), over HTTP. A server loads only English at the start:

| | Pico | Nano |
|---|---|---|
| First request in a language, until the first sound: Spanish, Italian, Portuguese | 84, 86 and 91 ms (74 to 203) | 165, 177 and 182 ms (150 to 199) |
| The same sentences later | 44, 43 and 50 ms | 84, 92 and 97 ms |
| Memory each language adds | 30, 37 and 39 MB | 66, 78 and 79 MB |
| Peak memory with all four | 190 MB | 396 MB |
| First sound for one client in English while a language loads, and otherwise | 46 and 39 ms | 102 and 80 ms |
| 16 clients, all in English | 134 times real time (124 to 143) | 50 (47 to 53) |
| 16 clients, four in each language | 140 (124 to 146) | 57 (53 to 59) |

The first rows are medians of 8 servers. Among the 16 clients, the median first sound was 255 to 299 ms in each language with Pico and 787 to 829 ms with Nano.
Loading every language at the start would add over 100 MB for Pico and over 200 MB for Nano, to save the first caller 40 to 90 ms.

### SpeedASR

```bash
bench/listen.py --rounds 7 --sound short.wav --sound long.wav --sound a.wav,b.wav,c.wav,d.wav \
  speedasr=./bie=SpeedASR-v1-65M qwen=./bie=Qwen3-ASR-0.6B-Q8_0.gguf=mmproj-Qwen3-ASR-0.6B-Q8_0.gguf
```

Recordings with commas between them are sent at once, each by a client of its own. The servers take turns. This ran on a virtual machine with 8
vCPUs (AMD EPYC, family 25, model 97, native build), 7 rounds, together with the two of [Phonon](#phonon). The ranges are those of the rounds.

| | SpeedASR, times real time | First text | Qwen3-ASR 0.6B Q8_0, times real time | First text | Ratio in a round |
|---|---|---|---|---|---|
| 5 seconds | 193 (173 to 214) | 26 ms (23 to 29) | 7.5 (6.4 to 8.3) | 161 ms (146 to 212) | 27 (23 to 29) |
| 2 minutes | 525 (470 to 579) | 201 ms (169 to 219) | 18 (17 to 19) | 1008 ms (976 to 1096) | 30 (27 to 32) |
| 4 at once, 30 seconds each | 526 (470 to 551) | 213 ms (175 to 254) | 20 (19 to 21) | 1964 ms (718 to 3318) | 26 (24 to 28) |

Over the whole run, SpeedASR's server took 310 MiB at most and Qwen's 1,597 MiB. In other runs SpeedASR took up to 375 MiB. On another machine (family 26) the
three rows were 198, 585 and 604 times real time in one run, and 97, 342 and 325 when its host was busy. The ratio to Qwen stayed between 30 and 39.

**Against sherpa-onnx 2.0.4** with the same weights in 8 bits, without HTTP for sherpa-onnx, on the same machine. Medians in ms of 8 rounds in turns, and of 6 for the last row
(`bench/against_asr.py --engines bie-speedasr,sherpa-speedasr`):

| | `bie`, 8 threads | sherpa-onnx | Ratio in a round, middle half | `bie`, 1 thread | sherpa-onnx | Ratio |
|---|---|---|---|---|---|---|
| 5 seconds | 37 | 75 | 2.1 (1.8 to 2.5) | 47 | 83 | 1.8 (1.7 to 1.9) |
| 15 seconds | 74 | 173 | 2.4 (2.2 to 2.6) | 143 | 280 | 2.0 (1.9 to 2.0) |
| 2 minutes | 234 | 1,597 | 7.0 (6.6 to 7.3) | 1,163 | 2,788 | 2.4 (2.4 to 2.5) |
| 8 of 15 seconds at once | 221 | 1,507 | 6.9 (6.7 to 7.4) | 1,091 | 2,554 | 2.3 (2.3 to 2.4) |

With 4 threads for sherpa-onnx the ratios were 1.8, 2.5, 7.2 and 7.4. It took 1,950 MiB, and `bie` 303. Both got the long recording in parts of up to 20 seconds,
sherpa-onnx as one batch.

The short recording is the first 5 seconds of a LibriSpeech clip. The others are from calls about company earnings
([Earnings-22](https://huggingface.co/datasets/distil-whisper/earnings22)). The first text of a long recording is that of its first part, up to 20 seconds
of sound, and other parts are under way at the same time.

**Wrong words.** 437 clips of 1 to 25 seconds, 45 minutes in all, from three sets:

| | SpeedASR | Words |
|---|---|---|
| Audiobooks, [LibriSpeech](https://www.openslr.org/12) `test-clean` | 57 (2.3%) | 2,452 |
| Speeches in the European Parliament, [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) | 144 (6.7%) | 2,157 |
| Meetings, one microphone in the room, [AMI](https://huggingface.co/datasets/edinburghcstr/ami) | 579 (22.4%) | 2,590 |
| All | 780 (10.8%) | 7,199 |

Qwen3-ASR 0.6B got 805 of them wrong (11.2%) in an earlier run on the same clips. That is no real difference: a sample of other speakers could turn it around.
Both sides were normalized with `whisper-normalizer` 1.1.1. The texts were the same with 1, 3 and 8 threads.

### Live transcription

```bash
BLOOD_CPU=native blood build --release --lto full -o bie
BLOOD_CPU=native blood build --release --lto full bie.app.live_check.main -o live-check
bench/live.py --bie ./bie --check ./live-check --asr SpeedASR-v1-65M --clients 1,8,32 --seconds 25 --seed 1 CLIPS/*.wav
```

Each client sends sound over `/v1/realtime` as fast as a microphone would, in pieces of 100 ms, and says where each recording ends. The clips are the 437 of the
[SpeedASR](#speedasr) table. This ran on a virtual machine with 8 vCPUs (AMD EPYC, family 26, model 68, native build), three rounds with different clips, with the clients on the same machine and
`delay` at `low`, the default. The numbers are those of the three rounds.

| Streams | 1 | 8 | 32 |
|---|---|---|---|
| Word shown, median | 332, 426, 380 ms | 416, 396, 371 ms | 391, 429, 376 ms |
| Word shown, 95th percentile | 836, 992, 1585 ms | 958, 1054, 931 ms | 984, 1077, 948 ms |
| Word settled, median | 1193, 1364, 1375 ms | 1362, 1279, 1313 ms | 1340, 1363, 1304 ms |
| Word settled, 95th percentile | 2118, 2306, 3591 ms | 2228, 2178, 2218 ms | 2220, 2279, 2217 ms |
| End of the sound to the final text, median | 30, 26, 35 ms | 31, 27, 34 ms | 28, 49, 31 ms |
| End of the sound to the final text, 95th percentile | 34, 43, 43 ms | 49, 41, 51 ms | 49, 95, 58 ms |
| CPUs in use | 0.12, 0.13, 0.10 | 0.97, 0.77, 0.95 | 2.70, 4.59, 3.09 |
| Texts unlike those without a server | 0 of 18 | 0 of 112 | 2 of 463 |

- The delays count from the end of the word, and include up to 100 ms until the piece with it is sent. When a word was spoken is what SpeedASR says about the whole recording, so it isn't exact.
- "Shown" is the tentative text, and the word counts once it has its final spelling. "Settled" is what never changes again. A client that doesn't ask for tentative text sees
  only that.
- The text is compared with that of the same code fed without a server, a step at a time. It can only differ if the server is too busy to take every step. Both texts that did
  came in the round in which other virtual machines took the most from this one.
- **More streams:** with 64, a word took 512 ms to be shown (median) and 20 of 307 texts differed. With 96, the most that 8 threads take, it was 603 ms and 90 of 477. The final text still came 46 ms
  after the end, and the server took 271 MB. So 8 vCPUs follow 32 streams in full, and somewhere before 64 they begin to skip steps.
- **Another `delay`,** one run each with 32 streams: `minimal` (a step every 100 ms) used 5.7 CPUs, showed words after 414 ms and got 16 of 159 texts different, so it gains nothing here. `medium` (500 ms) used
  1.3 CPUs and showed words after 583 ms.
- **The portable build** used about twice the CPU time: 1.7 CPUs for 8 streams in one run, with words shown after 398 ms and the final text after 84 ms.
- **Beside uploads:** while one more client had a recording of 2 minutes transcribed again and again, 32 streams saw words after 535 ms and final texts after 54 ms, and 11 of 133 texts differed. An upload took 436 ms,
  against 201 ms beside a single stream.

All of these runs are in [bench/results/live-low.json](../bench/results/live-low.json).

### The end of a turn

```bash
bench/turn_set.py meetings last AMI_WAVS AMI_ANNOTATIONS SET
bench/turn_set.py mixes last CLIPS REFS NAMES NOISES 23 SET
bench/turns.py --bie ./bie --asr SpeedASR-v1-65M --set SET --split last --clients 8 --silence 500
bench/turns.py --set SET --split last --fixed -46
```

How well the server [tells when somebody has finished](api.md#when-a-turn-ends), on 122 minutes with 1,323 turns: 55 minutes from the headset microphones of four meetings of the AMI corpus, and read sentences of
LibriSpeech and VoxPopuli with pauses of 0.8 to 3 seconds, in silence and with noises of MS-SNSD that are 20, 10 and 5 dB below the voice. The numbers in the code were chosen on other meetings, sentences and noises
(`dev`), and checked on a second set (`eval`). This third one was only used once all was settled. A turn is speech without a gap of half a second. The other way is the simplest: a
turn is what is louder than a fixed level, and the same half second ends it.

| | Cut in two | Not ended before the next one | Missed | End after the last sound, median | 95th percentile |
|---|---|---|---|---|---|
| **`bie`, all** | 9.4% | 23.1% | 1.1% | 540 ms | 1520 ms |
| Fixed level, -46 dB, all | 14.3% | 44.1% | 1.6% | 480 ms | 1660 ms |
| Fixed level, -52 dB, all | 8.1% | 57.5% | 0.1% | 500 ms | 920 ms |
| **`bie`, meetings** | 15.7% | 3.7% | 2.6% | 520 ms | 1260 ms |
| Fixed level, -46 and -52 dB, meetings | 33.0%, 19.7% | 3.3%, 24.4% | 3.9%, 0.2% | 480 ms | 1480, 780 ms |
| **`bie`, sentences in silence** | 5.1% | 2.3% | 0 | 540 ms | 880 ms |
| **`bie`, noise 20 dB below** | 4.6% | 25.3% | 0 | 540 ms | 1500 ms |
| **`bie`, noise 10 dB below** | 4.1% | 45.9% | 0 | 540 ms | 1640 ms |
| **`bie`, noise 5 dB below** | 6.7% | 56.5% | 0 | 540 ms | 2040 ms |

- The second column only counts turns with at least 1.5 seconds of pause after them. The delays are those of the ends that came.
- A fixed level is as good or better with a clean voice of a known level: at -52 dB it made no mistake on the sentences in silence. But these microphones differ by 33 dB, and with a noise 10 dB below the voice it ended none
  or 2% of the turns.
- **The silence it waits for:** 300 ms cut 39.7% of all turns, 800 ms 2.9% and 1200 ms 0.9%. The ends came 340, 820 and 1220 ms after the last sound, and 13.0%, 29.9% and 38.4% of those before a pause didn't come in time.
- **In real time,** with 59 streams at once, `speech_stopped` arrived 580 ms after the last sound and the whole text 614 ms after it (medians), 40 and 74 ms later than the end itself.
- **What it does to the text:** in 15 minutes of meetings 15.4% of the words were wrong, against 29.2% when each recording was committed once at its end. A meeting microphone also hears the others, and
  much of that falls between the turns. With the sentences in silence both had 2.8%.
- **What it costs:** less than nothing, as nothing is transcribed between turns. 30 streams of meetings took 3.02 and 2.15 CPUs, and 5.92 and 5.76 when committed by hand (two rounds each, alternating). There somebody spoke 38% of the
  time, and a turn was open 70% of it. 96 such streams took 7.3 CPUs, about as many as 64 without (7.6).
- **Words don't help:** ending a turn when SpeedASR has settled no new word for a while, or keeping it open when it has, made more mistakes than loudness alone. We didn't keep that.
- **Keeping silence back from the model** within an item that the client commits took 15% less CPU time, but changed 241 of 3,390 words, and word errors went from 61.0 to 63.5%. We didn't keep that either.

The runs of `bie` and of the fixed level are in [bench/results/turns.json](../bench/results/turns.json).

**With `--vad`** ([Silero VAD](../src/vad/SILERO.md)) on the same recordings, `bench/turns.py .. --vad silero_vad_16k.safetensors --clients 24 --delay xhigh`. Its rule was chosen on `dev` only:

| | Cut in two | Not ended before the next one | Missed | End after the last sound, median | 95th percentile | Wrong words, without and with `--vad` |
|---|---|---|---|---|---|---|
| All | 5.7% | 10.1% | 0.4% | 600 ms | 1280 ms | 11.4%, 12.1% |
| Meetings | 9.0% | 1.8% | 0.9% | 620 ms | 1120 ms | 18.1%, 19.8% |
| Sentences in silence | 2.1% | 1.1% | 0 | 580 ms | 880 ms | 1.8%, 1.6% |
| Noise 20 dB below | 4.1% | 1.1% | 0 | 600 ms | 1120 ms | 3.5%, 4.1% |
| Noise 10 dB below | 3.1% | 17.2% | 0 | 620 ms | 1860 ms | 7.6%, 7.0% |
| Noise 5 dB below | 4.1% | 36.8% | 0 | 640 ms | 1600 ms | 11.6%, 11.7% |

The turns were the same in each of 4 rounds, and the wrong words are the medians. The CPU time for a minute of sound went from 0.57 to 0.62 seconds without `--vad` to 0.92 to 0.95 with it.

### Phonon

```bash
bench/listen.py --rounds 7 --sound short.wav --sound long.wav --sound a.wav,b.wav,c.wav,d.wav \
  phonon=./bie=Phonon-2.5 parakeet=./bie=Parakeet
```

The machine, the recordings and the run are those of SpeedASR above, 7 rounds. The ranges are those of the rounds.

| | Phonon, times real time | First text | Parakeet, times real time | First text |
|---|---|---|---|---|
| 5 seconds | 86 (79 to 104) | 58 ms (48 to 63) | 70 (66 to 77) | 71 ms (65 to 75) |
| 2 minutes | 139 (120 to 146) | 181 ms (163 to 198) | 129 (120 to 145) | 207 ms (181 to 222) |
| 4 at once, 30 seconds each | 127 (117 to 145) | 508 ms (405 to 605) | 129 (108 to 144) | 508 ms (399 to 666) |

Phonon's server took 563 MiB at most and Parakeet's 841 MiB, both with four recordings at once. After loading it is 353 and 618 MiB. [PARAKEET.md](../PARAKEET.md#original-parakeet-accuracy-and-speed) has Parakeet against three other engines.

**Against Fermion Research's own engine** (0.3.44, the same file, without HTTP) on the same machine: medians in ms of 6 rounds in turns, and of 5 for the last row
(`bench/against_asr.py --engines bie-phonon,fermion-phonon`):

| | `bie`, 8 threads | Fermion | Ratio in a round, middle half | `bie`, 1 thread | Fermion | Ratio |
|---|---|---|---|---|---|---|
| 5 seconds | 48 | 66 | 1.4 (1.1 to 1.5) | 181 | 222 | 1.2 (1.2 to 1.2) |
| 15 seconds | 116 | 148 | 1.3 (1.3 to 1.3) | 556 | 637 | 1.1 (1.1 to 1.2) |
| 2 minutes | 727 | 1,132 | 1.6 (1.5 to 1.6) | 4,503 | 5,526 | 1.2 (1.2 to 1.3) |
| 8 of 15 seconds at once | 647 | 1,198 | 1.9 (1.8 to 1.9) | 4,586 | 5,143 | 1.2 (1.1 to 1.2) |

`bie` took 532 to 591 MiB with 8 threads and Fermion's engine 954 to 1,043.
The server gives nearly all threads to the first part of a recording. That costs some speed. In an earlier build, in turns with the program in [PARAKEET.md](../PARAKEET.md), which
works on 8 parts side by side without a server, it was as fast with 2 minutes (88 to 90 times real time) and a tenth slower with 4 recordings (83 to 93, 9 rounds), but the first text came
after 340 ms instead of 1339 ms and after 763 ms instead of 1296 ms. PARAKEET.md has higher speeds of that same program from another machine.

As the ears of the assistant below, in the same earlier build, with Qwen2.5-0.5B Q4_0 and Kitten Pico, in turns over 7 rounds: the first sound came 271 ms (241 to 323) after the end of a question of 5 seconds, against
245 ms (205 to 283) with SpeedASR and 604 ms (567 to 712) with Qwen3-ASR. With 4 people at once it took 768, 579 and 1735 ms. The server with Phonon took 1,039 MB.

**Wrong words.** The 437 English clips from above, and 40 clips from VoxPopuli's test set in each of three other languages:

| | Phonon | Qwen3-ASR 0.6B | Words |
|---|---|---|---|
| English | 795 (11.0%) | 805 (11.2%) | 7,199 |
| German | 91 (12.3%) | 122 (16.5%) | 738 |
| French | 89 (9.1%) | 121 (12.3%) | 983 |
| Spanish | 80 (7.1%) | 107 (9.5%) | 1,128 |

These are Phonon's counts over HTTP, 8 clips at once, and the same as in [PARAKEET.md](../PARAKEET.md), which has the rules for counting and where Qwen's counts are from. 40 clips are a
small sample. We haven't tested the other 21 languages. All 557 texts were the same with 1, 3 and 8 threads, and with the portable build.

### A voice assistant

```bash
bench/assistant.py --sound question.wav --clients 1,4 \
  small=./bie=qwen2.5-0.5b-instruct-q4_0.gguf=SpeedASR-v1-65M=kitten-tts-2-pico \
  qwen=./bie=qwen2.5-0.5b-instruct-q4_0.gguf=ASR.gguf+MMPROJ.gguf=TTS.gguf+CODEC.gguf
```

Each server runs three models. A client sends 5 seconds of sound, asks the language model for an answer to the text, and has the first sentence said while the rest is
still being written. All times count from the end of the recording, on the machine from above. The answers differ a little from round to round, and so do the times.

| Median and range | Text of the question | First sentence of the answer | First sound | Peak memory |
|---|---|---|---|---|
| SpeedASR and Kitten Pico, 1 client | 29 ms (22 to 34) | 200 ms (168 to 348) | **260 ms** (213 to 423) | 637 MiB |
| The same with `--fast-voice` | 25 ms (23 to 31) | 191 ms (155 to 291) | **232 ms** (204 to 333) | 621 MiB |
| Qwen3-ASR and Qwen3-TTS, 1 client | 620 ms (587 to 697) | 838 ms (740 to 907) | **929 ms** (827 to 1007) | 2,617 MiB |
| SpeedASR and Kitten Pico, 4 clients | 46 ms (32 to 57) | 429 ms (319 to 537) | **536 ms** (394 to 701) | the same servers |
| The same with `--fast-voice` | 46 ms (35 to 107) | 461 ms (338 to 573) | **521 ms** (394 to 689) | |
| Qwen3-ASR and Qwen3-TTS, 4 clients | 1229 ms (1053 to 1616) | 1647 ms (1451 to 2032) | **1769 ms** (1559 to 2296) | |

That is 9 rounds each. The small models were 3.3 times as fast (2.3 to 4.0) with one client and 3.4 times (2.7 to 3.9) with four. Most of the wait is now the language model.

Threads go to whoever waits. With one client the three steps come one after the other, so each has nearly all of them.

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
