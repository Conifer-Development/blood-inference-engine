# Kitten TTS 2 from phoneme IDs to audio

## Workspace reuse and the first exact sample

Tested on Linux with eight AMD EPYC vCPUs (family 26, model 68), Blood 0.0.23, Clang 18, native release with full LTO. Baseline `83ef941` already includes both voices. The new build is `062514c`.

### Why the generator still needs the whole piece

I inspected both released `kitten_tts_2_<family>_en.onnx` graphs with `onnx.load` (ONNX 1.24.0). The text encoder attends to the entire input. The LSTMs are bidirectional, including the duration predictor and the shared recurrence after expansion. Pitch, energy and decoder residual blocks use instance normalization over time.

That dependence continues into the generator. At each of two rates there are three paths (noise, left and right), each with six adaptive normalizations. The two branches at each rate share their first statistics in the released graphs. The resulting 68 `ReduceMean` nodes, numbers 42 through 109, all reduce the last axis of a channels-first tensor. Each pair computes the mean and the mean squared deviation. The last pair takes the output of `/convs1.2_5/Conv` and its squared deviations. It supplies the normalized input to Snake just before `/convs2.2_5/Conv`. The other branch has its own final pair, 98 and 99. The test in `decoder_tests.blood` changes just the last input row, outside the convolution halo, and observes a change at row zero.

Computing the statistics first therefore requires the preceding convolutions across the piece, in sequence. The 256-row reductions in `coefficients` must also combine in their original order. After the last statistics, the last residual convolution has radius one, the post filter radius three, and inverse STFT sample `i` reads through row `floor((i + 10) / 5)`. The new code skips unneeded post-filter rows while retaining the input halo.

A streaming trim could hold five 5 ms steps before the first loud step and delay the trailing quiet run and final fade until the last loud step is known. There is a further constraint. A nonfinite sample anywhere in the returned wave fails the utterance, and `Speaker.utter` can retry it as two different utterances. Sending a prefix before validation would commit to samples that the original implementation can discard. The server still schedules and emits whole pieces in order.

The sandbox timing probe `python3 timekt.py good` ran a version of `bie.kitten.main` instrumented with `std.perf.now_ns()` just before `encode` and immediately after `coefficients` in the last right-branch step. The full time includes clipping, fades and the output copy. These are network times for Eleanor, speed 1, eight threads, two warm-ups and 20 measured calls on each prompt. Columns are median [min, max] in ms and the median within-call percentage. The percentage measures this execution order and is not a lower bound on a different implementation.

| Model | IDs | Last statistics ready | Whole call | Time spent through last statistics |
|---|---:|---:|---:|---:|
| Pico | 40 | 12.66 [11.98, 13.64] | 13.54 [12.75, 14.55] | 93.5% |
| Pico | 116 | 33.46 [30.81, 37.94] | 36.16 [33.57, 41.27] | 92.2% |
| Nano | 40 | 33.46 [31.00, 39.19] | 35.20 [32.54, 41.11] | 95.3% |
| Nano | 116 | 88.47 [80.28, 109.10] | 93.48 [84.78, 114.30] | 95.2% |

For the 40-ID Pico prompt even an instantaneous suffix would leave a median of 12.66 ms before any server or text work. The input to the final normalization is itself the result of a full sequence of convolutions. Using a smaller normalization window changes the samples.

### Storage

Each upsampling filter is packed as two one-stride projections. The skip stays in the destination until the final FMA. The generator borrows three full-rate vectors and one smaller vector from the encoder. The first stage keeps the spectrum for the second noise filter, then that space can hold the second stage result. The first stage result is reused for the wave. The same vectors also cover decoder scratch.

The sandbox probe `python3 rawcompare.py orig good` used the IDs under [Reproduction](#reproduction) at speed 1 with Eleanor, plus three repeats of the 38 inner IDs with one pair of outer zeros for 116 IDs. It summed vector lengths in Workspace, Encoder and Decoder after the second call, counting four bytes per float and eight per duration. MB here is decimal per second returned by `Kitten.speak`, before the server trims pauses. It excludes weights, output, stacks and allocator overhead. A reused workspace retains the maximum sizes seen. The ratio depends on the duration of the removed end token and is not a bound for arbitrary inputs.

| Model | IDs | Seconds | Old bytes | New bytes | Old MB/s | New MB/s |
|---|---:|---:|---:|---:|---:|---:|
| Pico | 9 | 0.850 | 6,122,376 | 2,526,376 | 7.20 | 2.97 |
| Pico | 40 | 2.325 | 14,477,096 | 5,900,992 | 6.23 | 2.54 |
| Pico | 116 | 6.650 | 38,719,648 | 15,752,704 | 5.82 | 2.37 |
| Nano | 9 | 1.075 | 9,033,920 | 3,848,904 | 8.40 | 3.58 |
| Nano | 40 | 3.050 | 25,830,176 | 10,891,104 | 8.47 | 3.57 |
| Nano | 116 | 7.925 | 65,208,560 | 27,382,528 | 8.23 | 3.46 |

### Checks and HTTP measurements

The sandbox drivers `python3 rawcompare.py orig good` and `python3 rawcompare.py orig good3 orig3 goodp origp` compared raw float bytes on Pico and Nano, Eleanor and Otis, 9, 40 and 116 IDs, 1, 4 and 8 threads, old and new, native, x86-64-v3 and portable. All matched and the second calls allocated nothing on the caller. The CLI tests (`python3 exact.py old go old3 go3 oldp gop`) compared the full WAV bytes with 1, 3 and 8 threads on all three builds. They covered “Hello.”, a sentence and a two-paragraph text, using Eleanor, Otis and Edith at speeds 1, 1.25 and 0.8 respectively. A concurrent HTTP test compared the PCM from 16 native clients on the same inputs. All matched.

For the HTTP benchmark, build each checkout with `BLOOD_CPU=native blood build --release --lto full -o PROGRAM`. Run the following once per model, changing `pico` to `nano` for the second.

```sh
python3 bench/kitten.py --seconds 8 --clients 1,4,16 old=./bie-old=pico go=./bie-go=pico
```

The long-text driver imported `bench/kitten.py`, replaced `LINES` with the following rotations of the original six sentences, and set `self.sentences = 1` per client per turn. All other benchmark logic was unchanged.

```python
a = kitten.LINES
kitten.LINES = [" ".join((a[k:] + a[:k]) * 2) for k in range(6)]
```

The servers took turns in reverse order every other round after a warm-up turn each. Speed is median [min, max] audio seconds per wall second. First sound is the median / 95th percentile in ms. Peak is process VmHWM in MiB, including weights and workspaces. The pool allows 512 units of text for Pico, up from 256. Nano keeps its original 256. This estimate limits concurrent pieces. It is not a hard process memory limit.

| Model | Text | Clients | Rounds | Old speed | New speed | Old first | New first | MiB old / new |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pico | Short | 1 | 43 | 127.5 [108.0, 153.9] | 125.2 [113.6, 162.4] | 16 / 19 | 16 / 19 | 76 / 76 |
| Pico | Short | 4 | 16 | 188.5 [168.6, 201.1] | 186.1 [171.0, 205.4] | 42 / 52 | 42 / 53 | 165 / 91 |
| Pico | Short | 16 | 5 | 191.7 [189.6, 203.5] | 240.8 [224.4, 242.2] | 164 / 184 | 134 / 152 | 132 / 115 |
| Pico | Long | 1 | 30 | 188.5 [167.5, 202.1] | 195.4 [175.2, 213.0] | 20 / 24 | 19 / 23 | 140 / 118 |
| Pico | Long | 4 | 9 | 214.2 [203.2, 217.7] | 211.5 [204.5, 228.4] | 36 / 65 | 42 / 60 | 147 / 121 |
| Pico | Long | 16 | 4 | 213.7 [204.3, 214.0] | 214.4 [209.5, 221.9] | 96 / 168 | 106 / 172 | 160 / 136 |
| Nano | Short | 1 | 18 | 71.1 [65.9, 75.5] | 72.4 [62.6, 75.6] | 37 / 44 | 37 / 43 | 153 / 153 |
| Nano | Short | 4 | 7 | 98.2 [97.3, 99.3] | 100.3 [99.2, 103.3] | 108 / 125 | 105 / 124 | 295 / 157 |
| Nano | Short | 16 | 4 | 100.3 [98.4, 105.0] | 103.4 [97.9, 104.4] | 421 / 462 | 415 / 464 | 232 / 153 |
| Nano | Long | 1 | 11 | 83.4 [65.9, 94.6] | 86.5 [74.8, 95.1] | 46 / 60 | 46 / 50 | 204 / 155 |
| Nano | Long | 4 | 4 | 97.1 [93.1, 101.7] | 99.0 [92.1, 100.1] | 88 / 168 | 87 / 174 | 241 / 155 |
| Nano | Long | 16 | 4 | 87.5 [77.9, 100.6] | 86.6 [78.2, 100.7] | 322 / 574 | 295 / 511 | 242 / 155 |

On Nano, reversing the order for 16 long-text clients with `--seconds 8 --clients 16` gave 96.7× [95.5, 98.0] vs 97.6× [96.8, 101.1] over four rounds. First sound was 253 / 429 vs 252 / 456 ms and peak memory was 238 vs 177 MiB. The small throughput difference changed sign.

The 16-client short Pico gain repeated. One- and four-client Pico throughput differences are small and changed sign between runs. With long Pico texts, median first sound rose at four and sixteen clients. More simultaneous pieces can improve throughput while delaying the first completions.

A previous run on `703cd00` had the same Pico code and more space for Nano. On short Pico texts the old and new one-client rates were 124.7× and 126.3× (51 rounds), and the four-client rates were 191.5× and 196.7× (20 rounds). With `--seconds 10`, six alternating rounds at 16 clients gave 186.8× [178.5, 197.2] vs 239.7× [232.7, 244.3] on short Pico requests. Median / p95 first sound fell from 169 / 196 to 132 / 148 ms. Reversing server order and client counts with `--seconds 7 --clients 16,4,1` gave 176.8× [172.6, 182.1] vs 225.2× [224.1, 227.7] and 180 / 198 vs 140 / 153 ms at 16 clients over four rounds. In the 10-second run, long Pico texts ran faster at 16 clients (214.6× to 225.4×) but median first sound rose from 96 to 102 ms.

At 320 units, Nano reached 208 MiB on 16 long texts (four rounds, 98.5× to 101.7×), so it went back to 256. In an earlier version the decoder borrowed one of Nano's two CNN work vectors. The odd number of CNN layers trades their places on every call. The second call allocated again on the 9-ID prompt. Borrowing the panel and text vectors instead fixed it.

## Zen 5 follow-up

On eight Linux vCPUs (AMD EPYC family 26 model 68, Zen 5, 32 MiB shared L3), the default path preserves the previous float samples. It reaches **175.66× for Pico and 97.54× for Nano** on the 40-ID sentence. It reaches **283.28× aggregate for eight Pico callers**, and returns all of “Hello.” in **8.22 ms** on a warm model. These are network times. They exclude model loading, phonemization, file I/O and queuing.

Build with the command under [Reproduction](#reproduction). Use the same files and IDs. Replace the thread argument with `THREADSxCALLERS` to give that many simultaneous callers a shared model, one global worker pool and separate workspaces. All callers speak the same prompt and voice independently. The benchmark checks their outputs for equality and writes the first WAV.

### Paired results against the first round

Blood 0.0.23, Clang 18, native release, full LTO. The baseline is `6e4c0f6` (first-round network with the multi-caller benchmark), compared with `47f8d7c` The timing and oracle scripts are sandbox-only tools. The driver ran `python3 measure2.py single pico 1,4,8,1x8 6 main A` and the Nano equivalent, then repeated with model and thread order reversed for session B. It held all three processes open in `step` mode, warmed each twice, waited 20 ms before each timed request, rotated their order and reversed the order every other round. The short prompt used `8 12 short A`. No concurrent measurements.

Median [min, max] of 12 rounds, in times real time except the “Hello.” rows in ms. Gain is the median paired time ratio. Peak MiB is the maximum Linux VmHWM in baseline / direct order for one process including shared weights and workspaces.

| Model | Callers × threads | First round | Now | Gain | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Pico | 1 × 1 | 33.82 [33.02, 34.64] | 39.60 [38.63, 40.57] | 1.167 | 59.5 / 59.5 |
| Pico | 1 × 4 | 101.02 [91.51, 111.71] | 116.78 [100.55, 135.82] | 1.203 | 59.5 / 59.4 |
| Pico | 1 × 8 | 136.67 [130.30, 150.92] | 175.66 [157.19, 192.83] | 1.295 | 59.5 / 59.4 |
| Pico | 8 × 1 | 238.70 [219.44, 250.55] | 283.28 [258.85, 290.06] | 1.188 | 163.8 / 146.7 |
| Pico “Hello.” (ms) | 1 × 8 | 9.19 [8.17, 12.81] | 8.22 [7.17, 8.85] | 1.139 | 59.5 / 59.5 |
| Nano | 1 × 1 | 18.10 [17.07, 18.40] | 19.73 [18.62, 20.09] | 1.090 | 133.9 / 133.9 |
| Nano | 1 × 4 | 58.34 [53.24, 61.69] | 65.58 [60.89, 70.18] | 1.139 | 133.9 / 134.0 |
| Nano | 1 × 8 | 82.49 [65.37, 89.35] | 97.54 [87.42, 107.84] | 1.199 | 133.8 / 133.9 |
| Nano | 8 × 1 | 113.77 [84.13, 132.31] | 130.79 [115.53, 140.42] | 1.104 | 306.5 / 272.4 |
| Nano “Hello.” (ms) | 1 × 8 | 16.05 [15.16, 18.57] | 14.32 [13.34, 15.72] | 1.143 | 133.7 / 133.8 |

### Choosing a worker limit

**Use one shared pool and allow each utterance the full pool width.** This rule was within 4% of the best median for every tested caller count. The Blood pool can give idle workers the next time block. A per-call limit of eight here still means eight workers total. Give each caller its own workspace. With a queue of sixteen, consider admitting eight at a time if memory is tight. For example, direct Nano reached 275.5 MiB with eight active callers at width eight and 475.2 MiB with sixteen.

Aggregate audio seconds per wall second, six rounds per split. Each row is a separate experiment. Compare the four limits **within a row**. The host's available speed varied substantially between sweeps.  The sandbox commands were `python3 measure2.py split pico 1,2,4,8,16 6 main sweep` and the same for Nano, with workers alternating in rotating order. To repeat a configuration manually use e.g. `4x8` for eight callers allowed up to four workers each.

| Model | Mode | Callers | 1 worker | 2 workers | 4 workers | 8 workers |
|---|---|---:|---:|---:|---:|---:|
| Pico | direct | 1 | 40.8 | 74.4 | 110.8 | 165.3 |
| Pico | direct | 2 | 79.8 | 121.0 | 217.2 | 241.1 |
| Pico | direct | 4 | 153.3 | 228.2 | 224.8 | 253.0 |
| Pico | direct | 8 | 237.3 | 265.9 | 267.2 | 272.9 |
| Pico | direct | 16 | 281.7 | 283.3 | 287.2 | 286.7 |
| Nano | direct | 1 | 19.8 | 37.9 | 66.3 | 105.3 |
| Nano | direct | 2 | 37.8 | 71.2 | 112.6 | 122.9 |
| Nano | direct | 4 | 71.7 | 126.3 | 128.7 | 125.4 |
| Nano | direct | 8 | 130.8 | 138.2 | 141.2 | 140.3 |
| Nano | direct | 16 | 98.0 | 113.0 | 119.3 | 118.8 |

### First sound in a fresh workspace

Six alternating fresh processes per build with files in the OS cache. The timer starts after loading. Command `python3 measure2.py cold pico 8 6 short,main,long first`, repeated for Nano. The long prompt repeats the 38 interior IDs three times with a single pair of outer zeros. All time columns are ms.

| Model and input | Callers × threads | First round | Now | Gain | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Pico 9 IDs | 1 × 8 | 15.10 [13.44, 16.53] | 11.79 [10.43, 16.75] | 1.262 | 59.4 / 59.5 |
| Pico 40 IDs | 1 × 8 | 28.89 [25.27, 32.09] | 20.45 [17.08, 22.81] | 1.413 | 59.5 / 59.4 |
| Pico 116 IDs | 1 × 8 | 68.38 [63.01, 70.09] | 45.58 [42.17, 48.13] | 1.483 | 75.5 / 71.5 |
| Nano 9 IDs | 1 × 8 | 22.65 [20.52, 24.97] | 19.07 [17.49, 22.86] | 1.173 | 133.8 / 133.9 |
| Nano 40 IDs | 1 × 8 | 57.93 [53.89, 61.56] | 43.46 [41.09, 47.29] | 1.361 | 134.0 / 133.8 |
| Nano 116 IDs | 1 × 8 | 164.52 [134.35, 177.59] | 115.89 [102.47, 126.45] | 1.401 | 146.3 / 135.9 |

For “Hello.” the median load cost alone was 22.57 / 23.20 / 23.29 ms for Pico and 40.10 / 41.02 / 46.63 ms for Nano. For 116 IDs, the large buffers are sized once after duration prediction. Direct Pico took 45.58 ms on the first call and 41.46 ms on the second, with 9,962 and zero median minor faults respectively. Direct Nano took 115.89 and 102.28 ms, with 16,452 and one. The original first-call medians were 11,978 and 19,057 faults.

A separate sandbox probe (`python3 pages.py`, two sessions of nine rounds per condition, 116 IDs, eight workers, direct mode) rotated three cases within one already loaded process. It kept the output vector, retained old workspaces when testing fresh ones, and touched every cache line of a separate 64 MiB buffer **outside** the timer in the cache experiment. The table gives median ms for session A / B and the range over both sessions.

| Model | Reuse | Fresh workspace | Reuse after cache sweep |
|---|---|---|---|
| Pico | 44.82 / 41.64 [36.96, 48.94] | 48.37 / 45.00 [41.55, 52.90] | 45.35 / 43.87 [40.54, 53.16] |
| Nano | 97.36 / 96.34 [86.78, 112.61] | 106.37 / 100.30 [93.09, 120.59] | 101.28 / 93.80 [90.15, 112.20] |

Fresh workspaces incurred about 9,480–9,490 median minor faults for Pico and 15,990–15,992 for Nano. Reuse gave zero median faults and zero caller allocations in both conditions. Initial allocation and page population are the more consistent cost. A sequential cache sweep cannot guarantee eviction from every private cache, and the ranges overlap.

### Arithmetic limit and rejected experiments

The first-round layer counts below give 3.15 GMAC for 2.325 s of Pico audio and 9.31 GMAC for 3.05 s of Nano audio. The sandbox `peakgen.py` Blood probe (12 independent eight-lane float FMAs, 12 million steps, fastest of ten) gave 82 GMAC/s for one worker and 657 GMAC/s for eight. At this measured rate the direct arithmetic alone takes about 4.8 and 14.2 ms. The corresponding ceilings are 485× and 215×. The single-caller direct medians reach 36% and 45% of those ceilings. Eight simultaneous callers reach 58% and 61%. The ceiling ignores memory, scheduling, reductions and nonlinear functions.

Blood 0.0.23 exposes float FMA through eight lanes. `blood map --sig 'std.simd.*'` lists no float32×16 FMA. `objdump -d --no-show-raw-insn` showed twelve YMM FMAs in the six-row tile and no ZMM FMA. A 16-element scalar FMA loop compiled to scalar instructions. A ten-row tile used the extended AVX-512 register file, but timed within about 1–4% of the smaller tile in both directions on the ALBERT projections. It did not justify another runtime path. There is no new AVX-512 requirement.

Generator normalization still combines 256-row sums in a fixed order. Each worker computes the normalized input for its convolution block and halo, applies the filter and adds the skip before releasing the block. The two residual paths share their initial mix. ALBERT projects Q, K and V together, and the recurrent projection reads the hidden state once per four panels. Running the forward and backward recurrences as separate jobs gave inconsistent results. Winograd F(4,3) filters made the sound 3% (Pico) and 10% (Nano) faster, but changed its rounding and took 166 lines, so we left them out.

### Rounding and portability

Sandbox `python3 matrix.py floats pcm` compared every float bit to the first round on both models, Eleanor and Otis, 9, 40 and 116 IDs, using 1, 4 and 8 workers and four callers limited to two workers each. All matched in direct mode. Native, x86-64-v3 and portable WAVs matched within each mode on the 40-ID sentence with 1, 4 and 8 workers and eight one-worker callers. The ARM64 musl executable was cross-built, without execution.

With ONNX Runtime 1.32.0 and the original float32 accuracy setup below, `python accuracy_all.py` and `python accuracy_win.py` injected the oracle noise before the source projection. All durations matched. The table gives raw waveform SNR in dB before trimming, clipping and fading. It uses the same four prompts as the first-round accuracy table.

| Model | Mode | Rice | Birch | Juice | Glue |
|---|---|---:|---:|---:|---:|
| Pico | Now | 55.248 | 59.793 | 51.826 | 50.012 |
| Nano | Now | 61.443 | 62.097 | 60.710 | 62.608 |


---

## First round on Zen 4

Measured on Linux, 8 AMD EPYC Zen 4 vCPUs with 96 MiB L3, Blood 0.0.23, Clang 18 and ONNX Runtime 1.32.0 CPU. These numbers cover the network and trimming. They exclude text processing, file I/O and model load. Each invocation returns the entire sentence. The short-sentence time is therefore also the earliest delivery time for its first samples.

### Reproduction

From the project root, with the Pico release files under `pico/` and Nano under `nano/`, “Rice is often served in round bowls.” has 40 IDs. The bench accepts the key in the voice pack, the thread count, the run count, the output path and the IDs. It writes the last run as 24 kHz mono PCM. Each stdout line gives the run index, nanoseconds, output samples, times real time and heap allocations on the caller. Load time goes to stderr.

```sh
BLOOD_CPU=native blood build bie.kitten.main --release --lto full --symbols -o kitten
for m in pico nano; do
  BIE_KITTEN_DIR=$m blood test src/safe src/kitten
  ./kitten "$m/config.json" "$m/kitten_tts_2_${m}_en.safetensors" "$m/voices_en.npz" eleanor 8 14 "$m.wav" \
    0 123 156 25 61 16 156 102 68 16 156 76 48 83 56 16 61 156 87 123 64 46 16 102 56 16 123 156 39 56 46 16 44 156 31 54 68 4 10 0
  ./kitten "$m/config.json" "$m/kitten_tts_2_${m}_en.safetensors" "$m/voices_en.npz" eleanor 8 14 "$m-short.wav" \
    0 50 83 54 156 31 4 10 0
done
```

For the paired experiment the sandbox driver ran `python turns.py pico 6 ~/kt-final` followed by the Nano command and then both again in reverse order. Each configuration warmed both processes twice, then alternated their order for six rounds per session. The driver used `step` in place of the run count and sent a byte on stdin to start each timed run. It waited 40 ms between samples to let the other pool go idle. For a single client the timer runs inside the worker. Four simultaneous clients use four processes per engine with two CPUs pinned to each. The timer covers dispatch until the last response. Their voices are Eleanor, Edith, Otis and Frank for Pico or Danny for Nano. Peak memory is the maximum observed Linux VmHWM in MiB, summed over workers for the four-client case. The oracle figure includes the Python process.

The timing oracle expanded the released ONNX model's constant DequantizeLinear operations once, retaining the original int8 rounding. It ran the resulting float graph with graph optimizations enabled and the same IDs, speed 1, style row and tail trimming. Blood loads original float32 safetensors. This matters for durations. The main sentence produced 2.325 s for Pico and 3.05 s for Nano in both engines. For four clients the aggregate lengths were 9.425 s in Blood and 9.45 s in ONNX for Pico, and 11.8 s in both for Nano.

### Throughput and peak memory

Times real time, median [min, max] of 12 rounds. Gain is the median paired ratio. Peak memory is shown in Blood / ONNX order.

| Model | Clients × threads | Blood | Expanded ONNX | Gain | Peak MiB |
|---|---|---|---|---|---|
| Pico | 1 × 1 | 27.30 [23.87, 29.39] | 20.04 [19.24, 21.46] | 1.37× | 59.5 / 138.5 |
| Pico | 1 × 4 | 61.53 [59.24, 65.91] | 31.79 [27.37, 35.54] | 1.97× | 59.3 / 138.9 |
| Pico | 1 × 8 | 82.32 [69.71, 97.44] | 33.44 [25.95, 37.38] | 2.58× | 59.4 / 139.5 |
| Pico | 4 × 2 | 138.11 [118.95, 163.29] | 75.72 [69.46, 95.83] | 1.79× | 238.3 / 555.3 |
| Nano | 1 × 1 | 13.22 [11.96, 14.87] | 11.58 [10.51, 12.83] | 1.16× | 133.9 / 200.0 |
| Nano | 1 × 4 | 39.75 [32.41, 43.51] | 23.42 [22.55, 26.15] | 1.64× | 133.9 / 200.4 |
| Nano | 1 × 8 | 51.29 [41.99, 60.39] | 25.45 [20.53, 29.69] | 2.04× | 133.9 / 201.0 |
| Nano | 4 × 2 | 74.86 [64.52, 87.49] | 58.42 [42.91, 64.59] | 1.38× | 536.0 / 793.6 |

“Hello.” at 8 threads took 14.59 ms [11.80, 19.71] in Blood and 38.03 ms [34.41, 44.68] in ONNX for Pico. Nano took 23.47 ms [19.95, 27.96] and 53.21 ms [48.97, 64.37]. These are warm numbers. On a shared CPU, Nano's longer-sentence median varied from 46.42× to 58.37× between the two sessions.

### Correctness

The accuracy oracle used a separate ONNX graph with optimizations disabled. The sandbox scripts `fp.py` and `ref.py` restored the original float32 tensors, including normalized convolution filters, transposed linear weights, reordered LSTM gates and 46 pairs of scale and bias initializers for adaptive normalization. The sandbox-only instrumentation in `instrument.py` captured intermediate results, supplied the graph's own sampled noise projected onto the source weights, and compared time-major outputs. Production uses the equivalent scalar normal with standard deviation equal to the length of that weight vector. Each 600-sample block starts a deterministic random stream.

`python accuracy_all.py` compared the waveform before clipping, fades and tail removal. All token durations matched for all eight runs. SNR is 20 log10 of the oracle L2 norm divided by the L2 norm of the difference.

| Input | Pico dB | Nano dB |
|---|---:|---:|
| Rice is often served in round bowls. | 55.25 | 61.44 |
| The birch canoe slid on the smooth planks. | 59.79 | 62.10 |
| The juice of lemons makes fine punch. | 51.83 | 60.71 |
| Glue the sheet to the dark blue background. | 50.01 | 62.61 |

The release tests compare float bits at 1, 4 and 8 threads and check allocations after warm-up. `python check_wave.py` also confirmed identical WAVs for all thread counts 1 through 8 on the 40-ID input. Listening quality and other languages were outside this comparison.

#### Relative L2 error by stage

The input is the 40-ID sentence above. In the context encoder, `ctxr` is the recurrent output and `ctx` includes the style-dependent normalization. In each generator path, suffixes `_0` and `_1` mark the first and second residual sums. The unsuffixed name denotes the third. `f0` through `f2` are the three pitch residual blocks and `f3` through `f5` are the energy blocks. The spectrum concatenates magnitude with raw phase. Near the branch cut a small signal change can move phase by almost 2π. The table includes that difference without wrapping it away. The two generator stages each have a noise residual (shape), a sum with the upsampled signal (mix), two residual paths (left and right) and their mean (stage).

| Stage | Pico | Nano |
|---|---:|---:|
| cnn0 | 7.43e-07 | 9.49e-07 |
| cnn1 | 7.038e-07 | 9.255e-07 |
| cnn2 | — | 8.402e-07 |
| text | 3.204e-07 | 3.497e-07 |
| bert0 | 2.929e-07 | 1.297e-06 |
| bert1 | 3.127e-07 | 2.911e-06 |
| bert2 | 3.401e-07 | 3.49e-06 |
| bert3 | 3.533e-07 | 3.533e-06 |
| bert4 | 3.729e-07 | 3.292e-06 |
| bert5 | 3.85e-07 | 3.793e-06 |
| bert6 | 3.843e-07 | 4.319e-06 |
| bert7 | 3.901e-07 | 4.328e-06 |
| bert8 | 3.875e-07 | 4.205e-06 |
| bert9 | 4.037e-07 | 3.705e-06 |
| bert10 | 4.089e-07 | 3.281e-06 |
| bert11 | 4.085e-07 | 3.3e-06 |
| bert | 4.21e-07 | 3.103e-06 |
| ctxr0 | 4.129e-07 | 2.568e-06 |
| ctx0 | 4.949e-07 | 2.54e-06 |
| ctxr1 | 3.964e-07 | 1.99e-06 |
| ctx1 | 4.254e-07 | 2.063e-06 |
| ctxr2 | — | 1.385e-06 |
| ctx2 | — | 1.856e-06 |
| context | 3.828e-07 | 1.671e-06 |
| timing | 2.826e-07 | 1.259e-06 |
| logits | 1.437e-07 | 5.207e-07 |
| shared | 2.387e-07 | 7.238e-07 |
| f0 | 3.957e-07 | 9.053e-07 |
| f1 | 2.102e-07 | 8.873e-07 |
| f2 | 1.906e-07 | 1.261e-06 |
| f3 | 4.173e-07 | 1.115e-06 |
| f4 | 2.621e-07 | 6.197e-07 |
| f5 | 2.983e-07 | 7.96e-07 |
| pitch | 1.888e-07 | 1.233e-06 |
| energy | 1.988e-07 | 6.751e-07 |
| decoder0 | 5.105e-07 | 1.224e-06 |
| decoder1 | 9.469e-07 | 1.204e-06 |
| decoder2 | 9.687e-07 | 1.196e-06 |
| decoder3 | 7.321e-07 | 1.048e-06 |
| decoder4 | 1.062e-06 | 1.354e-06 |
| phase | 2.065e-08 | 1.066e-07 |
| source | 9.753e-05 | 0.0002067 |
| spectrum | 0.0676 | 0.06321 |
| shape0_0 | 0.0009573 | 0.0004301 |
| shape0_1 | 0.00102 | 0.0004065 |
| shape0 | 0.001118 | 0.0003785 |
| mix0 | 0.0005249 | 7.289e-05 |
| left0_0 | 0.0004692 | 8.741e-05 |
| left0_1 | 0.0004237 | 0.0001097 |
| left0 | 0.0005564 | 0.0001594 |
| right0_0 | 0.0004978 | 8.216e-05 |
| right0_1 | 0.0005097 | 9.525e-05 |
| right0 | 0.0007063 | 0.0001463 |
| stage0 | 0.0005906 | 0.0001197 |
| shape1_0 | 0.002172 | 5.005e-05 |
| shape1_1 | 0.0008159 | 4.114e-05 |
| shape1 | 0.0005851 | 3.288e-05 |
| mix1 | 0.0004744 | 2.722e-05 |
| left1_0 | 0.0003707 | 3.12e-05 |
| left1_1 | 0.0003107 | 4.066e-05 |
| left1 | 0.0007292 | 8.358e-05 |
| right1_0 | 0.0004425 | 2.98e-05 |
| right1_1 | 0.0004652 | 4.55e-05 |
| right1 | 0.000523 | 0.0001227 |
| stage1 | 0.0005049 | 7.576e-05 |
| post | 0.0004825 | 2.907e-05 |
| wave | 0.001728 | 0.0008469 |

#### Layer times and arithmetic throughput

Separate instrumented 8-thread runs used `python timings.py` to insert monotonic timers in a sandbox copy, the native bench above with 9 runs, and `python layers.py pico` and `python layers.py nano`. Each row is the median after discarding one warm-up. The profile includes measurement overhead and has different host load from the interleaved comparison.

MMAC counts millions of model multiply-adds. Dense and convolution counts are output rows × output channels × input channels × taps, including edge padding. LSTMs include both directions and both input and recurrent matrices. Attention counts both matrix products. AdaIN counts the style projection and times the whole normalization and activation. Elementwise arithmetic, nonlinear functions, copies, pooling and control work are excluded from the MAC count. The table covers the major products. Some surrounding operations, such as residual sums and GELU, run outside the row timers.

Peak is the fastest of ten measured all-register float32 FMA runs on the same sandbox, 497 GMAC/s. The sandbox `peakgen.py` emitted a Blood probe with 12 independent eight-lane accumulators × 12 million steps × 8 workers. The share column is the layer's useful MAC rate as a percent of that peak. Pico and Nano account for about 3.15 and 9.31 GMAC respectively, giving arithmetic-only floors of 6.3 and 18.7 ms at that rate. The instrumented whole calls took 37.86 and 77.38 ms median, about 17% and 24% of measured peak. A displayed 0.0% rounds to less than 0.05%.

| Layer | Pico MMAC | ms | % peak | Nano MMAC | ms | % peak |
|---|---:|---:|---:|---:|---:|---:|
| Text CNN 0 | 7.373 | 0.1500 | 9.9 | 13.107 | 0.2171 | 12.1 |
| Text CNN 1 | 7.373 | 0.1415 | 10.5 | 13.107 | 0.1812 | 14.6 |
| Text CNN 2 | — | — | — | 13.107 | 0.1827 | 14.4 |
| Text BiLSTM | 8.847 | 0.4188 | 4.3 | 15.729 | 0.5627 | 5.6 |
| ALBERT input | 1.966 | 0.0667 | 5.9 | 3.932 | 0.0893 | 8.9 |
| ALBERT 0 query | 5.898 | 0.0847 | 14.0 | 23.593 | 0.2092 | 22.7 |
| ALBERT 0 key | 5.898 | 0.0821 | 14.5 | 23.593 | 0.2026 | 23.4 |
| ALBERT 0 value | 5.898 | 0.0953 | 12.5 | 23.593 | 0.2077 | 22.9 |
| ALBERT 0 attention | 1.229 | 0.0609 | 4.1 | 2.458 | 0.0983 | 5.0 |
| ALBERT 0 output | 5.898 | 0.0823 | 14.4 | 23.593 | 0.1979 | 24.0 |
| ALBERT 0 expand | 15.729 | 0.1769 | 17.9 | 62.915 | 0.4966 | 25.5 |
| ALBERT 0 contract | 15.729 | 0.1831 | 17.3 | 62.915 | 0.4664 | 27.1 |
| ALBERT 1 query | 5.898 | 0.0728 | 16.3 | 23.593 | 0.1751 | 27.1 |
| ALBERT 1 key | 5.898 | 0.0684 | 17.4 | 23.593 | 0.1719 | 27.6 |
| ALBERT 1 value | 5.898 | 0.0719 | 16.5 | 23.593 | 0.1741 | 27.3 |
| ALBERT 1 attention | 1.229 | 0.0561 | 4.4 | 2.458 | 0.0831 | 6.0 |
| ALBERT 1 output | 5.898 | 0.0641 | 18.5 | 23.593 | 0.1745 | 27.2 |
| ALBERT 1 expand | 15.729 | 0.1248 | 25.4 | 62.915 | 0.3727 | 34.0 |
| ALBERT 1 contract | 15.729 | 0.1335 | 23.7 | 62.915 | 0.3750 | 33.8 |
| ALBERT 2 query | 5.898 | 0.0629 | 18.9 | 23.593 | 0.1637 | 29.0 |
| ALBERT 2 key | 5.898 | 0.0545 | 21.8 | 23.593 | 0.1584 | 30.0 |
| ALBERT 2 value | 5.898 | 0.0518 | 22.9 | 23.593 | 0.1548 | 30.7 |
| ALBERT 2 attention | 1.229 | 0.0475 | 5.2 | 2.458 | 0.0817 | 6.0 |
| ALBERT 2 output | 5.898 | 0.0592 | 20.0 | 23.593 | 0.1529 | 31.0 |
| ALBERT 2 expand | 15.729 | 0.1093 | 29.0 | 62.915 | 0.3808 | 33.2 |
| ALBERT 2 contract | 15.729 | 0.1155 | 27.4 | 62.915 | 0.3744 | 33.8 |
| ALBERT 3 query | 5.898 | 0.0625 | 19.0 | 23.593 | 0.1552 | 30.6 |
| ALBERT 3 key | 5.898 | 0.0597 | 19.9 | 23.593 | 0.1572 | 30.2 |
| ALBERT 3 value | 5.898 | 0.0561 | 21.2 | 23.593 | 0.1563 | 30.4 |
| ALBERT 3 attention | 1.229 | 0.0552 | 4.5 | 2.458 | 0.0773 | 6.4 |
| ALBERT 3 output | 5.898 | 0.0614 | 19.3 | 23.593 | 0.1701 | 27.9 |
| ALBERT 3 expand | 15.729 | 0.1149 | 27.5 | 62.915 | 0.3711 | 34.1 |
| ALBERT 3 contract | 15.729 | 0.1170 | 27.0 | 62.915 | 0.3367 | 37.6 |
| ALBERT 4 query | 5.898 | 0.0646 | 18.4 | 23.593 | 0.1465 | 32.4 |
| ALBERT 4 key | 5.898 | 0.0580 | 20.5 | 23.593 | 0.1498 | 31.7 |
| ALBERT 4 value | 5.898 | 0.0580 | 20.5 | 23.593 | 0.1500 | 31.6 |
| ALBERT 4 attention | 1.229 | 0.0556 | 4.5 | 2.458 | 0.0683 | 7.2 |
| ALBERT 4 output | 5.898 | 0.0608 | 19.5 | 23.593 | 0.1493 | 31.8 |
| ALBERT 4 expand | 15.729 | 0.1131 | 28.0 | 62.915 | 0.3700 | 34.2 |
| ALBERT 4 contract | 15.729 | 0.1186 | 26.7 | 62.915 | 0.3394 | 37.3 |
| ALBERT 5 query | 5.898 | 0.0613 | 19.4 | 23.593 | 0.1467 | 32.4 |
| ALBERT 5 key | 5.898 | 0.0557 | 21.3 | 23.593 | 0.1544 | 30.7 |
| ALBERT 5 value | 5.898 | 0.0606 | 19.6 | 23.593 | 0.1490 | 31.9 |
| ALBERT 5 attention | 1.229 | 0.0605 | 4.1 | 2.458 | 0.0853 | 5.8 |
| ALBERT 5 output | 5.898 | 0.0620 | 19.1 | 23.593 | 0.1748 | 27.2 |
| ALBERT 5 expand | 15.729 | 0.1171 | 27.0 | 62.915 | 0.3856 | 32.8 |
| ALBERT 5 contract | 15.729 | 0.1155 | 27.4 | 62.915 | 0.3119 | 40.6 |
| ALBERT 6 query | 5.898 | 0.0624 | 19.0 | 23.593 | 0.1473 | 32.2 |
| ALBERT 6 key | 5.898 | 0.0547 | 21.7 | 23.593 | 0.1535 | 30.9 |
| ALBERT 6 value | 5.898 | 0.0545 | 21.8 | 23.593 | 0.1447 | 32.8 |
| ALBERT 6 attention | 1.229 | 0.0516 | 4.8 | 2.458 | 0.0823 | 6.0 |
| ALBERT 6 output | 5.898 | 0.0679 | 17.5 | 23.593 | 0.1562 | 30.4 |
| ALBERT 6 expand | 15.729 | 0.1130 | 28.0 | 62.915 | 0.3539 | 35.8 |
| ALBERT 6 contract | 15.729 | 0.1041 | 30.4 | 62.915 | 0.3337 | 37.9 |
| ALBERT 7 query | 5.898 | 0.0555 | 21.4 | 23.593 | 0.1573 | 30.2 |
| ALBERT 7 key | 5.898 | 0.0511 | 23.2 | 23.593 | 0.1518 | 31.3 |
| ALBERT 7 value | 5.898 | 0.0560 | 21.2 | 23.593 | 0.1546 | 30.7 |
| ALBERT 7 attention | 1.229 | 0.0521 | 4.7 | 2.458 | 0.0843 | 5.9 |
| ALBERT 7 output | 5.898 | 0.0622 | 19.1 | 23.593 | 0.1646 | 28.8 |
| ALBERT 7 expand | 15.729 | 0.1237 | 25.6 | 62.915 | 0.3906 | 32.4 |
| ALBERT 7 contract | 15.729 | 0.1067 | 29.7 | 62.915 | 0.3514 | 36.0 |
| ALBERT 8 query | 5.898 | 0.0568 | 20.9 | 23.593 | 0.1578 | 30.1 |
| ALBERT 8 key | 5.898 | 0.0531 | 22.4 | 23.593 | 0.1526 | 31.1 |
| ALBERT 8 value | 5.898 | 0.0520 | 22.8 | 23.593 | 0.1598 | 29.7 |
| ALBERT 8 attention | 1.229 | 0.0464 | 5.3 | 2.458 | 0.0843 | 5.9 |
| ALBERT 8 output | 5.898 | 0.0548 | 21.7 | 23.593 | 0.1593 | 29.8 |
| ALBERT 8 expand | 15.729 | 0.1126 | 28.1 | 62.915 | 0.3388 | 37.4 |
| ALBERT 8 contract | 15.729 | 0.1097 | 28.9 | 62.915 | 0.3104 | 40.8 |
| ALBERT 9 query | 5.898 | 0.0615 | 19.3 | 23.593 | 0.1562 | 30.4 |
| ALBERT 9 key | 5.898 | 0.0551 | 21.5 | 23.593 | 0.1477 | 32.1 |
| ALBERT 9 value | 5.898 | 0.0500 | 23.8 | 23.593 | 0.1571 | 30.2 |
| ALBERT 9 attention | 1.229 | 0.0494 | 5.0 | 2.458 | 0.0816 | 6.1 |
| ALBERT 9 output | 5.898 | 0.0512 | 23.2 | 23.593 | 0.1649 | 28.8 |
| ALBERT 9 expand | 15.729 | 0.1030 | 30.7 | 62.915 | 0.3537 | 35.8 |
| ALBERT 9 contract | 15.729 | 0.0964 | 32.8 | 62.915 | 0.3436 | 36.8 |
| ALBERT 10 query | 5.898 | 0.0552 | 21.5 | 23.593 | 0.1759 | 27.0 |
| ALBERT 10 key | 5.898 | 0.0494 | 24.0 | 23.593 | 0.1612 | 29.5 |
| ALBERT 10 value | 5.898 | 0.0498 | 23.8 | 23.593 | 0.1715 | 27.7 |
| ALBERT 10 attention | 1.229 | 0.0441 | 5.6 | 2.458 | 0.0884 | 5.6 |
| ALBERT 10 output | 5.898 | 0.0504 | 23.5 | 23.593 | 0.1530 | 31.0 |
| ALBERT 10 expand | 15.729 | 0.1094 | 28.9 | 62.915 | 0.3771 | 33.6 |
| ALBERT 10 contract | 15.729 | 0.0931 | 34.0 | 62.915 | 0.3319 | 38.1 |
| ALBERT 11 query | 5.898 | 0.0507 | 23.4 | 23.593 | 0.1463 | 32.4 |
| ALBERT 11 key | 5.898 | 0.0511 | 23.2 | 23.593 | 0.1547 | 30.7 |
| ALBERT 11 value | 5.898 | 0.0508 | 23.4 | 23.593 | 0.1680 | 28.2 |
| ALBERT 11 attention | 1.229 | 0.0443 | 5.6 | 2.458 | 0.0954 | 5.2 |
| ALBERT 11 output | 5.898 | 0.0540 | 22.0 | 23.593 | 0.1528 | 31.1 |
| ALBERT 11 expand | 15.729 | 0.1084 | 29.2 | 62.915 | 0.3646 | 34.7 |
| ALBERT 11 contract | 15.729 | 0.0977 | 32.4 | 62.915 | 0.3400 | 37.2 |
| ALBERT reduce | 2.949 | 0.0567 | 10.5 | 7.864 | 0.0927 | 17.1 |
| Context BiLSTM 0 | 12.780 | 0.4003 | 6.4 | 20.972 | 0.6484 | 6.5 |
| Context BiLSTM 1 | 12.780 | 0.3934 | 6.5 | 20.972 | 0.6515 | 6.5 |
| Context BiLSTM 2 | — | — | — | 20.972 | 0.7148 | 5.9 |
| Duration BiLSTM | 12.780 | 0.4395 | 5.9 | 20.972 | 0.6705 | 6.3 |
| Duration output | 0.384 | 0.0286 | 2.7 | 0.512 | 0.0426 | 2.4 |
| Shared BiLSTM | 33.227 | 0.7861 | 8.5 | 67.633 | 1.5988 | 8.5 |
| F0 0 AdaIN 1 | 0.049 | 0.0366 | 0.3 | 0.066 | 0.0564 | 0.2 |
| F0 0 conv 1 | 11.502 | 0.1250 | 18.5 | 25.362 | 0.2214 | 23.1 |
| F0 0 AdaIN 2 | 0.049 | 0.0357 | 0.3 | 0.066 | 0.0553 | 0.2 |
| F0 0 conv 2 | 11.502 | 0.1224 | 18.9 | 25.362 | 0.1991 | 25.6 |
| F0 1 AdaIN 1 | 0.049 | 0.0270 | 0.4 | 0.066 | 0.0433 | 0.3 |
| F0 1 conv 1 | 11.502 | 0.0971 | 23.8 | 25.362 | 0.1915 | 26.7 |
| F0 1 AdaIN 2 | 0.025 | 0.0233 | 0.2 | 0.033 | 0.0333 | 0.2 |
| F0 1 conv 2 | 5.751 | 0.0647 | 17.9 | 12.681 | 0.1122 | 22.7 |
| F0 1 skip | 1.917 | 0.0343 | 11.2 | 4.227 | 0.0615 | 13.8 |
| F0 2 AdaIN 1 | 0.025 | 0.0208 | 0.2 | 0.033 | 0.0300 | 0.2 |
| F0 2 conv 1 | 5.751 | 0.0599 | 19.3 | 12.681 | 0.1049 | 24.3 |
| F0 2 AdaIN 2 | 0.025 | 0.0314 | 0.2 | 0.033 | 0.0373 | 0.2 |
| F0 2 conv 2 | 5.751 | 0.0571 | 20.3 | 12.681 | 0.1141 | 22.4 |
| F0 output | 0.020 | 0.0191 | 0.2 | 0.033 | 0.0295 | 0.2 |
| F0 down | 0.000 | 0.0018 | 0.0 | 0.000 | 0.0020 | 0.0 |
| Energy 0 AdaIN 1 | 0.049 | 0.0393 | 0.3 | 0.066 | 0.0400 | 0.3 |
| Energy 0 conv 1 | 11.502 | 0.1207 | 19.2 | 25.362 | 0.2042 | 25.0 |
| Energy 0 AdaIN 2 | 0.049 | 0.0444 | 0.2 | 0.066 | 0.0474 | 0.3 |
| Energy 0 conv 2 | 11.502 | 0.1231 | 18.8 | 25.362 | 0.2171 | 23.5 |
| Energy 1 AdaIN 1 | 0.049 | 0.0369 | 0.3 | 0.066 | 0.0488 | 0.3 |
| Energy 1 conv 1 | 11.502 | 0.0933 | 24.8 | 25.362 | 0.1900 | 26.9 |
| Energy 1 AdaIN 2 | 0.025 | 0.0242 | 0.2 | 0.033 | 0.0324 | 0.2 |
| Energy 1 conv 2 | 5.751 | 0.0648 | 17.9 | 12.681 | 0.1059 | 24.1 |
| Energy 1 skip | 1.917 | 0.0334 | 11.5 | 4.227 | 0.0642 | 13.3 |
| Energy 2 AdaIN 1 | 0.025 | 0.0253 | 0.2 | 0.033 | 0.0307 | 0.2 |
| Energy 2 conv 1 | 5.751 | 0.0577 | 20.0 | 12.681 | 0.1026 | 24.9 |
| Energy 2 AdaIN 2 | 0.025 | 0.0268 | 0.2 | 0.033 | 0.0334 | 0.2 |
| Energy 2 conv 2 | 5.751 | 0.0566 | 20.4 | 12.681 | 0.0938 | 27.2 |
| Energy output | 0.020 | 0.0178 | 0.2 | 0.033 | 0.0296 | 0.2 |
| Energy down | 0.000 | 0.0017 | 0.0 | 0.000 | 0.0018 | 0.0 |
| ASR residual | 1.278 | 0.0350 | 7.4 | 2.114 | 0.0527 | 8.1 |
| Decoder 0 AdaIN 1 | 0.050 | 0.0391 | 0.3 | 0.066 | 0.0463 | 0.3 |
| Decoder 0 conv 1 | 7.748 | 0.0786 | 19.8 | 19.170 | 0.1565 | 24.7 |
| Decoder 0 AdaIN 2 | 0.033 | 0.0266 | 0.2 | 0.049 | 0.0340 | 0.3 |
| Decoder 0 conv 2 | 5.112 | 0.0636 | 16.2 | 14.266 | 0.1205 | 23.8 |
| Decoder 0 skip | 2.583 | 0.0398 | 13.1 | 6.390 | 0.0716 | 18.0 |
| Decoder 1 AdaIN 1 | 0.050 | 0.0357 | 0.3 | 0.066 | 0.0418 | 0.3 |
| Decoder 1 conv 1 | 7.748 | 0.0818 | 19.1 | 19.170 | 0.1635 | 23.6 |
| Decoder 1 AdaIN 2 | 0.033 | 0.0224 | 0.3 | 0.049 | 0.0329 | 0.3 |
| Decoder 1 conv 2 | 5.112 | 0.0588 | 17.5 | 14.266 | 0.1109 | 25.9 |
| Decoder 1 skip | 2.583 | 0.0378 | 13.7 | 6.390 | 0.0693 | 18.6 |
| Decoder 2 AdaIN 1 | 0.050 | 0.0346 | 0.3 | 0.066 | 0.0453 | 0.3 |
| Decoder 2 conv 1 | 7.748 | 0.0725 | 21.5 | 19.170 | 0.1549 | 24.9 |
| Decoder 2 AdaIN 2 | 0.033 | 0.0253 | 0.3 | 0.049 | 0.0329 | 0.3 |
| Decoder 2 conv 2 | 5.112 | 0.0583 | 17.6 | 14.266 | 0.1104 | 26.0 |
| Decoder 2 skip | 2.583 | 0.0391 | 13.3 | 6.390 | 0.0674 | 19.1 |
| Decoder 3 AdaIN 1 | 0.050 | 0.0305 | 0.3 | 0.066 | 0.0410 | 0.3 |
| Decoder 3 conv 1 | 7.748 | 0.0781 | 20.0 | 19.170 | 0.1481 | 26.0 |
| Decoder 3 AdaIN 2 | 0.033 | 0.0236 | 0.3 | 0.049 | 0.0347 | 0.3 |
| Decoder 3 conv 2 | 5.112 | 0.0593 | 17.3 | 14.266 | 0.1118 | 25.7 |
| Decoder 3 skip | 2.583 | 0.0372 | 14.0 | 6.390 | 0.0676 | 19.0 |
| Decoder 4 AdaIN 1 | 0.050 | 0.0361 | 0.3 | 0.066 | 0.0417 | 0.3 |
| Decoder 4 conv 1 | 15.495 | 0.1090 | 28.6 | 38.341 | 0.2545 | 30.3 |
| Decoder 4 AdaIN 2 | 0.033 | 0.0396 | 0.2 | 0.049 | 0.0595 | 0.2 |
| Decoder 4 conv 2 | 10.224 | 0.0807 | 25.5 | 28.533 | 0.1979 | 29.0 |
| Decoder 4 skip | 2.583 | 0.0427 | 12.2 | 6.390 | 0.0797 | 16.1 |
| Source | 0.562 | 1.4493 | 0.1 | 0.697 | 1.9103 | 0.1 |
| STFT | 5.492 | 0.7350 | 1.5 | 6.812 | 0.9037 | 1.5 |
| Noise 0 | 35.144 | 0.2113 | 33.5 | 65.388 | 0.3408 | 38.6 |
| Generator 0 noise 0 AdaIN | 0.016 | 0.1035 | 0.0 | 0.025 | 0.1377 | 0.0 |
| Generator 0 noise 0 conv | 59.638 | 0.2553 | 47.0 | 166.441 | 0.5685 | 58.9 |
| Generator 0 noise 1 AdaIN | 0.016 | 0.0919 | 0.0 | 0.025 | 0.1134 | 0.0 |
| Generator 0 noise 1 conv | 59.638 | 0.2706 | 44.3 | 166.441 | 0.6165 | 54.3 |
| Generator 0 noise 2 AdaIN | 0.016 | 0.0877 | 0.0 | 0.025 | 0.1135 | 0.0 |
| Generator 0 noise 2 conv | 59.638 | 0.2376 | 50.5 | 166.441 | 0.5892 | 56.8 |
| Generator 0 noise 3 AdaIN | 0.016 | 0.0869 | 0.0 | 0.025 | 0.1297 | 0.0 |
| Generator 0 noise 3 conv | 59.638 | 0.2236 | 53.7 | 166.441 | 0.6104 | 54.9 |
| Generator 0 noise 4 AdaIN | 0.016 | 0.0816 | 0.0 | 0.025 | 0.1245 | 0.0 |
| Generator 0 noise 4 conv | 59.638 | 0.2367 | 50.7 | 166.441 | 0.7133 | 46.9 |
| Generator 0 noise 5 AdaIN | 0.016 | 0.0800 | 0.0 | 0.025 | 0.1366 | 0.0 |
| Generator 0 noise 5 conv | 59.638 | 0.2370 | 50.6 | 166.441 | 0.6343 | 52.8 |
| Upsample 0 | 34.079 | 0.3092 | 22.2 | 95.109 | 0.6213 | 30.8 |
| Generator 0 left 0 AdaIN | 0.016 | 0.0752 | 0.0 | 0.025 | 0.1265 | 0.0 |
| Generator 0 left 0 conv | 25.559 | 0.1264 | 40.7 | 71.332 | 0.2938 | 48.8 |
| Generator 0 left 1 AdaIN | 0.016 | 0.0773 | 0.0 | 0.025 | 0.1163 | 0.0 |
| Generator 0 left 1 conv | 25.559 | 0.1209 | 42.5 | 71.332 | 0.2998 | 47.9 |
| Generator 0 left 2 AdaIN | 0.016 | 0.0680 | 0.0 | 0.025 | 0.1123 | 0.0 |
| Generator 0 left 2 conv | 25.559 | 0.1351 | 38.1 | 71.332 | 0.2983 | 48.1 |
| Generator 0 left 3 AdaIN | 0.016 | 0.0759 | 0.0 | 0.025 | 0.1136 | 0.0 |
| Generator 0 left 3 conv | 25.559 | 0.1206 | 42.6 | 71.332 | 0.2883 | 49.8 |
| Generator 0 left 4 AdaIN | 0.016 | 0.0778 | 0.0 | 0.025 | 0.1119 | 0.0 |
| Generator 0 left 4 conv | 25.559 | 0.1211 | 42.5 | 71.332 | 0.2935 | 48.9 |
| Generator 0 left 5 AdaIN | 0.016 | 0.0765 | 0.0 | 0.025 | 0.1557 | 0.0 |
| Generator 0 left 5 conv | 25.559 | 0.1334 | 38.6 | 71.332 | 0.2916 | 49.2 |
| Generator 0 right 0 AdaIN | 0.016 | 0.0988 | 0.0 | 0.025 | 0.1336 | 0.0 |
| Generator 0 right 0 conv | 25.559 | 0.1184 | 43.4 | 71.332 | 0.2956 | 48.6 |
| Generator 0 right 1 AdaIN | 0.016 | 0.0737 | 0.0 | 0.025 | 0.1134 | 0.0 |
| Generator 0 right 1 conv | 25.559 | 0.1221 | 42.1 | 71.332 | 0.2945 | 48.7 |
| Generator 0 right 2 AdaIN | 0.016 | 0.0789 | 0.0 | 0.025 | 0.1196 | 0.0 |
| Generator 0 right 2 conv | 25.559 | 0.1193 | 43.1 | 71.332 | 0.3172 | 45.2 |
| Generator 0 right 3 AdaIN | 0.016 | 0.0754 | 0.0 | 0.025 | 0.1159 | 0.0 |
| Generator 0 right 3 conv | 25.559 | 0.1213 | 42.4 | 71.332 | 0.3180 | 45.1 |
| Generator 0 right 4 AdaIN | 0.016 | 0.0802 | 0.0 | 0.025 | 0.1120 | 0.0 |
| Generator 0 right 4 conv | 25.559 | 0.1232 | 41.8 | 71.332 | 0.3228 | 44.5 |
| Generator 0 right 5 AdaIN | 0.016 | 0.0915 | 0.0 | 0.025 | 0.1210 | 0.0 |
| Generator 0 right 5 conv | 25.559 | 0.1238 | 41.5 | 71.332 | 0.3131 | 45.8 |
| Noise 1 | 8.787 | 0.1926 | 9.2 | 16.348 | 0.2532 | 13.0 |
| Generator 1 noise 0 AdaIN | 0.008 | 0.1836 | 0.0 | 0.012 | 0.2901 | 0.0 |
| Generator 1 noise 0 conv | 140.586 | 0.5478 | 51.6 | 392.350 | 1.4741 | 53.6 |
| Generator 1 noise 1 AdaIN | 0.008 | 0.1789 | 0.0 | 0.012 | 0.3236 | 0.0 |
| Generator 1 noise 1 conv | 140.586 | 0.5433 | 52.1 | 392.350 | 1.3873 | 56.9 |
| Generator 1 noise 2 AdaIN | 0.008 | 0.1692 | 0.0 | 0.012 | 0.3191 | 0.0 |
| Generator 1 noise 2 conv | 140.586 | 0.4887 | 57.9 | 392.350 | 1.5129 | 52.2 |
| Generator 1 noise 3 AdaIN | 0.008 | 0.1814 | 0.0 | 0.012 | 0.3107 | 0.0 |
| Generator 1 noise 3 conv | 140.586 | 0.5138 | 55.1 | 392.350 | 1.4126 | 55.9 |
| Generator 1 noise 4 AdaIN | 0.008 | 0.1667 | 0.0 | 0.012 | 0.2836 | 0.0 |
| Generator 1 noise 4 conv | 140.586 | 0.5358 | 52.8 | 392.350 | 1.4273 | 55.3 |
| Generator 1 noise 5 AdaIN | 0.008 | 0.1721 | 0.0 | 0.012 | 0.3560 | 0.0 |
| Generator 1 noise 5 conv | 140.586 | 0.5018 | 56.4 | 392.350 | 1.3978 | 56.5 |
| Upsample 1 | 51.118 | 0.4893 | 21.0 | 142.664 | 0.8900 | 32.3 |
| Generator 1 left 0 AdaIN | 0.008 | 0.1970 | 0.0 | 0.012 | 0.3385 | 0.0 |
| Generator 1 left 0 conv | 38.342 | 0.2174 | 35.5 | 107.005 | 0.5084 | 42.3 |
| Generator 1 left 1 AdaIN | 0.008 | 0.1777 | 0.0 | 0.012 | 0.3059 | 0.0 |
| Generator 1 left 1 conv | 38.342 | 0.2311 | 33.4 | 107.005 | 0.5580 | 38.6 |
| Generator 1 left 2 AdaIN | 0.008 | 0.1399 | 0.0 | 0.012 | 0.2805 | 0.0 |
| Generator 1 left 2 conv | 38.342 | 0.2032 | 38.0 | 107.005 | 0.4948 | 43.5 |
| Generator 1 left 3 AdaIN | 0.008 | 0.1659 | 0.0 | 0.012 | 0.2864 | 0.0 |
| Generator 1 left 3 conv | 38.342 | 0.1995 | 38.7 | 107.005 | 0.5099 | 42.2 |
| Generator 1 left 4 AdaIN | 0.008 | 0.1601 | 0.0 | 0.012 | 0.3110 | 0.0 |
| Generator 1 left 4 conv | 38.342 | 0.2024 | 38.1 | 107.005 | 0.4907 | 43.9 |
| Generator 1 left 5 AdaIN | 0.008 | 0.1624 | 0.0 | 0.012 | 0.3064 | 0.0 |
| Generator 1 left 5 conv | 38.342 | 0.2133 | 36.2 | 107.005 | 0.5267 | 40.9 |
| Generator 1 right 0 AdaIN | 0.008 | 0.2012 | 0.0 | 0.012 | 0.3840 | 0.0 |
| Generator 1 right 0 conv | 38.342 | 0.2179 | 35.4 | 107.005 | 0.4831 | 44.6 |
| Generator 1 right 1 AdaIN | 0.008 | 0.1563 | 0.0 | 0.012 | 0.2731 | 0.0 |
| Generator 1 right 1 conv | 38.342 | 0.2091 | 36.9 | 107.005 | 0.4981 | 43.2 |
| Generator 1 right 2 AdaIN | 0.008 | 0.1818 | 0.0 | 0.012 | 0.2732 | 0.0 |
| Generator 1 right 2 conv | 38.342 | 0.2089 | 36.9 | 107.005 | 0.4799 | 44.9 |
| Generator 1 right 3 AdaIN | 0.008 | 0.1852 | 0.0 | 0.012 | 0.2692 | 0.0 |
| Generator 1 right 3 conv | 38.342 | 0.2004 | 38.5 | 107.005 | 0.5102 | 42.2 |
| Generator 1 right 4 AdaIN | 0.008 | 0.1478 | 0.0 | 0.012 | 0.2692 | 0.0 |
| Generator 1 right 4 conv | 38.342 | 0.1941 | 39.7 | 107.005 | 0.4904 | 43.9 |
| Generator 1 right 5 AdaIN | 0.008 | 0.1780 | 0.0 | 0.012 | 0.2844 | 0.0 |
| Generator 1 right 5 conv | 38.342 | 0.2237 | 34.5 | 107.005 | 0.5112 | 42.1 |
| Post convolution | 61.506 | 0.6304 | 19.6 | 114.436 | 1.0985 | 21.0 |
| iSTFT | 5.491 | 1.2448 | 0.9 | 6.811 | 1.3505 | 1.0 |

## 8-bit filters

`--fast-voice` in `bie speak` and `bie serve --tts` packs large filters in parallel, one byte per weight and one scale per output.
The loader frees each float filter in turn. Generator windows share bytes and a scale across a fixed block and its halo, independent
of thread count. Other inputs use a scale per row. Pitch, recurrent gates, noise projections and the last spectrum stay in floats.
Durations can shift by a few hundredths of a second. Without the switch the samples are unchanged.

Zen 5 EPYC, 8 vCPUs, 32 MiB L3, Blood 0.0.23, Clang 18, native full LTO, 29 December 2026.
Full sentence over HTTP in ms, median [middle half] of 12 alternating rounds. Previous is `hunt-ok-fast` with the switch.
KittenML is the faster of F32 and INT8 in `multimodal.cpp` v0.1.5. Its clips include 0.29 to 0.61 extra seconds, mostly silence.

| | Exact | Previous | Fast | KittenML |
|---|---:|---:|---:|---:|
| Nano, 1 thread | 254 [247, 258] | 92 [91, 94] | 82 [80, 84] | 159 [156, 166] |
| Nano, 8 threads | 50 [50, 54] | 26 [26, 28] | 25 [25, 26] | 48 [46, 51] |
| Pico, 1 thread | 103 [98, 105] | 51 [51, 53] | 47 [45, 48] | 85 [85, 87] |
| Pico, 8 threads | 27 [25, 28] | 18 [17, 18] | 17 [16, 18] | 36 [34, 38] |

`python3 bench/against_tts.py --root race --mm-src mmsrc --bie ./bie --threads 1,8 --texts sentence --rest-ms 40 --rounds 12 fast-nano bie-nano mm32-nano mm8-nano`
repeats Nano. Launch to WAV with eight threads (`--cold --rounds 16`, exact / previous / fast) took 81 / 74 / 57 ms for Nano and 45 / 45 / 37 ms for Pico.
In 64 probes, conversion and synthesis never exceeded the float load's peak RSS.

Wrong words per 3,552, exact → fast. Each of four voices per model spoke 100 English sentences.

| | Qwen3-ASR 0.6B | Phonon-2.5 |
|---|---:|---:|
| Nano | 6 → 6 | 8 → 13 |
| Pico | 11 → 11 | 17 → 17 |

Qwen3-ASR got one announcement right in all six languages on both models. No blind listening test.

## Loudness of the voices

`bie speak` and `bie serve --tts` multiply each voice by a fixed number from `level.blood`. With `--own-loudness` they don't, and the samples are the network's own.

Measured on 28 December 2026 with all 53 voices that `bie` can use (24 in Pico, 29 in Nano), on the network's own samples, before anything is
cut off at full scale. Loudness is that of ITU-R BS.1770, and `ffmpeg`'s `ebur128` gave the same to 0.1 dB on two files. True peaks are at
eight times the sample rate.

- **The network goes over full scale, not the conversion to 16 bits.** The true peak of its float samples reaches +3.9 dB, and `append_wave` cuts them off at 1.
  The authors' package (`kittenml` 0.9.9) does the same.
- **Voices differ by up to 13 dB**, from Alessandro (-13.7 LUFS) to Amelie (-26.4). One voice differs little between sentences: the standard
  deviation is 0.3 to 1.4 dB.
- **English hardly clips, and eight other voices do so in most sentences:** Pablo, Mateo, Baptiste, Alessandro, Giorgio, Anna, Paul and Caio, in both models where
  they exist. In Spanish, French, Italian, German and Portuguese 210 of 624 sentences go over, in English 29 of 882 texts.
- **Longer pieces are louder.** Otis of Pico goes over in 11 of 12 long texts if the network gets up to 510 phonemes at once, as in the authors' package, and is about
  1.7 dB louder. `bie.say` cuts texts at about a sentence, and he doesn't go over in any of the 12.

A gain aims at -21 LUFS, but leaves the highest sample that we measured at -0.5 dB or below. That holds back Theo, Mia, Lukas and Larissa
of Pico and a few others, which stay up to 3 dB quieter than the rest. The gains come from 48 sentences for each English voice and 20 for each other one. On other texts (63 for
English, 12 of them long, and 16 for the rest):

| | With `--own-loudness` | As `bie` speaks |
|---|---|---|
| Median loudness of a voice, all 53 | -26.4 to -13.7 LUFS | -24.1 to -20.5 LUFS |
| The same, the 14 English voices | -24.1 to -13.9 LUFS | -21.1 to -20.5 LUFS |
| Texts with a sample over full scale | 239 of 1,506 | 2 of 1,506 |
| Samples over full scale | 8,933 | 14 |

### Why no limiter

What is still over is cut off as before. We compared that with a soft curve above 0.8 and with a limiter that turns the sound down for 5 ms around a peak. The latter
costs no delay, since a piece is made as a whole. At -21 LUFS without the ceiling of -0.5 dB, 15 of about 2,800 pieces went over, and the limiter
left 13 to 26 dB less error above 4 kHz in them than cutting off. With the ceiling there is almost nothing left for it to do. At -19 LUFS 116
pieces went over, so a louder goal would need it.

### A new voice

Its sound stays as it is until it has a line in `level.blood`. Take 20 sentences or more, short and long, with questions and numbers. Let `append_wave` pass samples over 1, and measure the gated loudness `L` of all pieces
together and the highest sample `P` in dB. The gain is the smaller of `-21 - L` and `-0.5 - P`. The key is the CRC-32 of the voice's `.npy`, which `unzip -v` prints.
