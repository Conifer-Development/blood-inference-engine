# SpeedASR-v1-65M encoder

Measured on 2026-12-28 with Blood 0.0.23 on eight AMD EPYC Zen 4 vCPUs.
The times cover encoding precomputed feature matrices through the joiner's
encoder projection. They exclude model loading, file I/O, the filterbank,
decoding, text formatting, and the server.

## Integration

Load one `Encoder` with `Encoder.load`. The model owns the packed weights.
After loading the front end too, the caller can advise `.DontNeed` on the
map. Keep lending the same immutable map to both sides.

- For a single part call `encode` with the full Tasks width and reuse the
  workspace. For an accuracy oracle use `Encoder.load_float` instead.
- For throughput fill each `Lane.new().features` with independent contiguous
  rows and call `e.encode_many(weights, mut lanes.view_of_mut())?`. The pool
  width is divided among the lanes. Each lane retains its workspace and
  gets `rows.len()/512` output steps. Discard the wave on failure.
- On eight cores, eight lanes gave the highest throughput for equal-length
  parts. Four lanes returned the wave sooner. Unequal lengths can increase
  the wait for the last lane. The mixed-length test checks independence.

Symmetric signed INT8 uses one absolute maximum per output channel and
one per activation row, with round-to-nearest-even. All transformer
projections, the third stem convolution, both ConvNeXt pointwise filters
and the embedding output are quantized. The first two filters, depthwise
filters, relative positions, attention products, normalizations and joiner
projection stay in F32. A shared attention matrix is produced eight query
rows at a time and reused in three branches. Its scratch also holds the
largest embedding activation before the first layer runs.

## Reproduction

From the checkout on Boat, with the external oracle directory in `LAB` and
the path to a new benchmark binary in `ZIP`, run

```sh
BLOOD_CPU=native blood build bie.zipasr.main --release -o "$ZIP"
BIE_ZIP_DIR="$LAB" blood test src/zipasr --release --timeout 120
cd "$LAB"
"$ZIP" speed/model_config.json speedasr.safetensors 8 9 earn.bin
"$ZIP" speed/model_config.json speedasr.safetensors 8x4 9 earn.bin
"$ZIP" speed/model_config.json speedasr.safetensors 8x8 9 earn.bin
"$ZIP" speed/model_config.json speedasr.safetensors f8 1 feature.bin
```

Each input is a headerless little-endian F32 matrix with 80 columns.
`earn.bin` contains the Kaldi features from the first 240,000 mono samples
of the timed Earnings recording. `feature.bin` contains the five-second
LibriSpeech fixture from `encogold.npz`. The release tests use the arrays
from this file and `stages.npz` exported as contiguous F32 under
`KEY.bin`. No model, recording or external script is in the repository.

The command writes `INPUT.rows` and prints iteration, wall nanoseconds,
steps per lane and caller allocations. The number before `x` is total
threads, the number after it is copies of the part in one wave. Prefix
threads with `f` to run F32. For alternating timings use `step` in place of
the iteration count and send a single byte per run.

## Seven alternating rounds

The external lab command was
`OPENBLAS_NUM_THREADS=1 N=7 env/bin/python zmatch.py ort:1 native:1 ort:4 native:4 native:8`,
then the same with `FEAT=feature.bin`. The harness used two warmups per
setting and reversed execution order every round. Each ORT lane had its
own CPU session running `speed/enc8.onnx`, one inter-op thread and its
share of eight intra-op threads. Blood shared one model per process.
The table shows median wave milliseconds and full ranges, then aggregate
audio seconds per wall second.

| Lanes × threads | 15 s wave ms | 15 s rate | 5 s wave ms | 5 s rate |
|---|---:|---:|---:|---:|
| ORT 1 × 8 | 117.61 [107.51, 129.43] | 127.54 | 44.68 [39.18, 50.03] | 111.92 |
| Blood 1 × 8 | 40.33 [38.03, 45.85] | 371.89 | 19.85 [18.80, 20.46] | 251.91 |
| ORT 4 × 2 | 272.91 [253.54, 294.83] | 219.85 | 73.97 [70.58, 82.18] | 270.38 |
| Blood 4 × 2 | 111.29 [106.31, 117.31] | 539.14 | 37.23 [34.39, 39.72] | 537.20 |
| Blood 8 × 1 | 174.92 [166.08, 180.22] | 686.04 | 57.57 [49.88, 64.96] | 694.86 |

The 15 s latency target held in six of seven rounds. With eight 20 s
parts, `/usr/bin/time -f '%M' "$ZIP" speed/model_config.json speedasr.safetensors 8x8 3 cf2000.bin`
reported 336,480 KiB peak RSS and the two warm calls reported zero caller
allocations. This includes loading and advising the mapped weights away.

`OPENBLAS_NUM_THREADS=1 env/bin/python peak.py` measured 1,999.8 GMAC/s
for a 1024³ INT8 product and 1,234.8 GMAC/s at 94 × 512 × 1536.
At approximately one GMAC per audio second from `env/bin/python macs.py`,
the eight-lane rate corresponds to roughly 34% of that square dense peak.
These are empirical comparisons. The encoder also runs float operations
and incurs synchronization and memory costs.

## One short clip on several threads

With three threads or more and at most 64 rows, a block of a wide stack is split by output channel (`stripe.blood`). Every worker then reads its own weights
once for all rows. Requests to `bie serve` over HTTP, 8 vCPUs of a Zen 5 EPYC, 30 pairs before and after in turns (20 with AVX2). The numbers are medians in ms and of the
ratio in a pair. All texts were the same.

| | 2.5 s | 5 s | 15 s | 120 s |
|---|---:|---:|---:|---:|
| Native, 8 threads | 38.3 → 28.6, 0.73 | 38.1 → 32.7, 0.92 | 1.02 | 0.98 |
| Native, 4 threads | 47.2 → 39.1, 0.81 | 46.8 → 41.5, 0.90 | 1.04 | 0.99 |
| Native, 1 thread | 0.99 | 0.97 | 0.98 | 0.96 |
| AVX2, 8 threads | 31.1 → 19.9, 0.66 | 37.0 → 31.3, 0.86 | 85.6 → 74.7, 0.92 | |
| AVX2, 4 threads | 34.4 → 28.3, 0.78 | 47.7 → 41.7, 0.90 | 122.0 → 104.9, 0.89 | |

A 5 s clip beside one of 120 s took 0.95 of the time, and four of 30 s at once 1.01. Peak memory stayed at 373 to 374 MiB.

## Correctness

- `env/bin/python zf32.py` compared F32 dumps to ONNX at 100, 101, 102,
  103, 499, 500, 501, 1500, 1999 and 2000 frames. The largest absolute
  difference was 0.00002528. The release test also compares embedding,
  first-layer attention, first-layer output and all six stacks.
- `bash zbits.sh` compared SHA-256 of raw rows for builds with
  `BLOOD_CPU=generic`, `x86-64-v3` and `native`. All three matched on the
  5, 15 and 20 s fixtures and the 101-frame case. The latter also matched
  with 1, 2, 8 threads and 4 or 8 lanes per eight threads.
- The external lab used `env/bin/python werzip.py prep`, then
  `"$ZIP" speed/model_config.json speedasr.safetensors 8 1 zdata/*.f`,
  `env/bin/python werzip.py final > final.jsonl` and
  `env/bin/python score.py wer4 final`. Oracle features and the ONNX
  decoder and joiner isolate the effect of the Blood encoder. Across
  437 clips (449 parts), both paths scored 774 errors in 7,199 words
  (10.75%). Blood had 57, 141 and 576 errors on clean, VoxPopuli and AMI,
  compared with 59, 144 and 571 for ORT. The paired bootstrap interval
  for the pooled change was −0.22 to +0.26 percentage points. Individual
  transcripts can differ.
