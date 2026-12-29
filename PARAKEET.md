# Multilingual transcription in bie

Choose the original weights or the smaller download. [Phonon-2.5, revision 2af4bb8](https://huggingface.co/FermionResearch/Phonon-2.5/tree/2af4bb8ccceb66a8ce06c4081bb968f1802c1e58)
retains the FastConformer and duration transducer of
[NVIDIA Parakeet TDT 0.6B v3, revision 541d1f9](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/tree/541d1f99c6b0c3cd0b11a95167540bb8edefd82b).
Both cards list Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian,
Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian,
Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish,
Swedish and Ukrainian. Recognition is automatic. The model emits case and punctuation.

## Distribution

Both sets of weights are [CC BY 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode.en).
Sections 2 and 3 permit commercial use, copying, modification and redistribution.
Credit NVIDIA Corporation for Parakeet, and for Phonon also credit Fermion
Research (© 2026) for multilingual retraining and compression. Preserve
[the release notice](https://huggingface.co/FermionResearch/Phonon-2.5/blob/2af4bb8ccceb66a8ce06c4081bb968f1802c1e58/NOTICE),
source links, license and disclaimers. Mark any further changes, including
conversion. Impose no downstream restrictions or technological barriers and
imply no endorsement. This covers the weights only. No weights ship here.

## Choice and cost

For the original model, use NVIDIA's F32 safetensors file. The tensor
names match the layers of the [published configuration](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/blob/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/config.json).
`bie.safe` reads the header, and the weights are read piece by piece. No conversion step or NeMo installation is needed.

Both releases use the same feature extraction, FastConformer, relative positions, duration decoder and queue.
The original encoder packs one signed byte per weight, with a scale per output channel.
It maps each input row's range (including zero) to 256 codes. Each output subtracts
the input zero point times the sum of that weight row. This keeps a row of silence exact
and gives SiLU's mainly positive outputs more precision. The small decoder uses symmetric
8-bit products. Biases, normalization and depthwise filters stay in F32.

With AVX-512 VNNI and more than one thread, each worker takes some output channels of the original
encoder's matrices for the whole recording, so a panel of weights is read once for all rows. Otherwise,
and always for Phonon's smaller matrices, workers split the recording by time. The bits are the same.

Phonon's 264 five-value matrices each have two learned magnitudes per output.
`bie` packs them into four-bit codes, looks them up inside the same dot product
and keeps Phonon's symmetric activation scales.

Both have the same dense arithmetic. For a 15 s part with T=188 rows and
D=1024, the 24 blocks cost 24 × (T × (23D² + 9D) + 3T²D) products
with precomputed relative keys. Add about 0.128 GMAC/s for subsampling
and 0.076 GMAC/s for five labels and seven join evaluations per second.
This estimates 7.63 GMAC per second of audio, or 8.26 if projecting
2T−1 positions each time. At 120× the cached case needs about 916 GMAC/s,
before nonlinearities, normalization, packing and memory traffic.

The 24 blocks alone stream at least 24 × 23 × 1024² = 578,813,952 weight
bytes per part for the original encoder. That is 116 MB per second of sound
at 5 s and 39 MB at 15 s, even if every thread and time tile shares the reads.
Actual traffic depends on cache reuse.

## Input files

### NVIDIA Parakeet TDT 0.6B v3

Use a separate directory for each release. If both are present, `model.fermion` takes priority.

```sh
mkdir -p Parakeet
url=https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/541d1f99c6b0c3cd0b11a95167540bb8edefd82b
for file in model.safetensors config.json tokenizer.json; do
  curl -fL "$url/$file" -o "Parakeet/$file" || break
done
bie inspect Parakeet
bie transcribe Parakeet recording.wav
bie serve --asr Parakeet
```

`bie` checks the three files by size and SHA-256. It reads the two JSON files into memory and streams the 2,508,311,120-byte
checkpoint (`3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11`)
in 28 contiguous SHA-256-pinned pieces (header, decoder, 24 encoder layers,
stem/projector, and joint in `src/parakeet/original.blood`) via `pread`, so only
about 0.5 MB of it per thread is in memory at a time. Every piece must pass before any model is
returned. The 8,192 labels come from `model.vocab` in `tokenizer.json`, in ID order.
The packed matrices live only in memory. The files stay unchanged.

### Phonon-2.5

Use the archive's config.json (with the 8192 labels) and model.fermion,
not the small metadata file beside the archive. In a fresh directory (`tar` needs `zstd` for this),

```sh
url=https://huggingface.co/FermionResearch/Phonon-2.5/resolve/2af4bb8ccceb66a8ce06c4081bb968f1802c1e58
curl -fLO "$url/phonon-2.5.bps.tar.zst"
echo '1faa04053a472cabab3bc31d07f30c23f22906f71044ca10eb1f0de36d1f19a9  phonon-2.5.bps.tar.zst' | sha256sum -c - &&
tar xf phonon-2.5.bps.tar.zst config.json model.fermion
```

The other 156,181,652 byte download is FSQ. The verified tar.zst is
162,587,031 bytes. Both identify the same 177,593,644 byte container
(SHA-256 17cb62d08e751a41819eb779db089aa7ac4eb2bab433ba5c2991d8cbd3cfefb9).
The eight-byte little-endian header length precedes JSON indexing 723 consecutive
records. Sign trits come five per byte, then one magnitude bit per nonzero,
then two FP16 vectors. Dense int6 tables use four offset-binary values per
three bytes followed by an FP16 scale per row. Other records store FP16.

To stream and verify in parallel without mapping the whole file, the loader
partitions `[0..177593644)` into 27 contiguous SHA-256-pinned pieces in
`src/parakeet/container.blood`: the header (`0`), each of the 24 encoder layers'
eleven five-value matrices (`1..24`), the stem/norms/projector (`25`), and the
decoder/joint (`26`). Every piece is checked before any model is returned; to
recompute `PIECE_HASHES`, hash each `[PIECE_OFFSETS[i]..PIECE_OFFSETS[i+1])`
slice of `model.fermion` with SHA-256:

```sh
python3 -c 'import hashlib,re,sys; s=open("src/parakeet/container.blood").read(); o=[int(x) for x in re.findall(r"\d+",s.split("PIECE_OFFSETS")[1].split("=")[1].split("]")[0])]; d=open(sys.argv[1],"rb").read(); print("\n".join(hashlib.sha256(d[a:b]).hexdigest() for a,b in zip(o,o[1:])))' "$model/model.fermion"
```

## Developer benchmark

Build with Blood 0.0.23 from the project root, with the extracted files in
`$model`. One invocation reads local WAVs and writes one JSON string per WAV
in order. The last numeric argument counts repetitions. For example,

```sh
BLOOD_CPU=native blood build --release bie.parakeet.main -o parakeet
./parakeet Parakeet/config.json Parakeet/model.safetensors 8x8 1 recording.wav
./parakeet "$model/config.json" "$model/model.fermion" 8x8 1 recording.wav
```

`8x8` means eight workers shared by up to eight independent parts. Use
`8x1` for one short clip. Both numbers may be one. The command reads at most
eight WAVs at a time, each up to 64 MB and together up to 2,000 seconds.
It uses bie.audio for downmixing and resampling. Inputs up to 25.6 s stay
intact. Longer inputs are balanced around 16 s per part, cutting at the
quietest 400 ms window within a second of each split. Each part starts a
fresh predictor. A cut through speech can lose words. The command skips
parts whose peak is at or below 0.0005.

The timing line on stderr covers 16 kHz PCM through joined text, including
the split, silence check, features, encoder and decoder. It excludes model
load, WAV parsing, resampling and stdout. `first_ns` is when the first
nonempty decoded part is assembled. The command prints completed strings
after the batch. Use `step` in place of the repetition count for timing only,
sending one byte on stdin and reading one timing line before sending the
next. EOF exits. `products 63` in place of the count and paths times just
the block projections on 63 synthetic rows, including input quantization and
output writes. This omits even attention score products.

## Listener interface

Use `bie.parakeet.original(config, fd, tokenizer)` for NVIDIA or
`bie.parakeet.load(config, fd)` for Phonon. Both return a `(Front, Encoder)`
under Tasks and Fs, streaming weights via `pread` through SHA-256-verified
pieces so the checkpoint file may be closed as soon as load returns. Share
both objects across clients. Allocate mutable state per active part.

1. Call `Front.features` with 1–409600 mono F32 samples at 16 kHz and
   `Scratch.new()`. It produces rows of 128 normalized filter energies
   every 10 ms, padding to a minimum of one second.
2. Call `Encoder.encode` with a reusable `Workspace.new()`, or fill each
   `Lane.new().features` and call `Encoder.encode_many`. The latter divides
   the task width between lanes. Each result has ceil(frames/8) rows of
   640 floats. Ignore the whole wave on failure.
3. Pass the rows to `Front.decode` with the scratch, an ID vector and a
   frame vector. Frame indices are in 80 ms units and can repeat.
   `Front.text` joins the SentencePiece labels. Neither transcription
   path requires a language hint.

For the optional full-model test, put the first 80,000 samples of LibriSpeech
test-clean 5142-33396-0001 in `Parakeet/short.wav` and `$model/short.wav` as 16 kHz mono PCM16.
Each variable enables the test for its release.

```sh
BIE_PARAKEET_DIR=Parakeet BIE_PHONON_DIR="$model" BLOOD_CPU=native blood test src/parakeet --release --timeout 120
```

## Original Parakeet accuracy and speed

These are development comparisons. We used the same subsets to choose the
activation scale and to measure word errors. They cover 250 LibriSpeech
test-clean clips and the French and German VoxPopuli samples described
below. Count edits per recording, sum them and divide by reference words.
The English scorer also expands contractions and numbers and normalizes
possessives and spelling variants. We used the same scorer for every model.

| Language | Words | Phonon in bie | NVIDIA F32 | NVIDIA in bie | sherpa-onnx | onnx-asr | parakeet.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 4,529 | 1.83% | 1.48% | 1.48% | 1.37% | 1.59% | 1.55% |
| French | 983 | 9.05% | 7.02% | 7.12% | 7.22% | 7.02% | 6.82% |
| German | 738 | 12.33% | 11.25% | 11.65% | 11.25% | 12.06% | 11.38% |

Compared with the lowest error rate among the three 8-bit rivals in each
language, the differences in percentage points were +0.11 (−0.12 to +0.37),
+0.31 (0.00 to +0.77) and +0.41 (−0.53 to +1.40), respectively.
The intervals are paired 95% bootstrap percentiles, resampling clips 10,000
times with seed 8214. These small samples cannot establish equivalence.

The F32 reference used Transformers 5.27.1, `ParakeetForTDT.generate` and
the published processor. On the five-second fixture, a temporary F32
encoder in Blood matched every block to within 0.000004 relative L2 error.
For the 640-channel projection, cosine similarity went from 0.9822 with
symmetric 8-bit inputs to 0.9985 with a zero point per row. Symmetric
inputs cost eight more English edits and four more French edits.

We ran the native release on an eight-vCPU AMD EPYC with 32 MiB L3.
The race driver uses `bie-phonon` as the name for both folders. Point
`--phonon-dir` to the NVIDIA files. Use each of 1 and 8 for `--threads`
and each of `warm` and `batch` for `--mode`.

```sh
BLOOD_CPU=native blood build --release --lto full -o bie
python3 bench/against_asr.py --mode warm --rounds 4 --threads 8 --bie ./bie \
  --phonon-dir Parakeet --python env/bin/python \
  --engines bie-phonon,sherpa-parakeet,onnx-asr-parakeet,parakeet-cpp-v3 \
  --clips clips/short.wav,clips/med15.wav,clips/long120.wav --batch-dir clips/batch8
```

For accuracy, use `--mode wer --threads 8 --lang en --manifest wer_en/manifest.json`,
then the corresponding `fr` and `de` manifests. The lab driver timed WAV to
text on localhost, excluding startup. It used
the same Parakeet TDT 0.6B v3 network in sherpa-onnx 2.0.4 (int8),
onnx-asr 0.13.0 (istupakov int8), both with ONNX Runtime 1.32.0, and
mudler/parakeet.cpp (Q8_0). The ONNX workers timed inference in process
and took batches directly. Both servers took concurrent HTTP requests.
Each engine got the whole long WAV. `bie` splits it near quiet points,
so the long-file comparison includes a difference in context.

Median wall time in milliseconds after one warmup per case, in alternating
order: 20 rounds for 5 and 15 s, and for the others 6 rounds with eight
threads and 4 with one. The last row for each thread count times all eight
15 s recordings together. We selected the rival with the lowest median
for each workload. Speedup is the median of that rival's time divided by
bie time within each round. Parentheses give paired
95% bootstrap intervals over those rounds. The rows with 4 and 6 rounds
rest on few measurements, and the host is shared.

| Threads | Audio | bie | sherpa-onnx | onnx-asr | parakeet.cpp | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 s | 146 | 354 | 275 | 863 | 1.82× (1.76–1.91) |
| 1 | 15 s | 427 | 921 | 680 | 2,230 | 1.57× (1.50–1.69) |
| 1 | 120 s | 3,190 | 13,085 | 10,406 | 26,071 | 3.07× (2.75–3.64) |
| 1 | 8 × 15 s | 3,309 | 8,649 | 5,927 | 19,826 | 1.85× (1.60–2.28) |
| 8 | 5 s | 89 | 192 | 196 | 371 | 2.13× (1.92–2.65) |
| 8 | 15 s | 148 | 385 | 357 | 866 | 2.30× (2.10–2.68) |
| 8 | 120 s | 620 | 5,127 | 4,690 | 8,404 | 7.83× (6.87–9.63) |
| 8 | 8 × 15 s | 730 | 2,809 | 2,042 | 2,911 | 2.87× (2.51–3.94) |

With `bie serve --asr Parakeet --threads 8` (streaming 28-piece loader, 10 warm
rounds on eight Zen 5 vCPUs), server startup is ready in 339.5 ms (284.7–352.5 ms)
with 618.5 MiB peak and resident memory (644.3 MiB after the 5 s clip), down from
1,546.4 ms and 3,004.6 MiB peak when the 2.51 GB checkpoint was mapped whole.
Read `VmHWM` and `VmRSS` from `/proc/PID/status` after each reply.

## Phonon accuracy and repeatability

On eight Zen 4 AMD EPYC vCPUs, using the native build and `8x8 1` above,
the 437 English clips in the ASR lab yielded 795 word edits out of 7,199
(11.04%). Fermion Research 0.3.44 serving the same model with eight threads
yielded 798 (11.08%). The paired 95% interval from `score.py` for the
difference was −0.28 to +0.22 percentage points. This is compatible with
equal accuracy. The scores include unaltered reference texts and the
lab's English normalization.

| English set | Clips | Words | Fermion | bie |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean | 116 | 2,452 | 38 | 36 |
| VoxPopuli | 87 | 2,157 | 139 | 140 |
| AMI SDM | 234 | 2,590 | 621 | 619 |

For public [VoxPopuli test data](https://huggingface.co/datasets/facebook/voxpopuli/tree/42f01879c780b4a2e90ec0b4f616c2ece526e4f1)
use the first test parquet per language. Keep audio IDs with 1–20 s of
audio and nonempty normalized text in file order. Shuffle each list with a
fresh Python Random(8214) and take its first 40. Convert to mono PCM16 at
16 kHz. Run the same command and compare to bie v0.3.0 Qwen3-ASR-0.6B
Q8_0 with its Q8_0 projector, eight threads, four slots, temperature zero,
without language hints. Count Levenshtein edits per clip after Unicode NFC,
case folding and splitting into runs of alphanumeric characters.

| Language | Clips | Words | Qwen | Phonon in bie |
| --- | ---: | ---: | ---: | ---: |
| German | 40 | 738 | 122 | 91 |
| French | 40 | 983 | 121 | 89 |
| Spanish | 40 | 1,128 | 107 | 80 |

With `BLOOD_CPU=generic`, `x86-64-v3` and `native`, the JSON output was
byte-identical for short, L0, V44, A16, de1, fr2, es1 and A5 in that order
(zero-based indices). All ran at 8x8, with additional native runs at 1x1,
8x1 and 3x2. Across all 557 scored clips, native 7x3 and 8x8 also
returned byte-identical transcripts.
The optional model test checks the bits of every encoder
output for mixed lengths, scratch reuse and one, two and eight workers.

## Phonon measurements

The timing fixtures were the five-second test above, seconds 30–150 of
Earnings-22 file 4468679 and seconds 30–60 of files 4468679, 4468919,
4469528 and 4470290 together. Downmix to mono, resample to 16 kHz and
save as PCM16. These are the ASR lab's short, long0 and multi0–3 WAVs.
The measurements below used the same eight EPYC vCPUs with 96 MiB L3 and
the pinned Phonon model. Use the preceding build and these arguments,
substituting the fixture paths.

```sh
./parakeet "$model/config.json" "$model/model.fermion" 8x1 step short.wav
./parakeet "$model/config.json" "$model/model.fermion" 8x8 step long0.wav
./parakeet "$model/config.json" "$model/model.fermion" 8x8 step multi{0,1,2,3}.wav
./parakeet "$model/config.json" "$model/model.fermion" 8x1 products 63
./parakeet "$model/config.json" "$model/model.fermion" 8x8 products 188
```

### Why four bits

At 3b2e80d the same integer levels were also tested in a temporary
plain int8 pack. It stored each signed value directly in the existing
int6 product layout after expansion, with the same scales, offsets and
activation bytes. The compressed version stores a nibble per weight,
pairing two panels of 16 channels in each load. Four adjacent channels
share a lookup table with zero, the three signed outer pairs and one
signed inner pair per channel. Each row chooses the integer ratio and
scale jointly. This preserves distinct learned magnitudes while allowing
byte shuffles to feed the unsigned-by-signed dot product.

After one warmup per build, reverse order each round. Values are medians
with observed ranges. The int8 pack peaked at 829.4 MiB versus 557.4 MiB
for the lookup pack, from process VmHWM including startup.

| Input | Rounds | Plain int8 | Four-bit lookup |
| --- | ---: | ---: | ---: |
| 5 s, ms | 7 | 78.42 (65.67–96.85) | 59.61 (50.64–65.24) |
| 120 s, × real time | 5 | 131.44 (123.12–146.42) | 146.55 (112.80–160.70) |
| 4 × 30 s, × real time | 5 | 137.27 (126.70–149.18) | 156.53 (148.52–170.25) |

### Resident model comparison

Start the v0.3.0 application with the Qwen pair described above.

```sh
./bie-base serve --asr "$q/Qwen3-ASR-0.6B-Q8_0.gguf" \
  --mmproj "$q/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf" --threads 8 --slots 4
```

The lab driver submits WAVs to the local transcription endpoint with
English selected, streaming enabled and temperature zero. The four-file
case uses four simultaneous requests. The Phonon command receives those
same recordings as independent inputs in one batch. Each process stays
resident, doing one warmup then alternating order each round. The
boundaries differ. Qwen times include localhost HTTP and WAV processing
and count the first nonempty streaming delta. Phonon measures in-process
PCM through text and counts the first completed part. These are developer
measurements of the developer program. For `bie transcribe` and `bie serve`
see [docs/benchmarks.md](docs/benchmarks.md#phonon).

| Input | Measured rounds | Qwen median (range) | Phonon median (range) |
| --- | ---: | ---: | ---: |
| 120 s, × real time | 3 | 12.82 (11.87–13.52) | 122.22 (114.81–155.69) |
| 4 × 30 s, × real time | 3 | 12.79 (11.86–13.40) | 155.83 (151.11–160.99) |
| 5 s first text, ms | 9 | 256.81 (209.10–368.45) | 103.69 (60.47–144.27) |
| 5 s first text, repeat, ms | 9 | 180.46 (147.79–235.75) | 67.72 (56.22–141.53) |

In those earlier runs Phonon peaked at 558.59 MiB VmHWM with 0.83–0.94 s model
load. With the streaming 27-piece loader and LUT+SIMD unpacker (10 warm rounds on
eight Zen 5 vCPUs, 5 s clip), `bie serve --asr --threads 8` is ready in 103.1 ms
(90.5–120.7 ms) at 352.5 MiB VmHWM (377.2 MiB after the first clip), and one-shot
`bie transcribe` takes 200.1 ms (194.7–219.1 ms) at 375.2 MiB VmHWM on 8 threads
or 651.5 ms (611.6–744.6 ms) at 359.1 MiB VmHWM on 1 thread.

For 63 rows the 24 blocks need 36.47 billion dense MACs. The projection
probe alone took 47.14 ms (38.86–87.37) in five warm rounds and 62.98 ms
(45.61–87.97) in a repeat. Eight independent 188-row probes took 623.42 ms
(560.10–702.66) and 609.41 ms (556.83–864.59). These are estimates of
what the present kernels leave for the rest of the model on a shared host.
They are not hardware limits. Splitting the short projection by output
channel added packing work and failed to improve on the eight-row split.

### Standalone command

Running the Phonon command by itself at 97b68c6, replace `step` with
`11` for the short fixture and `6` for each long workload. Drop the first
timing each time. The median of ten warm first-text measurements was
56.90 ms (52.06–65.89). The two longer medians were 139.88×
(130.37–153.50) and 145.86× (101.79–151.52) across five rounds each.
A separate standalone `step` series of 17 warm short clips gave 58.83 ms
(50.30–65.54), with median stage times of 1.57 ms for features, 51.26 ms
for the encoder and 5.96 ms for the decoder.
