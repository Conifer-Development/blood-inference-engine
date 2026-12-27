# qwen2.5-0.5b-instruct-q8_0.gguf, 2026-12-26

- Machine: AMD EPYC, 8 virtual CPUs, 15.6 GB, Linux 7.0.0-44-generic
- SIMD: avx2, fma, f16c, avx_vnni, avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16
- Engine threads: 7, on their own CPUs. The client has CPUs to itself.
- Context per request: 2048. Temperature: 0.0. Slots: one per client.
- bie: bie, binary sha256 `5ec41fbc1dbec056`
- llama.cpp: version: 1.2.0-dev (build 1, commit 7b923e6); built with GNU 13.3.0 for Linux x86_64, binary sha256 `c620f90d97b2be57`, extra arguments `--kv-unified -b 512`
- bie source: commit 04793da, blood 0.0.23 (#304e45c1, store vintage #ce5d0f30)
- bie build: `BLOOD_CPU=native blood build --release --lto full`, Ubuntu clang version 18.1.3 (1ubuntu1)
- llama.cpp build: v1.2.0, `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF`, cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- 1 client: 6 requests, 1782 prompt tokens (60 to 870 each), 352 generated tokens
- 4 clients: 12 requests, 4474 prompt tokens (60 to 980 each), 736 generated tokens
- 16 clients: 32 requests, 10310 prompt tokens (60 to 980 each), 2016 generated tokens
- 32 clients: 48 requests, 15653 prompt tokens (60 to 1156 each), 3072 generated tokens

| Load | Measure | bie | llama.cpp | bie / llama.cpp | For bie |
| --- | --- | --- | --- | --- | --- |
| engine alone | Prefill, tokens/s | 1902.7 (1722.8 to 2289.9) | 1076.8 (824.3 to 1123.3) | 1.77 | win |
| engine alone | Decode, tokens/s | 209.4 (194.2 to 261.1) | 188.5 (174.4 to 195.3) | 1.11 | win |
| 1 client | Generated tokens/s, all clients | 127.4 (112.1 to 151.4) | 91.9 (83.7 to 97.9) | 1.39 | win |
| 1 client | Time to first token, median ms | 116 (100 to 136) | 188 (169 to 225) | 0.62 | win |
| 1 client | Time to first token, p95 ms | 442 (362 to 478) | 731 (660 to 807) | 0.61 | win |
| 1 client | Time between tokens, median ms | 4.9 (4.2 to 6.0) | 6.3 (6.0 to 6.9) | 0.78 | win |
| 1 client | Time between tokens, p95 ms | 5.9 (5.1 to 7.1) | 7.5 (7.1 to 8.2) | 0.79 | win |
| 1 client | Time between tokens, p99 ms | 7 (6 to 7) | 9 (7 to 9) | 0.80 | win |
| 1 client | Peak memory, MB | 657 (657 to 657) | 779 (779 to 779) | 0.84 | win |
| 1 client | Memory without the mapped file, MB | 126 (126 to 126) | 120 (120 to 120) | 1.05 | loss |
| 4 clients | Generated tokens/s, all clients | 140.6 (129.5 to 161.4) | 76.0 (73.9 to 96.4) | 1.85 | win |
| 4 clients | Time to first token, median ms | 183 (165 to 249) | 603 (438 to 632) | 0.30 | win |
| 4 clients | Time to first token, p95 ms | 664 (561 to 689) | 1553 (1102 to 1640) | 0.43 | win |
| 4 clients | Time between tokens, median ms | 15.2 (12.7 to 16.7) | 21.8 (18.9 to 22.5) | 0.70 | win |
| 4 clients | Time between tokens, p95 ms | 34.3 (26.7 to 39.2) | 51.3 (50.5 to 62.8) | 0.67 | win |
| 4 clients | Time between tokens, p99 ms | 279 (236 to 307) | 615 (519 to 683) | 0.45 | win |
| 4 clients | Peak memory, MB | 717 (717 to 717) | 860 (860 to 861) | 0.83 | win |
| 4 clients | Memory without the mapped file, MB | 183 (183 to 183) | 202 (202 to 203) | 0.91 | win |
| 16 clients | Generated tokens/s, all clients | 213.2 (201.9 to 259.1) | 110.2 (97.5 to 122.0) | 1.93 | win |
| 16 clients | Time to first token, median ms | 550 (420 to 618) | 1240 (988 to 1487) | 0.44 | win |
| 16 clients | Time to first token, p95 ms | 2556 (2216 to 3078) | 5835 (4508 to 6928) | 0.44 | win |
| 16 clients | Time between tokens, median ms | 28.5 (23.4 to 29.7) | 38.0 (37.4 to 44.5) | 0.75 | win |
| 16 clients | Time between tokens, p95 ms | 272.4 (237.9 to 305.8) | 624.2 (530.9 to 679.1) | 0.44 | win |
| 16 clients | Time between tokens, p99 ms | 319 (259 to 348) | 786 (692 to 827) | 0.41 | win |
| 16 clients | Peak memory, MB | 855 (848 to 855) | 1186 (1185 to 1188) | 0.72 | win |
| 16 clients | Memory without the mapped file, MB | 315 (309 to 316) | 528 (527 to 529) | 0.60 | win |
| 32 clients | Generated tokens/s, all clients | 257.7 (234.0 to 287.2) | 88.7 (83.2 to 107.5) | 2.91 | win |
| 32 clients | Time to first token, median ms | 1429 (1054 to 1927) | 4033 (3322 to 5066) | 0.35 | win |
| 32 clients | Time to first token, p95 ms | 4749 (3993 to 5694) | 13120 (10946 to 14549) | 0.36 | win |
| 32 clients | Time between tokens, median ms | 42.7 (36.1 to 45.7) | 76.4 (63.2 to 98.0) | 0.56 | win |
| 32 clients | Time between tokens, p95 ms | 283.0 (257.8 to 314.3) | 1094.8 (895.5 to 1220.6) | 0.26 | win |
| 32 clients | Time between tokens, p99 ms | 325 (272 to 344) | 1198 (1000 to 1510) | 0.27 | win |
| 32 clients | Peak memory, MB | 1035 (1032 to 1045) | 1622 (1622 to 1624) | 0.64 | win |
| 32 clients | Memory without the mapped file, MB | 492 (489 to 502) | 964 (963 to 966) | 0.51 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

51 runs, 1 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 0.4, highest 3.2.
Same prompt, temperature 0: the two answers are equal for the first 150 characters (median), and 187 of 490 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 1.000, llama.cpp 1.000.
