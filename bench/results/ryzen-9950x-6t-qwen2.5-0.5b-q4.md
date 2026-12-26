# qwen2.5-0.5b-instruct-q4_0.gguf, 2026-12-26

- Machine: AMD Ryzen 9 9950X 16-Core Processor, 8 virtual CPUs, 15.6 GB, Linux 7.0.0-44-generic
- SIMD: avx2, fma, f16c, avx_vnni, avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16
- Engine threads: 6, on their own CPUs. The client has CPUs to itself.
- Context per request: 2048. Temperature: 0.0. Slots: one per client.
- bie: bie, binary sha256 `e753ca7843327baa`
- llama.cpp: version: 1.2.0-dev (build 1, commit 7b923e6); built with GNU 13.3.0 for Linux x86_64, binary sha256 `e2a4224ddbbe24c0`, extra arguments `--kv-unified -b 512`
- bie source: commit 6a09817, blood 0.0.23 (#304e45c1, store vintage #ce5d0f30)
- bie build: `BLOOD_CPU=native blood build --release --lto full`, Ubuntu clang version 18.1.3 (1ubuntu1)
- llama.cpp build: v1.2.0, `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF`, cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- 1 client: 6 requests, 1782 prompt tokens (60 to 870 each), 352 generated tokens
- 4 clients: 12 requests, 4474 prompt tokens (60 to 980 each), 736 generated tokens
- 16 clients: 32 requests, 10310 prompt tokens (60 to 980 each), 2016 generated tokens
- 32 clients: 48 requests, 15653 prompt tokens (60 to 1156 each), 3072 generated tokens

| Load | Measure | bie | llama.cpp | bie / llama.cpp | For bie |
| --- | --- | --- | --- | --- | --- |
| engine alone | Prefill, tokens/s | 1607.7 (1218.4 to 1877.7) | 1386.8 (1185.8 to 1458.3) | 1.16 | win |
| engine alone | Decode, tokens/s | 69.3 (39.4 to 79.2) | 77.2 (66.1 to 87.5) | 0.90 | unclear |
| 1 client | Generated tokens/s, all clients | 56.8 (47.4 to 76.1) | 53.3 (47.2 to 77.2) | 1.07 | unclear |
| 1 client | Time to first token, median ms | 124 (91 to 147) | 126 (101 to 144) | 0.98 | unclear |
| 1 client | Time to first token, p95 ms | 467 (336 to 560) | 527 (410 to 599) | 0.89 | unclear |
| 1 client | Time between tokens, median ms | 13.9 (10.8 to 17.3) | 15.2 (10.2 to 16.7) | 0.91 | unclear |
| 1 client | Time between tokens, p95 ms | 18.7 (12.1 to 21.0) | 18.6 (11.9 to 22.8) | 1.01 | unclear |
| 1 client | Time between tokens, p99 ms | 20 (13 to 23) | 21 (13 to 25) | 0.94 | unclear |
| 1 client | Peak memory, MB | 487 (487 to 487) | 734 (734 to 734) | 0.66 | win |
| 1 client | Memory without the mapped file, MB | 104 (104 to 104) | 311 (311 to 311) | 0.33 | win |
| 4 clients | Generated tokens/s, all clients | 96.8 (86.1 to 119.4) | 97.2 (78.7 to 114.0) | 1.00 | unclear |
| 4 clients | Time to first token, median ms | 285 (234 to 344) | 317 (285 to 391) | 0.90 | unclear |
| 4 clients | Time to first token, p95 ms | 777 (634 to 921) | 945 (825 to 1120) | 0.82 | win |
| 4 clients | Time between tokens, median ms | 23.6 (18.7 to 25.9) | 19.3 (15.8 to 25.8) | 1.22 | unclear |
| 4 clients | Time between tokens, p95 ms | 41.6 (37.3 to 45.6) | 39.7 (21.7 to 64.8) | 1.05 | unclear |
| 4 clients | Time between tokens, p99 ms | 334 (269 to 387) | 426 (404 to 508) | 0.78 | win |
| 4 clients | Peak memory, MB | 542 (542 to 545) | 817 (817 to 818) | 0.66 | win |
| 4 clients | Memory without the mapped file, MB | 159 (159 to 162) | 394 (394 to 395) | 0.40 | win |
| 16 clients | Generated tokens/s, all clients | 176.6 (175.8 to 208.4) | 127.5 (100.6 to 133.7) | 1.39 | win |
| 16 clients | Time to first token, median ms | 510 (431 to 603) | 909 (752 to 1532) | 0.56 | win |
| 16 clients | Time to first token, p95 ms | 2984 (2525 to 3214) | 4196 (3093 to 5071) | 0.71 | win |
| 16 clients | Time between tokens, median ms | 33.1 (29.7 to 35.2) | 38.4 (36.6 to 45.9) | 0.86 | win |
| 16 clients | Time between tokens, p95 ms | 305.0 (253.9 to 339.0) | 530.8 (483.6 to 650.4) | 0.57 | win |
| 16 clients | Time between tokens, p99 ms | 337 (288 to 396) | 636 (589 to 875) | 0.53 | win |
| 16 clients | Peak memory, MB | 683 (676 to 687) | 1143 (1141 to 1143) | 0.60 | win |
| 16 clients | Memory without the mapped file, MB | 299 (293 to 304) | 720 (718 to 720) | 0.42 | win |
| 32 clients | Generated tokens/s, all clients | 201.9 (194.0 to 207.7) | 102.5 (87.0 to 132.5) | 1.97 | win |
| 32 clients | Time to first token, median ms | 1764 (1658 to 2102) | 3608 (2530 to 4519) | 0.49 | win |
| 32 clients | Time to first token, p95 ms | 5856 (5303 to 6565) | 11299 (9098 to 13225) | 0.52 | win |
| 32 clients | Time between tokens, median ms | 49.8 (45.4 to 55.8) | 67.5 (56.4 to 87.9) | 0.74 | win |
| 32 clients | Time between tokens, p95 ms | 349.2 (326.8 to 383.1) | 888.7 (701.1 to 1097.1) | 0.39 | win |
| 32 clients | Time between tokens, p99 ms | 415 (380 to 429) | 987 (836 to 1204) | 0.42 | win |
| 32 clients | Peak memory, MB | 862 (862 to 862) | 1579 (1578 to 1580) | 0.55 | win |
| 32 clients | Memory without the mapped file, MB | 479 (479 to 479) | 1156 (1155 to 1157) | 0.41 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

60 runs, 10 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 1.5, highest 4.6.
Same prompt, temperature 0: the two answers are equal for the first 144 characters (median), and 176 of 490 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 0.999, llama.cpp 0.999.

## Problems

- bie, 1 clients: 326 tokens instead of 352, so it did less work
- llama.cpp, 1 clients: 326 tokens instead of 352, so it did less work
