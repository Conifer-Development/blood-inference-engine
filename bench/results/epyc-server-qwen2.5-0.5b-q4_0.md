# qwen2.5-0.5b-instruct-q4_0.gguf, 2026-12-26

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
| engine alone | Prefill, tokens/s | 1776.5 (1686.9 to 1981.1) | 1641.0 (1534.0 to 1766.3) | 1.08 | win |
| engine alone | Decode, tokens/s | 242.7 (205.2 to 281.1) | 212.4 (187.1 to 233.3) | 1.14 | unclear |
| 1 client | Generated tokens/s, all clients | 124.8 (119.5 to 139.0) | 113.2 (102.3 to 123.6) | 1.10 | win |
| 1 client | Time to first token, median ms | 122 (115 to 138) | 125 (111 to 131) | 0.98 | unclear |
| 1 client | Time to first token, p95 ms | 445 (396 to 486) | 475 (440 to 545) | 0.94 | win |
| 1 client | Time between tokens, median ms | 4.8 (4.0 to 5.1) | 5.4 (5.1 to 6.1) | 0.88 | win |
| 1 client | Time between tokens, p95 ms | 6.2 (5.7 to 6.5) | 6.6 (5.9 to 7.3) | 0.94 | unclear |
| 1 client | Time between tokens, p99 ms | 6 (6 to 7) | 7 (6 to 8) | 0.96 | unclear |
| 1 client | Peak memory, MB | 481 (481 to 481) | 734 (734 to 734) | 0.65 | win |
| 1 client | Memory without the mapped file, MB | 126 (126 to 126) | 311 (311 to 311) | 0.40 | win |
| 4 clients | Generated tokens/s, all clients | 124.6 (122.5 to 142.4) | 116.0 (115.3 to 122.5) | 1.07 | win |
| 4 clients | Time to first token, median ms | 192 (167 to 311) | 345 (247 to 377) | 0.56 | unclear |
| 4 clients | Time to first token, p95 ms | 733 (611 to 752) | 955 (857 to 977) | 0.77 | win |
| 4 clients | Time between tokens, median ms | 15.5 (14.5 to 16.1) | 14.1 (13.2 to 14.3) | 1.10 | loss |
| 4 clients | Time between tokens, p95 ms | 39.1 (34.3 to 41.3) | 39.9 (19.2 to 42.0) | 0.98 | unclear |
| 4 clients | Time between tokens, p99 ms | 324 (260 to 329) | 437 (409 to 446) | 0.74 | win |
| 4 clients | Peak memory, MB | 529 (529 to 530) | 818 (817 to 818) | 0.65 | win |
| 4 clients | Memory without the mapped file, MB | 174 (174 to 174) | 395 (394 to 395) | 0.44 | win |
| 16 clients | Generated tokens/s, all clients | 209.6 (197.3 to 213.5) | 138.8 (135.1 to 143.0) | 1.51 | win |
| 16 clients | Time to first token, median ms | 486 (350 to 523) | 950 (771 to 1029) | 0.51 | win |
| 16 clients | Time to first token, p95 ms | 2479 (2221 to 2715) | 3889 (3433 to 4290) | 0.64 | win |
| 16 clients | Time between tokens, median ms | 27.8 (26.5 to 29.8) | 32.8 (31.2 to 34.4) | 0.85 | win |
| 16 clients | Time between tokens, p95 ms | 289.2 (280.1 to 311.3) | 505.5 (480.7 to 533.4) | 0.57 | win |
| 16 clients | Time between tokens, p99 ms | 328 (309 to 356) | 603 (557 to 642) | 0.54 | win |
| 16 clients | Peak memory, MB | 664 (659 to 672) | 1143 (1143 to 1144) | 0.58 | win |
| 16 clients | Memory without the mapped file, MB | 303 (298 to 312) | 720 (720 to 721) | 0.42 | win |
| 32 clients | Generated tokens/s, all clients | 237.6 (216.0 to 265.7) | 119.2 (108.3 to 128.7) | 1.99 | win |
| 32 clients | Time to first token, median ms | 1235 (814 to 1945) | 2751 (1870 to 3434) | 0.45 | win |
| 32 clients | Time to first token, p95 ms | 5544 (4074 to 6084) | 9547 (8159 to 10909) | 0.58 | win |
| 32 clients | Time between tokens, median ms | 44.7 (41.6 to 46.5) | 59.2 (57.4 to 67.8) | 0.75 | win |
| 32 clients | Time between tokens, p95 ms | 328.3 (262.2 to 342.5) | 894.7 (763.5 to 983.1) | 0.37 | win |
| 32 clients | Time between tokens, p99 ms | 365 (349 to 384) | 998 (920 to 1074) | 0.37 | win |
| 32 clients | Peak memory, MB | 853 (846 to 863) | 1578 (1578 to 1580) | 0.54 | win |
| 32 clients | Memory without the mapped file, MB | 491 (484 to 501) | 1155 (1155 to 1157) | 0.42 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

58 runs, 8 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 0.8, highest 3.8.
Same prompt, temperature 0: the two answers are equal for the first 144 characters (median), and 185 of 490 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 0.999, llama.cpp 0.999.

## Problems

- bie, 1 clients: 326 tokens instead of 352, so it did less work
- llama.cpp, 1 clients: 326 tokens instead of 352, so it did less work
