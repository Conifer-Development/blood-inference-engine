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
| engine alone | Prefill, tokens/s | 2073.3 (1890.1 to 2591.4) | 1808.5 (1665.4 to 2247.9) | 1.15 | win |
| engine alone | Decode, tokens/s | 90.2 (85.6 to 114.3) | 82.4 (58.3 to 113.1) | 1.10 | win |
| 1 client | Generated tokens/s, all clients | 70.0 (64.9 to 88.9) | 61.4 (60.3 to 78.5) | 1.14 | win |
| 1 client | Time to first token, median ms | 112 (92 to 124) | 101 (91 to 108) | 1.11 | unclear |
| 1 client | Time to first token, p95 ms | 364 (340 to 379) | 413 (366 to 454) | 0.88 | win |
| 1 client | Time between tokens, median ms | 11.1 (8.8 to 12.5) | 13.3 (10.3 to 13.6) | 0.83 | win |
| 1 client | Time between tokens, p95 ms | 14.3 (10.7 to 16.6) | 16.6 (12.0 to 17.2) | 0.86 | win |
| 1 client | Time between tokens, p99 ms | 15 (12 to 18) | 18 (14 to 20) | 0.82 | win |
| 1 client | Peak memory, MB | 481 (481 to 481) | 734 (734 to 734) | 0.65 | win |
| 1 client | Memory without the mapped file, MB | 126 (126 to 126) | 311 (311 to 311) | 0.40 | win |
| 4 clients | Generated tokens/s, all clients | 118.7 (101.7 to 142.0) | 111.7 (100.7 to 120.1) | 1.06 | unclear |
| 4 clients | Time to first token, median ms | 206 (146 to 301) | 308 (242 to 358) | 0.67 | win |
| 4 clients | Time to first token, p95 ms | 643 (536 to 704) | 813 (758 to 890) | 0.79 | win |
| 4 clients | Time between tokens, median ms | 18.4 (15.4 to 21.6) | 17.3 (15.9 to 19.2) | 1.06 | unclear |
| 4 clients | Time between tokens, p95 ms | 32.2 (27.8 to 38.4) | 35.6 (22.5 to 40.6) | 0.90 | unclear |
| 4 clients | Time between tokens, p99 ms | 284 (236 to 311) | 380 (352 to 413) | 0.75 | win |
| 4 clients | Peak memory, MB | 529 (529 to 529) | 817 (817 to 818) | 0.65 | win |
| 4 clients | Memory without the mapped file, MB | 174 (174 to 174) | 394 (394 to 395) | 0.44 | win |
| 16 clients | Generated tokens/s, all clients | 204.9 (191.7 to 216.6) | 122.4 (119.6 to 177.3) | 1.67 | win |
| 16 clients | Time to first token, median ms | 392 (372 to 457) | 681 (642 to 951) | 0.58 | win |
| 16 clients | Time to first token, p95 ms | 2714 (2136 to 3131) | 3505 (3299 to 4261) | 0.77 | win |
| 16 clients | Time between tokens, median ms | 30.6 (29.2 to 31.3) | 43.9 (25.1 to 45.5) | 0.70 | unclear |
| 16 clients | Time between tokens, p95 ms | 271.5 (236.8 to 287.4) | 502.3 (372.6 to 520.8) | 0.54 | win |
| 16 clients | Time between tokens, p99 ms | 306 (279 to 347) | 632 (424 to 690) | 0.48 | win |
| 16 clients | Peak memory, MB | 677 (673 to 680) | 1143 (1143 to 1144) | 0.59 | win |
| 16 clients | Memory without the mapped file, MB | 317 (313 to 320) | 720 (720 to 721) | 0.44 | win |
| 32 clients | Generated tokens/s, all clients | 234.3 (210.3 to 306.5) | 135.1 (117.5 to 146.2) | 1.73 | win |
| 32 clients | Time to first token, median ms | 1595 (1148 to 1736) | 2295 (1848 to 2678) | 0.69 | win |
| 32 clients | Time to first token, p95 ms | 4366 (3757 to 5339) | 7715 (7028 to 9217) | 0.57 | win |
| 32 clients | Time between tokens, median ms | 46.1 (34.6 to 52.0) | 54.6 (52.7 to 75.8) | 0.84 | win |
| 32 clients | Time between tokens, p95 ms | 300.2 (222.7 to 321.5) | 684.6 (615.4 to 870.0) | 0.44 | win |
| 32 clients | Time between tokens, p99 ms | 333 (257 to 350) | 795 (708 to 1042) | 0.42 | win |
| 32 clients | Peak memory, MB | 860 (851 to 865) | 1578 (1578 to 1580) | 0.54 | win |
| 32 clients | Memory without the mapped file, MB | 498 (490 to 504) | 1155 (1155 to 1157) | 0.43 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

70 runs, 19 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 1.0, highest 3.9.
Same prompt, temperature 0: the two answers are equal for the first 144 characters (median), and 173 of 502 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 0.999, llama.cpp 0.999.

## Problems

- bie, 1 clients: 326 tokens instead of 352, so it did less work
- llama.cpp, 1 clients: 326 tokens instead of 352, so it did less work
