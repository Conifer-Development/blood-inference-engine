# qwen2.5-0.5b-instruct-q4_0.gguf, 2026-12-26

- Machine: AMD EPYC, 8 virtual CPUs, 15.6 GB, Linux 7.0.0-44-generic
- SIMD: avx2, fma, f16c, avx_vnni, avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16
- Engine threads: 7, on their own CPUs. The client has CPUs to itself.
- Context per request: 2048. Temperature: 0.0. Slots: one per client.
- bie: bie, binary sha256 `267e6f7c0bbad176`
- llama.cpp: version: 1.2.0-dev (build 1, commit 7b923e6); built with GNU 13.3.0 for Linux x86_64, binary sha256 `c620f90d97b2be57`, extra arguments `--kv-unified -b 512`
- bie source: commit 04793da, blood 0.0.23 (#304e45c1, store vintage #ce5d0f30)
- bie build: `blood build --release --lto full`, Ubuntu clang version 18.1.3 (1ubuntu1)
- llama.cpp build: v1.2.0, `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF`, cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- 1 client: 6 requests, 1782 prompt tokens (60 to 870 each), 352 generated tokens
- 16 clients: 32 requests, 10310 prompt tokens (60 to 980 each), 2016 generated tokens

| Load | Measure | bie | llama.cpp | bie / llama.cpp | For bie |
| --- | --- | --- | --- | --- | --- |
| engine alone | Prefill, tokens/s | 1319.8 (1111.5 to 1384.7) | 1661.7 (1579.9 to 1800.8) | 0.79 | loss |
| engine alone | Decode, tokens/s | 184.2 (164.1 to 203.1) | 233.8 (223.2 to 239.3) | 0.79 | loss |
| 1 client | Generated tokens/s, all clients | 91.9 (86.2 to 96.4) | 110.8 (100.7 to 122.5) | 0.83 | loss |
| 1 client | Time to first token, median ms | 201 (177 to 209) | 127 (110 to 140) | 1.58 | loss |
| 1 client | Time to first token, p95 ms | 683 (622 to 766) | 489 (434 to 553) | 1.40 | loss |
| 1 client | Time between tokens, median ms | 6.2 (5.7 to 6.3) | 5.7 (5.2 to 6.2) | 1.09 | unclear |
| 1 client | Time between tokens, p95 ms | 7.2 (7.0 to 7.4) | 6.6 (6.2 to 7.4) | 1.08 | unclear |
| 1 client | Time between tokens, p99 ms | 8 (7 to 8) | 8 (6 to 9) | 1.01 | unclear |
| 1 client | Peak memory, MB | 516 (516 to 516) | 734 (734 to 734) | 0.70 | win |
| 1 client | Memory without the mapped file, MB | 161 (161 to 161) | 311 (311 to 311) | 0.52 | win |
| 16 clients | Generated tokens/s, all clients | 135.4 (134.4 to 137.0) | 144.0 (138.7 to 147.7) | 0.94 | loss |
| 16 clients | Time to first token, median ms | 672 (658 to 715) | 907 (857 to 1056) | 0.74 | win |
| 16 clients | Time to first token, p95 ms | 3990 (3787 to 4377) | 3977 (3006 to 4286) | 1.00 | unclear |
| 16 clients | Time between tokens, median ms | 42.0 (41.3 to 42.7) | 31.5 (30.8 to 34.1) | 1.33 | loss |
| 16 clients | Time between tokens, p95 ms | 424.7 (411.1 to 438.4) | 498.3 (469.1 to 543.4) | 0.85 | win |
| 16 clients | Time between tokens, p99 ms | 473 (459 to 504) | 623 (556 to 651) | 0.76 | win |
| 16 clients | Peak memory, MB | 697 (683 to 708) | 1143 (1142 to 1143) | 0.61 | win |
| 16 clients | Memory without the mapped file, MB | 337 (322 to 347) | 720 (719 to 720) | 0.47 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

33 runs, 3 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 0.6, highest 4.2.
Same prompt, temperature 0: the two answers are equal for the first 141 characters (median), and 67 of 190 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 0.999, llama.cpp 0.999.

## Problems

- bie, 1 clients: 326 tokens instead of 352, so it did less work
- llama.cpp, 1 clients: 326 tokens instead of 352, so it did less work
