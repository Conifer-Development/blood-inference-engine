# qwen2.5-0.5b-instruct-q8_0.gguf, 2026-12-26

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
| engine alone | Prefill, tokens/s | 1004.0 (908.8 to 1126.0) | 1056.6 (676.9 to 1145.4) | 0.95 | unclear |
| engine alone | Decode, tokens/s | 196.6 (167.9 to 234.9) | 173.7 (151.1 to 183.0) | 1.13 | win |
| 1 client | Generated tokens/s, all clients | 91.9 (87.6 to 104.0) | 83.8 (78.1 to 93.4) | 1.10 | win |
| 1 client | Time to first token, median ms | 224 (208 to 230) | 209 (173 to 273) | 1.07 | unclear |
| 1 client | Time to first token, p95 ms | 782 (750 to 916) | 756 (678 to 883) | 1.03 | unclear |
| 1 client | Time between tokens, median ms | 5.5 (4.6 to 6.0) | 6.7 (6.1 to 6.8) | 0.82 | win |
| 1 client | Time between tokens, p95 ms | 6.9 (5.4 to 7.6) | 7.8 (7.0 to 8.4) | 0.88 | win |
| 1 client | Time between tokens, p99 ms | 8 (7 to 8) | 8 (7 to 9) | 0.90 | win |
| 1 client | Peak memory, MB | 664 (664 to 664) | 779 (779 to 779) | 0.85 | win |
| 1 client | Memory without the mapped file, MB | 133 (133 to 133) | 120 (120 to 120) | 1.10 | loss |
| 16 clients | Generated tokens/s, all clients | 121.4 (118.3 to 132.3) | 106.0 (87.2 to 108.3) | 1.15 | win |
| 16 clients | Time to first token, median ms | 793 (654 to 995) | 1378 (1047 to 1787) | 0.58 | win |
| 16 clients | Time to first token, p95 ms | 5167 (4504 to 5552) | 5655 (4609 to 6487) | 0.91 | unclear |
| 16 clients | Time between tokens, median ms | 44.0 (42.2 to 45.4) | 40.8 (38.9 to 51.6) | 1.08 | unclear |
| 16 clients | Time between tokens, p95 ms | 522.5 (491.7 to 588.6) | 680.7 (659.4 to 769.0) | 0.77 | win |
| 16 clients | Time between tokens, p99 ms | 612 (557 to 632) | 814 (757 to 1133) | 0.75 | win |
| 16 clients | Peak memory, MB | 861 (845 to 868) | 1186 (1186 to 1186) | 0.73 | win |
| 16 clients | Memory without the mapped file, MB | 322 (305 to 329) | 528 (528 to 528) | 0.61 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

32 runs, 2 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 0.6, highest 2.0.
Same prompt, temperature 0: the two answers are equal for the first 154 characters (median), and 74 of 190 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 1.000, llama.cpp 1.000.
