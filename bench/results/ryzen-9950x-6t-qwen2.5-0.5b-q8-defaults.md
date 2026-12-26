# qwen2.5-0.5b-instruct-q8_0.gguf, 2026-12-26

- Machine: AMD Ryzen 9 9950X 16-Core Processor, 8 virtual CPUs, 15.6 GB, Linux 7.0.0-44-generic
- SIMD: avx2, fma, f16c, avx_vnni, avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16
- Engine threads: 6, on their own CPUs. The client has CPUs to itself.
- Context per request: 2048. Temperature: 0.0. Slots: one per client.
- bie: bie, binary sha256 `e753ca7843327baa`
- llama.cpp defaults: version: 1.2.0-dev (build 1, commit 7b923e6); built with GNU 13.3.0 for Linux x86_64, binary sha256 `e2a4224ddbbe24c0`
- 16 clients: 32 requests, 10310 prompt tokens (60 to 980 each), 2016 generated tokens
- 32 clients: 48 requests, 15653 prompt tokens (60 to 1156 each), 3072 generated tokens

| Load | Measure | bie | llama.cpp defaults | bie / llama.cpp defaults | For bie |
| --- | --- | --- | --- | --- | --- |
| 16 clients | Generated tokens/s, all clients | 166.4 (145.6 to 170.7) | 86.7 (71.6 to 91.6) | 1.92 | win |
| 16 clients | Time to first token, median ms | 535 (505 to 665) | 1917 (1674 to 2064) | 0.28 | win |
| 16 clients | Time to first token, p95 ms | 3552 (3433 to 3657) | 5524 (5284 to 6482) | 0.64 | win |
| 16 clients | Time between tokens, median ms | 39.1 (36.5 to 45.7) | 65.9 (51.1 to 71.0) | 0.59 | win |
| 16 clients | Time between tokens, p95 ms | 304.2 (300.8 to 325.3) | 379.1 (368.0 to 413.2) | 0.80 | win |
| 16 clients | Time between tokens, p99 ms | 396 (367 to 398) | 1278 (973 to 2148) | 0.31 | win |
| 16 clients | Peak memory, MB | 865 (865 to 879) | 1181 (1180 to 1181) | 0.73 | win |
| 16 clients | Memory without the mapped file, MB | 288 (288 to 302) | 523 (522 to 523) | 0.55 | win |
| 32 clients | Generated tokens/s, all clients | 168.0 (160.8 to 183.1) | 75.4 (70.6 to 99.4) | 2.23 | win |
| 32 clients | Time to first token, median ms | 2089 (1720 to 2390) | 5281 (3970 to 5647) | 0.40 | win |
| 32 clients | Time to first token, p95 ms | 6983 (6084 to 7428) | 12086 (10696 to 13318) | 0.58 | win |
| 32 clients | Time between tokens, median ms | 67.1 (56.4 to 70.8) | 116.1 (79.2 to 136.8) | 0.58 | win |
| 32 clients | Time between tokens, p95 ms | 403.5 (365.1 to 410.4) | 930.1 (529.3 to 1003.0) | 0.43 | win |
| 32 clients | Time between tokens, p99 ms | 437 (430 to 447) | 2581 (2321 to 2970) | 0.17 | win |
| 32 clients | Peak memory, MB | 1048 (1047 to 1048) | 1609 (1608 to 1612) | 0.65 | win |
| 32 clients | Memory without the mapped file, MB | 469 (469 to 469) | 951 (950 to 954) | 0.49 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

22 runs, 6 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 2.1, highest 4.5.
Same prompt, temperature 0: the two answers are equal for the first 150 characters (median), and 135 of 320 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 1.000, llama.cpp defaults 1.000.
