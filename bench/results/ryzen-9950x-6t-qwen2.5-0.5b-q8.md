# qwen2.5-0.5b-instruct-q8_0.gguf, 2026-12-26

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
| engine alone | Prefill, tokens/s | 1546.6 (1428.2 to 1774.4) | 846.5 (645.0 to 988.5) | 1.83 | win |
| engine alone | Decode, tokens/s | 47.5 (41.3 to 55.1) | 53.3 (46.6 to 58.7) | 0.89 | loss |
| 1 client | Generated tokens/s, all clients | 39.1 (34.0 to 40.7) | 38.2 (32.0 to 42.2) | 1.02 | unclear |
| 1 client | Time to first token, median ms | 151 (144 to 156) | 236 (215 to 283) | 0.64 | win |
| 1 client | Time to first token, p95 ms | 538 (507 to 589) | 946 (861 to 1129) | 0.57 | win |
| 1 client | Time between tokens, median ms | 22.2 (20.8 to 25.4) | 19.6 (17.4 to 25.2) | 1.13 | loss |
| 1 client | Time between tokens, p95 ms | 27.4 (24.2 to 34.2) | 23.0 (20.9 to 32.3) | 1.19 | unclear |
| 1 client | Time between tokens, p99 ms | 31 (26 to 40) | 26 (22 to 38) | 1.22 | unclear |
| 1 client | Peak memory, MB | 671 (671 to 671) | 779 (779 to 779) | 0.86 | win |
| 1 client | Memory without the mapped file, MB | 104 (104 to 104) | 120 (120 to 120) | 0.87 | win |
| 4 clients | Generated tokens/s, all clients | 88.2 (81.6 to 101.4) | 59.6 (51.3 to 69.1) | 1.48 | win |
| 4 clients | Time to first token, median ms | 329 (269 to 358) | 675 (591 to 713) | 0.49 | win |
| 4 clients | Time to first token, p95 ms | 847 (758 to 896) | 1579 (1360 to 1711) | 0.54 | win |
| 4 clients | Time between tokens, median ms | 26.3 (23.7 to 30.6) | 33.8 (29.4 to 36.3) | 0.78 | win |
| 4 clients | Time between tokens, p95 ms | 43.5 (35.6 to 44.1) | 64.3 (57.2 to 94.8) | 0.68 | win |
| 4 clients | Time between tokens, p99 ms | 357 (273 to 379) | 707 (596 to 772) | 0.51 | win |
| 4 clients | Peak memory, MB | 739 (739 to 739) | 860 (860 to 861) | 0.86 | win |
| 4 clients | Memory without the mapped file, MB | 169 (169 to 169) | 202 (202 to 203) | 0.84 | win |
| 16 clients | Generated tokens/s, all clients | 176.6 (154.7 to 182.1) | 78.5 (71.3 to 105.7) | 2.25 | win |
| 16 clients | Time to first token, median ms | 571 (433 to 602) | 1542 (1257 to 2063) | 0.37 | win |
| 16 clients | Time to first token, p95 ms | 3498 (2830 to 3515) | 7194 (5562 to 7751) | 0.49 | win |
| 16 clients | Time between tokens, median ms | 37.4 (35.0 to 42.3) | 64.1 (42.2 to 73.9) | 0.58 | win |
| 16 clients | Time between tokens, p95 ms | 304.1 (290.4 to 352.2) | 886.4 (645.8 to 995.0) | 0.34 | win |
| 16 clients | Time between tokens, p99 ms | 376 (340 to 385) | 1019 (785 to 1116) | 0.37 | win |
| 16 clients | Peak memory, MB | 879 (865 to 879) | 1186 (1185 to 1187) | 0.74 | win |
| 16 clients | Memory without the mapped file, MB | 302 (288 to 302) | 528 (527 to 528) | 0.57 | win |
| 32 clients | Generated tokens/s, all clients | 197.1 (176.7 to 224.8) | 78.7 (75.2 to 94.8) | 2.51 | win |
| 32 clients | Time to first token, median ms | 1850 (1702 to 2065) | 4716 (4131 to 4918) | 0.39 | win |
| 32 clients | Time to first token, p95 ms | 5900 (5081 to 6666) | 14309 (13858 to 15024) | 0.41 | win |
| 32 clients | Time between tokens, median ms | 53.7 (48.9 to 59.7) | 94.0 (71.0 to 117.7) | 0.57 | win |
| 32 clients | Time between tokens, p95 ms | 343.5 (301.9 to 376.9) | 1156.8 (947.8 to 1227.4) | 0.30 | win |
| 32 clients | Time between tokens, p99 ms | 374 (352 to 429) | 1363 (1044 to 1448) | 0.27 | win |
| 32 clients | Peak memory, MB | 1048 (1047 to 1062) | 1622 (1622 to 1622) | 0.65 | win |
| 32 clients | Memory without the mapped file, MB | 469 (469 to 483) | 963 (963 to 964) | 0.49 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

115 runs, 62 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 1.8, highest 4.9.
Same prompt, temperature 0: the two answers are equal for the first 155 characters (median), and 33 of 76 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 1.000, llama.cpp 1.000.
