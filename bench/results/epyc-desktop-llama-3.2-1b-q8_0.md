# Llama-3.2-1B-Instruct-Q8_0.gguf, 2026-12-26

- Machine: AMD EPYC, 8 virtual CPUs, 15.6 GB, Linux 7.0.0-44-generic
- SIMD: avx2, fma, f16c, avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16
- Engine threads: 7, on their own CPUs. The client has CPUs to itself.
- Context per request: 2048. Temperature: 0.0. Slots: one per client.
- bie: bie, binary sha256 `54427e6f770e64b0`
- llama.cpp: version: 1.2.0-dev (build 1, commit 7b923e6); built with GNU 13.3.0 for Linux x86_64, binary sha256 `c620f90d97b2be57`, extra arguments `--kv-unified -b 512`
- bie source: commit 04793da, blood 0.0.23 (#304e45c1, store vintage #ce5d0f30)
- bie build: `BLOOD_CPU=native blood build --release --lto full`, Ubuntu clang version 18.1.3 (1ubuntu1)
- llama.cpp build: v1.2.0, `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF`, cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- 1 client: 6 requests, 1684 prompt tokens (64 to 805 each), 352 generated tokens
- 4 clients: 12 requests, 4229 prompt tokens (64 to 927 each), 736 generated tokens
- 16 clients: 32 requests, 9808 prompt tokens (63 to 927 each), 2016 generated tokens
- 32 clients: 48 requests, 14852 prompt tokens (63 to 1072 each), 3072 generated tokens

| Load | Measure | bie | llama.cpp | bie / llama.cpp | For bie |
| --- | --- | --- | --- | --- | --- |
| engine alone | Prefill, tokens/s | 502.3 (399.1 to 528.5) | 260.5 (212.8 to 289.4) | 1.93 | win |
| engine alone | Decode, tokens/s | 60.9 (47.3 to 68.6) | 51.4 (33.4 to 56.1) | 1.19 | unclear |
| 1 client | Generated tokens/s, all clients | 37.2 (29.4 to 40.6) | 26.2 (21.2 to 28.1) | 1.42 | win |
| 1 client | Time to first token, median ms | 422 (389 to 511) | 657 (597 to 892) | 0.64 | win |
| 1 client | Time to first token, p95 ms | 1479 (1347 to 1894) | 2765 (2416 to 3246) | 0.53 | win |
| 1 client | Time between tokens, median ms | 17.7 (15.8 to 21.8) | 21.2 (19.9 to 25.1) | 0.84 | win |
| 1 client | Time between tokens, p95 ms | 19.9 (17.2 to 26.7) | 26.7 (24.0 to 32.8) | 0.75 | win |
| 1 client | Time between tokens, p99 ms | 21 (18 to 31) | 37 (26 to 46) | 0.57 | win |
| 1 client | Peak memory, MB | 1479 (1479 to 1479) | 1471 (1471 to 1471) | 1.01 | loss |
| 1 client | Memory without the mapped file, MB | 215 (215 to 215) | 199 (199 to 199) | 1.08 | loss |
| 4 clients | Generated tokens/s, all clients | 42.6 (38.3 to 48.0) | 29.9 (29.0 to 33.0) | 1.43 | win |
| 4 clients | Time to first token, median ms | 930 (842 to 1103) | 1828 (1653 to 1841) | 0.51 | win |
| 4 clients | Time to first token, p95 ms | 2316 (2157 to 2558) | 4569 (4130 to 4707) | 0.51 | win |
| 4 clients | Time between tokens, median ms | 43.2 (38.1 to 47.4) | 39.8 (36.0 to 40.6) | 1.08 | loss |
| 4 clients | Time between tokens, p95 ms | 95.1 (88.0 to 105.4) | 135.5 (129.0 to 151.7) | 0.70 | win |
| 4 clients | Time between tokens, p99 ms | 1030 (955 to 1250) | 2104 (1923 to 2230) | 0.49 | win |
| 4 clients | Peak memory, MB | 1623 (1623 to 1623) | 1673 (1673 to 1673) | 0.97 | win |
| 4 clients | Memory without the mapped file, MB | 359 (359 to 359) | 401 (401 to 401) | 0.90 | win |
| 16 clients | Generated tokens/s, all clients | 65.7 (61.2 to 72.7) | 32.2 (31.8 to 36.5) | 2.04 | win |
| 16 clients | Time to first token, median ms | 1501 (1332 to 1701) | 4383 (3354 to 4709) | 0.34 | win |
| 16 clients | Time to first token, p95 ms | 9159 (8768 to 10407) | 21065 (18126 to 21845) | 0.43 | win |
| 16 clients | Time between tokens, median ms | 82.4 (70.6 to 83.8) | 118.1 (106.7 to 126.0) | 0.70 | win |
| 16 clients | Time between tokens, p95 ms | 961.3 (937.1 to 1041.0) | 2404.4 (2063.9 to 2536.8) | 0.40 | win |
| 16 clients | Time between tokens, p99 ms | 1126 (1020 to 1301) | 3096 (2816 to 3227) | 0.36 | win |
| 16 clients | Peak memory, MB | 1929 (1929 to 1963) | 2473 (2473 to 2474) | 0.78 | win |
| 16 clients | Memory without the mapped file, MB | 665 (665 to 699) | 1201 (1200 to 1201) | 0.55 | win |
| 32 clients | Generated tokens/s, all clients | 69.3 (62.0 to 77.0) | 29.0 (27.7 to 29.8) | 2.39 | win |
| 32 clients | Time to first token, median ms | 6121 (5905 to 7107) | 13660 (11940 to 18138) | 0.45 | win |
| 32 clients | Time to first token, p95 ms | 17947 (16759 to 20597) | 43588 (42514 to 46694) | 0.41 | win |
| 32 clients | Time between tokens, median ms | 130.8 (118.7 to 158.3) | 216.1 (207.0 to 217.0) | 0.60 | win |
| 32 clients | Time between tokens, p95 ms | 1158.3 (1051.6 to 1250.7) | 3586.1 (3429.1 to 4023.2) | 0.32 | win |
| 32 clients | Time between tokens, p99 ms | 1348 (1117 to 1396) | 4009 (3668 to 4332) | 0.34 | win |
| 32 clients | Peak memory, MB | 2361 (2359 to 2369) | 3542 (3541 to 3543) | 0.67 | win |
| 32 clients | Memory without the mapped file, MB | 1097 (1095 to 1105) | 2270 (2268 to 2270) | 0.48 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

51 runs, 1 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 0.1, highest 0.6.
Same prompt, temperature 0: the two answers are equal for the first 21 characters (median), and 16 of 490 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 1.000, llama.cpp 1.000.
