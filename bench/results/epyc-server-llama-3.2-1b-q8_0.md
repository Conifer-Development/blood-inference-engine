# Llama-3.2-1B-Instruct-Q8_0.gguf, 2026-12-26

- Machine: AMD EPYC, 8 virtual CPUs, 15.6 GB, Linux 7.0.0-44-generic
- SIMD: avx2, fma, f16c, avx_vnni, avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16
- Engine threads: 7, on their own CPUs. The client has CPUs to itself.
- Context per request: 2048. Temperature: 0.0. Slots: one per client.
- bie: bie, binary sha256 `5ec41fbc1dbec056`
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
| engine alone | Prefill, tokens/s | 725.5 (714.6 to 794.5) | 351.3 (337.3 to 466.2) | 2.07 | win |
| engine alone | Decode, tokens/s | 80.4 (75.2 to 87.1) | 92.8 (77.2 to 102.8) | 0.87 | unclear |
| 1 client | Generated tokens/s, all clients | 53.2 (50.7 to 63.5) | 37.0 (32.1 to 41.0) | 1.44 | win |
| 1 client | Time to first token, median ms | 299 (256 to 306) | 509 (456 to 685) | 0.59 | win |
| 1 client | Time to first token, p95 ms | 1004 (827 to 1049) | 1920 (1847 to 2533) | 0.52 | win |
| 1 client | Time between tokens, median ms | 12.0 (10.3 to 12.8) | 12.8 (12.4 to 14.4) | 0.94 | win |
| 1 client | Time between tokens, p95 ms | 14.1 (12.7 to 14.9) | 15.7 (15.0 to 18.0) | 0.90 | win |
| 1 client | Time between tokens, p99 ms | 15 (13 to 18) | 17 (16 to 26) | 0.90 | unclear |
| 1 client | Peak memory, MB | 1479 (1479 to 1479) | 1471 (1471 to 1472) | 1.00 | loss |
| 1 client | Memory without the mapped file, MB | 215 (215 to 215) | 199 (199 to 199) | 1.08 | loss |
| 4 clients | Generated tokens/s, all clients | 65.9 (63.0 to 75.0) | 39.8 (36.8 to 43.0) | 1.66 | win |
| 4 clients | Time to first token, median ms | 412 (366 to 638) | 1228 (1134 to 1510) | 0.34 | win |
| 4 clients | Time to first token, p95 ms | 1511 (1386 to 1601) | 3032 (2780 to 3309) | 0.50 | win |
| 4 clients | Time between tokens, median ms | 29.0 (24.6 to 30.1) | 38.0 (34.8 to 40.5) | 0.76 | win |
| 4 clients | Time between tokens, p95 ms | 37.0 (36.0 to 74.4) | 113.0 (55.8 to 119.2) | 0.33 | unclear |
| 4 clients | Time between tokens, p99 ms | 682 (615 to 718) | 1447 (1359 to 1557) | 0.47 | win |
| 4 clients | Peak memory, MB | 1623 (1623 to 1624) | 1673 (1673 to 1675) | 0.97 | win |
| 4 clients | Memory without the mapped file, MB | 359 (359 to 360) | 401 (401 to 402) | 0.90 | win |
| 16 clients | Generated tokens/s, all clients | 103.0 (94.7 to 110.1) | 43.7 (43.1 to 46.8) | 2.36 | win |
| 16 clients | Time to first token, median ms | 1008 (910 to 1154) | 3212 (2747 to 3857) | 0.31 | win |
| 16 clients | Time to first token, p95 ms | 5729 (5026 to 6987) | 16228 (12091 to 16844) | 0.35 | win |
| 16 clients | Time between tokens, median ms | 55.6 (48.5 to 57.3) | 90.6 (86.5 to 97.1) | 0.61 | win |
| 16 clients | Time between tokens, p95 ms | 646.3 (562.2 to 679.5) | 1644.0 (1557.5 to 1782.1) | 0.39 | win |
| 16 clients | Time between tokens, p99 ms | 749 (655 to 798) | 2149 (2047 to 2508) | 0.35 | win |
| 16 clients | Peak memory, MB | 1941 (1921 to 1964) | 2473 (2472 to 2474) | 0.78 | win |
| 16 clients | Memory without the mapped file, MB | 678 (657 to 701) | 1201 (1200 to 1201) | 0.56 | win |
| 32 clients | Generated tokens/s, all clients | 112.4 (105.7 to 118.3) | 41.6 (36.8 to 44.5) | 2.70 | win |
| 32 clients | Time to first token, median ms | 3492 (2737 to 4319) | 9869 (6730 to 15438) | 0.35 | win |
| 32 clients | Time to first token, p95 ms | 11559 (9644 to 12846) | 28852 (28810 to 35422) | 0.40 | win |
| 32 clients | Time between tokens, median ms | 90.2 (85.9 to 91.6) | 157.6 (153.7 to 179.2) | 0.57 | win |
| 32 clients | Time between tokens, p95 ms | 733.7 (712.0 to 751.5) | 2376.3 (2219.4 to 2718.5) | 0.31 | win |
| 32 clients | Time between tokens, p99 ms | 782 (752 to 804) | 2870 (2375 to 2942) | 0.27 | win |
| 32 clients | Peak memory, MB | 2374 (2359 to 2385) | 3542 (3542 to 3543) | 0.67 | win |
| 32 clients | Memory without the mapped file, MB | 1111 (1095 to 1122) | 2270 (2269 to 2270) | 0.49 | win |

Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means that every round agreed, of at least four. With few requests in a run, a p95 is close to the slowest one.

64 runs, 14 thrown out for noise. Limits: 5.0 stolen ticks a second and 0.3 CPUs used by other processes.
Stolen ticks a second in the runs we kept: median 1.2, highest 4.5.
Same prompt, temperature 0: the two answers are equal for the first 21 characters (median), and 9 of 490 are equal throughout.
Tokens counted again from the text, against what the server claimed: bie 1.000, llama.cpp 1.000.
