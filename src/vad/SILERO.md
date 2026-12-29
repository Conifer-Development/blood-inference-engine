# Silero VAD

A small network that says for every 32 ms of sound how likely somebody talks in it. `bie serve --vad` uses it to find the turns of live speech where
loudness can't, in a room with noise that changes.

- **Version:** 6.3, the 16 kHz model of [snakers4/silero-vad](https://github.com/snakers4/silero-vad/tree/v6.3), as the file
  [`silero_vad_16k.safetensors`](https://github.com/snakers4/silero-vad/blob/v6.3/src/silero_vad/data/silero_vad_16k.safetensors) (1.2 MB).
  `Net.load` checks its size and SHA-256 and refuses any other.
- **Licence:** [MIT](https://github.com/snakers4/silero-vad/blob/v6.3/LICENSE), © 2020-present Silero Team, for code and weights. The file isn't part of this repository.
- **The network:** 64 samples of the step before and 512 new ones, the last 64 mirrored; the size of 129 frequencies in 4 windows of 256 samples; four convolutions
  over 3 frames; an LSTM 128 wide; one number.
- **What it keeps for each stream:** the LSTM's two rows, the sound of the step under way and the resampler: under 10 kB.

- **What it costs:** 0.02 to 0.03 ms for each 20 ms of sound, on one thread of an 8-CPU EPYC sandbox. A build with `BLOOD_CPU=generic` takes 0.5 ms, 2.5% of a CPU for each
  talker. It runs on the thread that serves all live clients. 32 who talked added nothing to the wait of others there, and long messages are
  heard a second at a time: 16 clients that sent silence as fast as they could, 14 seconds in each message, made others wait 20 to 24 ms (median, 75 at worst).

## Against the original

`src/vad/bench.blood` prints the answers for a recording. Over 185,679 steps of 50 recordings (meetings, sentences, noises, music) the largest difference from
`silero_vad.onnx` of the same release under onnxruntime 1.32 was 0.00004, on a likelihood between 0 and 1.

`oracle/generate.py` has the formulas in numpy, checks them against the original if it gets the files, and makes the numbers in `vad_tests.blood`, which need no model.
