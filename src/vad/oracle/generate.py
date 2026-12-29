#!/usr/bin/env python3
"""Prints the numbers in vad_tests.blood: what Silero's network gives with made-up weights, in plain numpy.

  generate.py [silero_vad_16k.safetensors silero_vad.onnx]

With the two files of the release it first checks itself against onnxruntime.
"""

import json
import struct
import sys

import numpy as np

SHAPES = {  # in the order of the file
    "conv1.bias": [128], "conv1.weight": [128, 129, 3], "conv2.bias": [64], "conv2.weight": [64, 128, 3],
    "conv3.bias": [64], "conv3.weight": [64, 64, 3], "conv4.bias": [128], "conv4.weight": [128, 64, 3],
    "final_conv.bias": [1], "final_conv.weight": [1, 128, 1], "lstm_cell.bias_hh": [512], "lstm_cell.bias_ih": [512],
    "lstm_cell.weight_hh": [512, 128], "lstm_cell.weight_ih": [512, 128], "stft_conv.weight": [258, 1, 256],
}


def chance(seed, n):
    """Numbers from -1 to 1, as `chance` in vad_tests.blood makes them."""
    out, x = np.empty(n), seed
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = (x >> 8 & 0xFFFF) / 32768 - 1
    return out


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def conv(w, name, x, stride):
    """`x` has a row for each frame."""
    x = np.pad(x, ((1, 1), (0, 0)))
    return np.array([np.maximum(np.einsum("oct,tc->o", w[name + ".weight"], x[t:t + 3]) + w[name + ".bias"], 0) for t in range(0, len(x) - 2, stride)])


def run(w, sound):
    past, h, c, out = np.zeros(64), np.zeros(128), np.zeros(128), []
    for i in range(0, len(sound) - 511, 512):
        x = np.concatenate([past, sound[i:i + 512]])
        past = x[-64:]
        x = np.pad(x, (0, 64), "reflect")
        s = np.array([w["stft_conv.weight"][:, 0] @ x[t:t + 256] for t in range(0, 385, 128)])
        y = np.sqrt(s[:, :129] ** 2 + s[:, 129:] ** 2)
        for k, stride in enumerate([1, 2, 2, 1]):
            y = conv(w, f"conv{k + 1}", y, stride)
        g = w["lstm_cell.weight_ih"] @ y[0] + w["lstm_cell.bias_ih"] + w["lstm_cell.weight_hh"] @ h + w["lstm_cell.bias_hh"]
        take, keep, new, say = g[:128], g[128:256], g[256:384], g[384:]
        c = sigmoid(keep) * c + sigmoid(take) * np.tanh(new)
        h = sigmoid(say) * np.tanh(c)
        out.append(sigmoid(w["final_conv.weight"][0, :, 0] @ np.maximum(h, 0) + w["final_conv.bias"][0]))
    return np.array(out)


def check(weights, original):
    import onnxruntime

    raw = open(weights, "rb").read()
    size = struct.unpack("<Q", raw[:8])[0]
    w = {}
    for name, t in json.loads(raw[8:8 + size]).items():
        a, b = t["data_offsets"]
        w[name] = np.frombuffer(raw[8 + size + a:8 + size + b], "<f4").reshape(t["shape"]).astype(float)
    sound = chance(9, 64 * 512) * np.repeat(np.abs(chance(4, 64)), 512) * 0.3
    net, state, past, want = onnxruntime.InferenceSession(original), np.zeros((2, 1, 128), "f4"), np.zeros(64), []
    for i in range(0, len(sound), 512):
        x = np.concatenate([past, sound[i:i + 512]])
        past = x[-64:]
        p, state = net.run(None, {"input": x[None].astype("f4"), "state": state, "sr": np.array(16000)})
        want.append(p[0, 0])
    print("largest difference from the original:", np.abs(run(w, sound) - want).max(), "over chances up to", max(want), file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check(*sys.argv[1:])
    w = {}
    for i, (name, shape) in enumerate(SHAPES.items()):
        w[name] = (chance(i + 1, int(np.prod(shape))) * (1 if name.startswith("final") else 0.125)).reshape(shape)
    # Each step is as loud as its number, over 8.
    print(", ".join(f"{p:.7f}" for p in run(w, chance(99, 8 * 512) * (np.arange(8 * 512) // 512 / 8))))
