"""The forward pass in plain numpy over dequantized weights: no activation rounding, so no engine noise.

llama.cpp (like this engine) rounds activations to 8 bits before a quantized matmul, which moves logits by a few
tenths. This shows how much of a difference is that rounding and how much would be a bug.
"""
import numpy as np
from gguf import GGUFReader, quants


class Reference:
    def __init__(self, path):
        reader = GGUFReader(path)
        self.tensors = {t.name: t for t in reader.tensors}
        arch = reader.fields["general.architecture"].contents()
        get = lambda key, *absent: reader.fields[f"{arch}.{key}"].contents() if f"{arch}.{key}" in reader.fields else absent[0]
        self.interleaved = arch == "llama"
        self.layers, self.dim = get("block_count"), get("embedding_length")
        self.heads, self.kv = get("attention.head_count"), get("attention.head_count_kv")
        self.hd = get("attention.key_length", self.dim // self.heads)
        self.eps = get("attention.layer_norm_rms_epsilon")
        self.freqs = get("rope.freq_base") ** (-2 * np.arange(self.hd // 2) / self.hd)
        if "rope_freqs.weight" in self.tensors:
            self.freqs = self.freqs / self.weight("rope_freqs.weight")

    def weight(self, name, rows=slice(None), dtype=np.float64):
        t = self.tensors[name]
        return quants.dequantize(t.data[rows], t.tensor_type).astype(dtype)

    def project(self, name, x):
        y = x @ self.weight(name + ".weight", dtype=np.float32).T.astype(np.float64)
        return y + self.weight(name + ".bias") if name + ".bias" in self.tensors else y

    def norm(self, name, x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * self.weight(name + ".weight")

    def head_norm(self, name, x):
        return self.norm(name, x) if name + ".weight" in self.tensors else x

    def rotate(self, v, cos, sin):
        half = v.shape[-1] // 2
        a, b = (slice(0, None, 2), slice(1, None, 2)) if self.interleaved else (slice(0, half), slice(half, None))
        out = np.empty_like(v)
        out[..., a] = v[..., a] * cos - v[..., b] * sin
        out[..., b] = v[..., a] * sin + v[..., b] * cos
        return out

    def logits(self, ids):
        """Logits after the last token."""
        n, hd = len(ids), self.hd
        angle = np.arange(n)[:, None, None] * self.freqs
        cos, sin = np.cos(angle), np.sin(angle)
        x = self.weight("token_embd.weight", np.array(ids))
        future = np.triu(np.full((n, n), -np.inf), 1)
        for i in range(self.layers):
            h = self.norm(f"blk.{i}.attn_norm", x)
            q = self.head_norm(f"blk.{i}.attn_q_norm", self.project(f"blk.{i}.attn_q", h).reshape(n, self.heads, hd))
            k = self.head_norm(f"blk.{i}.attn_k_norm", self.project(f"blk.{i}.attn_k", h).reshape(n, self.kv, hd))
            q, k = self.rotate(q, cos, sin), self.rotate(k, cos, sin)
            v = self.project(f"blk.{i}.attn_v", h).reshape(n, self.kv, hd)
            k, v = (np.repeat(t, self.heads // self.kv, axis=1) for t in (k, v))
            s = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(hd) + future
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            x = x + self.project(f"blk.{i}.attn_output", np.einsum("hij,jhd->ihd", s, v).reshape(n, -1))
            h = self.norm(f"blk.{i}.ffn_norm", x)
            gate = self.project(f"blk.{i}.ffn_gate", h)
            x = x + self.project(f"blk.{i}.ffn_down", gate / (1 + np.exp(-gate)) * self.project(f"blk.{i}.ffn_up", h))
        last = self.norm("output_norm", x)[-1].astype(np.float32)
        name = "output.weight" if "output.weight" in self.tensors else "token_embd.weight"
        rows = self.tensors[name].data.shape[0]
        parts = [self.weight(name, slice(at, at + 16384), np.float32) @ last for at in range(0, rows, 16384)]
        return np.concatenate(parts)
