#!/usr/bin/env python3
"""Head-to-head CPU race between `bie` and external ASR engines.

Measures Phonon-2.5 / Parakeet TDT 0.6B v3, SpeedASR-v1-65M, and (for orientation
only, clearly marked as other models) Whisper Small on the same CPU, audio, and
normalizer. Alternates engines within each round (default 10 rounds) and reports
medians, middle-half ranges (P25-P75 IQR), per-round ratios vs `bie`, peak memory
(VmHWM MiB), cold-start CLI times, concurrent multi-clip throughput, and WER.

Standard library only in this driver; Python-based rivals run in isolated child
processes launched with `--python` so each rival has an exact process VmHWM.

------------------------------------------------------------------------------
Installing rivals (Linux x86-64, Python 3.10+, CMake, g++/clang++, git, curl)
------------------------------------------------------------------------------

1. Python venv for ORT / PyTorch / CTranslate2 / Fermion rivals:
   python3 -m venv env
   env/bin/pip install --upgrade pip
   env/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
       torch numpy soundfile kaldi-native-fbank onnxruntime sherpa-onnx \
       onnx-asr faster-whisper "fermion-research[speech]"

2. Phonon-2.5 (for `bie` and `fermion-research`, CC BY 4.0):
   mkdir -p models/phonon-2.5 && cd models/phonon-2.5
   curl -fLO https://huggingface.co/FermionResearch/Phonon-2.5/resolve/2af4bb8ccceb66a8ce06c4081bb968f1802c1e58/phonon-2.5.bps.tar.zst
   tar xf phonon-2.5.bps.tar.zst config.json model.fermion

3. sherpa-onnx Parakeet TDT 0.6B v3 INT8:
   curl -fLO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2
   tar xf sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2

4. onnx-asr Parakeet TDT 0.6B v3 INT8 (auto-downloads istupakov ONNX on first load):
   env/bin/python -c 'import onnx_asr; onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")'

5. parakeet.cpp (mudler/parakeet.cpp, native GGML + x86 ternary kernels):
   git clone --depth 1 --recursive https://github.com/mudler/parakeet.cpp.git
   cd parakeet.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DPARAKEET_BUILD_CLI=ON
   cmake --build build -j
   curl -fLO https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/main/phonon-2.5-packed.gguf
   curl -fLO https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/main/tdt-0.6b-v3-q8_0.gguf

6. SpeedASR-v1-65M (authors' PyTorch code, ONNX exports, and dynamic INT8 ONNX):
   git clone https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M models/SpeedASR-v1-65M
   # Optional INT8 encoder for sherpa-onnx (dynamic INT8 MatMul/Conv quantization):
   env/bin/python -c '
   from onnxruntime.quantization import quantize_dynamic, QuantType
   quantize_dynamic("models/SpeedASR-v1-65M/onnx/encoder-epoch-99-avg-1.onnx",
                    "models/SpeedASR-v1-65M/onnx/enc8.onnx", weight_type=QuantType.QUInt8)'

7. whisper.cpp (native GGML) & faster-whisper (auto-downloads CTranslate2 INT8):
   git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git
   cd whisper.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
   cmake --build build -j
   curl -fLO https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q8_0.bin
   curl -fLO https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q8_0.bin

------------------------------------------------------------------------------
Usage examples
------------------------------------------------------------------------------
  # Warm 10-round alternating race on 5s, 15s, 120s clips (8 threads; sherpa/mudler at best 4t):
  python3 bench/against_asr.py --mode warm --rounds 10 --threads 8 \\
      --engines bie-phonon,fermion-phonon,sherpa-parakeet:4,onnx-asr-parakeet,parakeet-cpp-phonon:4 \\
      --clips short.wav,med15.wav,long120.wav --out phonon_t8.json

  # Cold-start CLI race (10 rounds):
  python3 bench/against_asr.py --mode cold --rounds 10 --threads 8 \\
      --engines bie-phonon,parakeet-cpp-phonon:4,sherpa-parakeet:4,onnx-asr-parakeet,fermion-phonon \\
      --clips short.wav --out cold_phonon.json

  # Concurrent batch-8 / batch-16 throughput race:
  python3 bench/against_asr.py --mode batch --rounds 10 --threads 8 \\
      --engines bie-phonon,fermion-phonon,sherpa-parakeet,onnx-asr-parakeet,parakeet-cpp-phonon \\
      --batch-dir clips/batch8 --out batch8_phonon.json

  # WER evaluation over a JSON manifest:
  python3 bench/against_asr.py --mode wer --threads 8 --lang en \\
      --engines bie-phonon,fermion-phonon,sherpa-parakeet:4,onnx-asr-parakeet,parakeet-cpp-phonon:4 \\
      --manifest wer_en/manifest.json --out wer_en_phonon.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
import wave
from pathlib import Path
from typing import Any

import machine


# ---------------------------------------------------------------------------
# Statistics helpers (median + middle-half IQR P25..P75)
# ---------------------------------------------------------------------------

def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"median": 0.0, "p25": 0.0, "p75": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "median": statistics.median(xs),
        "p25": percentile(xs, 0.25),
        "p75": percentile(xs, 0.75),
        "min": min(xs),
        "max": max(xs),
        "n": len(xs),
    }


def wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def proc_vmhwm_mib(pid: int) -> float:
    try:
        text = Path(f"/proc/{machine.worker(pid)}/status").read_text()
        m = re.search(r"VmHWM:\s+(\d+)\s+kB", text)
        if m:
            return int(m.group(1)) / 1024.0
    except OSError:
        pass
    return 0.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Unified text normalizer & WER scorer (single normalizer for all engines)
# ---------------------------------------------------------------------------

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_EN_EQUIV = {
    "mr": "mister", "mrs": "missus", "ms": "miss", "dr": "doctor", "st": "saint",
    "ok": "okay", "alright": "all right", "cannot": "can not",
    "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "colour": "color", "favour": "favor", "honour": "honor", "labour": "labor",
    "neighbour": "neighbor", "behaviour": "behavior", "centre": "center",
    "theatre": "theater", "realise": "realize", "realised": "realized",
    "grey": "gray", "travelling": "traveling", "travelled": "traveled",
    "cancelled": "canceled", "defence": "defense", "offence": "offense",
}
_EN_CONTRACTIONS = {
    "ain't": "is not", "aren't": "are not", "can't": "can not", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "he'd": "he would", "he'll": "he will",
    "he's": "he is", "i'd": "i would", "i'll": "i will", "i'm": "i am", "i've": "i have",
    "isn't": "is not", "it'd": "it would", "it'll": "it will", "it's": "it is",
    "let's": "let us", "mightn't": "might not", "mustn't": "must not", "shan't": "shall not",
    "she'd": "she would", "she'll": "she will", "she's": "she is", "shouldn't": "should not",
    "that's": "that is", "there's": "there is", "they'd": "they would", "they'll": "they will",
    "they're": "they are", "they've": "they have", "wasn't": "was not", "we'd": "we would",
    "we'll": "we will", "we're": "we are", "we've": "we have", "weren't": "were not",
    "what's": "what is", "where's": "where is", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will",
    "you're": "you are", "you've": "you have",
}


def _spell_int(n: int) -> list[str]:
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (_spell_int(n % 100) if n % 100 else [])
    if n < 10000:
        return _spell_int(n // 1000) + ["thousand"] + (_spell_int(n % 1000) if n % 1000 else [])
    return [str(n)]


def normalize_words(text: str, lang: str = "en") -> list[str]:
    text = unicodedata.normalize("NFC", text or "")
    # Strip any residual VoiceA/special bracket tags if present
    text = re.sub(r"<[^>]+>", " ", text)
    if lang == "en":
        text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("-", " ")
        # Remove commas inside numbers (e.g., 1,200 -> 1200)
        text = re.sub(r"(?<=\d),(?=\d)", "", text)
        raw = re.findall(r"[a-z0-9']+", text)
        out: list[str] = []
        for tok in raw:
            tok = tok.strip("'")
            if not tok:
                continue
            if tok in _EN_CONTRACTIONS:
                out.extend(_EN_CONTRACTIONS[tok].split())
                continue
            if tok.endswith("'s") and len(tok) > 2:
                base = tok[:-2]
                out.append(_EN_EQUIV.get(base, base))
                out.append("s")
                continue
            if tok.isdigit():
                val = int(tok)
                if val < 10000:
                    out.extend(_spell_int(val))
                else:
                    out.append(tok)
                continue
            mapped = _EN_EQUIV.get(tok, tok)
            out.extend(mapped.split())
        return out
    # Multilingual (German, French, etc.): Unicode NFC, casefold, alphanumeric runs
    folded = text.casefold().replace("\u2019", "'").replace("-", " ")
    return [w for w in re.findall(r"[^\W_]+", folded, flags=re.UNICODE) if w]


def levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


# ---------------------------------------------------------------------------
# Embedded Python worker script (runs inside `--python` venv as isolated child)
# ---------------------------------------------------------------------------

PYTHON_WORKER_CODE = r'''
import json, os, re, sys, time, types
from pathlib import Path

cfg = json.loads(sys.argv[1])
kind = cfg["kind"]
threads = int(cfg["threads"])
lang = cfg.get("lang", "en")

# Set thread env vars before importing heavy libraries
os.environ["OMP_NUM_THREADS"] = str(threads)
os.environ["MKL_NUM_THREADS"] = str(threads)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["FERMION_CPU_THREADS"] = str(threads)

import numpy as np
import soundfile as sf

def restore_voicea(text):
    text = text.replace("\u2581", " ").strip()
    # Apply VoiceA <cap> and punctuation tokens identically to SpeedASR
    tokens = text.split()
    out = []
    for tok in tokens:
        cap = False
        punct = ""
        m = re.match(r"^(.*?)(<cap>)?(<[.,?!]>)?$", tok)
        if m:
            word, c, p = m.group(1), m.group(2), m.group(3)
            if c:
                word = word[:1].upper() + word[1:]
            if p:
                punct = p[1:-1]
            tok = word + punct
        tok = re.sub(r"<cap>", "", tok)
        tok = re.sub(r"<([.,?!])>", r"\1", tok)
        out.append(tok)
    return " ".join(out).strip()

def read_wav(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr)

def chunk_audio(x, sr, max_sec=20.0):
    max_n = int(round(max_sec * sr))
    if len(x) <= max_n:
        return [x]
    chunks = []
    pos = 0
    while pos < len(x):
        end = min(pos + max_n, len(x))
        chunks.append(x[pos:end])
        pos = end
    return chunks

if kind == "sherpa-parakeet":
    import sherpa_onnx
    d = Path(cfg["model_dir"])
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"),
        joiner=str(d / "joiner.int8.onnx"),
        tokens=str(d / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=threads,
        provider="cpu",
        decoding_method="greedy_search",
    )
    def run_one(path):
        x, sr = read_wav(path)
        s = rec.create_stream()
        s.accept_waveform(sr, x)
        rec.decode_stream(s)
        return s.result.text.strip()
    def run_batch(paths):
        streams = []
        for p in paths:
            x, sr = read_wav(p)
            s = rec.create_stream()
            s.accept_waveform(sr, x)
            streams.append(s)
        rec.decode_streams(streams)
        return [s.result.text.strip() for s in streams]

elif kind == "sherpa-speedasr":
    import sherpa_onnx
    d = Path(cfg["model_dir"])
    enc = cfg.get("encoder_file") or str(d / "enc8.onnx")
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=enc,
        decoder=str(d / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(d / "joiner-epoch-99-avg-1.onnx"),
        tokens=str(d / "tokens.txt"),
        num_threads=threads,
        provider="cpu",
        decoding_method="greedy_search",
    )
    def run_one(path):
        x, sr = read_wav(path)
        parts = chunk_audio(x, sr, 20.0)
        if len(parts) == 1:
            s = rec.create_stream()
            s.accept_waveform(sr, parts[0])
            rec.decode_stream(s)
            return restore_voicea(s.result.text)
        streams = []
        for ch in parts:
            s = rec.create_stream()
            s.accept_waveform(sr, ch)
            streams.append(s)
        rec.decode_streams(streams)
        return " ".join(restore_voicea(s.result.text) for s in streams if s.result.text.strip()).strip()
    def run_batch(paths):
        streams = []
        counts = []
        for p in paths:
            x, sr = read_wav(p)
            parts = chunk_audio(x, sr, 20.0)
            counts.append(len(parts))
            for ch in parts:
                s = rec.create_stream()
                s.accept_waveform(sr, ch)
                streams.append(s)
        rec.decode_streams(streams)
        out = []
        idx = 0
        for c in counts:
            txt = " ".join(restore_voicea(streams[idx + j].result.text) for j in range(c))
            out.append(txt.strip())
            idx += c
        return out

elif kind == "onnx-asr-parakeet":
    import onnxruntime as ort
    import onnx_asr
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        quantization="int8",
        providers=["CPUExecutionProvider"],
        sess_options=so,
    )
    def run_one(path):
        x, sr = read_wav(path)
        res = model.recognize(x, sample_rate=sr)
        return (res if isinstance(res, str) else str(res)).strip()
    def run_batch(paths):
        waves = []
        sr0 = 16000
        for p in paths:
            x, sr = read_wav(p)
            sr0 = sr
            waves.append(x)
        res = model.recognize(waves, sample_rate=sr0)
        return [r.strip() for r in res]

elif kind == "fermion-phonon":
    for p in cfg.get("extra_sys_path", []):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import fermion
    sp = fermion.load_speech(cfg["model_dir"])
    def _txt(res):
        if isinstance(res, tuple):
            return str(res[0]).strip()
        return str(res).strip()
    def run_one(path):
        x, sr = read_wav(path)
        return _txt(sp.transcribe_array(x))
    def run_batch(paths):
        # Fermion CPU speech model handles one utterance per call; run sequentially
        # (internal OpenMP/C++ kernels already use `FERMION_CPU_THREADS`).
        return [run_one(p) for p in paths]

elif kind in ("speedasr-pytorch", "speedasr-pytorch-greedy"):
    import torch
    import torch.nn.functional as F
    import kaldi_native_fbank as knf

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    # Pure-PyTorch / kaldi-native-fbank shims for kaldifeat and k2.RaggedTensor
    # (exact mathematical equivalent so authors' inference.py runs unmodified on CPU)
    class _FbankShim:
        def __init__(self, opts):
            self.opts = opts
        def __call__(self, waves):
            out = []
            for w in waves:
                o = knf.FbankOptions()
                o.frame_opts.dither = 0.0
                o.frame_opts.snip_edges = False
                o.frame_opts.samp_freq = self.opts.frame_opts.samp_freq
                o.mel_opts.num_bins = self.opts.mel_opts.num_bins
                o.mel_opts.high_freq = self.opts.mel_opts.high_freq
                fb = knf.OnlineFbank(o)
                fb.accept_waveform(self.opts.frame_opts.samp_freq, w.cpu().numpy().tolist())
                fb.input_finished()
                frames = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)], axis=0).astype(np.float32)
                out.append(torch.from_numpy(frames))
            return out
    kf = types.ModuleType("kaldifeat")
    class _FO:
        def __init__(self):
            self.device = None
            self.frame_opts = types.SimpleNamespace(dither=0, snip_edges=False, samp_freq=16000)
            self.mel_opts = types.SimpleNamespace(num_bins=80, high_freq=-400)
    kf.FbankOptions = _FO
    kf.Fbank = _FbankShim
    sys.modules["kaldifeat"] = kf

    class _RaggedShape:
        def __init__(self, splits):
            self._splits = splits.to(torch.int64)
            lens = self._splits[1:] - self._splits[:-1]
            self._ids = torch.repeat_interleave(torch.arange(len(lens), dtype=torch.int64), lens)
        def to(self, device):
            return self
        def row_splits(self, axis):
            return self._splits
        def row_ids(self, axis):
            return self._ids
    class _RaggedSlice:
        def __init__(self, vals):
            self.vals = vals
        def topk(self, k):
            return torch.topk(self.vals, min(k, self.vals.numel()))
    class _RaggedTensor:
        def __init__(self, shape, value):
            self.shape = shape
            self.value = value
        def __getitem__(self, i):
            s = self.shape.row_splits(1)
            return _RaggedSlice(self.value[int(s[i]):int(s[i + 1])])
    k2m = types.ModuleType("k2")
    k2m.RaggedShape = _RaggedShape
    k2m.RaggedTensor = _RaggedTensor
    k2m.ragged = types.SimpleNamespace(
        create_ragged_shape2=lambda row_splits, cached_tot_size=None: _RaggedShape(row_splits)
    )
    k2m.swoosh_r_forward = lambda x: F.softplus(x - 1.0) - 0.08 * x - 0.313261687
    k2m.swoosh_l_forward = lambda x: F.softplus(x - 4.0) - 0.08 * x - 0.035
    k2m.swoosh_r_forward_in_place = k2m.swoosh_r_forward
    k2m.swoosh_l_forward_in_place = k2m.swoosh_l_forward
    sys.modules["k2"] = k2m

    ref_root = cfg["ref_root"]
    if ref_root not in sys.path:
        sys.path.insert(0, ref_root)
    from ref.inference import SpeedASR

    d = Path(cfg["model_dir"])
    asr = SpeedASR(
        str(d / "pretrained.pt"),
        str(d / "tokens.txt"),
        str(d / "model_config.json"),
        device="cpu",
    )
    if kind == "speedasr-pytorch-greedy":
        asr.beam_size = 1

    def run_one(path):
        x, sr = read_wav(path)
        return asr.transcribe_batch([x], sample_rate=sr)[0].strip()
    def run_batch(paths):
        waves = []
        sr0 = 16000
        for p in paths:
            x, sr = read_wav(p)
            sr0 = sr
            waves.append(x)
        return [t.strip() for t in asr.transcribe_batch(waves, sample_rate=sr0)]

elif kind == "faster-whisper":
    import faster_whisper
    model_name = cfg.get("fw_model", "small.en")
    num_workers = int(cfg.get("num_workers", 1))
    fw_threads = max(1, threads // num_workers)
    model = faster_whisper.WhisperModel(
        model_name, device="cpu", compute_type="int8",
        cpu_threads=fw_threads, num_workers=num_workers,
    )
    fw_lang = None if lang in ("", "auto") else lang
    def run_one(path):
        x, sr = read_wav(path)
        segs, _ = model.transcribe(x, beam_size=1, language=fw_lang, condition_on_previous_text=False)
        return "".join(s.text for s in segs).strip()
    def run_batch(paths):
        if num_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=num_workers) as ex:
                return list(ex.map(run_one, paths))
        return [run_one(p) for p in paths]

else:
    raise SystemExit(f"unknown worker kind: {kind}")

# A cold start: one recording, then the end
if cfg.get("once"):
    print(run_one(cfg["once"]))
    raise SystemExit

# Signal ready
print(json.dumps({"ready": True, "pid": os.getpid()}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "quit":
        break
    paths = req["paths"]
    t0 = time.perf_counter()
    if len(paths) == 1 and not req.get("force_batch"):
        texts = [run_one(paths[0])]
    else:
        texts = run_batch(paths)
    dt = time.perf_counter() - t0
    print(json.dumps({"texts": texts, "elapsed_s": dt}), flush=True)
'''


# ---------------------------------------------------------------------------
# Engine wrappers (HTTP server engines & persistent Python worker engines)
# ---------------------------------------------------------------------------

def post_multipart(port: int, endpoint: str, wav_bytes: bytes, fields: tuple[tuple[str, str], ...] = ()) -> str:
    boundary = "5b1e6e0c9a"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'.encode()
        + wav_bytes
        + f"\r\n--{boundary}--\r\n".encode()
    )
    body = b"".join(parts)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("POST", endpoint, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from :{port}{endpoint}: {raw[:300]!r}")
        data = json.loads(raw)
        return data.get("text", "").strip()
    finally:
        conn.close()


class EngineRunner:
    def __init__(self, spec: str, args: argparse.Namespace, batch_mode: bool = False):
        # spec format: "name" or "name:threads" or "name:threads:concurrency"
        parts = spec.split(":")
        self.name = parts[0]
        self.threads = int(parts[1]) if len(parts) >= 2 and parts[1] else args.threads
        self.concurrency = int(parts[2]) if len(parts) >= 3 and parts[2] else 0
        self.label = spec
        self.args = args
        self.batch_mode = batch_mode
        self.proc: subprocess.Popen | None = None
        self.port: int = 0
        self.endpoint: str = "/v1/audio/transcriptions"
        self.extra_fields: tuple[tuple[str, str], ...] = ()
        self._is_worker = False
        self._log = None

    def start(self) -> None:
        a = self.args
        t = self.threads
        if self.name in ("bie-phonon", "bie-speedasr"):
            mdir = a.phonon_dir if self.name == "bie-phonon" else a.speedasr_dir
            self.port = free_port()
            cmd = [a.bie, "serve", "--asr", mdir, "--port", str(self.port), "--threads", str(t)]
            self._start_http(cmd, "/health")
        elif self.name in ("parakeet-cpp-phonon", "parakeet-cpp-v3"):
            model = a.parakeet_cpp_phonon if self.name == "parakeet-cpp-phonon" else a.parakeet_cpp_v3
            self.port = free_port()
            conc = self.concurrency if self.concurrency > 0 else (t if self.batch_mode else 1)
            th = max(1, t // conc) if self.batch_mode and self.concurrency == 0 else t
            if self.concurrency > 0:
                th = t
            cmd = [
                a.parakeet_cpp_server, "--model", model,
                "--host", "127.0.0.1", "--port", str(self.port),
                "--threads", str(th), "--concurrency", str(conc),
            ]
            self._start_http(cmd, "/health")
        elif self.name == "whisper-cpp":
            model = a.whisper_cpp_multi if a.lang not in ("en", "") else a.whisper_cpp_en
            self.port = free_port()
            self.endpoint = "/inference"
            self.extra_fields = (("response_format", "json"), ("temperature", "0.0"))
            lang_arg = a.lang if a.lang else "en"
            cmd = [
                a.whisper_cpp_server, "-m", model,
                "--host", "127.0.0.1", "--port", str(self.port),
                "-t", str(t), "-bo", "1", "-bs", "1", "-l", lang_arg, "-nt",
            ]
            if self.batch_mode and t >= 4:
                # whisper-server supports -p (processors) for parallel decoding of audio,
                # or concurrent HTTP requests are serialized by whisper-server.
                pass
            self._start_http(cmd, "/health")
        else:
            self._is_worker = True
            cfg: dict[str, Any] = {"kind": self.name, "threads": t, "lang": a.lang}
            if self.name == "sherpa-parakeet":
                cfg["model_dir"] = a.sherpa_parakeet_dir
            elif self.name == "sherpa-speedasr":
                cfg["model_dir"] = a.sherpa_speedasr_dir
            elif self.name == "fermion-phonon":
                cfg["model_dir"] = a.phonon_dir
                cfg["extra_sys_path"] = [p for p in a.fermion_pythonpath.split(":") if p]
            elif self.name in ("speedasr-pytorch", "speedasr-pytorch-greedy"):
                cfg["model_dir"] = a.speedasr_dir
                cfg["ref_root"] = a.speedasr_ref_root
            elif self.name == "faster-whisper":
                cfg["fw_model"] = a.fw_model_multi if a.lang not in ("en", "") else a.fw_model_en
                cfg["num_workers"] = self.concurrency if self.concurrency > 0 else (min(4, t) if self.batch_mode else 1)
            self._log = tempfile.TemporaryFile("w+")
            self.proc = subprocess.Popen(
                [a.python, "-c", PYTHON_WORKER_CODE, json.dumps(cfg)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True,
            )
            line = self.proc.stdout.readline()
            if not line:
                self._log.seek(0)
                raise RuntimeError(f"Worker {self.label} failed to start:\n{self._log.read()[-2000:]}")
            info = json.loads(line)
            if not info.get("ready"):
                raise RuntimeError(f"Worker {self.label} bad ready msg: {info}")

    def _start_http(self, cmd: list[str], health: str) -> None:
        self._log = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=self._log)
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log.seek(0)
                raise RuntimeError(f"Server {self.label} exited early:\n{self._log.read()[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{health}", timeout=2):
                    return
            except OSError:
                time.sleep(0.05)
        self._log.seek(0)
        raise RuntimeError(f"Server {self.label} timed out:\n{self._log.read()[-2000:]}")

    def transcribe(self, paths: list[str], wav_cache: dict[str, bytes]) -> tuple[list[str], float]:
        if self._is_worker:
            assert self.proc and self.proc.stdin and self.proc.stdout
            t0 = time.perf_counter()
            self.proc.stdin.write(json.dumps({"cmd": "run", "paths": paths}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                self._log.seek(0)
                raise RuntimeError(f"Worker {self.label} crashed:\n{self._log.read()[-2000:]}")
            resp = json.loads(line)
            wall = time.perf_counter() - t0
            return resp["texts"], resp.get("elapsed_s", wall)
        # HTTP server engine
        t0 = time.perf_counter()
        if len(paths) == 1:
            txt = post_multipart(self.port, self.endpoint, wav_cache[paths[0]], self.extra_fields)
            return [txt], time.perf_counter() - t0
        results: list[str] = [""] * len(paths)
        def _req(idx_path: tuple[int, str]) -> None:
            idx, p = idx_path
            results[idx] = post_multipart(self.port, self.endpoint, wav_cache[p], self.extra_fields)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(paths)) as ex:
            list(ex.map(_req, enumerate(paths)))
        return results, time.perf_counter() - t0

    def peak_mib(self) -> float:
        return proc_vmhwm_mib(self.proc.pid) if self.proc else 0.0

    def stop(self) -> None:
        if not self.proc:
            return
        try:
            if self._is_worker and self.proc.stdin:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc = None
            if self._log:
                self._log.close()
                self._log = None


# ---------------------------------------------------------------------------
# Cold-start CLI runner
# ---------------------------------------------------------------------------

def cold_command(spec: str, wav_path: str, args: argparse.Namespace) -> list[str]:
    parts = spec.split(":")
    name = parts[0]
    t = int(parts[1]) if len(parts) >= 2 and parts[1] else args.threads
    if name == "bie-phonon":
        return [args.bie, "transcribe", args.phonon_dir, wav_path, "--threads", str(t)]
    if name == "bie-speedasr":
        return [args.bie, "transcribe", args.speedasr_dir, wav_path, "--threads", str(t)]
    if name == "parakeet-cpp-phonon":
        return [args.parakeet_cpp_cli, "transcribe", "--model", args.parakeet_cpp_phonon, "--input", wav_path, "--threads", str(t)]
    if name == "parakeet-cpp-v3":
        return [args.parakeet_cpp_cli, "transcribe", "--model", args.parakeet_cpp_v3, "--input", wav_path, "--threads", str(t)]
    if name == "whisper-cpp-parakeet":
        return [args.whisper_cpp_parakeet_cli, "-m", args.whisper_cpp_parakeet_model, "-f", wav_path, "-t", str(t), "-np"]
    if name == "whisper-cpp":
        model = args.whisper_cpp_multi if args.lang not in ("en", "") else args.whisper_cpp_en
        return [args.whisper_cpp_cli, "-m", model, "-f", wav_path, "-t", str(t), "-bo", "1", "-bs", "1", "-l", args.lang or "en", "-nt", "-np"]
    cfg: dict[str, Any] = {"kind": name, "threads": t, "lang": args.lang, "once": wav_path}
    if name == "sherpa-parakeet":
        cfg["model_dir"] = args.sherpa_parakeet_dir
    elif name == "sherpa-speedasr":
        cfg["model_dir"] = args.sherpa_speedasr_dir
    elif name == "fermion-phonon":
        cfg["model_dir"] = args.phonon_dir
        cfg["extra_sys_path"] = [p for p in args.fermion_pythonpath.split(":") if p]
    elif name in ("speedasr-pytorch", "speedasr-pytorch-greedy"):
        cfg["model_dir"] = args.speedasr_dir
        cfg["ref_root"] = args.speedasr_ref_root
    elif name == "faster-whisper":
        cfg["fw_model"] = args.fw_model_multi if args.lang not in ("en", "") else args.fw_model_en
    return [args.python, "-c", PYTHON_WORKER_CODE, json.dumps(cfg)]


def run_cold_once(cmd: list[str]) -> tuple[float, float, str]:
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, status, rusage = os.wait4(p.pid, 0)
    wall = time.perf_counter() - t0
    out = p.stdout.read().decode("utf-8", errors="replace").strip() if p.stdout else ""
    err = p.stderr.read().decode("utf-8", errors="replace").strip() if p.stderr else ""
    if status != 0:
        raise RuntimeError(f"Cold cmd failed (rc={status}): {' '.join(cmd[:4])}\n{err[-1000:]}")
    rss_mib = rusage.ru_maxrss / 1024.0
    return wall, rss_mib, out


# ---------------------------------------------------------------------------
# Race modes
# ---------------------------------------------------------------------------

def run_warm_race(args: argparse.Namespace) -> dict[str, Any]:
    specs = [s.strip() for s in args.engines.split(",") if s.strip()]
    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    durs = {c: wav_duration(c) for c in clips}
    wav_cache = {c: Path(c).read_bytes() for c in clips}
    runners = [EngineRunner(s, args, batch_mode=False) for s in specs]
    results: dict[str, Any] = {
        "mode": "warm",
        "rounds": args.rounds,
        "threads_default": args.threads,
        "clips": {os.path.basename(c): round(durs[c], 4) for c in clips},
        "engines": {},
    }
    try:
        for r in runners:
            r.start()
        # Warmup: one pass of each clip on each engine
        for r in runners:
            for c in clips:
                r.transcribe([c], wav_cache)
        times: dict[str, dict[str, list[float]]] = {r.label: {c: [] for c in clips} for r in runners}
        sample_texts: dict[str, dict[str, str]] = {r.label: {} for r in runners}

        for rnd in range(args.rounds):
            order = runners if rnd % 2 == 0 else list(reversed(runners))
            for c in clips:
                for r in order:
                    texts, dt = r.transcribe([c], wav_cache)
                    times[r.label][c].append(dt)
                    if c not in sample_texts[r.label]:
                        sample_texts[r.label][c] = texts[0]

        base_label = runners[0].label
        for r in runners:
            peak = r.peak_mib()
            clip_stats = {}
            for c in clips:
                ts = times[r.label][c]
                ms = [t * 1000.0 for t in ts]
                xrt = [durs[c] / t for t in ts]
                ratio = [t / b for t, b in zip(ts, times[base_label][c])]
                clip_stats[os.path.basename(c)] = {
                    "duration_s": round(durs[c], 4),
                    "ms": summarize(ms),
                    "xrt": summarize(xrt),
                    "ratio_vs_first": summarize(ratio),
                    "raw_ms": [round(v, 2) for v in ms],
                    "text_preview": sample_texts[r.label][c][:100],
                }
            results["engines"][r.label] = {
                "threads": r.threads,
                "peak_mib": round(peak, 1),
                "clips": clip_stats,
            }
    finally:
        for r in runners:
            r.stop()
    print_warm_table(results, base_label=specs[0])
    return results


def run_batch_race(args: argparse.Namespace) -> dict[str, Any]:
    specs = [s.strip() for s in args.engines.split(",") if s.strip()]
    batch_paths = sorted(str(p) for p in Path(args.batch_dir).glob("*.wav"))
    if not batch_paths:
        raise SystemExit(f"No WAV files in {args.batch_dir}")
    total_dur = sum(wav_duration(p) for p in batch_paths)
    wav_cache = {p: Path(p).read_bytes() for p in batch_paths}
    runners = [EngineRunner(s, args, batch_mode=True) for s in specs]
    results: dict[str, Any] = {
        "mode": "batch",
        "rounds": args.rounds,
        "threads_default": args.threads,
        "batch_count": len(batch_paths),
        "total_audio_s": round(total_dur, 4),
        "engines": {},
    }
    try:
        for r in runners:
            r.start()
        for r in runners:
            r.transcribe(batch_paths, wav_cache)
        times: dict[str, list[float]] = {r.label: [] for r in runners}
        word_counts: dict[str, int] = {}
        for rnd in range(args.rounds):
            order = runners if rnd % 2 == 0 else list(reversed(runners))
            for r in order:
                texts, dt = r.transcribe(batch_paths, wav_cache)
                times[r.label].append(dt)
                word_counts[r.label] = sum(len(t.split()) for t in texts)
        base_label = runners[0].label
        for r in runners:
            ts = times[r.label]
            ms = [t * 1000.0 for t in ts]
            xrt = [total_dur / t for t in ts]
            ratio = [t / b for t, b in zip(ts, times[base_label])]
            results["engines"][r.label] = {
                "threads": r.threads,
                "concurrency": r.concurrency,
                "peak_mib": round(r.peak_mib(), 1),
                "words": word_counts[r.label],
                "ms": summarize(ms),
                "xrt": summarize(xrt),
                "ratio_vs_first": summarize(ratio),
                "raw_ms": [round(v, 2) for v in ms],
            }
    finally:
        for r in runners:
            r.stop()
    print_batch_table(results, base_label=specs[0])
    return results


def run_cold_race(args: argparse.Namespace) -> dict[str, Any]:
    specs = [s.strip() for s in args.engines.split(",") if s.strip()]
    wav_path = args.clips.split(",")[0].strip()
    dur = wav_duration(wav_path)
    # Warm OS page cache once per engine before timing
    for s in specs:
        run_cold_once(cold_command(s, wav_path, args))
    times: dict[str, list[float]] = {s: [] for s in specs}
    rss: dict[str, list[float]] = {s: [] for s in specs}
    previews: dict[str, str] = {}
    for rnd in range(args.rounds):
        order = specs if rnd % 2 == 0 else list(reversed(specs))
        for s in order:
            wall, mem, out = run_cold_once(cold_command(s, wav_path, args))
            times[s].append(wall)
            rss[s].append(mem)
            previews.setdefault(s, out[:100])
    base = specs[0]
    results: dict[str, Any] = {
        "mode": "cold",
        "rounds": args.rounds,
        "threads_default": args.threads,
        "clip": os.path.basename(wav_path),
        "duration_s": round(dur, 4),
        "engines": {},
    }
    for s in specs:
        ms = [t * 1000.0 for t in times[s]]
        xrt = [dur / t for t in times[s]]
        ratio = [t / b for t, b in zip(times[s], times[base])]
        results["engines"][s] = {
            "ms": summarize(ms),
            "xrt": summarize(xrt),
            "ratio_vs_first": summarize(ratio),
            "peak_mib": round(max(rss[s]), 1),
            "raw_ms": [round(v, 2) for v in ms],
            "text_preview": previews[s],
        }
    print(f"\n=== COLD START ({os.path.basename(wav_path)}, {dur:.2f}s, {args.rounds} rounds) ===")
    print(f"{'Engine':28} {'Median ms (IQR)':24} {'xRT':8} {'Ratio vs ' + base:18} {'Peak MiB':8}")
    for s in specs:
        e = results["engines"][s]
        m = e["ms"]
        rt = e["ratio_vs_first"]
        print(
            f"{s:28} {m['median']:7.1f} ({m['p25']:6.1f}-{m['p75']:6.1f}) "
            f"{e['xrt']['median']:7.1f}x {rt['median']:5.2f}x ({rt['p25']:.2f}-{rt['p75']:.2f}) "
            f"{e['peak_mib']:7.1f}"
        )
    return results


def run_wer_eval(args: argparse.Namespace) -> dict[str, Any]:
    specs = [s.strip() for s in args.engines.split(",") if s.strip()]
    manifest = json.loads(Path(args.manifest).read_text())
    if args.limit > 0:
        manifest = manifest[: args.limit]
    total_dur = sum(float(e["duration"]) for e in manifest)
    wav_cache = {e["path"]: Path(e["path"]).read_bytes() for e in manifest}
    refs_norm = [normalize_words(e["ref"], args.lang) for e in manifest]
    total_ref_words = sum(len(w) for w in refs_norm)
    results: dict[str, Any] = {
        "mode": "wer",
        "lang": args.lang,
        "clips": len(manifest),
        "total_audio_s": round(total_dur, 2),
        "total_ref_words": total_ref_words,
        "engines": {},
    }
    print(f"\n=== WER EVAL ({args.lang}, {len(manifest)} clips, {total_dur:.1f}s, {total_ref_words} ref words) ===")
    print(f"{'Engine':28} {'WER %':8} {'Edits':10} {'Time s':8} {'xRT':8} {'Peak MiB':8}")
    for s in specs:
        runner = EngineRunner(s, args, batch_mode=False)
        try:
            runner.start()
            # Warmup on first clip
            runner.transcribe([manifest[0]["path"]], wav_cache)
            hyps: list[str] = []
            t0 = time.perf_counter()
            for entry in manifest:
                txts, _ = runner.transcribe([entry["path"]], wav_cache)
                hyps.append(txts[0])
            wall = time.perf_counter() - t0
            edits = 0
            per_clip_edits = []
            for ref_w, hyp in zip(refs_norm, hyps):
                hw = normalize_words(hyp, args.lang)
                ed = levenshtein(hw, ref_w)
                edits += ed
                per_clip_edits.append(ed)
            wer = 100.0 * edits / max(1, total_ref_words)
            peak = runner.peak_mib()
            results["engines"][s] = {
                "wer_pct": round(wer, 3),
                "edits": edits,
                "ref_words": total_ref_words,
                "wall_s": round(wall, 2),
                "xrt": round(total_dur / wall, 2),
                "peak_mib": round(peak, 1),
                "per_clip_edits": per_clip_edits,
            }
            print(f"{s:28} {wer:7.2f}% {edits:4d}/{total_ref_words:<5d} {wall:7.2f}s {total_dur / wall:7.1f}x {peak:7.1f}", flush=True)
        finally:
            runner.stop()
    return results


def print_warm_table(results: dict[str, Any], base_label: str) -> None:
    print(f"\n=== WARM RACE ({results['rounds']} alternating rounds, base={base_label}) ===")
    for cname, dur in results["clips"].items():
        print(f"\nClip: {cname} ({dur:.2f}s)")
        print(f"{'Engine':28} {'Median ms (IQR)':24} {'xRT (IQR)':22} {'Ratio vs base':18} {'Peak MiB':8}")
        for label, edata in results["engines"].items():
            c = edata["clips"][cname]
            m, x, rt = c["ms"], c["xrt"], c["ratio_vs_first"]
            print(
                f"{label:28} {m['median']:7.1f} ({m['p25']:6.1f}-{m['p75']:6.1f}) "
                f"{x['median']:6.1f}x ({x['p25']:5.1f}-{x['p75']:5.1f}) "
                f"{rt['median']:5.2f}x ({rt['p25']:.2f}-{rt['p75']:.2f}) "
                f"{edata['peak_mib']:7.1f}"
            )


def print_batch_table(results: dict[str, Any], base_label: str) -> None:
    print(f"\n=== BATCH RACE ({results['batch_count']} clips, {results['total_audio_s']:.1f}s total, {results['rounds']} rounds) ===")
    print(f"{'Engine':28} {'Median ms (IQR)':24} {'xRT (IQR)':22} {'Ratio vs base':18} {'Peak MiB':8}")
    for label, e in results["engines"].items():
        m, x, rt = e["ms"], e["xrt"], e["ratio_vs_first"]
        print(
            f"{label:28} {m['median']:7.1f} ({m['p25']:6.1f}-{m['p75']:6.1f}) "
            f"{x['median']:6.1f}x ({x['p25']:5.1f}-{x['p75']:5.1f}) "
            f"{rt['median']:5.2f}x ({rt['p25']:.2f}-{rt['p75']:.2f}) "
            f"{e['peak_mib']:7.1f}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("warm", "batch", "cold", "wer"), required=True)
    p.add_argument("--engines", required=True, help="Comma-separated engine specs: name[:threads[:concurrency]]")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--clips", default="", help="Comma-separated WAV paths for warm/cold modes")
    p.add_argument("--batch-dir", default="", help="Directory of WAV files for batch mode")
    p.add_argument("--manifest", default="", help="JSON manifest for wer mode")
    p.add_argument("--lang", default="en", help="Language code for WER normalization and Whisper (en, de, fr)")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on manifest clips for WER")
    p.add_argument("--out", default="", help="Write JSON results to this path")

    # Configurable binary / model paths (defaults work with standard layout)
    p.add_argument("--bie", default="./bie")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--phonon-dir", default="models/phonon-2.5")
    p.add_argument("--speedasr-dir", default="models/SpeedASR-v1-65M")
    p.add_argument("--speedasr-ref-root", default="models/SpeedASR-v1-65M")
    p.add_argument("--sherpa-parakeet-dir", default="models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
    p.add_argument("--sherpa-speedasr-dir", default="models/SpeedASR-v1-65M/onnx")
    p.add_argument("--fermion-pythonpath", default="")
    p.add_argument("--parakeet-cpp-cli", default="parakeet.cpp/build/examples/cli/parakeet-cli")
    p.add_argument("--parakeet-cpp-server", default="parakeet.cpp/build/examples/server/parakeet-server")
    p.add_argument("--parakeet-cpp-phonon", default="models/phonon-2.5-packed.gguf")
    p.add_argument("--parakeet-cpp-v3", default="models/tdt-0.6b-v3-q8_0.gguf")
    p.add_argument("--whisper-cpp-cli", default="whisper.cpp/build/bin/whisper-cli")
    p.add_argument("--whisper-cpp-server", default="whisper.cpp/build/bin/whisper-server")
    p.add_argument("--whisper-cpp-en", default="models/ggml-small.en-q8_0.bin")
    p.add_argument("--whisper-cpp-multi", default="models/ggml-small-q8_0.bin")
    p.add_argument("--whisper-cpp-parakeet-cli", default="whisper.cpp/build/bin/parakeet-cli")
    p.add_argument("--whisper-cpp-parakeet-model", default="models/ggml-parakeet-tdt-0.6b-v3-q4_k.bin")
    p.add_argument("--fw-model-en", default="small.en")
    p.add_argument("--fw-model-multi", default="small")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "warm":
        res = run_warm_race(args)
    elif args.mode == "batch":
        res = run_batch_race(args)
    elif args.mode == "cold":
        res = run_cold_race(args)
    else:
        res = run_wer_eval(args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
