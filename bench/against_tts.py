#!/usr/bin/env python3
r"""CPU speech races on Linux. Run from the repo root, with local model files.

  python bench/against_tts.py --root models --bie ./bie --ggml qwentts.cpp/build \
      --out results bie-q8 ggml-q8 bie-q4 ggml-q4 ggml-qq
  python bench/against_tts.py --root models --bie ./bie --out pico \
      bie-pico mm8-pico mm4-pico mm32-pico ort4-pico ort8-pico torch-pico
  python bench/against_tts.py --root models --bie ./bie --out other bie-pico koko8 koko32 lessac
  python bench/against_tts.py --audit --root models --bie ./bie --out pico
  python bench/against_tts.py --root models --threads 8 --clients 8 --texts sentence \
      --out replicas bie-nano mm32-nano bie-nano@8 mm32-nano@8

Install only the rivals you use, outside this repository:
* git clone --recursive https://github.com/ServeurpersoCom/qwentts.cpp (tested f7e9ad5)
  cmake -S qwentts.cpp -B qwentts.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
      -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
  cmake --build qwentts.cpp/build -j
  Use Serveurperso/Qwen3-TTS-GGUF, 0.6b-customvoice and tokenizer-12hz,
  Q8_0 for q8, Q4_K_M talker with Q8_0 codec for q4, Q4_K_M both for qq.
  Needs unshare -Urm and mount for the thread setting in this revision.
* In a Python 3.12 venv install CPU torch and torchaudio from download.pytorch.org/whl/cpu,
  then pip install kittenml==0.9.9 onnxruntime==1.32.0 sherpa-onnx==1.13.8
  python -m spacy download en_core_web_sm
  In --root/{pico,nano} put the English files from KittenML/kitten-tts-2-{pico,nano}
  as in README, plus both *_en*.onnx graphs and the G2P generation_config.json.
  Extract kokoro-{int8-,}en-v0_19 and vits-piper-en_US-lessac-low{-int8,} archives from
  https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models under --root.
* For direct ORT comparisons install kokoro-onnx==0.7.0 piper-tts==1.9.2
  onnxruntime==1.32.0. Under --root put kokoro-v1.0{.int8,}.onnx and voices-v1.0.bin
  from thewh1teagle/kokoro-onnx release model-files-v1.0, and en_US-lessac-low.onnx
  with its .json from rhasspy/piper-voices (en/en_US/lessac/low).
* For mm8-pico, mm4-pico, mm32-pico (also nano) install KittenML/multimodal.cpp
  v0.1.5 CLI and pass its checkout with --mm-src. From that checkout with Ninja,
  Boost and nlohmann-json development packages installed:
  cmake -S models/kitten_tts/lite -B lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DKITTEN_BUILD_C_LIBRARY=ON -DENABLE_OPENMP=ON -DKITTEN_REQUIRE_OPENMP=ON \
      -DENABLE_NATIVE_ARCH=ON -DENABLE_CUDA=OFF
  cmake --build lite --target kitten_tts08
  cmake --install lite --component c_library --prefix "$PWD/sdk"
  cmake --preset cpu -B buildrace '-DMM_MODELS=stub;kitten_tts' -DMM_BUILD_TESTS=OFF \
      -DMM_KITTEN_NATIVE_ROOT="$PWD/sdk" -DCMAKE_CXX_FLAGS=-march=native
  cmake --build buildrace --target multimodal-server
  export MULTIMODAL_RUNNER_DIR="$PWD/buildrace/bin"
  for m in kitten-tts-2-{pico,nano}:{int8,int4,f32}; do multimodal pull "$m"; done
  Symlink the cached KittenTTS-2-Tiny-GGUF folder to --root/mm. For cold runs,
  ensure no existing multimodal router handles the request.
  Optional controls for warm runs: build the same runner twice with the Lite
  library built with KITTEN_ENGINE_DEV_ENV=ON. Use builddev for native and
  buildavx for ENABLE_NATIVE_ARCH=OFF, ENABLE_X86_AVX2=ON, ENABLE_X86_ISA_DISPATCH=OFF.
  Compare mmdev-nano mmdirect-nano mmavx-nano mmavxdirect-nano to separate
  Winograd from build target on the very same f32 pack.
* For --audit put Qwen3-ASR-0.6B-Q8_0.gguf and its mmproj in --root (see README).

Warm times cover loopback HTTP to the first PCM bytes and to all bytes, with
one prior request per client. --cold times a new process through WAV and exit
(warm filesystem cache, GNU time for peak RSS). A round reverses the previous order. Use a fresh
--out per invocation. Raw observations and WAVs allow a separate ASR pass.
summary.json lists [p25, median, p75] per engine, prompt and thread count.
Warm peak RSS is cumulative since server start. First PCM includes any leading
silence. --audit measures that silence and the active span separately.
fast-pico and fast-nano are bie with --fast-voice.
Suffix @N runs N servers on disjoint CPU sets, still within --threads total.
Peak memory for replicas is the sum of their high-water marks (an upper bound).
Kokoro and Piper serve one synthesis at a time per process. Use koko8@8 and
lessac@8 with --threads 8 --clients 8 to give each request its own frontend.
For a slow engine, --texts first,middle,last speaks the page in three separate
requests. Sum their durations and elapsed times per turn. Keep these results
separate from the single-request page.
"""
import argparse
from collections import defaultdict
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import hear
import machine

TEXT = {
    "line": "Please close the front door.",
    "sentence": "The morning train will leave the station in ten minutes.",
    "page": (
        "We rented a small house near the sea for the last week of summer. "
        "Every morning we walked down to the beach before breakfast and watched the fishing boats come in. "
        "One day a little black dog followed us all the way home. "
        "He sat on the front step while we looked for a name on his collar. "
        "There was a phone number on the back of a small silver bell. "
        "We called it and a woman answered before the second ring. "
        "She lived above the bakery at the end of the street. "
        "When she came to collect him she brought us a paper bag full of warm bread. "
        "The dog was back on our step the very next morning."
    ),
}
sentences = TEXT["page"].split(". ")
for i, key in enumerate(("first", "middle", "last")):
    TEXT[key] = ". ".join(sentences[3 * i:3 * i + 3]).rstrip(".") + "."
assert " ".join(TEXT[k] for k in ("first", "middle", "last")) == TEXT["page"]
CONTROLS = ("mmdev", "mmdirect", "mmavx", "mmavxdirect")
MM = {"mm8": "int8", "mm4": "int4", "mm32": "f32", **dict.fromkeys(CONTROLS, "f32")}
KITTEN = [f"{engine}-{size}" for size in ("pico", "nano") for engine in ("bie", "fast", "ort8", "ort4", "torch", *MM)]
ORT = {"koko8": "kokoro-v1.0.int8.onnx", "koko32": "kokoro-v1.0.onnx", "lessac": "en_US-lessac-low.onnx"}
ENGINES = KITTEN + [*ORT, "kokoro", "kokoro32", "piper", "piper32",
                    "bie-q8", "ggml-q8", "bie-q4", "ggml-q4", "ggml-qq"]


def voice(name):
    if name in KITTEN:
        return "edith" if name.endswith("pico") else "iris"
    return "ryan" if "-q" in name else "0"


def command(a, name, threads, temp, wav=None, text=None, offset=0):
    """Keep one CPU budget even when a library has several independent pools."""
    cpus = sorted(os.sched_getaffinity(0))[offset:offset + threads]
    if len(cpus) < threads:
        raise ValueError("not enough CPUs")
    cmd = ["taskset", "-c", ",".join(map(str, cpus))]
    engine, _, model = name.partition("-")
    if engine in MM:
        identifier = "kitten-tts-2-" + model
        precision = MM[engine]
        build = "buildrace"
        if engine in CONTROLS:
            if wav:
                raise ValueError("the kernel controls require a warm server")
            build = "buildavx" if "avx" in engine else "builddev"
            cmd += ["env", "KITTEN_FP32_WINO2=" + ("0" if "direct" in engine else "1")]
        if wav:
            return cmd + ["multimodal", "run", identifier + ":" + precision, text, "--threads", str(threads),
                          "--voice", voice(name).title(), "-o", str(wav)]
        # Use the native runner directly, so VmHWM includes the model and
        # there is no second HTTP hop through the multi-model router.
        catalog = a.mm_src / "models/catalog" / (identifier + ".json")
        config = json.loads(catalog.read_text())["precisions"][precision]["server_config"]
        config["options"]["threads"] = threads
        files = (a.root / "mm").resolve()
        config["pack"] = str(files / (identifier + "-" + precision + ".gguf"))
        config["options"]["g2p"] = str(files / "g2p-en-us.gguf")
        path = Path(temp) / (name + ".json")
        path.write_text(json.dumps(dict(engines={"default": {"device_kind": "cpu"}}, models=[config])))
        return cmd + [str(a.mm_src / build / "bin/multimodal-server"), "--config", str(path),
                      "--threads", str(threads), "--allow-no-auth"]
    if engine not in ("bie", "fast", "ggml"):
        return cmd + [sys.executable, __file__, "--worker", name, "--threads", str(threads),
                      "--clients", str(a.clients), "--root", str(a.root)] + (
                          ["--wav", str(wav), "--text", text] if wav else [])
    if model.startswith("q"):
        precision = "Q8_0" if model == "q8" else "Q4_K_M"
        codec = "Q4_K_M" if model == "qq" else "Q8_0"
        files = [a.root / f"qwen-talker-0.6b-customvoice-{precision}.gguf",
                 "--codec", a.root / f"qwen-tokenizer-12hz-{codec}.gguf"]
    else:
        files = [a.root / model]
    if engine in ("bie", "fast"):
        cmd += [a.bie, "speak" if wav else "serve", "--threads", threads]
        if wav:
            cmd += files + ["--voice", voice(name), "--language", "English"]
            if model.startswith("q"):
                cmd += ["--seed", 3]
            cmd += ["-o", wav, text]
        else:
            cmd += ["--tts", *files, "--slots", max(4, a.clients)]
        if engine == "fast":
            cmd.append("--fast-voice")
    else:
        # f7e9ad5 uses hardware_concurrency()/2. Override only this process's
        # view of online CPUs. taskset above still limits it to real CPUs.
        online = Path(temp) / "online"
        online.write_text(f"0-{2 * threads - 1}\n")
        cmd += ["unshare", "-Urm", "sh", "-ec",
                'mount --bind "$1" /sys/devices/system/cpu/online; shift; exec "$@"', "sh", online,
                a.ggml / ("qwen-tts" if wav else "tts-server"), "--model", *files]
        if wav:
            cmd += ["--speaker", voice(name), "--lang", "English", "--seed", 3, "-o", wav]
        else:
            cmd += ["--max-batch", a.clients]
    return list(map(str, cmd))


def speak(port, name, text, start):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        body = dict(input=text, voice=voice(name), language="English", seed=3, response_format="pcm")
        if name.startswith("mm"):
            body = dict(input=text, voice=voice(name).title(), response_format="pcm",
                        model="kitten-tts-2-" + name.split("-")[1])
        c.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError((name, r.status, r.read()[:500]))
        first = r.read1(65536)
        latency = time.monotonic() - start
        data = first + r.read()
        if not first or len(data) % 2 or data.startswith(b"RIFF"):
            raise ValueError(f"{name}: bad PCM")
        return data, latency, int(r.getheader("X-Rate", 24000))
    finally:
        c.close()


def burst(pool, clients, ports, name, text):
    barrier = threading.Barrier(clients + 1)

    def one(index):
        barrier.wait()
        return speak(ports[index % len(ports)], name, text, start)

    jobs = [pool.submit(one, i) for i in range(clients)]
    start = time.monotonic()
    barrier.wait()
    results = [job.result() for job in jobs]
    return results, time.monotonic() - start


def write_wav(path, data, rate):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes(data)


def python_engine(a, threads):
    """Return sample rate and a function that emits PCM as the API yields it."""
    import numpy as np

    def pcm(x):
        return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()

    if a.worker in KITTEN:
        from kittenml import KittenTTS2Tiny
        backend, size = a.worker.split("-")
        args = dict(backend="torch", device="cpu") if backend == "torch" else dict(
            backend="onnx", weights="int" + backend[-1])
        model = KittenTTS2Tiny(str(a.root / size), threads=threads, **args)

        def generate(text, emit):
            for samples in model.generate_stream(text, voice=voice(a.worker), language="en"):
                emit(pcm(samples))

        return model.sample_rate, generate

    if a.worker in ORT:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        path = a.root / ORT[a.worker]
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if a.worker == "lessac":
            from piper_tts import PiperConfig, PiperVoice
            config = PiperConfig.from_dict(json.loads(path.with_suffix(".onnx.json").read_text()))
            piper = PiperVoice(session, config)

            def generate(text, emit):
                for chunk in piper.synthesize(text):
                    emit(chunk.audio_int16_bytes)

            return config.sample_rate, generate

        import asyncio
        from kokoro_onnx import Kokoro
        kokoro = Kokoro.from_session(session, str(a.root / "voices-v1.0.bin"))

        async def stream(text, emit):
            async for samples, rate in kokoro.create_stream(text, voice="af_heart"):
                if rate != 24000:
                    raise ValueError("unexpected Kokoro sample rate")
                emit(pcm(samples))

        return 24000, lambda text, emit: asyncio.run(stream(text, emit))

    import sherpa_onnx as s
    if a.worker.startswith("kokoro"):
        quant = a.worker == "kokoro"
        d = a.root / ("kokoro-int8-en-v0_19" if quant else "kokoro-en-v0_19")
        config = dict(kokoro=s.OfflineTtsKokoroModelConfig(
            model=str(d / ("model.int8.onnx" if quant else "model.onnx")), voices=str(d / "voices.bin"),
            tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data")))
    else:
        d = a.root / ("vits-piper-en_US-lessac-low" + ("-int8" if a.worker == "piper" else ""))
        config = dict(vits=s.OfflineTtsVitsModelConfig(
            model=str(d / "en_US-lessac-low.onnx"), tokens=str(d / "tokens.txt"),
            data_dir=str(d / "espeak-ng-data")))
    model = s.OfflineTtsModelConfig(num_threads=threads, provider="cpu", **config)
    tts = s.OfflineTts(s.OfflineTtsConfig(model=model, max_num_sentences=1))

    def generate(text, emit):
        def callback(samples, progress):
            emit(pcm(samples))
            return 1
        tts.generate(text, sid=0, callback=callback)

    return tts.sample_rate, generate


def worker(a):
    # Limit nested BLAS pools. The outer CPU affinity is the same for all engines.
    # Concurrent use of the same speech frontend can abort the Python process.
    parallel = min(a.clients, int(a.threads)) if a.worker in KITTEN else 1
    width = int(a.threads) // parallel
    os.environ.update(OMP_NUM_THREADS=str(width), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS=str(width))
    rate, generate = python_engine(a, width)
    if a.wav:
        chunks = []
        generate(a.text, chunks.append)
        return write_wav(a.wav, b"".join(chunks), rate)

    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    # Populate lazy caches before concurrent access. The driver also warms
    # every engine with an untimed burst before measuring.
    generate(TEXT["line"], lambda data: None)
    slots = threading.Semaphore(parallel)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            self.send_response(200)
            self.send_header("X-Rate", str(rate))
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def emit(data):
                if data:
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

            with slots:
                generate(text, emit)
            self.wfile.write(b"0\r\n\r\n")

    class Server(ThreadingHTTPServer):
        request_queue_size = 32

    with Server(("127.0.0.1", a.port), Handler) as server:
        server.serve_forever()


def cold(a, name, threads, temp, text):
    path = Path(temp) / f"{name}.wav"
    path.unlink(missing_ok=True)
    rss = Path(temp) / "rss"
    cmd = ["/usr/bin/time", "-f", "%M", "-o", rss, *command(a, name, threads, temp, path, text)]
    start = time.monotonic()
    r = subprocess.run(cmd, input=text.encode(), capture_output=True, timeout=300)
    elapsed = time.monotonic() - start
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError("expected mono PCM16")
        return [(w.readframes(w.getnframes()), None, w.getframerate())], elapsed, int(rss.read_text()) / 1024


def record(a, name, threads, turn, key, sounds, elapsed, peak):
    clips, durations = [], []
    for data, _, rate in sounds:
        if not data:
            raise ValueError("empty audio")
        durations.append(len(data) / (2 * rate))
        digest = hashlib.sha256(data).hexdigest()[:20]
        file = f"{key}-{rate}-{digest}.wav"
        if not (a.out / file).exists():
            write_wav(a.out / file, data, rate)
        clips.append(file)
    row = dict(engine=name, threads=threads, clients=a.clients, cold=a.cold, turn=turn, text=key,
               elapsed=elapsed, audio=durations, speed=sum(durations) / elapsed, peak_mib=peak,
               first_ms=None if a.cold else 1000 * statistics.median(s[1] for s in sounds), clips=clips)
    with (a.out / "runs.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(f"{threads}t {turn:2} {key:8} {name:12} {elapsed:.3f}s {row['speed']:.2f}x", flush=True)


def summarize(out):
    """Medians and inclusive quartiles, with paired ratios against the first engine."""
    def stats(numbers):
        if len(numbers) == 1:
            return numbers * 3
        return statistics.quantiles(numbers, n=4, method="inclusive")

    groups = defaultdict(lambda: defaultdict(list))
    for line in (out / "runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        groups[row["threads"], row["text"]][row["engine"]].append(row)
    report = []
    for (threads, text), engines in groups.items():
        base = next(iter(engines.values()))
        for name, rows in engines.items():
            if [r["turn"] for r in rows] != [r["turn"] for r in base]:
                raise ValueError("incomplete rounds")
            result = dict(engine=name, threads=threads, text=text, rounds=len(rows),
                          clients=rows[0]["clients"], cold=rows[0]["cold"], reference=base[0]["engine"],
                          audio_per_client=stats([statistics.mean(r["audio"]) for r in rows]),
                          reference_speed_over_engine=stats([b["speed"] / r["speed"] for b, r in zip(base, rows)]),
                          engine_time_over_reference=stats([r["elapsed"] / b["elapsed"] for b, r in zip(base, rows)]),
                          peak_mib=max(r["peak_mib"] for r in rows))
            for k in ("elapsed", "speed", "first_ms"):
                if rows[0][k] is not None:
                    result[k] = stats([r[k] for r in rows])
            report.append(result)
    (out / "summary.json").write_text(json.dumps(report, indent=2))


def race(a, threads):
    with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack, ThreadPoolExecutor(a.clients) as pool:
        servers = {}
        if not a.cold:
            for spec in a.engines:
                name, _, n = spec.partition("@")
                count = int(n or 1)
                if count < 1 or threads % count or a.clients % count:
                    raise ValueError("replicas must divide threads and clients")
                width = threads // count
                replica = argparse.Namespace(**vars(a))
                replica.clients //= count
                group = []
                for i in range(count):
                    cmd = command(replica, name, width, temp, offset=i * width)
                    if count > 1:
                        cmd = ["env", f"OMP_NUM_THREADS={width}", f"OPENBLAS_NUM_THREADS={width}", *cmd]
                    group.append(stack.enter_context(hear.server(cmd)))
                pids, ports = zip(*group)
                servers[spec] = name, pids, ports
                burst(pool, a.clients, ports, name, TEXT["line"])
        for turn in range(a.rounds):
            for key in a.texts:
                for spec in a.engines[::(-1 if turn % 2 else 1)]:
                    if a.rest_ms:
                        time.sleep(a.rest_ms / 1000)
                    if a.cold:
                        sounds, elapsed, peak = cold(a, spec, threads, temp, TEXT[key])
                    else:
                        name, pids, ports = servers[spec]
                        sounds, elapsed = burst(pool, a.clients, ports, name, TEXT[key])
                        peak = sum(machine.memory_mb(pid)["peak_mb"] for pid in pids)
                    record(a, spec, threads, turn, key, sounds, elapsed, peak)


def speech_span(path):
    """First and last 5 ms windows above -48 dBFS RMS. Leave internal pauses intact."""
    with wave.open(str(path)) as w:
        samples = memoryview(w.readframes(w.getnframes())).cast("h")
        rate = w.getframerate()
    width = rate // 200
    threshold = (32768 * 10 ** (-48 / 20)) ** 2

    def loud(i):
        block = samples[i:i + width]
        return sum(x * x for x in block) > threshold * len(block)

    windows = range(0, len(samples), width)
    first = next((i for i in windows if loud(i)), None)
    if first is None:
        raise ValueError(f"silent clip: {path}")
    end = next(i for i in reversed(windows) if loud(i)) + width
    return first / rate, (min(end, len(samples)) - first) / rate


def audit(a):
    paths = sorted(a.out.glob("*.wav"))
    if a.sample:
        selected = {}
        for line in (a.out / "runs.jsonl").read_text().splitlines():
            row = json.loads(line)
            selected.setdefault((row["engine"], row["text"], row["threads"]), row["clips"][0])
        paths = [a.out / f for f in sorted(set(selected.values()))]
    with hear.server([a.bie, "serve", "--asr", a.root / "Qwen3-ASR-0.6B-Q8_0.gguf",
                      "--mmproj", a.root / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"]) as (_, port):
        with (a.out / "asr.jsonl").open("w") as f:
            for path in paths:
                lead, span = speech_span(path)
                words = hear.words(TEXT[path.name.split("-")[0]])
                heard, _ = hear.hear(port, path.read_bytes())
                print(json.dumps(dict(clip=path.name, words=len(words), heard=heard, lead=lead, span=span,
                                      errors=hear.errors(hear.words(heard), words))), file=f, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engines", nargs="*")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bie", default="./bie")
    p.add_argument("--ggml", type=Path, default=Path("qwentts.cpp/build"))
    p.add_argument("--mm-src", type=Path, default=Path("multimodal.cpp"))
    p.add_argument("--threads", default="1,4,8")
    p.add_argument("--texts", type=lambda s: s.split(","), default="line,sentence,page")
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--rest-ms", type=float, default=0, help="idle between engines to let spinning workers sleep")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--sample", action="store_true", help="audit one WAV per engine, text and thread count")
    p.add_argument("--out", type=Path)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, help=argparse.SUPPRESS)
    p.add_argument("--wav", help=argparse.SUPPRESS)
    p.add_argument("--text", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        return worker(a)
    if not a.out:
        p.error("supply --out")
    if a.audit:
        return audit(a)
    if not a.engines or not {e.partition("@")[0] for e in a.engines} <= set(ENGINES):
        p.error("choose engines from " + ", ".join(ENGINES))
    if len(a.engines) != len(set(a.engines)):
        p.error("provide each engine just once")
    if a.cold and (a.clients != 1 or any("@" in e for e in a.engines)):
        p.error("--cold requires one client and one process")
    threads_list = list(map(int, a.threads.split(",")))
    if not set(a.texts) <= set(TEXT) or min(a.clients, a.rounds, *threads_list) < 1 or a.rest_ms < 0:
        p.error("invalid texts, clients, rounds, threads or delay")
    if len(set(threads_list)) != len(threads_list) or len(set(a.texts)) != len(a.texts):
        p.error("do not repeat thread counts or texts")
    a.out.mkdir(parents=True)
    (a.out / "machine.json").write_text(json.dumps(dict(machine=machine.describe(), args=sys.argv)))
    for threads in threads_list:
        os.environ.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads), HF_HUB_OFFLINE="1")
        race(a, threads)
    summarize(a.out)


if __name__ == "__main__":
    main()
