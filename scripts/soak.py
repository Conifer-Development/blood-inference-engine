#!/usr/bin/env python3
r"""Compare a local bie server's mixed workload with its replies to each request alone.

    python3 scripts/soak.py ./bie --chat MODEL.gguf --threads 2 --slots 1
    python3 scripts/soak.py ./bie --asr SPEEDASR --tts KITTEN --live --audio speech.wav \
        --audio speech.flac --audio speech.mp3 --profile long --seed 19

Use a 24 kHz mono 16-bit WAV for live speech. --live uses the WebSocket client
installed by pip install 'openai[realtime]'. Other tests need just Python 3.
Use only your own local journals. Keep the recordings and binary to replay with
python3 scripts/soak.py --replay DIR. Replays repeat the recorded work and
delays. The OS still determines how requests interleave.
"""
import argparse
import base64
import hashlib
import http.client
import io
import json
import math
import random
import re
import secrets
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

clock = time.monotonic
TIMEOUT = 120
LINES = {
    "en": "Good morning.", "es": "Buenos días.", "fr": "Bonjour.", "it": "Buongiorno.",
    "de": "Guten Morgen.", "pt": "Bom dia.", "ru": "Доброе утро.", "zh": "早上好。",
    "ja": "おはようございます。", "ko": "안녕하세요.",
}


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("binary", nargs="?")
    for name in ("chat", "asr", "mmproj", "tts", "codec"):
        p.add_argument("--" + name)
    for name in ("isolate", "fast-voice", "live"):
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--no-word-times", action="store_true", help="for listeners without them, such as Whisper")
    for name, default in (("threads", 2), ("slots", 2), ("ctx", 256), ("clients", 4)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--audio", action="append", default=[], help="WAV, MP3 or FLAC, repeatable")
    p.add_argument("--seed", type=int)
    p.add_argument("--profile", choices=("ci", "long"), default="ci")
    p.add_argument("--seconds", type=int, help="mixed work after baseline, default 60 or 7200")
    p.add_argument("--out", type=Path, help="new directory for logs")
    p.add_argument("--replay", type=Path, help="previous output directory")
    a = p.parse_args(argv)
    if a.replay:
        if a.binary:
            p.error("replay uses the original server arguments")
        saved = json.loads((a.replay / "run.json").read_text())
        return argparse.Namespace(**saved, out=a.out, replay=a.replay)
    if not a.binary or not (a.chat or a.tts or a.asr):
        p.error("supply a binary and at least one of --chat, --tts, --asr")
    if (a.live or a.audio) and not a.asr:
        p.error("--live and --audio need --asr")
    if a.seconds is None:
        a.seconds = 60 if a.profile == "ci" else 7200
    if min(a.seconds, a.clients, a.ctx, a.threads, a.slots) < 1:
        p.error("counts and durations must be positive")
    if a.seed is None:
        a.seed = secrets.randbits(63)
    return a


def command(a):
    # Without its keeper the server is the process we start, so its memory is what we measure, and a crash ends the run.
    cmd = [a.binary, "serve"] + ([a.chat] if a.chat else []) + ["--port", "0", "--no-restart"]
    for key in ("threads", "ctx", "slots", "asr", "mmproj", "tts", "codec"):
        if getattr(a, key):
            cmd += ["--" + key, str(getattr(a, key))]
    for key in ("isolate", "fast_voice"):
        if getattr(a, key):
            cmd.append("--" + key.replace("_", "-"))
    return cmd


@contextmanager
def server(cmd, out):
    log = out / "server.log"
    with log.open("wb") as dest, log.open(errors="replace") as source:
        proc = subprocess.Popen(cmd, stdout=dest, stderr=dest)
        try:
            until = clock() + TIMEOUT
            line = ""
            while proc.poll() is None and clock() < until:
                line += source.readline()
                if line.endswith("\n"):
                    m = re.search(r"Listening.*:(\d+)\s*$", line)
                    if m:
                        yield proc, int(m[1])
                        if proc.poll() is not None:
                            raise RuntimeError(f"server exited {proc.returncode}")
                        break
                    line = ""
                else:
                    time.sleep(.05)
            else:
                raise RuntimeError(f"server did not start, see {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        if proc.returncode:
            raise RuntimeError(f"server exited {proc.returncode}, see {log}")


def wav(rate, frames):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes(frames)
    return buf.getvalue()


def tone(rate):
    return b"".join(int(3000 * math.sin(2 * math.pi * 330 * i / rate)).to_bytes(
        2, "little", signed=True) for i in range(rate // 3))


def recordings(a):
    files = {path: Path(path).read_bytes() for path in a.audio}
    live = tone(24000)
    if a.live:
        for path in a.audio:
            if path.lower().endswith(".wav"):
                with wave.open(path, "rb") as w:
                    if w.getparams()[:3] == (1, 2, 24000):
                        live = w.readframes(43200)
                        break
    files["tiny"] = wav(4000, bytes(2))
    files["tone"] = wav(16000, tone(16000))
    if a.profile == "long":
        for rate in (8000, 11025, 22050, 44100, 48000, 96000, 192000, 384000, 768000):
            files[str(rate)] = wav(rate, tone(rate))
        # Twenty minutes of silence fits the standard upload limit at 8 kHz.
        files["20min"] = wav(8000, bytes(1200 * 8000 * 2))
    return files, live


def cases(a, files):
    rng = random.Random(a.seed)
    large = a.profile == "long"
    if a.chat:
        for i in range(12 if large else 3):
            body = dict(messages=[dict(role="user", content=rng.choice([
                "Tell me about rivers.", "Tell me about rivers in France.", "Count to ten.", "Say hello."]))],
                max_tokens=rng.choice([6, 10, 16]), n=1 + i % 2, stream=bool(i % 3),
                temperature=rng.choice([.4, .8, 1.2]) if i else 0, seed=rng.randrange(2**32),
                top_k=rng.choice([0, 5, 40]), top_p=rng.choice([.8, 1]), min_p=rng.choice([.01, .1]),
                repetition_penalty=1.1, presence_penalty=-.2, frequency_penalty=.3,
                logit_bias={"42": 1}, stop=[".", "\n"] if i % 2 else "stop")
            if body["stream"]:
                body["stream_options"] = {"include_usage": True}
            yield "chat", body
    if a.tts:
        languages = list(LINES) if a.codec else [
            lang for lang in LINES if (Path(a.tts) / f"voices_{lang}.npz").exists()] or ["en"]
        speeds = [1] if a.codec else [.25, .5, 1, 1.5, 2, 4]
        for i in range(max(len(languages), len(speeds)) if large else 2):
            lang = languages[i % len(languages)]
            yield "speech", dict(input=LINES[lang], language=lang, speed=speeds[i % len(speeds)],
                                 seed=rng.randrange(2**32), response_format=("pcm", "wav")[i % 2])
    if a.asr:
        timed = not a.mmproj and not a.no_word_times
        forms = ["json", "text", "verbose_json", "stream"]
        if not a.mmproj:
            forms += ["vtt", "srt"]
        # Exercise every output format on real speech when given, even if
        # there are fewer recordings than output formats.
        names = a.audio or list(files)
        for i, form in enumerate(forms):
            yield "listen", dict(audio=names[i % len(names)], form=form, timed=timed)
        for i, name in enumerate(files):
            if name not in names[:len(forms)]:
                yield "listen", dict(audio=name, form=forms[i % len(forms)], timed=timed)
    if a.live:
        for delay in (["minimal", "low", "medium", "high", "xhigh"] if large else ["xhigh"]):
            yield "live", dict(delay=delay)


def multipart(case, sound):
    boundary = "bie-recording-boundary"
    form = case["form"]
    fields = [("response_format", "json" if form == "stream" else form)]
    if form == "stream":
        fields.append(("stream", "true"))
    if form == "verbose_json" and case.get("timed"):
        fields += [("timestamp_granularities[]", s) for s in ("word", "segment")]
    body = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                   for k, v in fields)
    body += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sound"\r\n\r\n'
    return f"multipart/form-data; boundary={boundary}", body.encode() + sound + f"\r\n--{boundary}--\r\n".encode()


def live_request(port, case, pcm, cancel):
    # The synchronous client is part of the openai[realtime] dependencies.
    from websockets.sync.client import connect
    with connect(f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription",
                 open_timeout=TIMEOUT, close_timeout=3) as conn:
        settings = {"transcription": case, "turn_detection": None}
        conn.send(json.dumps({"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": settings}}}))
        for i in range(0, len(pcm), 4800):
            conn.send(json.dumps({"type": "input_audio_buffer.append",
                                  "audio": base64.b64encode(pcm[i:i+4800]).decode()}))
            if cancel and (i + 4800) * 100 >= len(pcm) * cancel:
                return None
        conn.send('{"type":"input_audio_buffer.commit"}')
        deltas = []
        while True:
            event = json.loads(conn.recv(timeout=TIMEOUT))
            kind = event["type"]
            if kind == "error" or kind.endswith(".failed"):
                raise ValueError(event)
            if kind.endswith(".delta"):
                deltas.append(event["delta"])
            if kind.endswith(".completed"):
                if "".join(deltas) != event["transcript"]:
                    raise ValueError("live transcript disagrees with deltas")
                return event["transcript"].encode()


def events(data):
    for line in data.splitlines():
        if line.startswith(b"data:"):
            value = line[5:].strip()
            if value == b"[DONE]":
                return
            event = json.loads(value)
            if "error" in event:
                raise ValueError(event)
            yield event


def answer(kind, body, data):
    if kind == "speech":
        header = 44 if body["response_format"] == "wav" else 0
        if len(data) <= header or len(data) % 2 or (header and data[:4] != b"RIFF"):
            raise ValueError("missing or incomplete sound")
        return data
    if kind == "listen":
        if body["form"] != "stream":
            if body["form"] in ("json", "verbose_json"):
                json.loads(data)["text"]
            return data
        chunks = list(events(data))
        if not chunks or chunks[-1]["type"] != "transcript.text.done":
            raise ValueError("no final transcript")
        if "".join(c["delta"] for c in chunks[:-1]) != chunks[-1]["text"]:
            raise ValueError("transcript disagrees with deltas")
        return json.dumps(chunks[-1], sort_keys=True).encode()

    # IDs, creation times and the interleaving of choices vary. Preserve text
    # (including whitespace), stop reasons and token counts in choice order.
    if body["stream"] and not data.rstrip().endswith(b"data: [DONE]"):
        raise ValueError("unfinished chat")
    texts = [""] * body["n"]
    reasons = [None] * body["n"]
    usage = None
    for event in events(data) if body["stream"] else [json.loads(data)]:
        if event.get("usage"):
            usage = event["usage"]
        for c in event["choices"]:
            i = c["index"]
            if i < 0 or i >= len(texts) or reasons[i]:
                raise ValueError("unexpected chat choice")
            texts[i] += c["delta" if body["stream"] else "message"].get("content", "")
            reasons[i] = c["finish_reason"]
    if not usage or None in reasons:
        raise ValueError("missing usage or finish reason")
    return json.dumps([texts, reasons, usage], sort_keys=True).encode()


def request(port, case, files, pcm, cancel=0, pace=0):
    kind, body = case
    if kind == "live":
        return live_request(port, body, pcm, cancel)
    if kind == "listen":
        path = "/v1/audio/transcriptions"
        mime, data = multipart(body, files[body["audio"]])
    else:
        path = "/v1/audio/speech" if kind == "speech" else "/v1/chat/completions"
        mime, data = "application/json", json.dumps(body).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    try:
        conn.request("POST", path, data, {"Content-Type": mime})
        if cancel and cancel < 50:
            time.sleep(cancel / 1000)
            return None
        with conn.getresponse() as res:
            if res.status != 200:
                raise ValueError(f"{res.status} {res.read(500)!r}")
            if cancel:
                res.read1(1024)
                time.sleep((cancel - 50) / 1000)
                return None
            if pace:
                parts = []
                while chunk := res.read1(8192):
                    parts.append(chunk)
                    time.sleep(pace / 1000)
                data = b"".join(parts)
            else:
                data = res.read()
        return answer(kind, body, data)
    finally:
        conn.close()


def waves(a, count):
    if a.replay:
        with (a.replay / "waves.jsonl").open() as src:
            for line in src:
                yield json.loads(line)
        return
    rng = random.Random(a.seed)
    # Cover all cases without cancelling before sampling with replacement.
    order = list(range(count))
    rng.shuffle(order)
    while True:
        jobs = []
        size = rng.randint(1, a.clients) if rng.random() < .25 else a.clients
        for _ in range(size):
            cancel = rng.randint(1, 100) if jobs and not order and rng.random() < .18 else 0
            jobs.append(dict(index=order.pop() if order else rng.randrange(count),
                             cancel=cancel, pace=rng.choice([0, 0, 0, 3, 8]) if not cancel else 0,
                             delay=rng.randrange(40) if rng.random() < .3 else 0))
        yield dict(jobs=jobs, idle=rng.randrange(50, 600) if rng.random() < .08 else 0)


def resources(pid):
    proc = Path("/proc") / str(pid)
    status = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    return dict(rss_kib=int(status["VmRSS"].split()[0]), threads=int(status["Threads"]),
                fds=len(list((proc / "fd").iterdir())))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def window(samples, times):
    """Compare like jobs across intervals, including the low water marks between waves."""
    return dict(low={k: min(s[k] for s in samples) for k in samples[0]},
                median_ms={k: round(statistics.median(v), 2) for k, v in times.items()})


def exercise(a, proc, port, out, files, pcm, cases):
    counts = Counter()
    reference = []
    with (out / "references.jsonl").open("w") as f:
        for i, case in enumerate(cases):
            try:
                value = request(port, case, files, pcm)
            except Exception as err:
                raise RuntimeError(f"solo case {i} {case}") from err
            reference.append(value)
            print(json.dumps(dict(index=i, sha256=digest(value))), file=f, flush=True)
    print(f"{len(reference)} solo replies checked, starting mixed work", flush=True)

    def run(index, delay, cancel, pace):
        time.sleep(delay / 1000)
        case = cases[index]
        start = clock()
        try:
            got = request(port, case, files, pcm, cancel, pace)
        except Exception as err:
            raise RuntimeError(f"case {index} {case}") from err
        if got is None:
            return "cancelled", None
        if got != reference[index]:
            for name, data in (("solo", reference[index]), ("mixed", got)):
                (out / f"{index}.{name}").write_bytes(data)
            raise ValueError(f"case {index} {case}: {digest(got)} differs from {digest(reference[index])}")
        return case[0], round(1000 * (clock() - start), 2)

    start = clock()
    start_usage = resources(proc.pid)
    peaks = start_usage.copy()
    last = start
    samples = []
    latencies = defaultdict(list)
    first = None

    def sample():
        usage = resources(proc.pid)
        for key, value in usage.items():
            peaks[key] = max(value, peaks[key])
        return usage

    with ThreadPoolExecutor(a.clients) as pool, (out / "waves.jsonl").open("w") as journal, \
            (out / "stats.jsonl").open("w") as stats:
        for number, wave in enumerate(waves(a, len(cases))):
            print(json.dumps(wave), file=journal, flush=True)
            time.sleep(wave["idle"] / 1000)
            tasks = [pool.submit(run, **job) for job in wave["jobs"]]
            pending = tasks
            while pending:
                _, pending = wait(pending, timeout=1)
                usage = sample()
            times = []
            samples.append(usage)
            for job, task in zip(wave["jobs"], tasks):
                kind, ms = task.result()
                counts[kind] += 1
                times.append(ms)
                if ms is not None and not job["pace"]:
                    latencies[kind].append(ms)
            now = clock()
            print(json.dumps(dict(wave=number, seconds=round(now - start, 3), ms=times, **usage)),
                  file=stats, flush=True)
            if now - last >= 30 or (not a.replay and now - start >= a.seconds):
                recent = window(samples, latencies)
                first = first or recent
                print(f"{now-start:.1f}s {dict(counts)} {recent}", flush=True)
                samples.clear()
                latencies.clear()
                last = now
            if not a.replay and now - start >= a.seconds:
                break
    if samples:
        recent = window(samples, latencies)
        first = first or recent
    if not first:
        raise ValueError("no mixed requests recorded")
    growth = {k: recent["low"][k] - v for k, v in first["low"].items()}
    return dict(seconds=round(clock() - start, 3), counts=dict(counts), start=start_usage,
                end=sample(), peak=peaks, first=first, last=recent, growth=growth, seed=a.seed)


def main():
    a = options(sys.argv[1:])
    out = a.out or Path(tempfile.mkdtemp(prefix="bie-soak-"))
    if a.out:
        out.mkdir(parents=True)
    cmd = command(a)
    print(f"seed {a.seed}, {shlex.join(cmd)}\nlogs {out}", flush=True)
    config = {k: v for k, v in vars(a).items() if k not in ("out", "replay")}
    (out / "run.json").write_text(json.dumps(config, indent=2))
    files, pcm = recordings(a) if a.asr else ({}, b"")
    work = list(cases(a, files))
    inputs = dict(cases=work, recordings={k: digest(v) for k, v in files.items()})
    (out / "inputs.json").write_text(json.dumps(inputs, indent=2))
    if a.replay and (out / "inputs.json").read_bytes() != (a.replay / "inputs.json").read_bytes():
        raise ValueError("inputs have changed since original run")
    try:
        with server(cmd, out) as (proc, port):
            summary = exercise(a, proc, port, out, files, pcm, work)
    except Exception:
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    (out / "passed.json").write_text(json.dumps(summary, indent=2))
    print("passed", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
