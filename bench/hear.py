#!/usr/bin/env python3
"""Transcription: speed and word errors of several servers on the same recordings.

  bench/hear.py DIR --asr ASR.gguf --mmproj MMPROJ.gguf \\
      --engine bie=bie:BINARY --engine llama.cpp=llama:BIN_DIR [--clients 1,4] [--rounds 4] [--out FILE.json]

DIR holds WAV files and refs.json, which maps each file's name without .wav to what is said in it.
All servers are up at the same time, and one works while the others wait: each takes the same few recordings in turn, and
who goes first changes every turn. So a noisy neighbour on the machine hits them alike, and every turn is a comparison
of its own. A first request that doesn't count warms each server up. Needs Python 3.9 and nothing else.
"""

import argparse
import contextlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave

import machine

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
       "seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SAME = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint"}


def spell(n):
    """A number below 1000 in words, as the references write it."""
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    return [ONES[n // 100], "hundred"] + (spell(n % 100) if n % 100 else [])


def words(text):
    """Lower case, no punctuation, small numbers spelled out: the same for every engine and for the references."""
    out = []
    for w in re.findall(r"[a-z0-9']+", text.lower().replace("’", "'").replace("-", " ")):
        w = w.strip("'")
        out += spell(int(w)) if w.isdigit() and int(w) < 1000 else [SAME.get(w, w)] if w else []
    return out


def errors(heard, said):
    """Fewest words to change, add or drop."""
    row = list(range(len(said) + 1))
    for i, h in enumerate(heard):
        last, row[0] = row[0], i + 1
        for j, s in enumerate(said):
            last, row[j + 1] = row[j + 1], min(row[j + 1] + 1, row[j] + 1, last + (h != s))
    return row[-1]


def command(kind, path, a, slots, longest):
    if kind == "bie":
        return [path, "serve", "--asr", a.asr, "--mmproj", a.mmproj, "--slots", slots]
    # bie cuts long recordings itself. llama.cpp needs room for all of one: 12.5 positions a second, and its text.
    ctx = max(1280, int(longest * 20) + 256)
    return [os.path.join(path, "llama-server"), "-m", a.asr, "--mmproj", a.mmproj, "-np", slots, "-c", ctx * slots,
            "-t", os.cpu_count(), "-tb", os.cpu_count(), "--cache-ram", 0, "--no-ui"]


@contextlib.contextmanager
def server(words):
    """Runs a server on a free port, and gives its process id and the port once it is ready."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryFile("w+") as log:
        p = subprocess.Popen([str(x) for x in (*words, "--port", port)], stdout=log, stderr=log)
        try:
            end = time.monotonic() + 60
            while True:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                        break
                except OSError:
                    if p.poll() is not None or time.monotonic() > end:
                        log.seek(0)
                        raise RuntimeError(f"{words[0]} did not start: {log.read()[-2000:]}")
                    time.sleep(0.05)
            yield p.pid, port
        finally:
            p.terminate()
            p.wait()


def memory(pid):
    """The most memory a process had, and what it has now that isn't a mapped file. In bytes."""
    with open(f"/proc/{machine.worker(pid)}/status") as f:
        found = {k: int(v) * 1024 for k, v in re.findall(r"(VmHWM|RssAnon):\s+(\d+)", f.read())}
    return found["VmHWM"], found["RssAnon"]


def hear(port, sound):
    b = "5b1e6e0c"
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in (("temperature", "0"), ("response_format", "json")))
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'.encode() + sound
    body += f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", body,
                               {"Content-Type": f"multipart/form-data; boundary={b}"})
    start = time.monotonic()
    with urllib.request.urlopen(r, timeout=300) as answer:
        text = json.load(answer)["text"]
    # llama.cpp passes the model's language tag on.
    return text.split("<asr_text>")[-1].strip(), time.monotonic() - start


def run(port, clips, clients):
    """Every clip once, over `clients` connections."""
    todo, heard, failed = list(clips), {}, []

    def client():
        while todo and not failed:
            try:
                name = todo.pop(0)
            except IndexError:
                return
            try:
                heard[name] = hear(port, clips[name][0])
            except Exception as e:
                failed.append(f"{name}: {e} {e.read()[:500] if hasattr(e, 'read') else ''}")

    threads = [threading.Thread(target=client) for _ in range(clients)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise RuntimeError(failed[0])
    return heard, time.monotonic() - start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("--asr", required=True)
    p.add_argument("--mmproj", required=True)
    p.add_argument("--engine", action="append", required=True)
    p.add_argument("--clients", default="1,4")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--only", default="", help="regular expression for the clips' names")
    p.add_argument("--out")
    a = p.parse_args()
    engines = []
    for e in a.engine:
        name, _, rest = e.partition("=")
        kind, _, path = rest.partition(":")
        if kind not in ("bie", "llama") or not path:
            p.error(f"not NAME=bie:PATH or NAME=llama:BIN_DIR: {e!r}")
        engines.append((name, kind, os.path.expanduser(path)))
    with open(os.path.join(a.dir, "refs.json")) as f:
        refs = {k: v for k, v in json.load(f).items() if re.search(a.only, k)}
    clips = {}
    for name in refs:
        path = os.path.join(a.dir, name + ".wav")
        with wave.open(path) as w, open(path, "rb") as f:
            clips[name] = f.read(), w.getnframes() / w.getframerate()
    seconds, spoken = sum(c[1] for c in clips.values()), sum(len(words(r)) for r in refs.values())
    print(f"{len(clips)} recordings, {seconds:.0f} s, {spoken} words", flush=True)
    result = {"machine": machine.describe(), "seconds": seconds, "words": spoken, "runs": []}
    for clients in map(int, a.clients.split(",")):
        with contextlib.ExitStack() as up:
            ports = []
            for name, kind, path in engines:
                pid, port = up.enter_context(server(command(kind, path, a, clients, max(c[1] for c in clips.values()))))
                hear(port, min(clips.values(), key=lambda c: c[1])[0])
                ports.append((name, pid, port))
            took, waits, wrong, last = ({n: [] for n, _, _ in ports} for _ in range(4))
            names = list(clips)
            size = clients if clients == 1 else 2 * clients
            turns = [names[i:i + size] for i in range(0, len(names), size)] * a.rounds
            for i, turn in enumerate(turns):
                for name, _, port in ports[:: -1 if i % 2 else 1]:
                    heard, t = run(port, {k: clips[k] for k in turn}, clients)
                    took[name].append(t)
                    waits[name] += [s for _, s in heard.values()]
                    wrong[name] += [errors(words(t), words(refs[k])) for k, (t, _) in heard.items()]
                    if i * size < len(names):
                        last[name] += [(k, t) for k, (t, _) in heard.items()]
            for name, pid, _ in ports:
                peak, private = memory(pid)
                one = {"engine": name, "clients": clients, "times_real_time": seconds * a.rounds / sum(took[name]),
                       "median_wait": statistics.median(waits[name]), "error_rate": sum(wrong[name]) / spoken / a.rounds,
                       "peak_bytes": peak, "private_bytes": private, "turns": took[name],
                       "heard": dict(sorted(last[name]))}
                line = f"{clients} clients, {name}: {one['times_real_time']:.1f}x real time, median wait {one['median_wait']:.2f} s, " \
                       f"{100 * one['error_rate']:.1f}% of words wrong, {peak / 2**20:.0f} MiB"
                if name != ports[0][0]:
                    ratios = [t / f for f, t in zip(took[ports[0][0]], took[name])]
                    one["time_against_first"] = statistics.median(ratios)
                    line += f"; takes {one['time_against_first']:.2f} times as long as {ports[0][0]} (median), " \
                            f"slower in {sum(r > 1 for r in ratios)} of {len(ratios)} turns"
                result["runs"].append(one)
                print(line, flush=True)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump(result, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
