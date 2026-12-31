#!/usr/bin/env python3
"""Measures transcription servers with recordings of any length: seconds of sound written down in one second, first text, and peak memory.

    bench/listen.py fast=./bie=SpeedASR-v1-65M qwen=./bie=ASR.gguf=MMPROJ.gguf --sound short.wav --sound a.wav,b.wav,c.wav,d.wav

Every engine is NAME=PROGRAM=MODEL[=MMPROJ], or NAME=:PORT for a server that runs already. Recordings with commas between them are sent
at once, each by a client of its own. The servers run at the same time and take turns, in the opposite order every other round.
For wrong words, and for llama.cpp, see hear.py.
"""
import argparse
import http.client
import json
import os
import statistics
import subprocess
import threading
import time
import wave

import machine

EDGE = "5b1e6e0c"


def form(path):
    fields = "".join(f'--{EDGE}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in (("language", "en"), ("stream", "true")))
    head = fields + f'--{EDGE}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
    with open(path, "rb") as f:
        return head.encode() + f.read() + f"\r\n--{EDGE}--\r\n".encode()


class Server:
    def __init__(self, spec, slots):
        self.name, program, *files = spec.split("=")
        self.process = None
        if program.startswith(":"):
            self.port = int(program[1:])
        else:
            command = [program, "serve", "--asr", files[0], "--port", "0"]
            if files[1:]:
                command += ["--mmproj", files[1], "--slots", str(slots)]
            self.process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
            self.port = int(self.process.stderr.readline().rsplit(":", 1)[1])
        self.took, self.firsts, self.texts = {}, {}, {}

    def hear(self, path, body, out):
        c = http.client.HTTPConnection("127.0.0.1", self.port)
        start = time.perf_counter()
        c.request("POST", "/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={EDGE}"})
        reply = c.getresponse()
        first, text = None, None
        while line := reply.readline():
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if first is None and event.get("delta", "").strip():
                first = time.perf_counter() - start
            if event.get("type") == "transcript.text.done":
                text = event["text"]
        c.close()
        out.append((path, first, text, reply.status))

    def turn(self, group, bodies):
        out = []
        threads = [threading.Thread(target=self.hear, args=(p, bodies[p], out)) for p in group.split(",")]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.took.setdefault(group, []).append(time.perf_counter() - start)
        for path, first, text, status in out:
            if text is None:
                raise SystemExit(f"{self.name} answered {status} to {path}")
            self.firsts.setdefault(group, []).append((first or 0) * 1000)
            self.texts.setdefault(path, set()).add(text)
        if len(out) < len(threads):
            raise SystemExit(f"{self.name} dropped a connection")

    def peak(self):
        if not self.process:
            return "?"
        with open(f"/proc/{machine.worker(self.process.pid)}/status") as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith("VmHWM"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engines", nargs="+")
    p.add_argument("--sound", action="append", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--slots", type=int, default=4, help="for models in two files")
    p.add_argument("--texts", action="store_true", help="also print what was heard")
    o = p.parse_args()
    paths = {p for group in o.sound for p in group.split(",")}
    bodies, long = {path: form(path) for path in paths}, {}
    for path in paths:
        with wave.open(path) as w:
            long[path] = w.getnframes() / w.getframerate()
    servers = [Server(e, o.slots) for e in o.engines]
    try:
        for s in servers:
            for group in o.sound:
                s.turn(group, bodies)
            s.took, s.firsts = {}, {}
        for i in range(o.rounds):
            for group in o.sound:
                for s in servers if i % 2 == 0 else reversed(servers):
                    s.turn(group, bodies)
        for group in o.sound:
            seconds = sum(long[p] for p in group.split(","))
            print(f"{group.count(',') + 1} at once, {seconds:.0f} s: {', '.join(os.path.basename(p) for p in group.split(','))}")
            for s in servers:
                r, f = [seconds / t for t in s.took[group]], s.firsts[group]
                line = f"  {s.name:8} {statistics.median(r):6.1f} times real time ({min(r):.1f} to {max(r):.1f})  first text {statistics.median(f):5.0f} ms ({min(f):.0f} to {max(f):.0f})"
                if s is not servers[0]:
                    ratio = [b / a for a, b in zip(servers[0].took[group], s.took[group])]
                    line += f"  {servers[0].name} is {statistics.median(ratio):.2f} times as fast ({min(ratio):.2f} to {max(ratio):.2f})"
                print(line, flush=True)
        for s in servers:
            print(f"{s.name}: peak {s.peak()} MiB, {sum(len(t) > 1 for t in s.texts.values())} of {len(s.texts)} recordings with more than one text")
            for path, texts in s.texts.items() if o.texts else ():
                print(f"  {os.path.basename(path)}: {' | '.join(sorted(texts))}")
    finally:
        for s in servers:
            if s.process:
                s.process.kill()
                s.process.wait()


if __name__ == "__main__":
    main()
