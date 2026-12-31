#!/usr/bin/env python3
"""Measures a voice assistant: from the end of what someone said to the first sound of the answer.

    bench/assistant.py --sound short.wav --clients 1,4 \\
        fast=./bie=CHAT.gguf=SpeedASR-v1-65M=kitten-tts-2-pico qwen=./bie=CHAT.gguf=ASR.gguf+MMPROJ.gguf=TTS.gguf+CODEC.gguf

Every engine is NAME=PROGRAM=CHAT=LISTENER=SPEAKER, one server with three models. `+--fast-voice` behind a Kitten folder is passed on. A client sends the recording, asks the chat model for an
answer to what was heard, and has the first sentence spoken as soon as it is there, while the rest is still being written. The servers
run at the same time and take turns, in the opposite order every other round.
"""
import argparse
import http.client
import json
import re
import statistics
import subprocess
import threading
import time

import machine

EDGE = "5b1e6e0c"
STAGES = ["heard", "sentence", "sound"]


class Server:
    def __init__(self, spec, slots):
        self.name, program, chat, ears, mouth = spec.split("=")
        command = [program, "serve", chat, "--port", "0", "--slots", str(slots)]
        for option, second, files in (("--asr", "--mmproj", ears), ("--tts", "--codec", mouth)):
            first, *rest = files.split("+")
            command += [option, first] + (rest if rest[:1] == ["--fast-voice"] else [second, rest[0]] if rest else [])
        self.process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
        self.port = int(self.process.stderr.readline().rsplit(":", 1)[1])
        self.times, self.said = [], set()

    def post(self, path, body, kind="application/json"):
        c = http.client.HTTPConnection("127.0.0.1", self.port)
        c.request("POST", path, body, {"Content-Type": kind})
        reply = c.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"{self.name} answered {reply.status} to {path}: {reply.read()[:300]}")
        return c, reply

    def answer(self, sound, salt, out):
        """The seconds until the words are known, the first sentence of the answer is, and it can be heard."""
        body = f'--{EDGE}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'.encode() + sound + f"\r\n--{EDGE}--\r\n".encode()
        start = time.perf_counter()
        c, reply = self.post("/v1/audio/transcriptions", body, f"multipart/form-data; boundary={EDGE}")
        words = json.loads(reply.read())["text"]
        c.close()
        heard = time.perf_counter() - start
        # `salt` stands for the time of day. The server reuses what it computed for the text before it, as it would in use.
        talk = [{"role": "system", "content": f"You are a voice assistant. Answer in one or two short sentences. Request {salt}."}, {"role": "user", "content": words}]
        chat, reply = self.post("/v1/chat/completions", json.dumps({"messages": talk, "stream": True, "max_tokens": 60, "temperature": 0}))
        text, sentence = "", None
        while line := reply.readline():
            if not line.startswith(b"data: {"):
                continue
            text += json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            if m := re.match(r"\s*(.{8,}?[.!?])(\s|$)", text, re.S):
                sentence = m[1]
                break
        sentence = sentence or text
        written = time.perf_counter() - start
        rest = threading.Thread(target=reply.read)
        rest.start()
        c, reply = self.post("/v1/audio/speech", json.dumps({"input": sentence, "response_format": "pcm"}))
        reply.read1(65536)
        first = time.perf_counter() - start
        reply.read()
        c.close()
        rest.join()
        chat.close()
        self.said.add((words, sentence))
        out.append((heard, written, first))

    def turn(self, sound, clients, salt):
        out = []
        threads = [threading.Thread(target=self.answer, args=(sound, f"{salt}-{k}", out)) for k in range(clients)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if len(out) < clients:
            raise SystemExit("a client failed")
        self.times += out
        return statistics.median(t[2] for t in out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engines", nargs="+")
    p.add_argument("--sound", required=True)
    p.add_argument("--clients", default="1")
    p.add_argument("--rounds", type=int, default=7)
    o = p.parse_args()
    with open(o.sound, "rb") as f:
        sound = f.read()
    counts = [int(c) for c in o.clients.split(",")]
    servers = [Server(e, max(4, *counts)) for e in o.engines]
    try:
        for s in servers:
            s.turn(sound, 1, "warm")
        for clients in counts:
            totals = [[] for _ in servers]
            for s in servers:
                s.times = []
            for i in range(o.rounds):
                order = list(enumerate(servers))
                for k, s in order if i % 2 == 0 else reversed(order):
                    totals[k].append(s.turn(sound, clients, f"{clients}-{i}"))
            print(f"{clients} at once, {o.rounds} rounds, ms from the end of the recording (median, range):")
            for k, s in enumerate(servers):
                parts = []
                for j, stage in enumerate(STAGES):
                    ms = [t[j] * 1000 for t in s.times]
                    parts.append(f"{stage} {statistics.median(ms):.0f} ({min(ms):.0f} to {max(ms):.0f})")
                line = f"  {s.name:8} {', '.join(parts)}"
                if k:
                    ratio = [b / a for a, b in zip(totals[0], totals[k])]
                    line += f"; {servers[0].name} is {statistics.median(ratio):.1f} times as fast ({min(ratio):.1f} to {max(ratio):.1f})"
                print(line, flush=True)
        for s in servers:
            with open(f"/proc/{machine.worker(s.process.pid)}/status") as f:
                peak = next(int(line.split()[1]) // 1024 for line in f if line.startswith("VmHWM"))
            print(f"{s.name}: peak {peak} MiB; {sorted(s.said)[0]}")
    finally:
        for s in servers:
            s.process.kill()
            s.process.wait()


if __name__ == "__main__":
    main()
