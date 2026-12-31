#!/usr/bin/env python3
"""Measures speech servers with short sentences: seconds of speech made in one second, first sound, and peak memory.

    bench/kitten.py --clients 1,16 --seconds 20 pico=./bie=kitten-tts-2-pico qwen=./bie=TTS.gguf=CODEC.gguf

Every engine is NAME=PROGRAM=MODEL[=CODEC], or NAME=PROGRAM=MODEL+--fast-voice. The servers run at the same time and take turns, in the opposite order every other
round. In a turn every client asks for a sentence, and for the next one when the first has ended.
"""
import argparse
import http.client
import json
import statistics
import subprocess
import threading
import time

import machine

LINES = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
    "The juice of lemons makes fine punch.",
]
BYTES_PER_SECOND = 48_000


class Server:
    def __init__(self, spec, clients):
        self.name, program, model, *codec = spec.split("=")
        command = [program, "serve", "--port", "0", "--tts", *model.split("+")]
        if codec:
            command += ["--codec", codec[0], "--slots", str(clients)]
        self.process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
        self.port = int(self.process.stderr.readline().rsplit(":", 1)[1])
        # Kitten voices are so fast that a turn needs more sentences to be measured well.
        self.sentences = 1 if codec else 6
        self.speeds, self.firsts = [], []

    def say(self, line, heard):
        c = http.client.HTTPConnection("127.0.0.1", self.port)
        start = time.perf_counter()
        c.request("POST", "/v1/audio/speech", json.dumps({"input": line, "response_format": "pcm"}))
        reply = c.getresponse()
        size = len(reply.read1(65536))
        first = time.perf_counter() - start
        while part := reply.read1(1 << 20):
            size += len(part)
        c.close()
        if reply.status != 200:
            raise SystemExit(f"{self.name} answered {reply.status}")
        heard.append((size / BYTES_PER_SECOND, first))

    def turn(self, clients):
        heard = []

        def client(k):
            for i in range(self.sentences):
                self.say(LINES[(k + i) % len(LINES)], heard)

        threads = [threading.Thread(target=client, args=(k,)) for k in range(clients)]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.speeds.append(sum(s for s, _ in heard) / (time.perf_counter() - start))
        self.firsts += [f * 1000 for _, f in heard]

    def report(self, clients):
        with open(f"/proc/{machine.worker(self.process.pid)}/status") as f:
            peak = next(int(line.split()[1]) // 1024 for line in f if line.startswith("VmHWM"))
        s, f = self.speeds, sorted(self.firsts)
        print(f"{clients:3} clients  {self.name:8} {statistics.median(s):6.1f} times real time ({min(s):.1f} to {max(s):.1f}, {len(s)} rounds)"
              f"  first sound {statistics.median(f):4.0f} ms, 95% under {f[int(len(f) * 0.95)]:4.0f}  peak {peak} MB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engines", nargs="+")
    p.add_argument("--clients", default="1,4,16")
    p.add_argument("--seconds", type=float, default=20)
    o = p.parse_args()
    for clients in map(int, o.clients.split(",")):
        servers = [Server(e, clients) for e in o.engines]
        try:
            for s in servers:
                s.turn(clients)
                s.speeds, s.firsts = [], []
            end, rounds = time.time() + o.seconds, 0
            while time.time() < end or rounds < 4:
                for s in servers if rounds % 2 == 0 else reversed(servers):
                    s.turn(clients)
                rounds += 1
            for s in servers:
                s.report(clients)
        finally:
            for s in servers:
                s.process.kill()
                s.process.wait()


if __name__ == "__main__":
    main()
