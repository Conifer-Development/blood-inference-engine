#!/usr/bin/env python3
"""Speech: how fast several servers say the same sentences, and whether a transcriber understands them.

  bench/speak.py --tts TALKER.gguf --codec CODEC.gguf --asr ASR.gguf --mmproj MMPROJ.gguf \\
      --engine bie=bie:BINARY --engine qwentts.cpp=qwentts:BUILD_DIR [--clients 1,4] [--rounds 1] [--out FILE.json]

An engine can name a talker of its own: --engine 'NAME=bie:BINARY OTHER.gguf'. All servers are up at the same time, and
one works while the others wait: each says the same sentences in turn, and who goes first changes every turn. Voices are
sampled, so each engine says a sentence a little differently, and times are per second of speech. The first bie writes
down what every engine said. Needs Python 3.9 and nothing else.
"""

import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import threading
import time
import types
import urllib.request
import wave

import hear
import machine

# From the Harvard sentences (IEEE, 1969).
LINES = """The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background.
It is easy to tell the depth of a well. These days a chicken leg is a rare dish.
Rice is often served in round bowls. The juice of lemons makes fine punch.
The box was thrown beside the parked truck. The hogs were fed chopped corn and garbage.
Four hours of steady work faced us. A large size in stockings is hard to sell.
The boy was there when the sun rose. A rod is used to catch pink salmon.
The source of the huge river is the clear spring. Kick the ball straight and follow through.
Help the woman get back to her feet. A pot of tea helps to pass the evening.""".splitlines()
VOICES = ["ryan", "serena", "aiden", "vivian"]
RATE = 24000


def command(kind, path, talker, a, slots):
    if kind == "bie":
        return [path, "serve", "--tts", talker, "--codec", a.codec, "--slots", slots]
    return [os.path.join(path, "tts-server"), "--model", talker, "--codec", a.codec, "--max-batch", slots]


def say(port, i, form):
    """Line `i` as 16-bit samples, the seconds until the first of them, and until the last."""
    body = json.dumps({"input": LINES[i], "voice": VOICES[i % len(VOICES)], "language": "English", "seed": i, "response_format": form})
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", body.encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(r, timeout=300) as answer:
        sound = answer.read1()
        # The header of a WAV file can come long before any sound.
        while form == "wav" and len(sound) <= 44 and (piece := answer.read1()):
            sound += piece
        first = time.monotonic() - start
        while piece := answer.read1():
            sound += piece
    if form == "wav":
        sound = sound[sound.index(b"data") + 8:]
    return sound, first, time.monotonic() - start


def together(port, turn, form):
    """All lines of `turn` at once."""
    said, failed = {}, []

    def client(i):
        try:
            said[i] = say(port, i, form)
        except Exception as e:
            failed.append(f"line {i}: {e} {e.read()[:500] if hasattr(e, 'read') else ''}")

    threads = [threading.Thread(target=client, args=(i,)) for i in turn]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise RuntimeError(failed[0])
    return said, time.monotonic() - start


def as_wav(sound):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(sound)
    return f.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--tts", "--codec", "--asr", "--mmproj"):
        p.add_argument(name, required=True)
    p.add_argument("--engine", action="append", required=True)
    p.add_argument("--clients", default="1,4")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--format", choices=("pcm", "wav"), default="pcm", help="qwentts.cpp streams pcm, and makes a wav in one go")
    p.add_argument("--out")
    a = p.parse_args()
    engines = []
    for e in a.engine:
        name, _, rest = e.partition("=")
        kind, _, rest = rest.partition(":")
        path, _, talker = rest.partition(" ")
        if kind not in ("bie", "qwentts") or not path:
            p.error(f"not NAME=bie:PATH or NAME=qwentts:BUILD_DIR: {e!r}")
        engines.append(types.SimpleNamespace(name=name, kind=kind, path=os.path.expanduser(path), talker=talker or a.tts))
    judge = next((e.path for e in engines if e.kind == "bie"), None) or p.error("one engine must be bie, to transcribe")
    result = {"machine": machine.describe(), "runs": []}
    for clients in map(int, a.clients.split(",")):
        with contextlib.ExitStack() as up:
            for e in engines:
                e.pid, e.port = up.enter_context(hear.server(command(e.kind, e.path, e.talker, a, clients)))
                say(e.port, 0, a.format)
                e.turns, e.first, e.sounds = [], [], []
            turns = [range(i, min(i + clients, len(LINES))) for i in range(0, len(LINES), clients)] * a.rounds
            for i, turn in enumerate(turns):
                for e in engines[:: -1 if i % 2 else 1]:
                    said, took = together(e.port, turn, a.format)
                    e.first += [first for _, first, _ in said.values()]
                    e.turns.append((took, sum(len(s) for s, _, _ in said.values()) / 2 / RATE))
                    e.sounds += [(k, s) for k, (s, _, _) in said.items()]
            for e in engines:
                e.memory = hear.memory(e.pid)
        with hear.server(hear.command("bie", judge, a, 4, 0)) as (_, port):
            for e in engines:
                heard, _ = hear.run(port, {n: (as_wav(s), 0) for n, (_, s) in enumerate(e.sounds)}, 4)
                said = {n: hear.words(LINES[k]) for n, (k, _) in enumerate(e.sounds)}
                wrong = sum(hear.errors(hear.words(heard[n][0]), said[n]) for n in said)
                spoken = sum(map(len, said.values()))
                seconds = sum(s for _, s in e.turns)
                one = {"engine": e.name, "clients": clients, "times_real_time": seconds / sum(t for t, _ in e.turns),
                       "seconds": seconds, "median_first": statistics.median(e.first), "worst_first": max(e.first),
                       "words": spoken, "errors": wrong, "peak_bytes": e.memory[0], "private_bytes": e.memory[1], "turns": e.turns,
                       "heard": [(LINES[k], heard[n][0]) for n, (k, _) in enumerate(e.sounds)]}
                line = f"{clients} clients, {e.name}: {one['times_real_time']:.2f}x real time over {seconds:.0f} s, first sound after " \
                       f"{one['median_first']:.2f} s (at worst {one['worst_first']:.2f}), {wrong} of {spoken} words wrong, {e.memory[0] / 2**20:.0f} MiB"
                if e is not engines[0]:
                    ratios = [(t / s) / (ft / fs) for (t, s), (ft, fs) in zip(e.turns, engines[0].turns)]
                    one["time_against_first"] = statistics.median(ratios)
                    line += f"; takes {one['time_against_first']:.2f} times as long as {engines[0].name} (median), " \
                            f"slower in {sum(r > 1 for r in ratios)} of {len(ratios)} turns"
                result["runs"].append(one)
                print(line, flush=True)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump(result, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
