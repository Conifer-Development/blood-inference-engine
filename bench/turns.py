#!/usr/bin/env python3
"""Whether bie finds the turns of a speaker by itself: how many it cuts in two, how many it doesn't end, and how long it takes.

  bench/turns.py --bie bie --asr FOLDER --set SET [--split last] [--silence 500] [--clients 16] [--real-time] [--by-hand]

SET is a folder from turn_set.py: NAME.wav (16 kHz) and NAME.json with `words`, [start, end, text] each, and `speech`, the stretches where
the speaker can be heard, all in seconds. A turn is speech with no gap of half a second. It counts as

  cut      if the server says it ended while it goes on,
  missed   if the server hears nothing of it,
  no end   if at least 1.5 seconds without speech follow and the server ends nothing before the next turn.

`end` is the time from the end of the speech to the end the server gives, in the sound itself. With --real-time the sound comes as from a
microphone, and `told` and `text` are when the client has speech_stopped and the whole text, after the end of the speech. With --by-hand
the server isn't asked for turns, and each recording is committed at its end. Word errors are against `words`, without punctuation.

With --fixed -46 no server is asked at all. Instead a turn is what is louder than that many dB of full scale, which is the simplest way.
"""

import argparse
import array
import asyncio
import base64
import collections
import concurrent.futures
import glob
import json
import os
import re
import signal
import sys
import time
import wave

import live

GAP = 0.5  # seconds without speech that part two turns
PAUSE = 1.5  # seconds after which a turn should have been ended


def join(speech):
    """The turns in stretches of speech, without those under a tenth of a second."""
    turns = []
    for a, b in speech:
        if turns and a - turns[-1][1] < GAP:
            turns[-1][1] = b
            turns[-1][2] += b - a
        else:
            turns.append([a, b, b - a])
    return [(a, b) for a, b, loud in turns if loud > 0.099]


def score(speech, length, found):
    """Counts what went wrong. `found` has [start, end] for each turn the server told of, with None if it didn't end."""
    turns = join(speech)
    c = collections.Counter(turns=len(turns), minutes=length / 60, speech=sum(b - a for a, b in speech))
    ends = []
    spans = [(a, length if b is None else b) for a, b in found]
    c["lost"] = sum(b - a - sum(max(0, min(b, e) - max(a, s)) for s, e in spans) for a, b in speech)
    c["missed"] = sum(not any(s < b and e > a for s, e in spans) for a, b in turns)
    c["empty"] = sum(not any(a < e and b > s + 0.2 for a, b in turns) for s, e in spans)
    c["cut"] = sum(any(a + 0.05 < e < b - 0.05 for a, b in turns) for _, e in found if e is not None)
    for i, (a, b) in enumerate(turns):
        after = turns[i + 1][0] if i + 1 < len(turns) else length
        if after - b < PAUSE or not any(s < b and e > b - 0.3 for s, e in spans):
            continue
        c["pauses"] += 1
        end = next((k for k, (s, e) in enumerate(found) if e is not None and e >= b - 0.05 and s < b), None)
        if end is None or found[end][1] >= after:
            c["no end"] += 1
        else:
            ends.append((b, end))
    return c, ends


def by_level(pcm, least, silence, prefix):
    """The turns by a fixed level: three loud frames of 20 ms among five begin one, and `silence` ms without any end it."""
    x = array.array("h", pcm)
    found, recent, last = [], collections.deque(maxlen=5), 0
    talking = False
    for i in range(len(x) // 480):
        part = x[480 * i:480 * i + 480]
        loud = sum(map(int.__mul__, part, part)) > 480 * 32768 ** 2 * 10 ** (least / 10)
        if talking:
            if loud:
                last = i
            elif (i - last) * 20 >= silence:
                found[-1][1] = (i + 1) / 50
                talking = False
                recent.clear()
        else:
            recent.append(loud)
            if loud and sum(recent) >= 3:
                found.append([max(0, 20 * (i - 4) - prefix) / 1000, None])
                talking, last = True, i
    return found


def plain(text):
    return re.sub(r"[^\w' ]", " ", text.lower().replace("-", " ")).split()


def errors(want, got):
    """Words to put in, take out or change to get from one list to the other."""
    row = list(range(len(got) + 1))
    for i, a in enumerate(want):
        last, row[0] = row[0], i + 1
        for j, b in enumerate(got):
            last, row[j + 1] = row[j + 1], min(row[j + 1] + 1, row[j] + 1, last + (a != b))
    return row[-1]


def at_24k(path):
    """A 16 kHz recording at 24 kHz, by straight lines. Speech has little where that is wrong."""
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            sys.exit(f"{path} isn't 16-bit mono sound at 16 kHz")
        x = array.array("h", w.readframes(w.getnframes() // 2 * 2))
    x.append(x[-1])
    x.append(x[-1])
    out = array.array("h", bytes(len(x) // 2 * 6 - 6))
    a, b, c = x[0:-2:2], x[1:-1:2], x[2::2]
    out[0::3] = a
    out[1::3] = array.array("h", [(p + 2 * q) // 3 for p, q in zip(a, b)])
    out[2::3] = array.array("h", [(2 * q + r) // 3 for q, r in zip(b, c)])
    return out.tobytes()


async def listen(port, settings, pcm, by_hand, real_time, start):
    """Plays a recording to the server. Answers with its turns [start, end], when each was told to be over and when its text came, and the texts."""
    r, w = await live.connect(port, settings)
    found, told, texts, came = [], {}, {}, {}
    items, waiting, over = [], set(), False

    async def speak():
        for i in range(0, len(pcm), live.PIECE):
            if real_time:
                await asyncio.sleep(max(0, start + min(i + live.PIECE, len(pcm)) / 48000 - time.perf_counter()))
            w.write(live.frame(json.dumps({"type": live.KEY + "append", "audio": base64.b64encode(pcm[i:i + live.PIECE]).decode()})))
            await w.drain()
        # The first is an error if no turn is open. The answer to the second says that no more turns come.
        w.write(live.frame(json.dumps({"type": live.KEY + "commit"})) + live.frame(json.dumps({"type": live.KEY + "clear"})))
        await w.drain()

    speaking = asyncio.create_task(speak())
    while not over or waiting:
        e = await live.read_event(r)
        now = time.perf_counter()
        kind = e["type"]
        if kind == live.KEY + "speech_started":
            found.append([e["audio_start_ms"] / 1000, None])
            items.append(e["item_id"])
        elif kind == live.KEY + "speech_stopped":
            found[-1][1] = e["audio_end_ms"] / 1000
            told[len(found) - 1] = now
        elif kind == live.KEY + "committed":
            if by_hand:
                items.append(e["item_id"])
            waiting.add(e["item_id"])
        elif kind == live.ITEM + "completed":
            texts[e["item_id"]] = e["transcript"]
            came[items.index(e["item_id"])] = now
            waiting.discard(e["item_id"])
        elif kind == live.KEY + "cleared":
            over = True
        elif kind not in (live.ITEM + "delta", live.ITEM + "tentative") and e.get("error", {}).get("code") != "input_audio_buffer_commit_empty":
            raise RuntimeError(e)
    await speaking
    w.close()
    return found, told, came, [texts.get(i, "") for i in items]


async def run(o, port, settings, tasks):
    out, left = {}, list(tasks)
    begin = time.perf_counter()

    async def one(k):
        # Not all at the same moment.
        await asyncio.sleep(0.5 * k / o.clients)
        while left:
            name, pcm = left.pop(0)
            start = time.perf_counter()
            out[name] = start, await listen(port, settings, pcm, o.by_hand, o.real_time, start)

    await asyncio.gather(*[one(k) for k in range(o.clients)])
    return out, time.perf_counter() - begin


def report(o, data, heard):
    """Prints a line for each kind of recording. Answers with the minutes of sound."""
    rows = collections.defaultdict(lambda: (collections.Counter(), [], [], []))
    for name, (start, (found, told, came, texts)) in heard.items():
        d = data[name]
        c, ends = score(d["speech"], d["length"], found)
        want = plain(" ".join(x[2] for x in d["words"]))
        c.update(words=len(want), errors=errors(want, plain(" ".join(texts))) if o.fixed is None else 0)
        for kind in [d["kind"], "all"]:
            total, end, first, text = rows[kind]
            total.update(c)
            end += [1000 * (found[k][1] - b) for b, k in ends]
            first += [1000 * (told[k] - start - b) for b, k in ends if k in told]
            text += [1000 * (came[k] - start - b) for b, k in ends if k in came]
    usual = ["meeting", "clean", "20 dB", "10 dB", "5 dB"]
    for kind in sorted(rows, key=lambda k: (k == "all", usual.index(k) if k in usual else len(usual), k)):
        c, end, first, text = rows[kind]
        out = {"kind": kind, "minutes": round(c["minutes"], 1)}
        if o.fixed is None:
            out["word_errors"] = round(100 * c["errors"] / c["words"], 1)
        if not o.by_hand:
            part = lambda a, b: round(100 * c[a] / max(c[b], 1e-9), 1)
            out.update(turns=c["turns"], cut=part("cut", "turns"), missed=part("missed", "turns"), lost_speech=part("lost", "speech"),
                       no_end=part("no end", "pauses"), empty_per_minute=round(c["empty"] / c["minutes"], 2), end_ms=live.spread(end))
            if o.real_time and o.fixed is None:
                out.update(told_ms=live.spread(first), text_ms=live.spread(text))
        print(json.dumps(out), flush=True)
    return rows["all"][0]["minutes"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bie")
    p.add_argument("--asr")
    p.add_argument("--vad", help="a network for --vad of bie serve")
    p.add_argument("--fixed", type=float, help="the level in dB, without a server")
    p.add_argument("--set", required=True)
    p.add_argument("--split", default="last", help="one or more, with commas")
    p.add_argument("--only", help="names that match this regular expression")
    p.add_argument("--clients", type=int, default=16)
    p.add_argument("--delay", default="low", choices=live.STEPS)
    p.add_argument("--silence", type=int, default=500)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--prefix", type=int, default=300)
    p.add_argument("--by-hand", action="store_true")
    p.add_argument("--real-time", action="store_true")
    p.add_argument("--seconds", type=float, default=1e9, help="only the first seconds of each recording")
    p.add_argument("--out", help="write everything the server told here")
    o = p.parse_args()
    data, tasks = {}, []
    for f in sorted(glob.glob(f"{o.set}/*.json")):
        d = json.load(open(f))
        name = os.path.basename(f)[:-5]
        if d["split"] in o.split.split(",") and re.search(o.only or "", name):
            pcm = at_24k(f[:-4] + "wav")[:int(min(o.seconds, 1e6) * 24000) * 2]
            d["length"] = len(pcm) / 48000
            d["words"] = [x for x in d["words"] if x[1] <= d["length"]]
            d["speech"] = [x for x in d["speech"] if x[1] <= d["length"]]
            data[name] = d
            tasks.append((name, pcm))
    # With more clients than recordings, some say the same.
    for i in range(len(tasks), o.clients):
        name, pcm = tasks[i - len(data)]
        data[f"{name}+"] = data[name]
        tasks.append((f"{name}+", pcm))
    tasks.sort(key=lambda t: -len(t[1]))
    if o.fixed is not None:
        with concurrent.futures.ProcessPoolExecutor() as pool:
            jobs = {name: pool.submit(by_level, pcm, o.fixed, o.silence, o.prefix) for name, pcm in tasks}
            report(o, data, {name: (0, (j.result(), {}, {}, [])) for name, j in jobs.items()})
        return
    rule = None if o.by_hand else {"type": "server_vad", "threshold": o.threshold, "prefix_padding_ms": o.prefix, "silence_duration_ms": o.silence}
    server, port, model = live.serve(o.bie, o.asr, ["--vad", o.vad] if o.vad else [])
    settings = {"type": "transcription", "audio": {"input": {"transcription": {"model": model, "delay": o.delay}, "turn_detection": rule}}}
    try:
        cpu, steal = live.cpu_seconds(server.pid), live.stolen()
        heard, took = asyncio.run(run(o, port, settings, tasks))
        cpu, steal = live.cpu_seconds(server.pid) - cpu, live.stolen() - steal
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(40)
    minutes = report(o, data, heard)
    print(json.dumps({"clients": o.clients, "seconds": round(took, 1), "cpus": round(cpu / took, 2), "stolen_cpus": round(steal / took, 2),
                      "cpu_per_minute_of_sound": round(cpu / minutes, 3)}))
    if o.out:
        with open(o.out, "w") as f:
            json.dump({name: {"turns": found, "texts": texts} for name, (_, (found, _, _, texts)) in sorted(heard.items())}, f, indent=1)


if __name__ == "__main__":
    main()
