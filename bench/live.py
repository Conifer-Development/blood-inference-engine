#!/usr/bin/env python3
"""Live transcription over /v1/realtime: how long words take to appear, and whether the texts are right.

  blood build --release bie.app.live_check.main -o live-check
  bench/live.py --bie bie --check live-check --asr FOLDER --clients 1,8,32 [--delay low] [--seconds 40] [--upload FILE.wav] FILE.wav...

Each client sends its own recordings one after the other, in pieces of 100 ms, each when a microphone would have it, and commits at the
end of each. live-check says when each word was spoken, going by a pass over the whole recording, and what text `Live` comes to without
a server. A word counts as shown when the client first has it in its place, spelled as in the end, and as settled when a delta brings
it. Both delays include the 100 ms that a piece takes to fill. With --upload, another client has that recording transcribed again and
again meanwhile. The clients run on the same machine as the server. Needs Python 3.9 and nothing else.
"""

import argparse
import asyncio
import base64
import difflib
import json
import os
import random
import re
import signal
import subprocess
import tempfile
import time
import urllib.request
import uuid

import machine

PIECE = 4800  # bytes: 100 ms of 16-bit samples at 24 kHz
STEPS = {"minimal": 100, "low": 200, "medium": 500, "high": 1000, "xhigh": 2000}
KEY = "input_audio_buffer."
ITEM = "conversation.item.input_audio_transcription."


def plain(text):
    return re.sub(r"[.,?]", "", text.lower()).split()


def frame(text):
    data = text.encode()
    n = len(data)
    size = bytes([0x80 | n]) if n < 126 else b"\xfe" + n.to_bytes(2, "big") if n < 65536 else b"\xff" + n.to_bytes(8, "big")
    # Masked with zeros, which changes nothing and is still a mask.
    return b"\x81" + size + bytes(4) + data


async def read_event(r):
    a, b = await r.readexactly(2)
    n = b & 127
    if n > 125:
        n = int.from_bytes(await r.readexactly(2 if n == 126 else 8), "big")
    data = await r.readexactly(n)
    if a != 0x81:
        raise RuntimeError(f"unexpected frame {a:#x} {data!r}")
    return json.loads(data)


async def connect(port, settings):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write(b"GET /v1/realtime?intent=transcription HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            b"Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: " + base64.b64encode(os.urandom(16)) + b"\r\n\r\n")
    head = await r.readuntil(b"\r\n\r\n")
    if b" 101 " not in head:
        raise RuntimeError(head.decode())
    w.write(frame(json.dumps({"type": "session.update", "session": settings})))
    for want in ["session.created", "session.updated"]:
        e = await read_event(r)
        if e["type"] != want:
            raise RuntimeError(e)
    return r, w


class Turn:
    """One recording: when it began, what the client has seen of it, and when."""

    def __init__(self, ref, start):
        self.ref, self.start = ref, start
        self.sent = None      # when the commit went out
        self.done = None      # when the whole text came
        self.said = ""
        self.settled = []     # (time, words settled so far)
        self.shown = []       # (time, all words on show)
        self.text = None


async def client(port, settings, refs, sound, begin):
    r, w = await connect(port, settings)
    turns, waiting = [], []

    async def speak():
        at = begin
        for ref in refs:
            t = Turn(ref, at)
            turns.append(t)
            waiting.append(t)
            pcm = sound[ref["name"]]
            for i in range(0, len(pcm), PIECE):
                piece = pcm[i:i + PIECE]
                # A microphone has a piece when its last sample is there.
                at += len(piece) / 48000
                await asyncio.sleep(max(0, at - time.perf_counter()))
                w.write(frame(json.dumps({"type": KEY + "append", "audio": base64.b64encode(piece).decode()})))
            w.write(frame(json.dumps({"type": KEY + "commit"})))
            t.sent = time.perf_counter()
            await w.drain()

    speaking = asyncio.create_task(speak())
    items = {}
    done = 0
    while done < len(refs):
        e = await read_event(r)
        now = time.perf_counter()
        kind = e["type"]
        if kind.startswith(KEY):
            continue
        if not kind.startswith(ITEM):
            raise RuntimeError(e)
        # The items come in the order of the turns.
        t = items.setdefault(e["item_id"], turns[len(items)] if len(items) < len(turns) else None)
        kind = kind[len(ITEM):]
        if kind == "delta":
            t.said += e["delta"]
            t.settled.append((now, plain(t.said)))
            t.shown.append((now, plain(t.said)))
        elif kind == "tentative":
            t.shown.append((now, plain(t.said + e["text"])))
        elif kind == "completed":
            t.done, t.text = now, e["transcript"]
            done += 1
        else:
            raise RuntimeError(e)
    await speaking
    w.close()
    return turns


def delays(t):
    """For each word that both passes heard: milliseconds from its end until it was shown, and until it was settled."""
    final = plain(t.text)
    shown, settled = [], []
    for a, b, n in difflib.SequenceMatcher(None, t.ref["words"], final, autojunk=False).get_matching_blocks():
        for k in range(n):
            spoken = t.start + t.ref["ends"][a + k] / 1000
            for out, seen in [(shown, t.shown), (settled, t.settled)]:
                when = next((at for at, ws in seen if len(ws) > b + k and ws[b + k] == final[b + k]), t.done)
                out.append((when - spoken) * 1000)
    return shown, settled


def spread(xs):
    xs = sorted(xs)
    return {p: round(xs[min(len(xs) - 1, int(len(xs) * p / 100))]) for p in [50, 95, 99]} if xs else {}


def cpu_seconds(pid):
    f = open(f"/proc/{machine.worker(pid)}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def stolen():
    """CPU seconds that the host has kept from this machine."""
    return int(open("/proc/stat").readline().split()[8]) / os.sysconf("SC_CLK_TCK")


def memory_mb(pid):
    return next(int(x.split()[1]) // 1024 for x in open(f"/proc/{machine.worker(pid)}/status") if x.startswith("VmRSS"))


async def upload(port, path, times):
    """Has a file transcribed again and again, on a thread of its own, until it is cancelled."""
    data = open(path, "rb").read()
    mark = uuid.uuid4().hex
    body = (f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n').encode() + data + f"\r\n--{mark}--\r\n".encode()
    url = f"http://127.0.0.1:{port}/v1/audio/transcriptions"

    def once():
        t = time.perf_counter()
        q = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={mark}"})
        text = json.load(urllib.request.urlopen(q))["text"]
        times.append(time.perf_counter() - t)
        return text

    while True:
        await asyncio.to_thread(once)


async def run(port, pid, n, settings, refs, sound, seconds, uploaded):
    """`n` clients for about `seconds`."""
    lists = []
    left = list(refs)
    for i in range(n):
        mine, long = [], 0
        while long < seconds:
            if not left:
                left = list(refs)
            mine.append(left.pop(0))
            long += len(sound[mine[-1]["name"]]) / 48000
        lists.append(mine)
    times = []
    other = asyncio.create_task(upload(port, uploaded, times)) if uploaded else None
    if other:
        await asyncio.sleep(1)
        times.clear()
    cpu, steal, start = cpu_seconds(pid), stolen(), time.perf_counter()
    # Not all at the same moment, as people wouldn't be.
    all_turns = await asyncio.gather(*[client(port, settings, mine, sound, start + 0.2 + 0.5 * i / n) for i, mine in enumerate(lists)])
    took = time.perf_counter() - start
    out = {"clients": n, "cpus": round((cpu_seconds(pid) - cpu) / took, 2), "stolen_cpus": round((stolen() - steal) / took, 2), "rss_mb": memory_mb(pid)}
    if other:
        other.cancel()
        out["uploads"] = {"done": len(times), "ms": spread([1000 * t for t in times])}
    shown, settled, ends, wrong = [], [], [], []
    for t in [t for turns in all_turns for t in turns]:
        a, b = delays(t)
        shown += a
        settled += b
        ends.append((t.done - t.sent) * 1000)
        if t.text != t.ref["text"]:
            wrong.append((t.ref["name"], t.ref["text"], t.text))
    out.update(turns=len(ends), words=len(shown), shown_ms=spread(shown), settled_ms=spread(settled), end_ms=spread(ends), other_texts=len(wrong))
    return out, wrong


def serve(bie, asr, also=()):
    """Starts a server. Answers with it, its port and the name of the model that listens."""
    server = subprocess.Popen([bie, "serve", "--asr", asr, "--port", "0", *also], stderr=subprocess.PIPE, text=True)
    port = int(server.stderr.readline().rsplit(":", 1)[1])
    models = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models"))["data"]
    # With more models, the one that listens comes after the one that chats.
    return server, port, next(m["id"] for m in models if m["id"] == os.path.basename(os.path.abspath(asr)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bie", required=True)
    p.add_argument("--check", required=True)
    p.add_argument("--asr", required=True)
    p.add_argument("--clients", default="1,8,32")
    p.add_argument("--delay", default="low", choices=STEPS)
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--upload")
    p.add_argument("--also", default="", help="more arguments for bie serve, such as other models")
    p.add_argument("--seed", type=int, default=0, help="who says what: shuffles the recordings")
    p.add_argument("--show", type=int, default=0, help="print this many texts that differ")
    p.add_argument("--keep", help="keep what live-check says about these files in this folder, for the next run")
    p.add_argument("--out")
    p.add_argument("files", nargs="+")
    o = p.parse_args()
    with tempfile.TemporaryDirectory() as dir:
        if o.keep:
            dir = f"{o.keep}/{o.delay}"
            os.makedirs(dir, exist_ok=True)
        if not os.path.exists(f"{dir}/refs"):
            lines = subprocess.run([o.check, o.asr, str(STEPS[o.delay]), dir, *o.files], check=True, capture_output=True, text=True).stdout
            with open(f"{dir}/refs", "w") as f:
                f.write(lines)
        refs = [json.loads(x) for x in open(f"{dir}/refs")]
        random.Random(o.seed).shuffle(refs)
        sound = {r["name"]: open(f"{dir}/{r['name']}.pcm", "rb").read() for r in refs}
    server, port, model = serve(o.bie, o.asr, o.also.split())
    results = []
    try:
        settings = {"type": "transcription", "include": ["item.input_audio_transcription.tentative"],
                    "audio": {"input": {"transcription": {"model": model, "delay": o.delay}, "turn_detection": None}}}
        asyncio.run(run(port, server.pid, 1, settings, refs, sound, 2, None))
        for n in map(int, o.clients.split(",")):
            out, wrong = asyncio.run(run(port, server.pid, n, settings, refs, sound, o.seconds, o.upload))
            results.append(out)
            print(json.dumps(out), flush=True)
            for name, want, got in wrong[:o.show]:
                print(f"  {name}\n    alone:  {want}\n    server: {got}")
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(40)
    if o.out:
        with open(o.out, "w") as f:
            json.dump({"machine": machine.describe(), "delay": o.delay, "seed": o.seed, "seconds": o.seconds, "upload": bool(o.upload), "runs": results}, f, indent=1)


if __name__ == "__main__":
    main()
