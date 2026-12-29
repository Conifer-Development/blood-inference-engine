#!/usr/bin/env python3
"""Makes recordings for turns.py: a folder of NAME.wav (16 kHz) and NAME.json {split, kind, noise, words, speech}, times in seconds.

  bench/turn_set.py meetings SPLIT WAVS ANNOTATIONS OUT
      WAVS has MEETING.Headset-N.wav of the AMI corpus, and ANNOTATIONS its manual annotations. Takes the five minutes in which
      each speaker says most.
  bench/turn_set.py mixes SPLIT CLIPS REFS NAMES NOISES SEED OUT
      Up to twelve times: clips named in the file NAMES from the folder CLIPS, one after another with 0.8 to 3 seconds between them, in
      silence and with a noise from the folder NOISES that is 20, 10 and 5 dB below them. REFS is what live_check says about the clips
      (`refs` in the folder that live.py --keep writes), for the ends of the words.

Needs numpy and soundfile.
"""

import glob
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as tree

import numpy as np
import soundfile

RATE = 16000
LONG = 300
FRAME = 320  # 20 ms


def levels(x, frame=FRAME):
    return 10 * np.log10(np.mean(x[:len(x) // frame * frame].reshape(-1, frame) ** 2, 1) + 1e-10)


def heard(words, clean):
    """Where the speaker can be heard: in their own words, and at most 22 dB under their usual level there."""
    e = levels(clean)
    inside = np.zeros(len(e), bool)
    for a, b, _ in words:
        inside[int(a * 50):int(b * 50) + 1] = True
    loud = inside & (e > np.percentile(e[inside], 75) - 22)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
    return [[int(a) / 50, int(b) / 50] for a, b in edges.reshape(-1, 2)]


def put(out, name, x, clean, **about):
    os.makedirs(out, exist_ok=True)
    soundfile.write(f"{out}/{name}.wav", np.clip(x, -1, 1), RATE, subtype="PCM_16")
    with open(f"{out}/{name}.json", "w") as f:
        json.dump(dict(about, speech=heard(about["words"], clean)), f)


def read(path):
    x, rate = soundfile.read(path, dtype="float32")
    assert rate == RATE, path
    return x if x.ndim == 1 else x[:, 0]


def meetings(split, wavs, notes, out):
    who = {}
    for m in tree.parse(f"{notes}/corpusResources/meetings.xml").getroot().iter("meeting"):
        for s in m.iter("speaker"):
            who[m.get("observation"), s.get("channel")] = s.get("{http://nite.sourceforge.net/}agent") or s.get("nxt_agent")
    for f in sorted(glob.glob(f"{wavs}/*.wav")):
        meeting, channel = re.match(r".*/(\w+)\.Headset-(\d)", f).groups()
        if (meeting, channel) not in who:
            continue
        x, words = read(f), []
        for w in tree.parse(f"{notes}/words/{meeting}.{who[meeting, channel]}.words.xml").getroot():
            if w.tag == "w" and w.get("punc") != "true" and w.get("starttime") and w.get("endtime") and (w.text or "").strip():
                words.append([float(w.get("starttime")), float(w.get("endtime")), w.text])
        words.sort()
        # The first two minutes are often spent on the microphones.
        first = max(range(120, max(121, len(x) // RATE - LONG), 30), key=lambda t: sum(t <= w[0] < t + LONG for w in words))
        x = x[first * RATE:(first + LONG) * RATE]
        put(out, f"ami_{meeting}_{channel}", x, x, split=split, kind="meeting",
            words=[[a - first, b - first, t] for a, b, t in words if a >= first and b <= first + LONG])


def level(x):
    """Of the louder half."""
    e = np.sort(np.mean(x[:len(x) // FRAME * FRAME].reshape(-1, FRAME) ** 2, 1))
    return np.sqrt(e[len(e) // 2:].mean())


def spoken(x):
    """Where the speech of a clip begins and ends."""
    e = levels(x, 160)
    on = np.nonzero(e > np.percentile(e, 95) - 30)[0]
    return on[0] / 100, (on[-1] + 1) / 100


def mixes(split, clips, refs, names, noises, seed, out):
    refs = {r["name"]: r for r in map(json.loads, open(refs))}
    names = [x.strip() for x in open(names) if x.strip() in refs]
    noises = sorted(glob.glob(f"{noises}/*.wav"))
    chance = random.Random(int(seed))
    chance.shuffle(names)
    for k in range(12):
        gap = chance.uniform(1, 3)
        parts, words, at = [np.zeros(int(gap * RATE), "float32")], [], gap
        while at < 75 and names:
            ref = refs[names.pop()]
            x = read(f"{clips}/{ref['name']}.wav")
            x = x * (0.05 / level(x))
            first, last = spoken(x)
            before = first
            for i, word in enumerate(ref["words"]):
                end = min(max(ref["ends"][i] / 1000, first + 0.05), last)
                # A word begins where the one before it ended, but at most 0.4 seconds before its own end.
                start = max(min(before, end), end - 0.4) if i else first
                words.append([at + start, at + (last if i + 1 == len(ref["words"]) else end), word])
                before = ref["ends"][i] / 1000
            gap = chance.uniform(0.8, 3)
            parts += [x, np.zeros(int(gap * RATE), "float32")]
            at += len(x) / RATE + gap
        if len(words) < 20:
            break
        x = np.concatenate(parts)
        noise = read(noises[k % len(noises)])
        noise = np.tile(noise, len(x) // len(noise) + 1)[:len(x)]
        # Even a silent room has a hiss, here 60 dB under the speech.
        clean = x + np.random.default_rng(k).normal(0, 0.05e-3, len(x)).astype("float32")
        for db in [None, 20, 10, 5]:
            y = clean if db is None else x + noise * (0.05 / 10 ** (db / 20) / np.sqrt(np.mean(noise ** 2)))
            put(out, f"mix_{split}_{k}_{db or 'clean'}", y, clean, split=split, kind=f"{db} dB" if db else "clean", words=words,
                noise=os.path.basename(noises[k % len(noises)]))


if __name__ == "__main__":
    make = {("meetings", 4): meetings, ("mixes", 7): mixes}.get((sys.argv[1] if len(sys.argv) > 1 else "", len(sys.argv) - 2))
    make(*sys.argv[2:]) if make else sys.exit(__doc__)
