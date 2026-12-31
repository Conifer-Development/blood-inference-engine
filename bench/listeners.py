#!/usr/bin/env python3
"""Compare the models that listen: wrong words, speed and memory of each, with the same recordings.

    curl -L https://www.openslr.org/resources/12/dev-clean.tar.gz | tar xz
    bench/listeners.py ./bie LibriSpeech/dev-clean SpeedASR-v1-65M Phonon-2.5 cohere-nano \\
        Qwen3-ASR-0.6B-Q8_0.gguf:mmproj-Qwen3-ASR-0.6B-Q8_0.gguf

Needs ffmpeg. Every model writes down 400 recordings, spread evenly over the set, four at a time. Then it gets
two minutes of them five times, and five seconds nine times. The medians count.
"""
import argparse, array, io, json, re, statistics, subprocess, threading, time, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RATE = 16000


def samples(path):
    run = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"],
                         capture_output=True, check=True)
    return array.array("h", run.stdout)


def words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


def wrong(ref, got):
    """The fewest words to change, add or drop."""
    row = list(range(len(got) + 1))
    for i, a in enumerate(ref, 1):
        left = [i]
        for j, b in enumerate(got, 1):
            left.append(min(row[j] + 1, left[-1] + 1, row[j - 1] + (a != b)))
        row = left
    return row[-1]


def wav(pcm):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


class Server:
    def __init__(self, bie, model, threads):
        folder, _, encoder = model.partition(":")
        # Without its keeper, the process we started is the one with the model.
        command = [bie, "serve", "--no-restart", "--asr", folder, "--port", "0", "--threads", str(threads)]
        self.process = subprocess.Popen(command + (["--mmproj", encoder] if encoder else []), stderr=subprocess.PIPE, text=True)
        for line in self.process.stderr:
            if found := re.search(r"http://\S*?:(\d+)", line):
                self.port = found[1]
                break
        else:
            raise SystemExit(f"{model} did not start")
        threading.Thread(target=lambda: [None for _ in self.process.stderr], daemon=True).start()

    def hear(self, pcm):
        body = b"".join(b'--cut\r\nContent-Disposition: form-data; name="' + name + b'\r\n\r\n' + value + b"\r\n"
                        for name, value in ((b'language"', b"en"), (b'file"; filename="a.wav"', wav(pcm)))) + b"--cut--\r\n"
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/transcriptions", body,
                                         {"Content-Type": "multipart/form-data; boundary=cut"})
        return json.load(urllib.request.urlopen(request, timeout=300))["text"]

    def seconds(self, pcm, times):
        def once():
            start = time.monotonic()
            self.hear(pcm)
            return time.monotonic() - start
        return statistics.median(once() for _ in range(times))

    def peak(self):
        status = Path(f"/proc/{self.process.pid}/status").read_text()
        return int(re.search(r"VmHWM:\s+(\d+)", status)[1]) // 1024


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bie")
    p.add_argument("recordings", type=Path)
    p.add_argument("model", nargs="+")
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--threads", type=int, default=8)
    o = p.parse_args()
    files = sorted(o.recordings.glob("*/*/*.flac"))
    files = files[::max(1, len(files) // o.count)][:o.count]
    said = {}
    for folder in {f.parent for f in files}:
        for line in next(folder.glob("*.trans.txt")).read_text().splitlines():
            name, text = line.split(" ", 1)
            said[name] = words(text)
    with ThreadPoolExecutor(8) as pool:
        sounds = list(pool.map(samples, files))
    long = array.array("h")
    for s in sounds:
        long += s + array.array("h", bytes(2 * RATE))
        if len(long) >= 120 * RATE:
            break
    total = sum(len(said[f.stem]) for f in files)
    print(f"| Model | Wrong words, of {total:,} | Sound written down in one second | 5 seconds take | Peak memory |\n|---|---|---|---|---|")
    for model in o.model:
        s = Server(o.bie, model, o.threads)
        try:
            s.hear(long[:5 * RATE])
            two, five = s.seconds(long[:120 * RATE], 5), s.seconds(long[:5 * RATE], 9)
            with ThreadPoolExecutor(4) as pool:
                texts = list(pool.map(s.hear, sounds))
            count = sum(wrong(said[f.stem], words(t)) for f, t in zip(files, texts))
            print(f"| {Path(model.partition(':')[0]).name} | {count} ({100 * count / total:.1f} %) | {120 / two:.0f} s "
                  f"| {1000 * five:.0f} ms | {s.peak():,} MiB |", flush=True)
        finally:
            s.process.terminate()
            s.process.wait()


if __name__ == "__main__":
    main()
