#!/usr/bin/env python3
"""How often the speech models hear or say the wrong words, on a fixed public set. docs: scripts/QUALITY.md

  quality.py get   DATA                                  download the recordings and texts, and make the damaged ones
  quality.py hear  DATA RUN BIE "ASR OPTIONS" [SET...]   write down the recordings with `bie serve ASR OPTIONS`
  quality.py speak DATA RUN BIE "TTS OPTIONS" [LANG...]  say the texts with `bie serve TTS OPTIONS`
  quality.py check DATA RUN EAR BIE "ASR OPTIONS"        write down what RUN said
  quality.py table DATA RUN[@EAR]...                     errors of each run, and how the later ones differ from the first
  quality.py worst DATA RUN[@EAR] [SET]                  the texts with the most errors

LANGS="en de" and MOST=20 keep a run to some languages and to some recordings of each set or texts of each language, TELL=1 names it the language,
VOICES='{"en": ["iris"]}' picks voices, which take turns, SEED=1 the speech of Qwen3-TTS.

Needs numpy, scipy, soundfile, rapidfuzz and num2words. A run is a file of lines {"id", "text"}, so another engine's output can be compared too.
"""
import collections, concurrent.futures, io, json, os, random, re, subprocess, sys, tarfile, urllib.request, uuid
import numpy as np
import quality_texts as texts

RATE = 16000
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"  # CC BY 4.0
LIBRI = "https://www.openslr.org/resources/12"                              # CC BY 4.0
CALLS = "https://raw.githubusercontent.com/revdotcom/speech-datasets/main/earnings21"  # CC BY-SA 4.0
WORDS = "https://huggingface.co/datasets/gilkeyio/librispeech-alignments/resolve/0daa1eb43dda38ee6ce752e785555380e5628f5c/data"  # CC BY 4.0
PLACES = {"en": "en_us", "bg": "bg_bg", "hr": "hr_hr", "cs": "cs_cz", "da": "da_dk", "nl": "nl_nl", "et": "et_ee", "fi": "fi_fi", "fr": "fr_fr",
          "de": "de_de", "el": "el_gr", "hu": "hu_hu", "it": "it_it", "lv": "lv_lv", "lt": "lt_lt", "mt": "mt_mt", "pl": "pl_pl", "pt": "pt_br",
          "ro": "ro_ro", "ru": "ru_ru", "sk": "sk_sk", "sl": "sl_si", "es": "es_419", "sv": "sv_se", "uk": "uk_ua", "ar": "ar_eg", "yue": "yue_hant_hk",
          "zh": "cmn_hans_cn", "fil": "fil_ph", "hi": "hi_in", "id": "id_id", "ja": "ja_jp", "ko": "ko_kr", "mk": "mk_mk", "ms": "ms_my",
          "fa": "fa_ir", "th": "th_th", "tr": "tr_tr", "vi": "vi_vn"}
EUROPE = "en bg hr cs da nl et fi fr de el hu it lv lt mt pl pt ro ru sk sl es sv uk".split()


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_lines(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---- the recordings ----

def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.rename(path + ".part", path)


def fetch_fleurs(data, lang, clips=60):
    """The texts, and the first test recordings: the rest of the archive is never loaded."""
    place = PLACES[lang]
    for s in ("train", "test"):
        fetch(f"{FLEURS}/{place}/{s}.tsv", f"{data}/fleurs/{place}/{s}.tsv")
    have = [x for x in os.listdir(f"{data}/fleurs/{place}") if x.endswith(".wav")]
    if len(have) >= clips:
        return
    with urllib.request.urlopen(f"{FLEURS}/{place}/audio/test.tar.gz") as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        n = 0
        for m in t:
            name = os.path.basename(m.name)
            if m.isfile() and name.endswith(".wav") and m.size < 8 << 20:
                with open(f"{data}/fleurs/{place}/{name}", "wb") as f:
                    f.write(t.extractfile(m).read())
                n += 1
                if n == clips:
                    return


def fetch_libri(data, part):
    if not os.path.isdir(f"{data}/LibriSpeech/{part}"):
        with urllib.request.urlopen(f"{LIBRI}/{part}.tar.gz") as r, tarfile.open(fileobj=r, mode="r|gz") as t:
            t.extractall(data, filter="data")


def libri(data, part):
    """(name, file, text) of every sentence, in the order it was read."""
    out = []
    for folder, _, files in sorted(os.walk(f"{data}/LibriSpeech/{part}")):
        for f in files:
            if f.endswith(".trans.txt"):
                for x in open(f"{folder}/{f}", encoding="utf-8"):
                    name, text = x.strip().split(" ", 1)
                    out.append((name, f"{folder}/{name}.flac", text.lower()))
    return sorted(out)


def load(path):
    import soundfile
    x, rate = soundfile.read(path, dtype="float32", always_2d=True)
    assert rate == RATE, path
    return x[:, 0]


def level(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def pink(rng, n):
    f = np.fft.rfft(rng.standard_normal(n))
    f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
    x = np.fft.irfft(f, n)
    return (x / level(x)).astype(np.float32)


def telephone(x):
    """300 to 3,400 Hz at 8 kHz with 8-bit mu-law steps."""
    from scipy import signal
    y = signal.sosfilt(signal.butter(4, [300, 3400], "band", fs=RATE, output="sos"), x)[::2]
    y = np.clip(y / max(1e-9, np.abs(y).max()) * 0.7, -1, 1)
    c = np.round(np.sign(y) * np.log1p(255 * np.abs(y)) / np.log(256) * 127) / 127
    return (np.sign(c) * (256 ** np.abs(c) - 1) / 255).astype(np.float32)


def tones(rng, n):
    """Chords of a few harmonics that change every half second."""
    out, t = np.zeros(n, np.float32), np.arange(RATE // 2) / RATE
    for i in range(0, n, RATE // 2):
        root = 110 * 2 ** (rng.integers(0, 24) / 12)
        x = sum(np.sin(2 * np.pi * root * k * h * t) / h for k in (1, 1.25, 1.5) for h in (1, 2, 3, 4)) * np.exp(-3 * t)
        out[i:i + RATE // 2] = x[:n - i]
    return out / np.abs(out).max() * 0.3


def make_recordings(data):
    """Writes hear.jsonl: id, set, lang, file, the words, and for clips that end inside a word, the word that may be missing."""
    import soundfile
    import pyarrow.parquet as parquet
    os.makedirs(f"{data}/made", exist_ok=True)
    rows, pick, rng = [], random.Random(1), np.random.default_rng(1)

    def add(name, group, x, text, lang="en", rate=RATE, **more):
        path = f"{data}/made/{group}-{name}.wav"
        soundfile.write(path, np.clip(x, -1, 1), rate, subtype="PCM_16")
        rows.append(dict(id=f"{group}/{name}", set=group, lang=lang, file=path, text=text, **more))

    clean = libri(data, "test-clean")
    for group, all in (("clean", clean), ("other", libri(data, "test-other"))):
        for name, path, text in sorted(pick.sample(all, 400)):
            rows.append(dict(id=f"{group}/{name}", set=group, lang="en", file=path, text=text))
    for lang, place in PLACES.items():
        said = {}
        for x in open(f"{data}/fleurs/{place}/test.tsv", encoding="utf-8"):
            f = x.rstrip("\n").split("\t")
            said[f[1]] = f[2]
        for name in sorted(x for x in os.listdir(f"{data}/fleurs/{place}") if x in said)[:60]:
            rows.append(dict(id=f"fleurs-{lang}/{name[:-4]}", set=f"fleurs-{lang}", lang=lang, file=f"{data}/fleurs/{place}/{name}", text=said[name]))

    # Long ones: neighbours of a chapter follow each other with no pause but their own.
    at = 0
    for minutes in (20, 40):
        parts, words, n = [], [], 0
        while n < minutes * 60 * RATE:
            _, path, text = clean[at]
            at += 1
            parts.append(load(path))
            words.append(text)
            n += len(parts[-1])
        add(f"{minutes}min", "long-joined", np.concatenate(parts), " ".join(words))
    for call in ("4367318", "4387865"):
        words = [x.split("|")[0] for x in open(f"{data}/calls/{call}.nlp", encoding="utf-8")][1:]
        rows.append(dict(id=f"long-call/{call}", set="long-call", lang="en", file=f"{data}/calls/{call}.mp3", text=" ".join(w for w in words if not w.startswith("<"))))

    voices = [load(p) for _, p, _ in pick.sample(clean, 60)]
    for k, (name, path, text) in enumerate(pick.sample(clean, 100)):
        x = load(path)
        crowd = sum(np.resize(voices[(k * 6 + j) % 60] / level(voices[(k * 6 + j) % 60]), len(x)) for j in range(6))
        for kind, noise in (("hiss", pink(rng, len(x))), ("crowd", crowd / level(crowd))):
            for db in (20, 10, 5, 0):
                y = x + noise * level(x) / 10 ** (db / 20)
                add(name, f"{kind}-{db}dB", y / max(1, np.abs(y).max()), text)
        add(name, "telephone", telephone(x), text, rate=8000)
        add(name, "quiet", x / np.abs(x).max() * 0.004, text)
        add(name, "clipped", x / np.abs(x).max() * 10, text)

    # Single words, and speech that starts and stops in the middle of one.
    table = parquet.read_table(f"{data}/words/test_clean.parquet", columns=["id", "words"]).to_pylist()
    files = {name: path for name, path, _ in clean}
    for r in pick.sample(sorted(table, key=lambda r: r["id"]), 200):
        x, words = load(files[r["id"]]), [w for w in r["words"] if w["word"] not in ("", "<unk>")]
        if len(words) < 8:
            continue
        w = pick.choice([w for w in words if 0.1 <= w["end"] - w["start"] <= 0.9] or words)
        add(r["id"], "one-word", x[int(max(0, w["start"] - 0.05) * RATE):int((w["end"] + 0.05) * RATE)], w["word"])
        i = pick.randrange(1, 4)
        j = pick.randrange(i + 3, len(words))
        a, b = ((words[k]["start"] + words[k]["end"]) / 2 for k in (i, j))
        add(r["id"], "mid-word", x[int(a * RATE):int(b * RATE)], " ".join(w["word"] for w in words[i + 1:j]), first=words[i]["word"], last=words[j]["word"])

    # Nothing is said here, so every word is made up.
    for sec in (0.1, 0.3, 0.6, 1, 3, 10, 30, 60):
        n = int(sec * RATE)
        t = np.arange(n) / RATE
        hum = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in (1, 2, 3, 5))
        click = np.zeros(n)
        click[::RATE // 2 + 77] = 0.8
        made = {"zeros": np.zeros(n), "faint": rng.standard_normal(n) * 0.0003, "room": pink(rng, n) * 0.002, "hiss": pink(rng, n) * 0.03, "loud": pink(rng, n) * 0.15,
                "white": rng.standard_normal(n) * 0.03, "hum": hum * 0.05, "clicks": click, "tones": tones(rng, n), "beep": np.sin(2 * np.pi * 1000 * t) * 0.3}
        for kind, x in made.items():
            add(f"{kind}-{sec}", "nothing", np.asarray(x, np.float32), "")
    write_lines(f"{data}/hear.jsonl", rows)
    print(len(rows), "recordings of", len({r["set"] for r in rows}), "kinds")


def get(data):
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(fetch_fleurs, data, x) for x in PLACES] + [pool.submit(fetch_libri, data, x) for x in ("test-clean", "test-other")]
        for call in ("4367318", "4387865"):
            jobs.append(pool.submit(fetch, f"{CALLS}/media/{call}.mp3", f"{data}/calls/{call}.mp3"))
            jobs.append(pool.submit(fetch, f"{CALLS}/transcripts/nlp_references/{call}.nlp", f"{data}/calls/{call}.nlp"))
        jobs.append(pool.submit(fetch, f"{WORDS}/test_clean-00000-of-00001.parquet", f"{data}/words/test_clean.parquet"))
        for j in jobs:
            j.result()
    make_recordings(data)
    rows = []
    for lang in texts.SPOKEN:
        plain = {}
        for x in open(f"{data}/fleurs/{PLACES[lang]}/train.tsv", encoding="utf-8"):
            f = x.rstrip("\n").split("\t")
            plain[f[0]] = f[2]
        rows += texts.make(lang, [plain[k] for k in sorted(plain, key=int)])
    write_lines(f"{data}/speak.jsonl", rows)
    print(len(rows), "texts to say")


# ---- the engine ----

class Server:
    def __init__(self, bie, options):
        self.p = subprocess.Popen([bie, "serve", *options.split(), "--port", "0", "--max-audio", "400", "--queue", "512"], stderr=subprocess.PIPE, text=True)
        for x in self.p.stderr:
            if "Listening on" in x:
                self.url = x.split()[-1].strip().rstrip("/")
                break
        else:
            sys.exit("the server didn't start")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.kill()
        self.p.wait()

    def hear(self, path, language=""):
        """What is said in a file. `bie` takes 20 minutes at a time, so a longer one goes in stretches, cut in a pause."""
        import soundfile
        about = soundfile.info(path)
        if about.duration <= 1190:
            return self.hear_part(path, open(path, "rb").read(), language)
        x, rate = soundfile.read(path, dtype="float32", always_2d=True)
        x, at, out = x[:, 0], 0, []
        while at < len(x):
            end = len(x)
            if end - at > 1190 * rate:
                step, end = rate // 10, at + 1190 * rate
                tail = np.abs(x[end - 30 * rate:end])[:30 * rate // step * step].reshape(-1, step).sum(1)
                k = int(np.argmin(np.convolve(tail, np.ones(5), "valid"))) + 2
                end = end - 30 * rate + k * step + step // 2
            part = io.BytesIO()
            soundfile.write(part, x[at:end], rate, format="WAV", subtype="PCM_16")
            out.append(self.hear_part("part.wav", part.getvalue(), language))
            at = end
        return " ".join(out)

    def hear_part(self, path, sound, language):
        mark, b = uuid.uuid4().hex, io.BytesIO()
        for k, v in (("response_format", "json"), ("language", language)):
            if v:
                b.write(f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        b.write(f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="a{os.path.splitext(path)[1]}"\r\n\r\n'.encode())
        b.write(sound + f"\r\n--{mark}--\r\n".encode())
        q = urllib.request.Request(self.url + "/v1/audio/transcriptions", b.getvalue(), {"Content-Type": f"multipart/form-data; boundary={mark}"})
        return json.loads(self.send(q))["text"]

    def say(self, **ask):
        return self.send(urllib.request.Request(self.url + "/v1/audio/speech", json.dumps(dict(ask, response_format="wav")).encode(), {"Content-Type": "application/json"}))

    @staticmethod
    def send(q):
        try:
            return urllib.request.urlopen(q, timeout=3600).read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode()[:300])


def each(rows, work, at_once):
    """What `work` makes of every row, in their order. The longest recordings go first."""
    size = lambda r: -os.path.getsize(r["file"]) if "file" in r else -len(r["text"])
    out, failed = {}, 0
    with concurrent.futures.ThreadPoolExecutor(at_once) as pool:
        jobs = {pool.submit(work, r): r["id"] for r in sorted(rows, key=size)}
        for n, j in enumerate(concurrent.futures.as_completed(jobs), 1):
            try:
                out[jobs[j]] = j.result()
            except Exception as e:
                # A refusal isn't a silent answer: `table` counts it apart, and a few of them end the run.
                out[jobs[j]] = dict(id=jobs[j], text="", error=str(e))
                failed += 1
                print(jobs[j], e, file=sys.stderr)
                if failed > 20:
                    pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit("too many requests fail")
    return [out[r["id"]] for r in rows]


def keep(path, rows):
    """Adds rows to a run, in place of older ones with the same ids."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = {r["id"] for r in rows}
    old = [r for r in lines(path) if r["id"] not in new] if os.path.exists(path) else []
    write_lines(path, old + rows)


def some(rows, key):
    """MOST of each group, evenly spread over it."""
    most, groups = int(os.environ.get("MOST", "0")), collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return [r for g in groups.values() for r in (g if not most or len(g) <= most else [g[i * len(g) // most] for i in range(most)])]


def hear(data, run, bie, options, *sets):
    rows = lines(f"{data}/hear.jsonl")
    tell = os.environ.get("TELL") == "1"  # name the language of each recording
    langs = os.environ.get("LANGS", "").split()
    rows = [r for r in rows if (not sets or r["set"] in sets or r["set"].split("-")[0] in sets) and (not langs or r["lang"] in langs)]
    rows = some(rows, "set")
    with Server(bie, options) as s:
        keep(f"{data}/runs/{run}.jsonl", each(rows, lambda r: dict(id=r["id"], text=s.hear(r["file"], r["lang"] if tell else "")), 16))


def speak(data, run, bie, options, *langs):
    rows = some([r for r in lines(f"{data}/speak.jsonl") if not langs or r["lang"] in langs], "lang")
    voices, seed = json.loads(os.environ.get("VOICES", "{}")), int(os.environ.get("SEED", "1"))
    os.makedirs(f"{data}/runs/{run}", exist_ok=True)

    def work(r):
        names = voices.get(r["lang"], [])
        ask = dict(input=r["text"], language=r["lang"], seed=seed)
        n = int(r["id"].rsplit("/", 1)[1])
        if names:
            ask["voice"] = names[n % len(names)]
        path = f"{data}/runs/{run}/{r['id'].replace('/', '-')}.wav"
        with open(path, "wb") as f:
            f.write(s.say(**ask))
        return dict(id=r["id"], file=path, voice=ask.get("voice", ""), **wave(path))

    with Server(bie, options) as s:
        keep(f"{data}/runs/{run}.said.jsonl", each(rows, work, int(os.environ.get("AT_ONCE", "8"))))


def check(data, run, ear, bie, options):
    rows = [r for r in lines(f"{data}/runs/{run}.said.jsonl") if "file" in r]
    lang = {r["id"]: r["lang"] for r in lines(f"{data}/speak.jsonl")}
    tell = "--mmproj" in options  # the others find it by themselves, and can't be told
    with Server(bie, options) as s:
        keep(f"{data}/runs/{run}@{ear}.jsonl", each(rows, lambda r: dict(id=r["id"], text=s.hear(r["file"], lang[r["id"]] if tell else "")), 16))


# ---- the sound of speech ----

def wave(path):
    """What can be measured without understanding a word."""
    import soundfile
    x, rate = soundfile.read(path, dtype="float32")
    step = rate // 100
    n = len(x) // step
    if n < 5:
        return dict(seconds=len(x) / rate, empty=True)
    db = 20 * np.log10(np.sqrt(np.mean(np.square(x[:n * step].reshape(n, step), dtype=np.float64), axis=1)) + 1e-7)
    loud = np.percentile(db, 95)
    on = np.flatnonzero(db > max(loud - 35, -60))
    if len(on) == 0:
        return dict(seconds=len(x) / rate, empty=True)
    gaps = np.diff(on)
    # Loudness of the loudest tenth of each stretch between pauses, against the median stretch.
    parts, start = [], on[0]
    for a, b in zip(on, list(on[1:]) + [10 ** 9]):
        if b - a > 20:
            if a - start >= 50:
                parts.append(np.percentile(db[start:a + 1], 90))
            start = b
    jumps = np.abs(np.diff(parts)) if len(parts) > 1 else np.zeros(1)
    # A click is a step far above what the samples around it do. Speech has none in its quiet spots.
    d = np.abs(np.diff(x))
    around = np.convolve(d, np.ones(65) / 65, "same") + 1e-4
    quiet = np.repeat(db < loud - 30, step)[:len(d)]
    clicks = int(np.sum((d[:len(quiet)] > 0.02) & (d[:len(quiet)] > 12 * around[:len(quiet)]) & quiet))
    return dict(seconds=len(x) / rate, voiced=float((on[-1] - on[0] + 1) / 100), head=float(on[0] / 100), tail=float((n - 1 - on[-1]) / 100),
                gap=float(gaps.max() / 100) if len(gaps) else 0.0, jump=float(jumps.max()), clicks=clicks, peak=float(np.abs(x).max()),
                first=float(db[on[0]] - loud), last=float(db[on[-1]] - loud))


# ---- counting ----

def wrong(text, heard, lang, more={}):
    """(wrong, missing, extra, words): the fewest edits over all accepted readings."""
    from rapidfuzz.distance import Levenshtein
    best = None
    said = [x for t in (text if isinstance(text, list) else [text]) for x in texts.readings(t, lang)]
    for b in texts.readings(heard, lang):
        for a in said:
            a2, b2 = texts.join_words(a, b)
            first, last = (texts.readings(more.get(k, ""), lang)[0] for k in ("first", "last"))
            # Half a word at either end may be written or not, or be heard as another one.
            for f in (0, 1) if more else (0,):
                for l in (0, 1) if more else (0,):
                    b3 = b2[f:len(b2) - l]
                    ops = collections.Counter(o.tag for o in Levenshtein.editops(a2, b3))
                    e = (sum(ops.values()), ops["delete"], ops["insert"], len(a2))
                    if best is None or e < best:
                        best = e
    return best


def interval(e, n, draws=2000):
    """95 % interval of the error rate over other samples of as many recordings."""
    if len(e) < 2:
        return float("nan"), float("nan")
    w = np.random.default_rng(0).multinomial(len(e), np.ones(len(e)) / len(e), draws)
    return tuple(np.percentile(w @ e / np.maximum(1, w @ n) * 100, [2.5, 97.5]))


def scores(data, run):
    said = "@" in run
    asked = {r["id"]: r for r in lines(f"{data}/{'speak' if said else 'hear'}.jsonl")}
    out = {}
    for r in lines(f"{data}/runs/{run}.jsonl"):
        a = asked.get(r["id"])
        if a and not r.get("error"):
            more = {k: a[k] for k in ("first", "last") if k in a}
            spoken = a.get("spoken") or []
            meant = (spoken if isinstance(spoken, list) else [spoken]) + [a["text"]]
            out[r["id"]] = (a, r["text"], wrong(meant, texts.as_asked(r["text"], a["text"]), a["lang"], more))
    return out


def groups(all, said):
    g = collections.OrderedDict()
    for k, (a, _, e) in all.items():
        for name in ([f"{a['lang']} {a['kind']}", f"{a['lang']} all"] if said else [a["set"]] + (["fleurs 25 languages"] if a["set"][7:] in EUROPE and a["set"].startswith("fleurs") else [])):
            g.setdefault(name, []).append(k)
    return g


def table(data, *runs):
    with concurrent.futures.ProcessPoolExecutor() as pool:
        all = dict(zip(runs, pool.map(scores, [data] * len(runs), runs)))
    failed = {r: {x["id"] for x in lines(f"{data}/runs/{r}.jsonl") if x.get("error")} for r in runs}
    names = collections.OrderedDict()
    for r in runs:
        for g, ids in groups(all[r], "@" in r).items():
            names.setdefault(g, set()).update(ids)
    print("| Set | clips | " + " | ".join(runs) + " |\n|---|---:|" + "---:|" * len(runs))
    for g, ids in sorted(names.items()):
        cells, base = [], None
        ids = sorted(ids)
        for r in runs:
            have = [i for i in ids if i in all[r]]
            refused = sum(i in failed[r] for i in ids)
            if not have:
                cells.append("")
                continue
            e = np.array([all[r][i][2] for i in have], float)
            if e[:, 3].sum() == 0:
                bad = int((e[:, 0] > 0).sum())
                cells.append(f"{int(e[:, 0].sum())} words made up in {bad} of {len(e)}")
                continue
            lo, hi = interval(e[:, 0], e[:, 3])
            cell = f"{int(e[:, 0].sum())}/{int(e[:, 3].sum())} = {100 * e[:, 0].sum() / e[:, 3].sum():.2f}% [{lo:.2f}, {hi:.2f}] −{int(e[:, 1].sum())} +{int(e[:, 2].sum())}"
            if base is None:
                base = r
            else:
                both = [i for i in have if i in all[base]]
                d = np.array([all[r][i][2][0] - all[base][i][2][0] for i in both], float)
                n = np.array([all[base][i][2][3] for i in both], float)
                if len(both):
                    lo, hi = interval(d, n)
                    cell += f" (Δ {100 * d.sum() / max(1, n.sum()):+.2f} [{lo:+.2f}, {hi:+.2f}])"
            cells.append(cell + (f", {refused} REFUSED" if refused else ""))
        print(f"| {g} | {len(ids)} | " + " | ".join(cells) + " |")
    for r in runs:
        path = f"{data}/runs/{r.split('@')[0]}.said.jsonl"
        if "@" in r and os.path.exists(path):
            sound_table(data, r.split("@")[0], path)


def flaws(rows, asked):
    """Names what is odd about each wave. How long a text should take goes by the other texts of its language."""
    pace = collections.defaultdict(list)
    length = lambda r: max(4, sum(len(w) for a in [asked[r["id"]]] for w in texts.readings((a.get("spoken") or [a["text"]])[0] if isinstance(a.get("spoken"), list) else a["text"], a["lang"])[0]))
    for r in rows:
        if r.get("voiced") and length(r) > 30:
            pace[asked[r["id"]]["lang"], r.get("voice")].append(r["voiced"] / length(r))
    for r in rows:
        bad = []
        if r.get("empty") or r.get("error"):
            bad.append("no sound")
        else:
            usual = np.median(pace[asked[r["id"]]["lang"], r.get("voice")] or [0.07])
            share = r["voiced"] / (usual * length(r))
            if share > 2 and r["voiced"] > 3: bad.append("far too long")
            if share < 0.5 and length(r) > 12: bad.append("far too short")
            if r["gap"] > 1.2: bad.append("silence inside")
            if r["head"] > 0.8: bad.append("late start")
            if r["tail"] > 1.5: bad.append("silent end")
            if r["head"] < 0.02 and r["first"] > -12: bad.append("starts abruptly")
            if r["tail"] < 0.02 and r["last"] > -15: bad.append("ends abruptly")
            if r["jump"] > 9: bad.append("loudness jump")
            if r["clicks"]: bad.append("click")
            if r["peak"] >= 0.9999: bad.append("clipped")
        yield r, bad


def sound_table(data, run, path):
    asked = {r["id"]: r for r in lines(f"{data}/speak.jsonl")}
    count, where = collections.Counter(), collections.defaultdict(list)
    rows = lines(path)
    for r, bad in flaws(rows, asked):
        for b in bad:
            count[b] += 1
            where[b].append(r["id"])
    print(f"\nSound of {run}, {len(rows)} texts: " + ("; ".join(f"{k} {v} ({', '.join(where[k][:6])}{'…' if v > 6 else ''})" for k, v in count.most_common()) or "nothing odd"))


def worst(data, run, group=""):
    s = scores(data, run)
    ids = [i for g, x in groups(s, "@" in run).items() if g == group or (not group and " all" not in g) for i in x]
    for i in sorted(ids, key=lambda i: -s[i][2][0])[:int(os.environ.get("N", "30"))]:
        a, heard, e = s[i]
        if e[0]:
            print(f"{e[0]}/{e[3]} −{e[1]} +{e[2]}  {i}\n    asked: {a['text'][:400]!r}\n    heard: {heard[:400]!r}")


if __name__ == "__main__":
    commands = dict(get=get, hear=hear, speak=speak, check=check, table=table, worst=worst)
    if len(sys.argv) < 3 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
