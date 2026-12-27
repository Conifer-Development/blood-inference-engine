"""The audio endpoints over real models, with the `openai` client.

    blood build -o /tmp/bie
    python3 -m venv /tmp/venv && /tmp/venv/bin/pip install openai
    /tmp/venv/bin/python tests/voice_real.py /tmp/bie ASR.gguf MMPROJ.gguf TTS.gguf CODEC.gguf [CHAT.gguf]
"""
import array, io, json, re, signal, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request, wave
import openai

BIN, ASR, MMPROJ, TTS, CODEC, *chat = sys.argv[1:]
server = subprocess.Popen([BIN, "serve", *chat[:1], "--port", "0", "--slots", "4", "--asr", ASR, "--mmproj", MMPROJ, "--tts", TTS, "--codec", CODEC],
                          stderr=subprocess.PIPE, text=True)
words = lambda s: re.sub(r"[^a-z ]", "", s.lower().replace("-", " ")).split()

def errors(got, want):
    """Words to change, add or drop. A voice and a listener are models: a few slips are theirs, a lost part is ours."""
    a, b = words(got), words(want)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        up, row[0] = row[0], i + 1
        for j, y in enumerate(b):
            up, row[j + 1] = row[j + 1], min(row[j + 1] + 1, row[j] + 1, up + (x != y))
    return row[-1]

def close(got, want):
    n = errors(got, want)
    assert n <= max(1, len(words(want)) // 20), (n, got, want)

try:
    line = server.stderr.readline()
    assert "Listening" in line, line + server.stderr.read()
    port = int(line.rsplit(":", 1)[1])
    ai = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none", max_retries=0, timeout=120)
    ids = [m.id for m in ai.models.list()]
    print(ids)
    ears, mouth = ids[-2:]

    def say(text, voice="ryan", form="wav", **kw):
        return ai.audio.speech.create(model=mouth, voice=voice, input=text, response_format=form, extra_body={"seed": 1, **kw}).content

    def wav(pcm, rate=24000):
        f = io.BytesIO()
        with wave.open(f, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
        return f.getvalue()

    def hear(sound, **kw):
        return ai.audio.transcriptions.create(model=ears, file=("a.wav", sound), **kw)

    # What is said is heard, whoever says it.
    lines = [("ryan", "The train to Boston leaves at noon from the second platform."), ("serena", "Please bring me a glass of cold water and the newspaper."),
             ("aiden", "We counted seven white birds on the roof this morning."), ("vivian", "My brother sold his old car and bought a bicycle.")]
    sounds = {}
    for voice, text in lines:
        pcm = say(text, voice, "pcm")
        sounds[voice] = pcm
        got = hear(wav(pcm)).text
        print(f"{voice}: {len(pcm) / 48000:.1f} s: {got}")
        close(got, text)

    # A WAV stream has a header without a length, and then the same samples.
    streamed = say(lines[0][1], "ryan")
    assert streamed[:4] == b"RIFF" and streamed[44:] == sounds["ryan"]
    close(hear(streamed).text, lines[0][1])

    # Four at once come out bit for bit as they do alone, and the sound starts long before it ends.
    got, first, last = [None] * 4, [0] * 4, [0] * 4
    def client(i):
        start = time.time()
        with ai.audio.speech.with_streaming_response.create(model=mouth, voice=lines[i][0], input=lines[i][1], response_format="pcm", extra_body={"seed": 1}) as r:
            data = b""
            for piece in r.iter_bytes():
                if not data: first[i] = time.time() - start
                data += piece
        got[i], last[i] = data, time.time() - start
    threads = [threading.Thread(target=client, args=(i,)) for i in range(4)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert [g == sounds[l[0]] for g, l in zip(got, lines)] == [True] * 4
    print("4 at once: first sound after " + ", ".join(f"{x:.2f}" for x in first) + " s, all of it after " + ", ".join(f"{x:.2f}" for x in last) + " s")
    assert max(first) < min(last) / 2, (first, last)

    # A long recording is cut into parts, and none of it is lost.
    pause = b"\0" * 48000
    many = wav(b"".join(sounds[v] + pause for _ in range(3) for v, _ in lines))
    events = []
    other = threading.Thread(target=lambda: events.extend(hear(many, stream=True)))
    other.start()
    r = hear(many, response_format="verbose_json", language="en")
    other.join()
    whole = " ".join(t for _ in range(3) for _, t in lines)
    print(f"{r.duration} s, {r.language}: {r.text[:90]}...")
    close(r.text, whole)
    assert abs(float(r.duration) - (len(many) - 44) / 48000) < 0.02 and r.language == "english"

    # The same, streamed next to it.
    close(events[-1].text, whole)
    assert events[-1].type == "transcript.text.done"
    assert "".join(e.delta for e in events[:-1]) == events[-1].text and len(events) > 20
    assert hear(wav(sounds["ryan"]), response_format="text").strip() == hear(wav(sounds["ryan"])).text

    # Other rates and formats, and silence.
    x = array.array("h", sounds["ryan"])
    eight = array.array("h", [int(sum(x[i:i + 3]) / 3) for i in range(0, len(x) - 2, 3)])
    assert words(hear(wav(eight.tobytes(), 8000)).text)[-3:] == ["the", "second", "platform"]
    assert hear(wav(b"\0" * 96000)).text == "" and hear(wav(b"\0" * 200)).text == ""
    # Also when the language is given, which makes the model want to write something.
    assert hear(wav(b"\0" * 48000 * 45), language="en").text == ""
    close(hear(wav(b"\0" * 48000 * 45 + sounds["ryan"]), language="en").text, lines[0][1])

    # A text of several pieces.
    long = " ".join(t for _, t in lines) + " " + " ".join(t for _, t in lines)
    close(hear(say(long)).text, long)
    # Another language.
    print(hear(say("Guten Morgen, wie geht es Ihnen heute?", "serena", language="German"), response_format="verbose_json"))

    for want, call in ((openai.BadRequestError, lambda: say("x", "alloy")), (openai.BadRequestError, lambda: say("...")), (openai.BadRequestError, lambda: say("x", form="mp3")),
                       (openai.BadRequestError, lambda: say("x", instructions="Whisper.")), (openai.BadRequestError, lambda: say("a" * 4097)),
                       (openai.BadRequestError, lambda: hear(b"not a sound")), (openai.BadRequestError, lambda: hear(many[:44])),
                       (openai.BadRequestError, lambda: hear(many, language="Klingon")), (openai.APIStatusError, lambda: hear(wav(b"\0" * (26 << 20))))):
        try:
            call()
            raise SystemExit("an error was expected")
        except want as e:
            print(e.status_code, e.message[:150])

    # A client that hangs up frees its slot.
    for _ in range(6):
        s = socket.create_connection(("127.0.0.1", port))
        body = json.dumps({"input": long * 3})
        s.sendall(f"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
        s.recv(100)
        s.close()
    start = time.time()
    assert say(lines[0][1], form="pcm") == sounds["ryan"]
    print(f"after 6 clients hung up, a speech took {time.time() - start:.1f} s")

    if chat:
        r = ai.chat.completions.create(model=ids[0], messages=[{"role": "user", "content": hear(say("What is the capital of France?")).text}], max_tokens=20, temperature=0)
        print("asked aloud:", r.choices[0].message.content)
        assert "Paris" in r.choices[0].message.content
    else:
        try:
            ai.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])
            raise SystemExit("there is no chat model")
        except openai.NotFoundError as e:
            print(e.message)
    metrics = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
    print([l for l in metrics.splitlines() if l.startswith(("bie_transcribed", "bie_spoken", "bie_requests_cancelled"))])
    assert server.poll() is None
finally:
    server.send_signal(signal.SIGTERM)
    code = server.wait(60)
assert code == 0, code
print("ok")
