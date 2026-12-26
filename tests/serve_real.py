"""The server over a real model, with the `openai` client.

    blood build -o /tmp/bie
    python3 -m venv /tmp/venv && /tmp/venv/bin/pip install openai
    /tmp/venv/bin/python tests/serve_real.py /tmp/bie ~/models/qwen2.5-0.5b-instruct-q8_0.gguf
"""
import signal, subprocess, sys, threading, time
import openai

BIN, MODEL = sys.argv[1:3]
server = subprocess.Popen([BIN, "serve", MODEL, "--port", "0", "--slots", "4", "--ctx", "512", "--id", "m"], stderr=subprocess.PIPE, text=True)
try:
    port = int(server.stderr.readline().rsplit(":", 1)[1])
    ai = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x", max_retries=0, timeout=120)
    assert [m.id for m in ai.models.list()] == ["m"]

    def ask(text, **kw):
        return ai.chat.completions.create(model="m", messages=[{"role": "user", "content": text}], **{"temperature": 0, "max_tokens": 24, **kw})

    def streamed(text, **kw):
        chunks = [c for c in ask(text, stream=True, **kw) if c.choices]
        return "".join(c.choices[0].delta.content or "" for c in chunks), chunks[-1].choices[0].finish_reason

    # The answers one client gets alone.
    prompts = [f"What is {n} plus {n + 1}? Then name a city in {c}." for n, c in enumerate(["France", "Japan", "Peru", "Kenya", "Italy", "Egypt", "Spain", "India"])]
    alone = [ask(p).choices[0].message.content for p in prompts]
    print("\n".join(alone[:2]))

    # The same from 16 clients at once, over 4 slots, half of them streaming.
    got = [None] * 16
    def client(i):
        p = prompts[i % 8]
        got[i] = streamed(p)[0] if i % 2 else ask(p).choices[0].message.content
    threads = [threading.Thread(target=client, args=(i,)) for i in range(16)]
    start = time.time()
    [t.start() for t in threads]; [t.join() for t in threads]
    print(f"16 requests over 4 slots took {time.time() - start:.1f} s")
    for i, text in enumerate(got):
        assert text == alone[i % 8], (i, text, alone[i % 8])

    # A stop string ends the text before it, in both modes.
    count = "Count from 1 to 10, separated by commas."
    whole = ask(count).choices[0].message.content
    assert "4" in whole, whole
    r = ask(count, stop=["4"]).choices[0]
    assert r.message.content == whole.split("4")[0] and r.finish_reason == "stop", r
    assert streamed(count, stop=["4"]) == (whole.split("4")[0], "stop")
    assert ask(count, max_tokens=3).choices[0].finish_reason == "length"

    # The same seed gives the same sample.
    a, b = (ask("Tell me a story.", temperature=1.0, seed=7).choices[0].message.content for _ in range(2))
    assert a == b

    raw = ai.completions.create(model="m", prompt="The capital of France is", max_tokens=4, temperature=0)
    print(repr(raw.choices[0].text), raw.usage)
    assert "Paris" in raw.choices[0].text and raw.usage.completion_tokens == 4

    try:
        ask("word " * 2000)
        raise SystemExit("a prompt longer than the context was accepted")
    except openai.BadRequestError as e:
        print(e.message)

    # A client that leaves frees its slot.
    for _ in range(8):
        s = ask("Write a very long story.", stream=True, max_tokens=400)
        next(iter(s)); s.close()
    start = time.time()
    assert ask(prompts[0]).choices[0].message.content == alone[0]
    print(f"after 8 clients left, an answer took {time.time() - start:.1f} s")

    server.send_signal(signal.SIGINT)
    assert server.wait(40) == 0
    print("ok")
finally:
    server.kill()
