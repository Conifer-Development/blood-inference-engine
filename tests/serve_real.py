"""The server over a real model, with the `openai` client.

    blood build -o /tmp/bie
    python3 -m venv /tmp/venv && /tmp/venv/bin/pip install openai
    /tmp/venv/bin/python tests/serve_real.py /tmp/bie ~/models/qwen2.5-0.5b-instruct-q8_0.gguf
"""
import json, signal, subprocess, sys, tempfile, threading, time
import openai

BIN, MODEL = sys.argv[1:3]
key = tempfile.NamedTemporaryFile("w")
print("sk-real", file=key, flush=True)
server = subprocess.Popen([BIN, "serve", MODEL, "--port", "0", "--slots", "4", "--ctx", "512", "--id", "org/m", "--max-body", "8",
                           "--api-key-file", key.name, "--cors", "https://a.example"], stderr=subprocess.PIPE, text=True)
try:
    port = int(server.stderr.readline().rsplit(":", 1)[1])
    ai = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="sk-real", max_retries=0, timeout=120)
    assert [m.id for m in ai.models.list()] == ["org/m"]

    def ask(text, **kw):
        return ai.chat.completions.create(model="org/m", messages=[{"role": "user", "content": text}], **{"temperature": 0, "max_tokens": 24, **kw})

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

    # Choices of one request differ, and are the same again for the same seed.
    several = [[c.message.content for c in ask("Tell me a story.", temperature=1.0, seed=7, n=6).choices] for _ in range(2)]
    assert several[0] == several[1] and len(set(several[0])) > 1 and several[0][0] == a, several
    r = ask(prompts[0], n=2)
    assert [c.message.content for c in r.choices] == [alone[0]] * 2
    chunks = list(ask(prompts[0], n=2, stream=True, stream_options={"include_usage": True}))
    for i in range(2):
        assert "".join(x.delta.content or "" for c in chunks for x in c.choices if x.index == i) == alone[0]
    assert chunks[-1].usage == r.usage, (chunks[-1].usage, r.usage)

    assert ai.models.retrieve("org/m").id == "org/m"
    for kind, call in ((openai.NotFoundError, lambda: ai.completions.create(model="other", prompt="x")),
                       (openai.AuthenticationError, lambda: ai.with_options(api_key="sk-rea").models.list()),
                       (openai.BadRequestError, lambda: ask("x", response_format={"type": "json_object"})),
                       (openai.BadRequestError, lambda: ask("x", logprobs=True))):
        try:
            call()
            raise SystemExit(f"no {kind.__name__}")
        except kind as e:
            print(e.message)

    raw = ai.completions.create(model="org/m", prompt="The capital of France is", max_tokens=4, temperature=0)
    print(repr(raw.choices[0].text), raw.usage)
    assert "Paris" in raw.choices[0].text and raw.usage.completion_tokens == 4

    try:
        ask("word " * 2000)
        raise SystemExit("a prompt longer than the context was accepted")
    except openai.BadRequestError as e:
        print(e.message)

    def gaps(n):
        """Milliseconds between the chunks of a stream of `n` tokens, sorted."""
        times = [time.perf_counter() for _ in ask("Write a very long story.", stream=True, max_tokens=n)]
        return sorted((b - a) * 1000 for a, b in zip(times, times[1:]))

    # Prompts that take long to tokenize and never fit don't hold up a running reply.
    calm, on = gaps(200), True
    def flood():
        while on:
            try: ask("a" * 4_000_000)
            except openai.BadRequestError as e: assert e.code == "context_length_exceeded", e
    ts = [threading.Thread(target=flood) for _ in range(4)]
    [t.start() for t in ts]
    busy = gaps(200)
    on = False
    [t.join() for t in ts]
    print(f"gap between chunks, median and worst: {calm[len(calm) // 2]:.1f} and {calm[-1]:.1f} ms alone, {busy[len(busy) // 2]:.1f} and {busy[-1]:.1f} ms under 4 MB prompts")

    # With curl.
    url = f"http://127.0.0.1:{port}"
    curl = lambda *a: subprocess.run(["curl", "-sS", "-H", "Authorization: Bearer sk-real", *a], capture_output=True, check=True, text=True).stdout
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": prompts[0]}]}], "temperature": 0, "max_completion_tokens": 24}
    assert json.loads(curl(f"{url}/v1/chat/completions", "-d", json.dumps(body)))["choices"][0]["message"]["content"] == alone[0]
    assert curl(f"{url}/v1/chat/completions", "-d", json.dumps({**body, "stream": True})).endswith("data: [DONE]\n\n")
    assert json.loads(curl(f"{url}/v1/chat/completions", "-H", "Bad Header: x"))["error"]["code"] == "bad_request"
    print("\n".join(x for x in curl(f"{url}/metrics").splitlines() if "_total" in x and x[0] != "#"))

    # A client that leaves frees its slot.
    for _ in range(8):
        s = ask("Write a very long story.", stream=True, max_tokens=400)
        next(iter(s)); s.close()
    start = time.perf_counter()
    assert ask(prompts[0]).choices[0].message.content == alone[0]
    took = time.perf_counter() - start
    print(f"after 8 clients left, an answer took {took:.1f} s")
    # Compare with the uninterrupted stream of the same story on this machine.
    limit = sum(calm) / 1000
    assert took < limit, (took, limit)

    server.send_signal(signal.SIGINT)
    assert server.wait(40) == 0
    print("ok")
finally:
    server.kill()
