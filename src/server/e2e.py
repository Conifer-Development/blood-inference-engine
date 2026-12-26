"""End-to-end test of the server over real sockets, with the fake engine and the `openai` client.

    blood build bie.server.fake.main -o /tmp/bie-fake
    python3 -m venv /tmp/venv && /tmp/venv/bin/pip install openai
    /tmp/venv/bin/python src/server/e2e.py /tmp/bie-fake
"""
import atexit, http.client, json, random, signal, socket, subprocess, sys, threading, time, warnings
import openai

warnings.simplefilter("ignore", DeprecationWarning)  # /v1/completions

BIN = sys.argv[1]


class Server:
    """The fake engine, on a free port. The keywords are its arguments."""

    def __init__(self, delay_ms=5, slots=4, max_queue=64, drain_ms=30_000):
        self.p = subprocess.Popen([BIN, "0", str(delay_ms), str(slots), str(max_queue), str(drain_ms)], stderr=subprocess.PIPE, text=True)
        atexit.register(self.p.kill)
        self.port = int(self.p.stderr.readline().rsplit(":", 1)[1])
        self.ai = openai.OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key="x", max_retries=0, timeout=60)

    def chat(self, text, **kw):
        return self.ai.chat.completions.create(model="fake", messages=[{"role": "user", "content": text}], **kw)

    def post(self, body, path="/v1/chat/completions"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", path, body)
        r = c.getresponse()
        out = r.status, r.read()
        c.close()
        return out

    def raw(self, data, wait=5):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=wait)
        s.sendall(data)
        return s

    def health_ms(self):
        t = time.perf_counter()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/health")
        assert json.loads(c.getresponse().read()) == {"status": "ok"}
        c.close()
        return (time.perf_counter() - t) * 1000

    def stop(self):
        self.p.send_signal(signal.SIGINT)
        assert self.p.wait(40) == 0, self.p.returncode


def rss_mb(pid):
    return int(open(f"/proc/{pid}/statm").read().split()[1]) * 4096 // 2**20


def text_of(stream):
    return "".join(c.choices[0].delta.content or "" for c in stream if c.choices)


def basics():
    s = Server()
    assert [m.id for m in s.ai.models.list()] == ["fake"]
    r = s.chat("one two three")
    assert r.choices[0].message.content == "one two three" and r.choices[0].finish_reason == "stop"
    assert (r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.total_tokens) == (3, 3, 6)
    r = s.chat("one two three", max_completion_tokens=2)
    assert r.choices[0].message.content == "one two" and r.choices[0].finish_reason == "length"

    chunks = list(s.chat("one two three", stream=True, stream_options={"include_usage": True}))
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].choices == [] and chunks[-1].usage.total_tokens == 6
    assert len({c.id for c in chunks}) == 1
    assert text_of(s.chat("one two three", stream=True)) == "one two three"
    parts = [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]
    assert s.chat(parts).choices[0].message.content == "a b"
    assert s.chat("tricky \"\\\n\u0001 \U0001f600 é").choices[0].message.content == "tricky \"\\\n\u0001 \U0001f600 é"

    r = s.ai.completions.create(model="fake", prompt="!count 100")
    assert r.choices[0].text.split()[-1] == "15" and r.choices[0].finish_reason == "length"
    r = s.ai.completions.create(model="fake", prompt="a b c", stream=True)
    assert "".join(c.choices[0].text for c in r) == "a b c"

    job = s.chat("!job", temperature=0.5, top_p=0.25, seed=-1, stop=["ZZ"], extra_body={"top_k": 7}).choices[0]
    for want in ("temperature: 0.5", "top_p: 0.25", "top_k: 7", f"seed: {2**64 - 1}"):
        assert want in job.message.content, (want, job)
    # The next word is `[ZZ]`, so the reply stops itself.
    assert job.message.content.endswith("stops:") and job.finish_reason == "stop", job
    assert "temperature: 1" in s.chat("!job").choices[0].message.content

    try:
        s.chat("w " * 3000)
        raise SystemExit("a prompt over the context was accepted")
    except openai.BadRequestError as e:
        assert e.code == "context_length_exceeded", e
    try:
        text_of(s.chat("!fail a b", stream=True))
        raise SystemExit("a broken stream ended cleanly")
    except openai.APIError as e:
        assert "broke" in e.message
    try:
        s.chat("!fail a b")
        raise SystemExit("a broken job succeeded")
    except openai.InternalServerError as e:
        assert "broke" in e.message
    s.stop()


def concurrent(n=32, words=50):
    s = Server(delay_ms=5, slots=n)
    first, out, worst = [None] * n, [None] * n, []
    t0 = time.perf_counter()

    def one(i):
        got = ""
        for c in s.chat(f"client{i} " + " ".join(map(str, range(words - 1))), stream=True):
            if c.choices and c.choices[0].delta.content:
                first[i] = first[i] or time.perf_counter() - t0
                got += c.choices[0].delta.content
        out[i] = got

    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    while any(t.is_alive() for t in ts):
        worst.append(s.health_ms())
        time.sleep(0.01)
    [t.join() for t in ts]
    wall = time.perf_counter() - t0
    for i in range(n):
        assert out[i] == f"client{i} " + " ".join(map(str, range(words - 1))), (i, out[i])
    s.stop()
    print(f"    {n} streams of {words} tokens in {wall:.2f} s, last first token at {max(first):.2f} s, "
          f"/health worst {max(worst):.1f} ms over {len(worst)} polls")


def disconnects():
    s = Server(delay_ms=10, slots=2)
    body = lambda stream: json.dumps({"messages": [{"role": "user", "content": "!count 2000"}], "stream": stream}).encode()
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
    for stream in (True, False):
        # Each round fills both slots with jobs that would run for 20 s, then hangs up.
        for how in ("close", "reset"):
            socks = [s.raw(head % len(body(stream)) + body(stream)) for _ in range(2)]
            if stream:
                for k in socks:
                    assert b"200 OK" in k.recv(4096)
            time.sleep(0.2)
            for k in socks:
                if how == "reset":
                    k.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
                k.close()
            t = time.perf_counter()
            assert s.chat("still here").choices[0].message.content == "still here"
            took = time.perf_counter() - t
            assert took < 1, (stream, how, took)
            print(f"    stream={stream} {how}: slot free and next reply done in {took * 1000:.0f} ms")
    s.stop()


def overload():
    s = Server(delay_ms=20, slots=1, max_queue=2)
    held = [s.chat("!count 2000", stream=True) for _ in range(1)]
    waiting = [threading.Thread(target=lambda: s.chat("queued", timeout=60)) for _ in range(2)]
    [t.start() for t in waiting]
    time.sleep(0.3)
    try:
        s.chat("one too many")
        raise SystemExit("a full queue took another request")
    except openai.RateLimitError as e:
        assert e.code == "rate_limit_exceeded" and e.response.headers["retry-after"] == "1"
    s.health_ms()
    held[0].close()
    [t.join() for t in waiting]
    assert s.chat("room again").choices[0].message.content == "room again"
    s.stop()


def shutdown():
    s = Server(delay_ms=10)
    r = s.chat("!count 100", stream=True)
    next(iter(r))
    s.p.send_signal(signal.SIGINT)
    time.sleep(0.2)
    try:
        s.health_ms()
        raise SystemExit("accepted a connection while draining")
    except (ConnectionError, OSError):
        pass
    assert text_of(r).split()[-1] == "99"
    assert s.p.wait(10) == 0
    s = Server(delay_ms=10, drain_ms=300)
    r = s.chat("!count 2000", stream=True)
    next(iter(r))
    t = time.perf_counter()
    s.stop()
    took = time.perf_counter() - t
    assert 0.25 < took < 1, took
    s = Server()
    t = time.perf_counter()
    s.stop()
    print(f"    open stream finished after SIGINT, idle server exits in {(time.perf_counter() - t) * 1000:.0f} ms")


def stalled():
    s = Server(delay_ms=0, slots=4)
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "!count 2040"}], "stream": True}))
    for _ in range(20):
        assert s.chat("not blocked").choices[0].message.content == "not blocked"
    events = c.getresponse().read().split(b"\n\n")
    assert events[-2:] == [b"data: [DONE]", b""] and len(events) == 2044, len(events)
    said = [json.loads(e[6:])["choices"][0]["delta"].get("content", "") for e in events[:-2]]
    assert "".join(said) == " ".join(map(str, range(2040)))
    s.stop()


M = '"messages":[{"role":"user","content":"hi"}]'
BAD = [
    b"", b"{", b"[]", b"null", b"1", b'"x"', b"\xff\xfe", b"{}", b"{" + M.encode(), b"{" + M.encode() + b"} {}",
    b"[" * 100_000, b"{\"a\":" * 100_000, b'{"messages":' + b"[" * 500 + b"]" * 500 + b"}",
    b'{"messages":[{"role":"user","content":"\xc3\x28"}]}', b'{"messages":[{"role":"user","content":"\\ud83d"',
    b'{"messages":[{"role":"user","content":"\\u12"}]}', b'{"messages":[{"role":"user","content":"a\x00b"}]}',
] + [("{" + x + "}").encode() for x in [
    '"messages":[]', '"messages":null', '"messages":{}', '"messages":"hi"', '"messages":[1]', '"messages":[null]', '"messages":[{}]',
    '"messages":[{"role":"user"}]', '"messages":[{"role":"user","content":null}]', '"messages":[{"role":"user","content":1}]',
    '"messages":[{"role":"tool","content":"x"}]', '"messages":[{"role":1,"content":"x"}]', '"messages":[{"content":"x"}]',
    '"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]',
    '"messages":[{"role":"user","content":[{"type":"text"}]}]', '"messages":[{"role":"user","content":[{"type":"text","text":1}]}]',
    '"messages":[{"role":"user","content":["x"]}]', '"messages":[{"role":"user","content":""}]',
    '"messages":[{"role":"assistant","content":"x","tool_calls":[{"id":"1"}]}]', '"prompt":"x"',
] + [M + "," + x for x in [
    '"max_tokens":0', '"max_tokens":-1', '"max_tokens":1.5', '"max_tokens":"5"', '"max_tokens":1e400', '"max_tokens":' + "9" * 400,
    '"max_tokens":18446744073709551616', '"max_completion_tokens":0', '"temperature":-0.1', '"temperature":2.1', '"temperature":1e999',
    '"temperature":-1e999', '"temperature":"1"', '"temperature":NaN', '"temperature":Infinity', '"temperature":[]', '"top_p":1.01',
    '"top_p":-1', '"top_k":-1', '"top_k":4294967296', '"top_k":0.5', '"seed":1.5', '"seed":"x"', '"seed":1e40', '"seed":99999999999999999999',
    '"stop":1', '"stop":""', '"stop":["a","b","c","d","e"]', '"stop":["a",1]', '"stop":[""]', '"stop":{}', '"stream":1', '"stream":"true"',
    '"n":2', '"n":0', '"n":"1"', '"n":1e99', '"model":"other"', '"model":1', '"stream_options":{"include_usage":true}',
    '"stream":true,"stream_options":1', '"stream":true,"stream_options":{"include_usage":1}', '"stream":true,"stream_options":{"x":1}',
    '"logprobs":true', '"tools":[{"type":"function"}]', '"tool_choice":"auto"', '"response_format":{"type":"json_object"}',
    '"response_format":1', '"presence_penalty":0.5', '"frequency_penalty":-1', '"logit_bias":{"1":1}', '"nonsense":1', '"":1',
    '"modalities":["audio"]', '"max_tokens":5,',
]]]
GOOD = [("{" + M + "," + x + "}").encode() for x in [
    '"max_tokens":18446744073709551615', '"max_tokens":null,"stop":null,"temperature":null,"tools":null,"n":null,"stream":null', '"temperature":0',
    '"temperature":2', '"temperature":1e-300', '"temperature":-0.0', '"top_p":0', '"top_k":0', '"seed":-9223372036854775808', '"stop":[]', '"user":"u"',
    '"n":1', '"model":"fake"', '"model":null', '"logprobs":false', '"presence_penalty":0', '"response_format":{"type":"text"}', '"tools":[]',
    '"max_completion_tokens":5',
]] + [b'{"messages":[{"role":"user","content":"\\ud800 x \\udc00"}]}', b'{"messages":[{"role":"developer","content":"a"},{"role":"user","content":"b"},{"role":"assistant","content":"c","refusal":null,"tool_calls":[]},{"role":"user","content":"d"}]}']


def malformed():
    s = Server(delay_ms=0)
    for body in BAD:
        code, out = s.post(body)
        e = json.loads(out)["error"]
        assert code == 400 and set(e) == {"message", "type", "param", "code"} and e["message"], (body[:200], code, out)
        assert e["type"] == "invalid_request_error"
    for body in GOOD:
        code, out = s.post(body)
        assert code == 200, (body, code, out)
    for body in (b'{"prompt":1}', b'{"prompt":[1,2]}', b'{"prompt":["a","b"]}', b'{"prompt":""}', b'{"prompt":"a","echo":true}',
                 b'{"prompt":"a","best_of":2}', b'{"prompt":"a","logprobs":0}', b'{"prompt":"a","suffix":"b"}', b"{" + M.encode() + b"}"):
        code, out = s.post(body, "/v1/completions")
        assert code == 400 and "error" in json.loads(out), (body, code, out)
    assert s.post(b'{"prompt":["a"]}', "/v1/completions")[0] == 200
    print(f"    {len(BAD) + 9} bad bodies got a 400, {len(GOOD) + 1} odd but valid ones a 200")

    # The size limit, declared and not.
    k = s.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999\r\n\r\n")
    r = k.recv(4096)
    assert b" 413 " in r and b"request_too_large" in r, r
    big = b'{"messages":[{"role":"user","content":"' + b"x" * 1_000_000 + b'"}]}'
    assert s.post(big)[0] == 200
    for junk in (b"\0" * 5000, b"GET\r\n\r\n", b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n",
                 b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", b"GET /" + b"a" * 100_000 + b" HTTP/1.1\r\n\r\n",
                 b"GET /%ff%00 HTTP/1.1\r\nHost: x\r\n\r\n", b"GET /\xff\xfe HTTP/1.1\r\nHost: x\r\n\r\n"):
        k = s.raw(junk)
        r = k.recv(4096)
        assert b" 40" in r or b" 41" in r or b" 43" in r, (junk[:60], r)
        k.close()
    s.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\n{").close()

    # Two requests in one packet on one connection.
    one = b'{"messages":[{"role":"user","content":"pipelined"}]}'
    k = s.raw((b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(one) + one) * 2)
    got = b""
    while got.count(b'"content":"pipelined"') < 2:
        piece = k.recv(65536)
        assert piece, got
        got += piece

    rng, codes = random.Random(1), {}
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
    values = [None, True, False, 0, 1, -1, 2, 0.5, 1e308, 2**63, 2**64, -(2**63), 10**400, "", "a", "fake", "\ud800", "\0", [], ["a"], ["a"] * 5, [[]], {}, {"a": 1},
              {"include_usage": True}, {"type": "text"}, [{"role": "user", "content": "x"}], [{"role": "user", "content": [{"type": "text", "text": "\udfff"}]}]]
    keys = ["messages", "prompt", "model", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "seed", "stop", "stream", "stream_options",
            "n", "user", "logprobs", "echo", "suffix", "best_of", "tools", "tool_choice", "response_format", "logit_bias", "modalities", "presence_penalty"]

    def by_field():
        d = {"messages": [{"role": "user", "content": "hi"}]}
        for _ in range(rng.randint(0, 3)):
            d[rng.choice(keys)] = rng.choice(values)
        return json.dumps(d).encode()

    def by_byte():
        b = bytearray(rng.choice(GOOD))
        i, j = rng.randrange(len(b)), rng.randrange(len(b))
        b[i:i + rng.randint(0, 4)] = rng.choice([b[j:j + 20], b"[", b"{", b'"', b"\\u", b"\\ud800", b"1e999", b"-", b",", b"\xf0\x9f", bytes([rng.randrange(256)])])
        return bytes(b)

    t = time.perf_counter()
    for i in range(20_000):
        b = by_field() if i % 2 else by_byte()
        c.request("POST", rng.choice(["/v1/chat/completions", "/v1/completions"]), b)
        r = c.getresponse()
        out = r.read()
        codes[r.status] = codes.get(r.status, 0) + 1
        assert r.status in (200, 400), (b, r.status, out)
        if r.status == 400: json.loads(out)["error"]["message"]
        if i in (5_000, 19_999): codes[f"MB at {i}"] = rss_mb(s.p.pid)
    print(f"    20000 mutated bodies in {time.perf_counter() - t:.1f} s: {codes}")
    s.stop()


if __name__ == "__main__":
    for test in (basics, concurrent, disconnects, overload, shutdown, stalled, malformed):
        if len(sys.argv) > 2 and test.__name__ not in sys.argv[2:]: continue
        t = time.perf_counter()
        print(test.__name__, flush=True)
        test()
        print(f"    ok, {time.perf_counter() - t:.1f} s", flush=True)
    print("all passed")
