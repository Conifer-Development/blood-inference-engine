"""End-to-end test of the server over real sockets, with the fake engine and the `openai` client.

    blood build bie.server.fake.main -o /tmp/bie-fake
    python3 -m venv /tmp/venv && /tmp/venv/bin/pip install 'openai[realtime]' prometheus_client
    /tmp/venv/bin/python src/server/e2e.py /tmp/bie-fake [TEST...]

With no names it runs every test but `overhead`, which measures and wants a release build and a quiet machine.
"""
import atexit, base64, glob, http.client, json, math, random, signal, socket, subprocess, sys, threading, time, warnings
import openai
from prometheus_client.parser import text_string_to_metric_families

warnings.simplefilter("ignore", DeprecationWarning)  # /v1/completions

BIN = sys.argv[1]


class Server:
    """The fake engine, on a free port. The keywords are its arguments."""

    def __init__(self, delay_ms=5, slots=4, max_queue=64, drain_ms=30_000, max_body=2**20, key="", cors="", listener=""):
        args = [0, delay_ms, slots, max_queue, drain_ms, max_body, key, cors, listener]
        self.p = subprocess.Popen([BIN, *map(str, args)], stderr=subprocess.PIPE, text=True)
        atexit.register(self.p.kill)
        self.port = int(self.p.stderr.readline().rsplit(":", 1)[1])
        self.ai = openai.OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key=key or "x", max_retries=0, timeout=60)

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

    def curl(self, path, *args):
        """Status, headers in lower case, body."""
        r = subprocess.run(["curl", "-sS", "-i", "-m", "20", *args, f"http://127.0.0.1:{self.port}{path}"], capture_output=True, check=True)
        head, _, body = r.stdout.partition(b"\r\n\r\n")
        status, *lines = head.decode().split("\r\n")
        return int(status.split()[1]), {k.lower(): v for k, v in (x.split(": ", 1) for x in lines)}, body

    def metrics(self, *args):
        status, head, body = self.curl("/metrics", *args)
        assert status == 200 and head["content-type"] == "text/plain; version=0.0.4", head
        return {(x.name, *sorted(x.labels.values())): x.value for m in text_string_to_metric_families(body.decode()) for x in m.samples}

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
    assert s.ai.models.retrieve("fake").id == "fake"
    for call in (lambda: s.ai.models.retrieve("a/b c"), lambda: s.ai.completions.create(model="a/b c", prompt="x"),
                 lambda: s.ai.chat.completions.create(model="a/b c", messages=[{"role": "user", "content": "x"}], stream=True)):
        try:
            call()
            raise SystemExit("a model that isn't there answered")
        except openai.NotFoundError as e:
            assert e.code == "model_not_found" and "'a/b c'" in e.message, e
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
    status, _, body = s.curl("/v1/models/a/b")
    assert status == 404 and "'a/b'" in json.loads(body)["error"]["message"]
    s.stop()


def choices():
    s = Server(delay_ms=5, slots=3, max_queue=3)
    r = s.chat("one two three", n=3)
    assert [(c.index, c.message.content, c.finish_reason) for c in r.choices] == [(i, "one two three", "stop") for i in range(3)]
    assert (r.usage.prompt_tokens, r.usage.completion_tokens) == (3, 9)
    # Each choice draws its own samples, and all of them again for the same seed.
    seeds = [c.message.content.split("seed: ")[1].split(",")[0] for c in s.chat("!job", n=3, seed=2**64 - 2).choices]
    assert seeds == [str(2**64 - 2), str(2**64 - 1), "0"], seeds

    # Six choices over three slots, so half of them start late.
    text, ends, usage = [""] * 6, [None] * 6, None
    for c in s.chat("a b c", n=6, stream=True, stream_options={"include_usage": True}):
        usage = c.usage or usage
        for x in c.choices:
            assert ends[x.index] is None
            text[x.index] += x.delta.content or ""
            ends[x.index] = x.finish_reason
    assert text == ["a b c"] * 6 and ends == ["stop"] * 6 and (usage.prompt_tokens, usage.completion_tokens) == (3, 18), (text, ends, usage)
    r = s.ai.completions.create(model="fake", prompt="!count 5", n=2, max_tokens=2)
    assert [(c.text, c.finish_reason) for c in r.choices] == [("0 1", "length")] * 2

    def idle():
        t = time.perf_counter()
        while s.metrics()[("bie_completions_running",)]: assert time.perf_counter() - t < 1

    # One failure ends the request, and hanging up frees every slot.
    for stream in (True, False):
        try:
            r = s.chat("!fail a b", n=6, stream=stream)
            for _ in r: pass
            raise SystemExit("a broken job succeeded")
        except openai.APIError as e:
            assert "broke" in e.message
        idle()
    r = s.chat("!count 2000", n=6, stream=True)
    next(iter(r))
    try:
        s.chat("x", n=1)
        raise SystemExit("a full queue took another request")
    except openai.RateLimitError:
        pass
    r.close()
    idle()
    assert len(s.chat("x", n=6).choices) == 6
    s.stop()


def auth():
    s = Server(key="sk-Key.1")
    assert s.chat("hi").choices[0].message.content == "hi"
    post = ["-d", json.dumps({"messages": [{"role": "user", "content": "hi"}]})]
    for path, args in (("/v1/models", []), ("/metrics", []), ("/v1/chat/completions", post), ("/nowhere", [])):
        for key in (None, "", "sk-Key.", "sk-Key.12", "sk-key.1", "x" * 7000, "\xff"):
            status, head, body = s.curl(path, *args, *([] if key is None else ["-H", f"Authorization: Bearer {key}"]))
            assert status == 401 and json.loads(body)["error"]["code"] == "invalid_api_key" and head["www-authenticate"] == "Bearer", (path, key, body)
        assert s.curl(path, *args, "-H", "Authorization: Basic sk-Key.1")[0] == 401
        assert s.curl(path, *args, "-H", "authorization: bearer sk-Key.1")[0] == (404 if path == "/nowhere" else 200)
    s.health_ms()
    try:
        s.ai.with_options(api_key="other").models.list()
        raise SystemExit("a wrong key was let in")
    except openai.AuthenticationError as e:
        assert e.code == "invalid_api_key"
    # Turned away on its head, before the body comes.
    k = s.raw(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1000000\r\n\r\n")
    assert b" 401 " in k.recv(4096)
    s.stop()


def cors():
    origin, allow = "https://app.example", "access-control-allow-origin"
    ask = ["-H", f"Origin: {origin}", "-H", "Access-Control-Request-Method: POST", "-H", "Access-Control-Request-Headers: authorization,x-stainless-os"]
    post = ["-H", f"Origin: {origin}", "-H", "Authorization: Bearer k", "-d"]
    s = Server(cors=origin, key="k")
    # A preflight carries no key.
    status, head, body = s.curl("/v1/chat/completions", "-X", "OPTIONS", *ask)
    assert status == 204 and body == b"" and head[allow] == origin and "POST" in head["access-control-allow-methods"], head
    assert head["access-control-allow-headers"] == "Authorization, *"
    for data, want in (({"messages": [{"role": "user", "content": "hi"}]}, 200), ({"messages": [{"role": "user", "content": "hi"}], "stream": True}, 200), ({}, 400)):
        status, head, _ = s.curl("/v1/chat/completions", *post, json.dumps(data))
        assert (status, head[allow]) == (want, origin), (status, head)
    assert s.curl("/v1/models")[1][allow] == origin  # a 401, which a page wants to read too
    assert f"Access-Control-Allow-Origin: {origin}".encode() in s.raw(b"GET\r\n\r\n").recv(4096)
    s.stop()
    s = Server()
    status, head, _ = s.curl("/v1/chat/completions", "-X", "OPTIONS", *ask)
    assert status == 405 and allow not in head
    assert allow not in s.curl("/health", "-H", f"Origin: {origin}")[1]
    s.stop()


def read_all(k):
    got = b""
    while piece := k.recv(65536): got += piece
    return got


def refusals():
    """What the HTTP package refuses by itself comes as JSON too."""
    s = Server(delay_ms=0, max_body=3_000_000)
    post = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
    big = b"".join(b"10000\r\n" + b" " * 65536 + b"\r\n" for _ in range(50))
    for data, status, code in (
        (b"\0" * 5000, 400, "bad_request"), (b"GET\r\n\r\n", 400, "bad_request"), (post + b"Content-Length: -1\r\n\r\n", 400, "bad_request"),
        (post + b"Transfer-Encoding: chunked\r\n\r\nzz\r\n", 400, "bad_request"), (b"GET /%zz HTTP/1.1\r\nHost: localhost\r\n\r\n", 400, "bad_request"),
        (b"GET /" + b"a" * 100_000 + b" HTTP/1.1\r\n\r\n", 414, "uri_too_long"), (b"GET / HTTP/1.1\r\nHost: localhost\r\nX: " + b"a" * 9000 + b"\r\n\r\n", 431, "headers_too_large"),
        (b"GET / HTTP/1.1\r\nHost: localhost\r\n" + b"X: 1\r\n" * 99 + b"\r\n", 431, "headers_too_large"),
        (b"CONNECT a:1 HTTP/1.1\r\nHost: a:1\r\n\r\n", 501, "not_implemented"),
        (post + b"Transfer-Encoding: chunked\r\n\r\n" + big, 413, "request_too_large"),
        (post + b"Content-Length: 3000001\r\n\r\n", 413, "request_too_large"),
        (b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\nGET\r\n\r\n", 200, None),
    ):
        k = s.raw(b"")
        try: k.sendall(data)
        except ConnectionError: pass
        k.shutdown(socket.SHUT_WR)
        got = read_all(k)
        if code is None:
            first, got = got.split(b'{"status":"ok"}')
            assert b" 200 OK" in first, first
            status, code = 400, "bad_request"
        head, _, body = got.partition(b"\r\n\r\n")
        assert head.startswith(b"HTTP/1.1 %d " % status) and b"Content-Type: application/json" in head and b"Connection: close" in head, (data[:60], got)
        assert b"Content-Length: %d" % len(body) in head and json.loads(body)["error"]["code"] == code, (data[:60], got)
    # A larger limit lets a larger body through. The fake's context is what stops it.
    ok = b'{"messages":[{"role":"user","content":"' + b"x" * 2_500_000 + b'"}]}'
    assert s.post(ok)[0] == 200
    s.stop()


def timeout():
    s = Server()
    k = s.raw(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{", wait=20)
    got = read_all(k)
    assert b" 408 " in got and json.loads(got.split(b"\r\n\r\n")[1])["error"]["code"] == "request_timeout", got
    s.stop()


def pages():
    """Web pages: another origin, and a name that points at this machine, are turned away. Programs aren't."""
    s = Server()
    ask = b'{"messages":[{"role":"user","content":"hi"}]}'
    def status(host, *more):
        lines = [b"POST /v1/chat/completions HTTP/1.1", b"Host: " + host, b"Connection: close", b"Content-Length: %d" % len(ask), *more]
        return int(read_all(s.raw(b"\r\n".join(lines) + b"\r\n\r\n" + ask)).split()[1])
    for host in (b"localhost", b"127.0.0.1:%d" % s.port, b"[::1]:80", b"LOCALHOST:1"): assert status(host) == 200, host
    assert status(b"localhost:80", b"Origin: http://localhost:80") == 200
    for host, *more in ((b"evil.example",), (b"localhost.evil.example",), (b"localhost", b"Origin: https://evil.example"), (b"localhost", b"Origin: null"),
                        (b"evil.example:80", b"Origin: http://evil.example:80")): assert status(host, *more) == 403, (host, more)
    s.stop()


def metrics():
    s = Server(delay_ms=20, slots=2)
    s.chat("one two three")
    s.chat("one two", n=2)
    text_of(s.chat("one", stream=True))
    for _ in range(2): s.post(b"{")
    s.curl("/nowhere/%22%0a")
    held = [s.chat("!count 500", stream=True) for _ in range(3)]
    m = s.metrics()
    chat = "/v1/chat/completions"
    assert m[("bie_slots",)] == 2 and m[("bie_completions_running",)] == 2 and m[("bie_completions_waiting",)] == 1, m
    assert m[("bie_prompt_tokens_total",)] == 3 + 2 * 2 + 1 and m[("bie_completion_tokens_total",)] == 3 + 2 * 2 + 1, m
    assert m[("bie_http_responses_total", chat, "200")[:1] + tuple(sorted((chat, "200")))] == 6 and m[("bie_http_responses_total", chat, "400")[:1] + tuple(sorted((chat, "400")))] == 2, m
    assert m[("bie_http_responses_total", "404", "other")] == 1, m
    assert m[("bie_request_duration_seconds_count",)] == 3 and 0.1 < m[("bie_request_duration_seconds_sum",)] < 1, m
    [h.close() for h in held]
    time.sleep(0.3)
    m = s.metrics()
    assert m[("bie_requests_cancelled_total",)] == 3 and m[("bie_completions_running",)] == 0 == m[("bie_completions_waiting",)], m
    s.stop()


def connections():
    """Which replies leave the connection open. `http` ends every stream with it, see `exchange_write_pull_head`."""
    s = Server()
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
    c.connect()
    local = c.sock.getsockname()
    for body, status in ((b'{"messages":[{"role":"user","content":"a b"}]}', 200), (b"{", 400), (b'{"model":"x"}', 404)) * 3:
        c.request("POST", "/v1/chat/completions", body)
        r = c.getresponse()
        r.read()
        assert r.status == status and c.sock and c.sock.getsockname() == local
    c.request("POST", "/v1/chat/completions", b'{"messages":[{"role":"user","content":"a b"}],"stream":true}')
    r = c.getresponse()
    assert r.headers["connection"] == "close" and r.read().endswith(b"data: [DONE]\n\n")
    s.stop()


def hostile():
    """A stream's pace while others stall, trickle, flood and hang up."""
    s = Server(delay_ms=5, slots=8)
    body = lambda text, **kw: json.dumps({"messages": [{"role": "user", "content": text}], **kw}).encode()
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n"
    on = True

    def gaps(n=300):
        out, last = [], None
        for _ in s.chat(f"!count {n}", stream=True):
            now = time.perf_counter()
            if last: out.append((now - last) * 1000)
            last = now
        assert len(out) == n + 1, len(out)
        return sorted(out)

    calm = gaps()
    # Streams nobody reads, with the smallest window, and bodies that never end.
    held = []
    for _ in range(4):
        k = socket.socket()
        k.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1)
        k.connect(("127.0.0.1", s.port))
        k.sendall(head % len(body("!count 2040", stream=True)) + body("!count 2040", stream=True))
        held.append(k)
    held += [s.raw(head % 1_000_000 + b"{") for _ in range(50)]

    def trickle():
        while on:
            for k in held[4:]: k.sendall(b" ")
            time.sleep(0.05)

    def flood():
        while on: s.raw(b"").close(); s.post(b"[" * 10_000); s.raw(b"\0" * 5000).close()

    ts = [threading.Thread(target=f) for f in (trickle, flood)]
    [t.start() for t in ts]
    busy = gaps()
    on = False
    [t.join() for t in ts]
    print(f"    gap between tokens, median and worst: {calm[150]:.1f} and {calm[-1]:.1f} ms alone, {busy[150]:.1f} and {busy[-1]:.1f} ms under attack")
    assert busy[150] < calm[150] * 2 and busy[-1] < 100
    [k.close() for k in held]
    s.stop()


def overhead(n=32, tokens=2000):
    """CPU time per token of the server alone: the fake engine does next to nothing."""
    s = Server(delay_ms=3, slots=n)
    data = json.dumps({"messages": [{"role": "user", "content": f"!count {tokens}"}], "stream": True}).encode()
    req = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(data) + data
    # One process per eight streams, reading raw bytes, so that the client keeps up.
    drain = ("import socket,sys,select\n"
             "ks=[socket.create_connection(('127.0.0.1',int(sys.argv[1]))) for _ in range(8)]\n"
             "[k.sendall(sys.argv[2].encode()) for k in ks]\n"
             "while ks:\n for k in select.select(ks,[],[])[0]:\n  if not k.recv(1<<16): ks.remove(k)\n")
    cpu = lambda: {t: int(open(t).read().split()[0]) for t in glob.glob(f"/proc/{s.p.pid}/task/*/schedstat")}
    for _ in range(3):
        before, t = cpu(), time.perf_counter()
        ps = [subprocess.Popen([sys.executable, "-c", drain, str(s.port), req.decode()]) for _ in range(n // 8)]
        [p.wait() for p in ps]
        wall, after = time.perf_counter() - t, cpu()
        used = sorted((after[k] - before.get(k, 0) for k in after), reverse=True)
        total = n * tokens
        print(f"    {total} tokens in {wall:.2f} s ({total / wall:.0f}/s, {tokens / wall:.0f} rounds/s): "
              f"{sum(used) / total / 1000:.2f} us CPU per token, by thread {[round(u / total / 1000, 2) for u in used if u > total * 10]}")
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
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n"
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
    '"n":0', '"n":"1"', '"n":1e99', '"model":1', '"stream_options":{"include_usage":true}',
    '"stream":true,"stream_options":1', '"stream":true,"stream_options":{"include_usage":1}', '"stream":true,"stream_options":{"x":1}',
    '"logprobs":true', '"tools":[{"type":"function"}]', '"tool_choice":"auto"', '"response_format":{"type":"json_object"}',
    '"response_format":1', '"presence_penalty":2.5', '"frequency_penalty":-3', '"logit_bias":{"x":1}', '"logit_bias":{"1":101}', '"repetition_penalty":0', '"min_p":2', '"chat_template_kwargs":{"x":1}', '"nonsense":1', '"":1',
    '"modalities":["audio"]', '"max_tokens":5,',
]]]
GOOD = [("{" + M + "," + x + "}").encode() for x in [
    '"max_tokens":18446744073709551615', '"max_tokens":null,"stop":null,"temperature":null,"tools":null,"n":null,"stream":null', '"temperature":0',
    '"temperature":2', '"temperature":1e-300', '"temperature":-0.0', '"top_p":0', '"top_k":0', '"seed":-9223372036854775808', '"stop":[]', '"user":"u"',
    '"n":1', '"n":2', '"model":"fake"', '"model":null', '"logprobs":false', '"presence_penalty":0.5', '"frequency_penalty":-1', '"logit_bias":{"1":-100}', '"min_p":0.1', '"repetition_penalty":1.1', '"chat_template_kwargs":{"enable_thinking":false}', '"response_format":{"type":"text"}', '"tools":[]',
    '"max_completion_tokens":5',
]] + [b'{"messages":[{"role":"user","content":"\\ud800 x \\udc00"}]}', b'{"messages":[{"role":"developer","content":"a"},{"role":"user","content":"b"},{"role":"assistant","content":"c","refusal":null,"tool_calls":[]},{"role":"user","content":"d"}]}']


def live():
    """The realtime API with OpenAI's own client, then with clients that send rubbish, and what a shutdown says."""
    s = Server(listener="ears", key="secret")
    piece = base64.b64encode(bytes(4800)).decode()  # 100 ms
    with s.ai.realtime.connect(extra_query={"intent": "transcription"}) as c:
        c.session.update(session={"type": "transcription", "audio": {"input": {"transcription": {"model": "ears", "language": "en"}, "turn_detection": None}}})
        for _ in range(4): c.input_audio_buffer.append(audio=piece)
        c.input_audio_buffer.commit()
        c.send({"type": "response.create", "event_id": "mine"})
        seen = {}
        while "error" not in seen or not any(k.endswith("completed") for k in seen):
            e = c.recv()
            seen.setdefault(e.type, []).append(e)
        name = "conversation.item.input_audio_transcription"
        assert [e.delta for e in seen[f"{name}.delta"]] == [" 1", " 2", " of 19200"], seen
        assert seen[f"{name}.completed"][0].transcript == " 1 2 of 19200" and seen["error"][0].error.event_id == "mine"
        assert s.metrics("-H", "Authorization: Bearer secret")[("bie_live_connections",)] == 1
    # A client that sets nothing up gets its turns from the server, as from OpenAI's: half a second of hum in the quiet, twice.
    hum = b"".join(int(6000 * math.sin(i * 0.3)).to_bytes(2, "little", signed=True) for i in range(12000))
    with s.ai.realtime.connect(extra_query={"intent": "transcription"}) as c:
        sound = 2 * (bytes(48000) + hum + bytes(48000))
        for i in range(0, len(sound), 4800): c.input_audio_buffer.append(audio=base64.b64encode(sound[i:i + 4800]).decode())
        seen, done = {}, 0
        while done < 2:
            e = c.recv()
            done += e.type.endswith("completed")
            seen.setdefault(e.type.split(".")[-1], []).append(e)
        assert seen["created"][0].session.audio.input.turn_detection.silence_duration_ms == 500, seen
        ids = [e.item_id for e in seen["speech_started"]]
        assert len(set(ids)) == 2 and all([e.item_id for e in seen[k]] == ids for k in ["speech_stopped", "committed", "completed"]), seen
        starts, ends = [e.audio_start_ms for e in seen["speech_started"]], [e.audio_end_ms for e in seen["speech_stopped"]]
        assert all(a <= x <= a + 200 for a, x in zip([700, 3200], starts)) and all(a <= x <= a + 200 for a, x in zip([2000, 4500], ends)), (starts, ends)

    hello = (b"GET /v1/realtime?intent=transcription HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\nUpgrade: websocket\r\n"
             b"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
    rng = random.Random(1)
    event = b'{"type":"input_audio_buffer.commit"}'
    good = b"\x81" + bytes([0x80 | len(event)]) + bytes(4) + event
    codes = {}
    for i in range(1500):
        k = s.raw(hello)
        b = bytearray(good * 3)
        for _ in range(rng.randrange(1, 4)): b[rng.randrange(len(b))] = rng.randrange(256)
        k.sendall(bytes(b[:rng.randrange(1, len(b))]))
        if i % 3 == 0:  # hang up without waiting
            k.close()
            continue
        k.shutdown(socket.SHUT_WR)
        try: out = read_all(k)
        except ConnectionResetError: out = b""
        code = out.split(b" ")[1].decode() if out else "reset"
        codes[code] = codes.get(code, 0) + 1
        k.close()
    for _ in range(100):
        if (left := s.metrics("-H", "Authorization: Bearer secret")[("bie_live_connections",)]) == 0: break
        time.sleep(0.02)
    assert left == 0 and set(codes) <= {"101", "429", "reset"}, (left, codes)
    print(f"    1500 clients that sent rubbish: {codes}, {rss_mb(s.p.pid)} MB")

    k = s.raw(hello)
    time.sleep(0.2)
    s.stop()
    assert b"\x03\xe9The server is shutting down." in read_all(k)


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
    k = s.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999\r\n\r\n")
    r = k.recv(4096)
    assert b" 413 " in r and b"request_too_large" in r, r
    big = b'{"messages":[{"role":"user","content":"' + b"x" * 1_000_000 + b'"}]}'
    assert s.post(big)[0] == 200
    for junk in (b"\0" * 5000, b"GET\r\n\r\n", b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n",
                 b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", b"GET /" + b"a" * 100_000 + b" HTTP/1.1\r\n\r\n",
                 b"GET /%ff%00 HTTP/1.1\r\nHost: localhost\r\n\r\n", b"GET /\xff\xfe HTTP/1.1\r\nHost: localhost\r\n\r\n"):
        k = s.raw(junk)
        r = k.recv(4096)
        assert b" 40" in r or b" 41" in r or b" 43" in r, (junk[:60], r)
        k.close()
    s.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{").close()

    # Two requests in one packet on one connection.
    one = b'{"messages":[{"role":"user","content":"pipelined"}]}'
    k = s.raw((b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(one) + one) * 2)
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
        assert r.status in (200, 400, 404), (b, r.status, out)
        if r.status != 200: json.loads(out)["error"]["message"]
        if i in (5_000, 19_999): codes[f"MB at {i}"] = rss_mb(s.p.pid)
    print(f"    20000 mutated bodies in {time.perf_counter() - t:.1f} s: {codes}")
    s.stop()


if __name__ == "__main__":
    tests = [basics, choices, auth, cors, refusals, pages, metrics, connections, concurrent, hostile, disconnects, overload, shutdown, stalled, live, malformed, timeout, overhead]
    for test in tests:
        if test.__name__ not in (sys.argv[2:] or [t.__name__ for t in tests[:-1]]): continue
        t = time.perf_counter()
        print(test.__name__, flush=True)
        test()
        print(f"    ok, {time.perf_counter() - t:.1f} s", flush=True)
    print("all passed")
