"""A closed-loop load generator for streamed chat completions.

One thread and one selector. While requests run it only stamps and stores bytes, and it reads them
afterwards, so that the client takes as little CPU time as possible from the server it measures.
"""

import json
import selectors
import socket
import time


class Reply:
    """What one request got back. `feed` it the raw bytes with the time each piece arrived."""

    def __init__(self):
        self.status = 0
        self.text = ""
        self.times = []  # arrival of each piece of text
        self.finish = None
        self.usage = {}
        self.done = False
        self.error = None
        self._raw = b""
        self._body = b""
        self._chunked = False
        self._head = True

    def feed(self, at, data):
        self._raw += data
        if self._head:
            head, sep, rest = self._raw.partition(b"\r\n\r\n")
            if not sep:
                return
            self._head = False
            self.status = int(head.split(None, 2)[1])
            self._chunked = b"transfer-encoding: chunked" in head.lower()
            self._raw = rest
        if self._chunked:
            self._dechunk()
        else:
            self._body, self._raw = self._body + self._raw, b""
        if self.status != 200:
            self.error = f"status {self.status}: {self._body[:300].decode(errors='replace')}"
            return
        *lines, self._body = self._body.split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                self._event(at, line[5:].strip())

    def _dechunk(self):
        while True:
            size, sep, rest = self._raw.partition(b"\r\n")
            if not sep:
                return
            n = int(size.split(b";")[0], 16)
            if len(rest) < n + 2:
                return
            self._body += rest[:n]
            self._raw = rest[n + 2:]

    def _event(self, at, data):
        if data == b"[DONE]":
            self.done = True
            return
        event = json.loads(data)
        if "error" in event:
            self.error = json.dumps(event["error"])[:300]
            return
        if event.get("usage"):
            self.usage = event["usage"]
        for choice in event.get("choices", []):
            # Both servers open with an empty piece that only names the role. It isn't a token.
            piece = choice.get("delta", {}).get("content")
            if piece:
                self.text += piece
                self.times.append(at)
            self.finish = choice.get("finish_reason") or self.finish


class Result:
    """One finished request, with times in seconds."""

    def __init__(self, index, start, pieces):
        self.index = index
        self.start = start
        self.reply = Reply()
        for at, data in pieces:
            self.reply.feed(at, data)
        self.end = pieces[-1][0] if pieces else start

    @property
    def ttft(self):
        return self.reply.times[0] - self.start if self.reply.times else None

    @property
    def gaps(self):
        t = self.reply.times
        return [b - a for a, b in zip(t, t[1:])]


def _open(port, body):
    data = json.dumps(body).encode()
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n")
    start = time.monotonic()
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(head.encode() + data)
    s.setblocking(False)
    return s, start


def run(port, bodies, clients, timeout=600):
    """Sends every body, `clients` at a time, each client starting its next request as soon as the last
    one ends. Returns the results in the order of `bodies`."""
    waiting = list(enumerate(bodies))[::-1]
    results = [None] * len(bodies)
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as sel:

        def launch():
            if waiting:
                index, body = waiting.pop()
                s, start = _open(port, body)
                sel.register(s, selectors.EVENT_READ, (index, start, []))

        for _ in range(clients):
            launch()
        while sel.get_map():
            for key, _ in sel.select(timeout=1):
                index, start, pieces = key.data
                now = time.monotonic()
                try:
                    data = key.fileobj.recv(1 << 18)
                except ConnectionResetError:
                    data = b""
                if data:
                    pieces.append((now, data))
                    tail = b"".join(d for _, d in pieces[-3:])[-64:]
                    if b"data: [DONE]" not in tail:
                        continue
                sel.unregister(key.fileobj)
                key.fileobj.close()
                results[index] = (index, start, pieces)
                launch()
            if time.monotonic() > deadline:
                for key in list(sel.get_map().values()):
                    key.fileobj.close()
                raise TimeoutError(f"requests still open after {timeout} s")
    return [Result(*r) for r in results]
