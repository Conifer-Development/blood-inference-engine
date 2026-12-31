"""What `bie serve` has to survive, with a real model. Uses only the standard library.

    python3 tests/survive_real.py BIE MODEL.gguf [TEST...]
"""
import http.client, json, os, resource, shutil, signal, socket, subprocess, sys, tempfile, threading, time, traceback

BIE, MODEL, ONLY = sys.argv[1], sys.argv[2], sys.argv[3:]


class Server:
    def __init__(self, *options, model=MODEL, **more):
        self.log = tempfile.TemporaryFile("w+")
        self.p = subprocess.Popen([BIE, "serve", model, "--port", "0", *options], stderr=self.log, stdin=subprocess.DEVNULL, **more)
        self.port = None
        self.starts(1)

    def said(self):
        return os.pread(self.log.fileno(), 1 << 20, 0).decode()

    def starts(self, times, seconds=60):
        end = time.time() + seconds
        while (lines := [l for l in self.said().splitlines() if l.startswith("Listening on")]).__len__() < times:
            assert time.time() < end and self.p.poll() is None, self.said()
            time.sleep(0.01)
        port = int(lines[-1].rsplit(":", 1)[1])
        assert self.port in (None, port), "another port"
        self.port = port

    def server(self):
        """The process that has the models."""
        for t in os.listdir(f"/proc/{self.p.pid}/task"):
            for kid in open(f"/proc/{self.p.pid}/task/{t}/children").read().split(): return int(kid)
        return self.p.pid

    def ask(self, n=4, address="127.0.0.1", source=None):
        c = http.client.HTTPConnection(address, self.port, timeout=60, source_address=source and (source, 0))
        c.request("POST", "/v1/completions", json.dumps({"prompt": "Once upon a time", "max_tokens": n, "temperature": 0}))
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def works(self, **more):
        status, body = self.ask(**more)
        return status == 200 and body["usage"]["completion_tokens"] > 0

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read().decode()

    def stop(self):
        self.p.send_signal(signal.SIGTERM)
        assert self.p.wait(50) == 0, self.said()


def a_shortened_model_file():
    with tempfile.TemporaryDirectory() as folder:
        path = folder + "/model.gguf"
        shutil.copyfile(MODEL, path)
        s = Server(model=path)
        assert s.works()
        # Whatever isn't in memory yet is gone, and so is the server when it reads that.
        os.truncate(path, 1 << 20)
        os.kill(s.server(), signal.SIGBUS)
        end = time.time() + 30
        while "Starting it again" not in s.said() or "got shorter" not in s.said(): assert time.time() < end, s.said(); time.sleep(0.01)
        time.sleep(2)
        assert s.p.poll() is None, s.said()
        shutil.copyfile(MODEL, folder + "/new.gguf")
        os.rename(folder + "/new.gguf", path)
        s.starts(2)
        assert s.works()
        s.stop()


def out_of_memory():
    s = Server()
    assert s.works()
    start = time.time()
    os.kill(s.server(), signal.SIGKILL)
    while True:
        try:
            if s.works(): break
        except (OSError, http.client.HTTPException):
            assert time.time() < start + 60, s.said()
            time.sleep(0.005)
    took = time.time() - start
    assert "bie_restarts_total 1\n" in s.get("/metrics")[1]
    s.stop()
    return f"answered again after {took * 1000:.0f} ms"


def one_address_with_hundreds_of_connections():
    s = Server()
    idle = []
    for _ in range(300):
        c = socket.create_connection(("127.0.0.1", s.port), source_address=("127.0.0.2", 0))
        c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n")
        idle.append(c)
    assert s.works(source="127.0.0.3")
    # Those over the limit were told why.
    idle[-1].settimeout(5)
    assert idle[-1].recv(1000).startswith(b"HTTP/1.1 429")
    for c in idle: c.close()
    s.stop()


def health_and_drain():
    s = Server()
    assert s.get("/health") == (200, '{"status":"ok"}') and s.get("/health/live")[0] == 200 and s.get("/health/ready")[0] == 200
    # Halfway through its question when the stop begins.
    probe = socket.create_connection(("127.0.0.1", s.port), 10)
    probe.sendall(b"GET /health/ready HTTP/1.1\r\nHost: localhost\r\n")
    got = []
    t = threading.Thread(target=lambda: got.append(s.ask(150)))
    t.start()
    time.sleep(0.4)
    s.p.send_signal(signal.SIGTERM)
    time.sleep(0.1)
    probe.sendall(b"\r\n")
    said = probe.recv(1000).decode()
    assert said.startswith("HTTP/1.1 503") and "Retry-After" in said, said
    try:
        assert not s.get("/health/ready")
    except ConnectionRefusedError:
        pass
    assert s.p.wait(50) == 0
    t.join()
    assert got[0][0] == 200


def more_threads_than_cpus():
    s = Server("--threads", "4096")
    assert "is more than" in s.said() and s.works()
    s.stop()


def few_files():
    s = Server(preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128)))
    held = [socket.create_connection(("127.0.0.1", s.port), source_address=("127.0.0.2", 0)) for _ in range(300)]
    start = time.time()
    assert s.works(source="127.0.0.3") and time.time() < start + 5, "it waited for the others"
    for c in held: c.close()
    s.stop()


def ipv6():
    s = Server("--host", "::")
    assert s.works(address="::1") and s.works(address="127.0.0.1")
    s.stop()


def run(test):
    start = time.time()
    try:
        said = test()
        print(f"ok   {test.__name__} ({time.time() - start:.1f} s){': ' + said if said else ''}", flush=True)
    except BaseException as e:
        failed.append(test)
        print(f"FAIL {test.__name__}: {e!r}, line {traceback.extract_tb(e.__traceback__)[1].lineno}", flush=True)


failed = []
tests = [a_shortened_model_file, out_of_memory, one_address_with_hundreds_of_connections, health_and_drain, more_threads_than_cpus, few_files, ipv6]
for t in tests:
    if not ONLY or t.__name__ in ONLY: run(t)
sys.exit(len(failed) > 0)
