"""Crashes, hangs and stops `bie serve`'s keeper in every way it has to survive. Uses only the standard library.

    blood build --release bie.app.crash.main -o /tmp/bie-crash
    python3 tests/crash.py /tmp/bie-crash [TEST...]
"""
import http.client, json, os, re, signal, socket, subprocess, sys, threading, time, traceback

BIN, ONLY = sys.argv[1], sys.argv[2:]


class Server:
    def __init__(self, *args, **more):
        self.p = subprocess.Popen([BIN, "0", *args], stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, **more)
        self.lines, self.came = [], threading.Condition()
        threading.Thread(target=self.read, daemon=True).start()
        self.port = int(self.waits_for("Listening on").rsplit(":", 1)[1])

    def read(self):
        for line in self.p.stderr:
            with self.came:
                self.lines.append(line.rstrip())
                self.came.notify_all()

    def waits_for(self, text, times=1, seconds=30):
        with self.came:
            found = lambda: [l for l in self.lines if text in l]
            assert self.came.wait_for(lambda: len(found()) >= times, seconds), (text, self.lines)
            return found()[times - 1]

    def worker(self):
        kids = open(f"/proc/{self.p.pid}/task/{self.p.pid}/children").read().split()
        kids += [k for t in os.listdir(f"/proc/{self.p.pid}/task") if int(t) != self.p.pid for k in open(f"/proc/{self.p.pid}/task/{t}/children").read().split()]
        assert len(kids) == 1, kids
        return int(kids[0])

    def ask(self, prompt="hello", port=None):
        c = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=30)
        c.request("POST", "/v1/completions", json.dumps({"prompt": prompt, "max_tokens": 1000}), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def works(self, port=None):
        status, body = self.ask("one two", port)
        return status == 200 and body["choices"][0]["text"] == "one two"

    def get(self, path, port=None):
        c = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=30)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read().decode()

    def ends(self, seconds=10):
        code = self.p.wait(seconds)
        return code


def is_alive(pid):
    """Neither gone nor a zombie."""
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def gone(pid, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if not is_alive(pid): return True
        time.sleep(0.02)
    return False


def dropped(s, prompt):
    try:
        s.ask(prompt)
    except (OSError, http.client.HTTPException):
        return True
    return False


def a_trap_costs_only_the_requests_of_that_moment():
    s = Server()
    first = s.worker()
    for n in range(1, 3):
        assert dropped(s, "!trap")
        s.waits_for("Listening on", n + 1)
        s.waits_for("blood trap", n)
        assert re.search(rf"the server ended: a trap.*Starting it again.*restart {n}\.", s.waits_for(f"restart {n}."))
        assert s.works() and f"\nbie_restarts_total {n}\n" in s.get("/metrics")[1]
    assert s.worker() != first and not is_alive(first)
    s.p.send_signal(signal.SIGTERM)
    assert s.ends() == 0, s.lines


def signals_are_named():
    for number, words in [(signal.SIGBUS, "got shorter"), (signal.SIGKILL, "SIGKILL"), (signal.SIGSEGV, "SIGSEGV"), (signal.SIGABRT, "SIGABRT")]:
        s = Server()
        os.kill(s.worker(), number)
        assert words in s.waits_for("the server ended")
        s.waits_for("Listening on", 2)
        assert s.works()
        s.p.send_signal(signal.SIGINT)
        assert s.ends() == 0


def clients_wait_while_it_starts_again():
    s = Server()
    os.kill(s.worker(), signal.SIGKILL)
    start, refused = time.time(), 0
    while True:
        try:
            assert s.works()
            break
        except ConnectionError:
            refused += 1
            time.sleep(0.001)
    took = time.time() - start
    assert took < 5
    s.p.send_signal(signal.SIGTERM)
    assert s.ends() == 0
    return f"answers again after {took * 1000:.0f} ms, {refused} tries refused"


def pauses_grow():
    s = Server()
    waits = []
    for n in range(1, 5):
        os.kill(s.worker(), signal.SIGKILL)
        line = s.waits_for(f"restart {n}.")
        found = re.search(r"in (\d+) second", line)
        waits.append(int(found[1]) if found else 0)
        if n == 4: break
        s.waits_for("Listening on", n + 1)
    assert waits == [0, 1, 2, 4], waits
    # It stops at once although it is in a pause.
    s.p.send_signal(signal.SIGTERM)
    assert s.ends(2) == 0


def a_hang_counts_as_a_crash():
    for word, seconds in [("!hang", 12), ("!spin", 15)]:
        s = Server()
        t = threading.Thread(target=dropped, args=(s, word))
        t.start()
        assert "the server hangs" in s.waits_for("the server hangs", 1, seconds)
        assert "it hung" in s.waits_for("the server ended")
        t.join()
        s.waits_for("Listening on", 2)
        assert s.works()
        s.p.send_signal(signal.SIGTERM)
        assert s.ends() == 0


def being_stopped_or_idle_is_no_hang():
    s = Server()
    worker = s.worker()
    t = threading.Thread(target=s.ask, args=("!count 1000",))
    t.start()
    time.sleep(0.3)
    os.kill(worker, signal.SIGSTOP)
    time.sleep(8)
    os.kill(worker, signal.SIGCONT)
    t.join()
    time.sleep(7)
    assert s.worker() == worker and s.works()
    s.p.send_signal(signal.SIGTERM)
    assert s.ends() == 0


def nobody_is_left_behind():
    s = Server()
    worker = s.worker()
    s.p.kill()
    assert s.ends() == -9 and gone(worker)
    # Also when the keeper dies while it drains, and with a request open.
    s = Server()
    worker = s.worker()
    threading.Thread(target=dropped, args=(s, "!count 100000"), daemon=True).start()
    time.sleep(0.2)
    s.p.send_signal(signal.SIGTERM)
    time.sleep(0.3)
    assert is_alive(worker)
    s.p.kill()
    assert s.ends() == -9 and gone(worker)


def a_stop_drains():
    s = Server()
    worker, got = s.worker(), []
    t = threading.Thread(target=lambda: got.append(s.ask("!count 200")))
    t.start()
    time.sleep(0.3)
    s.p.send_signal(signal.SIGTERM)
    assert s.ends() == 0
    t.join()
    assert got[0][0] == 200 and got[0][1]["choices"][0]["text"].endswith(" 199")
    assert not is_alive(worker) and len([l for l in s.lines if "Listening" in l]) == 1
    # Told a second time, it doesn't wait for open requests.
    s = Server()
    worker = s.worker()
    threading.Thread(target=dropped, args=(s, "!count 100000"), daemon=True).start()
    time.sleep(0.2)
    s.p.send_signal(signal.SIGINT)
    time.sleep(0.5)
    s.p.send_signal(signal.SIGINT)
    s.ends(2)
    assert not is_alive(worker)


def ctrl_c_reaches_both():
    s = Server(start_new_session=True)
    worker = s.worker()
    os.killpg(s.p.pid, signal.SIGINT)
    assert s.ends() == 0 and not is_alive(worker)
    assert not [l for l in s.lines if "ended" in l]


def errors_at_the_start_are_final():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        p = subprocess.run([BIN, str(taken.getsockname()[1])], capture_output=True, text=True, timeout=10)
    assert p.returncode == 1 and "Starting it again" not in p.stderr, p


def without_a_keeper():
    s = Server("no-restart")
    assert dropped(s, "!trap") and s.ends() == 101


def a_given_socket_outlives_the_crash():
    with socket.socket() as given:
        given.bind(("127.0.0.1", 0))
        given.listen(64)
        port = given.getsockname()[1]

        # What systemd does. Only a shell knows its number in time.
        p = subprocess.Popen(["sh", "-c", f"LISTEN_PID=$$ LISTEN_FDS=1 exec {BIN} 1"], close_fds=False, stderr=subprocess.PIPE, text=True,
                             preexec_fn=lambda: os.dup2(given.fileno(), 3, inheritable=True))
        s = Server.__new__(Server)
        s.p, s.lines, s.came = p, [], threading.Condition()
        threading.Thread(target=s.read, daemon=True).start()
        s.port = port
        assert s.waits_for("Listening on").endswith(f":{port}")
        for n in range(3):
            assert s.works()
            os.kill(s.worker(), signal.SIGKILL)
            assert s.works()
        p.send_signal(signal.SIGTERM)
        assert s.ends() == 0


failed = 0
tests = [
    a_trap_costs_only_the_requests_of_that_moment, signals_are_named, clients_wait_while_it_starts_again, pauses_grow, a_hang_counts_as_a_crash,
    being_stopped_or_idle_is_no_hang, nobody_is_left_behind, a_stop_drains, ctrl_c_reaches_both, errors_at_the_start_are_final, without_a_keeper,
    a_given_socket_outlives_the_crash]


def run(test):
    global failed
    start = time.time()
    try:
        said = test()
        print(f"ok   {test.__name__} ({time.time() - start:.1f} s){': ' + said if said else ''}", flush=True)
    except BaseException as e:
        failed += 1
        print(f"FAIL {test.__name__}: {e!r}, line {traceback.extract_tb(e.__traceback__)[1].lineno}", flush=True)


# They are mostly waiting, so all at once.
threads = [threading.Thread(target=run, args=(t,)) for t in tests if not ONLY or t.__name__ in ONLY]
for t in threads: t.start()
for t in threads: t.join()
sys.exit(failed > 0)
