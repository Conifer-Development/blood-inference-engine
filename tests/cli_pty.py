"""The command line over a real model, through a pseudo-terminal and through pipes. Linux, Python 3.8+.

    blood build --release -o /tmp/bie
    python3 tests/cli_pty.py /tmp/bie ~/models/SmolLM2-135M-Instruct-Q8_0.gguf

Any small chat model does. Nothing here depends on what the model says, except that it says the same thing
twice, and that it writes more than a few words about the history of Rome.
"""
import json, os, pty, re, resource, select, signal, struct, subprocess, sys, tempfile, termios, time

BIN, MODEL = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
PROMPT = "> "
LONG = "Write a very long history of Rome."
# What must never reach a user: Blood's trap and failure reports, and names of enum cases.
UGLY = re.compile(r"backtrace|blood (trap|failure)|DType\.|IoKind|Errno|\bError\b|Finish\.")


class Terminal:
    """`bie` on a terminal of its own. With `out`, its standard output goes to that file instead."""

    def __init__(self, *args, out=None, **env):
        self.seen = ""
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            if out:
                os.dup2(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 1)
            full = {k: v for k, v in os.environ.items() if k != "NO_COLOR"}
            os.execve(BIN, [BIN, *args], {**full, "TERM": "xterm", **env})

    def read(self, seconds):
        """More output, or None once the program has closed the terminal."""
        if not select.select([self.fd], [], [], max(seconds, 0))[0]:
            return ""
        try:
            data = os.read(self.fd, 65536)
        except OSError:
            return None
        self.seen += data.decode("utf-8", "replace")
        return data.decode("utf-8", "replace") if data else None

    def until(self, done, what, seconds=60):
        """Reads until `done(new output)`, and answers the new output."""
        start, end = len(self.seen), time.time() + seconds
        while not done(self.seen[start:]):
            more = self.read(end - time.time())
            assert more is not None, f"the program ended before {what}: {self.seen!r}"
            assert time.time() < end, f"no {what} in {seconds} s: {self.seen!r}"
        return self.seen[start:]

    def ready(self, seconds=60):
        """Waits for the prompt. Answers what came before it, without colours or the echoed question."""
        new = plain(self.until(lambda s: plain(s).endswith("\n" + PROMPT) or plain(s) == PROMPT, "prompt", seconds))
        return new[: -len(PROMPT)].strip()

    def type(self, text):
        os.write(self.fd, text.encode())

    def ask(self, text):
        self.type(text + "\n")
        got = self.ready()
        assert got.startswith(text), got
        return got[len(text):].strip()

    def exit(self, seconds=10):
        """The exit status, once the program has ended on its own."""
        end = time.time() + seconds
        while self.read(end - time.time()) is not None:
            assert time.time() < end, f"still running: {self.seen!r}"
        while True:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                os.close(self.fd)
                assert not UGLY.search(self.seen), self.seen
                return os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else status >> 8
            assert time.time() < end, "closed the terminal but still running"
            time.sleep(0.01)


def plain(s):
    return re.sub(r"\x1b\[[0-9;]*m", "", s).replace("\r", "")


def run(*args, input=b"", code=0, **kw):
    """Runs `bie` on pipes. Answers standard output and standard error, which must hold no escape sequence."""
    p = subprocess.run([BIN, *args], input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, **kw)
    out, err = p.stdout.decode(), p.stderr.decode()
    assert p.returncode == code, (args, p.returncode, out, err)
    assert "\x1b" not in out + err and not UGLY.search(out + err), (out, err)
    return out, err


def check(title):
    def wrap(f):
        start = time.time()
        f()
        print(f"ok  {title} ({time.time() - start:.1f} s)", flush=True)
    return wrap


@check("a conversation keeps its history, reuses the cache and streams")
def _():
    t = Terminal("chat", MODEL, "--stats", "-n", "40", "--system", "You are brief.")
    t.ready()
    assert "\x1b[1m> " in t.seen, "no colour on a terminal"
    mode = termios.tcgetattr(t.fd)
    t.type(LONG + "\n")
    pieces = []
    while not plain("".join(pieces)).endswith("\n" + PROMPT):
        pieces.append(t.until(lambda s: s, "more text"))
    assert len(pieces) > 5, f"the answer came in {len(pieces)} pieces"
    whole = plain("".join(pieces))
    assert "cut off by -n 40" in whole and "from the cache" not in whole, whole
    again = t.ask("Go on.")
    reused, prompt = int(re.search(r"\((\d+) from the cache\)", again)[1]), int(re.search(r"(\d+) prompt tokens", again)[1])
    # All of the first question and nearly all of its answer.
    assert reused > 50 and reused > prompt / 2, again
    first = t.ask("/clear")
    assert first == "Starting over.", first
    fresh = t.ask(LONG)
    assert int(re.search(r"(\d+) prompt tokens", fresh)[1]) < prompt - 30, "the history outlived /clear"
    assert termios.tcgetattr(t.fd) == mode, "the terminal's settings changed"
    t.type("\x04")
    assert t.exit() == 0


@check("Ctrl-C stops the answer, then leaves")
def _():
    t = Terminal("chat", MODEL)
    t.ready()
    t.type(LONG + "\n")
    t.until(lambda s: len(plain(s)) > len(LONG) + 60, "answer")
    t.type("\x03")
    t.ready(seconds=5)
    # The stopped answer is part of the conversation, which goes on.
    t.type("Say hi.\n")
    t.until(lambda s: len(plain(s)) > 20, "second answer")
    t.type("\x03")
    t.ready(seconds=5)
    t.type("half a line\x03")
    assert t.exit(5) == 0


@check("Ctrl-C works before the first token")
def _():
    t = Terminal("chat", MODEL, "--stats", "--batch", "8", "--threads", "1", "--ctx", "8000")
    t.ready()
    # A terminal line holds 4095 bytes, so the message goes on over several.
    for i in range(6):
        t.type("word and " * 200 + "\\\n")
        t.until(lambda s: plain(s).endswith("\n. "), "continuation prompt")
    t.type("end\n")
    time.sleep(0.2)
    t.type("\x03")
    assert "stopped before the first token" in t.ready(seconds=5)
    t.type("/exit\n")
    assert t.exit() == 0


@check("a conversation outlives its context")
def _():
    t = Terminal("chat", MODEL, "--ctx", "128", "-n", "24")
    t.ready()
    replies = [t.ask(f"Name a city, number {i}.") for i in range(8)]
    assert any("no longer count" in r for r in replies), replies
    assert "too long" in t.ask("word " * 300)
    assert "too long" not in t.ask("Name a city.")
    t.type("\x04")
    assert t.exit() == 0


@check("colour only where it is wanted")
def _():
    for env in ({"NO_COLOR": "1"}, {"TERM": "dumb"}):
        t = Terminal("chat", MODEL, "-n", "4", **env)
        t.ready()
        t.ask("Hi")
        t.type("/exit\n")
        assert t.exit() == 0 and "\x1b" not in t.seen, t.seen
    with tempfile.TemporaryDirectory() as d:
        t = Terminal("chat", MODEL, "-n", "4", out=d + "/out")
        t.ready()
        t.ask("Hi")
        t.type("\x04")
        assert t.exit() == 0 and "\x1b[1m> " in t.seen
        text = open(d + "/out").read()
        assert text.strip() and "\x1b" not in text and ">" not in text, text


@check("the text comes from words, a pipe or a file")
def _():
    text = "Name one colour."
    want, err = run("generate", MODEL, text, "-n", "12")
    assert want.strip() and "generated" in err
    with tempfile.NamedTemporaryFile("w") as f:
        f.write(text + "\n")
        f.flush()
        assert run("generate", MODEL, "--file", f.name, "-n", "12")[0] == want
    assert run("generate", MODEL, "-n", "12", input=text.encode() + b"\n")[0] == want
    assert run("generate", MODEL, "-n", "12", "--threads", "1", text)[0] == want
    t = Terminal("generate", MODEL)
    assert t.exit() == 2 and "needs a text" in t.seen
    stop = want.split()[1]
    assert run("generate", MODEL, text, "-n", "12", "--stop", stop)[0].rstrip("\n") == want.split(stop)[0]
    assert run("generate", MODEL, text, "-n", "12", "--system", "Answer in French, in capitals.")[0] != want


@check("chat reads a message from each line of a pipe")
def _():
    out, err = run("chat", MODEL, "-n", "8", "--stats", input=b"Hi\n\nAnd you?")
    assert out.count("\n") >= 2 and err.count("generated") == 2 and "> " not in err, (out, err)
    p = subprocess.Popen([BIN, "chat", MODEL], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p.stdin.write((LONG + "\n").encode())
    p.stdin.flush()
    assert p.stdout.read(1)
    p.send_signal(signal.SIGINT)
    p.stdout.read()
    assert p.wait(10) == 130


@check("bench --json is one JSON object")
def _():
    out, err = run("bench", MODEL, "--json", "--prompt", "32", "-n", "8", "--repeat", "3", "--threads", "1")
    r = json.loads(out)
    assert err == "" and out.count("\n") == 1 and r["threads"] == 1
    for part, tokens in ("prompt", 32), ("generate", 8):
        assert r[part]["tokens"] == tokens and len(r[part]["runs"]) == 3
        assert 0 < r[part]["min"] <= r[part]["median"] <= r[part]["max"]


def fake(arch):
    """A GGUF file with nothing but the name of an architecture."""
    s = lambda b: struct.pack("<Q", len(b)) + b
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + s(b"general.architecture") + struct.pack("<I", 8) + s(arch)


@check("errors are one plain sentence")
def _():
    with tempfile.TemporaryDirectory() as d:
        def file(name, data):
            with open(f"{d}/{name}", "wb") as f:
                f.write(data)
            return f"{d}/{name}"

        with open(MODEL, "rb") as f:
            head = f.read(1 << 20)
        denied = file("denied", fake(b"llama"))
        os.chmod(denied, 0)
        cases = [
            (d + "/none", "there is no file"), (d, "is a directory"), (file("empty", b""), "is empty"),
            (file("text", b"<!DOCTYPE html>"), "is not a GGUF file"), (file("cut", head), "can't use"),
            (file("arch", fake(b"gemma9")), "architecture gemma9 is not supported"), ("/dev/null", "not a regular file"),
        ]
        try:
            open(denied, "rb").close()
            print("--  unreadable files: not checked, this user can read everything")
        except PermissionError:
            cases.append((denied, "Permission denied"))
        for path, words in cases:
            out, err = run("chat", path, code=1)
            assert out == "" and err.startswith("bie: ") and err.count("\n") == 1 and words in err, err
    err = run("serve", MODEL, "--slots", "4000", "--ctx", "8192", code=1)[1]
    assert "too little memory" in err and "--slots" in err, err
    # Less address space than the cache takes, and then less than the file.
    ctx = ["generate", MODEL, "Hi", "-n", "2", "--ctx", "8000"]
    low = os.path.getsize(MODEL) + (300 << 20)
    for limit, words in (low, "too little memory"), (os.path.getsize(MODEL) // 2, "Cannot allocate memory"):
        err = run(*ctx, code=1, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit)))[1]
        assert words in err, err
    with open("/dev/full", "wb") as full:
        p = subprocess.run([BIN, "generate", MODEL, "Hi"], stdout=full, stderr=subprocess.PIPE, timeout=60)
    assert p.returncode == 1 and p.stderr.count(b"\n") == 1 and b"No space left" in p.stderr, p.stderr
    assert "did you mean --system?" in run("chat", MODEL, "--sytem", "x", code=2)[1]


@check("inspect fits a screen, and --all lists everything")
def _():
    short, every = run("inspect", MODEL)[0], run("inspect", MODEL, "--all")[0]
    assert short.count("\n") < 30 and "Q8_0" in short + every and "total" in short, short
    assert every.startswith(short) and "token_embd.weight" in every and "tokenizer.ggml.tokens = [" in every


@check("--lookup changes the speed, not the answer")
def _():
    ask = ["generate", MODEL, "Repeat this list twice with one change each: apple, pear, plum, fig, date, lime, kiwi, apple, pear, plum, fig, grape", "-n", "60"]
    plain_out, looked = run(*ask)[0], run(*ask, "--lookup")
    assert looked[0] == plain_out and "from the cache" not in looked[1], looked
    out, err = run("chat", MODEL, "--lookup", "--stats", "-n", "40", input=b"Say a b c d a b c d a b\nAgain\n")
    assert err.count("generated") == 2 and "from the cache" in err, err


print("all ok")
