"""How to start each engine, and how to read its own kernel benchmark."""

import contextlib
import json
import os
import re
import shlex
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.request


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return json.load(r)


def _post(port, path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


class Engine:
    """`NAME=KIND:PATH ARGS`. The arguments go to the server only."""

    def __init__(self, spec):
        self.name, _, rest = spec.partition("=")
        kind, _, command = rest.partition(":")
        words = shlex.split(command)
        if kind not in ("bie", "llama") or not words or not self.name:
            raise ValueError(f"not NAME=bie:PATH or NAME=llama:BIN_DIR: {spec!r}")
        self.kind, self.path, self.args = kind, os.path.expanduser(words[0]), words[1:]

    @property
    def binary(self):
        return self.path if self.kind == "bie" else os.path.join(self.path, "llama-server")

    def server_command(self, model, port, slots, ctx, threads):
        if self.kind == "bie":
            # It runs one thread per CPU it may use, so the affinity mask sets the number.
            return [self.path, "serve", model, "--port", port, "--slots", slots, "--ctx", ctx, *self.args]
        # --ctx-size is shared by all slots. The prompt cache in RAM only helps prompts that come back,
        # and ours never do: without it llama.cpp needn't copy each finished sequence.
        return [self.binary, "-m", model, "--host", "127.0.0.1", "--port", port, "-t", threads, "-tb", threads,
                "-np", slots, "-c", slots * ctx, "--cont-batching", "--cache-ram", 0, "--fit", "off", "--no-ui", *self.args]

    def kernel_command(self, model, threads, prompt, generate, repeat):
        if self.kind == "bie":
            return [self.path, "bench", model, "--prompt", prompt, "-n", generate, "--repeat", repeat,
                    "--ctx", prompt + generate]
        return [os.path.join(self.path, "llama-bench"), "-m", model, "-p", prompt, "-n", generate, "-r", repeat,
                "-t", threads, "-o", "json"]

    def read_kernel(self, out):
        """Median prefill and decode tokens per second."""
        if self.kind == "bie":
            rates = [float(x) for x in re.findall(r": ([0-9.]+) tokens/s", out)]
            if len(rates) != 2:
                raise RuntimeError(f"unexpected output of bie bench: {out!r}")
            return tuple(rates)
        rows = json.loads(out)
        prefill, = (r for r in rows if r["n_prompt"])
        decode, = (r for r in rows if r["n_gen"])
        # bie prints medians, so take the median of llama-bench's samples too, not its mean.
        return statistics.median(prefill["samples_ts"]), statistics.median(decode["samples_ts"])

    def check_server(self, port, slots, ctx):
        """Fails unless the server really has the slots and context we asked for."""
        if self.kind == "llama":
            props = _get(port, "/props")
            got = props["total_slots"], props["default_generation_settings"]["n_ctx"]
            if got[0] != slots or got[1] < ctx:
                raise RuntimeError(f"{self.name} has {got[0]} slots of {got[1]}, not {slots} of {ctx}")

    def count_tokens(self, port, text):
        """Token count of `text` by llama.cpp's own tokenizer."""
        return len(_post(port, "/tokenize", {"content": text, "add_special": False})["tokens"])

    @contextlib.contextmanager
    def server(self, model, slots, ctx, cpus):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        command = [str(x) for x in self.server_command(model, port, slots, ctx, len(cpus))]
        with tempfile.TemporaryFile("w+") as log:
            p = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                 preexec_fn=lambda: os.sched_setaffinity(0, cpus))
            try:
                deadline = time.monotonic() + 120
                while True:
                    if p.poll() is not None or time.monotonic() > deadline:
                        log.seek(0)
                        raise RuntimeError(f"{self.name} did not start: {log.read()[-2000:]}")
                    try:
                        _get(port, "/health")
                        break
                    except OSError:
                        time.sleep(0.05)
                self.check_server(port, slots, ctx)
                yield p.pid, port
            finally:
                p.terminate()
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
