"""python3 -m unittest discover -s bench"""

import contextlib
import io
import json
import math
import socket
import threading
import time
import types
import unittest

import bench
import hear
import live
import load
import machine
import prompts
import report
import turns
from engines import Engine

MODEL_ARGS = ["m.gguf", "--engine", "bie=bie:/x/bie --batch 256", "--engine", "llama.cpp=llama:/x/bin -b 512"]


def chunk(text):
    data = text.encode()
    return b"%x\r\n%s\r\n" % (len(data), data)


def event(content=None, finish=None, usage=None):
    delta = {} if content is None else {"content": content}
    choices = [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return "data: " + json.dumps({"choices": choices, "usage": usage}) + "\n\n"


HEAD = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"


def usage(prompt, completion):
    return {"prompt_tokens": prompt, "completion_tokens": completion}


class FakeServer:
    """Answers each request on its own thread with pieces of text, `gap` seconds apart."""

    def __init__(self, gap, first):
        self.gap, self.first = gap, first
        self.open = self.most_open = self.served = 0
        self.lock = threading.Lock()
        self.listener = socket.create_server(("127.0.0.1", 0), backlog=64)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                s, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self.answer, args=(s,), daemon=True).start()

    def answer(self, s):
        data = b""
        while b"\r\n\r\n" not in data:
            data += s.recv(65536)
        head, _, body = data.partition(b"\r\n\r\n")
        length = int(next(line for line in head.lower().split(b"\r\n") if line.startswith(b"content-length")).split(b":")[1])
        while len(body) < length:
            body += s.recv(65536)
        count = json.loads(body)["max_tokens"]
        with self.lock:
            self.open += 1
            self.served += 1
            self.most_open = max(self.most_open, self.open)
        s.sendall(HEAD + chunk(event("")))
        time.sleep(self.first)
        for i in range(count):
            if i:
                time.sleep(self.gap)
            s.sendall(chunk(event("ab")))
        with self.lock:
            self.open -= 1
        s.sendall(chunk(event(finish="length")) + chunk(event(usage=usage(7, count))) + chunk("data: [DONE]\n\n"))
        # The end is [DONE], not the end of the stream, so wait for the client to close first.
        s.recv(1)
        s.close()


class TurnsTest(unittest.TestCase):
    # Two turns, the first with a short gap, and a click that is none.
    SPEECH = [[1.0, 1.8], [2.0, 3.0], [5.0, 6.0], [8.0, 8.04]]

    def test_ends_in_time(self):
        c, ends = turns.score(self.SPEECH, 10, [[0.8, 3.5], [4.8, 6.6]])
        self.assertEqual([c[k] for k in ["turns", "cut", "missed", "empty", "pauses", "no end"]], [2, 0, 0, 0, 2, 0])
        self.assertEqual(ends, [(3.0, 0), (6.0, 1)])

    def test_each_kind_of_mistake(self):
        self.assertEqual(turns.score(self.SPEECH, 10, [[0.8, 1.9], [1.9, 3.5], [4.8, 6.6]])[0]["cut"], 1)
        self.assertEqual(turns.score(self.SPEECH, 10, [[0.8, 3.5]])[0]["missed"], 1)
        self.assertEqual(turns.score(self.SPEECH, 10, [[0.8, 6.6]])[0]["no end"], 1)
        self.assertEqual(turns.score(self.SPEECH, 10, [[0.8, None]])[0]["no end"], 2)
        self.assertEqual(turns.score(self.SPEECH, 10, [[0.8, 3.5], [4.8, 6.6], [7, 9]])[0]["empty"], 1)

    def test_a_fixed_level(self):
        loud, quiet = b"\x00\x10" * 12000, b"\x04\x00" * 24000  # half a second at -18 dB, one at -78
        self.assertEqual(turns.by_level(quiet + loud + quiet, -46, 500, 300), [[0.66, 2.0]])
        self.assertEqual(turns.by_level(quiet + loud, -46, 500, 300), [[0.66, None]])

    def test_word_errors(self):
        self.assertEqual(turns.errors("a b c d".split(), "a x c".split()), 2)
        self.assertEqual(turns.errors([], ["a"]), 1)
        self.assertEqual(turns.plain("It's nine-thirty, OK?"), ["it's", "nine", "thirty", "ok"])


class ReplyTest(unittest.TestCase):
    wire = (HEAD + chunk(event("")) + chunk(event("héé")) + chunk(event("b") + event("c")) + chunk(event(finish="length"))
            + chunk(event(usage=usage(5, 3))) + chunk("data: [DONE]\n\n"))

    def test_any_split_of_the_bytes_reads_the_same(self):
        for size in (1, 2, 7, 50, len(self.wire)):
            r = load.Reply()
            for i in range(0, len(self.wire), size):
                r.feed(i, self.wire[i:i + size])
            self.assertEqual((r.text, r.finish, r.done, r.error, r.usage), ("héébc", "length", True, None, usage(5, 3)), size)
            self.assertEqual(len(r.times), 3, "the empty opening piece is not a token")

    def test_a_piece_counts_from_its_last_byte(self):
        whole = HEAD + chunk(event("a"))
        r = load.Reply()
        r.feed(1.0, whole[:-6])
        self.assertEqual(r.times, [])
        r.feed(2.0, whole[-6:])
        self.assertEqual(r.times, [2.0])

    def test_errors_are_not_answers(self):
        r = load.Reply()
        r.feed(0, b"HTTP/1.1 429 Too Many\r\nContent-Length: 4\r\n\r\nbusy")
        self.assertIn("429", r.error)
        r = load.Reply()
        r.feed(0, HEAD + chunk(event("a")) + chunk('data: {"error": {"message": "boom"}}\n\n'))
        self.assertIn("boom", r.error)

    def test_a_stream_that_breaks_off_is_not_done(self):
        r = load.Reply()
        r.feed(0, HEAD + chunk(event("a")))
        self.assertFalse(r.done)


class LoadTest(unittest.TestCase):
    def test_measures_known_delays_and_keeps_the_clients_busy(self):
        fake = FakeServer(gap=0.02, first=0.05)
        results = load.run(fake.port, [{"max_tokens": n} for n in (5, 9, 5, 9, 5, 9, 5)], 3)
        fake.listener.close()
        self.assertEqual((fake.served, fake.most_open), (7, 3))
        self.assertEqual([len(r.reply.times) for r in results], [5, 9, 5, 9, 5, 9, 5])
        for r in results:
            self.assertGreaterEqual(r.ttft, 0.05)
            self.assertLess(r.ttft, 0.15)
            self.assertGreaterEqual(sum(r.gaps), 0.02 * len(r.gaps) * 0.95)


class NumbersTest(unittest.TestCase):
    """The checks on what a server claims."""

    def setUp(self):
        self.b = bench.Bench.__new__(bench.Bench)
        self.b.a = types.SimpleNamespace(output_tokens=10)
        self.b.lengths, self.b.sizes = [10, 10], {}
        self.b.result = {"problems": [], "workload": {}}

    def result(self, index, claimed, pieces, prompt=20, end="data: [DONE]\n\n"):
        body = HEAD + b"".join(chunk(event("x")) for _ in range(pieces))
        body += chunk(event(finish="length")) + chunk(event(usage=usage(prompt, claimed))) + (chunk(end) if end else b"")
        return load.Result(index, 0.0, [(1.0, body[:-1]), (2.0, body[-1:])])

    def numbers(self, name, *results):
        with contextlib.redirect_stdout(io.StringIO()):
            self.b.numbers(Engine(f"{name}=bie:/x"), len(results), list(results))

    def problems(self, *results):
        self.numbers("e", *results)
        return self.b.result["problems"]

    def test_an_honest_run(self):
        self.assertEqual(self.problems(self.result(0, 10, 10), self.result(1, 10, 10)), [])

    def test_claiming_more_than_was_sent(self):
        self.assertIn("claims 20 tokens but sent 12", self.problems(self.result(0, 10, 6), self.result(1, 10, 6))[0])

    def test_less_work_than_asked(self):
        self.assertIn("did less work", self.problems(self.result(0, 10, 10), self.result(1, 5, 5))[0])

    def test_engines_that_see_different_prompts(self):
        self.problems(self.result(0, 10, 10, prompt=20))
        self.numbers("f", self.result(0, 10, 10, prompt=21))
        self.assertTrue(any("21 tokens in prompt 0, not 20" in p for p in self.b.result["problems"]))

    def test_a_broken_stream_fails(self):
        with self.assertRaisesRegex(RuntimeError, "broke off"):
            self.problems(self.result(0, 10, 10, end=None), self.result(1, 10, 10))


class NoiseTest(unittest.TestCase):
    def test_a_noisy_run_is_marked_and_repeated(self):
        b = bench.Bench.__new__(bench.Bench)
        b.a = bench.parse_args([*MODEL_ARGS, "--retries", "3"])
        b.result = {"runs": []}
        b.save = lambda: None
        steal = iter([50.0, 0.0, 0.0])
        other = iter([0.0, 2.0, 0.0])
        b.kernel = lambda e: {"prefill_tps": 1.0, "decode_tps": 1.0, "noise": {"stolen_per_s": next(steal), "other_cpus": next(other)}}
        sleep, bench.time.sleep = bench.time.sleep, lambda s: None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                b.measure(b.a.engine[0], "kernel", 0)
        finally:
            bench.time.sleep = sleep
        self.assertEqual([r["valid"] for r in b.result["runs"]], [False, False, True])
        self.assertIn("stolen", b.result["runs"][0]["why_invalid"][0])
        self.assertIn("others", b.result["runs"][1]["why_invalid"][0])

    def test_rounds_go_on_until_enough_are_valid(self):
        b = bench.Bench.__new__(bench.Bench)
        b.a = bench.parse_args([*MODEL_ARGS, "--rounds", "2", "--retries", "0"])
        b.result = {"runs": [], "tests": ["kernel", 4]}
        # Test 4 is spoilt for llama.cpp in rounds 0 and 1. Nothing else is.
        order = []

        def measure(engine, test, number):
            order.append((number, test, engine.name))
            valid = not (test == 4 and engine.name == "llama.cpp" and number < 2)
            b.result["runs"].append({"engine": engine.name, "test": test, "round": number, "valid": valid})
            return valid

        b.measure = measure
        b.rounds()
        self.assertEqual((b.valid_rounds("kernel"), b.valid_rounds(4)), (2, 2))
        self.assertEqual({n for n, test, _ in order if test == "kernel"}, {0, 1}, "a finished test runs no more")
        self.assertEqual({n for n, test, _ in order if test == 4}, {0, 1, 2, 3})
        self.assertEqual([e for n, test, e in order if (n, test) == (0, "kernel")], ["bie", "llama.cpp"])
        self.assertEqual([e for n, test, e in order if (n, test) == (1, "kernel")], ["llama.cpp", "bie"])
        self.assertEqual([e for n, test, e in order if (n, test) == (1, 4)], ["llama.cpp"], "no use running the other half")
        before = len(order)
        b.rounds()
        self.assertEqual(len(order), before, "nothing left to do")

    def test_watch_sees_work_that_is_not_ours(self):
        w = machine.Watch()
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            pass
        self.assertGreater(w.stop(ours=0.0)["other_cpus"], 0.5)


class ReportTest(unittest.TestCase):
    def runs(self, pairs):
        return [{"engine": e, "test": "kernel", "round": n, "valid": v is not None, "decode_tps": v or 1e9}
                for n, (a, b) in enumerate(pairs) for e, v in (("a", a), ("b", b))]

    def verdict(self, pairs, higher=True):
        return report.verdict(self.runs(pairs), "a", "b", "kernel", "decode_tps", higher)

    def test_a_verdict_needs_every_round(self):
        self.assertEqual(self.verdict([(2, 1)] * 4), "win")
        self.assertEqual(self.verdict([(2, 1)] * 4, higher=False), "loss")
        self.assertEqual(self.verdict([(2, 1)] * 4 + [(1, 2)]), "unclear")
        self.assertEqual(self.verdict([(2, 1)] * 3), "too few runs")

    def test_invalid_runs_count_for_nothing(self):
        pairs = [(2, 1)] * 3 + [(None, 1)]
        self.assertEqual(self.verdict(pairs), "too few runs")
        self.assertEqual(report.summary(self.runs(pairs), "a", "kernel", "decode_tps"), {"median": 2, "low": 2, "high": 2, "runs": 3})

    def test_percentile(self):
        self.assertEqual(report.percentile([4, 1, 3, 2], 50), 2.5)
        self.assertTrue(math.isclose(report.percentile(range(101), 95), 95))
        self.assertEqual(report.percentile([7], 95), 7)
        self.assertIsNone(report.percentile([], 50))


class SetupTest(unittest.TestCase):
    def test_both_get_the_same_context_and_threads(self):
        bie, llama = bench.parse_args(MODEL_ARGS).engine
        a = bie.server_command("m", 1, 16, 2048, 7)
        b = llama.server_command("m", 1, 16, 2048, 7)
        self.assertEqual(a[a.index("--ctx") + 1], 2048)
        self.assertEqual(b[b.index("-c") + 1], 16 * 2048)
        self.assertEqual(b[b.index("-t") + 1], 7)
        self.assertEqual((a[-2:], b[-2:]), (["--batch", "256"], ["-b", "512"]))

    def test_reads_both_kernel_benchmarks(self):
        bie, llama = bench.parse_args(MODEL_ARGS).engine
        out = "7 threads\nprompt of 512: 900.5 tokens/s (1.0 to 2.0, 3 runs)\n64 tokens for 1 at once: 50.1 tokens/s (1.0 to 2.0, 3 runs)\n"
        self.assertEqual(bie.read_kernel(out), (900.5, 50.1))
        with self.assertRaises(RuntimeError):
            bie.read_kernel("nothing")
        rows = [{"n_prompt": 512, "n_gen": 0, "samples_ts": [1, 9, 2]}, {"n_prompt": 0, "n_gen": 64, "samples_ts": [5, 4, 30]}]
        self.assertEqual(llama.read_kernel(json.dumps(rows)), (2, 5))

    def test_prompts_repeat_exactly_differ_early_and_cover_the_range(self):
        p = prompts.make(64)
        self.assertEqual(p, prompts.make(64))
        self.assertNotEqual(p, prompts.make(64, seed=2))
        self.assertEqual(len({x[:25] for x in p}), 64, "a shared opening would let a prefix cache skip work")
        words = [len(x.split()) for x in p[:8]]
        self.assertLess(min(words), 40)
        self.assertGreater(max(words), 400)

    def test_answers_differ_in_length_and_keep_their_mean(self):
        lengths = bench.answer_lengths(10, 64)
        self.assertEqual(sum(lengths), 640)
        self.assertEqual((min(lengths), max(lengths)), (32, 96))


class HearTest(unittest.TestCase):
    def test_words_compare_alike_however_they_are_written(self):
        self.assertEqual(hear.words("Mr. Smith’s 21 well-known dogs -- 'all' 300!"),
                         "mister smith's twenty one well known dogs all three hundred".split())

    def test_errors_count_changed_added_and_lost_words(self):
        said = "the cat sat on the mat".split()
        self.assertEqual(hear.errors(said, said), 0)
        self.assertEqual(hear.errors("the bat sat on mat now".split(), said), 3)
        self.assertEqual(hear.errors([], said), 6)


class Live(unittest.TestCase):
    def test_a_word_is_shown_and_settled_when_it_first_has_its_final_form(self):
        t = live.Turn({"words": ["so", "eight", "euros"], "ends": [100, 500, 900]}, start=10.0)
        t.text, t.done = "So eight euros.", 11.5
        t.shown = [(10.3, ["so"]), (10.7, ["so", "ate"]), (10.9, ["so", "eight"]), (11.2, ["so", "eight", "euros"])]
        t.settled = [(10.9, ["so"]), (11.4, ["so", "eight"])]
        shown, settled = live.delays(t)
        self.assertEqual([round(x) for x in shown], [200, 400, 300])
        # The last word only comes with the whole text.
        self.assertEqual([round(x) for x in settled], [800, 900, 600])

    def test_words_that_only_one_pass_heard_do_not_count(self):
        t = live.Turn({"words": ["a", "b", "c"], "ends": [0, 100, 200]}, start=0.0)
        t.text, t.done = "a c", 1.0
        self.assertEqual([len(x) for x in live.delays(t)], [2, 2])

    def test_frames_have_their_length(self):
        for n, head in [(125, 6), (126, 8), (70_000, 14)]:
            self.assertEqual(len(live.frame("x" * n)), n + head)


if __name__ == "__main__":
    unittest.main()
