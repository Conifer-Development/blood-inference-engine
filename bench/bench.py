#!/usr/bin/env python3
"""Compares LLM servers on the same model file, threads, context and prompts. See README.md."""

import argparse
import datetime
import json
import os
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import load
import machine
import prompts
import report
from engines import Engine

WARM_TOKENS = 8


def answer_lengths(count, middle):
    """Tokens to ask of each request: 0.5 to 1.5 times `middle`, which is also the mean of every five. With
    one length for all, clients would finish together and no answer would ever run beside a new prompt."""
    return [round(middle * (0.5 + 0.25 * (2 * i % 5))) for i in range(count)]


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--engine", action="append", required=True, metavar="NAME=KIND:PATH ARGS", type=Engine,
                   help="bie:BINARY or llama:BIN_DIR. The first is compared with the second. Repeat it")
    p.add_argument("--threads", type=int, help="engine threads, each on a CPU of its own (all CPUs but one)")
    p.add_argument("--rounds", type=int, default=5,
                   help="valid rounds wanted of each test. On a noisy machine up to three times as many are tried")
    p.add_argument("--resume", action="store_true", help="add to the runs in OUT.json")
    p.add_argument("--clients", default="1,4,16,32", help="numbers of clients, or an empty string")
    p.add_argument("--requests", default="1:6,4:12,16:32,32:48", help="requests for each number of clients")
    p.add_argument("--no-kernel", action="store_true", help="skip `bie bench` and `llama-bench`")
    p.add_argument("--prompt", type=int, default=512, help="prompt tokens of the engine's own benchmark")
    p.add_argument("--output-tokens", type=int, default=64, help="mean length of an answer")
    p.add_argument("--ctx", type=int, default=2048, help="positions per request")
    p.add_argument("--seed", type=int, default=1, help="another set of prompts, if this one gets short answers")
    p.add_argument("--temperature", type=float, default=0.0, help="above 0 also sets top_k 40 and top_p 0.95")
    p.add_argument("--max-steal", type=float, default=5.0, help="stolen ticks a second that spoil a run")
    p.add_argument("--max-other", type=float, default=0.3, help="CPUs used by other processes that spoil a run")
    p.add_argument("--retries", type=int, default=2, help="new tries for a spoilt run")
    p.add_argument("--note", action="append", default=[], metavar="KEY=TEXT", help="goes into the report")
    p.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "bie-bench"), help="writes OUT.json and OUT.md (%(default)s)")
    a = p.parse_args(argv)
    a.levels = [int(x) for x in a.clients.split(",") if x]
    a.counts = {int(k): int(v) for k, v in (x.split(":") for x in a.requests.split(","))}
    for level in a.levels:
        a.counts.setdefault(level, 2 * level)
        if a.counts[level] < level:
            p.error(f"{level} clients need at least {level} requests")
    if len({e.name for e in a.engine}) < len(a.engine):
        p.error("engine names must differ")
    return a


def version(engine):
    flag = "--version" if engine.kind == "llama" else None
    if not flag:
        return "bie"
    r = subprocess.run([engine.binary, flag], capture_output=True, text=True)
    return "; ".join((r.stdout + r.stderr).strip().splitlines()[:2])


class Bench:
    def __init__(self, args):
        self.a = args
        cpus = sorted(os.sched_getaffinity(0))
        threads = args.threads or max(len(cpus) - 1, 1)
        if threads > len(cpus):
            sys.exit(f"only {len(cpus)} CPUs for {threads} threads")
        self.cpus = set(cpus[:threads])
        apart = set(cpus[threads:])
        os.sched_setaffinity(0, apart or set(cpus))
        self.prompts = prompts.make(max((args.counts[n] for n in args.levels), default=0), args.seed)
        self.lengths = answer_lengths(len(self.prompts), args.output_tokens)
        self.sizes = {}  # prompt -> its token count, as the first engine saw it
        self.texts = {}  # (engine, test, round) -> [text]
        self.result = {
            "date": datetime.date.today().isoformat(),
            "machine": machine.describe(),
            "model": {"name": os.path.basename(args.model), "bytes": os.path.getsize(args.model), "sha256": machine.sha256(args.model)},
            "engines": [{"name": e.name, "kind": e.kind, "args": e.args, "version": version(e), "sha256": machine.sha256(e.binary)}
                        for e in args.engine],
            "notes": dict(n.split("=", 1) for n in args.note),
            "config": {"threads": threads, "client_apart": bool(apart), "ctx": args.ctx, "output_tokens": args.output_tokens,
                       "temperature": args.temperature, "seed": args.seed, "max_steal": args.max_steal, "max_other": args.max_other,
                       "rounds": args.rounds, "kernel_prompt": args.prompt},
            "tests": ([] if args.no_kernel else ["kernel"]) + args.levels,
            "workload": {}, "runs": [], "problems": [],
        }
        if args.resume:
            self.resume()

    def body(self, i, prompt, tokens):
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": self.a.temperature,
                "stream": True, "stream_options": {"include_usage": True}}
        if self.a.temperature > 0:
            body |= {"top_k": 40, "top_p": 0.95, "seed": i}
        return body

    def problem(self, text):
        if text not in self.result["problems"]:
            self.result["problems"].append(text)
            print("PROBLEM:", text, flush=True)

    def kernel(self, engine):
        a = self.a
        command = [str(x) for x in engine.kernel_command(a.model, len(self.cpus), a.prompt, a.output_tokens, 3)]
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        watch = machine.Watch()
        r = subprocess.run(command, capture_output=True, text=True, preexec_fn=lambda: os.sched_setaffinity(0, self.cpus))
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        noise = watch.stop(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime)
        if r.returncode:
            raise RuntimeError(f"{' '.join(command)} failed: {r.stderr[-1000:]}")
        prefill, decode = engine.read_kernel(r.stdout)
        return {"prefill_tps": prefill, "decode_tps": decode, "noise": noise}

    def serve(self, engine, clients, key):
        a = self.a
        count = a.counts[clients]
        bodies = [self.body(i, p, self.lengths[i]) for i, p in enumerate(self.prompts[:count])]
        warm = [self.body(i, p, WARM_TOKENS) for i, p in enumerate(prompts.make(max(clients, 4), seed=2, longest=100))]
        with engine.server(a.model, clients, a.ctx, self.cpus) as (pid, port):
            load.run(port, warm, clients)
            used = machine.process_cpu(pid) + sum(os.times()[:2])
            watch = machine.Watch()
            results = load.run(port, bodies, clients)
            server_and_client = machine.process_cpu(pid) + sum(os.times()[:2]) - used
            noise = watch.stop(server_and_client)
            memory = machine.memory_mb(pid)
        self.texts[key] = [r.reply.text for r in results]
        return self.numbers(engine, clients, results) | memory | {"noise": noise, "cpu_s": server_and_client}

    def numbers(self, engine, clients, results):
        want = sum(self.lengths[r.index] for r in results)
        where = f"{engine.name}, {clients} clients"
        for r in results:
            if r.reply.error or not r.reply.done or not r.reply.times:
                raise RuntimeError(f"{where}: request {r.index} failed: {r.reply.error or 'the stream broke off'}")
        claimed = [r.reply.usage["completion_tokens"] for r in results]
        pieces = sum(len(r.reply.times) for r in results)
        if sum(claimed) < 0.95 * want:
            # bie can't be told to ignore an end token, so neither engine is.
            self.problem(f"{where}: {sum(claimed)} tokens instead of {want}, so it did less work")
        if not 0.9 * sum(claimed) <= pieces <= sum(claimed):
            self.problem(f"{where}: claims {sum(claimed)} tokens but sent {pieces} pieces of text")
        for r in results:
            size = r.reply.usage["prompt_tokens"]
            if self.sizes.setdefault(r.index, size) != size:
                self.problem(f"{where}: counts {size} tokens in prompt {r.index}, not {self.sizes[r.index]}")
        used = [self.sizes[r.index] for r in results]
        self.result["workload"][str(clients)] = {"requests": len(used), "prompt_tokens": sum(used), "shortest": min(used), "longest": max(used),
                                                       "output_tokens": want}
        seconds = max(r.end for r in results) - min(r.start for r in results)
        ttft = [1000 * r.ttft for r in results]
        gaps = [1000 * g for r in results for g in r.gaps]
        prompt = sum(r.reply.usage["prompt_tokens"] for r in results)
        cached = sum((r.reply.usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for r in results)
        return {
            "seconds": seconds, "output_tokens": sum(claimed), "prompt_tokens": prompt, "cached_tokens": cached,
            "output_tps": sum(claimed) / seconds, "total_tps": (prompt + sum(claimed)) / seconds,
            "ttft_ms": [round(t, 2) for t in ttft],
            "ttft_p50_ms": report.percentile(ttft, 50), "ttft_p95_ms": report.percentile(ttft, 95),
            "gap_p50_ms": report.percentile(gaps, 50), "gap_p95_ms": report.percentile(gaps, 95),
            "gap_p99_ms": report.percentile(gaps, 99), "gap_max_ms": max(gaps),
        }

    def measure(self, engine, test, number):
        """Runs one test until the machine was quiet enough. Every try is recorded."""
        for attempt in range(self.a.retries + 1):
            if attempt:
                # Noise from the host comes in bursts, so give this one time to pass.
                time.sleep(min(4 * 2**attempt, 30))
            r = self.kernel(engine) if test == "kernel" else self.serve(engine, test, (engine.name, test, number))
            noise = r["noise"]
            why = [f"{noise[k]:.2f} {what}" for k, limit, what in (
                ("stolen_per_s", self.a.max_steal, "stolen ticks/s"), ("other_cpus", self.a.max_other, "CPUs used by others"))
                if noise[k] > limit]
            self.result["runs"].append({"engine": engine.name, "test": test, "round": number, "try": attempt, "valid": not why, "why_invalid": why} | r)
            self.save()
            brief = f"{r['prefill_tps']:.0f} prefill, {r['decode_tps']:.1f} decode" if test == "kernel" else (
                f"{r['output_tps']:.1f} tokens/s, first {r['ttft_p50_ms']:.0f} ms, gap {r['gap_p50_ms']:.1f} ms, {r['peak_mb']:.0f} MB")
            print(f"round {number} {test!s:>6} {engine.name:<12} {brief}{'  INVALID: ' + ', '.join(why) if why else ''}", flush=True)
            if not why:
                return True
        return False

    def valid_rounds(self, test):
        """Rounds in which every engine has a valid run."""
        each = [{r["round"] for r in report.valid_runs(self.result["runs"], e.name, test)} for e in self.a.engine]
        return len(set.intersection(*each))

    def rounds(self):
        """Repeats each test until it has enough valid rounds. Only noise decides that, never who is ahead."""
        first = 1 + max((r["round"] for r in self.result["runs"]), default=-1)
        for number in range(first, first + 3 * self.a.rounds):
            left = [t for t in self.result["tests"] if self.valid_rounds(t) < self.a.rounds]
            if not left:
                return
            for test in left:
                for engine in self.a.engine if number % 2 == 0 else self.a.engine[::-1]:
                    if not self.measure(engine, test, number):
                        break  # Without this one the round can't count, so don't run the others.

    def resume(self):
        with open(self.a.out + ".json") as f:
            old = json.load(f)
        # `rounds` may differ: that is how to ask for more.
        for key, new in (("model", self.result["model"]), ("engines", self.result["engines"]),
                         ("config", self.result["config"] | {"rounds": old["config"]["rounds"]})):
            if old[key] != new:
                sys.exit(f"{self.a.out}.json was measured with another {key}")
        self.result["runs"], self.result["problems"] = old["runs"], old["problems"]
        self.result["workload"] = old["workload"]

    def check_texts(self):
        """Counts the tokens again from the text alone, and compares the engines' answers."""
        names = [e.name for e in self.a.engine]
        judge = next((e for e in self.a.engine if e.kind == "llama"), None)
        if judge and self.texts:
            counts = {}
            with judge.server(self.a.model, 1, self.a.ctx, self.cpus) as (_, port):
                for text in {t for texts in self.texts.values() for t in texts}:
                    counts[text] = judge.count_tokens(port, text)
            self.result["recount"] = {}
            for name in names:
                recounted = sum(counts[t] for key, texts in self.texts.items() if key[0] == name for t in texts)
                claimed = sum(r["output_tokens"] for key in self.texts if key[0] == name
                              for r in self.result["runs"][::-1] if (r["engine"], r["test"], r["round"]) == key and r["try"] == self.last_try(key))
                self.result["recount"][name] = share = recounted / claimed
                if not 0.95 <= share <= 1.05:
                    self.problem(f"{name}: the text has {share:.2f} times the tokens the server claimed")
        if self.a.temperature == 0 and len(names) > 1:
            pairs = [(a, b) for (name, test, number), texts in self.texts.items() if name == names[0]
                     for a, b in zip(texts, self.texts.get((names[1], test, number), []))]
            if pairs:
                same = [len(os.path.commonprefix(p)) for p in pairs]
                self.result["agreement"] = {"pairs": len(pairs), "median_chars": statistics.median(same),
                                            "identical": sum(a == b for a, b in pairs)}

    def last_try(self, key):
        return max(r["try"] for r in self.result["runs"] if (r["engine"], r["test"], r["round"]) == key)

    def save(self):
        with open(self.a.out + ".json", "w") as f:
            json.dump(self.result, f, indent=1)
        with open(self.a.out + ".md", "w") as f:
            f.write(report.markdown(self.result))

    def run(self):
        # So that the first engine doesn't pay for reading the file from disk.
        with open(self.a.model, "rb") as f:
            while f.read(1 << 24):
                pass
        self.rounds()
        self.check_texts()
        self.save()
        print(f"\n{report.markdown(self.result)}\nWrote {self.a.out}.json and {self.a.out}.md")
        return 1 if self.result["problems"] else 0


if __name__ == "__main__":
    # An exception, unlike a plain SIGTERM, stops the server that is running.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    sys.exit(Bench(parse_args(sys.argv[1:])).run())
