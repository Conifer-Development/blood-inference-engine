"""Turns the runs into medians, spreads and a Markdown table."""

import statistics

KERNEL = [("prefill_tps", "Prefill, tokens/s", 1, True), ("decode_tps", "Decode, tokens/s", 1, True)]
SERVER = [
    ("output_tps", "Generated tokens/s, all clients", 1, True),
    ("ttft_p50_ms", "Time to first token, median ms", 0, False),
    ("ttft_p95_ms", "Time to first token, p95 ms", 0, False),
    ("gap_p50_ms", "Time between tokens, median ms", 1, False),
    ("gap_p95_ms", "Time between tokens, p95 ms", 1, False),
    ("gap_p99_ms", "Time between tokens, p99 ms", 0, False),
    ("peak_mb", "Peak memory, MB", 0, False),
    ("private_mb", "Memory without the mapped file, MB", 0, False),
]


def percentile(values, p):
    """Linear interpolation between the closest ranks."""
    v = sorted(values)
    if not v:
        return None
    at = (len(v) - 1) * p / 100
    low = int(at)
    high = min(low + 1, len(v) - 1)
    return v[low] + (v[high] - v[low]) * (at - low)


def valid_runs(runs, engine, test):
    return [r for r in runs if r["engine"] == engine and r["test"] == test and r["valid"]]


def summary(runs, engine, test, metric):
    """Median and range over the valid runs. The p95 of time to first token has few samples in one run, so
    its middle value comes from all runs together."""
    good = valid_runs(runs, engine, test)
    values = [r[metric] for r in good]
    if not values:
        return None
    middle = statistics.median(values)
    if metric == "ttft_p95_ms":
        middle = percentile([t for r in good for t in r["ttft_ms"]], 95)
    return {"median": middle, "low": min(values), "high": max(values), "runs": len(values)}


def verdict(runs, subject, reference, test, metric, higher):
    """Compares the two engines round by round. A win or a loss needs at least four rounds that all agree."""
    a = {r["round"]: r[metric] for r in valid_runs(runs, subject, test)}
    b = {r["round"]: r[metric] for r in valid_runs(runs, reference, test)}
    rounds = sorted(a.keys() & b.keys())
    if len(rounds) < 4:
        return "too few runs"
    better = [a[k] > b[k] if higher else a[k] < b[k] for k in rounds]
    return "win" if all(better) else "loss" if not any(better) else "unclear"


def _cell(s, digits):
    if s is None:
        return "no valid run"
    return f"{s['median']:.{digits}f} ({s['low']:.{digits}f} to {s['high']:.{digits}f})"


def table(result):
    runs, engines = result["runs"], [e["name"] for e in result["engines"]]
    subject, reference = engines[0], engines[1] if len(engines) > 1 else None
    rows = []
    for test in result["tests"]:
        kernel = test == "kernel"
        load = "engine alone" if kernel else f"{test} client{'s' if test > 1 else ''}"
        for metric, title, digits, higher in KERNEL if kernel else SERVER:
            cells = [summary(runs, e, test, metric) for e in engines]
            row = [load, title, *(_cell(c, digits) for c in cells)]
            if reference:
                ratio = f"{cells[0]['median'] / cells[1]['median']:.2f}" if cells[0] and cells[1] and cells[1]["median"] else "-"
                row += [ratio, verdict(runs, subject, reference, test, metric, higher)]
            rows.append(row)
    head = ["Load", "Measure", *engines, *([f"{subject} / {reference}", f"For {subject}"] if reference else [])]
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def markdown(result):
    m, c, model = result["machine"], result["config"], result["model"]
    out = [f"# {model['name']}, {result['date']}", ""]
    out += [f"- Machine: {m['cpu']}, {m['cpus']} {'virtual ' if m['virtual'] else ''}CPUs, {m['memory_gb']} GB, Linux {m['kernel']}",
            f"- SIMD: {', '.join(m['simd']) or 'none of the usual ones'}",
            f"- Engine threads: {c['threads']}, on their own CPUs. The client {'has CPUs to itself' if c['client_apart'] else 'shares them'}.",
            f"- Context per request: {c['ctx']}. Temperature: {c['temperature']}. Slots: one per client."]
    for e in result["engines"]:
        out.append(f"- {e['name']}: {e['version']}, binary sha256 `{e['sha256'][:16]}`" + (f", extra arguments `{' '.join(e['args'])}`" if e["args"] else ""))
    out += [f"- {key}: {value}" for key, value in result["notes"].items()]
    if result.get("workload"):
        for clients, w in result["workload"].items():
            out.append(f"- {clients} client{'s' if clients != '1' else ''}: {w['requests']} requests, {w['prompt_tokens']} prompt tokens "
                       f"({w['shortest']} to {w['longest']} each), {w['output_tokens']} generated tokens")
    out += ["", table(result), ""]
    out += ["Each number is the median of the valid runs, with the lowest and the highest run. A win or a loss means "
            "that every round agreed, of at least four. The p95 of time to first token pools the requests of all valid runs.", ""]
    thrown = [r for r in result["runs"] if r["why_invalid"]]
    out.append(f"{len(result['runs'])} runs, {len(thrown)} thrown out for noise. Limits: {c['max_steal']} stolen ticks a second "
               f"and {c['max_other']} CPUs used by other processes.")
    kept = [r["noise"]["stolen_per_s"] for r in result["runs"] if r["valid"]]
    if kept:
        out.append(f"Stolen ticks a second in the runs we kept: median {statistics.median(kept):.1f}, highest {max(kept):.1f}.")
    if result.get("agreement"):
        out.append(f"Same prompt, temperature 0: the two answers are equal for the first {result['agreement']['median_chars']:.0f} characters "
                   f"(median), and {result['agreement']['identical']} of {result['agreement']['pairs']} are equal throughout.")
    if result.get("recount"):
        out += [f"Tokens counted again from the text, against what the server claimed: "
                + ", ".join(f"{k} {v:.3f}" for k, v in result["recount"].items()) + "."]
    if result["problems"]:
        out += ["", "## Problems", "", *(f"- {p}" for p in result["problems"])]
    return "\n".join(out) + "\n"
