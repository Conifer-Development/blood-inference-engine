"""Chat prompts of varied length, the same on every machine.

Each prompt is a request for a long answer, most of them about a pasted document. Every document opens
with its own words, so no server gets to reuse the work of an earlier request beyond the chat template.
"""

import random

NAMES = "Amara Bao Chidi Dalia Emil Farah Goran Hana Imani Jonas Katya Luis Mei Nadia Omar Priya".split()
PLACES = ("the harbour office", "the north warehouse", "the clinic on Mill Street", "the ferry terminal",
          "the seed library", "the regional depot", "the observatory", "the night school")
THINGS = ("the backup generator", "the booking system", "the cold store", "the delivery schedule",
          "the payroll export", "the visitor counter", "the water pump", "the second loading bay",
          "the label printer", "the volunteer rota")
EVENTS = (
    "{a} reported that {t} at {p} failed twice before {h}, and {n} people had to wait outside.",
    "By {h} the queue had grown to {n}, so {a} asked {b} to open a second desk.",
    "The invoice for {t} came to {m} euros, which is {n} percent more than last year.",
    "{a} thinks the cause is heat; {b} disagrees and wants to measure it for {n} days first.",
    "Nobody had told {p} about the change, although {a} wrote to them on the {d}th.",
    "We agreed to replace {t} before the {d}th unless the supplier can lend us another one.",
    "According to {b}, {n} of the {m} records were entered by hand and never checked.",
    "It rained all week, the road to {p} was closed, and {t} arrived {n} hours late.",
    "{a} suggested moving {t} to {p}, where there is more room and somebody on duty at night.",
    "The log shows a gap between {h} and midnight: `{c}` returned {m} and then nothing.",
    "Costs so far: {m} euros for parts, {n} hours of work, and one very unhappy customer.",
    "{b} pointed out that the same thing happened in March and was never written down.",
)
TASKS = (
    "Write a long, detailed report about this for the board. Explain every problem and what to do about it.",
    "Rewrite this as a long short story with dialogue, told by one of the people in it.",
    "Go through these notes point by point and explain each one at length to a new colleague.",
    "Write a thorough plan for the next three months based on this, week by week.",
)
QUESTIONS = (
    "Write a long story about {a}, who keeps {t} running at {p}.",
    "Explain in detail, step by step, how to organise a move of {t} to {p} with {n} volunteers.",
    "Write a detailed essay on why places like {p} matter to a town, with many examples.",
    "Give {a} a complete beginner's course on looking after {t}. Cover every step in depth.",
)
COMMANDS = ("sync --all", "GET /v1/stock", "rota.load()", "SELECT count(*) FROM visits")


def _fill(rng, text):
    a, b = rng.sample(NAMES, 2)
    return text.format(a=a, b=b, p=rng.choice(PLACES), t=rng.choice(THINGS), n=rng.randint(3, 90),
                       m=rng.randint(100, 9000), d=rng.randint(4, 28), h=f"{rng.randint(6, 22)}:{rng.randint(10, 59)}",
                       c=rng.choice(COMMANDS))


def make(count, seed=1, shortest=12, longest=750):
    """`count` prompts of about `shortest` to `longest` words, evenly spread on a log scale.

    Every run of eight neighbours covers the whole range, so any part of the list is a fair sample.
    """
    rng = random.Random(seed)
    out = []
    bands = []
    for i in range(count):
        if not bands:
            bands = list(range(8))
            rng.shuffle(bands)
        words = shortest * (longest / shortest) ** ((bands.pop() + rng.random()) / 8)
        opening = f"{rng.choice(NAMES)}, case {rng.randint(1000, 9999)}-{i}"
        if words < 40:
            out.append(f"{opening}. {_fill(rng, rng.choice(QUESTIONS))}")
            continue
        lines, length = [], 0
        while length < words:
            line = _fill(rng, rng.choice(EVENTS))
            lines.append(line)
            length += len(line.split())
        paragraphs = [" ".join(lines[k:k + 5]) for k in range(0, len(lines), 5)]
        out.append("\n\n".join([opening, *paragraphs, rng.choice(TASKS)]))
    return out
