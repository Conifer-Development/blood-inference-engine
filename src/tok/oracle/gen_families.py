"""Writes ../families_fixtures_tests.blood, and a check of many whole templates.

    python3 -I gen_families.py HF_ROOT GGUF_DIR TEMPLATE_DIR CASES_DIR

HF_ROOT holds one directory of tokenizer files per entry of MODELS and GGUF_DIR the matching GGUF files.
TEMPLATE_DIR holds chat templates as OWNER__NAME.jinja. CASES_DIR gets `templates.jsonl`, too large to commit.
Expected results are stored as 32-bit FNV-1a hashes to keep the fixture small.
"""
import glob
import importlib.util
import json
import os
import random
import sys

from tokenizers import Tokenizer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gen_cases", os.path.join(HERE, "gen_cases.py"))
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)
base = cases.base

MODELS = [
    ("LLAMA3", "llama3", "Llama-3.2-1B-Instruct-Q8_0.gguf"),
    ("SMOLLM3", "smollm3", "SmolLM3-Q8_0.gguf"),
    ("QWEN3", "qwen3", "Qwen3-0.6B-Q8_0.gguf"),
    ("TINYLLAMA", "tinyllama", "tinyllama-1.1b-chat-v1.0.Q8_0.gguf"),
    ("LLAMA2", "llama2", "llama-2-7b-chat.Q8_0.gguf"),
    ("MISTRAL1", "mistral2", "mistral-7b-instruct-v0.2.Q8_0.gguf"),
    ("MISTRAL3", "mistral3", "Mistral-7B-Instruct-v0.3-Q8_0.gguf"),
]
# The families whose excerpts `families_tests.blood` has, and a published template of each.
TEMPLATES = [
    ("QWEN3", "Qwen__Qwen3-0.6B"), ("QWEN3_GGUF", None), ("QWEN3_THINKING", "Qwen__Qwen3-4B-Thinking-2507"),
    ("SMOLLM3", "HuggingFaceTB__SmolLM3-3B"), ("LLAMA3", "unsloth__llama-3-8b-Instruct"), ("LLAMA31", "unsloth__Meta-Llama-3.1-8B-Instruct"),
    ("LLAMA32", "unsloth__Llama-3.2-1B-Instruct"), ("MISTRAL_OLD", "OLD"), ("MISTRAL_V01", "mistralai__Mistral-7B-Instruct-v0.1"),
    ("MISTRAL_V03", "mistralai__Mistral-7B-Instruct-v0.3"), ("MISTRAL_NEMO", "unsloth__Mistral-Nemo-Instruct-2407"),
    ("ZEPHYR", "TinyLlama__TinyLlama-1.1B-Chat-v1.0"),
]


def fnv(data):
    h = 0x811C9DC5
    for b in data:
        h = (h ^ b) * 0x01000193 & 0xFFFFFFFF
    return f"{h:08x}"


def hash_ids(*lists):
    return fnv(b"".join(b"".join(i.to_bytes(4, "little") for i in ids) + b"\xff" * 4 for ids in lists))


def render(template, messages, thinking, dated):
    """The text of a chat, None if the template refuses it, or "?" where `bie.tok` departs from it on purpose."""
    roles = [r for r, _ in messages]
    if "reasoning_mode" in template and (not dated or "system" in roles[1:]) or "<|user|>" in template and "tool" in roles:
        return "?"
    if "[INST]" in template:
        turns = roles[roles[0] == "system":]
        # Some print nothing for a system message on its own, and the latest joins messages of one role.
        if not turns or "ns_agg" in template and turns != (["user", "assistant"] * len(turns))[:len(turns)]:
            return "?"
    more = {} if dated else {"date_string": "26 Jul 2024"}
    try:
        return cases.chat_template_utils.render_jinja_template(
            [[{"role": r, "content": c} for r, c in messages]], chat_template=template, add_generation_prompt=True,
            enable_thinking=thinking, bos_token="<s>", eos_token="</s>", **more)[0][0]
    except Exception:
        return None


def results(template):
    return [render(template, c, think, dated) for c in cases.CHATS for think in (True, False) for dated in (True, False)]


def wrap(items, width=112):
    lines, row = [], ""
    for i in items:
        if len(row) + len(i) + 1 > width:
            lines.append(row)
            row = ""
        row += (" " if row else "") + i
    return "\n".join(lines + [row])


def small_vocabulary(hf_dir, texts):
    """A few hundred pieces of a real SentencePiece vocabulary, its scores, and what Hugging Face makes of `texts`."""
    j = json.load(open(hf_dir + "/tokenizer.json"))
    vocab, merges = j["model"]["vocab"], [m if isinstance(m, list) else m.split(" ") for m in j["model"]["merges"]]
    full = Tokenizer.from_str(json.dumps(j))
    keep = set()
    parts = {a + b: (a, b) for a, b in reversed(merges)}

    def add(piece):
        if piece in vocab and piece not in keep:
            keep.add(piece)
            for p in parts.get(piece, ()):
                add(p)

    for t in texts:
        for p in full.encode(t, add_special_tokens=False).tokens:
            if not p.startswith("<0x"):
                add(p)
    for n in (2, 3, 4, 8):
        add("▁" * n)
    pieces = sorted(keep, key=vocab.get)
    names = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + pieces
    ids = {p: i for i, p in enumerate(names)}
    left = [m for m in merges if m[0] in ids and m[1] in ids and m[0] + m[1] in ids]
    j["model"].update(vocab=ids, merges=left)
    j["added_tokens"] = [a for a in j["added_tokens"] if a["id"] < 3]
    small = Tokenizer.from_str(json.dumps(j))
    rows = [{"text": t, "ids": small.encode(t, add_special_tokens=False).ids} for t in texts]
    # Runs of spaces come last, as in the real scores.
    rank = sorted(pieces, key=lambda p: (set(p) == {"▁"}, vocab[p]))
    return pieces, {p: i for i, p in enumerate(rank)}, rows


def main(hf_root, gguf_dir, template_dir, cases_dir):
    # The texts of `fixtures_tests.blood`, in its order.
    rng = random.Random(23)
    texts = base.CODE + base.WORLD + base.EMOJI + base.MARKS + base.DIGITS + base.SPACES + base.CONTRACTIONS + base.CONTROL + base.PROSE
    texts = list(dict.fromkeys(texts + [base.mixed(rng) for _ in range(60)]))
    parts = []
    str_const = lambda name, doc, text: f"/// {doc}\npriv const {name}: str = r###\"{text}\"###\n"
    for name, d, gguf in MODELS:
        pair = cases.Pair(f"{gguf_dir}/{gguf}", f"{hf_root}/{d}")
        parts.append(str_const(name + "_HASHES", "For each text, its ids with every added token matched, then without control tokens.",
                               wrap(hash_ids(*pair.ids(t)) for t in texts)))
        if name == "QWEN3":
            own = pair.meta["tokenizer.chat_template"].decode()
        if name == "MISTRAL1":
            old = pair.meta["tokenizer.chat_template"].decode()
        if name == "LLAMA3":
            cuts = [[len(t[:e].encode()) for _, (_, e) in pair.full.pre_tokenizer.pre_tokenize_str(t)] for t in texts]
            parts.append(str_const("LLAMA3_CUTS", "For each text, where the pieces of the pre-tokenizer end, in bytes.", wrap(hash_ids(c) for c in cuts)))
    chats = [[{"role": r, "content": c} for r, c in chat] for chat in cases.CHATS]
    parts.append(str_const("CHATS", "Chats that hit every branch of the templates.", base.lines(chats)))
    for name, file in TEMPLATES:
        t = own if file is None else old if file == "OLD" else open(f"{template_dir}/{file}.jinja").read()
        rows = ["-" if r is None else r if r == "?" else fnv(r.encode()) for r in results(t)]
        parts.append(str_const(name + "_CHATS", f"Each chat as text: thinking with a date, thinking, a date, neither. `-` is an error.", wrap(rows)))
    some = base.CODE[:3] + base.WORLD[:1] + base.WORLD[4:5] + base.SPACES[:17] + base.CONTROL[17:19] + base.PROSE[:4] + ["▁a▁ b", "a a a", "aaaaaaaaaaa", "the then thee", "😀x", "\x00é"]
    pieces, rank, rows = small_vocabulary(f"{hf_root}/mistral2", some)
    parts.append(str_const("SPM_PIECES", "Pieces of the Mistral v0.2 vocabulary that the texts below need, as JSON.", "[" + wrap(json.dumps(p) + "," for p in pieces)[:-1] + "]"))
    parts.append(str_const("SPM_RANKS", "The place of each piece in order of score, highest first.", wrap(str(rank[p]) for p in pieces)))
    parts.append(str_const("SPM_IDS", "What Hugging Face gives with that vocabulary after 3 special and 256 byte tokens.", base.lines(rows)))
    out = "/// Expected output from Hugging Face. Generated by `oracle/gen_families.py`; don't edit by hand.\nnamespace bie.tok\n\n" + "\n".join(parts)
    open(os.path.join(HERE, "..", "families_fixtures_tests.blood"), "w", encoding="utf-8").write(out)
    with open(cases_dir + "/templates.jsonl", "w", encoding="utf-8") as f:
        for path in sorted(glob.glob(template_dir + "/*.jinja")):
            t = open(path, encoding="utf-8").read()
            f.write(json.dumps({"name": os.path.basename(path)[:-6], "template": t, "texts": [r if r is not None else "-" for r in results(t)]}) + "\n")
    print(len(out), "bytes of fixtures")


if __name__ == "__main__":
    main(*sys.argv[1:])
