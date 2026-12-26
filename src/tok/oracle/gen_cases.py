"""Writes a large corpus with the ids Hugging Face gives it, for one GGUF file.

    python3 -I gen_cases.py MODEL.gguf HF_DIR OUT.jsonl [SEED]

HF_DIR holds the tokenizer files of the model's Hugging Face repository. Chats use the GGUF file's own
template. `families_tests.blood` checks the output when BIE_TOK_CASES names the directory it is in.
"""
import datetime
import importlib.util
import json
import os
import random
import struct
import sys
import warnings

warnings.filterwarnings("ignore")
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers.utils import chat_template_utils

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gen_fixtures", os.path.join(HERE, "gen_fixtures.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
USER_DEFINED = 4
DAY = datetime.datetime(2026, 12, 5)


class FixedDay(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return DAY


chat_template_utils.datetime = FixedDay

CHATS = [
    [("user", "hi")],
    [("system", "Be brief."), ("user", "  hi \n")],
    [("user", "a"), ("assistant", "b"), ("user", "c")],
    [("system", " \u3000S\x1f"), ("user", "a"), ("assistant", " b "), ("user", "\u00a0c\u2003")],
    [("user", ""), ("assistant", "x"), ("user", "\n")],
    [("user", "1+1?"), ("assistant", "<think>\nadd\n</think>\n\n2"), ("user", "2+2?"), ("assistant", "<think>\nmore\n\n</think>\n\n\n4"), ("user", "ok")],
    [("user", "1+1?"), ("assistant", "<think>\nadd\n</think>\n\n2")],
    [("user", "q"), ("assistant", "no tags</think>rest</think>\nend")],
    [("user", "q"), ("assistant", "plain")],
    [("user", "q"), ("assistant", "<think>look</think>calling"), ("tool", "42"), ("tool", "{\"a\": \"\\n\"}"), ("assistant", "it is 42"), ("user", "thanks")],
    [("user", "q"), ("assistant", "c1"), ("user", "<tool_response>\nx\n</tool_response>"), ("assistant", "<think>t</think>c2")],
    [("user", "q"), ("assistant", "c1"), ("user", "see <tool_response>x</tool_response> there"), ("assistant", "<think>t</think>c2")],
    [("user", "q"), ("assistant", "c"), ("tool", "tab\t quote\" back\\slash \x08\x0c\x1f\x7f é😀")],
    [("system", "Talk like a pirate. /no_think"), ("user", "hi"), ("assistant", "\n\narr"), ("user", "more")],
    [("system", "/think"), ("user", "hi")],
    [("system", "/system_override Just this. /think"), ("user", "hi")],
    [("system", "one"), ("user", "你好"), ("assistant", "你好！"), ("user", "e\u0301 ﷽ 👩‍👩‍👧")],
    [("system", ""), ("user", "x")],
    [("user", "a"), ("user", "b")],
    [("assistant", "a"), ("user", "b")],
    [("user", "a"), ("system", "late"), ("user", "b")],
    [("system", "only")],
]


def metadata(path):
    """The metadata of a GGUF file, strings as bytes."""
    b, at = open(path, "rb").read(32 << 20), [8]
    kinds = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def num(f):
        v = struct.unpack_from("<" + f, b, at[0])[0]
        at[0] += struct.calcsize(f)
        return v

    def value(kind):
        if kind == 8:
            n = num("Q")
            at[0] += n
            return b[at[0] - n:at[0]]
        if kind == 9:
            kind, n = num("I"), num("Q")
            return [value(kind) for _ in range(n)]
        return num(kinds[kind])

    num("Q")
    return {value(8).decode(): value(num("I")) for _ in range(num("Q"))}


class Pair:
    """The Hugging Face tokenizer as it is, and with only the user-defined tokens of the GGUF file matched."""

    def __init__(self, gguf, d):
        self.meta = metadata(gguf)
        self.auto = AutoTokenizer.from_pretrained(d)
        # For a SentencePiece model `transformers` applies one rule for the leading space, which some older
        # tokenizer.json files don't. For the others it can replace the file's own split rule with a wrong one.
        spm = self.meta["tokenizer.ggml.model"] == b"llama"
        self.full = self.auto.backend_tokenizer if spm else Tokenizer.from_file(d + "/tokenizer.json")
        types = self.meta["tokenizer.ggml.token_type"]
        j = json.loads(self.full.to_str())
        j["added_tokens"] = [a for a in j["added_tokens"] if types[a["id"]] == USER_DEFINED]
        j["model"]["vocab"].update({a["content"]: a["id"] for a in j["added_tokens"]})
        j["post_processor"] = None
        self.plain = Tokenizer.from_str(json.dumps(j))

    def ids(self, text):
        return [t.encode(text, add_special_tokens=False).ids for t in (self.full, self.plain)]

    def differs(self, messages, dated):
        """Whether `bie.tok` departs from the template on purpose: it refuses a message the template would drop
        without a word, and prints no date when it doesn't know one."""
        t, roles = self.meta["tokenizer.chat_template"].decode(), [r for r, _ in messages]
        if "reasoning_mode" in t:
            return not dated or "system" in roles[1:]
        return "<|user|>" in t and "tool" in roles

    def chat(self, messages, thinking, dated):
        """Ids of a chat, or None if the template refuses it."""
        t = self.meta["tokenizer.chat_template"].decode()
        more = {} if dated else {"date_string": "26 Jul 2024"}
        try:
            text = self.auto.apply_chat_template([{"role": r, "content": c} for r, c in messages], chat_template=t, tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=thinking, **more)
        except Exception:
            return None
        return self.full.encode(text, add_special_tokens=False).ids


def corpus(rng, vocab):
    texts = base.CODE + base.WORLD + base.EMOJI + base.MARKS + base.DIGITS + base.SPACES + base.CONTRACTIONS + base.CONTROL + base.PROSE
    texts = list(texts)
    scalars = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    # Every scalar up to plane 3 at least once, in order and in random company.
    texts += ["".join(map(chr, scalars[i:i + 256])) for i in range(0, 0x32000, 256)]
    pool = ["\n", " ", "  ", "'s", "'T", "1", "23", "a", "Z", "\r\n", "\t", ".", "<", "|>", "é", "\u0301", "中", "▁", "\ufffd", "\x00"]
    words = [w for w in vocab if 0 < len(w) < 12]
    for i in range(6000):
        kind, n = i % 6, rng.randint(1, 14)
        if kind == 0:
            texts.append("".join(rng.choice(pool) for _ in range(n)))
        elif kind == 1:
            texts.append("".join(chr(rng.choice(scalars[:0x32000])) + rng.choice(pool) for _ in range(n)))
        elif kind == 2:
            texts.append("".join(rng.choice(words) for _ in range(n)))
        elif kind == 3:
            texts.append(rng.choice(words)[:3] * rng.randint(2, 40))
        elif kind == 4:
            texts.append(bytes(rng.choices(range(256), k=3 * n)).decode("utf-8", "replace"))
        else:
            texts.append(base.mixed(rng))
    for name in ["gen_fixtures.py", "gen_tables.py", "gen_cases.py", "../bpe.blood", "../chat.blood"]:
        texts.append(open(os.path.join(HERE, name), encoding="utf-8").read())
    texts.append(" ".join(base.WORLD) * 40)
    texts.append("".join(rng.choice("abcdefghij") for _ in range(20000)))
    return texts


def main(gguf, d, out, seed=1):
    pair, rng = Pair(gguf, d), random.Random(int(seed))
    vocab = [t.decode("utf-8", "replace").replace("▁", " ").replace("Ġ", " ") for t in pair.meta["tokenizer.ggml.tokens"][300:]]
    texts = corpus(rng, vocab)
    chats = 0
    with open(out, "w", encoding="utf-8") as f:
        for t in texts:
            a, b = pair.ids(t)
            f.write(json.dumps({"text": t, "ids": a, "plain": [] if a == b else b}) + "\n")
        for c in CHATS if "tokenizer.chat_template" in pair.meta else []:
            for thinking in (True, False):
                for dated in (True, False):
                    if pair.differs(c, dated):
                        continue
                    ids = pair.chat(c, thinking, dated)
                    chats += ids is not None
                    f.write(json.dumps({"messages": [{"role": r, "content": x} for r, x in c], "thinking": thinking, "dated": dated, "ids": ids or []}) + "\n")
    print(os.path.basename(out), len(texts), "texts,", sum(map(len, texts)), "characters,", chats, "chats rendered")


if __name__ == "__main__":
    main(*sys.argv[1:])
