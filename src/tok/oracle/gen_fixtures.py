"""Writes the expected-output fixtures from Hugging Face `tokenizers` and `transformers`.

    python3 -I gen_fixtures.py QWEN_DIR SMOLLM_DIR

Each directory holds tokenizer.json and tokenizer_config.json from the model's Hugging Face repository.
"""
import json
import os
import random
import sys
import warnings

warnings.filterwarnings("ignore")
from tokenizers import Tokenizer, normalizers
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))

CODE = [
    "fn main() {\n    println!(\"Hello, world!\");\n}\n",
    "def f(x: int) -> int:\n\treturn x ** 2  # square\n",
    "for (int i = 0; i < n; ++i) { a[i] += b[i] * c[i]; }",
    "SELECT id, name FROM users WHERE created_at >= '2024-01-01' ORDER BY id DESC LIMIT 10;",
    "const x = async () => { await fetch(`/api/${id}?q=1&r=2`); };",
    "<div class=\"box\" id='a'>\r\n  <p>text &amp; more</p>\r\n</div>\r\n",
    "{\"key\": [1, 2.5, -3e10, null, true], \"nested\": {\"a\": \"b\\n\"}}",
    "if (a != b && c || !d) return -1;",
    "#include <stdio.h>\n#define MAX(a,b) ((a)>(b)?(a):(b))\n\n\n\nint x;",
    "git commit -m \"fix: don't crash\" && git push --force-with-lease origin HEAD~3",
    "std::vector<std::pair<int,int>>::iterator it=v.begin();",
    "\\documentclass{article} \\begin{equation} \\frac{a}{b} \\end{equation}",
    "x = [i for i in range(10) if i % 2 == 0]\n\n\n# done\n",
    "0xDEADBEEF 0b1010 1_000_000 3.14159e-10 .5 5.",
    "https://example.com/path/to/page.html?query=1#fragment user@example.com",
    "camelCaseIdentifier snake_case_name SCREAMING_CASE kebab-case-name",
    "    indented four\n        indented eight\n\t\ttabs\n \t mixed",
    "/* comment */ // line\n--- a/file\n+++ b/file\n@@ -1,3 +1,4 @@",
]
WORLD = [
    "你好，世界！今天天气怎么样？", "我们一起学习人工智能和机器学习。", "日本語のテキストをトークン化する。カタカナ、ひらがな、漢字",
    "한국어 문장입니다. 안녕하세요!", "Привет, как дела? Всё хорошо.", "مرحبا بالعالم، كيف حالك؟", "שלום עולם", "नमस्ते दुनिया, आप कैसे हैं?",
    "สวัสดีชาวโลก", "Γειά σου Κόσμε", "Xin chào thế giới, tiếng Việt có dấu", "Zażółć gęślą jaźń", "İstanbul'da ığdır ŞÇÖ",
    "Straße Größe Übermut", "çà et là, déjà vu, œuvre", "¿Qué tal? ¡Muy bien!", "ქართული ენა", "Հայերեն", "አማርኛ", "ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ",
    "中文English混排123数字", "全角ＡＢＣ１２３　空格", "ﷺ ﷽", "ㄅㄆㄇ ㇰㇱ",
]
EMOJI = [
    "😀😃😄", "I ❤️ you", "👩‍👩‍👧‍👦 family", "👍🏽👍🏿", "🇫🇷🇯🇵🇺🇸", "🏳️‍🌈 flag", "1️⃣2️⃣", "text😀text 😀 text", "🤷‍♀️?!", "☃☂★☎", "🫠🫡🪿",
    "→ ← ↑ ↓ ⇒ ∀x∈ℝ ∃y: x²≥0", "½ ⅓ ² ³ ¹ ① Ⅷ ٣ ५ 一", "“smart” ‘quotes’ — dash – en … €£¥₹", "\u200bzero\u200dwidth\ufeffbom\u2060",
]
MARKS = [
    "e\u0301 cafe\u0301 vs café", "A\u030a \u212b \u00c5", "n\u0303o\u0302\u0301", "a\u0323\u0307 a\u0307\u0323", "q\u0307\u0323x", "\u0301alone",
    " \u0301space mark", "\u1112\u1161\u11ab\u1100\u1173\u11af 한글", "\uac00\u11a8", "\u0915\u093c \u0958", "Z\u0351\u036b\u0343\u036aa\u0302l\u0332g\u0321o\u0337",
    "\u2126 \u212a \u2000x\u2001y", "\uf900\ufa0e\U0002f800", "\u0f71\u0f72\u0f74 \u0f73", "\u0344 \u0308\u0301", "\u1e9b\u0323", "x" + "\u0301\u0323" * 20,
    "\u0928\u093c\u0941", "D\x00\u0301 e\x00\u0323", "가\u0301", "\u0041\u0300\u0301\u0328",
]
DIGITS = [
    "1234567890" * 6, "0" * 70, "1 22 333 4444 55555", "a1b2c3", "v1.2.3-rc4", "$1,234,567.89", " 42", "  42", "12  34", "3٣५੩", "２０２４年１２月", "x²y³", "7\n8",
    "phone: +1 (555) 010-9999", "\U00011de0\U00011de5x", "\u19da\u2460\u3007",
]
SPACES = [
    "", " ", "  ", "   ", "\n", "\n\n", "\r\n", "\r\n\r\n", "\t", "\t\t\tx", " \n", "\n ", " \n \n ", "a  b", "a   b", "a \n b", "a\n\n\nb", "a \t b", "a" + " " * 40 + "b",
    " " * 100, "\n" * 33, " \r\n \r\n x", "\u00a0\u00a0x", "\u3000\u3000中", "a\u2028b\u2029c", "x \u00a0 y", "\u0085 \u0085", "\x0b\x0cx", "end  ", "end\n\n  ", "\t\n\tx", "a\r\rb", "  \n\n  x",
    " .", "  .", " \n.", "\n.", "!\n\n x", "!\r\n\r\n!", "a.\n\nB", "?! \n",
]
CONTRACTIONS = [
    "I'm you're he's we'll they've I'd don't", "I'M YOU'RE HE'S WE'LL THEY'VE I'D DON'T", "'s 't 're 've 'm 'll 'd", "''s '''re", "'S'T'Re'vE", "it\u2019s", "'\u017ftop",
    "rock'n'roll 'tis 'twas", "l'homme d'accord", "x'dy'llz", "'", "''", "' s", "o'clock", "'r 'v 'l", "'l l", "1's 2'd", "she'd've",
]
CONTROL = [
    "<|im_start|>user\nhi<|im_end|>\n", "<|endoftext|>", "a<|endoftext|>b", "<|im_start|><|im_start|>", "<|im_start|", "<|im_start |>", "<<|im_end|>>", "<|IM_END|>",
    "<|im_end|>\n<|im_start|>assistant\n", "<|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>", "<tool_call>\n{\"name\": \"f\"}\n</tool_call>", "<tool_call", "</tool_call></tool_call>",
    "<repo_name>a<file_sep>b<filename>", "<reponame><gh_stars>", "<jupyter_code>x = 1<jupyter_output>1<empty_output>", " <|im_end|> ", "e<|im_end|>\u0301", "e\u0301<|im_end|>e\u0301",
    "<|vision_start|><|image_pad|><|vision_end|>", "[PAD151665]", "<s></s>[INST]", "\x00\x01\x02\x1b[31mred\x7f", "\u0080\u009f\u00ad", "\ufffd\ufffe\uffff", "\U0010ffff\U000e0001\ue000",
]
PROSE = [
    "Hello world", "Hello, world!", " leading space", "trailing space ", "The quick brown fox jumps over the lazy dog.", "UPPERCASE lowercase MiXeD", "Supercalifragilisticexpialidocious",
    "antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis", "a", "ab", "!!!", "...", "!@#$%^&*()_+-=[]{}|;:,.<>?/~`", "====================", "-" * 77, "_" * 13, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "What is the capital of France?", "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer", "Lorem ipsum dolor sit amet, consectetur adipiscing elit.", "ACGT" * 30, "*" * 5 + " bold " + "*" * 5,
    "| a | b |\n|---|---|\n| 1 | 2 |\n", "1. First\n2. Second\n   - nested\n", "(parens) [brackets] {braces}", "end.Start", "e.g. i.e. etc. U.S.A.",
]
CHATS = [
    [("user", "Hello")],
    [("system", "You are a pirate."), ("user", "Hi there")],
    [("system", ""), ("user", "")],
    [("user", "What's 2+2?"), ("assistant", "4."), ("user", "And 3+3?\n")],
    [("user", "  padded  \n\n"), ("assistant", "\n\nok")],
    [("user", "a"), ("system", "late system"), ("user", "你好 😀 e\u0301")],
    [("user", "weather?"), ("assistant", "checking"), ("tool", "{\"t\": 21}"), ("tool", "sunny"), ("user", "thanks")],
    [("tool", "first")],
    [("assistant", "I start")],
    [("user", "call <tool_call> now")],
]


def mixed(rng):
    pool = CODE + WORLD + EMOJI + MARKS + DIGITS + SPACES + CONTRACTIONS + CONTROL + PROSE
    out = ""
    for _ in range(rng.randint(2, 4)):
        s = rng.choice(pool)
        a = rng.randint(0, len(s))
        out += s[a:a + rng.randint(1, 24)]
    return out


def plain_tokenizer(path):
    """The same tokenizer with only the tokens GGUF marks as user-defined still matched in text."""
    j = json.load(open(path))
    j["added_tokens"] = [a for a in j["added_tokens"] if a["content"] in ("<tool_call>", "</tool_call>")]
    # `tokenizers` renumbers an added token that isn't in the model's vocabulary.
    j["model"]["vocab"].update({a["content"]: a["id"] for a in j["added_tokens"]})
    return Tokenizer.from_str(json.dumps(j))


def lines(rows):
    return "\n".join(json.dumps(r, separators=(",", ":")).replace("\x7f", "\\u007f") for r in rows)


def raw(name, doc, text):
    assert '"###' not in text
    return f"/// {doc}\npriv const {name}: str = r###\"{text}\"###\n"


def main(dirs):
    rng = random.Random(23)
    texts = CODE + WORLD + EMOJI + MARKS + DIGITS + SPACES + CONTRACTIONS + CONTROL + PROSE + [mixed(rng) for _ in range(60)]
    texts = list(dict.fromkeys(texts))
    out = "/// Expected output from Hugging Face `tokenizers`. Generated by `oracle/gen_fixtures.py`; don't edit by hand.\nnamespace bie.tok\n\n"
    parts = []
    for name, d in zip(["QWEN2", "SMOLLM"], dirs):
        full = Tokenizer.from_file(d + "/tokenizer.json")
        plain = plain_tokenizer(d + "/tokenizer.json")
        rows, splits = [], []
        for t in texts:
            a, b = full.encode(t, add_special_tokens=False).ids, plain.encode(t, add_special_tokens=False).ids
            rows.append({"text": t, "ids": a, "plain": [] if a == b else b})
            n = full.normalizer.normalize_str(t) if full.normalizer else t
            pieces = full.pre_tokenizer.pre_tokenize_str(n)
            cuts = [len(n[:e].encode()) for _, (_, e) in pieces]
            splits.append({"text": n, "cuts": cuts})
        parts.append(raw(name + "_IDS", "Ids with every added token matched, and without control tokens when that differs.", lines(rows)))
        parts.append(raw(name + "_CUTS", "Where each pre-tokenizer piece ends, in bytes.", lines(splits)))
        auto = AutoTokenizer.from_pretrained(d)
        chats = []
        for c in CHATS:
            msgs = [{"role": r, "content": x} for r, x in c]
            text = auto.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = auto.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
            assert ids == full.encode(text, add_special_tokens=False).ids, (name, c)
            chats.append({"messages": [{"role": r, "content": x} for r, x in c], "ids": ids})
        parts.append(raw(name + "_CHATS", "`apply_chat_template` with `add_generation_prompt`.", lines(chats)))
        print(name, len(rows), "texts", len(chats), "chats")
    nfc = normalizers.NFC()
    changed = [{"text": t, "nfc": nfc.normalize_str(t)} for t in texts if nfc.normalize_str(t) != t]
    parts.append(raw("NFC_CASES", "Texts that change under NFC.", lines(changed)))
    open(os.path.join(HERE, "..", "fixtures_tests.blood"), "w").write(out + "\n".join(parts))
    print(len(changed), "NFC cases")


if __name__ == "__main__":
    main(sys.argv[1:3])
