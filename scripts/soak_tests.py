"""Check the soak driver's comparisons and journal without a server."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import soak


def stream(*events):
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)


class Replies(unittest.TestCase):
    def test_chat_compares_choices_in_index_order(self):
        body = {"n": 2, "stream": True}
        usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}

        def choice(i, text, why=None):
            return dict(index=i, delta={"content": text}, finish_reason=why)

        data = stream({"choices": [choice(1, "☀")]}, {"choices": [choice(0, "hi ", "stop")]},
                      {"choices": [choice(1, "!", "length")]}, {"choices": [], "usage": usage})
        done = data + b"data: [DONE]\n\n"
        got = soak.answer("chat", body, done)
        self.assertEqual(json.loads(got), [["hi ", "☀!"], ["stop", "length"], usage])
        self.assertNotEqual(got, soak.answer("chat", body, done.replace(b"hi ", b"hi")))
        with self.assertRaises(ValueError):
            soak.answer("chat", body, data)
        with self.assertRaises(ValueError):
            soak.answer("chat", body, done.replace(b'"length"', b'null'))

    def test_transcript_needs_matching_end(self):
        a = {"type": "transcript.text.delta", "delta": "a"}
        b = {"type": "transcript.text.done", "text": "a"}
        self.assertEqual(json.loads(soak.answer("listen", {"form": "stream"}, stream(a, b))), b)
        for data in (stream(a), stream(b), stream(a, a, b)):
            with self.assertRaises(ValueError):
                soak.answer("listen", {"form": "stream"}, data)

    def test_sound_keeps_every_byte(self):
        sound = soak.wav(24000, b"\x00\x01")
        self.assertEqual(soak.answer("speech", {"response_format": "wav"}, sound), sound)
        with self.assertRaises(ValueError):
            soak.answer("speech", {"response_format": "wav"}, sound[:44])


class Schedule(unittest.TestCase):
    def test_seed_and_replay(self):
        args = soak.options(["./bie", "--chat", "example.gguf", "--seed", "7", "--clients", "3"])
        cases = list(soak.cases(args, {}))
        self.assertEqual(cases, list(soak.cases(args, {})))
        work = list(itertools.islice(soak.waves(args, len(cases)), 20))
        self.assertEqual(work, list(itertools.islice(soak.waves(args, len(cases)), 20)))
        for wave in work:
            self.assertTrue(any(not j["cancel"] for j in wave["jobs"]))
        first = [job for wave in work for job in wave["jobs"]][:len(cases)]
        self.assertEqual(sorted(j["index"] for j in first if not j["cancel"]), list(range(len(cases))))
        with tempfile.TemporaryDirectory() as tmp:
            args.replay = Path(tmp)
            (args.replay / "waves.jsonl").write_text("".join(json.dumps(w) + "\n" for w in work))
            self.assertEqual(list(soak.waves(args, len(cases))), work)

    def test_all_output_formats_on_real_recordings(self):
        args = soak.options(["./bie", "--asr", "phonon", "--audio", "speech.wav"])
        work = list(soak.cases(args, {"speech.wav": b"", "tiny": b""}))
        self.assertEqual({x["form"] for _, x in work if x["audio"] == "speech.wav"},
                         {"json", "verbose_json", "stream", "text", "vtt", "srt"})
        self.assertTrue(any(x["audio"] == "tiny" for _, x in work))


if __name__ == "__main__":
    unittest.main()
