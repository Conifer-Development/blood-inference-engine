# Contributing

## Set up

On Ubuntu, `scripts/setup.sh` installs Clang, Blood 0.0.23, the packages and three test models (1.2 GB, in
`~/models`). It needs `curl` and `sudo`. `scripts/setup.sh --small` gets only the 139 MB model. Then put Blood on
your `PATH`:

```bash
export PATH="$HOME/.blood/bin:$PATH"
```

Blood is a new language. `blood guide` is a short tour, and `blood show --docs NAME` explains a function or type.
Read [ARCHITECTURE.md](ARCHITECTURE.md) before you change code: it has the modules and the rules between them.

## Rules

- No C, no FFI and no ML libraries. Other engines may check our results, but we don't link them or copy from them.
- Never commit model files.
- Only state numbers you measured, with the command, the model and the machine. [benchmarks.md](benchmarks.md) has
  the method.
- A model file and a request body are untrusted. Bad input must give an error, never a crash.
- Each SIMD kernel has a plain scalar version, and a test that compares them.

## Check a change to voice

`scripts/setup.sh --voice` gets the voice models (2.3 GB). This speaks, listens, streams and hangs up on a real server, in about a minute:

```bash
blood build --release --lto full -o /tmp/bie
python3 -m venv /tmp/venv && /tmp/venv/bin/pip install openai
/tmp/venv/bin/python tests/voice_real.py /tmp/bie ASR.gguf MMPROJ.gguf TTS.gguf CODEC.gguf CHAT.gguf
```

`src/audio/oracle`, `src/codec/oracle` and `src/model/oracle` have the scripts that recorded what Qwen's own code gives.

## Check any change

```bash
blood check
blood lint
blood test
```

If the change can affect numbers (kernels, model, tokenizer), compare every prompt with llama.cpp's recorded
output too. Logits may differ from llama.cpp's by at most 0.6, because rounding
activations to 8 bits magnifies the last-bit differences between two engines. This needs all three models:

```bash
BIE_ORACLE=full blood test --release src/model/oracle_tests.blood --show-output
```

`setup.sh` gets three of the seven files, so four models say `skipped`. The top of `src/model/oracle_tests.blood` lists
where the rest come from. A skipped test passes, so look for that word. `BIE_MODELS` names another
model folder.

If the change touches the server, run it with the `openai` package:

```bash
python3 -m venv /tmp/venv && /tmp/venv/bin/pip install openai prometheus_client
blood build --release --lto full -o /tmp/bie
/tmp/venv/bin/python tests/serve_real.py /tmp/bie ~/models/SmolLM2-135M-Instruct-Q8_0.gguf
blood build --release bie.server.fake.main -o /tmp/bie-fake
/tmp/venv/bin/python src/server/e2e.py /tmp/bie-fake
blood build --release bie.app.crash.main -o /tmp/bie-crash
python3 tests/crash.py /tmp/bie-crash
python3 tests/survive_real.py /tmp/bie ~/models/SmolLM2-135M-Instruct-Q8_0.gguf
```

The first script uses a real model. The second uses a stand-in engine, and sends bad requests, overload and
clients that disconnect. The third has a stand-in engine that crashes and hangs when asked to, and the last kills and starves the real server. Only one `blood build` can run in a source tree at a time.

## Tests

Tests sit beside the code, in `foo_tests.blood`. Test the hard cases, and check that a new test fails without your
change.

The expected values come from other implementations and are stored in the repository, so you don't need those to
run the tests:

| Files | Expected values from |
|---|---|
| `src/model/expected_tests.blood` | llama.cpp, by `src/model/oracle/gen_expected.py` |
| `src/model/tiny_expected_tests.blood` | llama.cpp on tiny random models, by `src/model/oracle/gen_tiny.py` |
| `src/tok/fixtures_tests.blood` | Hugging Face `tokenizers` and `transformers`, by `src/tok/oracle/gen_fixtures.py` |

## Pull requests

Keep each one to a single change, and say what you ran. CI is set up to repeat these checks on x86-64 and arm64
Linux.
