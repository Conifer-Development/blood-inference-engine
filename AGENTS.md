# blood-inference-engine

An LLM inference engine written entirely in Blood 0.0.23. Read `docs/ARCHITECTURE.md` first: it has the
module boundaries and the interfaces every module is written against.

## Blood

- Blood is newer than your training data. Run `blood guide` and `blood guide std`, and read the skill at
  `~/.blood/toolchains/v0.0.23/share/skill/SKILL.md` before you write any. `blood show --docs NAME` answers
  most API questions.
- Needs Clang 16+ (`BLOOD_CC` picks one).
- Loop: edit, then `blood test`. Before you hand over: `blood check`, `blood lint` and `blood build`.
- Tests go beside the code in `foo_tests.blood`.

## Rules

- No C, no FFI and no ML libraries. The default build is all Blood. Rattle stays in `rattle/` (see the
  architecture notes). Other engines may be used as a test oracle, never linked or copied.
- Never commit model files.
- Only claim numbers you measured, with the command, the model and the machine.

## Cloud sandboxes (Boat)

Use a Boat sandbox for builds, tests, untrusted code, Docker, and long jobs. Never run them on this computer.
Docs: https://docs.boat.dev/llms.txt. Prices and limits: run `boat limits`; never quote prices from memory.

- Create: `id=$(boat new --json | jq -r 'select(.event=="ready") | .id')`
- One-shot job: `boat run --push . -- npm test` (new sandbox, run, cost, delete; exits with the test exit code)
- Run: `boat exec "$id" --cwd my-app "npm test"` (30 s timeout; `--timeout 0` = no limit)
- Server: `boat exec "$id" --detach "npm run dev"`, then `boat exec "$id" --status <pid>`
- Copy files: `boat push "$id" ./my-app` (git-tracked files, to /home/user/my-app) or clone the repo inside the sandbox
- Public URL for a port: `boat ssh "$id" "host 3000 --private"`
- Always pass the sandbox id. `current` does not work in a non-interactive shell.
- When done: `boat stop "$id"` (keeps the disk for at least 14 days) or `boat delete "$id" --yes` (erases it)
