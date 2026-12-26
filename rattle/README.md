# The Rattle track

**No contract here is proved yet.** The Rattle compiler, which checks them, wasn't finished in time, so it has
never run on these files. What is checked so far is 62 definitions and lemmas about sums, bytes, lanes and sizes. They
don't mention the code. Nothing here says that the Blood kernels, the Blood parser or the engine is proved, and a
finished proof wouldn't either: it would be about the Rattle version only.

| Folder | What it has |
|---|---|
| `dot/` | The integer dot product of one Q8_0 or Q4_0 block: scalar code, and vector code with 16 lanes |
| `ranges/` | A tensor's size and place in a GGUF file, and a parser that finds every tensor's range |
| `oracle/` | Runs both over extreme and random inputs and prints `vectors.txt` |

`src/kernel/rattle_tests.blood` and `src/gguf/rattle_tests.blood` compare the engine with `vectors.txt`. That is a
test against a second implementation by the same author, not a proof.

## What was accepted

AnTT, the proof checker below Rattle, admitted these with none rejected and no holes. They were checked as renamed
copies, with `Tensor` written out by hand as `{ start : ℕ; bytes : ℕ }`. The numbers count every declaration, and the
statements are the public ones that matter.

| File | Admitted | Statements |
|---|---|---|
| `dot/proofs/Sums.antt` | 7 | `two_halves`: two sums of 16 products add up to `dot`. `corrected`: `dot` with an offset in each weight, plus `correction`, is `dot` without it. `sum_split`, `sum_add`, `sum_scale`, `same_sum`, `sum_between` |
| `dot/proofs/Bytes.antt` | 7 | `flipped`: flipping a byte's top bit adds 128 to its signed value. `low_half`: `b & 15` is `b % 16`. `signed_between`. `wrap16`, `wrap32`: a number that fits a lane is unchanged by it |
| `dot/proofs/Vectors.antt` | 16 | `signed_lanes`, `offset_lanes`, `low_lanes`, `high_lanes`, `input_lanes`, `product_lanes`: the lists that the library's contracts give for each vector step hold the exact weights, inputs and products. `product_between`: a product is within ±32640 |
| `dot/proofs/Blocks.antt` | 19 | `whole`, `whole_offset`: lanes with those values sum to `dot`. `q8_dot_between`: a Q8_0 block's sum is within ±524288. `q4_dot_between`: a Q4_0 block's is within ±32768. The ranges that `multiply` and `add_up` ask for |
| `dot/proofs/Loops.antt` | 4 | `none_yet`, `one_more`, `finished`: the start, step and end of a loop that adds up terms |
| `ranges/proofs/Sizes.antt` | 9 | `fits`, `passes`, `stays_large`, `a_size`, `no_size`: when a product of sizes fits 64 bits. `aligned_after`, `aligned_most`. `inside_more`, `none_empty_more`: adding a tensor to a list |

## What is not proved

All of these are contracts in the sources. None has been checked.

| Function | Contract |
|---|---|
| `q8_scalar`, `q4_scalar` | The result is `dot`, over the unbounded integers, with no overflow |
| `q8_madd`, `q8_offset`, `q4_offset` | The same, for the vector code |
| `q8_all`, `q4_all` | Every version gives the same number |
| `correction` | The result is `-offset * sum(x)` |
| `signed_weights`, `offset_weights`, `low_halves`, `high_halves`, `inputs`, `multiply`, `add_up` | What each vector step leaves in its lanes. `dot/proofs/Kernels.antt` drafts answers for the first six |
| `tensor_bytes`, `size_in_blocks` | The exact size, or `None` if it is 0 or doesn't fit 64 bits |
| `data_start`, `place` | The exact place, or `None` if it isn't aligned or isn't in the file |
| `tensors` and its helpers | Every range that is returned isn't empty and lies inside the file, for any bytes |

- The loop invariants, in both `Invariants.antt`, are unchecked too. Files that the checker hasn't accepted start
  with `UNCHECKED`.
- Still to write: answers for the loops, for `add_up`, for the kernels and for all of `ranges`, wherever the default
  tactic doesn't find one.
- No contract says that `number` returns the little-endian value, or that `tensors` accepts every good file.

What was seen of the code itself: Rattle's reference front end type-checked and compiled all three crates, refusing
nothing in them, and the program ran. That front end checks no contract, borrow or overflow.

## What is trusted

For the lemmas: AnTT's kernel and elaborator with its native arithmetic, the renaming in `lemmas.sh`, and that the
definitions in `dot/specs` and `ranges/specs` say what we mean. The lemmas on lanes also copy the shape of the
library's contracts, which only the compiler can match up with the code.

A finished proof would add Rattle's
[trusted base](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md): its front end from source
to MIR, MIR's semantics, the library's contracts, the models of x86 and Linux, the driver, Bazel, and a compiler whose
own executable no theorem covers.

`vectors.txt` rests on less: the unverified reference front end and backend, and no proof.

## Running it

Use only the official source, at the commit that this was written against:

```sh
git clone https://github.com/anthropics/rattle && cd rattle
git checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56
```

In these commands, `BIE` is this repo.

**The lemmas.** This needs only AnTT. The bootstrap's stage 0 makes it, as `rattle/build/cargo/release/antt`, which took
17 minutes on 8 vCPUs with 16 GB. The check itself takes 6 seconds.

```sh
(cd antt && rustup target add x86_64-unknown-linux-musl)
(cd rattle && ./bootstrap.sh)                        # stop it once it prints "Stage 1", if this is all you want
export PATH=$PWD/rattle/build/cargo/release:$PATH
BIE/rattle/lemmas.sh rattle                          # exits with 0 if all are admitted
```

**The oracle, unproved.** It writes `vectors.txt`, needs `antt` on the `PATH`, and Rattle's docs say that
the library takes 17 GB of memory. The committed file came from this script, but with `WORK` holding the library's
steps from an earlier run, so a run from nothing hasn't been timed.

```sh
BIE/rattle/unproved.sh rattle
```

**The proofs.** Rattle's docs ask for x86-64 Linux with AVX2 and 32 GiB of memory, and say that the
bootstrap takes 4 to 6 hours, with 12 cores for the times they give. It also needs rustup, gcc, Bazelisk installed as
`bazel`, and network access.

```sh
(cd rattle && ./bootstrap.sh)                        # makes build/rattle, if it is left to finish
BIE/rattle/check.sh rattle                           # exits with 0 only if every proof checks
```

It will fail at first, and print each open goal. To work on one, run
`bazel run --override_module=rattle=PATH //dot:dot.dev -- --only q8_scalar`. Go on in this order: `q8_scalar`,
`q8_madd`, `q8_offset`, the Q4_0 kernels, then `ranges`. Then remove each `UNCHECKED` that no longer holds.

On 8 vCPUs with 16 GB and 48 GB of swap, `./bootstrap.sh` with `JOBS=7` spent 17 minutes on stage 0 and 2 hours 36
minutes on stage 1. It was stopped in stage 2, which makes the first compiler with a prover, as `build/stage2/rattle`.
Proving can start with that one, copied to `build/rattle` of a second checkout.
