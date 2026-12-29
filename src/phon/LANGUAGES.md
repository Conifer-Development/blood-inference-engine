# Kitten v1 language packs

[KittenML Pico](https://huggingface.co/KittenML/kitten-tts-2-pico/tree/a5632deac7d92f6178db814d933eba746a97f2dc)
and [Nano](https://huggingface.co/KittenML/kitten-tts-2-nano/tree/0843ae614780b04e4260c91b601e374c4b81250d) share a vocabulary, with separate
weights and voice packs per language. Resolve `bie.say.pack(config, language)` before
choosing the voice. Load both files and the returned language in `Speaker.load`. Only
English (blank or auto) needs a dictionary and unknown-word predictor. Missing packs fail.

The [kittenml 0.9.9 release](https://pypi.org/project/kittenml/0.9.9/) describes v1 in
`kittentts2_tiny/frontend/phonemize_v1.py`. It uses stressed eSpeak NG IPA through Misaki,
retaining punctuation and merging some sounds into single vocabulary symbols.
Use that release only as an external test oracle. Blood ships no derived pronunciation data.

- `es` uses [Castilian](https://www.cambridge.org/core/journals/journal-of-the-international-phonetic-association/article/castilian-spanish/39B1C556856D62AF8FC53D3F22435750)
  c/z and distinguishes ll and y, including for regional tags.
- `it` defaults to [penultimate stress](https://www.treccani.it/enciclopedia/accento_%28Enciclopedia-dell%27Italiano%29/)
  with [Maiden and Robustelli’s suffix and verb patterns](https://api.pageplace.de/preview/DT0400.9781444116786_A24013002/preview-9781444116786_A24013002.pdf#page=51),
  clitic stress retention and hand-written exceptions. Stress, vowel quality, s and z remain ambiguous.
- `pt` and `pt-BR` select Brazilian pronunciation. Stress follows
  [Modern Brazilian Portuguese Grammar](https://api.pageplace.de/preview/DT0400.9781000790436_A43608513/preview-9781000790436_A43608513.pdf#page=45).
  See [Barbosa and Albano](https://www2.iel.unicamp.br/webdocs/iel/site/docentes/plinio/BarbosaAlbano.pdf)
  for nasal vowels, reduced vowels, vocalized l and affrication. Open e/o, x and
  connected speech are approximate. European Portuguese is unsupported.

French (`fr`) uses [spelling rules](https://www.cambridge.org/core/books/abs/advanced-french-grammar/pronunciation-spelling-registers-punctuation/B70CD2400FC686CE7F0CA66FCA02305A),
[liaison](https://vitrinelinguistique.oqlf.gouv.qc.ca/23545/la-prononciation/liaisons/changements-phoniques-dans-les-liaisons) and [metropolitan numerals](https://www.academie-francaise.fr/questions-de-langue).
The reader uses the [nj variant of gn](https://www.cambridge.org/core/journals/journal-of-french-language-studies/article/pathways-to-depalatalization-of-the-palatal-nasal-in-quebec-and-hexagonal-french-an-epg-study/FDE674C3B1B998262D95A9A074E2B3E8).
Some future forms in -erai lose the r. Schwa and aspirated h are approximate. German (`de`) rules follow [Eisenberg](https://www.uni-potsdam.de/fileadmin/projects/peter-eisenberg-schriften/PDFs/Eisenberg_1994_German.pdf)
and [Demberg, ch. 7](https://www.ims.uni-stuttgart.de/documents/projekte/projekte_old/gramotron/theses/demberg.pdf#page=72).
Short lists of prefixes and heads, plus [linking elements](https://grammis.ids-mannheim.de/terms/view/84),
mark compound boundaries. Stress, loans and case after prepositions remain approximate.

French reads short dates, common fractions and Roman titles through 99. Single Roman letters in es, it and pt
require context. Gender, phone formats, abbreviations and names are heuristics.

## Provenance and Italian stress check

Original Common Voice contributors submit public-domain sentences under [CC0](https://common-voice.github.io/common-voice-docs/en/contribute/guidelines/sentences/).
Evaluation uses those texts and original everyday prompts. No corpus or model files ship here.
KittenML released Pico and Nano under Apache-2.0. The GGUF models come from Qwen’s Apache-2.0
[ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), [CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)
and [tokenizer](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz). NVIDIA Parakeet and
[Fermion’s Phonon derivative](../../PARAKEET.md) both use CC BY 4.0.
For Italian, take the 1,500 most frequent lowercase ASCII words in the Italian file below
(ties alphabetical, at least three vowels, none adjacent). Shuffle with Random(4591).
Keep the first 500 with one primary stress and matching vowel counts in the separate
Kitten v1 oracle. Stress position agreement rose from 416 to 454 (83.2% → 90.8%).
The test excludes ambiguous alignments and does not measure stress in context.

## Everyday text

For Spanish and Italian, shuffle 150 original prompts with their expansions using
Random(694) and split equally before testing (29256fc → bf9a4d7).

| Held out | Same phonemes as expanded text, before → after | Stricter review, before → after |
|---|---:|---:|
| Spanish | 25 → 75 of 75 | 23 → 72 of 75 |
| Italian | 24 → 74 of 75 | 20 → 60 of 75 |

Stricter review also counts obvious stress errors and word changes agreed on by
both recognizers, ignoring formatting and homophones. No listening panel.

The first German test matched 73/75 expansions. On 40 new lines covering schedules,
phones, recipes, ordinals and loans, 37 matched exactly before fixing EL and 38 after.
All 40 matched ignoring terminal stops. Both recognizers changed Becker and Benedikt.
French matched all 75 written expansions. Both recognizers misheard a score of 3–1.
Word edits against 443 typed words were 90/238 (reference 71/234), against 551 spoken
words 193/19 (reference 232/84), Phonon first. The one-point gate uses Common Voice.

## Intelligibility on Common Voice

One pass on eight Zen 5 EPYC vCPUs, reporting edits and WER. Earlier scores predate
later text changes (es/it b752128, pt aa6e237 and de a9d50e0). ASR cannot establish naturalness.

| 300 sentences each | Recognizer | Pico, Blood | Pico, reference | Qwen3-TTS |
|---|---|---:|---:|---:|
| Spanish, 2,318 words | Phonon | 67 (2.89%) | 70 (3.02%) | 128 (5.52%) |
| Spanish | Qwen3-ASR | 110 (4.75%) | 119 (5.13%) | 182 (7.85%) |
| Italian, 2,455 words | Phonon | 72 (2.93%) | 60 (2.44%) | 130 (5.30%) |
| Italian | Qwen3-ASR | 220 (8.96%) | 211 (8.59%) | 252 (10.26%) |
| Brazilian Portuguese, 2,395 words | Phonon | 55 (2.30%) | 50 (2.09%) | 126 (5.26%) |
| Brazilian Portuguese | Qwen3-ASR | 71 (2.96%) | 73 (3.05%) | 134 (5.59%) |
| German, 2,407 words | Phonon | 158 (6.56%) | 137 (5.69%) | 164 (6.81%) |
| German | Qwen3-ASR | 154 (6.40%) | 138 (5.73%) | 168 (6.98%) |
| French, 2,484 words | Phonon | 166 (6.68%) | 163 (6.56%) | 207 (8.33%) |
| French | Qwen3-ASR | 211 (8.49%) | 205 (8.25%) | 261 (10.51%) |

Paired 95% bootstrap intervals in percentage points, Blood minus reference, were
[−0.65, 0.39] and [−0.96, 0.13] in Spanish, [−0.20, 1.21] and [−0.95, 1.65] in Italian,
[−0.17, 0.59] and [−0.51, 0.37] in Portuguese (Phonon first). Resample whole sentences
5,000 times with replacement using a fresh Python Random(40) per comparison and take
sorted observations 125 and 4,874 (zero-based). German intervals were [0.08, 1.66] and [−0.25, 1.59].
The earlier German sample had gaps of +1.41 and +1.29 points. Blank transcripts count as deletions.
French intervals were [−0.64, 0.89] and [−0.68, 1.21]. One Phonon transcript of Qwen3-TTS was blank.

### Repeating the comparison

1. Read [Common Voice](https://github.com/common-voice/common-voice/tree/b5b5967a2acfd6c7d206f24b635af395c6e6ff1e/server/data)
   `{es,it,pt,de,fr}/sentence-collector.txt` in file order ([CC0](https://common-voice.github.io/common-voice-docs/en/contribute/guidelines/sentences/)).
   Keep lines of 5–12 whitespace-separated words matching the whole expression
   `[a-zA-ZÀ-ÿ¿¡'’ ,!?.]+` and ending after trimming in a period, question mark or
   exclamation mark. Strip, deduplicate keeping the first and shuffle each with a new
   Python 3.12 Random(20261228). Take the first 300 in es and it. For pt reserve the
   first 150 for development and score the next 300. For de score rows `[150,450)`
   and then `[650,950)` after revisions. For fr replace ¿¡ with Œœ in the pattern and
   use Random(20261230), rows `[400,700)`. This sample excludes numerals.
2. Build a temporary driver with Blood 0.0.23 and
   `BLOOD_CPU=native blood build --release --lto full bie.say.main -o say`.
   Call `Speaker.say` once per line, one .End piece, voice zero (Sofia, Francesca,
   Juliana, Anna or Amélie), speed 1.0, WAV at 24 kHz. For the separate reference replace just the
   phonemes with `phonemize_v1.phonemize_lang` on raw text using the released package,
   phonemizer 3.6.0 and espeakng_loader 0.2.4. Drop symbols outside vocab.json.
3. At 05d5608 use Q8_0 Qwen3-TTS 0.6B CustomVoice and its Q8_0 12 Hz decoder with
   `bie serve --tts TALKER --codec DECODER --threads 8 --slots 16`.
   Request WAVs 16 at a time using Ryan, seed 42 and the explicit language.
4. Transcribe without language hints with the [Phonon-2.5 driver](../../PARAKEET.md)
   and `8x8 1`, then Qwen3-ASR 0.6B Q8_0 with its Q8_0 projector via
   `bie serve --asr ASR --mmproj PROJECTOR --threads 8 --slots 8`, eight at a time.
   Normalize to NFC, case-fold, split into Unicode alphanumeric runs and sum
   per-line word Levenshtein distances.

## English regression check

Run native full-LTO builds with `bie serve --tts PICO --threads 8`, alternating first
request after warmup and reversing startup order. All 1,152 nonempty English PCM
responses matched 531b493 over four voices and two runs of 9 then 13 rounds, plus warmup.

[Russian](https://www.cambridge.org/core/journals/phonology/article/default-stress-assignment-in-russian-evidence-from-acquired-surface-dyslexia/1890076DCE1C2A7FBE45E77B620E82DF)
needs lexical stress and [Hindi](https://aclanthology.org/2020.acl-main.696/) needs schwa deletion and another recognizer.
