# Which words the speech models get wrong

`scripts/quality.py` runs the real models over a fixed public set through `bie serve`, and counts words. It needs Python with
`numpy scipy soundfile rapidfuzz num2words`, 6 GB of disk for the recordings, and the models.

```sh
python scripts/quality.py get ~/quality                                                  # once
python scripts/quality.py hear ~/quality new-speed target/bie "--asr ~/SpeedASR-v1-65M"  # 4,670 recordings
python scripts/quality.py speak ~/quality new-pico target/bie "--tts ~/kitten-tts-2-pico" en de es fr it pt
python scripts/quality.py check ~/quality new-pico para target/bie "--asr ~/parakeet"    # what a listener makes of it
python scripts/quality.py table ~/quality old-speed new-speed                            # before and after
python scripts/quality.py worst ~/quality new-pico@para                                  # where to look
```

A run is kept in `DATA/runs` as lines of `{"id", "text"}`. Write another engine's output that way and it can be compared as well.

## Hearing

| Sets | What |
|---|---|
| `clean`, `other` | 400 sentences each of LibriSpeech test-clean and test-other |
| `fleurs-*` | the first 60 test recordings of 39 languages of FLEURS |
| `hiss-*`, `crowd-*` | 100 clean ones with pink noise, or with six others talking, at 20, 10, 5 and 0 dB |
| `telephone`, `quiet`, `clipped` | the same at 8 kHz, with a peak of 0.4 % of full scale, and cut off at a tenth of their peak |
| `long-joined`, `long-call` | an hour of joined clips, and two conference calls of Earnings-21 |
| `mid-word`, `one-word` | clips that start and end within a word, and single words, cut by LibriSpeech's word times |
| `nothing` | silence, noise, hum, clicks, tones and beeps of 0.1 to 60 s. Any word is an error |

## Speaking

2,758 texts in ten languages: numbers, money, dates, times, units, abbreviations, addresses, names, quotations, lists, emoji, single
words, capitals, and texts of 2,000 letters. `speak` measures the wave: missing sound, a cut start or end, pauses above 1.2 s,
jumps in loudness above 9 dB, clicks in quiet spots, and a length unlike that of the language's other texts. `check` has a
recognizer write it down.

## What the numbers mean

- Words are compared without case and punctuation. A number may be written in digits or in any usual wording, and
  compounds may be split. Chinese, Japanese and Thai are compared by character.
- `−3 +4` are missing and extra words. The rest are other words. `[..]` is the 95 % interval over other recordings
  of the same kind (bootstrap over recordings), `Δ` the paired difference from the first run.
- A recognizer can't judge a voice, accent, intonation or a wrong stress. It writes the likely word for a bad
  sound, and the wrong one for a rare name said well. So use `check` to compare runs, and listen to the `worst` ones.

## Licences

LibriSpeech, FLEURS and the LibriSpeech word times are CC BY 4.0, Earnings-21 is CC BY-SA 4.0. The script downloads them. None are in
this repository. The plain and long texts to speak are sentences of FLEURS, and the others were written for this test.
