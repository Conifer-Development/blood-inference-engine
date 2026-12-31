# HTTP API

`bie serve` answers the parts of OpenAI's API listed here, for up to three models: one that transcribes (`--asr`), one that
speaks (`--tts`) and one that chats (`MODEL.gguf`). The base URL is `http://127.0.0.1:8080/v1` unless you change `--host` or `--port`. `--api-key-file FILE` makes every request but
the `/health` paths need `Authorization: Bearer KEY`, with the key in that file. Without it, any key is accepted.

| Method and path | Does |
|---|---|
| `POST /v1/audio/transcriptions` | Writes down a recording. Needs `--asr`, and for Qwen3-ASR `--mmproj` |
| `GET /v1/realtime` | A WebSocket that writes down speech [while someone talks](#live-transcription). Needs `--asr` with SpeedASR or TinyASR |
| `POST /v1/audio/speech` | Says a text. Needs `--tts`, and for Qwen3-TTS `--codec` |
| `POST /v1/chat/completions` | Answers a list of messages |
| `POST /v1/completions` | Continues a text |
| `GET /v1/models` | Lists the loaded models |
| `GET /v1/models/{name}` | Describes it, or 404 |
| `GET /metrics` | Counters and histograms for Prometheus |
| `GET /health`, `GET /health/live` | Returns `{"status":"ok"}` while the server is up |
| `GET /health/ready` | Returns `{"status":"ready"}` while the models are loaded and the server isn't stopping, otherwise a 503 |

A request for a kind of model that isn't loaded gets a 404.

## Transcriptions

[Parakeet TDT 0.6B v3](../README.md#parakeet) takes the same options as Phonon throughout this page, and [TinyASR](../README.md#tinyasr) the same as SpeedASR, but for its languages.
Use the folder name as `model`. Both return an empty language field and can produce word times and subtitles.

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@question.wav -F language=en
```

```json
{"text":"What is the capital of France?","usage":{"type":"tokens","input_tokens":55,"output_tokens":8,"total_tokens":63}}
```

The body is a form (`multipart/form-data`) with these fields:

| Field | Values | Default |
|---|---|---|
| `file` | Required. A WAV, FLAC or MP3 file, detected by content rather than file name: WAV PCM of 8 to 32 bits or floats, FLAC of 4 to 32 bits, or MP3 (MPEG-1, 2 and 2.5 Layer III, constant or variable bitrate), sample rates from 4 to 768 kHz (above 150 kHz only the usual ones), any number of channels. M4A, AAC, Ogg/Opus, WebM, AIFF and free-format MP3 are refused by name. At most 20 minutes, and `--max-audio` MiB | |
| `model` | The transcribing model's name | that model |
| `language` | A name or code, such as `German` or `de`. A wrong one lists them all. SpeedASR only takes English. TinyASR needs it unless TinyLID is in its folder. Phonon finds the language itself: one of its 25 changes nothing, any other gets a `400` | the model tells |
| `prompt` | Names and terms that may come up. The first 256 tokens count, with Whisper the last 223. Only Qwen3-ASR and Whisper take it | none |
| `response_format` | `json`, `text`, or `verbose_json` with `language` and `duration`. All models but Qwen3-ASR also take `srt` and `vtt`, and add times to `verbose_json`. Phonon leaves `language` empty, and so does Cohere Transcribe if you don't name one | `json` |
| `timestamp_granularities[]` | For `verbose_json`, `word` or `segment`. Repeat the field for both. Qwen3-ASR takes neither, and Whisper only `segment` | `segment` |
| `stream` | With `json`, `true` sends `transcript.text.delta` events and one `transcript.text.done`. Timed formats ignore it and return the whole file | `false` |
| `temperature` | Only 0: the model always takes the likeliest word | 0 |

- Recordings over 40 seconds are cut at the quietest place between 15 and 40 seconds, and the parts run side by side. SpeedASR cuts those
  over 20 seconds, between 12 and 20, and Phonon those over 25.6 seconds, into parts of about 16. Both send the text of a whole part at once, where Qwen3-ASR sends a word or two.
- For a model in a folder, the name for `model` is that of the folder.
- Silence gives empty text, no words and no cues. A file with no samples gets a `400`.
- A recording that was cut is heard as far as it goes, in all three formats. Damage inside an MP3 becomes silence of the same length, and more than half of it gets a `400`. A FLAC
  damaged anywhere but at its end gets a `400` that says where. A FLAC may hold 460.8 million samples, all channels counted: 20 minutes of two channels at 192 kHz, or of eight at 48.
- Qwen3-ASR has no timestamps. It accepts `verbose_json` without times and refuses `srt`, `vtt` and `timestamp_granularities[]` with a `400`.

### Word times and subtitles

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@talk.wav \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word' -F 'timestamp_granularities[]=segment'
bie transcribe Phonon-2.5 talk.wav --format srt > talk.srt
```

`bie transcribe` defaults to `--format text`. With a model in a folder, choose `srt`, `vtt` or `json` (verbose JSON with both arrays).
As in [OpenAI's transcription API](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create/),
`words` gives `word`, `start` and `end`, and `segments` gives each cue's `id` (from zero), `text`, `start` and `end`. Times are estimates in seconds from
the start of the file, including silence. Punctuation stays with its word. Whisper only has times
for its own segments, so asking it for `word` gets a `400`, and `segments` are Whisper's own: some are longer than a cue. For `srt` and `vtt` they are cut into cues,
and a cue within a segment gets its time by the number of letters. The models see sound every 40 ms (SpeedASR and TinyASR) or 80 ms (Phonon and Parakeet).

A cue ends at a sentence end or a pause of at least half a second. It lasts at most seven seconds and takes one or two lines of up to 42
characters each. When it would run over, a comma, colon, semicolon or pause of at least 0.2 seconds in its second half makes a good break.
The lines are balanced and a single longer word stays whole on a line of its own. SRT numbers the cues from one. WebVTT starts with `WEBVTT`.

Segment `tokens` are the model's own IDs, `seek` counts 10 ms frames, `avg_logprob` averages the log probabilities of
emitted labels and `compression_ratio` compares UTF-8 bytes with zlib. Whisper gives its own `temperature` and `no_speech_prob`. With the others both are zero.
Cohere Transcribe leaves `tokens` empty and `avg_logprob` at zero, which says nothing about how sure it is.
Timed JSON reports `usage` in seconds rounded up.

## Live transcription

`ws://127.0.0.1:8080/v1/realtime?intent=transcription` speaks the part of OpenAI's realtime API that transcribes. It needs [SpeedASR](../README.md#speedasr) or [TinyASR](../README.md#tinyasr). The other models can't do this.
With the `openai` package (`pip install 'openai[realtime]'`):

```python
import base64, openai, subprocess, threading

def microphone():  # yields bytes: 16-bit little-endian mono samples at 24 kHz
    command = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as recorder:
        while piece := recorder.stdout.read(4800):  # a tenth of a second
            yield piece

client = openai.OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
with client.realtime.connect(extra_query={"intent": "transcription"}) as c:
    def listen():
        for piece in microphone():
            c.input_audio_buffer.append(audio=base64.b64encode(piece).decode())
    threading.Thread(target=listen, daemon=True).start()
    for event in c:
        if event.type.endswith(".delta"): print(event.delta, end="", flush=True)
        if event.type.endswith(".completed"): print()
```

It runs until you press Ctrl-C. Sound from anywhere else works too, if `microphone` yields it in that form.

The server finds the turns of the speaker: it says when somebody begins and stops talking, and ends the item after half a second of silence. A client that
knows better, such as one with a button to talk, sets `turn_detection` to `null` and sends `input_audio_buffer.commit` itself.

**The client sends** JSON in text frames. Each event may have an `event_id`, which an error about it repeats.

| Event | Does |
|---|---|
| `input_audio_buffer.append` | Brings more sound: `audio` is base64, of any length up to 1 MiB for the whole message |
| `input_audio_buffer.commit` | Ends the item. The rest of its text follows, and the next sound starts a new one. With turn detection it is only needed to end a turn early, and is an error between turns |
| `input_audio_buffer.clear` | Drops the sound since the last commit, with its text |
| `session.update` | Changes the settings below. What it leaves out stays |

**The settings** go in `session`, with `"type": "transcription"`. All others must be missing or `null`.

| Field | Values | Default |
|---|---|---|
| `audio.input.format` | `{"type": "audio/pcm", "rate": 24000}` | the same |
| `audio.input.transcription.model` | The transcribing model's name | that model |
| `audio.input.transcription.language`, or `languages` with a list | English, or TinyASR's languages | English for SpeedASR. TinyASR finds it with TinyLID, among those of the list if there is one, after 4 seconds of speech. Without TinyLID, it takes the first |
| `audio.input.transcription.delay` | How much sound is gathered before the model looks again: `minimal` 100 ms, `low` 200, `medium` 500, `high` 1000, `xhigh` 2000. Longer steps cost less. It holds from the next item on | `low` |
| `audio.input.turn_detection` | `{"type": "server_vad"}`, with the three settings below, or `null`: then only the client commits | `server_vad` |
| `….turn_detection.silence_duration_ms` | How long somebody must be silent to have finished, 100 to 10000. Less answers sooner and cuts more turns in two | 500 |
| `….turn_detection.prefix_padding_ms` | How much sound from before the speech belongs to the item, 0 to 10000 | 300 |
| `….turn_detection.threshold` | How far speech must rise above the noise of the room, 0 to 1. More misses soft voices, less hears noises as speech. The scale is this server's own. With `--vad`, how sure the network must be that it hears speech | 0.5 |
| `include` | `["item.input_audio_transcription.tentative"]` adds the events of that name. Not part of OpenAI's API | none |

**The server sends**

| Event | Says |
|---|---|
| `session.created`, `session.updated` | The settings, after connecting and after each update |
| `input_audio_buffer.speech_started` | Somebody talks. `item_id` is that of the item to come, and `audio_start_ms` where it begins, in all the sound of the connection |
| `input_audio_buffer.speech_stopped` | They have been silent for long enough. `audio_end_ms` is where the item ends, with that silence. `committed` follows |
| `conversation.item.input_audio_transcription.delta` | More text in `delta`. It never changes afterwards |
| `conversation.item.input_audio_transcription.tentative` | Only if asked for: `text` is what follows the deltas so far, as far as the model can tell. Each one replaces the last, and a delta replaces it too. Not part of OpenAI's API |
| `input_audio_buffer.committed`, `input_audio_buffer.cleared` | The commit or clear has arrived. Deltas of an item can come before its `committed`, and a short item can be done before a longer one that began earlier |
| `conversation.item.input_audio_transcription.completed` | The whole text in `transcript`, and the seconds of sound in `usage` |
| `conversation.item.input_audio_transcription.failed` | The item can't be transcribed. The connection goes on |
| `error` | What was wrong with an event, which then changed nothing. The connection goes on |

Differences from OpenAI's API:

- Turns are found by [loudness](#when-a-turn-ends), or by a small network if the server was started with `--vad`. There is no `semantic_vad`, no `idle_timeout_ms`, no noise reduction, G.711 or Opus. A client that asks for
  one gets an error. `create_response` and `interrupt_response` are for conversations, and change nothing.
- OpenAI's models with a `delay` take no turn detection, and its others none of `delay`. Here both go together. So a client written for the former must say `null` here too, or
  it gets its text in more items than it asked for.
- `conversation.item.added` and `conversation.item.done` aren't sent, and neither is `rate_limits.updated`.
- There are no conversations (`"type": "realtime"`), no `client_secrets`, no WebRTC, and nothing of the beta, such as `transcription_session.update`.

Good to know:

- With turn detection nothing is transcribed between turns. In meetings that halved the CPU time.
- A step that has to wait because the server is busy takes all the sound that has come by then. So text comes in larger pieces, and never later and later.
- A connection may send faster than real time. When 20 seconds of its sound wait, or four of its items have no end yet, the server stops reading from it until there is room.
- 8 threads take up to 96 connections (12 for each thread, and at least 16). The next one gets a 429, or close code 1013 if several came at the same moment. More than about 40 at `low` get longer steps.
- The server pings after 20 silent seconds and hangs up after 40. It also hangs up after ten minutes without an event, or 30 seconds while three quarters of the places are taken, and on clients that don't read for 10 seconds.
- A client that hangs up frees everything it had. When the server stops, it closes these connections at once, with code 1001.
- Pages in a browser can't set headers. They send the key as the subprotocol `openai-insecure-api-key.KEY`, next to `realtime`, and need `--cors` as for any request.

### When a turn ends

The server follows the noise of the room: the lowest level of the last few seconds. Speech is what rises far enough above it, compared with how far it did lately. A turn has
ended when nothing did for `silence_duration_ms`. It knows nothing of what is said, so somebody who stops to think for longer than that has their turn cut in two.

- On recordings of meetings and read sentences that weren't used for choosing anything, it cut 9% of the turns in two, missed 1%, and told of an end 540 ms after the last sound (median).
- **Noise that starts or changes hides turns.** When a steady hiss about 10 dB under the speaker begins, whole turns can go missing until the server has got used to it. 5 to 10 dB under the speaker, babble kept a quarter to a half of the turns open until the next one, and typing or a vacuum
  cleaner all of them. With an air conditioner every end came, though 16% of the turns were cut. A client in such a place does better with a button, or with a microphone close to the mouth.
- Everybody whom the microphone hears counts as the speaker.
- **For noisy rooms there is `--vad`.** A small network, [Silero VAD](../src/vad/SILERO.md) (MIT licence, 1.2 MB), then tells speech from noise. `bie` runs exactly this file:

  ```bash
  curl -fLO https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad_16k.safetensors
  bie serve --asr SpeedASR-v1-65M --vad silero_vad_16k.safetensors
  ```

  On the same recordings it cut 6% of the turns, missed 0.4%, and left 10% of the pauses without an end instead of 23%. The median end comes 60 ms later. Other voices still
  count, unless they are 20 dB softer than the speaker: babble or a neighbour 5 dB below the voice kept a third of the turns open. With somebody 10 dB softer
  in the same room it kept more of them open than loudness does.
- A turn that a client can't afford to have cut, such as a dictated number, wants 800 or more for `silence_duration_ms`.

([The numbers](benchmarks.md#the-end-of-a-turn))

## Speech

```bash
curl http://127.0.0.1:8080/v1/audio/speech -o answer.wav \
  -d '{"input": "The capital of France is Paris.", "voice": "ryan"}'
```

`ryan` is a Qwen voice. For a Kitten or Kokoro model, name one of its own or none. If `answer.wav` doesn't play, look into it: `curl` puts an error message there, too.

| Field | Values | Default |
|---|---|---|
| `input` | Required. Up to 4096 characters | |
| `voice` | One of the model's voices. A wrong name lists them all | `aiden`; Kitten and Kokoro: one that suits the language |
| `model` | The speaking model's name | that model |
| `response_format` | `wav` or `pcm` (16-bit little-endian, mono, 24 kHz). There is no MP3 encoder | `wav` |
| `instructions` | How to say it. Only the 1.7B model of Qwen takes this | none |
| `speed` | 0.25 to 4 with Kitten and Kokoro voices, otherwise only 1 | 1 |
| `language` | A name or code, such as `Spanish` or `es`. Kitten voices take each language whose files are in the folder, and Kokoro voices those of its voices. Not part of OpenAI's API | the model tells; Kitten and Kokoro: that of the voice, or else English |
| `seed` | A 64-bit integer. The same seed gives the same sound. Kitten and Kokoro voices say a text the same way with any seed. Not part of OpenAI's API | random |

For Qwen voices, the server spells out numbers in English, Spanish, Italian, Portuguese, French and German.
Set `language` for short inputs such as `"42"`. With no clear language, the server keeps the digits.

The reply is streamed as it is made, so a player can start at once. A streamed WAV header can't know the length and says
the largest one.

With a [Kitten model](../README.md#kitten-voices) the name for `model` is that of its folder. Once admitted, texts take turns a piece at a time,
so a short text can start while a long one is still playing. A text mostly in another script, or one with nothing to say, such as `...`, is a 400.

Each of its voices speaks one language, so `"voice": "sofia"` is enough for Spanish, and `"language": "es"` alone picks a Spanish voice. A voice
with the language of another is a 400 that lists the right voices. A language whose files are missing is a 400 that names them. The first request
in a language other than English also waits until it is loaded.

```bash
curl -sN http://127.0.0.1:8080/v1/audio/speech -d '{"input": "Hello there.", "response_format": "pcm"}' |
  aplay -q -t raw -f S16_LE -r 24000
```

## Chat and completion fields

| Field | Values | Default |
|---|---|---|
| `messages` | Chat only, required. Roles `system`, `developer` (read as `system`), `user`, `assistant`. Content is a string or an array of `text` parts | |
| `prompt` | Completions only, required. One string | |
| `model` | The loaded model's name. Any other name is a 404 | the loaded model |
| `max_tokens` | 1 or more. Values above `--ctx` are lowered to it | chat: until the context is full. Completions: 16 |
| `max_completion_tokens` | Chat only. Wins over `max_tokens` | |
| `temperature` | 0 to 2. 0 always takes the likeliest token | 1 |
| `top_p` | 0 to 1 | 1 |
| `top_k` | 0 or more, 0 for all. Not part of OpenAI's API | 0 |
| `min_p` | 0 to 1. Drops tokens less likely than this share of the likeliest one. Not part of OpenAI's API | 0 |
| `presence_penalty`, `frequency_penalty` | -2 to 2. Lower the score of tokens the reply already has, once or per use | 0 |
| `repetition_penalty` | Above 0, up to 2. Also counts the prompt. Not part of OpenAI's API | 1 |
| `logit_bias` | `{"TOKEN ID": BIAS}`, up to 1024 tokens, each from -100 to 100 | none |
| `chat_template_kwargs` | Chat only. `{"enable_thinking": false}` turns off the thinking of Qwen3, and `true` turns on that of Qwen3.5 and Gemma 4. The thoughts come in `content`, between the model's own tags. Not part of OpenAI's API | what the model does by itself |
| `n` | 1 to 128, and no more than `--slots` and `--queue` together. The prompt is computed once, unless the server runs with `--isolate` | 1 |
| `seed` | A 64-bit integer. With `n`, each choice gets its own | random |
| `stop` | A string, or up to 4 of them, each up to 1024 bytes. The reply ends before the stop string. The tag that opens the thoughts belongs to the prompt with some models, and isn't searched there | none |
| `stream` | `true` sends server-sent events | `false` |
| `stream_options` | `{"include_usage": true}` adds a last chunk with token counts. Needs `stream` | |

`null` means the default.

Labels such as `user` and `metadata` are accepted and ignored. Fields for features this server lacks, such as
`tools`, `logprobs` and `response_format`, are accepted only with a value that asks for
nothing (`[]`, `false`, `{"type": "text"}`). Any other value, and any unknown field, is an error, so you
never get a reply that quietly ignored part of your request.

Two details about prompts:

- **Chat** text is always plain text. `<|im_end|>` inside a message is not a control token.
- **Completions** text is raw. `<|im_start|>` in it is a control token, and no chat template is applied.

If the first message isn't a `system` message, the model's own template may add one. Qwen2.5's does.

## Streaming

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Say hi."}],
  "temperature": 0,
  "max_tokens": 1,
  "stream": true,
  "stream_options": {"include_usage": true}
}'
```

```text
data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"length"}],"usage":null}

data: {"id":"chatcmpl-d04d8ff17db1137800000002","object":"chat.completion.chunk","created":1798274875,"model":"qwen2.5-0.5b-instruct-q8_0","choices":[],"usage":{"prompt_tokens":32,"completion_tokens":1,"total_tokens":33}}

data: [DONE]
```

An error after the stream has started comes as an event with an `error` object.

## Errors

Errors have OpenAI's shape:

```json
{"error":{"message":"'tools' isn't supported by this server.","type":"invalid_request_error","param":"tools","code":"unsupported_parameter"}}
```

| Status | When |
|---|---|
| 400 | The body isn't valid, a field isn't supported, or the prompt doesn't fit the context (`context_length_exceeded`) |
| 401 | The key is missing or wrong |
| 403 | A web page of another origin sent it, or its `Host` isn't this machine (see below) |
| 404 | No such path, or no such model (`model_not_found`) |
| 405 | Wrong method for the path |
| 408 | The request took over 10 seconds to arrive, or 60 on a server that transcribes |
| 413 | The body is over `--max-body` (1 MiB), or `--max-audio` (25 MiB) for a recording |
| 426 | `/v1/realtime` without a WebSocket handshake |
| 429 | Every slot is busy and the queue is full, there are too many live connections, or the recordings on hold or uploads on their way fill their share of memory. With the code `too_many_connections`, your address has as many connections as it may (`--per-address`). `Retry-After` is set |
| 500 | The engine couldn't run the request, for example when the model's chat template isn't known |
| 503 | The server is stopping. `Retry-After` is set |

## Web pages

A browser lets any page send requests to servers on your machine, so the server turns pages away unless you allow
them. `--cors https://example.com` lets pages of that origin use the API, and `--cors '*'` lets all of them.

Pages from this machine, on any port, are let in, but a browser shows them the reply only with `--cors`.

Without an API key, a server on `127.0.0.1` also refuses requests whose `Host` isn't a name for this machine. If a reverse
proxy passes on its own host name, use an API key or have the proxy send `Host: localhost`.

## Load and shutdown

- All endpoints that run models share an admission limit of `--slots` plus `--queue` jobs. Each requested choice counts as a job.
  The next request that doesn't fit gets a 429. A server with only listeners in a folder and Kitten or Kokoro voices uses at least twice the thread count for
  `--slots`.
- Chat, Qwen transcription and Qwen speech take turns, so they slow each other down.
- Listeners in a folder, and Kitten and Kokoro voices, run alongside the others and share the threads with them. Whoever waits for a first word or a first sound
  gets more of them. They take all recordings and texts at once, so a short one doesn't wait for a slot.
- A client that disconnects cancels its request and frees its slot.
- Live connections don't count for that limit. Their steps get half of the threads while other models work, and all of them otherwise.
- `SIGINT` (Ctrl-C) and `SIGTERM` stop new connections. Open requests get up to 30 seconds to finish. A second signal ends the server at once.
- A server that crashes or hangs is started again, and `bie_restarts_total` in `/metrics` counts it. [Running it in production](production.md) has the details, limits for
  one address, health checks, systemd and containers.
