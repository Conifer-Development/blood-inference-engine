"""Answer a recorded question with one bie server. See "A voice assistant" in the README."""
import argparse
import http.client
import json
import re
import sys
import uuid
import wave
from contextlib import closing, contextmanager
from pathlib import Path

SERVER = "127.0.0.1:8080"
OPENING = 160  # Characters to check for an early pause.


@contextmanager
def post(path, body, kind="application/json"):
    with closing(http.client.HTTPConnection(SERVER)) as conn:
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        conn.request("POST", "/v1/" + path, data, {"Content-Type": kind})
        with conn.getresponse() as reply:
            if reply.status != 200:
                raise RuntimeError(f"{path} returned {reply.status}: {reply.read().decode()}")
            yield reply


def hear(recording):
    edge = uuid.uuid4().hex
    body = (f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="question.wav"\r\n\r\n'.encode()
            + recording + f"\r\n--{edge}--\r\n".encode())
    with post("audio/transcriptions", body, f"multipart/form-data; boundary={edge}") as reply:
        return json.load(reply)["text"]


def chat(question):
    messages = [
        {"role": "system", "content": "You are a voice assistant. Answer in one short sentence."},
        {"role": "user", "content": question},
    ]
    with post("chat/completions", {"messages": messages, "stream": True, "max_tokens": 200}) as reply:
        for line in reply:
            if line.strip() == b"data: [DONE]":
                return
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"]["message"])
                yield event["choices"][0]["delta"].get("content") or ""
        raise RuntimeError("The answer stream ended early")


def first_pause(text):
    # Wait for the start of a second word. A token boundary can fall inside 3.14 or 1,000.
    for mark in re.finditer(r"([.!?;:,])\s+([A-Za-z]+)\s+[A-Za-z]", text[:OPENING]):
        left = text[:mark.start()]
        if len(left.split()) < 4 or re.search(r'["“”()\[\]]', left):
            continue
        stop, word = mark.groups()
        if stop == "." and (not word[0].isupper() or not re.search(r"[a-z]{4}$", left)):
            continue
        if stop == ",":
            # Skip lists. Look for an introduction or a word that starts a new clause.
            continuation = word in {"which", "where", "when", "while", "because", "but", "including"}
            if "," in left or not (left.startswith("To ") or continuation):
                continue
        return mark.start() + 1


def pieces(tokens, early):
    # Make at most one cut. The server keeps writing while we read the first sound.
    text = ""
    for token in tokens:
        text += token
        if early:
            cut = first_pause(text)
            if cut:
                yield text[:cut]
                text = text[cut:]
            if cut or len(text) >= OPENING:
                early = False
    if text.strip():
        yield text


def answer(question, voice, early, transcript):
    print("You:", question, file=transcript)
    print("bie:", end=" ", file=transcript)
    for part in pieces(chat(question), early):
        print(part, end="", file=transcript, flush=True)
        with post("audio/speech", {"voice": voice, "input": part, "response_format": "pcm"}) as speech:
            while sound := speech.read1(65536):
                yield sound
    print(file=transcript)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", type=Path)
    parser.add_argument("answer", help="output WAV, or - to play raw PCM through a pipe")
    parser.add_argument("--voice", default="", help="use this voice instead of the model default")
    parser.add_argument("--early", action="store_true", help="speak the first English clause as soon as possible")
    args = parser.parse_args()
    try:
        question = hear(args.question.read_bytes())
    except ConnectionRefusedError:
        sys.exit(f"No server answers at {SERVER}. Start `bie serve` in another terminal first, see the README.")
    audio = answer(question, args.voice, args.early, sys.stderr if args.answer == "-" else sys.stdout)
    if args.answer == "-":
        for sound in audio:
            sys.stdout.buffer.write(sound)
            sys.stdout.buffer.flush()
    else:
        # Don't overwrite an existing file if the server refuses the request.
        first = next(audio, None)
        if not first:
            raise RuntimeError("The server returned no sound")
        with wave.open(args.answer, "wb") as out:
            out.setparams((1, 2, 24000, 0, "NONE", ""))
            out.writeframesraw(first)
            for sound in audio:
                out.writeframesraw(sound)


if __name__ == "__main__":
    main()
