"""Answers a spoken question out loud: python assistant.py QUESTION.wav ANSWER.wav [VOICE]

Needs `pip install openai`, and `bie serve` with a language model, --asr and --tts (see the README).
assistant_fast.py does the same without the package, and answers sooner.
"""
import sys

from openai import APIConnectionError, OpenAI

question_file, answer_file, *voice = sys.argv[1:]
bie = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
# The server lists its models in this order.
try:
    chat, ears, mouth = [m.id for m in bie.models.list()]
except APIConnectionError:
    sys.exit("No server answers at 127.0.0.1:8080. Start `bie serve` in another terminal first, see the README.")

with open(question_file, "rb") as recording:
    question = bie.audio.transcriptions.create(model=ears, file=recording).text
print("You:", question)

answer = bie.chat.completions.create(model=chat, max_tokens=200, messages=[
    {"role": "system", "content": "You are a voice assistant. Answer in one short sentence."},
    {"role": "user", "content": question},
]).choices[0].message.content
print("bie:", answer)

with bie.audio.speech.with_streaming_response.create(model=mouth, voice=voice[0] if voice else "", input=answer) as speech:
    speech.stream_to_file(answer_file)
