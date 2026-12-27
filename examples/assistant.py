"""Answers a spoken question out loud: python assistant.py QUESTION.wav ANSWER.wav

Needs `pip install openai`, and `bie serve` with a language model, --asr and --tts (see the README).
"""
import sys

from openai import OpenAI

question_file, answer_file = sys.argv[1:]
bie = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
# The server lists its models in this order.
chat, ears, mouth = [m.id for m in bie.models.list()]

with open(question_file, "rb") as recording:
    question = bie.audio.transcriptions.create(model=ears, file=recording).text
print("You:", question)

answer = bie.chat.completions.create(model=chat, messages=[
    {"role": "system", "content": "You are a voice assistant. Answer in one short sentence."},
    {"role": "user", "content": question},
]).choices[0].message.content
print("bie:", answer)

with bie.audio.speech.with_streaming_response.create(model=mouth, voice="ryan", input=answer) as speech:
    speech.stream_to_file(answer_file)
