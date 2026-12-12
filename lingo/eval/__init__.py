"""Automatic quality checks for recordings and generated takes.

Three things are measured, as current TTS evaluation does
(docs/lingo/voice-training.md → How quality is checked):

* the words: Whisper large-v3 transcribes the audio and the transcript is
  compared with the text (``text``);
* the voice: WeSpeaker embeddings compared with the teacher's (``scorers``);
* the sound: DNSMOS P.835 (``dnsmos``), plus signal checks: silence, clipping,
  length, loudness and the pitch and energy movement that carries emotion
  (``signal``).

``gate`` turns those scores into decisions: which checkpoint to keep, whether
an adapter beats what the voice had before, and the rewards GRPO trains on.
"""
