# VoiceStudio — IndicF5 Engine

IndicF5 (engine id `indicf5`) runs AI4Bharat's
[IndicF5](https://huggingface.co/ai4bharat/IndicF5). It is an F5-TTS
flow-matching model trained on 1,417 hours of speech in 11 Indian languages:

- Assamese
- Bengali
- Gujarati
- Hindi
- Kannada
- Malayalam
- Marathi
- Odia
- Punjabi
- Tamil
- Telugu

It clones a voice from a short reference clip and its transcript. The model
card declares the weights MIT.

## When to pick it

- You need Hindi or another Indian language in a cloned voice.
- You want the delivery to follow the reference clip closely. IndicF5 copies
  the clip's pace, pitch and mood, so a clip recorded in an emotion gives
  speech in that emotion.

Output is 24 kHz mono. The engine does not do voice design and has no
built-in voice: every request needs a reference clip.

## Before you install

The weights are **gated** on Hugging Face.

1. Log in at huggingface.co.
2. Open the model page and accept its terms. They allow cloning only voices
   you have explicit permission for.
3. Add a **Read** token in **Settings → Credentials**.

Without these, the first synthesis fails with a gated-model error.

## Requirements

- **GPU.** An NVIDIA GPU with CUDA is recommended. The engine falls back to the
  CPU, which is much slower.
- **Disk.** About 7 GB for the engine's environment, plus 1.4 GB of weights.
- **Intel Macs** are not supported, because PyTorch 2.8 has no Intel Mac build.

## One-click install

Install it from **Model Catalogue → IndicF5**.

The installer creates a venv under `DATA_DIR/engines/indicf5/` and installs
`f5-tts==0.3.4` from PyPI (MIT). It also installs torch 2.8; on a CUDA machine
that is the CUDA 12.8 build, which RTX 50-series GPUs need.

IndicF5's model card loads the model with `trust_remote_code`, using a copy of
F5-TTS that carries no licence file. VoiceStudio runs neither. Instead it:

- builds the same network with the MIT `f5-tts` package (its model code matches
  the code IndicF5 was trained with), and
- loads the weights directly.

No code from the model repository runs.

The first time you synthesize, the engine downloads two files from Hugging
Face into the shared cache, at a pinned revision:

| Repository | Files | Revision |
|---|---|---|
| `ai4bharat/IndicF5` | `model.safetensors`, `checkpoints/vocab.txt` | `fb652a96…` |

`model.safetensors` also holds the weights of the
[Vocos](https://huggingface.co/charactr/vocos-mel-24khz) vocoder (MIT). The
vocoder's small configuration ships inside the engine, so nothing else is
downloaded.

## Behaviour notes

- **Reference transcript.** IndicF5 needs the exact words spoken in the
  reference clip.
  - The voice's stored transcript is used.
  - If the voice has none, `/generate` transcribes the clip with your
    transcription engine first.
  - If there is still no transcript, the engine refuses the request instead of
    downloading another speech recognizer.
- **Reference length.** Clips of up to 15 seconds are accepted; 5–12 seconds
  works best. Longer clips are refused. F5-TTS would otherwise cut the audio
  but keep the whole transcript, and that mismatch garbles the start of every
  take.
- **Emotion.** There is no emotion control of its own. In Lingo, a line gets
  its emotion from the voice's clip recorded in that emotion
  (`lingo/taxonomies/emotion_map.v1.json`, see
  [docs/lingo/emotion-clips.md](../lingo/emotion-clips.md)).
- **Quality controls.**
  - `num_step` (8–64, default 32) sets the flow-matching steps.
  - `guidance_scale` (0.5–5, default 2) sets the classifier-free guidance.
  - `speed` (0.5–2, default 1) sets the speaking rate.
- **Level.** F5-TTS copies the loudness of the reference clip. When a loud
  clip makes a take overshoot full scale, the whole take is turned down to
  −0.5 dBFS instead of being clipped.
- **Pauses.** Pauses longer than a second are shortened to one second, as
  IndicF5's own wrapper does.
- **Seed.** A request with a seed gives the same take again on the same
  machine.
- **Long text.** F5-TTS splits text at `. , ; : ! ?` into pieces that fit its
  window and joins them with a short crossfade. The Hindi full stop `।` is not
  a split point, so very long Hindi sentences split only at commas.

## Known limits

- **English words in Latin script.** IndicF5 was trained on Indian scripts and
  mispronounces English written in Latin letters: in testing, "fractions" came
  out as "फर्चांच". Lingo therefore gives IndicF5 every English word in
  Devanagari, as Indian teachers say it ([hinglish-words.md](../lingo/hinglish-words.md)),
  and the same lines were then read correctly. Outside Lingo (plain
  `/generate`), write English words in Devanagari yourself.
- **Speed.** On an RTX 5060 Ti a 4-second line takes about 2.3 seconds, with
  3 GB of GPU memory. The first line after a start also loads the model.

## Licences

- **Weights.** MIT, according to the model card. The model card asks you to
  clone only voices you have permission for.
- **Training data.** IndicF5 was trained on Rasa, IndicTTS, LIMMITS and
  IndicVoices-R. Their terms are not assessed in the licence record
  (`backend/config/model_licenses.json`). Review them before commercial use.
- **Code.** `f5-tts` and `vocos` are MIT.

## Troubleshooting

- **"IndicF5 is not installed."** Install it from Model Catalogue. If an
  install stopped partway, run it again.
- **A gated-model or 401/403 error on the first synthesis.** Accept the terms on
  the model page and check the token in Settings → Credentials.
- **"needs the exact words spoken in the reference clip."** Add the clip's
  transcript to the voice.
- **It runs on the CPU although you have an NVIDIA GPU.** The engine log says
  `CUDA unusable` and gives the reason. To force a device, set
  `OMNIVOICE_INDICF5_DEVICE` (`cuda` or `cpu`).
- **The first synthesis times out on a slow connection.** Raise
  `OMNIVOICE_INDICF5_RECV_TIMEOUT_S` (default 900 seconds) and try again.
  Downloads resume where they stopped.
