# VoiceStudio — Chatterbox Hindi Engine

Chatterbox Hindi (engine id `chatterbox-hi`) runs Resemble AI's
[Chatterbox Multilingual V3 Hindi pack](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-hi).
The model has 0.5B parameters. It is a single-language finetune of
Chatterbox Multilingual V3, so it speaks Hindi, and it clones a voice from a
short reference clip. Code and weights are MIT.

Upstream status: Resemble AI retired Chatterbox in August 2026, so it gets no
fixes or support. VoiceStudio pins the package version and both weight
revisions, so the engine keeps producing the same results.

## When to pick it

- You need Hindi or Hinglish speech with an emotion strength you can grade.
- You want a small, fast model as an alternative to VoxCPM2 for Hindi.

Output is 24 kHz mono. The engine does not do voice design: every voice comes
from a reference clip or from the model's built-in voice.

## Requirements

- An NVIDIA GPU with CUDA is recommended. The engine falls back to the CPU,
  which is much slower.
- About 6 GB of disk for the engine's environment, plus 3.3 GB of weights.
- Intel Macs are not supported, because PyTorch 2.8 has no Intel Mac build.

## One-click install

Install it from **Model Catalogue → Chatterbox Hindi**. The installer creates a
venv under `DATA_DIR/engines/chatterbox-hi/` and installs
`chatterbox-tts==0.1.7` into it. That package pins torch 2.6, which has no
kernels for RTX 50-series GPUs. A uv override
(`backend/engines/chatterbox_hi/overrides.txt`) raises torch to 2.8 instead,
the version Resemble's own Hindi demo runs. On a CUDA machine the CUDA 12.8
build is installed.
It also installs `setuptools<81`: the watermark library imports
`pkg_resources`, which setuptools 81 removed. The install's check fails if the
watermarker can't load, so a broken install is caught before the first line.

The first time you synthesize, the engine downloads its weights from Hugging
Face into the shared cache, at pinned revisions:

| Repository | Files | Revision |
|---|---|---|
| `ResembleAI/Chatterbox-Multilingual-hi` | `t3_hi.safetensors`, `s3gen_v3.pt` | `82ca7127…` |
| `ResembleAI/chatterbox` | `ve.pt`, `grapheme_mtl_merged_expanded_v1.json`, `conds.pt` | `5bb1f6ee…` |

## Behaviour notes

- **Language.** The engine accepts Hindi only (`hi`). Hinglish text, Hindi in
  Devanagari with English words in Latin script, goes through the same
  tokenizer. How well it pronounces the English words is unproven.
- **Emotion.** Emotion is graded. `/generate` turns a line's `emotion` and its
  `emo_alpha` (0–1) into Chatterbox's `exaggeration` (0.25–1.5):
  `exaggeration = 0.25 + 1.25 × emo_alpha`. Without an emotion it uses 0.5,
  the model's default. The guidance strength, `cfg_weight`, drops from 0.5
  towards 0.3 as exaggeration rises, following Resemble's advice for
  expressive speech. The engine ignores the text and vector emotion controls
  that IndexTTS2 uses.
- **Seed.** Sampling is random. A request with a seed gives the same take
  again on the same machine. The engine's output is bit-identical. The saved
  file can differ by about −80 dB, because of the app's own post-processing,
  which is far below hearing.
- **Reference clip.** The model reads the first 10 seconds of the clip.
  Prepared voices are cached by the clip's content, so repeating the same
  voice does not prepare it again.
- **Watermark.** By default every file carries Resemble's inaudible Perth
  watermark (`resemble-perth`, MIT). To turn it off, set the Lingo setting
  `chatterbox_watermark` to `false` (`PUT /lingo/settings`). The default
  comes from `config/lingo.json`. Lingo records whether a take is
  watermarked in its `meta.json`.

## Known limits

- Generation stops after 1000 speech tokens, about 40 seconds, so long lines
  are cut off. Keep each line well under 300 characters, as Resemble's demo
  does.
- `chatterbox-tts` has an unpinned Chinese tokenizer download. The engine skips
  it, because it speaks only Hindi.

## Troubleshooting

- **"Chatterbox Hindi is not installed."** Install it from Model Catalogue. If
  an install stopped partway, run it again.
- **It runs on the CPU although you have an NVIDIA GPU.** The engine log says
  `CUDA unusable` and gives the reason. To force a device, set
  `OMNIVOICE_CHATTERBOX_HI_DEVICE` (`cuda` or `cpu`).
- **The first synthesis times out on a slow connection.** Raise
  `OMNIVOICE_CHATTERBOX_HI_RECV_TIMEOUT_S` (default 900 seconds) and try again.
  Downloads resume where they stopped.
