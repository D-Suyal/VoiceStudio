# Lingo: how the whole project works

A guide to the Lingo fork of VoiceStudio: what it is built from, how each part
works (with file and line references), and what is open source, proprietary,
commercially usable or not.

> **Not legal advice.** The licence sections describe what each licence
> *says* and how the code enforces it. Plan step 0.4, the legal review of
> every model record, is **not done yet**. Have a lawyer confirm the "open
> items" list at the end before the audio ships in a paid product.

---

## 1. What the project is

| Layer | What it is | Who wrote it |
|---|---|---|
| **VoiceStudio** (upstream) | An open-source desktop app for TTS, voice cloning, dubbing and dictation. It has an Electron UI ([electron/](../../electron/)) and a Python FastAPI backend ([backend/](../../backend/)) running on your machine. Each TTS engine runs in its own Python environment ("sidecar"). | Palash Debnath and contributors, owned by Yupcha Softwares Pvt Ltd |
| **Lingo fork changes** to upstream files | Small hooks in about 40 upstream files: the commercial-only gate, the VoxCPM2 default, Hindi numbers, trained-voice adapters, and the Chatterbox Hindi engine. | Us |
| **`lingo/` package** | Everything that is ours alone: script runner, emotion map, mastering, evaluation, voice training, GRPO, blind listening test. | Us |
| **Models** (weights) | VoxCPM2, Chatterbox, MOSS-TTS, Whisper, WeSpeaker, DNSMOS and others, downloaded at runtime. They are not in the repo. | Their own authors, under their own licences |
| **Our data** | Teacher recordings, consent files, trained adapters, generated audio. Kept in `%APPDATA%\OmniVoice\lingo\` and your dataset folder, **never in git**. | Us (company asset) |

The goal: ElevenLabs-quality **Hinglish teaching audio** in a consenting
teacher's cloned voice. It runs locally, uses only commercially usable models,
and the voice model can be retrained on our own recordings. Later tracks add
face, expression and gesture animation for a Unity character
([implementation-plan.md](implementation-plan.md)).

### Status of the plan

Tracked item by item, with what each one is waiting on, in
[status.md](status.md).

---

## 2. How the app runs

```
Electron UI  ──HTTP──▶  FastAPI backend (backend/main.py)
                         ├─ /generate            upstream TTS route (+ our adapter and GPU hooks)
                         ├─ /lingo/...           our 42 routes (admin-only)
                         └─ engine registry ─▶ sidecar processes, one Python venv per engine
                                                (VoxCPM2, Chatterbox-hi, MOSS-TTS …)
lingo/ package  ◀── imported by the backend; the trainer runs as a child process
                    in the VoxCPM2 venv and talks back over stdin/stdout JSON
```

- **Lingo is mounted on the backend** at [backend/main.py:859](../../backend/main.py#L859).
  The router package is [backend/api/routers/lingo/](../../backend/api/routers/lingo/).
  Every route needs the admin token:
  [lingo/__init__.py:21](../../backend/api/routers/lingo/__init__.py#L21)
  `APIRouter(prefix="/lingo", ..., dependencies=[Depends(require_admin)])`.
- **Lingo has its own job queue.** It uses its own `TaskManager`
  ([_jobs.py:20](../../backend/api/routers/lingo/_jobs.py#L20)) because
  upstream's single worker would make dubbing wait behind a two-hour training run.
  Progress is streamed at `/lingo/tasks/stream/{id}` and jobs are cancelled at
  `/lingo/tasks/cancel/{id}` ([tasks.py:34](../../backend/api/routers/lingo/tasks.py#L34)).
- **Lingo has its own database.** `lingo.db` is a small SQLite file
  ([lingo/core/db.py](../../lingo/core/db.py)) with these tables:
  - `emotion_refs`
  - `settings`
  - `active_adapters`
  - `listening_sessions`
  - `listening_votes`

  It is kept apart from upstream's database, so upstream migrations never
  collide with ours.
- **Data folders** are set in [lingo/core/paths.py](../../lingo/core/paths.py):
  `data_dir()`, `outputs_dir()`, `models_dir()` and `db_path()`, all under
  `%APPDATA%\OmniVoice\lingo\`.

### The routes

| Area | Routes |
|---|---|
| Status and settings | `GET /lingo/status`, `GET/PUT /lingo/settings` |
| Scripts → audio | `POST /lingo/scripts/validate`, `POST /lingo/scripts/run`, `GET .../outputs`, `GET .../lines/{id}/audio` ([tts.py](../../backend/api/routers/lingo/tts.py)) |
| Emotion clips per voice | `GET/PUT/DELETE /lingo/voices/{voice}/emotion-refs/{emotion}` ([voices.py](../../backend/api/routers/lingo/voices.py)) |
| Quality checkers | `GET /lingo/eval/status`, `POST /lingo/eval/install` ([eval.py](../../backend/api/routers/lingo/eval.py)) |
| Data validation | `POST /lingo/data/check`, `/qc`, `/coverage`, `/takes/{take}/approve`, `/takes/{take}/reject`, `/manifests`, `/manifests/{version}/verify`, `/withdraw` ([data.py](../../backend/api/routers/lingo/data.py), [lingo/validate/](../../lingo/validate/), [data-validation.md](data-validation.md)) |
| Listening test | `POST /lingo/eval/bakeoff` (generate and score), `GET /lingo/eval/bakeoff[/{run_id}]`, `POST /lingo/eval/bakeoff/{run_id}/pack` (listeners' rating pack), `POST /lingo/eval/bakeoff/{run_id}/ratings` (import a listener's results) ([eval.py](../../backend/api/routers/lingo/eval.py), [bakeoff.py](../../lingo/eval/bakeoff.py), [rating_pack.py](../../lingo/eval/rating_pack.py), [listening-test.md](listening-test.md)) |
| English words for IndicF5 | `GET /lingo/hinglish-words`, `PUT/DELETE /lingo/hinglish-words/{word}` ([words.py](../../backend/api/routers/lingo/words.py), [hinglish-words.md](hinglish-words.md)) |
| Training | `POST /lingo/train/{engine}/check`, `POST /lingo/train/{engine}`, `.../runs/{id}/resume`, `.../grpo` ([train.py:78-124](../../backend/api/routers/lingo/train.py#L78)) |
| Adapters and listening | list, activate, deactivate, delete; start a blind test, play A/B audio, vote, verdict ([train.py:144-249](../../backend/api/routers/lingo/train.py#L144)) |

---

## 3. Flow 1: the commercial-only gate

The gate stops anything with a non-commercial or unknown licence from being
downloaded, selected or used.

1. **The switch.** [config/lingo.json](../../config/lingo.json):
   ```json
   {"commercialOnly": true, "defaultTtsEngine": "voxcpm2",
    "blockedTranslationProviders": ["nllb","google","mymemory"],
    "testOnlyModels": {"k2-fsa/OmniVoice": "..."},
    "settings": {"chatterbox_watermark": true, "allow_test_only_models": false}}
   ```
   [lingo_policy.py:55](../../backend/core/lingo_policy.py#L55) `commercial_only()`
   reads it. The `LINGO_COMMERCIAL_ONLY` environment variable can override it.
2. **Licence records.** [backend/config/model_licenses.json](../../backend/config/model_licenses.json)
   has one record per model repo, with its licence string.
3. **Licence string → category.**
   [model_licenses.py:198](../../backend/services/model_licenses.py#L198)
   `license_category()` maps licence words to a category:
   - `mit`, `apache`, `cc-by` → **commercial**
   - `cc-by-nc` → **noncommercial**
   - anything unmapped or missing → **unknown**

   It returns the *most restrictive* category found.
4. **Decision.** [model_acceptance.py:273](../../backend/services/model_acceptance.py#L273):
   ```python
   required = category != "commercial"
   test_only = required and repo_id in lingo_policy.test_only_models()
   blocked = required and lingo_policy.commercial_only() and not (
       test_only and lingo_policy.test_only_switched_on())
   ```
   A blocked model raises `ModelLicenceBlocked`
   ([:61](../../backend/services/model_acceptance.py#L61)). The user can't
   override it by clicking "accept".

   **Test-only exception (2026-12-18).** A model listed in `testOnlyModels`
   (only VoiceStudio TTS, `k2-fsa/OmniVoice`, CC-BY-NC) can be opened on one
   computer for **local comparisons**, never for audio that ships. It stays
   blocked until that computer turns on the Lingo setting:
   ```powershell
   curl.exe -s -X PUT http://127.0.0.1:3900/lingo/settings -H "Content-Type: application/json" `
     -d '{\"allow_test_only_models\": true}'
   ```
   It then needs the ordinary licence acceptance ("Accept licence to use" in
   Settings → Models → TTS), and can be selected like any engine. Lesson script
   runs (`POST /lingo/tts/scripts/run`) still refuse it, because they make the
   audio that ships (`engine_test_only()`). Turning the setting off blocks it
   again, whether or not its licence was accepted.
5. **Engines with no record fail closed.** An engine with no licence record is
   blocked ([:443](../../backend/services/model_acceptance.py#L443),
   `reason="no_licence_record"`).
   [`engine_blocked()` :449](../../backend/services/model_acceptance.py#L449)
   is the yes/no check that the rest of the app uses.
6. **Where the check applies:**
   - **Engine list:** blocked engines are hidden
     ([tts_backend.py:4587](../../backend/services/tts_backend.py#L4587)).
   - **Default engine:** VoxCPM2
     ([tts_backend.py:5026](../../backend/services/tts_backend.py#L5026)).
   - **Translation:** NLLB, Google and MyMemory are refused
     ([translation_engines.py:364](../../backend/services/translation_engines.py#L364)).
     Dubbing falls back to Argos instead of Google
     ([dub_translate.py:505](../../backend/api/routers/dub_translate.py#L505)).
   - **OmniVoice GGUF:** the offer is never shown
     ([gpu_offer.py:65](../../backend/engines/omnivoice_gguf/gpu_offer.py#L65)).
   - **Electron notice:** shows only engines the policy allows
     ([engine-notice.tsx:112](../../electron/src/renderer/src/components/engine-notice.tsx#L112)).
   - **Quality-check models** (Whisper and WeSpeaker) go through the same gate
     before they download ([scorers.py:102](../../lingo/eval/scorers.py#L102)).

> **Important limitation.** The gate trusts the licence *string* in the record.
> All 77 records still say `"review_status": "unreviewed"` and
> `"commercial_use": false`. VoxCPM2 passes because its record says
> `apache-2.0`, not because a lawyer has read it. That legal review is plan
> step 0.4.

---

## 4. Flow 2: script → finished audio

A **script** is a JSON file of lines. Each line has text, an emotion, an
intensity and a seed (schema: [lingo/schemas/script.schema.json](../../lingo/schemas/script.schema.json)).
`POST /lingo/scripts/run` starts the run.

1. **Parse.** [lingo/tts/script.py:63](../../lingo/tts/script.py#L63) `parse()`.
   Every line gets a stable default seed from its ids (`default_seed`, :57), so
   a take can be reproduced.
2. **Numbers.** Hindi numbers are spoken as words: lakh and crore, ₹ and
   paise, dates, times and percentages. This is done by
   [backend/services/number_words_hi.py](../../backend/services/number_words_hi.py)
   (for example `cardinal()` :90 and `money()` :142).
   - It is registered as `"hi"` at
     [text_normalization.py:981](../../backend/services/text_normalization.py#L981).
   - "hinglish" maps to `"hi"` at
     [:88](../../backend/services/text_normalization.py#L88).
   - A script can set `numbers: "en"` to read numbers in English instead.
   - **IndicF5 only:** it reads only Indian scripts, so every English word is
     replaced by its Devanagari spelling (fractions → फ्रैक्शन्स) from a
     reviewed word list, with spelling rules for new words; unreviewed words
     are listed in `meta.json` ([lingo/tts/hinglish.py](../../lingo/tts/hinglish.py),
     [hinglish-words.md](hinglish-words.md)).
3. **Emotion.** [lingo/taxonomies/emotion_map.v1.json](../../lingo/taxonomies/emotion_map.v1.json)
   turns our 8 emotions into what each engine understands. For VoxCPM2 that is
   a written direction such as `"warm, encouraging tone"`.
   - If the voice has a recorded clip in that emotion
     ([lingo/tts/emotion_refs.py](../../lingo/tts/emotion_refs.py)), the clip
     is used instead (`reference_first`). VoxCPM2 then copies that clip's
     delivery.
   - A trained adapter uses the direction wording it was trained with
     (`_adapter_direction`, [runner.py:174](../../lingo/tts/runner.py#L174)).
4. **Build the request.** [runner.py:103](../../lingo/tts/runner.py#L103)
   `build_form()` builds the same form the app's own `/generate` route takes:
   - engine, voice profile and `language=Hindi`;
   - emotion and seed;
   - `effect_preset=raw` and `wav_bits=24`;
   - `adapter`, if a trained voice is active.

   So **Lingo reuses upstream's generation path** instead of copying it.
5. **`/generate` hooks** in [generation.py](../../backend/api/routers/generation.py):
   - `adapter` form field ([:2107](../../backend/api/routers/generation.py#L2107)).
   - `_resolve_adapter` ([:1557](../../backend/api/routers/generation.py#L1557))
     finds the adapter's folder through the registry.
   - The GPU guard ([:2164](../../backend/api/routers/generation.py#L2164))
     returns 409 while a voice is training, so the 16 GB card is never
     double-booked.
   - The VoxCPM2 sidecar applies the adapter on each request:
     [voxcpm2_subprocess/main.py:243](../../backend/engines/voxcpm2_subprocess/main.py#L243)
     `_model_for()` loads the LoRA weights, or unloads them when no adapter is
     given.
6. **Best of 3.** [runner.py:249](../../lingo/tts/runner.py#L249) `_best_take()`:
   - Generates 3 takes with seeds `seed + (n−1)·7919`.
   - Scores each take: Whisper error rate, voice similarity, prosody and DNSMOS.
   - Keeps the winner chosen by `gate.best_take`
     ([gate.py:103](../../lingo/eval/gate.py#L103)). Every take's scores go
     into `meta.json`.
7. **Mastering.** [lingo/tts/mastering.py:109](../../lingo/tts/mastering.py#L109)
   `master()` runs ffmpeg loudness passes until the file is at −16 LUFS ±0.5,
   with true peak at or below −1 dBTP, at 48 kHz and 24-bit. It retries up to
   4 times and fails loudly if it can't reach that.
8. **Save.** The result is written to
   `%APPDATA%\OmniVoice\lingo\outputs\<script>\<line>\audio.wav` plus
   `meta.json`, with an atomic write (`_write_atomic`, :204).

---

## 5. Flow 3: training a teacher's voice (VoxCPM2 LoRA)

Full details are in [voice-training.md](voice-training.md). Here is the path
through the code, starting at `POST /lingo/train/voxcpm2` →
[voxcpm_lora.py:250](../../lingo/train/voxcpm_lora.py#L250) `run()`.

| Step | What happens | Code |
|---|---|---|
| 1. Check | Dataset folder has `speaker.json`, `consent.json` and the script. Consent must cover voice, model training and commercial use of outputs. Lines must be 1–20 s at ≥16 kHz with no clipping. At least 20 lines and 3 minutes are needed (10+ recommended) | [dataset.py:33](../../lingo/train/dataset.py#L33) `REQUIRED_CONSENT`, `check()` :160 |
| 2. Claim the GPU | One holder at a time; `/generate` returns 409 meanwhile | [gpu.py](../../lingo/train/gpu.py) |
| 3. Clean | Trim silence, level to −20 LUFS. **Exclude** lines with Whisper error > 0.25, DNSMOS < 3.0 or speaker similarity < 0.6. Fails if more than 40% are excluded | [clean.py:34-42](../../lingo/train/clean.py#L34), `run()` :100 |
| 4. Manifests | Train/validation split. Each line's text gets its emotion direction. 40% of lines get a same-emotion reference clip. Content-hashed | [dataset.py:274](../../lingo/train/dataset.py#L274) `write_manifests()` |
| 5. Trainer | A child process in the **VoxCPM2 venv**: LoRA r 32 on the LM and DiT, base model frozen in bf16, batch 2 × 8 accumulation | [voxcpm_lora.py:48](../../lingo/train/voxcpm_lora.py#L48), sidecar [train.py:68](../../lingo/sidecars/train_voxcpm/train.py#L68) |
| 6. Talk back | The trainer prints JSON events and asks the app to score audio through `Channel.request` | [common.py:31](../../lingo/sidecars/train_voxcpm/common.py#L31), [jobrun.py:142](../../lingo/train/jobrun.py#L142) `drive()` |
| 7. Evaluate | The untrained model cloning the voice (baseline) and every checkpoint each read 32 held-out lines from [eval_set.v1.json](../../lingo/train/eval_set.v1.json). Scores: error rate, similarity, DNSMOS, prosody | [jobrun.py:77](../../lingo/train/jobrun.py#L77) `Bridge`, [scorers.py:192](../../lingo/eval/scorers.py#L192) `score()` |
| 8. Early stop | Stop after 2 checkpoints without improvement, but never before step 40 (LoRA) and not while the voice match is still below the baseline's and rising | [jobrun.py:30](../../lingo/train/jobrun.py#L30) `PATIENCE`, `keep_going()` :60 |
| 9. Choose | Keep the best checkpoint that is **no worse than the baseline** within tolerances: error rate +0.02, fail rate +0.04, similarity −0.01, DNSMOS −0.15, prosody −0.05 | [gate.py:18](../../lingo/eval/gate.py#L18) `TOLERANCE`, [jobrun.py:58](../../lingo/train/jobrun.py#L58) `choose()` |
| 10. Register | `<voice>/vNNN/` with the weights, a model card (base model and licence, data hash, scores) and before/after listening clips | [registry.py:102](../../lingo/train/registry.py#L102) |
| 11. Release | GPU freed, scorers unloaded | — |

**Crash-safe.** `POST .../runs/{id}/resume`
([voxcpm_lora.py:323](../../lingo/train/voxcpm_lora.py#L323)) continues from
the last saved state.

**Activation needs two things**
([registry.py:150](../../lingo/train/registry.py#L150) `activation_problems()`):

1. the automatic gate passed;
2. a **blind A/B listening test** passed: at least 16 votes, with "after"
   preferred at least half the time
   ([listening.py:25](../../lingo/eval/listening.py#L25)).

The listener never knows which side is which. The vote endpoint doesn't reveal
the running tally.

### GRPO (second stage, optional)

`POST /lingo/train/voxcpm2/grpo` → [voxcpm_grpo.py:63](../../lingo/train/voxcpm_grpo.py#L63).
This is reinforcement learning on top of a LoRA that already passed. It uses
Flow-GRPO on VoxCPM2's flow-matching sampler.

- **Generate a group.** For each prompt it makes 4 takes. A random-noise step
  in a 2-step window of the sampler (`sde_sigma` / `Recorder`,
  [common.py:168-233](../../lingo/sidecars/train_voxcpm/common.py#L168))
  makes the takes differ and lets their probability be measured.
- **Score.** Each take gets a reward: words + sanity + prosody + 0.5·voice +
  0.3·sound quality ([gate.py:20](../../lingo/eval/gate.py#L20)).
- **Learn.** Takes are compared within their group
  (`advantages()`, [gate.py:87](../../lingo/eval/gate.py#L87)). The model is
  nudged toward the better ones, with a KL penalty (β 0.04) that keeps it close
  to the starting adapter ([grpo.py:60](../../lingo/sidecars/train_voxcpm/grpo.py#L60)).
- **Settings:** [voxcpm_grpo.py:32](../../lingo/train/voxcpm_grpo.py#L32).
  The default is 120 steps, about 2.5 hours on the RTX 5060 Ti.
- **Release:** the result is registered as a new version and also needs the
  listening test before it can be activated.

### The quality checkers (`lingo/eval/`)

| File | What it measures |
|---|---|
| [text.py](../../lingo/eval/text.py) | Error rate on a **romanised skeleton**. Devanagari and Latin spellings of the same Hinglish word count as equal (`romanise` :63, `error_rate` :121) |
| [signal.py](../../lingo/eval/signal.py) | Loudness (LUFS), pitch (YIN), speech start/end, clipping, prosody match against the teacher's own range per emotion |
| [dnsmos.py](../../lingo/eval/dnsmos.py) | Microsoft DNSMOS P.835 (signal, background and overall quality, 1–5). The ONNX file is pinned by commit, size and hash (:24-28) |
| [scorers.py](../../lingo/eval/scorers.py) | Loads Whisper large-v3 (transcription) and WeSpeaker ResNet34 (voice similarity) and combines everything into one score |
| [gate.py](../../lingo/eval/gate.py) | Summaries, the baseline comparison, ranking, GRPO rewards, best take |
| [listening.py](../../lingo/eval/listening.py) | Blind A/B sessions and the verdict |

**Measured on this PC** (synthetic voice, real models):

- **Cleaning:** 48 lines in about 70 s.
- **LoRA:** 11.8 GB peak; 10 steps took 7 minutes. The gate correctly refused
  a bad checkpoint.
- **GRPO:** 8.4 GB peak, about 65 s per step.

---

## 6. What is open source, what is proprietary

| Thing | Type | Licence |
|---|---|---|
| VoiceStudio app (backend, Electron, CLI) | Open source | **AGPL-3.0-only** ([LICENSE](../../LICENSE), [LICENSE-NOTICE.md](../../LICENSE-NOTICE.md)) |
| Our fork changes + `lingo/` package | Open source **by obligation**: they modify an AGPL program and run inside it, so they are AGPL too | AGPL-3.0 |
| `omnivoice/` Python package (bundled) | Open source | Apache-2.0 |
| Electron parts adapted from T3 Code | Open source | MIT ([electron/T3CODE-LICENSE.txt](../../electron/T3CODE-LICENSE.txt)) |
| Training code adapted from VoxCPM 2.0.3 | Open source | Apache-2.0. The notice is kept in [common.py](../../lingo/sidecars/train_voxcpm/common.py) |
| Libraries: PyTorch, FastAPI, faster-whisper, CTranslate2, onnxruntime, pyannote.audio, huggingface_hub, Electron, React… | Open source | Mostly MIT / BSD / Apache |
| ffmpeg (downloaded on first run from a pinned `zackees/ffmpeg_bins` commit, [media_tools.py:29](../../backend/services/media_tools.py#L29)) | Open source | **LGPL or GPL, depending on the build. Not yet verified** |
| **VoiceStudio Pro** features and licence client | **Proprietary**. Not in this repo (a test, `tests/test_oss_has_no_licence_client.py`, checks this) | Paid, from Yupcha |
| **VoiceStudio Cloud** account and sync | **Proprietary service**, off by default | Their terms |
| **Supermetry** analytics and failure reports | **Proprietary service**, opt-in, off by default | Their terms |
| NVIDIA driver, CUDA, cuDNN (inside the torch wheels) | **Proprietary**, free to use | NVIDIA EULA |
| Audio2Face-3D (planned, Track 2) | **Not open source**, but allows commercial use | NVIDIA Open Model License |
| Our recordings, consent forms, trained adapters, generated audio | **Company property**, never in git | Ours (subject to teacher consent) |

### What the AGPL means for us

The app's code licence is separate from the audio it produces. The AGPL
covers the **program**, not its **output**.

| What we do | Obligation |
|---|---|
| Run the fork on company PCs to make audio files, then put those files in our app | **None.** Audio output isn't covered, and our Unity/mobile app stays closed-source |
| Give the modified desktop app (installer) to anyone outside the company, such as freelancers or teachers at home | We must give them the source of our fork under the AGPL |
| Run the fork on a server that our app's users reach over the network (live TTS for students) | AGPL §13: we must offer those users the source of our modified version. **Or** buy the commercial licence from Yupcha (hi@voicestudio.sh) |
| Embed VoiceStudio code inside our closed-source app | Not allowed under the AGPL. Needs the commercial licence |
| Ship our trained LoRA adapter files | These are model weights derived from VoxCPM2, not AGPL code. Follow Apache-2.0 (keep the notice), plus our consent terms with the teacher |

**The safe pattern today:** the fork is an **internal production tool**. Only
the finished audio (and later the animation files) leaves the building.

---

## 7. Models: commercial or not

**What the gate does today.** "Allowed" means the licence word maps to
commercial, so the gate lets it through. It does **not** mean the licence has
been legally reviewed (plan 0.4).

### Used by Lingo now

| Model | Used for | Licence | Gate | Notes |
|---|---|---|---|---|
| **VoxCPM2** (`openbmb/VoxCPM2`) | Main TTS engine and the base for our voice training | Apache-2.0 | Allowed | Keep the notice. Model card records the base licence ([voxcpm_lora.py:57](../../lingo/train/voxcpm_lora.py#L57)) |
| **Chatterbox** + Multilingual Hindi pack (Resemble AI) | Alternative Hindi TTS (`chatterbox-hi`) | MIT | Allowed | Adds an inaudible **Perth watermark**. Lingo keeps it on (`chatterbox_watermark: true`) |
| **MOSS-TTS v1.5** + Audio Tokenizer | Alternative TTS | Apache-2.0 | Allowed | — |
| **faster-whisper large-v3** (Systran conversion of OpenAI Whisper) | Quality check only (transcribes our audio) | MIT (original Whisper: MIT/Apache) | Allowed | Output never shipped |
| **WeSpeaker ResNet34** (`pyannote/wespeaker-voxceleb-resnet34-LM`) | Quality check only (voice similarity) | CC-BY-4.0 | Allowed | **Needs attribution.** Trained on VoxCeleb (YouTube audio): ask the lawyer about this, though risk is low because it is only a measuring tool |
| **IndicWav2Vec Hindi** (`ai4bharat/indicwav2vec-hindi`) | Word timings only (forced alignment of known text, [align.py](../../lingo/data/align.py)) | Apache-2.0 | Allowed | Keep the notice. Gated (accept on huggingface.co). Training-data terms not assessed. Its transcripts are never used |
| **DNSMOS P.835** (Microsoft DNS-Challenge) | Quality check only (audio quality) | MIT code / CC-BY-4.0 | Not in the registry, pinned in code | Attribution |
| pyannote diarization and segmentation | Upstream dubbing features | MIT | Allowed | — |
| Argos Translate | Dubbing translation fallback | MIT (models vary) | — | Check each language model before use |

### Blocked by the gate (non-commercial or unclear)

| Model | Why |
|---|---|
| **OmniVoice** (upstream's default!) and OmniVoice-GGUF | CC-BY-NC |
| **NLLB** translation | CC-BY-NC-4.0 |
| OuteTTS | CC-BY-NC-SA |
| Drama-3 | Fish Audio community licence (non-commercial) |
| pocket-tts sherpa conversion | Marked non-commercial |
| IndexTTS-2.5, higgs tokenizer, SenseVoice, HTDemucs, several MLX conversions | Licence `other` or `NOASSERTION` → unknown → blocked |
| Google / MyMemory translation | Cloud services, removed by policy |

### Rejected during design (never added)

| Model | Why |
|---|---|
| UTMOSv2 / UTMOS22 | Weights are non-commercial. We use DNSMOS instead |
| emotion2vec | Non-commercial |

### Planned, licence still to check

| Model or tool | Licence and status |
|---|---|
| IndicF5 | Now added: MIT weights (gated; clone only voices with permission), run on MIT `f5-tts`. Training-data terms (Rasa, IndicTTS, LIMMITS, IndicVoices-R) still to check |
| Audio2Face-3D | NVIDIA Open Model License; needs a Notice file |
| MuRIL / IndicBERT, XLS-R | Speech and text encoders for later tracks; licences to check |
| FreeMoCap (AGPL) and Blender (GPL) | Fine as separate internal tools, never bundled |
| Rhubarb (MIT), DiffuseStyleGesture (MIT code, its weights not used) | Code licences fine as noted |

---

## 8. Other legal points beyond the licences

1. **Teacher consent.** Cloning a real person's voice needs their written
   consent. It must cover the voice, model training and commercial use of
   outputs, plus a way to withdraw. The code refuses to train without
   `consent.json` covering those three ([dataset.py:33](../../lingo/train/dataset.py#L33)),
   **but the code can't check that the form itself is legally valid.** Have a
   lawyer draft it (India: DPDP Act 2023 applies to voice data).
2. **Withdrawal.** If a teacher withdraws, delete their recordings and every
   adapter trained on them (`DELETE /lingo/adapters/voxcpm2/{voice}/{version}`).
3. **Native-speaker review** of recording-kit sets 2 and 3 before recording.
4. **Attribution file.** When the product ships, include a notices page with:
   - the Apache-2.0 notices (VoxCPM2, MOSS),
   - the CC-BY credits (WeSpeaker, DNSMOS),
   - MIT notices where we distribute code.

---

## 9. Open items before commercial launch

| # | Item | Owner |
|---|---|---|
| 1 | Legal review of every licence record we use. Set `review_status` to reviewed and `commercial_use: true` (plan 0.4) | Lawyer + us |
| 2 | Decide how the fork is used: internal tool only, publish our fork's source, or buy Yupcha's commercial licence | Management |
| 3 | Verify the ffmpeg build's licence (LGPL vs GPL). This only matters if we redistribute ffmpeg | Us |
| 4 | Teacher consent form, checked by a lawyer. It should cover keeping recordings in Google Drive, where teachers record through their kits ([voice-training.md § 2](voice-training.md#2-record)) | Lawyer |
| 5 | IndicF5 training-data terms (Rasa, IndicTTS, LIMMITS, IndicVoices-R) | Lawyer |
| 6 | Attribution / notices page for the shipped app | Us |

---

## 10. Where to read next

| Document | What it covers |
|---|---|
| [requirements.md](requirements.md) | What the company asked for |
| [implementation-plan.md](implementation-plan.md) | All 8 tracks |
| [data-spec.md](data-spec.md) | Recording and dataset format |
| [director.md](director.md) | Plain text in: punctuation, emotion and pauses (the main goal) |
| [voice-training.md](voice-training.md) | Training in depth |
| [testing-guide.md](testing-guide.md) | Step-by-step manual tests |
| [recording-kit/](recording-kit/) | 480 lines to record, in 3 sets |
| Tests in [tests/lingo/](../../tests/lingo/) | 226 tests. Run with `uv run --no-sync pytest tests/lingo -p no:randomly -n0` |
