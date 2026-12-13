# Lingo: implementation plan

## Context

Our company app needs ElevenLabs-quality **Hinglish teaching audio** in cloned
voices of consenting teachers. Every audio file also needs animation data for a
**Unity** character with an **ARKit 52** face rig:

- lip-sync blendshapes,
- emotion-driven expression,
- eye, brow and head motion,
- hand and body gestures.

Everything runs locally and has to be safe to use commercially. Every model must
also be retrainable on our own recorded data, from inside the desktop app.

Decisions so far are recorded in `docs/lingo/requirements.md` and
`docs/lingo/data-spec.md`.

- **Engines:** VoxCPM2 is the main engine. IndicF5, Chatterbox (Hindi) and
  MOSS-TTS v1.5 are the alternatives.
- **Face:** Audio2Face-3D is the ready-made face model.
- **Gestures:** a gesture library first, then a trained model.
- **Data:** recorded with an iPhone plus 2–3 cameras.

This planning round added four decisions:

1. **Face model:** build our own model **and** an NVIDIA fine-tune, then compare
   them.
2. **Tools:** data preparation, validation, labelling and training all live
   **in the app**.
3. **MOSS-TTS:** it must support emotion.
4. **Numbers:** each script chooses how numbers are read, Hindi words or English
   words. The default is Hindi.

The plan has 8 tracks. Data preparation and data validation are separate tracks.

---

## Architecture: where the code goes

The design aim is that **upstream VoiceStudio updates stay easy to merge**. Our
code lives in new folders; upstream files change only at small, listed points.

| Area | Location | Notes |
|---|---|---|
| Lingo core (Python) | `lingo/` at the repo root (new package) | Subpackages `core`, `tts`, `face`, `expression`, `data`, `validate`, `train`, `export` |
| Schemas and taxonomies | `lingo/schemas/*.schema.json`, `lingo/taxonomies/*.json` | Copied into each dataset |
| Backend API | `backend/api/routers/lingo/` (package router) | One import in `backend/main.py`, using the same pattern as `backend/api/routers/setup/__init__.py` |
| Background jobs | Our own `TaskManager()` instance, plus our own `/lingo/tasks/stream` and `/lingo/tasks/cancel` | The global queue (`backend/core/tasks.py:107`, started at `main.py:1229`) has a single worker; long jobs there would block dubbing |
| Storage | `DATA_DIR/lingo/` (outputs, models, `lingo.db`) and a dataset root configured in the app | `lingo.db` is a separate SQLite file. A fork-only Alembic migration would collide with upstream's next one |
| New TTS engines | `backend/engines/indicf5/`, `backend/engines/chatterbox_hi/` | Follow the `backend/engines/moss_tts_v15/` pattern |
| Heavy tools in their own environments | `lingo/sidecars/{a2f,freemocap,train_*}` installed under `DATA_DIR/engines/lingo-*` | Use `SubprocessBackend` (`backend/services/subprocess_backend.py:414`) for persistent workers and `spawn_owned` (`backend/core/contained_subprocess.py:405`) for one-off tools |
| App UI | `electron/src/renderer/src/features/lingo/` and `lib/api/lingo.ts` | Template: `features/tools/sound-effects.tsx` with `lib/api/sfx.ts` |
| Unity importer | `unity/com.lingo.importer/` (Unity package) | Editor importer that turns a bundle into animation clips |

**Upstream files we touch (keep this list short):**

- `backend/main.py`: one line.
- `services/tts_backend.py`: registry entries for 2 engines.
- `services/sidecar_install.py`: install recipes for 2 engines.
- `config/models.yaml` and `config/model_licenses.json`.
- `services/model_acceptance.py`: the commercial-only policy hook.
- `services/translation_engines.py`.
- `services/text_normalization.py`: register Hindi.
- MOSS sidecar: emotion and seed support.
- App navigation: `routes/index.ts` and `components/app-shell/workspace-menu.tsx`.
- The 21 locale files.
- Test bookkeeping: `docs/STRUCTURE.md` counts and the `tests/fixtures/api_routes.txt` route snapshot.

---

## Track 0: Foundation

1. **Commercial-only policy.** Add a `LINGO_COMMERCIAL_ONLY` setting, on by
   default in our fork.
   - `model_acceptance._evaluate` (`services/model_acceptance.py:242`) refuses
     every licence category except "commercial". Acceptance cannot override it,
     and an engine with no licence record is also refused.
   - Blocked engines are hidden in `list_backends()` (`tts_backend.py:4579`) and
     rejected by `/engines/select` (`api/routers/engines.py:1119`).
   - This one gate already covers text-to-speech, transcription,
     speaker diarization and NLLB.
2. **Translation.** Remove `nllb`, `google` and `mymemory` from the registry in
   `services/translation_engines.py:54`. Change the default `"google"` at
   `api/routers/dub_translate.py:503`.
3. **VoxCPM2 as default, with the smallest change.**
   - The Lingo first-run sets the saved preference `tts_backend=voxcpm2` and
     starts `POST /engines/sidecar/voxcpm2/install`.
   - `components/engine-notice.tsx:112` (renderer) prefers an engine the policy
     allows.
   - The OmniVoice GGUF offer (`engines/omnivoice_gguf/gpu_offer.py`) is turned
     off.
   - The upstream default `"omnivoice"` (`tts_backend.py:5019`) stays in code,
     so about 20 upstream tests don't have to change. The policy blocks it at
     runtime anyway.
4. **Licence records.** After legal review, mark the selected records as
   reviewed and commercial in `model_licenses.json`. This covers VoxCPM2,
   IndicF5, Chatterbox and its Hindi pack, MOSS v1.5 with its tokenizer, the
   Whisper builds we use, Audio2Face-3D v3.0, and every encoder added later.
5. **Scaffolding.**
   - The `lingo/` package, `lingo.db`, our own task manager, and the package
     router.
   - Schemas and taxonomies from data-spec §5–§6, including
     `emotion_map.v1.json` (see Track 1.3).
   - CI hooks, see Verification.

**Done when:** blocked models can't be selected or downloaded; VoxCPM2 is the
default after Lingo setup; the CI test suites pass.

---

## Track 1: Text-to-speech (TTS)

1. **Hindi and Hinglish normaliser.**
   - New `services/number_words_hi.py`, modelled on `number_words_ur.py` (which
     already does lakh and crore grouping).
   - Register it as `"hi"` in `_NATIVE_VERBALIZERS`
     (`text_normalization.py:974`), and add "hindi" and "hinglish" to
     `_FULL_NAME_TO_CODE` (`:83`).
   - Extend `_numbers_to_words_native` (`:986`) to handle ₹, Rs and paise;
     dates; times; and %.
   - Each script chooses `numbers: "hi" | "en"`, with Hindi as the default. In
     English mode, digits use the English verbaliser while the Devanagari text
     is left untouched.
2. **Script runner.**
   - A `lingo.tts.runner` job takes `script.json` and calls the existing
     `/generate` path once per line (`api/routers/generation.py:2049`). It
     passes `engine`, `profile_id`, `language=hi`, `emotion`, `seed`,
     `effect_preset=raw` and `wav_bits=24`.
   - Each result is copied into `DATA_DIR/lingo/outputs/<project>/<line>/audio.wav`.
     Upstream keeps only the latest 200 takes (`DEFAULT_HISTORY_CAP`), so we
     can't leave files there.
   - Single lines can be regenerated, and the seed is recorded for every line.
3. **Per-sentence emotion.** `emotion_map.v1.json` maps each of our 8 emotions to
   what each engine understands:

   | Engine | How emotion gets in |
   |---|---|
   | VoxCPM2 | Control phrase passed through `apply_span_emotion` (`services/expression.py:60`) |
   | Chatterbox | `exaggeration` / `cfg` values |
   | IndicF5 | A **reference clip in that emotion** |
   | MOSS-TTS | Track 1.5 |

   Every teacher voice stores **one reference clip per emotion** in `lingo.db`.
   Directed recording sessions produce these clips automatically.
4. **Mastering.**
   - Add a loudness preset of −16 LUFS and −1 dBTP next to the ffmpeg
     `loudnorm` presets (`services/longform_render.py:629`), using two passes.
   - Output is resampled to 48 kHz at 24-bit.
   - Measured values are written to `meta.json`.
5. **MOSS-TTS emotion and seed.** First, a short investigation: does MOSS-TTS
   v1.5 upstream accept instruction or style input?
   - **If yes:** pass it through the sidecar (`engines/moss_tts_v15/__init__.py:173`
     and its `main.py`) and mark the engine as emotion-capable.
   - **If no:** use the per-emotion reference clip (Track 1.3).
   - Either way, seed it with `torch.manual_seed` so a take can be reproduced.
6. **New engines.**
   - **IndicF5** (weights gated; needs the Hugging Face token) and **Chatterbox
     Multilingual V3 + its Hindi pack**, following the `moss_tts_v15` pattern.
   - Each needs: a registry entry, install recipe, `models.yaml` row, licence
     record and engine doc.
   - Pin torch to 2.7 or later with cu128 (CUDA 12.8 builds). Without this,
     Windows installs a CPU-only build.
   - Engine capabilities: IndicF5 needs the reference transcript and has no
     native emotion. Chatterbox has graded emotion.
   - **Built (2026-12-12):** Chatterbox Hindi and IndicF5
     ([docs/engines/indicf5.md](../engines/indicf5.md)).
     - IndicF5 runs on the MIT `f5-tts` 0.3.4 package, with every dependency
       constrained. The model card's unlicensed F5-TTS copy is not used.
     - Smoke-tested on the RTX 5060 Ti: about 2.3 s for a 4 s line, 3 GB of
       GPU memory.
     - In Latin script IndicF5 mispronounces English words, so Lingo gives it
       every English word in Devanagari: a reviewed word list, spelling
       rules for new words, and a list of unreviewed words per line
       ([docs/lingo/hinglish-words.md](hinglish-words.md)).
7. **Listening test (bake-off) harness.** What the team prepares (consent,
   clips, review, listeners) is in [listening-test.md](listening-test.md).
   - **Built (2026-12-12):** the 48 lines (`lingo/eval/bakeoff_set.v1.json`,
     one of each kind of line per emotion, a fixed seed per line) and the
     native speaker's review spreadsheets (`lingo/eval/review_sheets.py`).
   - **Built (2026-12-12):** generating and scoring (`lingo/eval/bakeoff.py`,
     `POST /lingo/eval/bakeoff`): one take per line and engine with the line's
     seed, each engine in its own folder, resumable, then the summary and
     `report.md` per engine, emotion and kind of line.
   - **Built (2026-12-12):** the listeners' rating pack
     (`lingo/eval/rating_pack.py`, `rating_page.html`): a blind offline page,
     shuffled per listener, progress kept in the browser, results imported
     with `POST /lingo/eval/bakeoff/{run_id}/ratings` into the report's
     listener section with the engine to use per emotion.
   - A 48-line Hinglish test set (6 per emotion), run through VoxCPM2, IndicF5
     and Chatterbox Hindi using the same consented voice. MOSS-TTS v1.5 joins
     only on a 24 GB or larger GPU: its 16 GB of bf16 weights don't fit the
     16 GB RTX 5060 Ti.
   - Automatic scores:
     - transcription error rate (Whisper on the output),
     - speaker similarity,
     - loudness and true peak,
     - generation speed.
   - A blind rating pack (an offline browser page; each listener rates
     naturalness, voice match and heard emotion per take and returns a
     results file the app imports), plus a report. The winner per emotion
     and content type becomes the default in `emotion_map`.

**Done when:** a 5-line script generates 5 WAV files with the correct
emotions. Each file is 48 kHz, −16 LUFS (±0.5) and no louder than −1 dBTP. The
bake-off report exists.

---

## Track 2: Audio to blendshapes (lip sync and face)

1. **Investigate Audio2Face on our hardware first (go/no-go).**
   - Run the Audio2Face-3D SDK (CUDA 12.8, TensorRT 10.13) with the v3.0 model
     on Windows with the RTX 5060 Ti.
   - Find out how to get output as **52 ARKit weights**: either the SDK's
     blendshape solve, or a solve against our character's ARKit poses.
   - **Go** if 20 Hinglish lines look correct (lips close on p, b and m; vowels
     open), it runs faster than real time, and all 52 channels are mapped.
   **Tested (2026-12-12/13): conditional go** ([audio2face.md](audio2face.md)).
   It runs from its ONNX file on the CPU, faster than real time, with NVIDIA's
   processing reproduced from the SDK source, and outputs the 52 ARKit shapes
   natively. On Hinglish it opens the mouth less than on English; people
   compare it with the rule-based lips before integration.
2. **Audio2Face integration.** A sidecar in its own environment, driven over the
   `SubprocessBackend` message protocol.
   - Inputs: 16 kHz audio and an emotion vector taken from `emotion_map`.
     Changes in emotion are smoothed across sentence boundaries.
   - Output: `face.json` in the data-spec §6.8 format (60 fps, 59 channels).
3. **Our own face model:** `lingo-face`, trained in Track 6.
4. **Comparison harness.** Run the same held-out recordings through Audio2Face,
   the NVIDIA fine-tune and `lingo-face`. Score them against the real iPhone
   ground truth:
   - error on each face channel,
   - how closely mouth opening matches,
   - whether lips close on bilabial sounds (p, b, m),
   - whether the expression matches the emotion.

   Then compare blind side by side in a Unity preview. The winner becomes the
   default in settings.
5. **Fallback if Audio2Face is no-go.** Convert Rhubarb's mouth shapes (MIT, using
   its language-independent phonetic mode) into ARKit mouth shapes. This keeps
   the pipeline running until our own model is trained.

**Done when:** every generated line has a valid `face.json` that plays in sync
in Unity.

---

## Track 3: Audio to expression (emotion, eyes, brows, head, gestures)

1. **Emotion track.**
   - `emotion.json` comes from the script labels: written by hand, or suggested
     by the emotion tagger from Track 6 and then confirmed.
   - The same emotion drives the TTS, the face model's emotion input, the
     procedural settings and gesture energy.
2. **Speech features** (shared).
   - Word timings come from `forced_align` with the known text
     (`services/asr_backend.py:901`).
   - Hinglish needs extra work because the Hindi aligner reads only Devanagari.
     English words are transliterated, or aligned separately with the English
     model. If both fail, `character_alignment` (`services/speech_alignment.py:76`)
     fills in timings in proportion to word length.
   - Pitch, energy and stress peaks are computed from the audio. Each library
     we use for this gets a licence check.
3. **Eyes, brows and head, version 1 (rules).**
   - **Blinks** follow a random rhythm that changes with emotion.
   - **Eyes** flick and drift naturally, and look at the viewer when asking a
     question.
   - **Head** nods and tilts on stressed words and questions.
   - **Brows** rise on emphasis and questions.

   These rules are combined with Audio2Face's eyeball and brow output. Version 2
   blends in the head and eye channels from the trained `lingo-face` model.
4. **Gestures, version 1: gesture library.**
   - Our recorded gesture clips are placed using:
     - the script's gesture cues (counting:4 picks a 4-count clip, pointing
       picks a pointing clip),
     - beat gestures on stressed words,
     - rest poses in between.
   - Clips blend into each other, repeats are avoided, and the 44-bone skeleton
     from data-spec §5.3 is used.
   - Output: `body.bvh` at 30 fps.
5. **Gestures, version 2: trained model.** The trained gesture model from
   Track 6 replaces the beat and filler gestures. Specific gestures named in the
   script (counting, pointing, emblems) still come from the library.

**Built (2026-12-12):** 3.1–3.3 for generated lines, with Track 2.5's
fallback lips driven by the aligner's letter timings instead of Rhubarb
(Hindi-aware, nothing more to install): `lingo/expression/`,
`lingo/face/lipsync.py`, `python -m lingo.expression animate` and a browser
preview ([expression.md](expression.md)). Gestures (3.4, 3.5) wait for
recordings.

**Done when:** a lesson exports face, eyes, head and body motion that looks
believable in Unity and matches the emotions in `emotion.json`.

---

## Track 4: Data preparation (from recordings to clean files)

Data-spec §9 lists the steps. Each step is a separate job in the app that can be
run again safely and updates the take's `status`.

1. **Import.** Drag in a session folder; files are matched to takes by time.
   Each file is checksummed, renamed to its ID, and a `take.json` is written.
   Raw files are never edited.
2. **Sync.** Detect the clap, then align the audio of the microphone, the
   iPhone video and each camera. Offsets go into `take.json`; the error must be
   16 ms or less.
3. **Audio.** Cut the master `audio.wav` at 48 kHz, 24-bit. Split it into
   sentences once timings are known.
4. **Transcript.** Align the script text to the audio (as in Track 3.2) to get
   `transcript.json`. Where the teacher went off-script, the text is fixed in
   the review screen.
5. **Face.** Convert the Live Link Face CSV into `face.json`: resample to 60 fps,
   shift by the sync offset, rename channels and convert units. The units are
   confirmed during the pilot.
6. **Body.** FreeMoCap (AGPL; runs in its own environment as a separate process)
   uses the session calibration to produce `body_points.npz`. This also needs
   smoothing.
7. **Retarget.** Blender runs in the background (GPL; installed by the user) to
   map `body_points.npz` onto skeleton.v1 and write `body.bvh`.
8. **Labelling, inside the app** (a new screen):
   - video, waveform and transcript on one timeline,
   - a **per-sentence emotion check** (the script's label can be confirmed or
     changed),
   - **gesture marking** (drag a segment, pick its type and fields),
   - shortcut keys and autosave.

   This reuses the app's existing media player and waveform components.
9. **Gesture library.** Segments marked `library:true` are cut into clips and
   added to `library/gestures/index.json`.
10. **Coverage script tool.** It suggests lines until every emotion, gesture
    type, number pattern and Hindi/English sound has enough examples. A native
    speaker reviews its output.

**Built (2026-12-12):** 4.1 import, 4.2 sync, 4.3 master audio and sentence
clips, 4.5 face import and 4.9 gesture library, in `lingo/data/` with
`python -m lingo.data` ([data-preparation.md](data-preparation.md)), tested on a
synthetic recording day. Device files are paired to takes by their sound.
Still to build: 4.4 word timings, 4.6–4.7 body capture, 4.8 labelling, 4.10
coverage scripts.

**Done when:** the 30-minute pilot recording turns into approved takes with
all derived files.

---

## Track 5: Data validation (is the data correct, complete and allowed?)

This track is separate from preparation: it checks the data and never changes
it.

1. **Schema checks.** JSON Schemas check every file type: speaker, session,
   take, script, transcript, emotion, face, gestures, library, taxonomy,
   manifest. Available as `lingo validate` and as an in-app check.
2. **Cross-checks between files.**
   - Every ID and file referenced exists.
   - Taxonomy versions are known, and labels belong to their taxonomy.
   - All times fall inside the audio. Frame counts equal duration × frame rate
     (±1 frame).
   - Every script line is covered. Segments of the same kind don't overlap.
3. **Signal quality**, written to `qc.json`.
   - **Audio:** no clipping, noise floor, correct sample rate.
   - **Sync:** error within limits.
   - **Face:** dropped and frozen frames, values out of range.
   - **Body:** low-confidence frames, jitter, bone lengths staying constant,
     hands hidden from view.
   - **Alignment:** an alignment score.
4. **Label quality.**
   - All emotion labels have been reviewed.
   - A second person re-labels 10% of the data, and agreement is measured
     (Cohen's kappa). The target is 0.7 or higher, or a retraining note is
     raised for the labellers.
5. **Consent gate.** A take can't be approved unless the speaker's consent
   covers voice, face, body motion, training and commercial use. A withdrawal
   tool removes a speaker and marks the models trained on their data.
6. **Coverage dashboard.** Minutes per emotion, gesture type and speaker,
   against the targets in data-spec §3.
7. **Approval gate.** Only takes that pass QC, are reviewed and have consent
   become `approved`. Manifests are built only from approved takes.
   - Each manifest version (vNNN) is **frozen**, with a content hash.
   - Every trained model records which manifest version it used.
8. **Golden fixtures.** A tiny anonymised sample dataset is committed for tests:
   one good take, plus deliberately broken ones.

**Built (2026-12-12):** all eight items, in `lingo/validate/` with
`python -m lingo.validate` and `/lingo/data/*` ([data-validation.md](data-validation.md)).
The golden fixtures are a generated sample folder plus 28 named breakages, each
caught with its own error code. The pilot dataset is still to come.

**Done when:** every broken fixture is caught with a clear error, and the pilot
dataset passes and produces manifest v001.

---

## Track 6: Training (every model, started from the app)

**Shared setup for all training:**

- Each trainer runs in its own environment under `DATA_DIR/engines/lingo-train-*`
  and is launched through Lingo's task manager.
- The app shows live loss and metrics, saves checkpoints and supports cancel.
- Trained models go into a **model registry** at
  `DATA_DIR/lingo/models/<model>/<version>/`. Each has a model card recording:
  the manifest version, the base model and its licence, settings, scores on
  the test split, and the date.
- **Promote** makes a trained model the default. It is allowed only when the
  model passes the quality gate for its type.

| # | Model | Method | Data | Quality gate |
|---|---|---|---|---|
| 6.1 | Voice (VoxCPM2) | **Built (2026-12-12), API only:** LoRA (r 32, LM + DiT) adapted from upstream's `scripts/train_voxcpm_finetune.py`, frozen base in bf16 (11.8 GB peak at batch 2, evaluation included), each line tagged with its emotion as VoxCPM2's written direction, 40% of lines with a same-emotion reference clip. Recordings trimmed, levelled and checked (Whisper large-v3, WeSpeaker ResNet34, DNSMOS P.835) before training; checkpoints evaluated on 32 held-out lines with early stop; the best checkpoint that passes the gate against the untrained model cloning the voice is kept; runs resume after a crash. GRPO on top of a passing adapter, activated only after a blind A/B listening test. Best of 3 takes per line at generation. The VoxCPM2 sidecar applies an adapter per request; `/generate` takes `adapter`. See `docs/lingo/voice-training.md` | 10 min minimum, 1 hour or more ideally | Transcription error and speaker similarity no worse than the base model; better listener scores (QR-1/QR-2) |
| 6.2 | Voice (IndicF5) | F5-TTS training code (MIT). Chatterbox and MOSS fine-tuning added if their upstream supports it (to be checked) | Same | Same |
| 6.3 | Emotion tagger (script text to emotion and intensity) | Fine-tune a small multilingual text encoder with Indian-language support (MuRIL or IndicBERT, licence checked first) on `emotion_text.jsonl` | 100+ sentences per emotion | Macro-F1 of 0.75 or higher on the test split |
| 6.4 | `lingo-face` (our own) | A speech encoder licensed for commercial use with Hindi coverage (XLS-R wav2vec2-class, licence checked first), plus a sequence decoder conditioned on emotion, intensity and speaker. Outputs all 59 channels (face, eyes, head) | `face.jsonl`, 2–4 hours | Beats the Audio2Face baseline in the Track 2.4 comparison |
| 6.5 | Audio2Face fine-tune | NVIDIA training framework (Apache-2.0) running in **WSL2 and Docker**, controlled from the app. Converter: ARKit weights × our character's blendshape meshes produce mesh animation | Same as 6.4 | Same comparison |
| 6.6 | Gesture model | DiffuseStyleGesture code (MIT) adapted to skeleton.v1, conditioned on audio, text and emotion. **Only our data** is used, never its published weights | `gesture.jsonl`, 2–4 hours | Better gesture-quality score than library-only on the test split, plus a blind preference test |

---

## Track 7: App screens and Unity export

1. **Lingo pages in the desktop app**, under one navigation entry with tabs:
   - **Studio:** import or write a script → pick voice and engine → generate →
     listen and regenerate → animate → preview curves → export.
   - **Data:** sessions, takes, import, processing progress.
   - **Review:** the labelling screen (Track 4.8).
   - **Validate:** QC results, coverage dashboard, approve or reject.
   - **Train:** jobs, live metrics, model registry, promote.
   - **Compare:** TTS bake-off and face-model comparison.

   All text goes through i18n keys added to all 21 locale files.
2. **Output bundle.** One folder per line or lesson, as in requirements AR-5:
   `audio.wav`, `face.json`, `body.bvh`, `emotion.json` and `meta.json`.
   `meta.json` records engine and model versions, licences, seed and loudness.
3. **Unity package `com.lingo.importer`.**
   - An editor import step builds an AnimationClip from the bundle:
     - blendshape curves for the character's face mesh, through a mapping asset
       from ARKit names to the character's own names,
     - Humanoid body motion from `body.bvh`, converted through Unity's
       `HumanPoseHandler`,
     - the AudioClip, kept in sync.
   - Includes a test scene.

---

## Order of work and what we need from you

| Phase | Tracks | Size | Needs from you |
|---|---|---|---|
| P0 | Track 0 | S | — |
| P1 | Track 1: items 1–4 first, then 5–6 | M | Hugging Face token (IndicF5) |
| P1b | Track 1.7 listening test | S | One consented voice sample + transcript; native listeners |
| P2 | Track 5 (schemas and checks first), then Track 4 | L | Recording equipment and a consent form checked by a lawyer |
| P2b | **Pilot recording** (30 min) through Tracks 4 and 5 | S | Teacher, room, iPhone with Face ID, 2–3 cameras, microphone |
| P3 | Track 2.1–2.2 and 2.5, Track 3.1–3.3, Track 7.2–7.3 | M | The Unity character (FBX with ARKit 52 shapes) |
| P4 | Track 7.1: Studio, Data, Review, Validate screens | L | — |
| P5 | Track 3.4 (gesture library) | S | Pilot clips |
| P6 | Track 6: 6.1 and 6.3 first, then 6.4 and 6.5 with the comparison, 6.6 last | L | 2–4 recorded hours per teacher; WSL2 and Docker for 6.5 |
| P7 | Track 7.1 Train and Compare screens, final polish, docs | M | — |

---

## Licences still to check during implementation

Each item is added to `model_licenses.json` and goes through the commercial-only
policy before use:

- Audio2Face-3D v3.0 (NVIDIA Open Model License; needs a Notice file)
- the Hindi forced-alignment model
- the transliteration tool
- the speech encoder for `lingo-face` and the gesture model
- MuRIL or IndicBERT
- Chatterbox's Hindi pack
- MOSS's audio tokenizer
- FreeMoCap (AGPL) and Blender (GPL): fine as separate internal tools, never
  bundled into the shipped app

---

## Verification

- **Unit tests** (pytest) for `lingo/`:
  - the normaliser, with Hindi and English number modes, ₹, dates and times;
  - the emotion map;
  - the schema validators against the golden fixtures (good and broken);
  - sync on synthetic clap signals;
  - Live Link Face CSV conversion;
  - QC thresholds;
  - frozen manifests and their hashes;
  - the commercial-only policy (blocked engines can't be selected, downloaded
    or used to generate).
- **Repository checks:**
  - `uv run pytest tests/ backend/tests/` and `uv run ruff check`;
  - `tests/test_route_authorization_policy.py`, and regenerating
    `tests/fixtures/api_routes.txt` with `scripts/dump_api_routes.py`;
  - `tests/test_structure_doc.py`;
  - `tests/test_locale_parity.py`;
  - `bun run check:electron` (type checks, vitest, `locale:check`).

  Devanagari passes `test_no_hardcoded_cjk.py` without any exception.
- **End to end:** a 5-line Hinglish script produces audio, face, emotion and body
  files, and the bundle passes validation.
  - Audio: 48 kHz, −16 LUFS (±0.5), −1 dBTP or quieter.
  - Face: 59 channels at 60 fps, with a frame count of duration × 60 (±1).
  - The Unity test scene plays it in sync.
- **Data pipeline:** the pilot recording goes import → sync → derived files →
  review → QC → approval → manifest v001. A 5-minute smoke-test training run of
  each trainer then finishes and registers a model card.
- **Quality:** the listening-test report (QR-1 to QR-5) and the face-model
  comparison report decide which engines and models become the defaults.

---

## Main risks

| Risk | Mitigation |
|---|---|
| Audio2Face may not handle Hinglish, or may not output ARKit 52 | Go/no-go check at the start of Track 2; Rhubarb fallback; our own `lingo-face` |
| Hindi alignment for Latin-script English words | Transliterate, or align English words separately; proportional timing fallback |
| Too little gesture data | Library first; trained model last; coverage dashboard to guide recording |
| Upstream merges conflicting | Our code in new folders; short, listed set of upstream edits; separate `lingo.db` |
| Building every tool in the app makes the UI work large | Shared timeline and job components; Review screen built before Train screens |

After approval, the first implementation step copies this plan to
`docs/lingo/implementation-plan.md`.
