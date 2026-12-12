# Lingo: status

The single place to see what has been built, what's next, and what is waiting
on someone. It follows the numbering of the
[implementation plan](implementation-plan.md), and is updated with every
change.

**Last updated:** 2026-12-12 · **Branch:** `lingo/p0-foundation` (not pushed)

**Legend:**

- ✅ Built and tested
- 🟡 Built, but waiting on something before it counts as done
- 🔵 Next
- ⬜ Not started

---

## Summary

| Track | Status |
|---|---|
| 0. Foundation | 🟡 Built; the legal review (0.4) is not done |
| 1. Text-to-speech | 🟡 Items 1–6 built; 1.7 listening test built, waiting for the teacher's voice and the listeners |
| 2. Audio to face | ⬜ |
| 3. Expression and gestures | ⬜ |
| 4. Data preparation | ⬜ |
| 5. Data validation | 🟡 Schema checks for each file exist as code; the rest not started |
| 6. Training | 🟡 6.1 VoxCPM2 voice training built; waiting for real recordings. 6.2–6.6 not started |
| 7. App screens and Unity | ⬜ For now Lingo runs through its HTTP API only ([how to use it](testing-guide.md)) |

---

## Track 0: Foundation

| # | Item | Status | Notes |
|---|---|---|---|
| 0.1 | Commercial-only policy | ✅ | Models without a commercial licence are hidden and refused, OmniVoice included |
| 0.2 | Translation limited to commercial engines | ✅ | NLLB, Google and MyMemory removed |
| 0.3 | VoxCPM2 as default | ✅ | The OmniVoice GGUF offer is off |
| 0.4 | Legal review of licence records | 🟡 | **Waiting on a lawyer.** All records are still marked "unreviewed" |
| 0.5 | Scaffolding: `lingo/` package, `lingo.db`, task manager, schemas, taxonomies | ✅ | |

## Track 1: Text-to-speech

| # | Item | Status | Notes |
|---|---|---|---|
| 1.1 | Hindi number reading (₹, lakh and crore, dates, times, %) | 🟡 | Built. **Waiting on a native speaker** to review `manual-tests/numbers-result.txt` |
| 1.2 | Script runner (seed, regenerate one line, cancel) | ✅ | |
| 1.3 | Emotion per line, and an emotion clip for each teacher | 🟡 | Built. **Waiting on the teacher's 8 clips** ([emotion-clips.md](emotion-clips.md)) |
| 1.4 | Mastering: 48 kHz, 24-bit, −16 LUFS, −1 dBTP or quieter | ✅ | |
| 1.5 | MOSS-TTS emotion and seed | 🟡 | Covered by automated tests only. MOSS doesn't fit this PC's 16 GB graphics card |
| 1.6a | Chatterbox Hindi engine | ✅ | |
| 1.6b | IndicF5 engine | ✅ | Tested on the GPU: about 2.3 s for a 4 s line, 3 GB of graphics memory ([indicf5.md](../engines/indicf5.md)) |
| 1.6c | English words respelled in Hindi letters for IndicF5 | 🟡 | Built: 564-word list, spelling rules, flags for unreviewed words, review spreadsheet with import. **Waiting on a native speaker** to review the list ([hinglish-words.md](hinglish-words.md)) |
| 1.7 | Listening test (bake-off) | 🔵 | **Done:** the 48 test lines, the reviewer's spreadsheets (`D:\Lingo\review\listening-test-v1\`), and generating and scoring every engine's takes with a report (`POST /lingo/eval/bakeoff`, [testing guide step 10c](testing-guide.md#step-10c-listening-test-bake-off-about-25-min-for-all-48-lines)). Practice run with the hindi-female voice: see "Practice run" below. Also built: the listeners' blind rating pack and the report's listener section (`POST /lingo/eval/bakeoff/<run>/pack` and `/ratings`, [step 10d](testing-guide.md#step-10d-the-listeners-rating-pack-about-1-min-then-the-listening)). A practice pack is ready: `%APPDATA%\OmniVoice\lingo\bakeoff\bo_20261212_183302\listening-pack\`. **Next for the dev team:** rerun with the teacher's voice once the clips arrive, then set the winners as defaults. **Waiting on you:** consent, clips, reviewer, 5 listeners ([listening-test.md](listening-test.md)) |

## Track 2: Audio to face (lip sync)

| # | Item | Status | Notes |
|---|---|---|---|
| 2.1 | Audio2Face check on our hardware (go/no-go) | ⬜ | |
| 2.2 | Audio2Face integration | ⬜ | |
| 2.3 | Our own face model `lingo-face` | ⬜ | Trained in 6.4 |
| 2.4 | Face-model comparison | ⬜ | |
| 2.5 | Rhubarb fallback | ⬜ | Only if 2.1 is no-go |

## Track 3: Expression and gestures

| # | Item | Status | Notes |
|---|---|---|---|
| 3.1 | Emotion track | ⬜ | |
| 3.2 | Speech features (word timings, pitch, stress) | ⬜ | |
| 3.3 | Eyes, brows and head (rules) | ⬜ | |
| 3.4 | Gesture library | ⬜ | Needs pilot recordings |
| 3.5 | Trained gesture model | ⬜ | |

## Track 4: Data preparation

| # | Item | Status | Notes |
|---|---|---|---|
| 4.1–4.10 | Import, sync, audio, transcript, face, body, retarget, labelling, gesture library, coverage | ⬜ | Needs the pilot recording (plan phase P2b) |

## Track 5: Data validation

| # | Item | Status | Notes |
|---|---|---|---|
| 5.1 | Schema checks | 🟡 | Checks built for 12 file types (`lingo/core/schemas.py`); no command or in-app check yet |
| 5.2–5.8 | Cross-checks, signal quality, label quality, consent gate, coverage, approval, test fixtures | ⬜ | |

## Track 6: Training

| # | Item | Status | Notes |
|---|---|---|---|
| 6.1 | VoxCPM2 voice training (LoRA, GRPO, best of 3) | 🟡 | Built and tested on the GPU with a synthetic voice. **Waiting on real recordings**: at least set 1 of the [recording kit](recording-kit/lines.md) ([voice-training.md](voice-training.md)). Teachers record from their own laptops: one recording kit per teacher in Google Drive (`python -m lingo.train.recording_kit`), with a recording page that saves each line straight into its file, and a recording sheet that tracks every line's file and status ([voice-training.md § 2](voice-training.md#2-record)) |
| 6.2 | IndicF5 voice training | ⬜ | |
| 6.3 | Emotion tagger | ⬜ | |
| 6.4 | `lingo-face` | ⬜ | |
| 6.5 | Audio2Face fine-tune | ⬜ | |
| 6.6 | Gesture model | ⬜ | |

## Track 7: App screens and Unity

| # | Item | Status | Notes |
|---|---|---|---|
| 7.1 | Lingo screens: Studio, Data, Review, Validate, Train, Compare | ⬜ | |
| 7.2 | Output bundle | ⬜ | |
| 7.3 | Unity importer | ⬜ | Needs the Unity character (FBX with ARKit 52 shapes) |

---

## Waiting on you

| What | Unblocks | Guide |
|---|---|---|
| A lawyer to review the licence records and the consent form (which should also cover keeping recordings in Google Drive) | 0.4, and every real recording | [project-guide.md § 9](project-guide.md#9-open-items-before-commercial-launch) |
| A teacher and their signed consent | 1.3, 1.7, 6.1 | [listening-test.md § 1](listening-test.md#1-teacher-and-consent) |
| 8 emotion clips from the teacher | 1.3, 1.7 | [emotion-clips.md](emotion-clips.md) |
| A native speaker to review the number readings, test lines and English words: send them the 2 files in `D:\Lingo\review\listening-test-v1\` | 1.1, 1.6c, 1.7 | [listening-test.md § 3](listening-test.md#3-language-review-one-native-hindi-speaker) |
| 5 listeners | 1.7 | [listening-test.md § 4](listening-test.md#4-listeners) |
| Recordings for voice training (set 1: about 15 minutes) | 6.1 | [voice-training.md](voice-training.md) |
| Google Drive for desktop installed on the company computer that makes the kits (not on this PC yet) and on each teacher's laptop | Team recording kits | [voice-training.md § 2](voice-training.md#2-record) |
| A computer with a 24 GB or larger graphics card (optional) | MOSS-TTS in 1.7 | |

---

## Practice run (2026-12-12)

All 48 lines with VoxCPM2, IndicF5 and Chatterbox Hindi in the **hindi-female**
practice voice (a 2.8-second clip, no emotion clips), run `bo_20261212_183302`
(`%APPDATA%\OmniVoice\lingo\bakeoff\bo_20261212_183302\report.md`). It
tests the process; the real decision needs the teacher's voice and the
listeners.

| | VoxCPM2 | IndicF5 | Chatterbox Hindi |
|---|---|---|---|
| Usable takes | 100% | 95.8% | 91.7% |
| Word error rate | 0.019 | 0.047 | 0.034 |
| Voice similarity | 0.51 | 0.66 | 0.76 |
| Time per second of audio | 1.22 s | 0.30 s | 0.54 s |

- VoxCPM2 said every line correctly but sounds least like the practice voice.
  A 2.8-second clip is short: the teacher's 8–10-second clips should help.
- IndicF5 garbled "समझ आया?" (l36). Chatterbox left long silences after two
  lines and dragged out one short line.
- The line that switches from a full English sentence to Hindi (l28) can't be
  checked automatically for IndicF5 and Chatterbox: the speech recogniser
  hears one language per pass. The listeners judge it.
- Every take is on the loudness target.

## Recent decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-12 | Each teacher gets a recording kit folder in the company's Google Drive, shared with them as Editor; nothing is hosted | Browsers allow the microphone only on HTTPS, localhost or a local file, so an office-network page would need certificates on every laptop, and an online upload service means running a server that stores voice data. The team already has Drive on Chrome/Edge laptops |
| 2026-12-12 | A kit's page records only into its own folder, and tags each take with its kit and line | Kits can't mix; a renamed or misplaced file is caught by the training check instead of training on the wrong sentence |
| 2026-12-12 | Teachers record in a browser page that saves each take under its line id | No renaming of 480 files by hand, where one slip pairs audio with the wrong sentence; problems are caught during the session with the training rules. Raw input (no echo cancelling, noise suppression or auto volume) and 24-bit WAV keep the voice unchanged |
| 2026-12-12 | Recordings are tracked in a CSV sheet next to the audio folder, refreshed by a command | Excel can't hold audio, but it can link to each file and show whether it passes the training checks; the files stay named by line id, which training needs |
| 2026-12-12 | The rating pack is blind and shuffled per listener | Random file names and no engine names in the pack; each listener's own line and A/B/C order, so no engine always comes first |
| 2026-12-12 | A recording's questions open only after it played to the end, and the intended feeling isn't shown | Ratings are based on hearing the whole take, and the feeling question tests whether it comes across |
| 2026-12-12 | The engine for each emotion is the most natural one, then the one whose feeling was recognised, then the best voice match; a lead within the noise is marked "too close to call" | Naturalness is QR-1, the main bar. With 5 listeners a small lead can be chance (95 % rule) |
| 2026-12-12 | The pack's audio is lossless 16-bit WAV (about 70 MB) | Compression must not affect what listeners judge |
| 2026-12-12 | The listening test uses one take per line with the line's fixed seed | Every engine gets exactly the same input; lessons later use the best of 3 takes for every engine alike |
| 2026-12-12 | A take whose transcript lost whole phrases is transcribed again with the language detected, then as English | The speech recogniser, told "Hindi", drops English sentences. Garbled words get no retry, so real mistakes still fail |
| 2026-12-12 | Every engine process writes its output as UTF-8 | On Windows, IndicF5 failed on every line: its library prints the Hindi transcript, which the Windows code page can't hold. Fixed for all engines |
| 2026-12-12 | The teacher's own lines in the test avoid gendered verbs ("सकता/सकती") | The teacher isn't chosen yet; lines are made gender-specific once they are |
| 2026-12-12 | A capital "A" before an English word is read as the article | "A function is …" was read as the letter "ए"; "option A" still reads as a letter |
| 2026-12-12 | MOSS-TTS is left out of the listening test | It needs more graphics memory than this PC's card has, and nothing shows it handles Hindi well. Its code stays in case it's needed later |
| 2026-12-12 | The listening test has 48 lines, 6 per emotion, and 5 listeners | Every emotion gets the same number of lines |
| 2026-12-12 | Listeners use an offline rating page in their browser | Works on any laptop, with no installation and no internet |
| 2026-12-12 | IndicF5 gets English words respelled in Hindi letters | It mispronounces English words written in English letters |
| 2026-12-12 | Indic-Speak is not used | It can't clone a voice, and its licence is custom and includes Llama 3.2 |
| 2026-12-12 | IndicF5 runs on the MIT `f5-tts` package, not the model card's code | The model card's copy has no licence |

---

## Commits

Everything above is committed on `lingo/p0-foundation` (not pushed).
