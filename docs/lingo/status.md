# Lingo: status

The single place to see what has been built, what's next, and what is waiting
on someone. It follows the numbering of the
[implementation plan](implementation-plan.md), and is updated with every
change.

**Last updated:** 2026-12-18 · **Branch:** `main` on the fork (`D-Suyal/VoiceStudio`), up to date with upstream v0.6.1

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
| 1. Text-to-speech | 🟡 Items 1–6 built; 1.7 listening test built, waiting for the teacher's voice and the listeners; 1.8 director (plain text in) built, waiting for the listening test against ElevenLabs; 1.9 director in the Voice Cloning screen built; 1.10 reference feel (one recording's voice, pace, pauses and emotions) built |
| 2. Audio to face | 🟡 Lip sync from aligned letters built (2.5); Audio2Face tested (conditional go), integration next; our own face model to come |
| 3. Expression and gestures | 🟡 Emotion, speech features, eyes, brows and head built for generated lines, with a browser preview; gestures need recordings |
| 4. Data preparation | 🟡 Import, sync, master audio, face import, word timings, gesture library and coverage scripts built; body capture and labelling to come |
| 5. Data validation | 🟡 Built and tested on a synthetic sample; waiting for the pilot recording |
| 6. Training | 🟡 6.1 VoxCPM2 voice training built; waiting for real recordings. 6.2–6.6 not started |
| 7. App screens and Unity | 🟡 Unity face player and A/B test built (7.3, face part); teacher progress page built (7.4); the app screens are not started. For now Lingo runs through its HTTP API ([how to use it](testing-guide.md)) |

---

## Track 0: Foundation

| # | Item | Status | Notes |
|---|---|---|---|
| 0.1 | Commercial-only policy | ✅ | Models without a commercial licence are hidden and refused. One exception (2026-12-18): VoiceStudio TTS (OmniVoice, CC-BY-NC) can be opened on one computer for local comparisons only, with the Lingo setting `allow_test_only_models` and its licence accepted; lesson script runs still refuse it ([project guide §3](project-guide.md#3-flow-1-the-commercial-only-gate)) |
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
| 1.6c | English words respelled in Hindi letters for IndicF5 | 🟡 | Built: 574-word list, spelling rules, flags for unreviewed words, review spreadsheet with import. **Waiting on a native speaker** to review the list ([hinglish-words.md](hinglish-words.md)) |
| 1.7 | Listening test (bake-off) | 🔵 | **Done:** the 48 test lines, the reviewer's spreadsheets (`D:\Lingo\review\listening-test-v1\`), and generating and scoring every engine's takes with a report (`POST /lingo/eval/bakeoff`, [testing guide step 10c](testing-guide.md#step-10c-listening-test-bake-off-about-25-min-for-all-48-lines)). Practice run with the hindi-female voice: see "Practice run" below. Also built: the listeners' blind rating pack and the report's listener section (`POST /lingo/eval/bakeoff/<run>/pack` and `/ratings`, [step 10d](testing-guide.md#step-10d-the-listeners-rating-pack-about-1-min-then-the-listening)). A practice pack is ready: `%APPDATA%\OmniVoice\lingo\bakeoff\bo_20261212_183302\listening-pack\`. **Next for the dev team:** rerun with the teacher's voice once the clips arrive, then set the winners as defaults. **Waiting on you:** consent, clips, reviewer, 5 listeners ([listening-test.md](listening-test.md)) |
| 1.8 | Director: plain text in, punctuation, emotion and pauses out | 🟡 | **The main goal (2026-12-17):** plain Hinglish text with no commas or labels should sound as natural as ElevenLabs, or better. Built: a local language model (Ollama + Qwen3 8B, both commercial-safe) adds punctuation without changing a word, picks each sentence's emotion, and plans the pauses; the lines are joined into one `passage.wav` with room tone (`POST /lingo/tts/direct`, [director.md](director.md)). Scored on 15 teaching paragraphs: sentence ends 0.89, commas 0.54, every question found, emotion agrees with the draft key 66%. First audio check (5 paragraphs in Suyal's cloned voice, plain vs directed, `D:\Lingo\compare\director-v1`): on the 90-word lesson the plain version seems to stop after the first question, while every directed line came out complete (word errors 0–5.6% on 7 of 8 lines, 15% on one short line). Suyal heard B as much better than A, but the voice changed a little at every pause. Fixed (2026-12-17): a passage is now spoken from one clip (the neutral one, emotion as a written direction) with one seed, and each line's tone is matched before joining (at most 3 dB). Measured with speaker embeddings on the 5 paragraphs: lines sound more alike (0.61 → 0.67 between lines, 0.61 → 0.70 to the neutral clip, better on all 5), but still less alike than one long take (0.78), because every line is a separate generation (`D:\Lingo\compare\director-v1\*-D-onevoice.wav`). **Next:** Suyal listens to D vs B; then best-of-3 takes per line, picked by closeness to the neutral clip; the team corrects the key; blind listening test against ElevenLabs on the same texts |
| 1.9 | Director in the app's Voice Cloning screen | 🟡 | Built (2026-12-18): an **Auto pauses & emotion** switch on the composer, on by default. Plain text is punctuated by the director and spoken **in one take** with the screen's own voice and settings, as if the punctuation had been typed (changed 2026-12-18 from sentence-by-sentence takes joined with fixed pauses: on Suyal's example, one take pauses exactly like typed punctuation, 199/299 ms vs 199/279 ms, where the joined version paused 540/520 ms; [director.md](director.md#use-it)). Stray pauses the engine adds mid-phrase, where the text has no punctuation, are shortened to a 60 ms word gap and the saved take is replaced (2026-12-18; caught all of them on 21 takes of Suyal's sentence, kept every comma pause). If Ollama isn't running, a popup offers one action: **Turn on Ollama and try again** (starts it and reruns the take). Checked end to end on Suyal's voice with the real Ollama and VoxCPM2 (`D:\Lingo\compare\director-v1\app-directed-take.wav`). **Next:** Suyal restarts the backend and the app, and tries it on the clone screen |
| 1.10 | Reference feel: every take in one recording's voice **and delivery** | 🟡 | Built (2026-12-18), API only ([reference-feel.md](reference-feel.md)). `POST /lingo/tts/styles` learns a reference once: it cuts the recording at its pauses into clips, gives each clip an emotion, and measures the speaker's pace and pauses. `POST /lingo/tts/styles/{id}/speak` directs plain text, speaks each line from the clip of its emotion on an engine that continues its prompt (IndicF5 by default, or VoxCPM2), brings each line back to the clip's pace, and joins the lines with the speaker's own pauses. First check on the 16 kHz "11 labs female" reference (`D:\Lingo\compare\style-demo\`): IndicF5 said every word; VoxCPM2 said "पीछा" for pizza. Also fixed: "command" is now spelled कमांड for IndicF5. **Next:** Suyal listens to the demo. Then record a 1–3 minute reference at 48 kHz with praise, questions and explanations, and learn it as a style. If it sounds right, add it to the Voice Cloning screen |

## Track 2: Audio to face (lip sync)

| # | Item | Status | Notes |
|---|---|---|---|
| 2.1 | Audio2Face check on our hardware (go/no-go) | 🟡 | **Conditional go:** runs from its ONNX file on the CPU with nothing installed (0.81 s per second of audio), outputs the 52 ARKit shapes natively, closes lips on p/b/m, commercial licence. On Hinglish it opens the mouth less than on English. **Your verdict (2026-12-13, on Camila in Unity):** the rules look better than Audio2Face, but neither is good enough for production: mouth shapes look unnatural, with pouting where none is needed. Checked: our name map is the same as NVIDIA's own Unity importer, and our Audio2Face processing matches NVIDIA's own output on their sample (median correlation 0.97), so what you saw is how Audio2Face really behaves here ([unity.md](unity.md)) |
| 2.2 | Audio2Face integration | ⬜ | After your comparison: a choice of lip source next to the rules, with our emotions mapped to its emotion input |
| 2.3 | Our own face model `lingo-face` | ⬜ | Trained in 6.4 |
| 2.4 | Face-model comparison | ⬜ | Pass marks set: lips close on 95% of प ब म, jaw correlation 0.8 with the real face, and a blind test against the teacher's captured face ([face-capture.md](face-capture.md) §11) |
| 2.5 | Fallback lip sync | ✅ | From the aligner's letter timings instead of Rhubarb: Hindi-aware mouth shapes, jaw following loudness, lips closed on प ब म. Measured: jaw–loudness correlation 0.71–0.85 ([expression.md](expression.md)). Judge the look on the Unity character |

## Track 3: Expression and gestures

| # | Item | Status | Notes |
|---|---|---|---|
| 3.1 | Emotion track | ✅ | `emotion.json` per generated line, and each emotion's base face scaled by strength (`expressions.v1.json`) |
| 3.2 | Speech features (word timings, pitch, stress) | ✅ | Word and letter timings, loudness, pitch, stressed words |
| 3.3 | Eyes, brows and head (rules) | 🟡 | Built: blinks at each emotion's rate, gaze with small looks and eyes on the viewer for questions, sway, nods on stress, question tilt, brow lifts. Previews of four lines in `D:\Lingo\previews\track3\` (`python -m lingo.expression animate`). **Tune** on the Unity character ([expression.md](expression.md)) |
| 3.4 | Gesture library | ⬜ | Needs pilot recordings |
| 3.5 | Trained gesture model | ⬜ | |

## Track 4: Data preparation

| # | Item | Status | Notes |
|---|---|---|---|
| 4.1 | Import | ✅ | Session sheet pairs each device's files by their sound; copies with checksums; never changes the originals; safe to repeat ([data-preparation.md](data-preparation.md)) |
| 4.2 | Sync | 🟡 | Clap, then waveform match, confirmed by the speech after it; clock drift is the sync error. Tested on synthetic devices to under 1 ms. **Pilot:** confirm the iPhone CSV and video share a timecode |
| 4.3 | Master audio and sentence clips | ✅ | 48 kHz 24-bit mono master; clips cut from the transcript |
| 4.4 | Word timings (transcript) | ✅ | Forced alignment with `ai4bharat/indicwav2vec-hindi` (Apache-2.0); English words aligned via their Devanagari spelling; a confidence per word. Measured on the 144 listening-test takes: right text scores 0.93–0.95, another line's text never above 0.38; word starts within about 20 ms of the sound. To confirm on the pilot with a few hand-timed lines ([data-preparation.md](data-preparation.md)) |
| 4.5 | Face import | 🟡 | Live Link Face CSV to face.json at 60 fps on the audio timeline. **Pilot:** confirm the CSV's angle unit (assumed radians) |
| 4.6–4.7 | Body capture and retargeting | ⬜ | FreeMoCap (AGPL, separate install) and Blender (installed by the user) |
| 4.8 | Labelling screen | ⬜ | With the app screens (Track 7) |
| 4.9 | Gesture library | ✅ | Cuts approved takes' library gestures from body.bvh into clips with an index |
| 4.10 | Coverage script tool | ✅ | Measures what scripts cover (emotions × strength, gestures, number patterns, Hindi sounds, English mix, line shapes) and suggests lines for the gaps. A pilot coverage script (86 lines, every pilot gap closed) is ready for review in `D:\Lingo\review\pilot-coverage\` ([data-preparation.md](data-preparation.md)) |

## Track 5: Data validation

| # | Item | Status | Notes |
|---|---|---|---|
| 5.1 | Schema checks | ✅ | Every JSON file against its schema, folder names against IDs ([data-validation.md](data-validation.md)) |
| 5.2 | Cross-checks between files | ✅ | IDs and files exist, raw files unchanged since import, times inside the audio, frame counts, script lines covered, no overlaps |
| 5.3 | Signal quality (`qc.json`) | 🟡 | Built: audio, sync, face, body, transcript, labels. Limits not set by the spec are first values: **confirm on the pilot recording** |
| 5.4 | Label quality | ✅ | Emotion labels reviewed; Cohen's kappa between two labellers on about 10% of takes |
| 5.5 | Consent gate and withdrawal | 🟡 | Built. **Lawyer:** after a withdrawal, may the signed release and `speaker.json` be kept as proof? (data-spec §11) |
| 5.6 | Coverage | 🟡 | Built. Per-emotion and per-gesture targets are proposals: revisit after the pilot |
| 5.7 | Approval gate and frozen manifests | ✅ | Only approved takes reach `manifests/vNNN`, which are read-only, hashed and verifiable |
| 5.8 | Test fixtures | ✅ | A generated sample folder and 28 named breakages, each caught with its own error |

## Track 6: Training

| # | Item | Status | Notes |
|---|---|---|---|
| 6.1 | VoxCPM2 voice training (LoRA, GRPO, best of 3) | 🟡 | Built and tested on the GPU with a synthetic voice. **Waiting on real recordings**: at least set 1 of the [recording kit](recording-kit/lines.md) ([voice-training.md](voice-training.md)). Teachers record from their own laptops: one recording kit per teacher in Google Drive (`python -m lingo.train.recording_kit`), with a recording page that saves each line straight into its file, and a recording sheet that tracks every line's file and status ([voice-training.md § 2](voice-training.md#2-record)). **Self-test in progress (2026-12-17):** Suyal's own voice, 8 clips and 48 lines (6 per emotion) recorded on an Android phone, in `D:\Lingo\kits\lingo-recording-suyal-test`, to check the whole voice pipeline before real teachers. A run can lower the noise limit for such tests (`min_dnsmos`, [voice-training.md § 4](voice-training.md#4-train)). First training run (`20261217-125500-bf4446`, 47 lines, 3.5 min): every stage ran; words improved (error rate 0.058 to 0.021) but the voice did not become Suyal's (match 0.16 against 0.65 for plain cloning), so the gate blocked it, as it should. Two causes: too little data (3.5 min) and an early stop at step 15 of 40, because word-error noise hid the slowly rising voice match. **Fixed:** training no longer stops before step 40 or while the voice match is still rising below plain cloning's. Second run (`20261217-170921-e27b1d`, same lines, 150 steps): **training works**: the voice match climbed steadily, 0.18 → 0.26 → 0.36 → 0.42 → 0.48 → 0.51 by step 133. But on 45 lines (53 passes) the model started garbling the text from step 57 (error rate 0.15–0.25, 19–28% failed takes), so the best clean checkpoint (step 38, match 0.26) was still blocked. Data is now the only limit. Next: set 1 (160 lines, 12–15 min) in a quiet room, trained with `steps: 150` (about 16 passes) |
| 6.2 | IndicF5 voice training | ⬜ | |
| 6.3 | Emotion tagger | ⬜ | |
| 6.4 | `lingo-face` | ⬜ | Design and data plan written: trained on the teacher's iPhone face capture, frozen Hindi speech encoder plus a small decoder ([face-capture.md](face-capture.md) §10) |
| 6.5 | Audio2Face fine-tune | ⬜ | |
| 6.6 | Gesture model | ⬜ | |

## Track 7: App screens and Unity

| # | Item | Status | Notes |
|---|---|---|---|
| 7.1 | Lingo screens: Studio, Data, Review, Validate, Train, Compare | ⬜ | |
| 7.2 | Output bundle | ⬜ | |
| 7.3 | Unity importer | 🟡 | **Face part built** (`unity/com.lingo.importer`): plays `face.json` with the audio on a character, blind A/B panel (rules vs Audio2Face) saving votes to a CSV, bake to `.anim`. Camila: all 52 channels and the head map onto her CC4 shapes, and her CC BoneDriver moves the jaw, eyes and head. Used for your rules vs Audio2Face comparison on 2026-12-13. Next: a map for CC3_Base_Plus, then body motion ([unity.md](unity.md)) |
| 7.4 | Teacher progress page (added to the plan) | ✅ | Each teacher's recording kit opens on a progress page: every recording step from consent to the full studio sessions in %, an overall %, "Next for you", and takes to record again; it records the 8 emotion clips too. The team records consent and studio bookings, and sees every teacher in one overview (`python -m lingo.train.kit_progress`, [voice-training.md § 2](voice-training.md#2-record)). Teacher guide: "Lingo teacher recording guide" in Claude Docs |

---

## Waiting on you

**The recordings, in order and with what each one unblocks:**
[recordings-needed.md](recordings-needed.md).

| What | Unblocks | Guide |
|---|---|---|
| A lawyer to review the licence records and the consent form (which should also cover keeping recordings in Google Drive) | 0.4, and every real recording | [project-guide.md § 9](project-guide.md#9-open-items-before-commercial-launch) |
| A teacher and their signed consent; then make their kit, record the consent date in it (`kit_progress mark … consent signed`), share it and send them the teacher guide | 1.3, 1.7, 6.1 | [listening-test.md § 1](listening-test.md#1-teacher-and-consent), [voice-training.md § 2](voice-training.md#2-record) |
| 8 emotion clips from the teacher | 1.3, 1.7 | [emotion-clips.md](emotion-clips.md) |
| A recording iPhone with Face ID (iPhone 12 or newer) and the Live Link Face app; then the 1-hour ceiling test | 2.4, 6.4, 6.5 and all face training | [face-capture.md](face-capture.md) |
| A native speaker to review the number readings, test lines and English words: send them the 2 files in `D:\Lingo\review\listening-test-v1\`, and the pilot coverage script `D:\Lingo\review\pilot-coverage\scr_0100-review.csv` | 1.1, 1.6c, 1.7, 4.10 | [listening-test.md § 3](listening-test.md#3-language-review-one-native-hindi-speaker) |
| 5 listeners | 1.7 | [listening-test.md § 4](listening-test.md#4-listeners) |
| Recordings for voice training (set 1: about 15 minutes) | 6.1 | [voice-training.md](voice-training.md) |
| A lawyer to check the NVIDIA Open Model License's indemnity and update clause (Audio2Face) | 2.2 | [audio2face.md](audio2face.md) |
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
| 2026-12-17 | The training noise limit (DNSMOS 3.0) can be lowered per run with `min_dnsmos` (2.0 at least), only for pipeline tests; the run warns and the adapter records the limit | The self-test's phone takes scored 2.3–3.3 from room noise, so 42 of 48 lines would have been left out and the run stopped. The default stays at 3.0, because a voice learns the room noise too |
| 2026-12-17 | The voice pipeline is first tested end to end on Suyal's own voice, with 48 lines instead of 480 | Faster to find problems before the teacher, the lawyer and the iPhone are ready |
| 2026-12-17 | The main goal is plain text in: punctuation, emotion and pauses chosen automatically, judged against ElevenLabs. A director step (Ollama + Qwen3 8B) comes before speech; voice training becomes a later upgrade | Cloning already meets the voice requirement; what was missing is reading the text like a teacher. Qwen3 8B beat 4B on sentence ends and commas, which set the pauses |
| 2026-12-17 | Early stop waits for the voice: never before the run's minimum steps (40), and not while the voice match is still below plain cloning's and rising by more than 0.01 | The first self-test stopped at step 15 of 40: the rank weighs words 3× the voice, so a 0.006 error-rate wobble hid a 0.016 voice gain. A new voice is learned slowly, words almost at once |
| 2026-12-18 | In the app, text always goes through the director (switch on by default); without Ollama the app asks to start it and never falls back to rules | Suyal's call: the rules alone don't give good pauses or emotion, so a take without the model would sound worse without saying so |
| 2026-12-14 | Each teacher's kit tracks every recording step, studio days included, on its own progress page; the team marks consent and bookings, and the home steps count from the files | Teachers see what is next and how far they are without asking; recording stays locked until consent is recorded; one overview shows the team every teacher, while each kit stays shared with its teacher alone |
| 2026-12-14 | Emotion clips are recorded in the kit's page, like the voice lines | They are checked as they are recorded and sync through Drive, instead of WAVs sent over chat |
| 2026-12-13 | Neither the rules nor stock Audio2Face is production quality; production faces must be learned from real face capture (Tracks 6.4, 6.5) | Your A/B test on Camila. The rules are only a fallback, and stock Audio2Face is trained mostly on English |
| 2026-12-13 | Faces are compared in Unity on Camila, by blind A/B votes saved to a CSV | The 2D previews were too hard to judge. Camila's CC4 shape names fit the ARKit 52 almost one to one, and her CC BoneDriver already turns shapes into jaw, eye and head motion, so both versions are seen as the app will show them |
| 2026-12-12 | Audio2Face runs from its ONNX file with NVIDIA's processing reproduced in Python, not through the C++ SDK | The SDK needs Visual Studio, the CUDA Toolkit and TensorRT installed system-wide (TensorRT behind an NVIDIA login), on a PC that has been bluescreening; ONNX Runtime is already in the app and runs it faster than real time on the CPU |
| 2026-12-12 | Rule-based lips stay the default until people compare them with Audio2Face | On Hinglish Audio2Face opens the mouth less and follows the voice less than on English; looks are judged by eye and, finally, against the teacher's real face (Track 2.4) |
| 2026-12-12 | Fallback lip sync is driven by the aligner's letter timings, not Rhubarb | The aligner already knows which Hindi letter is said when (about 20 ms); Rhubarb's recogniser is English-trained and would be one more program to install |
| 2026-12-12 | Coverage scripts count sounds in the text as read aloud, and fill gaps by greedy choice from templates plus the team's lines | The engines and aligner hear numbers as words and English as its Devanagari spelling; a greedy pick reaches every pilot target in 86 lines, and a native speaker reviews every line |
| 2026-12-12 | Word timings use `ai4bharat/indicwav2vec-hindi` (Apache-2.0), with English words aligned as their Devanagari spelling | The only commercially licensed option with a plain Devanagari character model: WhisperX's Hindi aligner has no licence, Meta's MMS aligner is non-commercial, NVIDIA's Hindi models are under NGC terms, IndicConformer needs remote code. Its low downloads (17k a month, last updated 2022) matter less for a frozen aligner: it is judged by measured accuracy |
| 2026-12-12 | The session sheet pairs device files to takes by their sound, not by file times | Device clocks and card copy order are unreliable; every device heard the same clap and speech, which only the right take shares |
| 2026-12-12 | A device is synced only when the speech after the clap also lines up | Claps look alike: on the demo day another take's clap matched at 0.35, its speech doesn't |
| 2026-12-12 | The master audio is not trimmed | Every derived time is measured from the microphone's first sample, so sync offsets and labels never need shifting |
| 2026-12-12 | The test dataset is generated by code, with named breakages, instead of committed files | No binary data in git, no real person's data, and every breakage is tied to the error it must cause |
| 2026-12-12 | A full check doesn't re-hash raw recordings unless asked (`--raw`); approving a take always re-hashes that take's | Re-hashing about 50 GB per recorded hour on every check would take too long; approval is where raw integrity matters |
| 2026-12-12 | After a withdrawal, `speaker.json` and the signed release are kept; recordings, clips and manifests are removed or marked | Proof of what was agreed and when it ended; the lawyer decides whether to delete them too |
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

Everything is committed and pushed to `main` on the fork
(`D-Suyal/VoiceStudio`), up to `6099587ed` (the teacher progress page, 7.4),
with upstream merged through v0.6.1. The former `lingo/p0-foundation` and
`lingo/teacher-progress` branches went into `main`. `813ff9b1d` added Track 5 data validation; Track 4 data
preparation (import, sync, master audio, face import, word timings, gesture
library, coverage scripts); Track 3 expression and Track 2.5 lip sync for
generated lines; the Unity face importer; raised route-count floors in two
route tests; and steadier browser tests for the rating page.
