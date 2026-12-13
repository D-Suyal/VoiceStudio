# Face capture with an iPhone: from recording to a production lip-sync model

This guide explains how to record a teacher's face with an iPhone, and how those
recordings become a lip-sync model that looks natural on our character. It
covers what to buy, how to set up the room, what happens on a recording day,
what the software does with the files, and the quality bar a model must pass
before it goes into the app.

It adds face detail to the recording day in [data-spec.md](data-spec.md) §8.
The voice and body parts of that day stay as they are: **one recording session
feeds every model.**

## Contents

1. [Why the iPhone matters](#1-why-the-iphone-matters)
2. [The plan at a glance](#2-the-plan-at-a-glance)
3. [What you need](#3-what-you-need)
4. [Phase A: the 1-hour ceiling test](#4-phase-a-the-1-hour-ceiling-test)
5. [Phase B: set up the iPhone (once)](#5-phase-b-set-up-the-iphone-once)
6. [Phase C: set up the room](#6-phase-c-set-up-the-room)
7. [Phase D: a recording session, minute by minute](#7-phase-d-a-recording-session-minute-by-minute)
8. [Phase E: get the files off the iPhone](#8-phase-e-get-the-files-off-the-iphone)
9. [Phase F: processing](#9-phase-f-processing)
10. [Phase G: training](#10-phase-g-training)
11. [Phase H: testing, and when a model may go into the app](#11-phase-h-testing-and-when-a-model-may-go-into-the-app)
12. [How much to record](#12-how-much-to-record)
13. [Best practices and common mistakes](#13-best-practices-and-common-mistakes)
14. [Privacy and consent](#14-privacy-and-consent)
15. [Who does what](#15-who-does-what)
16. [What the software side builds](#16-what-the-software-side-builds)
17. [To confirm on the first recording](#17-to-confirm-on-the-first-recording)

---

## 1. Why the iPhone matters

A lip-sync model learns by example. It hears audio and sees, frame by frame, what
a real face did while saying it. After training, it does the same for new audio,
including the cloned voice our TTS makes. **The model can never look better than
the faces it learned from.** That makes the recordings the most important part.

An iPhone with Face ID has a depth camera (TrueDepth). With the free Live Link
Face app it measures the 52 Apple ARKit face shapes our character uses, 60 times a
second, plus head and eye rotation. These are exactly the channels of our
`face.json` (data-spec §6.8). The recordings therefore need no translation:
the model learns the teacher's real mouth, cheeks, brows, blinks and head motion
in the format Unity already plays.

The two methods tested so far had nothing like this to learn from:

| Method | What it knows | Why it falls short |
|---|---|---|
| Rules (`lingo.expression`) | Hand-written mouth shapes per Hindi letter | No rules capture how real lips move between sounds; some shapes were wrong for Hindi (the pout on व, च, ज, श) |
| Audio2Face (stock NVIDIA model) | Faces of NVIDIA's actors, mostly speaking English | Never saw Hindi or Hinglish; opens the mouth too little and follows the voice loosely on our lines |
| **Our model trained on iPhone capture** | **Our teacher's own face, speaking our kind of lessons** | Limited only by the amount and quality of what we record |

An Android phone can't replace the iPhone. Android has no depth camera with
an equivalent face-shape measurement. Face trackers that work from normal video
exist, but they are noticeably less precise on the lips, which is the part we need
most.

## 2. The plan at a glance

| Phase | What happens | Who | Time |
|---|---|---|---|
| A | **Ceiling test:** a few lines captured, played raw on Camila in Unity | You + operator, then software | 1 hour plus a day of processing |
| B | iPhone set up for recording | Operator | 1 hour, once |
| C | Room set up (iPhone, light, microphone, cameras) | Operator | 45 min per session, less once the setup can stay |
| D | Recording sessions | Teacher + operator | 3 hours each, 60–90 usable minutes |
| E | Files copied off the iPhone and backed up | Operator | 20 min per session |
| F | Processing and checks (automatic), then a review | Software + reviewer | About a day per session |
| G | Training | Software | A few hours to a day per run |
| H | Tests against the real captured face, then the go/no-go | Software + 5 raters | 1 day |

**Phase A is a gate.** If the teacher's real captured face does not look
production-ready on Camila, no model trained on it will. Phase A tells us that
before anyone records hours of data.

## 3. What you need

| Item | Recommended | Why | Notes |
|---|---|---|---|
| iPhone | **iPhone 12 or newer** with Face ID, 128 GB or more. A used one is fine | Face ID means the TrueDepth camera. Newer models stay cooler in long sessions and keep a steady 60 fps | Not an iPhone SE (no Face ID). Use it **only for recording**, not as anyone's personal phone (see §14). The data spec's example is an iPhone 15 |
| Live Link Face app | Free, by Epic Games, from the App Store | Records the 52 face shapes and head and eye angles as a CSV file, plus a reference video with sound | Have the lawyer read its terms of use along with the other open legal items (§14) |
| iPhone mount | Sturdy tripod or desk arm with a phone clamp, adjustable to face height | The phone must not move during a take | Keep the phone upright (portrait), as the app expects |
| Cooling | Small USB desk fan pointed at the back of the phone; no phone case | iPhones slow down when hot and start dropping frames | Most important in summer and in sessions over an hour |
| Charger | 20 W charger and a 2 m cable | Long sessions drain the battery | Charge in breaks. Charging while recording adds heat |
| Microphone | The one in the recording kit, 15–20 cm from the mouth, 48 kHz | The **microphone** is the master audio the model learns from. The iPhone's own sound is only for lining files up | Same chain as the voice recordings (data-spec §8) |
| Light | Two soft LED panels at 45° left and right of the face, at eye height | Even light keeps the reference video useful. The depth camera works best without sunlight | No window behind the teacher or shining onto the face |
| Recording laptop | Runs the recording page (`record.html`) with the line list | Shows the teacher each line and records the microphone | Already set up for the voice kit |
| Storage | The office NAS or a dedicated drive, plus a second backup drive | Face video is personal data and large | See data-spec §10 |

**Optional later:** a head-mounted iPhone rig (a helmet that holds the phone in
front of the face). It keeps the face perfectly framed when the teacher moves a
lot. For seated or standing teaching facing the camera, a tripod is simpler
and gives us head rotation for free, so start with a tripod.

## 4. Phase A: the 1-hour ceiling test

Do this as soon as the iPhone arrives, before the first full session.

1. Set up the iPhone (Phase B) and a simple version of the room (Phase C):
   iPhone, light and microphone. Cameras are not needed.
2. Record **one neutral and range-of-motion take** (§7, step 3), then **three
   takes of 5 lines each** from the listening-test lines, with different
   emotions. Use the clap at the start of each take.
3. Copy the files off the iPhone (Phase E) and send them to the software side.
4. The software side imports them, turns each CSV into a `face.json`, and loads
   them into Unity. You watch the **real captured face** on Camila with the face
   test panel ([unity.md](unity.md)).

What the result tells us:

| What you see | Meaning | Next |
|---|---|---|
| The captured face looks natural on Camila | The route works: a model trained on enough of this can reach the same look | Go on to Phases B–H |
| It looks natural but too strong or too weak in places (lips push out, smile too wide) | Camila's shapes are stronger or weaker than the teacher's | The software side tunes Camila's per-shape strength from the range-of-motion take (§9, step 6), then you look again |
| It looks wrong overall (stiff, jittery, mouth not closing) | The capture itself is poor (light, distance, glasses, heat), or the character setup is | We fix the setup first and repeat Phase A. No training until this passes |

## 5. Phase B: set up the iPhone (once)

Menu names can differ between app versions. If one doesn't match, look for the
closest equivalent.

**iPhone settings**

1. Update iOS, then install **Live Link Face**.
2. Sign in with a company Apple ID made for this phone, not a personal one.
3. Turn **off** iCloud Photos and iCloud Backup, and stop the Live Link Face app
   from backing up to iCloud. Face recordings must not leave the office without a
   decision to do so (§14).
4. **Display & Brightness → Auto-Lock: Never.** The screen must not turn off during
   a take.
5. Use a **Focus or Do Not Disturb** mode that silences everything: no calls,
   notifications or alarms during takes.
6. Turn off **Low Power Mode**.
7. Keep **at least 30 GB free** before each session.

**Live Link Face settings**

1. Mode: **Live Link (ARKit)**. Not MetaHuman Animator: that mode records depth
   video instead of the face-shape CSV our pipeline reads (data-spec §6.5).
2. Recording: **reference video on, with audio.** The video's sound lines the
   CSV up with the microphone. Without it, the face can't be synchronised.
3. Capture rate: **60 fps.** If the app offers only 30 fps on this phone, the phone
   is not suitable.
4. Timecode source: the phone's system clock is enough. The clap and the audio
   alignment do the real syncing (data-spec §8).
5. **Don't use the app's neutral or rest-pose calibration** for training sessions.
   Keep it unset and identical for every session. We record our own neutral face
   at the start of each session (§7, step 3) and correct for it in software, so
   every recording stays raw and comparable.
6. Name the takes with the **slate** field: the session ID, for example
   `ses_20261215_spk001`. The app numbers the takes. The CSV and video of one take
   share a name, which the import relies on ([data-preparation.md](data-preparation.md)).
7. Live streaming to a computer is not needed. Leave the target list empty.

**Test it:** record a 10-second take, open the take list, and check that it has a
video with sound and the face-shape file. Then delete it.

## 6. Phase C: set up the room

```
                 [soft light]                 [soft light]
                       \                          /
                        \     (teacher, seated)  /
                         \          o           /
                                   /|\
                                    |
            [microphone, 15–20 cm from the mouth, out of the face]
                                    |
                            [iPhone, 45–50 cm]
                                    |
                 [main camera, centre, 2–3 m]   [laptop with line list]
        [camera left, 2–3 m]                          [camera right, 2–3 m]
```

**iPhone position**

- Directly in front of the face, **45–50 cm away**, lens at **nose height**,
  upright.
- The face fills most of the preview, from forehead to chin with a little
  margin. The app's face mesh must stay on the face when the teacher turns the
  head about 30° to each side.
- The teacher looks at **the lens or just above it**. That is where the learner
  will be, so eye contact in the data becomes eye contact on the character.
- Nothing between the phone and the face: the microphone and its stand come in
  from the side or below, never in front of the mouth or chin.

**Light**

- Two soft lights at 45°, at eye height, equal brightness. No hard shadows across
  the mouth.
- **No direct sunlight** on the face or the phone. Sunlight is full of infrared
  and disturbs the depth camera. Close blinds.
- No bright light behind the teacher.

**Seat**

- A **fixed chair**, not a swivel chair, if the teacher sits. Standing is fine if
  lessons are taught standing. Keep the same posture in every session.

**Body cameras and calibration board:** as data-spec §8 describes. The iPhone
must not block their view of the hands.

## 7. Phase D: a recording session, minute by minute

### Before the teacher arrives (operator)

1. Room set up as in Phase C. Phone charged, fan on, storage checked.
2. Live Link Face open in ARKit mode with the session ID in the slate.
3. The line list for the session is loaded on the recording page.
4. The session sheet is ready ([data-preparation.md](data-preparation.md),
   step 2).

### The teacher (instructions to read out)

- **Appearance:** no glasses (contact lenses are fine; glasses reflect the
  depth camera's light), hair off the forehead and eyebrows, no hat, no heavy or
  shiny make-up, no chewing gum. Keep the same look in every session: the same
  beard length, the same hairstyle.
- **Delivery:** teach as in a real lesson. The model copies what it sees. Big
  theatrical mouths or mumbling would end up on the character.
- **Read, look up, speak.** Read a line silently on the laptop, then look at the
  lens and say it. Eyes moving across text while speaking teach the model
  reading eyes. One line at a time is fine; the software splits the take.
- **Pauses:** after each line, about one second of rest with the mouth relaxed.
  The model needs to learn what the face does between sentences too.
- **Hands:** gestures are welcome, but keep them below the chin. A hand in front
  of the mouth loses the face for the phone.
- **The clap:** one sharp clap at the start of every take, in view of the phone.

### Step by step

| Step | What | Time |
|---|---|---|
| 1 | Teacher sits in, consent and release check done (Track 5 consent gate) | 5 min |
| 2 | Warm-up: talk freely for a few minutes while the operator watches the face mesh in the app for tracking problems | 5 min |
| 3 | **Neutral and range-of-motion take** (below) | 3 min |
| 4 | Takes of 1–3 minutes: clap, then 5–10 lines with their written emotions | 20–30 min per block |
| 5 | Break every 20–30 minutes: phone off the charger and cooled, teacher rests their voice | 5–10 min |
| 6 | Repeat steps 4–5 | |
| 7 | **Short range-of-motion take** again at the end: neutral, jaw open, smile, pucker, brows up, eyes closed | 1 min |
| 8 | Files off the phone and backed up (Phase E) | 20 min |

### The neutral and range-of-motion take

Hold each pose for **2 seconds**, then relax for 1 second. The operator reads the
list aloud. The teacher keeps the head still unless the pose says otherwise.

1. Neutral face for **5 seconds**: eyes on the lens, lips lightly closed, face relaxed
2. Jaw open as wide as comfortable
3. Jaw to the left, then to the right
4. Jaw forward
5. Big smile, then a closed-lip smile
6. Smile on the left only, then the right only
7. Sad mouth (corners down)
8. Lips pressed together hard
9. Kiss (pucker)
10. "Oo" (funnel)
11. Both lips rolled in
12. Upper lip raised (sneer)
13. Lower lip pulled down
14. Cheeks puffed
15. Brows up, then brows down (frown), then worried (inner brows up)
16. Eyes closed, then squint, then wide open
17. Eyes look left, right, up, down, without moving the head
18. Head turns left, right, up, down, then tilts left and right
19. Tongue out
20. Say slowly: **पा बा मा, आ ई ऊ, फा वा, ता दा ना, सा शा**
21. Neutral face again for 5 seconds

This take is used for three things. It sets the teacher's neutral face for the
session. It checks that the phone measured every shape. And it calibrates how
strongly Camila's shapes respond (§9, step 6).

### What the operator watches during takes

- The face mesh in the app stays on the face. If it disappears or jumps, note the
  take on the session sheet and redo it.
- The phone's temperature after each block. If it is hot to touch, take the break
  early.
- The teacher's eyeline: on the lens, not on the laptop, while speaking.
- After each take: the take appears in the app's list with a thumbnail.

## 8. Phase E: get the files off the iPhone

Each take is a pair of files with the same name: `<name>.csv` (the face shapes)
and `<name>.mov` (the reference video with sound).

1. Copy the session's takes to the dump folder of the recording day, into the
   `iphone\` folder ([data-preparation.md](data-preparation.md), step 1).
   - On **Windows**: the Apple Devices app → the iPhone → Files → Live Link Face,
     then drag the take files out. Or connect with a cable and use the app's own
     share option.
   - On a **Mac**: AirDrop from the app's take list.
2. Check the count: every take on the session sheet has both files.
3. Copy the dump folder to the second backup drive.
4. **Only after both copies are checked**, delete the takes from the phone.

Do not rename, trim or open-and-save the files. Raw files are never edited
(data-spec §1).

## 9. Phase F: processing

Steps 1–5 and the checks already exist and run automatically
([data-preparation.md](data-preparation.md), [data-validation.md](data-validation.md)).
Steps 6–8 are new for face training (§16).

| Step | What it does | Status |
|---|---|---|
| 1. Import | Copies, checksums and renames files to take IDs | Built |
| 2. Sync | Finds the clap and aligns the iPhone video's sound with the microphone to within a few milliseconds | Built |
| 3. Master audio | Cuts the take's `audio.wav` at 48 kHz | Built |
| 4. Word and letter timings | Aligns the script text to the audio | Built |
| 5. Face import | CSV → `face.json` at exactly 60 fps on the audio's timeline, angles in degrees | Built |
| 6. Neutral and range of motion | Reads the session's range-of-motion take: the teacher's neutral face, the highest value of each shape, and a check that every shape moved. It also sets Camila's per-shape strength | To build |
| 7. Clean the training targets | Removes the small jitter the phone adds. It also makes sure the lips are closed on प, ब, म where the timings say so, because the phone sometimes misses a full closure | To build |
| 8. Checks | Dropped and frozen frames, values out of range, tracking gaps, sync error | Built (face checks); range-of-motion checks to add |
| 9. Review and approval | A reviewer confirms the emotion labels and approves the takes | Built |
| 10. Manifest | Freezes the approved takes into a numbered training set | Built |

**Reject a take** if the checks find more than 1% dropped frames, a tracking gap
longer than half a second during speech, or a sync error above 16 ms. Retake it
in the next session if needed.

## 10. Phase G: training

Two models are trained from the same recordings and compared (plan Track 6.4
and 6.5).

### Model 1: `lingo-face`, our own model (first)

- **Input:** the line's audio, its emotion and intensity, and which teacher it is.
- **Output:** the 52 face shapes plus head and eye angles at 60 fps: a
  `face.json` like the capture.
- **How it hears:** through the speech encoder of our Hindi word-timing model,
  `ai4bharat/indicwav2vec-hindi`. It is Apache-2.0, already licence-reviewed and
  pinned in our model records. It was trained on Hindi speech, so it already
  tells Hindi sounds apart, which is what lip sync needs. It stays frozen; only a
  small decoder on top is trained.
- **What it is trained to get right:** the shapes frame by frame, how fast they
  change (so the mouth doesn't swim), and lip closure on प, ब, म.
- **Why this design:** with 2–4 hours of one teacher, a small model on a strong
  pre-trained encoder learns reliably. Bigger generative models need far more
  data. It trains in hours on the office PC's graphics card, and it is ours to
  retrain whenever more data arrives.

### Model 2: Audio2Face fine-tuned on our data (second)

NVIDIA's training framework (Apache-2.0) fine-tunes Audio2Face-3D on new
recordings. Our ARKit capture is turned into the 3D face motion it trains on.
This needs Docker in WSL2 on the PC. It starts from a model that already speaks
well in English and adds our Hinglish.

### Rules for every training run

- **Test set first.** Before any training, 10% of the takes plus **one whole
  session** are set aside and never trained on. All comparisons use them.
- Every trained model records which manifest it learned from (Track 5).
- **The PC must be stable.** Training loads the graphics card for hours. The
  bluescreen problem on the office PC must be fixed before long runs.

## 11. Phase H: testing, and when a model may go into the app

A model goes into the app only when it passes **all** of these on the test set:

| Check | Pass |
|---|---|
| Lips close on प, ब, म | At least 95% of them |
| Mouth opening follows the real captured face | Correlation of jaw opening with the capture at least 0.8 |
| Better than what we have | Lower error than the rules and stock Audio2Face on every mouth channel |
| **Blind test against the real face** | 5 people each watch 20 test lines on Camila in the Unity A/B panel: the model against the teacher's real captured face, in random order. The model is chosen as more natural, or "can't tell", in at least **40%** of votes (50% would mean nobody can tell them apart) |
| Works on TTS audio | 20 TTS lines in the teacher's cloned voice: all 5 people agree they would ship them |

The last check matters because in the app the model hears our TTS voice, not a
microphone recording. Recording the teacher with the same microphone chain used
for voice training keeps the two close.

## 12. How much to record

| Stage | Usable speech | What it gives |
|---|---|---|
| Pilot | 30 minutes | Proves the pipeline end to end. A first model will move, but won't pass the gate |
| Good | 2 hours | A model that should pass the gate on lesson-style speech |
| Best | 4 hours | Covers all 8 emotions well, and the less common sounds and gestures |

- **About 3 sessions of 3 hours** give 2–4 usable hours (data-spec §8: 60–90
  usable minutes per session).
- **Every emotion at least 10 minutes**, more for the common ones (explaining,
  encouraging, neutral). The coverage dashboard (Track 5) tracks this.
- **Content:** about 70% real lesson delivery and 30% coverage script (data-spec
  §2). The coverage script makes sure every Hindi and English sound appears
  often enough ([data-preparation.md](data-preparation.md)).
- **Per teacher:** each teacher whose voice we clone needs their own recordings.
  Their face moves differently from anyone else's.

## 13. Best practices and common mistakes

**Do**

- Run the ceiling test (Phase A) before the full sessions.
- Record the neutral and range-of-motion take at the start of **every** session.
- Keep the setup identical across sessions: phone position, light, chair,
  teacher's look. Mark the tripod and chair positions on the floor with tape.
- Watch the face mesh during takes and redo a take as soon as tracking drops.
- Let the teacher read, look up, then speak.
- Copy and back up the files the same day; delete from the phone only after two
  checked copies.

**Don't**

- Don't record in sunlight or with a window shining on the face.
- Don't record with glasses on.
- Don't let the phone get hot: breaks every 20–30 minutes, fan on, no case.
- Don't use the app's neutral calibration for training sessions.
- Don't switch the app to MetaHuman Animator mode.
- Don't put the microphone, a script stand or hands in front of the mouth.
- Don't edit, trim or rename the raw files.
- Don't use a personal phone, or one that backs up to iCloud.

## 14. Privacy and consent

- A recording of someone's face is personal data. In India it falls under the
  Digital Personal Data Protection Act. The teacher's signed release must cover
  face capture, model training and commercial use of the outputs. The consent
  gate (Track 5) blocks takes without it.
- The recording phone stays in the office. No personal Apple ID, no iCloud
  backup, no other apps that sync photos.
- Raw files live on the NAS or dedicated drive, with limited access, never in git
  (data-spec §10).
- **For the lawyer**, together with the open items in data-spec §11: the Live Link
  Face terms of use for recordings made for commercial training.
- If a teacher withdraws, the withdrawal tool removes their recordings and lists
  the models to retrain (data-spec §10).

## 15. Who does what

| Person | Does |
|---|---|
| You (project lead) | Buys the phone, books the teacher and room, gets the release signed, watches the ceiling test and the final blind test |
| Operator | Phases B, C and E; runs the session; watches tracking, heat and eyeline; keeps the session sheet |
| Teacher | Phase D: warm-up, range-of-motion take, lessons and coverage lines |
| Reviewer | Confirms emotion labels and approves takes (Track 5) |
| Raters (5) | The blind test in Phase H |
| Software side | Phases F–H and the items in §16 |

## 16. What the software side builds

| Item | Plan track | Status |
|---|---|---|
| Import, sync, audio, timings, `face.json`, checks, manifests | 4, 5 | Built |
| Unity player with blind A/B panel | 7.3 | Built ([unity.md](unity.md)) |
| A/B panel compares any two face sources (model against real capture), not only rules and Audio2Face | 7.3, 2.4 | To build, before Phase A |
| Neutral and range-of-motion step; Camila's per-shape strength from it | 4.5, 7.3 | To build, for Phase A |
| Cleaning of training targets (jitter, lip closure on प ब म) | 4.5 | To build |
| Range-of-motion checks in `qc.json` | 5.3 | To build |
| `lingo-face` trainer, with live progress and a model card | 6.4 | To build |
| Audio2Face fine-tune | 6.5 | To build |
| Comparison report and the go/no-go checks of Phase H | 2.4 | To build |

## 17. To confirm on the first recording

| Question | How we check |
|---|---|
| Are the CSV's head and eye angles in radians or degrees? | A known head turn in the range-of-motion take (`CSV_ANGLE_UNIT` in `lingo/data/face.py`) |
| Does the app's video carry a timecode matching the CSV? | `take.json` → `sync` after import ([data-preparation.md](data-preparation.md)) |
| Does the phone hold 60 fps for a 30-minute block? | Dropped-frame count in `qc.json` |
| Does the capture look natural on Camila? | Phase A |
