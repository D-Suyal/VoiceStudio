# Lingo training data: specification

Status: draft v1, 2026-12-11. Companion to [requirements.md](requirements.md).

This document defines the data we record and prepare to train our custom models:
speech, face, emotion, eyes and head, and hands and body. It covers what we
record, how we turn it into training files, and exactly what each file looks
like.

## 1. The idea in one paragraph

A teacher performs a short scripted passage while four things record at once: a
microphone, an iPhone filming their face, and 2–3 cameras filming their upper
body. One such recording is a **take**. Every take produces data for **all**
models at once:

- the audio and text train the voice,
- the face capture trains lip sync, expression, eyes and head,
- the camera footage trains hands and body,
- the emotion written in the script labels everything.

Raw recordings are never edited. Tools turn them into clean **derived** files.
Training lists, called **manifests**, point at those files.

**Training data uses the same file formats as our generated output.** The
`face.json`, `body.bvh` and `emotion.json` a model learns from look exactly like
the ones it later produces for Unity. That means one importer and one viewer
serve both.

## 2. Decisions this spec is built on

| Topic | Decision |
|---|---|
| Emotion labels | 8 teaching emotions with intensity 1–3, extensible (§5.1) |
| How emotions are labelled | Directed recording: the script states the emotion, the teacher performs it, a reviewer confirms |
| Body scope | Upper body and all finger joints; legs stay idle |
| Device sync | Clap at the start of each take, then automatic alignment of the audio tracks |
| Recording content | About 70% real lessons and 30% a written coverage script |
| Cameras | 2–3 cameras, combined into 3D with FreeMoCap |
| Gesture labels | People mark key gestures in Label Studio |
| Storage | Local disk or office NAS, never in git, with a second-drive backup |

## 3. What each model learns from

| Model | Learns to turn… | …into | Files used | Pilot | Target per teacher |
|---|---|---|---|---|---|
| Voice (TTS fine-tune) | text + emotion | audio | `segments/*.wav`, `transcript.json`, `emotion.json` | 30 min | 1 h+ (at least 10 min) |
| Face and lip sync | audio + emotion | 52 face shapes per frame | `audio.wav`, `face.json`, `emotion.json` | 30 min | 2–4 h |
| Eyes, brows, head | audio + emotion | eye, brow and head curves | the same `face.json` (it holds these channels) | 30 min | 2–4 h |
| Hands and body | audio + text + emotion | upper-body and finger motion | `audio.wav`, `body.bvh`, `transcript.json`, `emotion.json`, `gestures.json` | 30 min | 2–4 h |
| Emotion tagger (text) | a script sentence | emotion + intensity | `script.json` and the reviewed `emotion.json` | 300 sentences | 100+ sentences per emotion |

Because one take feeds every model, **2–4 recorded hours per teacher covers all
models**. Plan for about 1.5× that in studio time, since retakes and setup are
cut.

## 4. Folder layout

```
lingo-data/                              ← on local disk or NAS, never in git
├── taxonomies/
│   ├── emotions.v1.json                 ← the emotion list (§5.1)
│   ├── gestures.v1.json                 ← the gesture list (§5.2)
│   └── skeleton.v1.json                 ← bone list and hierarchy (§5.3)
├── scripts/
│   └── scr_0007.json                    ← what to say, with emotion and gesture cues (§6.1)
├── speakers/
│   └── spk_001/
│       ├── speaker.json                 ← who (§6.2)
│       └── consent/                     ← signed releases; access-restricted
├── sessions/
│   └── ses_20261215_spk001/
│       ├── session.json                 ← devices, room, calibration (§6.3)
│       ├── calibration/                 ← ChArUco board videos, one per camera
│       └── takes/
│           └── tk_0001/
│               ├── take.json            ← the index of this take (§6.4)
│               ├── raw/                 ← exactly as recorded; never edited
│               │   ├── audio_mic.wav
│               │   ├── face_iphone.csv
│               │   ├── face_iphone.mov
│               │   ├── cam_a.mp4
│               │   ├── cam_b.mp4
│               │   └── cam_c.mp4
│               ├── derived/             ← produced by tools; can be rebuilt
│               │   ├── audio.wav        ← synced, trimmed master audio
│               │   ├── segments/        ← one wav per sentence (voice training)
│               │   ├── transcript.json
│               │   ├── emotion.json
│               │   ├── emotion.relabel.json ← second labeller, on about 10% of takes (§6.7)
│               │   ├── face.json
│               │   ├── body_points.npz  ← 3D landmark points before retargeting
│               │   ├── body.bvh
│               │   ├── gestures.json
│               │   └── qc.json
│               └── review.json          ← human sign-off (§6.12)
├── withdrawals.json                     ← record of consent withdrawals, no personal details (§10)
├── library/
│   └── gestures/                        ← clips cut from takes for the gesture library
│       ├── index.json
│       └── g_000123.bvh
└── manifests/                           ← training lists, rebuilt on demand (§7)
    ├── v001/
    │   ├── tts.jsonl
    │   ├── face.jsonl
    │   ├── gesture.jsonl
    │   ├── emotion_text.jsonl
    │   └── splits.json
    └── v002/ …
```

Naming rules: lowercase, no spaces, and IDs that never get reused (`spk_001`,
`scr_0007`, `ses_YYYYMMDD_spkNNN`, `tk_NNNN`). Times are in **seconds from the
start of `derived/audio.wav`**. Frame data is at a fixed rate: **face 60 fps,
body 30 fps**.

## 5. Shared vocabularies (taxonomies)

Taxonomies are versioned. Adding an emotion creates `emotions.v2.json`, and every
label file records the version it uses, so older data stays valid.

### 5.1 Emotions: `taxonomies/emotions.v1.json`

```json
{
  "version": 1,
  "intensity": { "1": "low", "2": "medium", "3": "high" },
  "emotions": [
    { "id": "neutral",     "label": "Neutral",      "note": "Plain delivery, no colour" },
    { "id": "explaining",  "label": "Explaining",   "note": "Calm, clear, steady teaching voice" },
    { "id": "encouraging", "label": "Encouraging",  "note": "Warm, supportive: 'you can do this'" },
    { "id": "excited",     "label": "Excited",      "note": "High energy: 'look at this!'" },
    { "id": "serious",     "label": "Serious",      "note": "Emphatic, important point, warning" },
    { "id": "questioning", "label": "Questioning",  "note": "Curious, asking, inviting a reply" },
    { "id": "praising",    "label": "Praising",     "note": "Happy, congratulating: 'shabash!'" },
    { "id": "empathetic",  "label": "Empathetic",   "note": "Gentle, concerned: 'it's okay to get it wrong'" }
  ]
}
```

The pipeline also stores how each emotion maps to the speech engine's style
prompt and to Audio2Face's emotion inputs. That mapping lives in one place,
`emotion_map.v1.json`, and is defined in the implementation plan.

### 5.2 Gestures: `taxonomies/gestures.v1.json`

```json
{
  "version": 1,
  "gestures": [
    { "id": "beat",       "note": "Small rhythmic hand movement on stressed words" },
    { "id": "pointing",   "note": "Points at board, self, student or object", "fields": ["target"] },
    { "id": "counting",   "note": "Shows numbers with fingers",               "fields": ["count"] },
    { "id": "iconic",     "note": "Shows a shape, size or action ('this big', 'goes up')" },
    { "id": "metaphoric", "note": "Abstract idea ('on one hand… on the other')" },
    { "id": "emblem",     "note": "Fixed sign: thumbs up, namaste, OK", "fields": ["sign"] },
    { "id": "rest",       "note": "Hands at rest or idle" }
  ],
  "hands": ["left", "right", "both"],
  "pointing_targets": ["board", "self", "viewer", "left", "right", "down"]
}
```

Head gestures (nod, shake, tilt) are **not** labelled. The model learns them from
the head channels in `face.json`. Eye movement is never labelled.

### 5.3 Skeleton: `taxonomies/skeleton.v1.json`

The skeleton uses Unity Humanoid bone names, so clips import into Unity without
renaming: 44 bones, upper body plus fingers.

```json
{
  "version": 1,
  "fps": 30,
  "units": "metres",
  "up_axis": "Y",
  "root": "Hips",
  "bones": [
    "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "LeftThumbProximal", "LeftThumbIntermediate", "LeftThumbDistal",
    "LeftIndexProximal", "LeftIndexIntermediate", "LeftIndexDistal",
    "LeftMiddleProximal", "LeftMiddleIntermediate", "LeftMiddleDistal",
    "LeftRingProximal", "LeftRingIntermediate", "LeftRingDistal",
    "LeftLittleProximal", "LeftLittleIntermediate", "LeftLittleDistal",
    "RightShoulder", "…same 19 bones for the right side…"
  ],
  "idle_legs": true,
  "head_source": "face.json"
}
```

Head rotation comes from the iPhone capture (`face.json`), which is more accurate
than video, and overrides the `Head` bone. The `Hips` bone stays fixed and the
legs keep an idle pose.

## 6. File-by-file specification

### 6.1 Script: `scripts/scr_0007.json`

The script is written before recording. Each line says what to say, with which
emotion, and optionally which gesture to use. Gesture cues are suggestions; the
labeller records what the teacher actually did.

```json
{
  "id": "scr_0007",
  "kind": "lesson",
  "title": "Fractions: introduction",
  "language": "hi-en",
  "lines": [
    { "id": "l01", "text": "नमस्ते बच्चों! आज हम fractions के बारे में पढ़ेंगे।",
      "emotion": "excited", "intensity": 2, "gesture_cue": "emblem:namaste" },
    { "id": "l02", "text": "Fraction का मतलब है किसी चीज़ का एक हिस्सा।",
      "emotion": "explaining", "intensity": 2 },
    { "id": "l03", "text": "अगर एक pizza के 4 टुकड़े करें, तो हर टुकड़ा one-fourth है।",
      "emotion": "explaining", "intensity": 2, "gesture_cue": "counting:4" },
    { "id": "l04", "text": "क्या आप बता सकते हो कि 2 टुकड़े कितने हुए?",
      "emotion": "questioning", "intensity": 2, "gesture_cue": "pointing:viewer" },
    { "id": "l05", "text": "बिलकुल सही! शाबाश!",
      "emotion": "praising", "intensity": 3, "gesture_cue": "emblem:thumbs_up" }
  ],
  "coverage_tags": ["numbers", "code_switch", "question", "praise"]
}
```

`kind` is either `lesson` (real curriculum, about 70%) or `coverage` (written to
guarantee every emotion, Hindi and English sounds, numbers and dates, and every
gesture type, about 30%).

### 6.2 Speaker: `speakers/spk_001/speaker.json`

```json
{
  "id": "spk_001",
  "display_name": "Teacher A",
  "gender": "female",
  "age_band": "30-40",
  "languages": ["hi", "en"],
  "handedness": "right",
  "consent": {
    "file": "consent/release_2026-12-10.pdf",
    "covers": ["voice", "face", "body_motion", "model_training", "commercial_use_of_outputs"],
    "signed": "2026-12-10",
    "withdrawal_contact": "data@yourcompany.example"
  }
}
```

Use an alias in `display_name`. The real name stays only in the signed release.

### 6.3 Session: `sessions/ses_20261215_spk001/session.json`

```json
{
  "id": "ses_20261215_spk001",
  "speaker": "spk_001",
  "date": "2026-12-15",
  "room": "Studio 1",
  "devices": {
    "mic":    { "model": "USB condenser / lavalier", "sample_rate": 48000, "bit_depth": 24 },
    "iphone": { "model": "iPhone 15", "app": "Live Link Face", "mode": "ARKit", "fps": 60 },
    "cameras": [
      { "id": "cam_a", "position": "front-left",  "height_m": 1.4, "fps": 60, "resolution": "1920x1080" },
      { "id": "cam_b", "position": "front-right", "height_m": 1.4, "fps": 60, "resolution": "1920x1080" },
      { "id": "cam_c", "position": "front-centre","height_m": 1.6, "fps": 60, "resolution": "1920x1080" }
    ]
  },
  "calibration": { "board": "ChArUco 7x5", "files": ["calibration/cam_a.mp4", "calibration/cam_b.mp4", "calibration/cam_c.mp4"] },
  "notes": "Plain grey background, sleeves rolled up."
}
```

### 6.4 Take: `takes/tk_0001/take.json`

This is the index of one take. It lists every file, how the devices were lined
up, and where the take is in processing.

```json
{
  "id": "tk_0001",
  "session": "ses_20261215_spk001",
  "speaker": "spk_001",
  "script": "scr_0007",
  "lines": ["l01", "l02", "l03", "l04", "l05"],
  "attempt": 2,
  "raw": {
    "audio": "raw/audio_mic.wav",
    "face_csv": "raw/face_iphone.csv",
    "face_video": "raw/face_iphone.mov",
    "cameras": { "cam_a": "raw/cam_a.mp4", "cam_b": "raw/cam_b.mp4", "cam_c": "raw/cam_c.mp4" }
  },
  "sync": {
    "method": "clap+xcorr",
    "reference": "audio",
    "offsets_s": { "face_csv": -0.412, "cam_a": 1.087, "cam_b": 1.093, "cam_c": 1.101 },
    "max_error_ms": 6
  },
  "duration_s": 41.8,
  "status": "approved",
  "pipeline_version": "0.1.0"
}
```

`status` moves through `recorded` → `processed` → `labelled` → `approved`, or ends
at `rejected`. Only `approved` takes go into manifests.

### 6.5 Raw face capture: `raw/face_iphone.csv`

This is exported by Live Link Face in **ARKit mode**. The other mode, MetaHuman
Animator, records depth video instead of this file. Each row is one frame at
60 fps, with 52 face-shape columns plus head and eye angles:

```
Timecode,BlendshapeCount,EyeBlinkLeft,EyeLookDownLeft,…,JawOpen,…,TongueOut,HeadYaw,HeadPitch,HeadRoll,LeftEyeYaw,LeftEyePitch,LeftEyeRoll,RightEyeYaw,RightEyePitch,RightEyeRoll
10:21:04:12.000,61,0.031,0.102,…,0.284,…,0.000,0.051,-0.022,0.004,0.041,0.010,0.000,0.039,0.012,0.000
```

We never edit this file. The import step converts it into `face.json` (§6.8). We
confirm the exact column units during the pilot.

### 6.6 Transcript with timings: `derived/transcript.json`

This file records what was actually said and when, down to each word. A
forced-alignment tool produces it from the audio and the script text. A reviewer
corrects the text if the teacher went off-script.

```json
{
  "format": "lingo.transcript/1",
  "language": "hi-en",
  "sentences": [
    { "id": "l03", "start": 7.84, "end": 12.61,
      "text": "अगर एक pizza के 4 टुकड़े करें, तो हर टुकड़ा one-fourth है।",
      "spoken": "अगर एक pizza के चार टुकड़े करें, तो हर टुकड़ा one-fourth है।",
      "words": [
        { "w": "अगर", "start": 7.84, "end": 8.10 },
        { "w": "एक", "start": 8.10, "end": 8.31 },
        { "w": "pizza", "start": 8.31, "end": 8.77, "lang": "en" },
        { "w": "चार", "start": 9.02, "end": 9.35 }
      ]
    }
  ]
}
```

`text` is the script as written; `spoken` is what was said, with numbers written
as words. Voice training uses `spoken`, so the model learns how numbers are read.
Each word may carry a `score` (0–1): the aligner's confidence that the word is
said there; a low score means the teacher probably went off-script there
([data-preparation.md](data-preparation.md)).

### 6.7 Emotion labels: `derived/emotion.json`

There is one entry per sentence. The label starts as the script's emotion
(`source: directed`), and a reviewer confirms or corrects it.

```json
{
  "format": "lingo.emotion/1",
  "taxonomy": "emotions.v1",
  "segments": [
    { "sentence": "l01", "start": 0.62, "end": 4.10, "emotion": "excited",     "intensity": 2, "source": "directed", "review": "confirmed" },
    { "sentence": "l04", "start": 13.05,"end": 16.40, "emotion": "questioning", "intensity": 2, "source": "directed", "review": "confirmed" },
    { "sentence": "l05", "start": 16.90,"end": 18.35, "emotion": "praising",    "intensity": 3, "source": "directed", "review": "changed", "was": { "intensity": 2 } }
  ]
}
```

On about 10% of takes a second person labels the emotions again, without
seeing the first labels, into `emotion.relabel.json` (same format). Agreement
between the two is measured with Cohen's kappa; below 0.7 the labellers get a
retraining note (docs/lingo/data-validation.md).

### 6.8 Face animation: `derived/face.json`

This is the same format our generator outputs for Unity.

```json
{
  "format": "lingo.face/1",
  "fps": 60,
  "start": 0.0,
  "frame_count": 2508,
  "channels": [
    "eyeBlinkLeft", "eyeLookDownLeft", "…the 52 Apple ARKit names in Apple's order…", "tongueOut",
    "headYaw", "headPitch", "headRoll",
    "leftEyeYaw", "leftEyePitch", "rightEyeYaw", "rightEyePitch"
  ],
  "units": { "blendshapes": "0..1", "angles": "degrees" },
  "frames": [
    [0.031, 0.102, "…59 more numbers…"],
    [0.029, 0.098, "…"]
  ]
}
```

There are 52 face shapes plus 3 head and 4 eye angles: 59 numbers per frame.
Frame 0 lines up with time 0 of `audio.wav`. Brows are the channels
`browDownLeft`, `browDownRight`, `browInnerUp`, `browOuterUpLeft` and
`browOuterUpRight`. Blinks are `eyeBlinkLeft` and `eyeBlinkRight`.

### 6.9 Body animation: `derived/body.bvh`

This is a standard BVH motion file on the skeleton from §5.3, at 30 fps, aligned
to `audio.wav`. BVH is plain text that Blender and most tools read; for Unity
we export the same motion as FBX. Its structure:

```
HIERARCHY
ROOT Hips
{
  OFFSET 0.00 1.00 0.00
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  { …Chest → UpperChest → Neck → Head, Shoulder → UpperArm → LowerArm → Hand → 15 finger bones per hand… }
}
MOTION
Frames: 1254
Frame Time: 0.0333333
0.00 1.00 0.00 0.0 0.0 0.0 1.2 -0.4 …
```

Before retargeting, `body_points.npz` keeps the raw 3D landmark points from
FreeMoCap: 33 body points and 21 per hand, each with x, y, z and a confidence
value per frame. We keep it so retargeting can be redone with a different
character. It holds three arrays at 30 fps: `body` (frames × 33 × 4, MediaPipe
pose order), `left_hand` and `right_hand` (frames × 21 × 4); the last value of
each point is its confidence (0–1).

### 6.10 Gesture labels: `derived/gestures.json`

Labellers mark these segments in Label Studio while watching the video with sound.

```json
{
  "format": "lingo.gestures/1",
  "taxonomy": "gestures.v1",
  "segments": [
    { "id": "g1", "start": 0.70, "end": 2.10, "type": "emblem",   "hand": "both",  "sign": "namaste", "library": true },
    { "id": "g2", "start": 8.95, "end": 10.40,"type": "counting", "hand": "right", "count": 4, "anchor_word": "चार", "library": true },
    { "id": "g3", "start": 13.20,"end": 14.05,"type": "pointing", "hand": "right", "target": "viewer", "library": true },
    { "id": "g4", "start": 5.10, "end": 7.60, "type": "beat",     "hand": "both",  "library": false }
  ],
  "annotator": "ann_02",
  "reviewed_by": "rev_01"
}
```

Segments with `"library": true` are cut into the gesture library (§6.13).

### 6.11 Quality checks: `derived/qc.json`

Tools fill this in automatically (`python -m lingo.validate qc`). Failures
block approval. A check whose input file doesn't exist is `skipped`.

```json
{
  "pass": true,
  "checked_at": "2026-12-16T10:02:11+00:00",
  "checks": {
    "audio": { "pass": true, "peak_dbfs": -3.2, "clipping": false, "noise_floor_dbfs": -62, "sample_rate": 48000 },
    "sync":  { "pass": true, "max_error_ms": 6, "limit_ms": 16 },
    "face":  { "pass": true, "dropped_frames_pct": 0.2, "frozen_frames_pct": 0.0, "out_of_range_frames_pct": 0.0, "limit_pct": 1.0 },
    "body":  { "pass": true, "low_confidence_frames_pct": 2.8, "limit_pct": 5.0, "hand_occlusion_pct": 4.1,
               "bone_length_cv_pct": { "left_upper_arm": 2.1 }, "jitter": 0.0011 },
    "transcript": { "pass": true, "alignment_score": 0.93, "lines_covered": 5, "lines": 5 },
    "labels": { "pass": true, "emotion_reviewed": true, "gestures_reviewed": true }
  }
}
```

The limits are in `lingo/validate/quality.py`: the ones above from this spec,
and first values for the rest (noise floor −50 dBFS, frozen face frames 1%,
hands hidden 20%, arm-length variation 10%), to be confirmed on the pilot.

### 6.12 Human sign-off: `review.json`

```json
{ "reviewer": "rev_01", "date": "2026-12-16", "decision": "approved", "notes": "Line l05 intensity raised to high." }
```

### 6.13 Gesture library: `library/gestures/index.json`

Each entry is a reusable clip cut from a labelled take. Until the AI gesture model
is trained, the generator places these clips by script tags and speech stress.

```json
{
  "version": 1,
  "clips": [
    { "id": "g_000123", "file": "g_000123.bvh", "type": "counting", "count": 4, "hand": "right",
      "duration_s": 1.45, "emotion": "explaining", "speaker": "spk_001",
      "source": { "take": "tk_0001", "start": 8.95, "end": 10.40 } }
  ]
}
```

## 7. Manifests: what the trainers read

A manifest is a list with one JSON object per line. A build script regenerates
it from approved takes. Each trainer's own input format is produced from these
by a small converter, so we never re-record data for a new model.

`tts.jsonl`, one line per sentence:

```json
{"audio": "sessions/ses_20261215_spk001/takes/tk_0001/derived/segments/l03.wav", "text": "अगर एक pizza के चार टुकड़े करें, तो हर टुकड़ा one-fourth है।", "speaker": "spk_001", "emotion": "explaining", "intensity": 2, "duration": 4.77, "split": "train"}
```

`face.jsonl` and `gesture.jsonl`, one line per take:

```json
{"take": "tk_0001", "audio": ".../derived/audio.wav", "face": ".../derived/face.json", "emotion": ".../derived/emotion.json", "speaker": "spk_001", "split": "train"}
{"take": "tk_0001", "audio": ".../derived/audio.wav", "body": ".../derived/body.bvh", "transcript": ".../derived/transcript.json", "emotion": ".../derived/emotion.json", "gestures": ".../derived/gestures.json", "speaker": "spk_001", "split": "train"}
```

`emotion_text.jsonl`, for the script-to-emotion tagger:

```json
{"text": "क्या आप बता सकते हो कि 2 टुकड़े कितने हुए?", "previous": "अगर एक pizza के 4 टुकड़े करें…", "emotion": "questioning", "intensity": 2, "split": "train"}
```

`splits.json`: the split into train (80%), validation (`val`, 10%) and test
(10%) is made **by take, never by frame or sentence**, so the test set holds
unseen recordings. Some scripts are held out entirely to test on new content.

`manifest.json` lists the takes and speakers, every manifest file's SHA-256,
the SHA-256 of every data file the lines point to, and one content hash over
all of them. A version is built once (`python -m lingo.validate manifest`),
its files are made read-only, and it is never rewritten. A trained model's
card records the version and its content hash; `verify` recomputes every hash,
so a model always points at exactly the data it saw.

## 8. How a recording day works

Face capture in detail (iPhone settings, the range-of-motion take, what the
operator watches): [face-capture.md](face-capture.md).

1. **Setup (about 45 minutes).**
   - Use a quiet room and a plain background, with even light from the front.
   - The teacher wears plain clothes that contrast with skin, with sleeves above
     the wrists.
   - Attach the microphone 15–20 cm from the mouth, recording at 48 kHz.
   - Mount the iPhone at face height about 50 cm away, with the face filling the
     frame and the app in ARKit mode.
   - Place the cameras front-left, front-right and front-centre at chest-to-head
     height, 2–3 m away. Every camera must see both hands. Record at 60 fps.
2. **Calibration (5 minutes).** Slowly move a printed ChArUco board in front of
   all cameras. FreeMoCap uses this footage to learn where each camera stands.
   Redo it if any camera moves.
3. **Each take (1–3 minutes).**
   1. Start all devices.
   2. The teacher claps once, clearly visible.
   3. They perform 5–10 script lines with the written emotions.
   4. Stop the devices.

   The clap shows up as a sharp spike in every recording. Software finds it, then
   matches the audio waveforms to line the devices up to within a few
   milliseconds. Nobody has to sync anything by hand.
4. **Pace.** Take breaks every 20–30 minutes. Expect about 60–90 usable minutes
   in a 3-hour session.
5. **End of day.** Copy everything to the NAS, run the import (§9), and back up
   to the second drive.

## 9. From raw files to training data (processing steps)

How to run each step: [data-preparation.md](data-preparation.md) (steps 1–5,
12's gesture library) and [data-validation.md](data-validation.md) (steps
10–12).

| Step | Tool | Produces |
|---|---|---|
| 1. Ingest: copy, checksum, rename to the IDs | Import script | `raw/*`, `take.json` |
| 2. Sync devices | Clap detection + audio alignment | `take.json` → `sync` |
| 3. Trim and master audio | ffmpeg / VoiceStudio audio tools | `derived/audio.wav` |
| 4. Word timings | Forced aligner (licence checked in the plan) | `transcript.json`, `segments/*.wav` |
| 5. Face import | CSV converter: resample to 60 fps, shift by the sync offset | `face.json` |
| 6. 3D body and hands | FreeMoCap (MediaPipe inside), using the session calibration | `body_points.npz` |
| 7. Retarget to our skeleton | Blender script | `body.bvh` |
| 8. Emotion labels | Copied from the script, then human review | `emotion.json` |
| 9. Gesture labels | Label Studio (Apache-2.0), then a converter | `gestures.json` |
| 10. Quality checks | QC script | `qc.json` |
| 11. Sign-off | Reviewer | `review.json`, status `approved` |
| 12. Build training lists | Manifest builder | `manifests/vNNN/*` |

Steps 1–7, 10 and 12 run automatically. Steps 8, 9 and 11 are human work: plan
about 1–2 hours of labelling per recorded hour.

## 10. Storage and safety

- **Size:** about 50 GB per recorded hour with 3 cameras, the iPhone video and
  the microphone. 4 hours per teacher is roughly 200 GB. Derived files are under
  5% of that.
- **Where:** an office NAS or a dedicated drive, plus a second backup drive.
  Never put data in git. Only this spec, the JSON schemas and a tiny anonymised
  sample go in the repository.
- **Access:** raw video shows teachers' faces, which is personal data. Limit
  access to the data team. Keep consent files in a separate restricted folder.
- **Withdrawal:** if a teacher withdraws consent, `python -m lingo.validate
  withdraw <root> <speaker> --confirm` deletes their `sessions/` folders and
  gesture-library clips, marks every manifest that contains them unusable
  (`WITHDRAWN.json`), lists the models trained on those manifests for
  retraining, and records the withdrawal in `withdrawals.json`. Without
  `--confirm` it only shows what would be removed. It keeps `speaker.json`
  (marked `withdrawn`) and the signed release, as proof of what was agreed and
  when it ended: whether to delete those too is a question for the lawyer
  (§11).

## 11. Open questions

1. How many teachers, and how many hours each, for the first round? (Proposed: 1
   teacher, 30-minute pilot, then 2–4 hours.)
2. Which iPhone model and cameras are available? (Live Link Face needs an iPhone
   with Face ID; recommended: iPhone 12 or newer, see
   [face-capture.md](face-capture.md) §3.)
3. Who writes the coverage script, and who reviews labels?
4. The wording of the consent release: have a lawyer confirm it covers voice,
   face, motion, model training and commercial use of outputs.
5. After a withdrawal, may we keep the speaker's signed release and
   `speaker.json` as proof, or must they be deleted too?
