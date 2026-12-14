# Recordings we need, in order

The software side is built and tested on synthetic data. The next steps need
**real recordings of a teacher**. This page lists every recording, in the
order to make them, with what each one unblocks.

Each recording has a full guide, linked in its section. This page says
**what** to record and **why**. The guides say **how**.

## At a glance

| # | Recording | Equipment | Recorded | Time it takes | Unblocks |
|---|---|---|---|---|---|
| 0 | **Consent**, before anything else | Lawyer-checked form | – | – | Every recording below |
| 1 | **8 emotion clips** | Laptop and USB mic | 8 × 8–10 s | 30 min | Emotion in generated speech; the listening test |
| 2 | **Voice set 1** | Laptop and USB mic | 160 lines, 12–15 min of speech | 1–1.5 h | The teacher's own trained voice |
| 3 | **Face ceiling test** | iPhone, light and USB mic | 1 warm-up take, plus 3 takes of 5 lines | 1 h | Go/no-go for face training; tuning Camila |
| 4 | **Pilot recording day** | iPhone, USB mic, 2–3 cameras, calibration board | 30 min of usable speech | Half a day | The full data pipeline; the gesture library; quality limits |
| 5 | **Full recording sessions** | Same as 4 | 2–4 h of usable speech | About 3 sessions of 3 h | Our face model, the gesture model, the emotion tagger, a better voice |
| 2b | **Voice sets 2 and 3** (any time after 2) | Laptop and USB mic | 320 more lines, about 1 h in total | 3–4 h | Clearer, steadier emotions in the trained voice |

**Fastest path:** items 0, 1 and 2 need only a laptop and a USB microphone, so
they can start now. Items 3–5 wait for the iPhone, and items 4–5 also need the
cameras.

**Use the same teacher and the same USB microphone throughout.** Every
recording also carries the voice, so a different person or microphone changes
it.

**Tracking:** each teacher's recording kit opens on a progress page with every
step below in %, what is next for them, and takes to record again. The team
records consent and studio bookings and sees all teachers in one overview
([voice-training.md § 2](voice-training.md#2-record), "Tracking every
teacher's progress"). Items 1, 2 and 2b are recorded from the kit itself.

---

## 0. Before any recording: teacher and consent

- **Choose one teacher**: an adult who speaks Hinglish naturally, the way they
  do in class.
- **Get the signed consent form, checked by the lawyer.** It must cover:
  - their voice, face video and body motion;
  - voice cloning;
  - training models;
  - commercial use;
  - keeping the recordings in Google Drive;
  - how they can withdraw.
- Keep the signed form in a restricted folder, **never** in the code
  repository or the teacher's kit.

**Optional, to start sooner:** while the lawyer checks the form, record items
1 and 2 with **your own voice**. You can consent for yourself, and it tests the
whole process end to end. The real decisions still need the real teacher.

Guide: [listening-test.md § 1](listening-test.md#1-teacher-and-consent).

## 1. Eight emotion clips (about 30 minutes)

**What:** one clip per emotion, 8–10 seconds each, with the teacher reading a
fixed sentence. The 8 emotions are:

- neutral
- explaining
- encouraging
- excited
- serious
- questioning
- praising
- empathetic

**How:**
- Quiet room, USB microphone, WAV.
- Act each emotion clearly, the way lessons should sound. The engines copy the
  clip's delivery, including any flatness.
- Record each sentence 2–3 times and keep the best take.
- If a word changes, write down exactly what was said.

**Send:** nothing. The teacher records them on the kit's progress page
(**Record emotion clips**), which saves `emotion\neutral.wav` …
`emotion\empathetic.wav`, and Google Drive syncs them. Upload them to the
voice as [emotion-clips.md § 2](emotion-clips.md#2-upload) describes.

**Unblocks:**
- emotion in every generated line;
- the teacher's voice in the listening test (1.7);
- the neutral clip, which becomes the teacher's main voice sample.

Guide: [emotion-clips.md](emotion-clips.md).

## 2. Voice training set 1 (about 1–1.5 hours)

**What:** the first 160 lines of the recording kit, l001–l160. They are short
lines covering all 8 emotions at three strengths, about 12–15 minutes of
speech in total.

**How:**
- The teacher uses the **recording page** in their kit folder (`record.html`,
  in Chrome or Edge).
- It shows one line at a time and saves each take under its line id. It also
  rejects takes that are too short, silent or clipped.
- The dev team makes the kit in the company's Google Drive and shares it with
  the teacher. **Google Drive for desktop** must be installed on both the
  company computer and the teacher's laptop.

**Send:** nothing. The takes sync back through Google Drive, and the
recording sheet shows progress.

**Unblocks:** training the teacher's voice adapter (6.1). After training, an
emotion label alone gives the teacher's own delivery.

**Later (2b):** sets 2 and 3 (l161–l480) bring the total to about 1 hour of
speech, which is the target.

Guide: [voice-training.md § 2](voice-training.md#2-record). The lines are in
[recording-kit/lines.md](recording-kit/lines.md).

## 3. Face ceiling test (about 1 hour, once the iPhone arrives)

**Needs:**
- an **iPhone 12 or newer with Face ID**, with Live Link Face (free) in ARKit
  mode at 60 fps;
- a tripod;
- two soft lights;
- the USB microphone.

Cameras are not needed for this test.

**What:**
1. **One warm-up take:**
   - the neutral face, then the full range of face movement, as listed in
     face-capture §7;
   - this includes "पा बा मा, आ ई ऊ, फा वा, ता दा ना, सा शा".
2. **Three takes of 5 lines each** from the listening-test lines, each take
   in a different emotion.
3. A clap at the start of every take.

**Send:**
- the Live Link Face folder of each take (CSV and video);
- the microphone WAVs.

**Unblocks:** the most important decision for the face work. We put the
teacher's **real captured face** on Camila in Unity and you watch it:

| What you see | Next |
|---|---|
| It looks natural | Face training is worth doing: go on to 4 and 5 |
| It looks natural, but some shapes are too strong or too weak | We tune Camila's shape strengths from the warm-up take, then you look again |
| It looks wrong | We fix the setup and repeat this test. No face training until it passes |

Guide: [face-capture.md](face-capture.md), §3–§8.

## 4. Pilot recording day (half a day: 30 minutes of usable speech)

**Needs:**
- everything from item 3;
- **2–3 cameras** at 60 fps, front-left, front-right and front-centre,
  2–3 m away, each seeing both hands;
- a printed **ChArUco 7×5 calibration board**.

**What:**
- **The pilot coverage script:** 86 lines, ready in
  `D:\Lingo\review\pilot-coverage\`. A native speaker must review it first.
- The lines are recorded in takes of 1–3 minutes each:
  1. clap;
  2. 5–10 lines with their written emotions;
  3. gestures where the script asks for them (counting, pointing, emblems).
- **5 minutes of calibration:** move the board slowly in front of all cameras.
  Repeat it if a camera moves.
- One face warm-up take at the start, as in item 3.

**Send:** the whole day's folder, copied straight from each device's card,
with nothing renamed. The dev team imports it.

**Unblocks:**
- the first run of the whole pipeline on real data: import, sync, face and
  body files, review, quality checks, and the frozen training set v001;
- the first quality limits from real data;
- the first gesture-library clips;
- confirming the iPhone and sync details listed in
  [data-preparation.md](data-preparation.md#to-confirm-on-the-pilot-recording).

Guides: [data-spec.md § 8](data-spec.md#8-how-a-recording-day-works) and
[data-preparation.md](data-preparation.md).

## 5. Full recording sessions (2–4 hours of usable speech per teacher)

**Same setup as item 4.** Make the recordings in about 3 sessions of 3 hours.
A 3-hour session gives about 60–90 usable minutes.

**What to cover:**
- **About 70% real lesson delivery and 30% coverage script.** The coverage
  tool lists what is still missing.
- **At least 10 minutes of each emotion**, and more for explaining,
  encouraging and neutral.
- **Every gesture type:**
  - counting 1–10;
  - each pointing target;
  - each emblem;
  - beat gestures inside normal speech.
- At least **300 script sentences** with reviewed emotions in total, and
  100 or more per emotion for the full emotion tagger.

**Unblocks:** every trained model. One take feeds all of them:

| Model | Needs |
|---|---|
| Our own face model, `lingo-face` (6.4), and the Audio2Face fine-tune (6.5) | 2 h is good, 4 h is best |
| Eyes, brows and head motion | The same face capture |
| Gesture model (6.6) | 2–4 h of camera footage |
| Emotion tagger (6.3) | The reviewed emotion labels |
| Voice (6.1, 6.2) | The microphone audio adds to sets 1–3 |

Guide: [face-capture.md § 12](face-capture.md#12-how-much-to-record) and
[data-spec.md § 3](data-spec.md#3-what-each-model-learns-from).

---

## People needed alongside the recordings

| Who | Does what | Needed for | Guide |
|---|---|---|---|
| A native Hindi speaker who uses English tech words (not the teacher) | Reviews the 48 test lines, the English-word spellings, the number readings and the pilot coverage script | Items 1 and 4, and the listening test | [listening-test.md § 3](listening-test.md#3-language-review-one-native-hindi-speaker) |
| 5 listeners (not the teacher) | About 1 hour each with headphones, on the offline rating page | The listening test, after item 1 | [listening-test.md § 4](listening-test.md#4-listeners) |
| An operator on recording days | Runs the devices, claps, watches tracking and copies the files | Items 3–5 | [face-capture.md § 15](face-capture.md#15-who-does-what) |

## Shopping list

| Item | For |
|---|---|
| USB microphone | Items 1–5 |
| iPhone 12 or newer with Face ID, 128 GB or more (a used one is fine; not an SE) | Items 3–5 |
| Phone tripod or desk arm, small USB fan, 20 W charger | Items 3–5 |
| Two soft LED panels | Items 3–5 |
| 2–3 cameras recording at 60 fps, with tripods | Items 4–5 |
| A printed ChArUco 7×5 board on a rigid backing | Items 4–5 |
| Office NAS or a dedicated drive, plus a second backup drive | Items 3–5: about 50 GB per recorded hour |

## Rules for every recording

- **Consent comes first.** Nothing is recorded or trained without it.
- **Recordings are personal data:**
  - keep them on the company drive or NAS;
  - send them only through private company channels, never public links;
  - never put them in the code repository.
- **Never edit or rename raw files.** Copy the cards as they are; the import
  handles naming.
- **Clap at the start of every take.** It is how the devices are lined up.
