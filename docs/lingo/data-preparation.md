# Data preparation: from a recording day to processed takes

These tools turn the files from a recording day (data-spec §8) into the data
folder of data-spec §4: each take's raw recordings copied in with checksums,
every device lined up with the microphone, the master audio, and the face
animation on the audio's timeline. [Data validation](data-validation.md) then
checks the result.

Everything runs from the repository folder, in PowerShell:

```powershell
uv run --no-sync python -m lingo.data <command> ...
```

## Try it on a demo day

A synthetic recording day (two takes; microphone, iPhone CSV and video, three
cameras, calibration; no real person) and its data folder:

```powershell
uv run --no-sync python -m lingo.data demo D:\Lingo\demo-dump D:\Lingo\demo-data
uv run --no-sync python -m lingo.data sheet D:\Lingo\demo-dump
```

Open `D:\Lingo\demo-dump\session-sheet.csv`, fill in `script` (`scr_0001`) and
`lines` (`l01-l03`) for both takes, save it as CSV UTF-8, then:

```powershell
uv run --no-sync python -m lingo.data import D:\Lingo\demo-dump D:\Lingo\demo-data
uv run --no-sync python -m lingo.data process D:\Lingo\demo-data
uv run --no-sync python -m lingo.validate check D:\Lingo\demo-data --measure --raw
```

Each device starts at a different moment in the demo; `process` finds every
offset, and the check reports no problems.

## Before a recording day: coverage scripts

A recording day needs scripts that, together, ask for every emotion at each
strength, every gesture type (counting 1–10, each pointing target, each
emblem), every number pattern the Hindi reader knows, every Hindi sound, and
a mix of English. The coverage-script tool measures that and fills the gaps.

```powershell
uv run --no-sync python -m lingo.data coverage-script D:\Lingo\data\scripts\scr_0007.json
```

lists what the scripts cover against the pilot targets (`--phase full` for a
teacher's full 2–4 hours) and every gap; it also lists lines with a number
format the Hindi reader leaves as digits (fractions, "2nd") and English words
without a reviewed spelling. Sounds are counted in the text as read aloud
(numbers as words, English words in their Devanagari spelling), which is how
the voice engines and the aligner hear it.

```powershell
uv run --no-sync python -m lingo.data coverage-script D:\Lingo\data\scripts\scr_0007.json --suggest --id scr_0100 --out D:\Lingo\review\pilot-coverage
```

writes a new coverage script, `scr_0100.json`, from the lines that fill the
most remaining gaps, and `scr_0100-review.csv` for the native speaker: each
line, its emotion, strength and gesture, and how it will be read aloud. Lines
come from the templates in `lingo/data/coverage_templates.v1.json` (natural
teaching sentences with slots for topics and numbers; the teacher's own lines
avoid gendered verbs) and from the team's own lines with `--pool lines.csv`
(columns `text`, `emotion`, `intensity`, `gesture_cue`), which win a tie.
After review, fix or drop lines in the JSON, copy it into the data folder's
`scripts\`, and record it.

From nothing, the pilot targets need 86 template lines, already made for the
pilot in `D:\Lingo\review\pilot-coverage\`. The full targets (60 lines per
emotion) need lines the team writes: the tool lists exactly what is missing.
The targets are proposals in `lingo/data/coverage_script_targets.v1.json`.

## On a recording day

### 1. Copy the cards into a dump folder

One folder per device, exactly as copied off the device:

```
D:\Lingo\dumps\2026-12-15\
  mic\           microphone recordings (.wav), one per take
  iphone\        Live Link Face: <name>.csv and <name>.mov per take (ARKit mode)
  cam_a\  cam_b\  cam_c\   camera recordings (.mp4 or .mov)
  calibration\   ChArUco board videos: cam_a.mp4, cam_b.mp4, cam_c.mp4
```

File names don't matter (the iPhone's CSV and video of a take must share a
name, which Live Link Face does). Takes that were stopped and redone can stay;
leave them out of the sheet or mark the attempt.

### 2. Make the session sheet

```powershell
uv run --no-sync python -m lingo.data sheet D:\Lingo\dumps\2026-12-15
```

This writes:

- **`session-sheet.csv`**: one row per microphone recording, with each device's
  file of that take. Every device heard the same clap and speech as the
  microphone, so files are paired **by their sound**, not by file times or
  names; a file that matches no take is left out with a warning.
- **`session.json`**: a template. Fill in the session `id`
  (`ses_YYYYMMDD_spkNNN`), `speaker`, `date`, `room` and the devices.

In the sheet, fill in each take's `script` (for example `scr_0007`) and
`lines` (`l01-l05`, or `l01 l02 l05`), and `attempt` / `notes` if useful.
Delete rows of takes you don't want. Save as **CSV UTF-8**.

### 3. Import

```powershell
uv run --no-sync python -m lingo.data import D:\Lingo\dumps\2026-12-15 D:\Lingo\data
```

Before anything is copied, every problem is listed: an unknown script or line,
a missing file, a session id that doesn't match its date and speaker, and a
speaker without `speakers\<id>\speaker.json` (the signed consent comes before
any import). Then each take gets the next free id (`tk_0001`, ...), its files
are copied into `raw\` under standard names and checked against the original's
SHA-256, and `take.json` is written with status `recorded`. The dump is never
changed. Importing the same dump again skips the takes already imported.

### 4. Process

```powershell
uv run --no-sync python -m lingo.data process D:\Lingo\data
```

For every `recorded` take:

1. **Sync.** The clap is found in the microphone and in every device's sound;
   the waveforms around it are matched to a fraction of a millisecond; the
   speech after the clap must match too (otherwise the device recorded another
   take, and the take fails with that message); a second match near the end
   measures clock drift, which becomes `max_error_ms` (limit 16 ms). The face
   CSV has no sound: its offset is the iPhone video's, corrected by the
   difference between their start timecodes.
2. **Master audio**: `derived\audio.wav`, 48 kHz 24-bit mono, untrimmed, so
   every time in the take is measured from the microphone's first sample.
3. **Face**: the CSV's 52 blendshapes and head and eye angles, renamed to the
   ARKit names, shifted onto the audio timeline and resampled to exactly
   60 fps (`derived\face.json`). Dropped CSV frames are bridged; `qc` counts
   them.
4. **Sentence clips** (`derived\segments\`), once the take has a transcript.

The take becomes `processed`. A take that fails keeps its status and says why;
the others go on. `--take tk_0003` redoes one take, `--again` redoes all.

### 5. Word timings

Once per computer, download the word-timing model. It is gated on Hugging
Face: first open https://huggingface.co/ai4bharat/indicwav2vec-hindi, signed in
with the account whose token is in Settings → Credentials, and accept its
terms (approval is automatic). Then:

```powershell
uv run --no-sync python -m lingo.data install-aligner
uv run --no-sync python -m lingo.data align D:\Lingo\data
```

For every processed take, `align` reads each line as spoken (numbers as words)
and finds when each word is said in `derived\audio.wav`, to about 20 ms. The
model is a Hindi one (Apache-2.0) that reads Devanagari; English words are
aligned as their reviewed Devanagari spelling (the [Hinglish word
list](hinglish-words.md)) and keep their own spelling with `lang: "en"`. It
writes `derived\transcript.json`, with a confidence `score` per word, and
cuts `derived\segments\<line>.wav`. It prints the mean confidence per take
and lists doubtful words (below 0.2): check those, since the teacher probably
said something else there. If what was said differs from the script, correct
the take's transcript (the labelling screen will do this, plan Track 4.8). The
transcript quality check fails a take whose mean confidence is below 0.5.

A CTC model marks a word from its first character to its last, which ends a
word early, so each word's edges are then moved to where its sound starts and
stops (at most 0.3 s, never into the next word).

**Measured** on the 144 listening-test takes (3 engines × 48 lines, known
text; 16 seconds for all of them on the RTX 5060 Ti):

| | VoxCPM2 | IndicF5 | Chatterbox Hindi |
|---|---|---|---|
| Mean confidence with the right text | 0.93 | 0.95 | 0.94 |
| Highest confidence with another line's text | 0.38 | 0.35 | 0.34 |
| First word starts after speech starts (median) | 20 ms | 15 ms | 10 ms |
| Last word ends before the sound ends (median) | 100 ms | 20 ms | 170 ms |

At the 0.5 cutoff no wrong text passes, and the only right-text take that fails
is one the listening test's scoring had already found garbled. The end gap is
mostly breath and trailing noise after the last word; the pilot recording, with
a few lines timed by hand, will confirm the word edges.

### 6. Then

Labelling and body capture follow (plan Track 4.6–4.8), then
[validation and approval](data-validation.md). Once takes are approved, cut
their library gestures:

```powershell
uv run --no-sync python -m lingo.data library D:\Lingo\data
```

Every gesture marked `"library": true` becomes a clip in
`library\gestures\` (its frames of `body.bvh`), with its type, hand, details,
emotion and source in `index.json`. Clips already cut are skipped.

## To confirm on the pilot recording

These follow the data spec and what Live Link Face documents, but only real
files can confirm them:

| What | Assumed | Where to change it |
|---|---|---|
| Angle unit of the face CSV's head and eye columns | radians (converted to degrees) | `CSV_ANGLE_UNIT` in `lingo/data/face.py`. If wrong, the face qc check fails: angles beyond 90° |
| The CSV and the iPhone video share a timecode clock | yes; without a timecode in the video, the CSV is assumed to start with it, and `take.json` says so under `sync.assumed` | `lingo/data/sync.py` |
| The clap is the sharpest sound in each device's first 30 seconds | yes | `CLAP_SEARCH_S` in `lingo/data/sync.py` |
| The microphone records the reference timeline | yes | `lingo/data/process.py` |
