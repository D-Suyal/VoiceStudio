# Training a teacher's voice (VoxCPM2)

This trains a **voice adapter**: a small add-on (LoRA, about 70 MB) that
teaches VoxCPM2 one teacher's voice and how they sound in each of the 8
emotions. Each training line is tagged with its emotion in the form VoxCPM2
reads at generation time, for example `(very excited, energetic)वाह!`. After
training, a script line's emotion label alone gives the teacher's own excited,
serious or caring delivery, with no reference clip.

The base model stays unchanged. Adapters are stored per voice, with versions,
and you choose which version a voice uses.

**Every adapter is checked before it can be used.** Training scores the
untrained model and each checkpoint on 32 held-out lines, keeps the best
checkpoint, and refuses to activate an adapter that came out worse than what
the voice had before. Steps 4 and 5 explain the checks.

## What you need

- **A consenting speaker** whose signed consent covers their voice, model
  training and commercial use of the outputs. Training is refused without it.
- **Recordings.** The recording kit has 480 lines in three sets. Set 1 alone
  (160 short lines, about 12–15 minutes of speech) is enough to train. All
  three sets give about an hour, which is what we aim for: emotions come out
  clearer and more stable with more examples of each.
- **VoxCPM2 installed**, with at least one line already generated, so its model
  is on disk. Training never downloads the model.
- **Lingo's quality checks installed** (step 3, once per computer).
- **The GPU to itself.** Training unloads the app's models first. The trainer
  peaks at about 12 GB (measured on the RTX 5060 Ti), and the quality checks
  take another 2 GB while they score, so close games and other GPU apps.
  `/generate` and Lingo script runs answer "the GPU is busy" until training
  finishes.

## 1. Make the dataset folder

Create a folder **outside this repository**, for example
`D:\Lingo\datasets\teacher1\`. Recordings and consent forms are personal data
and are never committed.

```
teacher1\
  speaker.json     copy of recording-kit\speaker.template.json, filled in
  consent.pdf      the signed consent form (the name speaker.json gives)
  script.json      copy of recording-kit\script.json
  audio\           one WAV per line: l001.wav … l480.wav
```

In `speaker.json`, set `display_name`, the `signed` date (`YYYY-MM-DD`), and
an `id` of the form `spk_001`. Keep all three `covers` entries.

## 2. Record

Read from [recording-kit/lines.md](recording-kit/lines.md). Each line lists an
emotion and a strength (slightly, normal, strongly). Record set 1 first; you
can train on it and add sets 2 and 3 later.

**The recording page** is the easiest way to record: it shows one line at a
time and saves each take straight under its line id, so no file is renamed by
hand. It needs a computer with a microphone (a USB microphone is best) and
Chrome or Edge.

1. Run the command below once. It writes `record.html` into the dataset
   folder (and the recording sheet).
2. Open `record.html` in Chrome or Edge. Click **Choose folder** and pick the
   dataset folder (`teacher1`, the one with `script.json`), then **Turn on
   microphone** and allow it. Next time, **Use the last folder** skips the
   picker.
3. For each line: **Space** starts and stops recording, **P** plays the take
   back, **Enter** keeps it and moves on. A take is checked as soon as it
   stops: too short or long (1–20 s) or silent can't be kept; clipping or a
   very quiet level asks you to record again. Kept takes are saved as
   `audio\l001.wav` and so on: 24-bit mono WAV, recorded without the
   browser's echo cancelling, noise suppression or automatic volume, which
   would change the voice.
4. **Next not recorded** jumps to the next missing line; the set menu shows
   one set at a time. A line that is already recorded shows its saved take,
   and keeping a new take replaces it after a confirmation.

In Firefox, which can't save into a folder, kept takes are downloaded instead
(already named `l001.wav` and so on): move them into the `audio` folder.

If the teacher records on a phone or a separate recorder instead, name each
file by its line id and put it in `audio`; the sheet shows what is missing.

**Recording with the team: one kit per teacher in Google Drive.** Teachers
record on their own laptops (Chrome or Edge); nothing is hosted, and Google
Drive brings the recordings back.

**Google Drive for desktop must be installed**, on the company computer that
makes the kits and on every teacher's laptop. It is Google's free app
([google.com/drive/download](https://www.google.com/drive/download/)): after
signing in, Google Drive shows up as an ordinary drive (`G:` on Windows,
"Google Drive" in the Finder on a Mac), and anything saved in it is uploaded
and synced by the app. Lingo never connects to Google itself and never sees a
Google password: the kit command and the recording page only read and write
files in that folder, and Google's app moves them.

- **Company computer:** install it, sign in with the company Google account
  that will own the recordings, check that `G:` appears in File Explorer, and
  create `G:\My Drive\Lingo recordings`.
- **Each teacher's laptop:** install it and sign in with the Google account
  the kit folder is shared with. The kit's `READ ME FIRST.txt` repeats this.

Without it, make the kit with `--zip`, send the zip another way, and ask the
teacher to send the folder back zipped when done.

1. Get the teacher's signed consent first. It should also cover keeping the
   recordings in Google Drive.
2. On a computer with Google Drive for desktop, make the teacher's kit
   straight into the company's Drive:

   ```powershell
   uv run --no-sync python -m lingo.train.recording_kit priya --teacher "Priya Sharma" --out "G:\My Drive\Lingo recordings"
   ```

   `priya` is a short id (lowercase letters, digits, hyphens). This makes
   `lingo-recording-priya\` with `record.html` (the teacher's progress and
   recording page), `READ ME FIRST.txt` (the teacher's instructions: setup,
   each session, good recordings), `script.json`, `emotion-clips.json`,
   `kit.json`, `progress.json`, and empty `audio\` and `emotion\` folders. Add `--zip` to also get a zip for
   sending another way. Running it again for the same id refreshes the page and
   the guide and keeps the kit's identity and every recording.
3. In Google Drive, share that folder with the teacher as **Editor**, and with
   nobody else. Recording stays locked until you record their signed consent
   (see "Tracking every teacher's progress" below).
4. The teacher follows `READ ME FIRST.txt`: add the folder to their Drive,
   open `record.html` from it, choose the folder, record. Every kept take syncs
   to the company's copy.
5. Follow progress on the team overview (below), and line by line with the
   recording sheet.
6. To train, copy the kit folder to a local disk (so nothing changes during
   training), add `speaker.json` (its consent `file` can be the full path to
   the signed form in the restricted consent folder, so the form never goes
   into the teacher's kit), and continue with step 3.

**Tracking every teacher's progress.** The kit's `record.html` opens on the
teacher's progress page: every step of
[recordings-needed.md](recordings-needed.md), from consent to the full studio
sessions, with a percentage, an overall percentage weighted by the time each
step takes, a "Next for you" list, and the takes the team wants recorded
again. It also records the 8 emotion clips ([emotion-clips.md](emotion-clips.md))
into `emotion\<emotion>.wav`. Home recordings count as soon as they are saved;
the rest comes from the team, with `lingo.train.kit_progress`:

```powershell
$K = "G:\My Drive\Lingo recordings"
# Consent: recording opens once this is recorded (withdrawn / clear also work)
uv run --no-sync python -m lingo.train.kit_progress mark "$K\lingo-recording-priya" consent signed --date 2026-12-20
# Studio steps (face_test, pilot, full_sessions): booked (with --date), recorded, done; face_test passed/failed
uv run --no-sync python -m lingo.train.kit_progress mark "$K\lingo-recording-priya" face_test booked --date 2027-01-05 --note "No glasses, please"
# Tie the kit to its speaker in the data folder, so approved studio takes count
uv run --no-sync python -m lingo.train.kit_progress speaker "$K\lingo-recording-priya" spk_001
# Check every kit's recordings and refresh every progress page, plus the team overview
uv run --no-sync python -m lingo.train.kit_progress refresh $K --data D:\Lingo\data
```

`refresh` writes each kit's `progress.json` (with the same file checks as
training, so a bad or misplaced take is listed for the teacher to record
again) and `progress-overview.html` and `.csv` next to the kits: one row per
teacher with every step's percentage and what is next. The overview stays in
the team's folder; each kit is shared with its teacher alone. With `--data`,
the pilot and full sessions count the teacher's approved minutes and minutes
per emotion against `lingo/validate/coverage_targets.v1.json`. The teacher
guide to send with a kit is in Claude Docs: "Lingo teacher recording guide".

Each kit has its own id. Its `record.html` refuses any folder that isn't its
own kit, and writes the kit and line id into every take it saves. The training
check and the recording sheet use that tag: a take renamed to another line, or
copied into another teacher's kit, blocks training with the reason, until it
is re-recorded. Recordings without the tag (made with another recorder) are
accepted as before.

**The recording sheet** keeps track of the files. From the repository folder:

```powershell
uv run --no-sync python -m lingo.train.recording_sheet D:\Lingo\datasets\teacher1
```

The first run creates the dataset's `audio` folder and copies the kit's
`script.json` into it if they are missing. It writes `record.html` (above) and
`recording-sheet.csv`:
one row per line with its set, emotion, strength, the sentence, the file name
to save it as, a **Play** link once the file exists, and a status from the
same checks training uses (not recorded, done, or re-record with the reason).
Open it in Excel or LibreOffice.

Run the command again after each session: the status and Play columns
refresh, and it prints how many lines are usable and how many minutes that
makes. The **Notes** column is kept. Two rules:

- To change a line's wording, change it in `script.json`, then run the
  command again so the sheet and `record.html` show the new text.
- If you save the sheet from Excel, choose **CSV UTF-8**. Plain "CSV" loses
  the Hindi text, and the next run then asks you to fix or delete the file.

- **Act it.** The adapter learns exactly what it hears. Flat recordings teach
  flat delivery.
- **One file per line**, named by its id: `audio/l001.wav`. WAV, mono,
  44.1 or 48 kHz, 1–20 seconds. A little silence before and after is fine;
  training trims it.
- **Quiet room, steady distance from the microphone, no clipping.** Record all
  sets in the same room with the same microphone if you can.
- **Words must match.** If the speaker changes a word, change that line's
  `text` in the dataset's `script.json` to what was said. A wrong transcript
  teaches the wrong pronunciation (the checks in step 4 leave such lines out).
- **Numbers are spelled out** in the kit, so read them exactly as written.
- Lines you skip are left out of training. Every emotion should keep most of
  its lines.

Below 3 minutes training is refused; 10 minutes is the least we recommend, an
hour is the goal. You can add your own lines to `script.json` (new ids, any of
the 8 emotions) and record them too.

## 3. Check the dataset, and install the quality checks once

Start the backend (see the [testing guide](testing-guide.md) setup), then in
PowerShell:

```powershell
$B = "http://127.0.0.1:3900"
$D = "D:/Lingo/datasets/teacher1"     # forward slashes
Invoke-RestMethod -Method Post "$B/lingo/train/voxcpm2/check" -ContentType "application/json" -Body (@{ dataset_dir = $D } | ConvertTo-Json)
```

**Pass:** `ok` is `True`. `errors` lists anything that blocks training: consent,
unreadable or silent files, a low sample rate, too little audio. `warnings`
lists skipped lines, clipping and emotions with no recordings.
`minutes_per_emotion` shows the balance.

The quality checks are three small models. Install them once:

```powershell
Invoke-RestMethod "$B/lingo/eval/status"                                    # which are present
$i = Invoke-RestMethod -Method Post "$B/lingo/eval/install"
curl.exe -sN "$B/lingo/tasks/stream/$($i.task_id)"
```

This downloads about 3 GB, only when you run it:

| Check | Model | From | Licence |
|---|---|---|---|
| Did it say the words? | Whisper large-v3 (`Systran/faster-whisper-large-v3`) | Hugging Face, the app's reviewed revision | MIT |
| Is it the teacher's voice? | WeSpeaker ResNet34 (`pyannote/wespeaker-voxceleb-resnet34-LM`) | Hugging Face, the app's reviewed revision | CC BY 4.0 |
| Is it clean? | DNSMOS P.835 (`sig_bak_ovr.onnx`) | `raw.githubusercontent.com/microsoft/DNS-Challenge`, a pinned commit, checked against its SHA-256 | MIT (code), CC BY 4.0 (content) |

After that, scoring runs offline. Both Hugging Face models pass the app's
commercial-use licence gate.

## 4. Train

`voice_id` is the voice the adapter belongs to: use the same id you give as
`profile_id` in scripts (for example `2ecdb918` for hindi-female, or a new
name for a new teacher).

```powershell
$t = Invoke-RestMethod -Method Post "$B/lingo/train/voxcpm2" -ContentType "application/json" -Body (@{ dataset_dir = $D; voice_id = "teacher1" } | ConvertTo-Json)
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
```

A run goes through these stages, all visible in the stream:

1. **`checking_recordings`.** Every recording is trimmed (long silences teach
   a voice not to stop), levelled to −20 LUFS, and scored. A line is **left
   out** when Whisper hears different words, when DNSMOS rates it noisy
   (below 3.0), or when it doesn't sound like the speaker's other recordings
   (a wrong file, a cough, someone else). The `data_report` event lists each
   left-out line with its reason, so you can re-record it. If more than 40% of
   lines fail, training stops: the cause is usually the room, the script, or
   misnamed files. Your original files are never changed.
2. **`loading_model`, `preparing_data`, `training`.** Progress events show
   `step`, `loss`, `epoch`, `eta_s` and `gpu_peak_gb`. 40% of training lines
   are paired with another recording of the same emotion as a reference clip,
   so the adapter still works when a clip is given.
3. **`evaluating`.** Before training, and about once per pass over the data,
   the model reads the 32 evaluation lines (4 per emotion, including
   English-heavy lines and numbers). Each take is scored for words, voice,
   cleanliness, pitch and loudness movement compared with the teacher's own
   recordings of that emotion, and hard failures (skipped or repeated words,
   speech that never stops, long silences, clipping). Each `evaluation` event
   shows the summary. When two checks in a row don't beat the best one,
   training stops early: more steps would only start to ignore the text.
   It never stops before step 40 (or the run's own step count, if smaller),
   and not while the voice match is still below plain cloning's and still
   rising: words settle within a pass or two, but a new voice is learned
   slowly, and small changes in the error rate would otherwise hide it.
4. **`registering`.** The best checkpoint that is no worse than the
   untrained model cloning the same voice is saved. `done` gives the
   `adapter_id` (for example `voxcpm2-lora/teacher1/v001`), the `gate` result
   and `can_activate`.

"No worse" allows small differences: error rate +0.02, failed takes +4%,
voice similarity −0.01, DNSMOS −0.15, emotion match −0.05. If no checkpoint
passes, the best one is saved anyway for inspection, with
`can_activate: false` and the reasons.

- **Time:** mostly evaluation, at 3–5 minutes each. Estimated on the RTX
  5060 Ti: 30–45 minutes for set 1, about an hour for all three sets.
  `eta_s` covers the training steps only.
- **Steps:** chosen from the amount of data (up to 6 passes over it; the VoxCPM
  guide warns that more makes it ignore the text), and at least 40. To
  override, add `steps = 600` (10–3000) to the body.
- **If the voice doesn't become the teacher's** (voice match far below plain
  cloning's, as in the first self-test: 0.16 against 0.65 after 3.5 minutes
  and 15 steps), the cause is usually too little data. Record at least set 1
  (12–15 minutes) in a quiet room. To check that training learns at all
  before recording more, rerun on the same recordings with `steps = 150`
  and watch whether the voice match climbs. In the self-test it climbed
  from 0.18 to 0.51 over 150 steps; on 45 lines the text broke down after
  about step 60. The voice match grows with training steps, not passes, so
  for set 1 use `steps = 150` (about 16 passes over 160 lines).
- **Noise limit, for pipeline tests only:** a recording counts as noisy below
  DNSMOS 3.0. Home recordings with a fan or a PC in the room often score
  2.5–3.0, which would leave out most lines and stop the run. To test the
  pipeline on such recordings anyway, add `min_dnsmos = 2.5` (2.0–5.0) to the
  body. The `data_report` then warns that the limit was lowered, and the
  adapter's card records it under `dataset.min_dnsmos`. Don't lower it for a
  teacher's voice: re-record in a quieter room instead, because the voice
  learns the room noise too.
- **Cancel:** `curl.exe -s -X POST "$B/lingo/tasks/cancel/$($t.task_id)"`.
  Nothing is registered.
- **Resume after a crash or a cancel:** the run keeps its last checkpoint. The
  `error` event says `resumable: true` and gives the `run_id`:

  ```powershell
  $r = Invoke-RestMethod -Method Post "$B/lingo/train/voxcpm2/runs/<run_id>/resume"
  curl.exe -sN "$B/lingo/tasks/stream/$($r.task_id)"
  ```

- If it fails, the error says why. The full log is in
  `%APPDATA%\OmniVoice\lingo\train-runs\<run_id>\train.log`.

## 5. Listen, then use it

A new adapter isn't used until you activate it:

```powershell
Invoke-RestMethod "$B/lingo/adapters?voice_id=teacher1" | ConvertTo-Json -Depth 8
Invoke-RestMethod -Method Put "$B/lingo/adapters/voxcpm2/teacher1/active" -ContentType "application/json" -Body '{"version": "v001"}'
```

Activation is refused (HTTP 409, with the reasons) when the adapter failed its
quality check. The listing shows the same reasons under
`activation_problems`.

**Listen before you trust it.** The automatic checks can't hear whether an
emotion sounds right, so every adapter keeps its evaluation takes next to the
takes of what it replaces, for a **blind A/B test**:

```powershell
$s = Invoke-RestMethod -Method Post "$B/lingo/adapters/voxcpm2/teacher1/v001/listening"
$s.pairs | Format-Table pair_id, a, b
```

Open each pair's `a` and `b` URL (prefix `$B`) in a browser, and vote for the
one that sounds more like the teacher in that emotion (`same` if you can't
tell):

```powershell
Invoke-RestMethod -Method Post "$B$($s.vote)" -ContentType "application/json" -Body '{"pair_id": "l01", "choice": "a"}'
Invoke-RestMethod "$B/lingo/adapters/voxcpm2/teacher1/v001/listening"         # the result so far
```

Which side is the new voice changes per pair and per session, and the vote
reply doesn't say. Ask two or three people, each with their own session, for
16 votes or more. The result passes when the new voice is preferred at least
half the time (a `same` counts as half). For fine-tuned adapters the test is
advice; for GRPO adapters (step 6) it is required.

From then on, every VoxCPM2 script line whose voice is `teacher1` (its
`profile_id`, or the line's `voice`) uses the adapter. The emotion goes in as
the written direction the adapter was trained on, with no reference clip.
`meta.json` records the `adapter` used.

**Best of three takes.** With the quality checks installed, a script run
generates 3 takes of each line (`takes`, 1–5, in the run body) with different
seeds, scores them, and keeps the best: no failure first, then the fewest
wrong words, then emotion, voice and cleanliness. All takes stay in the line's
`takes\` folder, and `meta.json` lists their scores and which one was kept.
Send `takes: 1` for the old one-take behaviour.

To compare, run the same script with the adapter on and off. Copy the output
folder in between, because each run overwrites it:

```powershell
Invoke-RestMethod -Method Delete "$B/lingo/adapters/voxcpm2/teacher1/active"    # off
Invoke-RestMethod -Method Put "$B/lingo/adapters/voxcpm2/teacher1/active" -ContentType "application/json" -Body '{"version": "v001"}'   # on
```

Delete a version you don't want (this also turns it off if it was active, and
removes its listening votes):

```powershell
Invoke-RestMethod -Method Delete "$B/lingo/adapters/voxcpm2/teacher1/v001"
```

## 6. Optional: improve an adapter with GRPO

GRPO is reinforcement learning on top of a trained adapter: the model reads
the training lines several times with different noise, the quality checks
score each take, and the adapter is nudged towards the takes that scored best
for the same line. It mainly reduces skipped or garbled words and takes that
drift from the teacher's voice.

```powershell
$g = Invoke-RestMethod -Method Post "$B/lingo/train/voxcpm2/grpo" -ContentType "application/json" -Body '{"voice_id": "teacher1", "version": "v001"}'
curl.exe -sN "$B/lingo/tasks/stream/$($g.task_id)"
```

- It starts only from an adapter that **passed** its quality check, and checks
  the speaker's consent again.
- The reward counts words (1.0), no failure (1.0), pitch and loudness movement
  like the teacher's in that emotion (1.0), voice (0.5) and cleanliness (0.3).
  The emotion term matters: reward that only counts clarity is known to
  flatten expressive speech.
- It stays close to the adapter it started from (a KL penalty), and is
  evaluated every 20 steps against it, with the same early stop and gate.
- The result is a new version (for example `v002`) that **can only be
  activated after a passing blind listening test** (step 5), because no
  automatic check can hear emotion.
- 120 steps by default (`steps`, 5–1000). Each step takes about a minute on
  the RTX 5060 Ti (8.4 GB peak), so expect about 2.5 hours with the
  evaluations; progress events show `reward` and `kl`.

## What is recorded

Each adapter's `model_card.json` (in
`%APPDATA%\OmniVoice\lingo\models\voxcpm2-lora\<voice>\<version>\`) records:

- the base model and its pinned revision (`openbmb/VoxCPM2`, Apache-2.0);
- the speaker id and what their consent covers;
- the dataset folder, a hash of its lines and audio, minutes per emotion, and
  every left-out line with its reason;
- the emotion directions it was trained on (generation keeps using these
  exact words, even if the emotion map changes later);
- the training settings and the checkpoint kept;
- the evaluation: the baseline's and every checkpoint's scores, and the gate
  result with its reasons;
- whether a listening test is required, and for GRPO, the adapter it started
  from.

The adapter folder also holds `voice.json` (the teacher's average voice
embedding and pitch and loudness movement per emotion, which best-of-N and
GRPO compare against) and the `listening\before` and `listening\after` takes.

## Good to know

- **Not on the Clone screen yet.** Adapters work in the Lingo script runner;
  the Lingo Studio screen (Track 7) will add them, and the listening test, to
  the app.
- **Emotion clips vs. adapter.** With an active adapter, the voice's emotion
  clips ([emotion-clips.md](emotion-clips.md)) are not used for VoxCPM2. Turn
  the adapter off to go back to clips.
- **Reproducibility.** The same adapter, text and seed give a bit-identical
  take. After an adapter has been used, takes *without* one can differ from
  earlier takes by up to about −67 dB until the engine reloads. That's
  inaudible, but the files are no longer byte-identical.
- **Withdrawal.** If a speaker withdraws consent, delete their adapters and
  their dataset folder. GRPO refuses to start once consent is withdrawn.
- **Adapters trained before the quality checks** can't be activated: train
  them again.

## Credits

- **Whisper large-v3**, OpenAI (MIT); CTranslate2 conversion by Systran (MIT).
- **WeSpeaker ResNet34** speaker embedding, trained on VoxCeleb by the
  WeSpeaker team and packaged by pyannote
  (`pyannote/wespeaker-voxceleb-resnet34-LM`), CC BY 4.0.
- **DNSMOS P.835**, Microsoft (`microsoft/DNS-Challenge`), code MIT, other
  content CC BY 4.0. Reddy et al., "DNSMOS P.835", ICASSP 2022.
- Training recipe after the VoxCPM fine-tuning guide (OpenBMB, Apache-2.0);
  data cleanup after Emilia-Pipe (arXiv 2407.05361); GRPO for flow-matching
  TTS after Flow-GRPO and FlowTTS-GRPO.
