# Lingo: manual testing guide (Tracks 0 and 1, and voice training)

This guide is for testing everything built so far before we move on. Each step
says what to run, what you should see, and what counts as a failure. The files
the steps use are in `docs/lingo/manual-tests/`.

## What has been built

| # | Feature | Where you can see it |
|---|---|---|
| 0.1 | **Commercial-only policy**: models without a commercial licence are hidden and refused (OmniVoice, NLLB, Google/MyMemory translation) | Engine list, engine selection, script runs |
| 0.2 | **VoxCPM2 as the default engine** | `/lingo/status`, engine list |
| 0.3 | **Lingo base**: taxonomies (8 emotions, ARKit 52, gestures, skeleton), JSON schemas, `lingo.db` | `/lingo/status` |
| 1.1 | **Hindi number reading**: digits, ₹, lakh/crore, times, dates, %, ordinals | `numbers.py`, each take's `spoken_text` |
| 1.2 | **Script runner**: one take per line, with emotion, seed, regenerating single lines, cancelling | `/lingo/tts/scripts/*`, `/lingo/tasks/*` |
| 1.3 | **Emotion reference clips**: one clip per voice and emotion. VoxCPM2 and Chatterbox use the clip of a line's emotion when there is one; IndicF5 and MOSS always use clips | `/lingo/voices/*/emotion-refs` (no screen yet), [emotion-clips.md](emotion-clips.md) |
| 1.4 | **Mastering**: 48 kHz, 24-bit, −16 LUFS, ≤ −1 dBTP | `audio.wav` and `meta.json` → `loudness` |
| 1.5 | **MOSS-TTS seed** | Not testable yet: MOSS isn't installed (16 GB) |
| 1.6a | **Chatterbox Hindi engine**, graded emotion, watermark setting | Engine list, script runs, `/lingo/settings` |
| 1.6b | **IndicF5 engine**: voice cloning in 11 Indian languages, emotion from the voice's clips, English words given to it in Devanagari | Model Catalogue, engine list, script runs, `/lingo/hinglish-words`, [indicf5.md](../engines/indicf5.md), [hinglish-words.md](hinglish-words.md) |
| 6.1 | **Voice training (VoxCPM2)**: check a recorded dataset, train an emotion-aware adapter per voice, choose which version a voice uses | `/lingo/train/*`, `/lingo/adapters`, [voice-training.md](voice-training.md) |
| 6.1b | **Training reliability**: recordings cleaned and checked (Whisper, WeSpeaker, DNSMOS), automatic evaluation with early stop and a quality gate, resume after a crash, blind A/B listening, GRPO, best-of-3 takes per line | `/lingo/eval/*`, `/lingo/train/*/runs/*/resume`, `/lingo/train/*/grpo`, `/lingo/adapters/*/listening`, [voice-training.md](voice-training.md) |

There are no Lingo screens in the app yet (Track 7), so most steps use API calls
from PowerShell.

## Before you start

**Terminal 1: the backend.** Open PowerShell in the repository folder and keep
this window open:

```powershell
uv run --no-sync uvicorn main:app --app-dir backend --host 127.0.0.1 --port 3900
```

It's ready when it prints `Application startup complete`. Use this command
rather than `bun run dev:api`: on this PC the dev watcher restarts the backend
partway through long jobs.

**Terminal 2: your test commands.** Open a second PowerShell and run:

```powershell
cd "d:\SkillsYard Projects\Lingo\VoiceStudio-Fork\VoiceStudio\docs\lingo\manual-tests"
$B = "http://127.0.0.1:3900"
```

Write `curl.exe` in full: in Windows PowerShell, plain `curl` runs a different
command.

---

## Step 1: Automated tests (2 min)

Run this in terminal 2. It runs from the repository folder and then returns to
`manual-tests`, where every later step must run:

```powershell
Push-Location ..\..\..
uv run pytest tests/lingo tests/test_sidecar_install.py tests/test_model_licenses.py tests/test_route_authorization_policy.py tests/test_api_route_inventory.py tests/test_structure_doc.py -q
Pop-Location
```

If a later `curl.exe` says `error encountered when reading a file`, the terminal
isn't in `manual-tests`: run the `cd` line from Setup again.

**Pass:** it ends with `N passed` and no `failed`.

## Step 2: Lingo status

```powershell
Invoke-RestMethod "$B/lingo/status" | Select-Object version, commercial_only, default_tts_engine, db_schema_version, emotions
```

**Pass:**
- `commercial_only` is `True`.
- `default_tts_engine` is `voxcpm2`.
- `db_schema_version` is `2`.
- `emotions` lists 8: neutral, explaining, encouraging, excited, serious,
  questioning, praising, empathetic.

## Step 3: Commercial-only policy

**3a. The engine list.**

```powershell
(Invoke-RestMethod "$B/engines").tts.backends | Select-Object id, available | Format-Table
```

**Pass:**
- `omnivoice`, `omnivoice-gguf`, `indextts2` and `supertonic3` don't appear.
- `voxcpm2` and `chatterbox-hi` show `available = True`.

**3b. Selecting a blocked engine.**

```powershell
curl.exe -s -X POST "$B/engines/select" -H "Content-Type: application/json" --data-binary "@select-omnivoice.json"
```

**Pass:** the answer says `Backend omnivoice is blocked: this build allows only
models whose licence permits commercial use.`

**3c. Generating with a blocked engine.**

```powershell
curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@script-blocked-engine.json"
```

**Pass:** `Engine 'omnivoice' is not allowed for commercial use.`

**3d. Translation providers.**

```powershell
(Invoke-RestMethod "$B/engines/translation").engines.id -join ", "
```

**Pass:** `nllb`, `google` and `mymemory` are missing. The online ones that
remain (DeepL, Microsoft and others) only work with an API key you add yourself.

## Step 4: Hindi number reading (a native speaker should review this)

```powershell
Push-Location ..\..\..
uv run python docs/lingo/manual-tests/numbers.py
Pop-Location
code numbers-result.txt
```

Each line shows the input and then how it will be spoken. Check that every
reading is natural Hindi:

| Input | Expected |
|---|---|
| 1,25,000 रुपये | एक लाख पच्चीस हज़ार रुपये |
| ₹250.50 | दो सौ पचास रुपये पचास पैसे |
| 4:30 बजे | साढ़े चार बजे |
| 10:15 पर | सवा दस पर |
| 15/08/2026 | पंद्रह अगस्त दो हज़ार छब्बीस |
| 95% | पचानवे प्रतिशत |
| 1ला / 2रा | पहला / दूसरा |
| 1,40,00,00,000 | एक सौ चालीस करोड़ |
| 3 examples | तीन examples (the English word stays) |

**Fail:** any reading a native speaker wouldn't say. Write down the input and
the reading you'd expect, so we can add it as a test. To try your own sentences,
add them to the `CASES` list in `numbers.py` and run it again.

## Step 5: Script checking

```powershell
curl.exe -s -X POST "$B/lingo/tts/scripts/validate" -H "Content-Type: application/json" --data-binary "@script-bad.json"
curl.exe -s -X POST "$B/lingo/tts/scripts/validate" -H "Content-Type: application/json" --data-binary "@script-voxcpm2.json"
```

**Pass:**
- The first answer reports two problems: `unknown emotion 'furious'` and
  `duplicate line id 'l01'`.
- The second answer is `{"ok":true,"problems":[]}`.

## Step 6: Generate 5 lines with VoxCPM2 (about 1–2 min)

```powershell
$t = curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@script-voxcpm2.json" | ConvertFrom-Json
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
```

The second command prints events as they happen: one `progress` per line, then
`done`. **Pass:** `"generated": 5, "failed": []`.

Open the results:

```powershell
explorer "$env:APPDATA\OmniVoice\lingo\outputs\scr_9001"
```

Each line has a folder with `raw.wav` (the engine's output), `audio.wav` (the
mastered file) and `meta.json`.

**Listen to each `audio.wav`:**
- Is the Hindi clear and the English word ("fractions") pronounced in English?
- Do the numbers sound right? ("10 में से 9" → "दस में से नौ")
- Does the delivery match the emotion?

  | Line | Emotion |
  |---|---|
  | l01 | explaining |
  | l02 | praising, strong |
  | l03 | questioning |
  | l04 | empathetic |
  | l05 | serious |

- Are all 5 equally loud?

**Check `meta.json` for one line** (open it in VS Code):
- `spoken_text` has the numbers written out in words.
- In `loudness`:
  - `output_i` is between −16.5 and −15.5.
  - `output_tp` is −1.0 or lower.
  - `sample_rate` is 48000 and `bit_depth` is 24.
  - `within_spec` is `true`.

The demo voice is an English speaker, so a Hindi accent problem here isn't a
failure. Judging voice quality waits for a consented teacher voice.

## Step 7: Regenerate one line, and the seed

Same seed, same take. Note the fingerprint of l02, regenerate only that line,
and compare:

```powershell
$before = (Get-FileHash "$env:APPDATA\OmniVoice\lingo\outputs\scr_9001\l02\raw.wav").Hash
$t = curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@regenerate-l02.json" | ConvertFrom-Json
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
$after = (Get-FileHash "$env:APPDATA\OmniVoice\lingo\outputs\scr_9001\l02\raw.wav").Hash
$before -eq $after
```

**Pass:**
- Only l02 is generated (`"generated": 1`).
- The last line prints `True`: the same seed reproduced the same take.

## Step 8: Reading results through the API

```powershell
(Invoke-RestMethod "$B/lingo/tts/scripts/scr_9001/outputs").lines | Select-Object line_id, emotion, seed, duration_s
curl.exe -s -o "$env:TEMP\l01.wav" "$B/lingo/tts/scripts/scr_9001/lines/l01/audio"; start "$env:TEMP\l01.wav"
```

**Pass:** the table lists all 5 lines, and l01 plays.

## Step 9: Cancelling a job

```powershell
$t = curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@script-voxcpm2.json" | ConvertFrom-Json
curl.exe -s -X POST "$B/lingo/tasks/cancel/$($t.task_id)"
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
```

**Pass:** `{"cancelled":true,...}`, and the stream ends with
`{"type": "cancelled"}`.

## Step 10: Chatterbox Hindi (about 1 min)

```powershell
$t = curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@script-chatterbox.json" | ConvertFrom-Json
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
explorer "$env:APPDATA\OmniVoice\lingo\outputs\scr_9002"
```

**Pass:**
- `"generated": 5`.
- In each `meta.json`:
  - `engine` is `chatterbox-hi` and `watermark` is `true`.
  - `exaggeration` is higher for l02 (praising, strong; about 0.94) than for
    l01 (explaining; 0.45).
  - `cfg_weight` is lower where exaggeration is higher.
  - The `loudness` rules from step 6 hold.

**Listen:**
- Compare with VoxCPM2's files from step 6: same lines, same voice.
- Is l02 clearly livelier than l01?

## Step 10b: IndicF5 (about 2 min, plus a 1.4 GB download the first time)

Install **IndicF5** from **Model Catalogue** first. It needs the Hugging Face
token in Settings → Credentials and the model's terms accepted on
huggingface.co.

```powershell
$t = curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@script-indicf5.json" | ConvertFrom-Json
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
explorer "$env:APPDATA\OmniVoice\lingo\outputs\scr_9003"
```

**Pass:**
- `"generated": 3`.
- In each `meta.json`:
  - `engine` is `indicf5` and `emotion_method` is `emotion_reference`.
  - `spoken_text` has the English words in Devanagari: फ्रैक्शन्स, पिज़्ज़ा.
  - `english_words` lists them with `"source": "list"`.
  - `unreviewed_words` lists them until a native speaker confirms them.
  - The `loudness` rules from step 6 hold.

**Listen:**
- "fractions" and "pizza" should sound like the English words.
- The numbers should be read as Hindi words.
- The voice should match the demo voice, which has no emotion clips, so the
  delivery follows its clip.

## Step 10c: Listening-test bake-off (about 25 min for all 48 lines)

Needs VoxCPM2, IndicF5 and Chatterbox Hindi installed, and the quality checks
(`POST /lingo/eval/install`). Every engine reads the 48 test lines
(`lingo/eval/bakeoff_set.v1.json`) in one voice, then every take is scored:

```powershell
$r = curl.exe -s -X POST "$B/lingo/eval/bakeoff" -H "Content-Type: application/json" -d '{\"profile_id\": \"2ecdb918\"}' | ConvertFrom-Json
curl.exe -sN "$B/lingo/tasks/stream/$($r.task_id)"
explorer $r.folder
```

For a quick check, add `\"line_ids\": [\"l01\", \"l09\", \"l22\"]`. To continue a
run that stopped (a crash, a missing engine), send `{\"run_id\": \"<run id>\"}`:
only the missing takes are generated and scored.

**Pass:**
- The stream ends with `"type": "done"` and names the `leader`.
- The run folder has one folder per engine with each line's `audio.wav`,
  `meta.json` and `score.json`, plus `report.md` and `summary.json`.
- `report.md` shows, per engine: usable takes, word error rate, voice
  similarity, sound quality, loudness and speed; then the same per emotion and
  per kind of line, and every take with a problem.
- `GET /lingo/eval/bakeoff` lists the run, and `GET /lingo/eval/bakeoff/<run id>`
  returns the summary.

**Listen:** open a few takes of each engine for the same line, and compare
them with the report's problem list.

## Step 10d: The listeners' rating pack (about 1 min, then the listening)

Build the pack for a finished run (from step 10c):

```powershell
$p = curl.exe -s -X POST "$B/lingo/eval/bakeoff/$($r.run_id)/pack" | ConvertFrom-Json
explorer $p.folder
```

**Pass:**
- The folder has `index.html` and `audio\` with one WAV per take (random names)
  plus `reference.wav`. No file name and nothing in `index.html` names an
  engine; the key is `rating_key.json` in the run folder, outside the pack.
- Open `index.html` in a browser, type listener number `1`, start:
  - each line shows its sentence, the real clip and 3 recordings A, B, C;
  - a recording's questions stay locked until it has played to the end;
  - **Next line** works only when all 3 are answered;
  - closing the browser and starting again with number `1` continues on the
    same line, with the answers kept; number `2` gets a different order;
  - **Save results** downloads `lingo-ratings-listener-1.json`.

Import the file:

```powershell
curl.exe -s -X POST "$B/lingo/eval/bakeoff/$($r.run_id)/ratings" -H "Content-Type: application/json" --data-binary "@$HOME\Downloads\lingo-ratings-listener-1.json"
```

**Pass:** the answer gives the listener and how many ratings were kept, and
the run's `report.md` gains a "Listener ratings" section: naturalness, voice
match and feelings heard per engine, and the engine to use per emotion.
Importing the same listener again is refused (HTTP 409) unless the URL ends
with `?replace=true`; a file for another pack is refused (HTTP 422).

Building the pack again replaces it, and ratings for the old pack no longer
count, so build it once before sending it out.

## Step 11: The Chatterbox watermark setting

```powershell
(Invoke-RestMethod "$B/lingo/settings").settings | Format-Table key, value, default
curl.exe -s -X PUT "$B/lingo/settings" -H "Content-Type: application/json" --data-binary "@watermark-off.json"
```

Run step 10 again, then open `scr_9002\l01\meta.json`. **Pass:** `"watermark":
false`. The watermark can't be heard, so the files will sound the same.

Turn the watermark back on:

```powershell
curl.exe -s -X PUT "$B/lingo/settings" -H "Content-Type: application/json" --data-binary "@watermark-on.json"
```

## Step 12: Emotion reference clips (API only, for now)

```powershell
$clip = "$env:APPDATA\OmniVoice\voices\demo0001.wav"
curl.exe -s -X PUT "$B/lingo/voices/teacher_test/emotion-refs/neutral" -F "audio=@$clip" -F "transcript=<transcript-neutral.txt"
curl.exe -s "$B/lingo/voices/teacher_test/emotion-refs"
curl.exe -s -X PUT "$B/lingo/voices/teacher_test/emotion-refs/furious" -F "audio=@$clip" -F "transcript=<transcript-neutral.txt"
curl.exe -s -X DELETE "$B/lingo/voices/teacher_test/emotion-refs/neutral"
curl.exe -s -X DELETE "$B/lingo/voices/teacher_test/emotion-refs/neutral"
```

**Pass**, in order:
1. The upload answers with `duration_s` 7.28.
2. The list shows the `neutral` clip, `present: true`.
3. `furious` is refused: `Unknown emotion`.
4. The delete returns `{"deleted":true}`.
5. The second delete says `No clip for that emotion.`

IndicF5 and MOSS-TTS speak every line in the delivery of its emotion's clip.

## Step 12b: Data validation on the sample folder (about 1 min)

```powershell
cd "d:\SkillsYard Projects\Lingo\VoiceStudio-Fork\VoiceStudio"
uv run --no-sync python -m lingo.validate sample D:\Lingo\sample-data
uv run --no-sync python -m lingo.validate check D:\Lingo\sample-data --measure
uv run --no-sync python -m lingo.validate approve D:\Lingo\sample-data tk_0001 --reviewer rev_01
uv run --no-sync python -m lingo.validate manifest D:\Lingo\sample-data
uv run --no-sync python -m lingo.validate verify D:\Lingo\sample-data v001
uv run --no-sync python -m lingo.validate coverage D:\Lingo\sample-data
uv run --no-sync python -m lingo.validate sample D:\Lingo\sample-broken --break face_frozen
uv run --no-sync python -m lingo.validate approve D:\Lingo\sample-broken tk_0001 --reviewer rev_01
```

**Pass:**
- The check ends with `0 errors, 0 warnings`.
- `approve` prints `tk_0001: approved`; the take folder gains `review.json`
  and `derived\qc.json`.
- `manifest` prints `v001: 1 takes` with counts and a content hash, and
  `verify` prints `"usable": true`.
- `coverage` lists minutes per emotion and what is still missing.
- The broken sample can't be approved: the reason names `qc.face` (frozen
  face frames).

See [data-validation.md](data-validation.md) for every command.

## Step 12c: Data preparation on a demo recording day (about 2 min)

Follow "Try it on a demo day" in [data-preparation.md](data-preparation.md):
`demo`, `sheet`, fill in the sheet, `import`, `process`, then
`lingo.validate check --measure --raw`.

**Pass:**
- `sheet` pairs both takes' files (the camera files `C0001`/`C0002` with
  `MIC_001`/`MIC_002`, the iPhone files by name) with no warnings.
- `import` prints `imported tk_0001, tk_0002`; running it again prints that
  both were already imported.
- `process` prints both takes as `processed` with a sync error well under
  16 ms; each take gains `derived\audio.wav` and `derived\face.json`, and
  `take.json` gains `sync` with an offset per camera and for `face_csv`.
- The check ends with `0 errors, 0 warnings`.

## Step 12d: Face animation for generated lines (about 1 min)

Needs the word-timing model (data-preparation.md step 5). Open any
`preview.html` in `D:\Lingo\previews\track3\` in Chrome or Edge and press
play, or make new ones from a script's outputs:

```powershell
uv run --no-sync python -m lingo.expression animate "$env:APPDATA\OmniVoice\lingo\outputs\scr_9010" --preview
```

**Pass:**
- Each line prints its frames, words and stressed words (and "question").
- Each line folder gains `face.json`, `emotion.json` and `preview.html`.
- In the preview: the mouth opens with the voice and shuts on प ब म; the eyes
  blink now and then and glance away briefly; the head moves a little and
  nods on stressed words; on a question the brows rise and the head tilts at
  the end.

See [expression.md](expression.md).

## Step 12e: Faces on the 3D character in Unity (about 10 min)

Open the `Lingo` Unity project. Then follow [unity.md](unity.md): **Lingo →
Import Line Folders…** (choose `D:\Lingo\previews\track3`), select
`Camila.prefab`, **Lingo → Create Face Test Scene**, then press Play.

**Pass:**
- The Package Manager shows no errors, and the **Lingo** menu is there.
- The Console prints `Character Creator 4: 59/59 channels drive …` the first
  time you press Play A or Play B.
- The mouth, jaw and teeth move with the voice. The lips close on प ब म, the
  eyes blink and look around, and the head nods and tilts.
- After a vote, the panel says which version was A and which was B, and
  `LingoResults/face_ab.csv` gains a row.

## Step 13: The desktop app (a quick look)

Stop the backend in terminal 1 (Ctrl+C), then run this from the repository
folder:

```powershell
bun run dev
```

Check in the app:
- **Settings → Models:**
  - **Chatterbox Hindi** appears as installed.
  - OmniVoice isn't offered.
  - There's no prompt to download the OmniVoice GGUF.
- **The TTS engine picker** defaults to VoxCPM2, and every engine it shows is
  one of those listed in step 3a.
- **Translation settings** don't offer Google (free), MyMemory or NLLB.

We haven't driven these screens ourselves yet, so screenshots of anything that
looks wrong are welcome.

## Step 14: Emotion clips (needs recordings)

Follow [emotion-clips.md](emotion-clips.md): record 8–10 s clips for a few
emotions, upload them, and run `script-python-intro.json` before and after.

**Pass:** each line's `meta.json` shows `"emotion_method": "emotion_reference"`
for emotions that have a clip, and those lines sound closer to the clip's
delivery than the run without clips.

## Step 15: Voice training (needs at least set 1 of the recording kit)

Follow [voice-training.md](voice-training.md): record the kit, check the
dataset, install the quality checks, train, listen, activate, and compare a
script with the adapter on and off.

**Pass:**
- the check reports `ok`, and a dataset without consent for training is refused;
- `/lingo/eval/status` shows `ready: true` after the install;
- the `data_report` event lists any line you deliberately misread (read one
  line with different words) as "doesn't match its script line";
- there is an `evaluation` event for `base` and for each checkpoint, and the
  run ends with `done`, an `adapter_id`, the `gate` result and `can_activate`;
- an adapter with `can_activate: false` is refused with HTTP 409;
- in a listening session, the `a` and `b` files of a pair differ, and voting
  doesn't reveal which was the new voice;
- with the adapter active, `meta.json` shows it and its 3 scored `takes`, and
  the lines sound like the teacher in each emotion;
- cancelling a training run registers nothing, and resuming it continues from
  its last checkpoint;
- while a voice trains, generating a line answers "The GPU is busy".

## Step 16: GRPO (optional, about 2.5 hours)

Run step 6 of [voice-training.md](voice-training.md) on an adapter that passed.

**Pass:** progress shows `reward` and `kl`; the new version can't be activated
before a listening test (HTTP 409 naming the test), and can after 16 votes
that prefer it.

## Not testable yet

- **MOSS-TTS seed:** needs MOSS installed (8B model, about 16 GB). Covered by
  automated tests only.
- **Lingo screens:** come in Track 7.

## Reporting a problem

For each failure, note:
- the step number;
- the command you ran;
- what you saw;
- for audio, the `scr_…\l…` folder.

The backend's full log is in terminal 1.
