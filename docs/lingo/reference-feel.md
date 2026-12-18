# Reference feel: every take in one recording's voice and delivery

A voice clone copies how a voice *sounds*. This copies how it *speaks*: its
pace, its pauses, and how it sounds when it explains, praises or asks. You give
one reference recording once, and every take after that is spoken in that
voice, the way that person speaks.

Code: `lingo/tts/style.py`, routes `backend/api/routers/lingo/styles.py`.

## How it works

1. **Learning the reference** (`POST /lingo/tts/styles`)
   - The recording is transcribed with timings (the app's own `/transcribe`, accurate mode).
   - It is cut at the speaker's own pauses into clips of 3.5–12 s, so no clip starts or ends mid-word.
   - The director's model gives each clip the emotion of what it says. For each emotion the reference has, one clip is kept: the one closest to the speaker's typical pace.
   - Two measures come from the whole recording:
     - **Pace:** syllables per second of speech, counted as spoken. Hindi's silent "a" is dropped (अब is one syllable), so कमांड and "command" both count as two.
     - **Pauses:** the typical silence between sentences, inside a sentence, and at a longer break.
2. **Speaking** (`POST /lingo/tts/styles/{id}/speak`)
   - Plain text goes through the [director](director.md), which adds punctuation and picks an emotion for each sentence.
   - Each line is spoken from the clip of its emotion, or the nearest emotion the reference has. The engine gets the clip and its transcript, and continues it, so it speaks the line the way the clip was spoken. No emotion instruction is sent; the clip carries it.
   - A line faster or slower than its clip is brought back to the clip's pace:
     - IndicF5 renders the line again at the right `speed`;
     - any other engine's line is time-stretched with ffmpeg, which keeps the pitch.
     - Pace changes are held to 0.75×–1.33×.
   - The lines are joined with the speaker's own measured pauses, room tone and matched tone. The result is one take in history.

Only engines that continue their prompt copy delivery: **IndicF5** (the default,
best for Hindi), **VoxCPM2**, CosyVoice 3 and MOSS-TTS. Chatterbox (Hindi) copies
only the timbre, so it is refused.

## What makes a good reference

- **Length:** 1–3 minutes, one speaker (accepted: 8 s to 15 min, audio or video).
- **Quality:** 44.1 or 48 kHz, close mic, quiet room. Every take copies the
  recording's quality: a 16 kHz recording gives muffled takes, and the style
  then carries a `low_sample_rate` warning.
- **Range:** speak the way the takes should sound. If you want praise to sound
  like praise, include some praise ("शाबाश! बहुत बढ़िया!"), a question, an
  explanation and a serious remark. Emotions the reference lacks come back as
  `emotions_missing`, and their lines use the nearest emotion it has.

## Use it

Ollama must be running (as for the director). Without it, both routes answer
`503` with `code: "ollama_offline"`, the same as the clone screen's switch.

```powershell
# 1. Learn a reference (once)
curl.exe -s -X POST http://127.0.0.1:3900/lingo/tts/styles `
  -F "audio=@D:\Lingo\reference.wav" -F "name=Suyal"
# -> {"id": "sty_1a2b3c4d", "pace": 5.1, "pauses": {...}, "by_emotion": {...}, "clips": [...], "warnings": [...]}

# 2. Speak plain text in it (any number of times)
curl.exe -s -X POST http://127.0.0.1:3900/lingo/tts/styles/sty_1a2b3c4d/speak `
  -H "Content-Type: application/json" `
  -d '{\"text\": \"चलो command सीखे ready हो अपनी coding journey के लिए\"}' -o take.wav
```

| Route | What it does |
|---|---|
| `POST /lingo/tts/styles` | Form: `audio` (file), `name`, `language` (optional). Returns the style |
| `GET /lingo/tts/styles` | Every style |
| `GET /lingo/tts/styles/{id}` | One style: its clips, emotions, pace, pauses and warnings |
| `GET /lingo/tts/styles/{id}/clips/{clip}/audio` | Listen to one clip |
| `DELETE /lingo/tts/styles/{id}` | Remove a style and its files |
| `POST /lingo/tts/styles/{id}/speak` | JSON: `text`, `engine` (default `indicf5`), `language`, `seed`, `match_pace` (default true). Returns a WAV and history take like `/generate`, plus `X-Lingo-Direction` (the directed lines) and `X-Lingo-Style` (each line's clip, pace, speed, stretch and pause, base64 JSON) |

Styles are stored in `%APPDATA%\OmniVoice\lingo\styles\<id>\`: `reference.wav`,
`clips\*.wav` and `style.json`.

## First check (2026-12-18)

- **Reference:** "11 labs female", 56.5 s at 16 kHz.
- **Style learned:** 6 clips; pace 5.1 syllables a second; pauses 510 ms between sentences, 340 ms inside one, 1.53 s at a longer break.
- **Text:** the test sentence and passage, given with no punctuation.
- **Output:** `D:\Lingo\compare\style-demo\`.

| Engine | Words (the backend's transcription) | Pace |
|---|---|---|
| IndicF5 | All right, including "command" and "अब", which it dropped before pace matching | Re-rendered at 0.75–0.88 speed; its first takes were up to 1.8× too fast |
| VoxCPM2 | All right except pizza ("पीछा") | Stretched 0.75–0.86× |
