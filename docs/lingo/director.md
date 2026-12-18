# Directing plain text (punctuation, emotion, pauses)

Teachers' text often arrives with no commas, no full stops and no emotion
labels. Speech engines take most of their pauses from punctuation, and a Lingo
script needs an emotion on every line, so plain text used to come out as one
flat, run-on line. The **director** reads the text first and turns it into a
normal script, the way a teacher would deliver it:

1. **Punctuation.** A local language model adds `, । ? !` where a teacher
   would pause or end a sentence. Every sentence ends with a stop, because
   the engine's sentence-end pause needs one.
2. **Emotion.** Each sentence gets one of the 8 emotions and an intensity
   (1–3), chosen from the whole paragraph: "शाबाश" is praising, a question
   to the learner is questioning, a rule for the exam is serious.
3. **Speaking units.** Neighbouring sentences with the same emotion become one
   script line (at most 200 characters), so the engine speaks them with its
   own flow. Lines change only at sentence ends.
4. **Pauses.** Each line gets `pause_after_ms`: 350 ms before the next
   sentence, 700 ms at a paragraph break, 900 ms at a new topic. Commas inside
   a line are the engine's own short pauses. These values are starting points
   for the listening test.
5. **One voice.** A passage is heard as one take, so every line is spoken
   from the same clip: the voice's neutral clip, or its profile when it has
   none. The emotion goes in as a written direction (VoxCPM2) or exaggeration
   (Chatterbox) instead of a clip per emotion. Every line also shares one
   seed (a seed set on a line still wins). Before this, each line copied its
   own emotion's clip, and because those clips were recorded separately, the
   bass and brightness changed at every pause (measured: bass share 18–48%
   across the 8 lines of the lesson). Engines whose only emotion control is
   the clip (IndicF5, MOSS) still use a clip per emotion.
6. **One passage.** After the lines are generated, they are joined into
   `passage.wav`, with the take's own room tone in the pauses (not dead air).
   Before joining, each line's tone is matched to the passage's typical tone:
   a gentle EQ, at most 3 dB in any band, that leaves its loudness alone
   ([tone.py](../../lingo/tts/tone.py)). `timing.json` says where each line
   starts and how much its tone was corrected (`tone_match_db`).

**Your words are never changed.** The model may only add punctuation. If its
answer adds, drops or changes a word, it is asked again. If the second answer
also changes words, its sentence breaks and emotions are kept but rebuilt
from your original words (when at least 90% line up), and the script's
`direction.warnings` say so. Otherwise simple rules direct that paragraph:
existing punctuation and length split it, and clear cues (questions, praise
words, reassurance, `!`) pick the emotion.

Code: [director.py](../../lingo/tts/director.py) (direction),
[assemble.py](../../lingo/tts/assemble.py) (the passage),
[tone.py](../../lingo/tts/tone.py) (tone matching),
[director_eval.py](../../lingo/eval/director_eval.py) (scoring).

## Set up (once per computer)

The director uses [Ollama](https://ollama.com) (MIT licence) with
**Qwen3 8B** (Apache-2.0, supports Hindi). Both are free for commercial use,
run on this computer, and send nothing anywhere.

```powershell
winget install --id Ollama.Ollama -e
ollama pull qwen3:8b
```

The model takes about 5 GB of graphics memory while it directs, then unloads
so speech generation has the GPU. Without Ollama the director still works,
with the rules only (much weaker: they can't find sentence ends in text with
no punctuation).

Settings (environment variables, optional): `LINGO_LLM_URL` (default
`http://127.0.0.1:11434`), `LINGO_LLM_MODEL` (default `qwen3:8b`).

> To speak in one recording's own pace, pauses and emotions (not only its
> voice), see [reference feel](reference-feel.md); it uses the director first.

## Use it

**In the app (Voice Cloning).** The composer has an **Auto pauses & emotion**
switch, on by default. With it on, type plain text and click Generate: the
director adds the punctuation a person would type (`।`, `,`, `?`, `!`) and
paragraph breaks, without changing a word, and the directed text is spoken
**in one take** with the screen's own voice (saved voice or clip) and
settings, exactly as if you had typed that punctuation. The engine places its
pauses from the punctuation, and emotion comes from the words and the
director's `!` and `?`. The result is one ordinary take: it plays, downloads
and appears in history like any other, and the output shows the directed text.

Until 2026-12-18 each sentence was spoken separately and the sentences were
joined with planned pauses. Measured on "Hello आज से हम सीखेंगे programming
language what is python python क्या है" with VoiceStudio TTS
(`D:\Lingo\compare\auto-pause\`):

| Take | Pauses |
|---|---|
| Plain text, no director | none |
| Punctuation typed by hand, one take | 199 ms, 279 ms |
| Director, sentences joined (before) | 540 ms, 520 ms: too long, and the voice changed at each join |
| Director, one take (now) | 199 ms, 299 ms: the same as typed punctuation |

**Stray pauses.** The engine also samples a few pauses of its own: on "तोह
हमने सीखा प्रोग्रामिंग लैंग्वेज में इंस्ट्रक्शन का मतलब ही कमाण्ड होता है", about one
take in four stopped for 150–400 ms in the middle of a phrase ("लैंग्वेज में |
इंस्ट्रक्शन का"). After the take, each silence of 150 ms or more is placed in
the text by the share of syllables spoken before it. One within about half a
second of a punctuation mark or paragraph break is the text's own pause and
stays; one far from every mark shrinks to 60 ms, the gap between two words.
The saved take is replaced, so history plays what you heard
([pauses.py](../../lingo/tts/pauses.py)). On 21 takes of that sentence,
pauses at the comma fell within 0.13 s of where the text puts them and stray
ones 1.2 s or more away: all stray ones were shortened, no comma pause was
touched, and every word was still there (`D:\Lingo\compare\content-pause\`,
`before-7438b923.wav` vs `fixed-7438b923.wav`).

The app never falls back to rules. If Ollama isn't running, a popup says so
with one action, **Turn on Ollama and try again**: it starts the installed
Ollama (`ollama serve`; it keeps running after VoiceStudio closes) and runs
the same take again. If Ollama isn't installed or can't start, the popup says
why. If the model is missing, the take fails with the command to run
(`ollama pull qwen3:8b`). Behind it: `POST /lingo/tts/speak` (the
`/generate` form, answered like `/generate`, plus `X-Lingo-Direction`),
`GET /lingo/tts/director/status` and `POST /lingo/tts/director/start`
([speak.py](../../lingo/tts/speak.py),
[ollama_service.py](../../lingo/tts/ollama_service.py)).

In the app's API (backend running on port 3900):

```powershell
$B = "http://127.0.0.1:3900"
$text = Get-Content -Raw -Encoding utf8 lesson.txt   # blank lines separate paragraphs
$d = Invoke-RestMethod -Method Post "$B/lingo/tts/direct" -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes((@{ text = $text; title = "Fractions" } | ConvertTo-Json)))
$d.script.lines | Format-Table emotion, intensity, pause_after_ms, text
```

Check the lines (edit `text`, `emotion` or `pause_after_ms` if you disagree),
then run the script as usual. A directed script run in full is joined into
one passage at the end (a `passage` event in the stream):

```powershell
$t = Invoke-RestMethod -Method Post "$B/lingo/tts/scripts/run" -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes((@{ script = $d.script; profile_id = "<voice id>" } | ConvertTo-Json -Depth 6)))
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
curl.exe -s -o passage.wav "$B/lingo/tts/scripts/$($d.script.id)/passage"
```

After regenerating one line, join the passage again with
`POST /lingo/tts/scripts/assemble` and the same `{script}` body.

From the command line (prints the script, or `--out script.json`):

```powershell
uv run --no-sync python -m lingo.tts.director --file lesson.txt --out script.json
```

`use_model: false` in the API (or `--rules`) skips the language model.

## How good is it

`python -m lingo.eval.director_eval --model qwen3:8b` scores the director on
15 teaching paragraphs ([director_set.v1.json](../../lingo/eval/director_set.v1.json)):
the director gets each with every punctuation mark removed and is compared
word by word with the answer key. The key is a draft by the developer; the
team reviews and corrects it.

| 2026-12-17, RTX 5060 Ti | Rules only | Qwen3 4B | Qwen3 8B |
|---|---|---|---|
| Sentence ends (F1) | 0.03 | 0.82 | **0.89** |
| Commas (F1) | 0.07 | 0.38 | **0.54** |
| Questions found | 0% | 100% | **100%** |
| Emotion agrees with the key | 59% | 70% | 66% |
| Paragraphs the model directed (no fallback) | – | 100% | 100% |
| Time for all 15 | 0 s | 33 s | 56 s |

Qwen3 8B is the default: clearly better at sentence ends and commas, which
decide the pauses. Emotion is where models and the key disagree most, partly
because several emotions fit one sentence (praising or encouraging?); the
blind listening test against ElevenLabs decides whether it needs a bigger
model (Qwen3 14B fits the GPU on its own).

**One voice through the passage.** How alike a passage's lines sound,
measured as the speaker-embedding cosine between lines (the voice check's
model), on 5 paragraphs in Suyal's cloned voice:

| 2026-12-17 | Between lines | To the neutral clip |
|---|---|---|
| A clip per emotion (before) | 0.61 | 0.61 |
| One clip, one seed, tone matched (now) | 0.67 | 0.70 |
| One long take, cut into 3 s pieces (for reference) | 0.78 | 0.74 |

One clip is better on all 5 paragraphs, but separate generations still differ
more than one long take does; picking the best of several takes per line by
closeness to the neutral clip is the next step.
