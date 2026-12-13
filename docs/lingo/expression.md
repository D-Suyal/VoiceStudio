# Face animation for generated lines (expression and lip sync)

Every generated line (audio plus the text it says, its emotion and strength)
can get a `face.json`: the 52 ARKit face shapes plus head and eye angles, 60
frames a second for exactly the length of the audio, in the format the Unity
importer reads (data-spec §6.8), and an `emotion.json` (§6.7). A browser
preview plays it on a simple 2D face.

This is the first, rule-based version (plan Track 3.1–3.3, and Track 2.5 for
the lips). Audio2Face (Track 2.1–2.2) and our own trained face model (Track
2.3, 6.4) will replace the lips and add learned motion later; this version
keeps everything working until then.

## Try it

It needs the word-timing model ([data-preparation.md](data-preparation.md)
step 5). From the repository folder:

```powershell
uv run --no-sync python -m lingo.expression animate D:\Lingo\previews\track3 --preview
```

The folder is one generated line (`audio.wav` and `meta.json`, as the script
runner and the listening test write them) or a folder of such lines, for
example a script's outputs (`%APPDATA%\OmniVoice\lingo\outputs\scr_9010`).
Each line gets `face.json`, `emotion.json` and, with `--preview`,
`preview.html`: open it in Chrome or Edge and press play. Four listening-test
lines are ready in `D:\Lingo\previews\track3\` (an explanation with numbers, a
question, an excited line, and one that starts in English).

The preview shows the timing and character of the motion: lids, irises,
brows, the mouth's opening, width and rounding, the head's turn and tilt, and
live values of a few channels. It is not what the final avatar looks like:
judge that in Unity.

## What drives each part

| Part | How |
|---|---|
| **Lips** | The word-timing aligner says when each Devanagari letter is spoken (English words through their Devanagari spelling). Each letter has a mouth shape: lips pressed for प ब म, lower lip under the teeth for फ़ and व, wide for आ, spread for इ ए, rounded for उ ओ, and so on. A consonant without a vowel sign carries Hindi's inherent अ, except at the end of a word. Shapes blend into their neighbours, the jaw follows the loudness of the voice, and lips always close on प ब म |
| **Emotion** | Each emotion has a base face, scaled by strength (slightly 50%, normal 75%, strongly 100%): a smile and squinting cheeks for praising, brows down for serious, inner brows up for empathetic, wide eyes and raised brows for excited, and so on |
| **Blinks** | At the emotion's rate (12 a minute for serious, up to 22 for excited), with natural irregular gaps; sometimes after the last word |
| **Eyes** | On the viewer, with small quick looks away every 1–2.5 s while speaking; on the viewer for a question's last word |
| **Head** | A slight continuous sway; a nod on stressed words (the loudest, highest words, at most one per 1.2 s); a tilt and slightly raised chin at a question's end; some emotions hold a tilt (empathetic) or a raised chin (excited) |
| **Brows** | Lift on stressed words, and more at a question's end |

The same line always animates the same way: the motion is seeded from the
line's seed.

## Tuning

Everything about how emotions look and move is in
`lingo/expression/expressions.v1.json`: each emotion's base face, blink rate,
how much the head moves, any held tilt or chin, and the gaze range; plus the
nod size, question tilt and brow lifts. The mouth shapes are `POSES` in
`lingo/face/lipsync.py`. Change them after watching previews and, above all,
the Unity character.

## Measured on four listening-test lines

| | |
|---|---|
| The jaw follows the voice's loudness | correlation 0.71–0.85 |
| Lips closed on every प ब म | jaw at most 0.06 on all 15 |
| Frames | exactly the audio's length × 60 |
| A question's last word | eyes on the viewer, head tilted about 6° |
| Blinks on short lines | about 20 a minute where the rate says 16 (the extra one after finishing a sentence) |

## Angles

Degrees. Yaw positive towards the character's left, pitch positive up, roll
positive towards the character's left shoulder. Head angles stay within ±30°.
