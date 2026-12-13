# Audio2Face go/no-go (plan Track 2.1)

Can NVIDIA's Audio2Face-3D v3.0 animate our Hinglish lines on this PC, as the
52 ARKit face shapes our Unity character uses? Tested 2026-12-12/13.

**Verdict: conditional go.** It runs, outputs ARKit natively, is faster than
real time on the CPU alone, closes the lips on प ब म, and its licence allows
commercial use. On Hinglish it opens the mouth less and follows the voice less
closely than on English, so whether it looks better than our rule-based lips
is for people to judge: first in the previews below, then in Unity, and
finally against the teacher's real face in the comparison (Track 2.4). Until
then the rule-based lips stay the default.

## Compare the two yourself

On a 3D character in Unity: Camila, with a blind A/B panel that saves your
votes. See [unity.md](unity.md).

The quicker 2D previews are in `D:\Lingo\previews\track3\<line>\` (lines
l09, l19, l31, l46). Open them in Chrome or Edge and press play:

- `preview.html`: our rule-based lips and expression;
- `preview_a2f.html`: Audio2Face's 52 face shapes (lips, jaw, cheeks, brows,
  blinks), with the same head and eye angles from our rules.

Look at: do the lips close on प ब म, does the mouth open on आ, does the mouth
follow the voice, does the face look alive or stiff?

## How it was run

No system-wide install: the model ships as a standard ONNX file, which the
app's ONNX Runtime runs on the CPU. The rest of NVIDIA's processing is
reproduced in Python from the SDK's source (MIT,
`NVIDIA/Audio2Face-3D-SDK` @ `1ca0f02`):

1. One-second windows of 16 kHz audio, every half second, from one second
   before the start (the SDK's padding); the network's memory (GRU state)
   carries from window to window; new random noise for each window (fixed
   seed, so runs repeat).
2. Each window gives 60 frames at 60 fps; the middle 30 are kept.
3. The skin animator: offsets from the neutral face, two-stage smoothing,
   upper and lower face blended by a soft mask.
4. The blendshape solve: bounded least squares over the frontal face with the
   rig's regularisation (L1, L2, symmetry, temporal), weights 0–1.

NVIDIA's face rig (`bs_skin_<identity>.npz`) holds exactly the 52 ARKit
shapes under Apple's names, so the result is our `face.json` channels with no
remapping. Identity used: Mark (Claire and James also exist).

The research scripts are in `D:\Lingo\research\audio2face\`; the model is in
the app's Hugging Face cache (`nvidia/Audio2Face-3D-v3.0` @ `b7413273`,
777 MB).

## Measurements (20 Hinglish lines, VoxCPM2, listening-test lines l01–l20)

| | Audio2Face | Our rule-based lips |
|---|---|---|
| Speed | 0.81 s per second of audio, CPU only | instant |
| Lips closed at the centre of p/b/m (gap below 0.1) | 96% of 49 | 100% |
| Lips closed on random speech frames (the baseline) | 61% | |
| Median lip gap on आ | 0.19–0.25 | 0.38 |
| Mouth opening follows loudness (correlation) | 0.28–0.46 | 0.79 (built from loudness, so not a fair score) |
| Timing | mouth opens 0–50 ms before the sound, as real mouths do | |

The same pipeline on NVIDIA's own English sample audio: largest opening 1.4–1.7
(mesh units), correlation with loudness 0.60. On a Hinglish line: 1.0 and
0.46. So the pipeline behaves as the model intends, and the model, trained
mostly on English, articulates Hindi somewhat less.

## Licence

- **Code:** the SDK is MIT.
- **Model:** NVIDIA Open Model License (version of 24 October 2025).
  Commercial use is allowed; NVIDIA claims no ownership of outputs, and an
  output is not a derivative model. Shipping only the animation data needs no
  notice. If we ever distribute the model itself: include the licence and a
  "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" notice
  file. Use must follow NVIDIA's Trustworthy AI terms; bypassing a safety
  guardrail or suing over the model ends the licence; we indemnify NVIDIA for
  claims from our use of the model or its outputs; export laws apply.
  Fine-tuning is allowed and we own the result.
- **For the lawyer (plan 0.4):** the indemnity, and NVIDIA's right to update
  the terms (we must then comply or stop using it).

## Not tested yet

- Audio2Face's own emotion input (10 emotions: amazement, anger, cheekiness,
  disgust, fear, grief, joy, out of breath, pain, sadness): all lines ran
  with neutral emotion. Mapping our 8 emotions to these is part of the
  integration.
- The other identities (Claire may suit a female voice better), its eye and
  tongue outputs, and the GPU.

## Next

1. You compare the previews (above).
2. If Audio2Face looks at least as good: integrate it (Track 2.2) as a choice
   of lip source next to the rules, with our emotions mapped to its emotion
   input, and judge it on the Unity character.
3. The decision between rules, Audio2Face, an Audio2Face fine-tuned on our
   recordings (Track 6.5) and our own face model (6.4) is made in the
   comparison against the teacher's iPhone face capture (Track 2.4).
