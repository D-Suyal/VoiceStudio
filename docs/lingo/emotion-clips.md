# Emotion clips: recording and using them

VoxCPM2 and Chatterbox copy the delivery of their voice sample much more
strongly than they follow a written emotion. A voice therefore gets one short
clip per emotion, and the Lingo script runner gives each line the clip
recorded in that line's emotion:

| Engine | Clip for the line's emotion exists | No clip for that emotion |
|---|---|---|
| VoxCPM2 | Uses the clip and its transcript, with no written direction, so the model continues the clip and copies its delivery | The voice profile plus a written direction ("excited, energetic") |
| Chatterbox (Hindi) | Uses the clip as the reference, plus its exaggeration value | The voice profile plus its exaggeration value |
| IndicF5, MOSS-TTS v1.5 | The clip | The neutral clip |

`meta.json` records which clip a line used, in `emotion_reference`.

**Passages are different.** When a script's lines are joined into one passage
(they set `pause_after_ms`, as [director](director.md) scripts do), VoxCPM2 and
Chatterbox speak every line from the **neutral** clip (the profile when there
is none), with the emotion as a written direction or exaggeration, and
`meta.json` records it in `voice_anchor`. A clip per emotion changed the voice
at every pause, because the clips were recorded separately. IndicF5 and MOSS
keep a clip per emotion, which is their only emotion control. So for
passages, the neutral clip matters most: record it in the same session, room
and mic distance as the voice's training lines.

This works in the Lingo script runner. The app's normal Clone screen doesn't
use emotion clips; the Lingo Studio screen (Track 7) will.

## 1. Record

- **Speaker:** the same consented person as the voice profile. A clip also
  carries the voice, so a different speaker changes the voice.
- **Length:** 8–10 seconds each. Chatterbox uses only the first 10 seconds.
  Accepted: 3–30 seconds, up to 25 MB.
- **Delivery:** act the emotion clearly, the way you want the lessons to sound.
  The model copies what it hears, including flatness.
- **Room and microphone:** quiet room, no music or echo, no clipping. Leave
  about half a second of silence at the start and end.
- **Format:** WAV, mono, 44.1 or 48 kHz.
- **Text:** read the transcript in `manual-tests/emotion-clips/<emotion>.txt`.
  If the spoken words differ, edit that file to match exactly what was said;
  VoxCPM2 needs an exact transcript.
- **Where to keep them:** outside this repository (for example
  `D:\Lingo\recordings\<voice>\`), named `<emotion>.wav`. Voice recordings are
  never committed.

| Emotion | Transcript |
|---|---|
| neutral | आज हम एक नया topic शुरू करेंगे। इसमें हम देखेंगे कि variables क्या होते हैं और इन्हें code में कैसे use करते हैं। |
| explaining | देखो, variable एक box की तरह होता है। इस box में हम कोई भी value रख सकते हैं, और बाद में उसे नाम से वापस निकाल सकते हैं। |
| encouraging | चलो, एक बार और try करते हैं। मुझे पता है तुम ये कर सकते हो, बस आराम से एक-एक step सोचो। |
| excited | वाह! देखो, हमारा program चल गया! Screen पर output आ गया, ये तो कमाल हो गया! |
| serious | ध्यान से सुनो, ये बहुत ज़रूरी है। अगर यहाँ एक भी गलती हुई, तो पूरा program काम नहीं करेगा। |
| questioning | अच्छा, तो बताओ, अगर हम इस number को दो से divide करें, तो answer क्या आएगा? ज़रा सोचो। |
| praising | शाबाश! बिल्कुल सही जवाब। तुमने बहुत अच्छे से सोचा, मुझे तुम पर बहुत गर्व है। |
| empathetic | कोई बात नहीं, गलती सबसे होती है। Coding में सब पहले अटकते हैं, धीरे-धीरे सब समझ आ जाएगा। |

These recordings also become training data for fine-tuning (Track 6.1), so
record them with the same care.

**With a recording kit**, the teacher records the clips on the kit's progress
page (**Record emotion clips**), which checks each take (3–30 s, aiming for
8–10 s) and saves `emotion\<emotion>.wav` in the kit; the sentences are in
the kit's `emotion-clips.json` ([recording-kit/emotion-clips.json](recording-kit/emotion-clips.json)).
For the upload below, set `$Clips` to the kit's `emotion` folder.

## 2. Upload

Start the backend as in the [testing guide](testing-guide.md) setup, then, in
terminal 2 (in `manual-tests`):

```powershell
$V = "2ecdb918"                        # the voice profile id (hindi-female)
$Clips = "D:\Lingo\recordings\hindi-female"
foreach ($e in "neutral","explaining","encouraging","excited","serious","questioning","praising","empathetic") {
  if (Test-Path "$Clips\$e.wav") {
    curl.exe -s -X PUT "$B/lingo/voices/$V/emotion-refs/$e" -F "audio=@$Clips\$e.wav" -F "transcript=<emotion-clips\$e.txt"
    ""
  }
}
curl.exe -s "$B/lingo/voices/$V/emotion-refs"
```

Each upload replies with the stored clip and its length. A clip outside 3–30
seconds is refused with the reason. You can upload a few emotions first; lines
in the others keep the written direction.

## 3. Hear the difference

`manual-tests/script-python-intro.json` is the "Python coding journey"
paragraph split into 8 lines, each with its own emotion, on the hindi-female
voice. Run it once before uploading clips and once after, and compare:

```powershell
$t = curl.exe -s -X POST "$B/lingo/tts/scripts/run" -H "Content-Type: application/json" --data-binary "@script-python-intro.json" | ConvertFrom-Json
curl.exe -sN "$B/lingo/tasks/stream/$($t.task_id)"
explorer "$env:APPDATA\OmniVoice\lingo\outputs\scr_9010"
```

To try Chatterbox on the same lines, change `"engine": "voxcpm2"` to
`"engine": "chatterbox-hi"` in the file.

Each run overwrites the previous takes, so copy the `scr_9010` folder elsewhere
before the second run if you want to compare them side by side.
