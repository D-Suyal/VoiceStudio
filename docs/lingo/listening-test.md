# Listening test: what you need to prepare

The listening test decides which speech engine Lingo uses for each emotion. All
engines speak the same Hinglish lessons in the same teacher's voice. Then real
listeners rate the results without knowing which engine made which take.

The table shows who does what. Sections 1–4 describe each item.

| # | What | Who | Time | Needed before |
|---|---|---|---|---|
| 1 | Signed consent from the teacher | You and the teacher | Depends on the lawyer | Anything is recorded |
| 2 | 8 short emotion clips in the teacher's voice | Teacher | About 30 minutes | Generating the takes |
| 3 | Check the 48 test lines and the English words in them | One native Hindi speaker | About 2 hours | Generating the takes |
| 4 | Rate the takes | 5 listeners | About 1 hour each | The report |

The development team handles everything else: the test lines, generating and
scoring the takes, the rating pack, and the report. That work is listed in
"What the development team does" below.

---

## 1. Teacher and consent

**Pick one teacher** whose voice the app will use: an adult who speaks
Hinglish naturally, the way they would in a real class.

**Get written consent before recording.** The consent must cover all of these:

- recording their voice;
- creating a synthetic copy of their voice ("voice cloning") and generating
  new speech with it;
- playing that speech to the test listeners;
- training models on their recordings;
- commercial use of the generated audio in our app;
- how they can withdraw consent, and what happens to their data if they do.

A lawyer should check the wording (plan item 0.4). The same form covers the
later full recordings, so it only has to be done once.

Keep the signed form in a restricted folder outside the code repository.
Record only its date and file name in the speaker record.

**Start sooner, optionally.** While the consent form is being checked, you can
run a practice round with **your own voice**, since you can consent for
yourself. It tests the whole process, but the real decision still needs the
real teacher's voice.

## 2. Emotion clips (teacher)

The teacher records **8 clips, one per emotion**. Each clip is 8–10 seconds of
the teacher reading a fixed sentence in that emotion. These clips tell the
engines how each emotion should sound, so **the engines copy their delivery,
including any flatness**.

The 8 sentences and full recording instructions are in
[emotion-clips.md](emotion-clips.md). In short:

- **Room:** quiet and small, with soft furnishings. No fan, AC, traffic, music
  or echo.
- **Microphone:** a USB microphone if you have one. Otherwise use a phone held
  about 20 cm from the mouth, slightly to the side.
- **Delivery:** clear and natural, like a good class. Each emotion should be
  easy to tell apart from the others, without overacting.
- **Retakes:** record each sentence 2–3 times and keep the best.
- **Files:** WAV preferred, named after the emotion, for example `excited.wav`.
  If the phone saves M4A, send those and the development team converts them.
- **Exact words:** if the teacher changes a word, write down exactly what
  they said. Two engines need the clip's exact transcript.

The **neutral** clip also becomes the teacher's main voice sample. No separate
recording is needed.

Send the files through a private company channel, not a public link. They
contain the teacher's voice.

## 3. Language review (one native Hindi speaker)

This needs someone who speaks Hindi natively and uses English technical words
every day, ideally a teacher. They review two spreadsheets, provided as files
that open in Excel or LibreOffice:

**a. The 48 test lines** (about 1 hour). For each line, confirm:

- a teacher would really say it this way;
- the Hindi is spelled correctly;
- the emotion label fits the sentence.

Mark each line OK, or write a better version.

**b. Hindi spellings of English words** (about 1 hour for the 110 words in the
test lines). The engines read Devanagari best, so English words are respelled the
way an Indian teacher says them, for example "answer" becomes आंसर and "pizza"
becomes पिज़्ज़ा. Mark each spelling OK, or write the spelling that matches how
the word is actually said. Only the words used in the test lines must be done
before the test.

The full list has 564 words. The rest can be reviewed later, and must be done
before lessons ship. See [hinglish-words.md](hinglish-words.md).

The two files are `lines.csv` and `words.csv`. The reviewer fills in the empty
columns (write **OK**, or the better version) and sends both files back. The
first version is ready in `D:\Lingo\review\listening-test-v1\`.

This reviewer can also be one of the listeners, but not the teacher.

## 4. Listeners

**Who:**

- **5 people** (at least 4).
- Native Hindi speakers, comfortable with English technical words.
- Adults only, which keeps consent simple.
- **Not** the teacher, and **not** anyone who made or chose the takes.
- A mix of men and women and of ages if possible.
- At least 2 who teach, or who would listen to such lessons.

**What they need:**

- a laptop or desktop with a web browser; no installation and no internet
  needed;
- wired headphones or good earphones (not laptop speakers);
- a quiet room;
- about 1 hour, best split into two 30-minute sittings. Progress is saved
  between sittings.

**How it works:**

1. The development team gives you the **listening pack**: a folder called
   `listening-pack` (about 70 MB). Zip it and share it with each listener
   through a private company channel.
2. Give each listener a **different listener number**: 1, 2, 3, 4, 5. Write
   down who has which number; the results file holds only the number.
3. The listener unzips the folder and opens `index.html` in Chrome, Edge or
   Firefox. They type their number and click **Start or continue**.
4. For each of the 48 lines they see the sentence and can play the teacher's
   real clip. Then 3 recordings, A, B and C, each from a different engine in
   a random order. The questions for a recording open once it has played to
   the end:
   - **How natural does it sound?** 1 (robotic) to 5 (a real person).
   - **How much does it sound like the teacher?** 1 (not at all) to 5
     (exactly).
   - **Which feeling do you hear?** One of the 8 feelings, or "Can't tell".
5. Answers are saved in the browser as they go. Closing it is fine: opening
   `index.html` again on the same computer and typing the same number
   continues where they stopped.
6. At the end they click **Save results**, which saves
   `lingo-ratings-listener-<number>.json`. They send that file back to you,
   and you pass it to the development team.

Each listener hears the lines and the recordings in their own order, so no
engine benefits from always being first. Nothing in the pack says which engine
made which recording.

**Privacy:** the pack contains the teacher's synthetic voice. Share it only
with the listeners, and ask them to delete it when they are done. The results
file contains only a listener number and the ratings, no names.

---

## What the development team does

1. Writes the 48 test lines: 6 per emotion. They cover coding lessons, numbers,
   money, dates and times, questions, and short and long sentences.
2. Generates every line with each engine in the teacher's voice, using the
   same settings, so the comparison is fair.
3. Scores each take automatically:
   - wrong or missing words (Whisper);
   - how close it sounds to the teacher (a voice-similarity score);
   - loudness, distortion and clipping;
   - generation speed.
4. Builds the listening pack, and imports the results files.
5. Writes the report: the best engine overall and for each emotion. The winner
   for each emotion becomes Lingo's default for that emotion.

**Engines in the test:** VoxCPM2, IndicF5 and Chatterbox Hindi.

MOSS-TTS v1.5 needs more graphics memory than this PC's graphics card has. Its
model alone is about 16 GB, and the card has 16 GB in total. It is left out
unless a computer with a 24 GB or larger graphics card is available. Say if one
is.

## Pass marks

From the [requirements](requirements.md):

| Check | Pass mark |
|---|---|
| Naturalness (QR-1) | Listener average of 4 or more out of 5 |
| Voice match (QR-2) | Listener average of 4 or more out of 5, and a voice-similarity score no worse than the other engines |
| Correct words (QR-3) | No dropped, repeated or invented words |
| Emotion (QR-4) | Listeners name the intended emotion more often than any other |
| Studio audio (QR-5) | 48 kHz, −16 LUFS, no louder than −1 dBTP, no clipping |

If no engine passes for an emotion, the report says so and names the closest
one. The fix is usually a better emotion clip or voice training
([voice-training.md](voice-training.md)), not a different engine.

## Order of work

1. You get the consent form checked, and find the reviewer and the listeners.
2. The development team writes the test lines and the spreadsheets. The
   reviewer checks them.
3. The teacher signs the consent form and records the 8 clips.
4. The development team generates and scores the takes, then sends you the
   listening packs.
5. The listeners rate the takes and send back their results files.
6. The development team writes the report, and the defaults are set.
