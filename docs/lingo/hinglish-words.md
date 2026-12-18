# English words in Hinglish scripts (IndicF5)

IndicF5 reads only Indian scripts. Given "fractions" in Latin letters, it said
"फर्चांच"; given फ्रैक्शन्स, it said the word correctly. So before Lingo sends
a line to IndicF5, every English word in Latin script is replaced by its
Devanagari spelling. Other engines (VoxCPM2, Chatterbox) get the line as
written.

Code: `lingo/tts/hinglish.py`. Engines that get Devanagari are listed in
`hinglish.ENGINES`.

## Where a spelling comes from

The first match wins:

| Order | Source | Reviewed? |
|---|---|---|
| 1 | **custom**: a spelling corrected or confirmed in the app (stored in `lingo.db`) | As saved; a correction counts as reviewed |
| 2 | **list**: the bundled word list `lingo/tts/hinglish_words.v1.json` (574 words from the recording kit, the evaluation set, the listening-test lines, the coverage-script templates and the manual tests; "command" added 2026-12-18 as कमांड, after the rules' कॉमैन्ड was heard as "comment") | Only the words in its `reviewed` list |
| 3 | **letters**: abbreviations and single letters, read letter by letter (OTP → ओटीपी, x → एक्स). A capital "A" followed by an English word is the article instead ("A function is …"), while "option A" stays a letter | Yes |
| 4 | **rules**: English spelling rules, for any other word | No. Only an approximation |

Every line's `meta.json` lists the words that were replaced (`english_words`)
and the ones nobody has reviewed yet (`unreviewed_words`).

## Checking a script before generating

```powershell
curl.exe -s -X POST "$B/lingo/tts/scripts/validate" -H "Content-Type: application/json" --data-binary "@script-for-indicf5.json"
```

When the body includes `"engine": "indicf5"`, the answer lists every word
without a reviewed spelling: `unreviewed_words`, with the line, the spelling
that would be used and its source.

## Reviewing and correcting spellings

A native speaker reads the list once and confirms or corrects each word. The
easiest way is a spreadsheet, opened in Excel or LibreOffice:

```powershell
uv run --no-sync python -m lingo.eval.review_sheets export D:\Lingo\review\words-all --all-words
```

`words.csv` has one row per word with its current spelling. The reviewer writes
**OK** next to a correct spelling, or the right spelling in "Correct spelling".
Store the returned file as reviewed custom spellings with:

```powershell
uv run --no-sync python -m lingo.eval.review_sheets import-words D:\Lingo\review\words-all\words.csv
```

Rows left blank are not changed. A bad row (for example a spelling with English
letters) is reported with its row number, and the other rows are still saved.

The same can be done one word at a time through the API:

| Task | Request |
|---|---|
| See every word, its spelling and whether it is reviewed | `GET /lingo/hinglish-words` |
| Confirm a spelling, or correct it | `PUT /lingo/hinglish-words/{word}` with `{"spelling": "आंसर"}` |
| Undo a correction (back to the list or the rules) | `DELETE /lingo/hinglish-words/{word}` |

A word is English letters, optionally with an apostrophe (`let's`). A
spelling is Devanagari only, with no spaces.

The bundled list is also in the repository. Reviewed corrections can be
copied into it, and the word added to `reviewed`, so every installation gets
them.

**Spelling guidance:** write the word the way an Indian teacher says it in
class, not the American pronunciation. For example:

- answer → आंसर
- class → क्लास
- data → डेटा
- zero → ज़ीरो

Use nukta letters (ज़, फ़) where the sound needs them.
