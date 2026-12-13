# Data validation: is the recorded data correct, complete and allowed?

Validation checks a data folder laid out as in [data-spec.md](data-spec.md) §4
(speakers, sessions, takes, scripts, gesture library, manifests). It never
changes the data: it reports problems. Separate commands approve takes, build
the frozen training lists (manifests), and handle a teacher withdrawing
consent.

Everything runs from the repository folder, in PowerShell:

```powershell
uv run --no-sync python -m lingo.validate <command> <data folder> ...
```

The same is available to the app through `POST /lingo/data/...` (below).

## Try it on the sample

A tiny synthetic data folder (one take, every file type, no real person) can
be generated, and also broken on purpose:

```powershell
uv run --no-sync python -m lingo.validate sample D:\Lingo\sample-data
uv run --no-sync python -m lingo.validate check D:\Lingo\sample-data --measure
uv run --no-sync python -m lingo.validate sample D:\Lingo\sample-broken --break consent_scope
uv run --no-sync python -m lingo.validate check D:\Lingo\sample-broken
```

The first check reports no problems; the second reports
`consent.scope`. The 28 breakages are listed in `lingo/validate/sample.py`
(`BREAKAGES`), each with the problem it must cause; the tests build all of
them.

## Commands

| Command | What it does |
|---|---|
| `check <root> [--measure] [--raw]` | Every check below. `--measure` also measures signal quality; `--raw` also re-hashes every raw recording (slow: about 50 GB per recorded hour). Exit code 1 when there are errors |
| `qc <root> [--take tk_0001]` | Measures signal quality and writes each take's `derived/qc.json` |
| `coverage <root> [--phase pilot\|full]` | Minutes per emotion and speaker, gesture counts, and what is still missing |
| `approve <root> <take> --reviewer NAME [--notes TEXT]` | Approves a take when nothing blocks it |
| `reject <root> <take> --reviewer NAME --notes TEXT` | Rejects a take, with the reason |
| `manifest <root> [--hold-out scr_0007 ...]` | Builds the next frozen manifest from approved takes |
| `verify <root> <version>` | Recomputes a manifest's hashes: is it still exactly what it was? |
| `withdraw <root> <speaker> [--confirm]` | Removes a speaker's recordings; without `--confirm` it only shows what would go |
| `sample <folder> [--break NAME]` | Writes the synthetic sample folder |

Each problem is printed as `ERROR` or `WARNING`, the file it is about, what is
wrong and a code in brackets, for example:

```
ERROR   sessions/ses_20261215_spk001/takes/tk_0001/derived/emotion.json: l01: 'angry' is not in emotions.v1. [emotion.unknown]
```

Errors block approval; warnings don't.

## What is checked

| Area | Checks | Example codes |
|---|---|---|
| **Files** | Every JSON file parses and matches its schema; folder names match the IDs inside; IDs are never reused | `file.not_json`, `file.schema`, `take.duplicate_id` |
| **Between files** | The take's session, speaker and script exist and agree; its lines are in the script; raw files exist and still match their import checksums; every device has a sync offset | `take.script_missing`, `take.line_unknown`, `raw.changed`, `sync.offset_missing` |
| **Times and frames** | Every segment starts before it ends and inside the audio; same-kind segments don't overlap (gestures: not on the same hand); face frames = duration × 60 and body frames = duration × 30 (±1); face channels are the 59 of `arkit52.v1`; body joints are the 44 of `skeleton.v1` | `emotion.time_outside`, `transcript.sentence.overlap`, `gestures.overlap`, `face.frame_count`, `body.skeleton` |
| **Labels** | Emotions are in the named taxonomy; gesture types and their fields (pointing target, count, emblem) are valid; every line has a transcript, an emotion label and its sentence audio once the take is labelled | `emotion.unknown`, `gestures.field_missing`, `emotion.line_missing`, `transcript.segment_missing` |
| **Consent** | The speaker's consent covers voice, training and commercial use, plus face and body motion when the take has them; it was signed on or before the recording date; it isn't withdrawn; the signed release exists | `consent.scope`, `consent.after_recording`, `consent.withdrawn_take`, `consent.release_missing` |
| **Signal quality** (`--measure`, `qc`) | Audio: clipping, noise floor, sample rate. Sync error ≤ 16 ms. Face: dropped, frozen and out-of-range frames. Body: low-confidence frames, hidden hands, arm lengths that change, jitter. Transcript: lines covered, plausible word timings. Labels reviewed | `qc.audio`, `qc.sync`, `qc.face`, `qc.body`, `qc.transcript`, `qc.labels` |
| **Gesture library** | Every clip's file, source take, type and speaker exist | `library.take_missing` |

The quality limits are in `lingo/validate/quality.py`; those not set by the
data spec are first values, to be confirmed on the pilot recording.

## Approving takes

A take moves `recorded` → `processed` → `labelled` → `approved` (or
`rejected`). Only labelled takes can be approved. `approve`:

1. runs every check on the folder, and re-hashes this take's raw recordings;
2. measures its signal quality and writes `qc.json`;
3. refuses, listing every blocking problem, if anything about this take, its
   speaker, session or script is an error;
4. otherwise writes `review.json` (reviewer, date, decision, notes) and sets the
   status to `approved`.

An approved take that later stops passing (consent withdrawn, a file edited)
shows up as an error in `check`, and stops new manifests from being built.

## Labeller agreement

Every emotion label must be reviewed (`review`: confirmed or changed). On about
10% of takes a second person labels the emotions again into
`derived/emotion.relabel.json`, without seeing the first labels. `check`
reports Cohen's kappa between the two and lists the disagreements; below 0.7,
or with fewer than 10% of takes double-labelled, it warns. Review the
disagreements with both labellers and write a retraining note.

## Coverage

`coverage` counts approved takes against the targets in
`lingo/validate/coverage_targets.v1.json`:

| Phase | Minutes per teacher | Minutes per emotion | Segments per gesture type |
|---|---|---|---|
| pilot | 30 | 2 | 3 |
| full | 120 | 10 | 30 |

The totals come from the data spec (§3); the per-emotion and per-gesture
numbers are proposals, to be revisited after the pilot. The report ends with a
list of what is still missing.

## Manifests

`manifest` writes `manifests/v001/`, then `v002/` and so on, from approved
takes only: `tts.jsonl`, `face.jsonl`, `gesture.jsonl`, `emotion_text.jsonl`,
`splits.json` and `manifest.json` (data-spec §7). Train/val/test is split by
take, 80/10/10, the same way every time; `--hold-out` puts whole scripts in the
test split. A version is never rewritten: its files are read-only, and
`manifest.json` holds every file's SHA-256 and one content hash. A trained
model's card records the version and content hash; `verify` tells whether a
version still matches it exactly.

## Withdrawal

```powershell
uv run --no-sync python -m lingo.validate withdraw D:\Lingo\data spk_001
uv run --no-sync python -m lingo.validate withdraw D:\Lingo\data spk_001 --confirm
```

The first shows what would be removed: sessions, takes, size, gesture clips,
manifests and models to retrain. The second deletes the speaker's sessions and
gesture clips, marks their manifests unusable (`WITHDRAWN.json`), marks the
speaker `withdrawn`, and records it in `withdrawals.json` (no personal
details). `speaker.json` and the signed release stay as proof of what was
agreed and when it ended; whether they must be deleted too is open for the
lawyer (data-spec §11).

## From the app

All under `/lingo/data`, admin-only like every Lingo route; each request names
the data folder as `root` (an absolute path on this computer):

| Route | Body |
|---|---|
| `POST /lingo/data/check` | `root`, `measure`, `verify_raw` |
| `POST /lingo/data/qc` | `root`, optional `take` |
| `POST /lingo/data/coverage` | `root`, `phase` |
| `POST /lingo/data/takes/{take}/approve` | `root`, `reviewer`, `notes`; 409 lists the blocking problems |
| `POST /lingo/data/takes/{take}/reject` | `root`, `reviewer`, `notes` (required) |
| `POST /lingo/data/manifests` | `root`, `held_out_scripts` |
| `POST /lingo/data/manifests/{version}/verify` | `root` |
| `POST /lingo/data/withdraw` | `root`, `speaker`, `confirm` |

The Validate screen (plan Track 7) will be built on these.
