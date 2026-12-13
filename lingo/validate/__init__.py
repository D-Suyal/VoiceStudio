"""Data validation (plan Track 5): is the recorded data correct, complete and allowed?

Validation never changes the data; it reads a data folder laid out as in
docs/lingo/data-spec.md §4 and reports problems. Each problem has a stable
``code`` (tests and tools match on it), a severity, the file it is about and a
message a person can act on.

* ``files``: every JSON file parses and matches its schema (§6).
* ``crosscheck``: files agree with each other: IDs and files exist, labels are
  in their taxonomy, times fit the audio, frame counts match the duration,
  every script line is covered, segments don't overlap.
* ``consent``: the speaker's consent covers what the take holds.
* ``quality``: measured signal quality, written to each take's ``qc.json``.
* ``labels``: emotion labels reviewed, and agreement between two labellers.
* ``coverage``: minutes per emotion, gesture and speaker against the targets.
* ``approval`` and ``manifests``: only approved takes reach frozen manifests.
* ``withdrawal``: removing a speaker who withdraws consent.
* ``sample``: a tiny synthetic dataset, good or deliberately broken, for tests.

Run ``python -m lingo.validate --help`` for the command line.
"""
