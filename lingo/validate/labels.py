"""Label quality (plan Track 5.4): are the emotion labels reviewed and consistent?

Every emotion label must be reviewed (``review``: confirmed or changed) before a
take is approved; ``quality.check_labels`` enforces that per take.

Consistency is measured on double labelling. A second person re-labels about
10 % of the takes without seeing the first labels, into
``derived/emotion.relabel.json`` (same format as ``emotion.json``). Agreement
between the two is Cohen's kappa over the sentences both labelled. Below
``KAPPA_TARGET`` the labellers need a retraining note: the labels disagree too
often for a model to learn them reliably.
"""

from __future__ import annotations

import json
from collections import Counter

from lingo.validate.layout import DataRoot

KAPPA_TARGET = 0.7
DOUBLE_SHARE = 0.10


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Agreement beyond chance between two labellers; None without data."""
    if not pairs:
        return None
    total = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / total
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[label] * second[label] for label in first) / (total * total)
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return round((observed - expected) / (1 - expected), 3)


def _labels(path) -> dict[str, tuple[str, int]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {s["sentence"]: (s["emotion"], s["intensity"]) for s in doc["segments"]}


def agreement(data: DataRoot) -> dict:
    """Kappa over double-labelled takes, the share double-labelled, and disagreements."""
    labelled = [t for t in data.takes if t.doc is not None and t.has("emotion")]
    double = [t for t in labelled if t.has("emotion_relabel")]
    emotion_pairs, intensity_pairs, disagreements = [], [], []
    for take in double:
        try:
            first, second = _labels(take.path("emotion")), _labels(take.path("emotion_relabel"))
        except (OSError, ValueError, KeyError):
            continue  # the cross-checks report broken files
        for sentence in sorted(set(first) & set(second)):
            (e1, i1), (e2, i2) = first[sentence], second[sentence]
            emotion_pairs.append((e1, e2))
            intensity_pairs.append((str(i1), str(i2)))
            if e1 != e2:
                disagreements.append({"take": take.id, "sentence": sentence, "first": e1, "second": e2})
    kappa = cohen_kappa(emotion_pairs)
    share = len(double) / len(labelled) if labelled else 0.0
    return {
        "takes_labelled": len(labelled), "takes_double_labelled": len(double),
        "double_labelled_pct": round(100 * share, 1), "target_pct": 100 * DOUBLE_SHARE,
        "sentences_compared": len(emotion_pairs),
        "emotion_kappa": kappa, "intensity_kappa": cohen_kappa(intensity_pairs), "kappa_target": KAPPA_TARGET,
        "meets_target": kappa is not None and kappa >= KAPPA_TARGET,
        "disagreements": disagreements,
    }


def check(data: DataRoot) -> dict:
    result = agreement(data)
    root = data.root
    if result["takes_labelled"] and result["double_labelled_pct"] < result["target_pct"]:
        data.report.warning("labels.double_share", root,
                            f"{result['double_labelled_pct']}% of labelled takes are double-labelled; "
                            f"the target is {result['target_pct']:.0f}% (derived/emotion.relabel.json).")
    if result["emotion_kappa"] is not None and not result["meets_target"]:
        data.report.warning("labels.kappa", root,
                            f"Emotion labellers agree with kappa {result['emotion_kappa']} (target {KAPPA_TARGET}): "
                            "review the disagreements with both labellers and write a retraining note.")
    return result
