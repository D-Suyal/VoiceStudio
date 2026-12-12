"""Turning take scores into decisions.

* ``summary``: one set of numbers for a model on the evaluation lines.
* ``compare``: does a candidate keep up with the model it would replace? A
  trained voice is only offered if it is no worse on any measure (within the
  stated tolerances) than what the voice already had.
* ``rank``: one number to choose between candidates that pass.
* ``advantages``: GRPO's per-take advantages. Each measure is normalised
  within its group of takes for the same line, then the measures are added
  with fixed weights (the fusion FlowTTS-GRPO uses, arXiv 2606.23190).
"""

from __future__ import annotations

from statistics import mean, pstdev

#: How much worse than the model it replaces a candidate may be, per measure.
TOLERANCE = {"cer": 0.02, "fail_rate": 0.04, "sim": 0.01, "ovrl": 0.15, "prosody": 0.05}
#: Weights of the GRPO reward measures (see docs/lingo/voice-training.md).
REWARD_WEIGHTS = {"words": 1.0, "sane": 1.0, "prosody": 1.0, "voice": 0.5, "sound": 0.3}


def summary(items: list[dict]) -> dict:
    """Means over scored takes; failures count as their own rate."""
    if not items:
        return {"n": 0}
    def avg(key, inner=None):
        values = [(it.get(key) or {}).get(inner) if inner else it.get(key) for it in items]
        values = [v for v in values if v is not None]
        return round(mean(values), 4) if values else None

    per_emotion: dict[str, list[dict]] = {}
    for item in items:
        per_emotion.setdefault(item.get("emotion") or "", []).append(item)
    return {
        "n": len(items),
        "cer": avg("cer"),
        "fail_rate": round(sum(1 for it in items if not it.get("sane")) / len(items), 4),
        "sim": avg("sim"),
        "ovrl": avg("dnsmos", "ovrl"),
        "prosody": avg("prosody_match"),
        "per_emotion": {
            emotion: {"cer": round(mean(it.get("cer", 1.0) for it in group), 4),
                      "prosody": (round(mean(v), 4) if (v := [it["prosody_match"] for it in group
                                                               if it.get("prosody_match") is not None]) else None)}
            for emotion, group in sorted(per_emotion.items()) if emotion
        },
    }


def compare(candidate: dict, baseline: dict) -> dict:
    """``{"passed", "reasons"}``: every measure within tolerance of the baseline."""
    reasons = []
    lower_better = ("cer", "fail_rate")
    for key, allowed in TOLERANCE.items():
        new, old = candidate.get(key), baseline.get(key)
        if new is None or old is None:
            continue
        worse = (new - old) if key in lower_better else (old - new)
        if worse > allowed:
            reasons.append(f"{key} {new:.3f} vs {old:.3f} (allowed {allowed:+.2f})")
    return {"passed": not reasons, "reasons": reasons}


def rank(s: dict) -> float:
    """Higher is better: words first, then failures, voice, emotion, sound."""
    def value(key, default):
        v = s.get(key)
        return default if v is None else v

    return round(
        -3.0 * value("cer", 1.0) - 2.0 * value("fail_rate", 1.0) + 1.0 * value("sim", 0.0)
        + 1.0 * value("prosody", 0.0) + 0.25 * (value("ovrl", 1.0) - 1.0) / 4.0, 5)


def reward_parts(item: dict) -> dict:
    """The measures GRPO rewards, each higher-is-better."""
    return {
        "words": 1.0 - min(1.0, item.get("cer", 1.0)),
        "sane": 1.0 if item.get("sane") else 0.0,
        "prosody": item.get("prosody_match", 0.0) or 0.0,
        "voice": item.get("sim", 0.0) or 0.0,
        "sound": ((item.get("dnsmos") or {}).get("ovrl", 1.0) - 1.0) / 4.0,
    }


def advantages(group: list[dict], weights: dict | None = None) -> list[float]:
    """Group-normalised, weighted advantages for takes of the same line."""
    weights = weights or REWARD_WEIGHTS
    parts = [reward_parts(item) for item in group]
    totals = [0.0] * len(group)
    for name, weight in weights.items():
        values = [p[name] for p in parts]
        spread = pstdev(values) if len(values) > 1 else 0.0
        if spread < 1e-6:
            continue
        centre = mean(values)
        for i, v in enumerate(values):
            totals[i] += weight * (v - centre) / spread
    return [round(t, 5) for t in totals]


def best_take(items: list[dict]) -> int:
    """Index of the best of several takes of one line (best-of-N)."""
    def key(i):
        it = items[i]
        parts = reward_parts(it)
        return (it.get("sane", False), -round(it.get("cer", 1.0), 3),
                sum(REWARD_WEIGHTS[k] * parts[k] for k in ("prosody", "voice", "sound")))
    return max(range(len(items)), key=key)

