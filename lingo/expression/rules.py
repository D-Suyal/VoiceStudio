"""Eyes, brows and head by rule (plan Track 3.3), and each emotion's base face (3.1).

All motion is seeded, so the same line always animates the same way, and is
tuned in ``expressions.v1.json``:

* **Blinks** come at the emotion's rate with natural irregular gaps (never
  closer than ``MIN_BLINK_GAP_S``): about 70 ms to close, 110 ms to open.
  Sometimes a blink follows the last word, when none came just before.
* **Gaze** rests on the viewer and makes small jumps (40 ms saccades) every
  1–2.5 s while speaking, within the emotion's range; on a question it is on
  the viewer for the last word.
* **Head** sways a little all the time, nods on stressed words, and tilts for
  a question's last word; some emotions hold a tilt or a raised chin.
* **Brows** lift on stressed words, and more on a question's ending.

Angles are degrees: yaw positive towards the character's left, pitch positive
up, roll positive towards the character's left shoulder.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

FPS = 60
CONFIG = Path(__file__).with_name("expressions.v1.json")
MIN_BLINK_GAP_S = 1.2
BLINK_CLOSE_S, BLINK_HOLD_S, BLINK_OPEN_S = 0.07, 0.03, 0.11
SACCADE_S = 0.04
EYE_YAW_FULL, EYE_PITCH_FULL = 25.0, 20.0  # degrees at which an eyeLook blendshape is 1


@lru_cache(maxsize=1)
def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def strength(intensity: int) -> float:
    return config()["strength_scale"][str(intensity)]


def emotion_face(emotion: str, intensity: int, frames: int) -> dict[str, np.ndarray]:
    """The emotion's base blendshapes, eased in over the first 0.3 s."""
    base = config()["emotions"][emotion]["face"]
    ease = np.clip(np.arange(frames) / (0.3 * FPS), 0.0, 1.0)
    return {name: weight * strength(intensity) * ease for name, weight in base.items()}


def _bump(times: np.ndarray, centre: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((times - centre) / width) ** 2)


def blinks(frames: int, emotion: str, rng: np.random.Generator, last_word_end: float | None) -> np.ndarray:
    times = np.arange(frames) / FPS
    rate = config()["emotions"][emotion]["blinks_per_min"] / 60.0
    # The first blink falls where an ongoing rhythm would put it, not always early:
    # short lines would otherwise blink far more often than the rate says.
    starts, moment = [], rng.uniform(0.2, 1.0) * max(MIN_BLINK_GAP_S, rng.exponential(1 / rate))
    while moment < frames / FPS:
        starts.append(moment)
        moment += max(MIN_BLINK_GAP_S, rng.exponential(1 / rate))
    if last_word_end is not None and rng.random() < 0.4:  # a blink after the last word, unless one was just made
        candidate = last_word_end + 0.1
        if all(abs(candidate - s) >= 1.5 for s in starts) and candidate < frames / FPS:
            starts.append(candidate)
    closed = np.zeros(frames)
    for start in starts:
        t = times - start
        shape = np.where(t < 0, 0.0,
                 np.where(t < BLINK_CLOSE_S, t / BLINK_CLOSE_S,
                 np.where(t < BLINK_CLOSE_S + BLINK_HOLD_S, 1.0,
                 np.where(t < BLINK_CLOSE_S + BLINK_HOLD_S + BLINK_OPEN_S,
                          1.0 - (t - BLINK_CLOSE_S - BLINK_HOLD_S) / BLINK_OPEN_S, 0.0))))
        closed = np.maximum(closed, shape)
    return closed


def gaze(frames: int, emotion: str, rng: np.random.Generator, words, question: bool) -> tuple[np.ndarray, np.ndarray]:
    """Eye yaw and pitch (degrees) for both eyes."""
    times = np.arange(frames) / FPS
    span = config()["emotions"][emotion]["gaze_range_deg"]
    yaw, pitch = np.zeros(frames), np.zeros(frames)
    if not words:
        return yaw, pitch
    speech_start, speech_end = words[0].start, words[-1].end
    targets = [(0.0, 0.0, 0.0)]
    moment = speech_start + rng.uniform(0.4, 1.2)
    while moment < speech_end:
        targets.append((moment, rng.uniform(-span, span), rng.uniform(-span * 0.5, span * 0.5)))
        moment += rng.uniform(1.0, 2.5)
        if moment < speech_end and rng.random() < 0.5:  # back to the viewer between looks
            targets.append((moment, 0.0, 0.0))
            moment += rng.uniform(0.8, 1.8)
    if question:
        targets = [t for t in targets if t[0] < words[-1].start - 0.05] + [(words[-1].start - 0.05, 0.0, 0.0)]
    targets.append((speech_end + 0.3, 0.0, 0.0))
    targets.sort()
    previous = (0.0, 0.0)
    for index, (start, target_yaw, target_pitch) in enumerate(targets):
        end = targets[index + 1][0] if index + 1 < len(targets) else frames / FPS + 1
        inside = (times >= start) & (times < end)
        move = np.clip((times[inside] - start) / SACCADE_S, 0.0, 1.0)
        yaw[inside] = previous[0] + (target_yaw - previous[0]) * move
        pitch[inside] = previous[1] + (target_pitch - previous[1]) * move
        previous = (target_yaw, target_pitch)
    return yaw, pitch


def eye_blendshapes(yaw: np.ndarray, pitch: np.ndarray) -> dict[str, np.ndarray]:
    """ARKit eyeLook* weights matching the eye angles (left eye looks out when the gaze goes left)."""
    left, right = np.clip(yaw / EYE_YAW_FULL, 0, 1), np.clip(-yaw / EYE_YAW_FULL, 0, 1)
    up, down = np.clip(pitch / EYE_PITCH_FULL, 0, 1), np.clip(-pitch / EYE_PITCH_FULL, 0, 1)
    return {"eyeLookOutLeft": left, "eyeLookInRight": left, "eyeLookInLeft": right, "eyeLookOutRight": right,
            "eyeLookUpLeft": up, "eyeLookUpRight": up, "eyeLookDownLeft": down, "eyeLookDownRight": down}


def head(frames: int, emotion: str, intensity: int, rng: np.random.Generator, words, stressed: list[int],
         question: bool) -> dict[str, np.ndarray]:
    times = np.arange(frames) / FPS
    settings, sway = config()["emotions"][emotion]["head"], config()["idle_sway_deg"]
    motion = settings.get("motion", 1.0)
    out = {}
    for axis, frequency in (("yaw", 0.17), ("pitch", 0.23), ("roll", 0.29)):
        phase = rng.uniform(0, 2 * np.pi)
        out[axis] = sway[axis] * motion * (np.sin(2 * np.pi * frequency * times + phase)
                                           + 0.5 * np.sin(2 * np.pi * frequency * 2.3 * times + phase * 1.7))
    ease = np.clip(times / 0.4, 0, 1)
    out["pitch"] += settings.get("pitch", 0) * strength(intensity) * ease
    out["roll"] += settings.get("roll", 0) * strength(intensity) * ease
    nod = config()["nod_deg"] * motion * (0.6 + 0.4 * strength(intensity))
    for index in stressed:
        out["pitch"] -= nod * _bump(times, words[index].start + 0.08, 0.09)
    if question and words:
        tilt = config()["question_tilt_deg"]
        out["roll"] += tilt * _bump(times, words[-1].end, 0.35)
        out["pitch"] += 2.0 * _bump(times, words[-1].end, 0.3)
    return out


def brows(frames: int, words, stressed: list[int], question: bool, intensity: int) -> dict[str, np.ndarray]:
    times = np.arange(frames) / FPS
    out: dict[str, np.ndarray] = {}
    scale = 0.6 + 0.4 * strength(intensity)
    for index in stressed:
        bump = _bump(times, words[index].start + 0.05, 0.12)
        for name, weight in config()["stress_brows"].items():
            out[name] = out.get(name, np.zeros(frames)) + weight * scale * bump
    if question and words:
        bump = _bump(times, (words[-1].start + words[-1].end) / 2, 0.3)
        for name, weight in config()["question_brows"].items():
            out[name] = out.get(name, np.zeros(frames)) + weight * bump
    return out
