"""Device sync (plan Track 4.2): line every device up with the microphone.

The teacher claps once after every device is recording (data-spec §8). For each
device with audio (iPhone video, cameras):

1. **Clap:** the strongest sharp, high-frequency burst in the first
   ``CLAP_SEARCH_S`` seconds, in the microphone and in the device.
2. **Fine:** the waveforms around the clap are cross-correlated (high-passed,
   so speech rumble doesn't blur the peak) to a fraction of a sample.
3. **Confirm:** the speech just after the clap must line up at the same
   offset. Claps all look alike, so a clap alone can match another take's
   recording a little; the speech can't.
4. **Check:** a second cross-correlation on speech near the end of the take
   measures how far the device's clock drifted; that difference is the take's
   sync error (``max_error_ms``, limit 16 ms in qc).

``offset_s`` is the device's time of an event minus the microphone's time of
the same event: ``device_time = audio_time + offset_s``.

The face CSV has no audio. Live Link Face writes its timecode into the CSV rows
and the video it records at the same time, so the CSV's offset is the video's
offset minus how much later (by timecode) the CSV started than the video. Without a timecode in the
video, the CSV is assumed to start with the video, and the result says so
(``assumed``): confirm this on the pilot recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lingo.data import media

CLAP_SEARCH_S = 30.0
#: Window around the clap that is cross-correlated, and how far the fine search reaches.
WINDOW_BEFORE_S, WINDOW_AFTER_S, FINE_REACH_S = 0.3, 1.2, 0.1
#: A correlation peak below this (normalised) means the recordings don't match.
MIN_MATCH = 0.3
#: The end-of-take drift check: a shorter window and a gentler high-pass, so
#: the drift itself (about 2 ms per minute at 30 ppm) doesn't smear the match.
CHECK_WINDOW_S = 2.0
CHECK_CUTOFF_HZ = 300.0
#: Where the speech that confirms the clap starts, after the clap.
CONFIRM_AFTER_S = 1.5
FACE_FPS = 60


class SyncError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceSync:
    offset_s: float
    match: float          # normalised correlation at the chosen offset (0..1)
    drift_ms: float | None  # end-of-take check; None when the take is too short


def _highpass(samples: np.ndarray, rate: int, cutoff: float = 1500.0) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, cutoff, btype="highpass", fs=rate, output="sos")
    return sosfiltfilt(sos, samples).astype(np.float32)


def clap_time(samples: np.ndarray, rate: int, search_s: float = CLAP_SEARCH_S) -> float:
    """Onset (seconds) of the sharpest loud transient near the start."""
    part = _highpass(samples[: int(search_s * rate)], rate)
    if not part.size:
        raise SyncError("The recording is empty.")
    hop = max(1, rate // 1000)  # 1 ms envelope
    frames = np.abs(part[: len(part) // hop * hop]).reshape(-1, hop).max(axis=1)
    if not frames.size or frames.max() <= 0:
        raise SyncError("No sound to find a clap in.")
    # A clap rises from quiet to its peak within a few milliseconds.
    rise = frames - np.concatenate([np.full(10, frames[0]), frames[:-10]])
    peak = int(np.argmax(rise))
    floor = np.median(frames) + 1e-9
    if frames[peak] < 8 * floor:
        raise SyncError("No clap found: no sharp sound stands out from the rest in the first "
                        f"{search_s:.0f} seconds.")
    start = peak
    while start > 0 and frames[start - 1] > 0.3 * frames[peak]:
        start -= 1
    return start * hop / rate


def _best_lag(reference: np.ndarray, device: np.ndarray, rate: int, centre: float,
              reach: float) -> tuple[float, float]:
    """Lag (s) of ``device`` against ``reference`` within ``centre`` ± ``reach``, and its match."""
    from scipy.signal import correlate

    shift, span = int(round(centre * rate)), int(round(reach * rate))
    if len(reference) < rate // 10:
        raise SyncError("Too little audio to compare.")
    start = shift - span
    lo = max(0, start)
    segment = device[lo: shift + span + len(reference)]
    if len(segment) < len(reference):
        raise SyncError("The device recording is too short to line up.")
    scores = correlate(segment, reference, mode="valid")
    running = np.concatenate([[0.0], np.cumsum(segment.astype(np.float64) ** 2)])
    window = running[len(reference):] - running[:-len(reference)]  # energy of each compared stretch
    energy = np.sqrt(np.sum(reference.astype(np.float64) ** 2) * np.maximum(window, 0.0))
    normalised = scores / np.maximum(energy, 1e-12)
    index = int(np.argmax(normalised))
    fraction = 0.0
    if 0 < index < len(normalised) - 1:  # parabolic peak, for a fraction of a sample
        a, b, c = normalised[index - 1: index + 2]
        denominator = a - 2 * b + c
        fraction = 0.5 * (a - c) / denominator if denominator else 0.0
    return (lo + index + fraction) / rate, float(normalised[index])


def align(reference: np.ndarray, device: np.ndarray, rate: int = media.SYNC_RATE) -> DeviceSync:
    """Where ``device`` sits against the microphone ``reference``."""
    ref_hp, dev_hp = _highpass(reference, rate), _highpass(device, rate)
    ref_clap, dev_clap = clap_time(reference, rate), clap_time(device, rate)
    a = max(0, int((ref_clap - WINDOW_BEFORE_S) * rate))
    b = int((ref_clap + WINDOW_AFTER_S) * rate)
    position, match = _best_lag(ref_hp[a:b], dev_hp, rate, dev_clap - (ref_clap - a / rate), FINE_REACH_S)
    if match < MIN_MATCH:
        raise SyncError(f"The clap was found but the recordings don't match around it (match {match:.2f}); "
                        "check that this device recorded this take.")
    offset = position - a / rate
    drift = None
    ref_lp, dev_lp = _highpass(reference, rate, CHECK_CUTOFF_HZ), _highpass(device, rate, CHECK_CUTOFF_HZ)
    end = len(reference) / rate
    confirm = ref_clap + CONFIRM_AFTER_S
    if confirm + CHECK_WINDOW_S <= end and confirm + offset + CHECK_WINDOW_S <= len(device) / rate:
        c, d = int(confirm * rate), int((confirm + CHECK_WINDOW_S) * rate)
        _, confirm_match = _best_lag(ref_lp[c:d], dev_lp, rate, confirm + offset, 0.005)
        if confirm_match < MIN_MATCH:
            raise SyncError(f"The clap lines up but the speech after it doesn't (match {confirm_match:.2f}): "
                            "this recording is from another take.")
    check_start = end - CHECK_WINDOW_S - 0.5
    if check_start > ref_clap + 2 * WINDOW_AFTER_S:
        c, d = int(check_start * rate), int((check_start + CHECK_WINDOW_S) * rate)
        try:
            later, later_match = _best_lag(ref_lp[c:d], dev_lp, rate, check_start + offset, 0.05)
            if later_match >= MIN_MATCH:
                drift = (later - check_start - offset) * 1000
        except SyncError:
            drift = None
    return DeviceSync(round(float(offset), 5), round(match, 3), round(float(drift), 2) if drift is not None else None)


def csv_start_timecode(path: Path, fps: int = FACE_FPS) -> float | None:
    """The first row's timecode of a Live Link Face CSV, in seconds into the day."""
    try:
        with path.open(encoding="utf-8-sig") as handle:
            handle.readline()
            first = handle.readline().split(",", 1)[0]
        hours, minutes, seconds, frames = first.strip().split(":")
        return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + float(frames) / fps
    except (OSError, ValueError):
        return None


def sync_take(take_folder: Path, raw: dict) -> dict:
    """The ``sync`` block of take.json for the take's raw files; raises SyncError."""
    reference = media.audio(take_folder / raw["audio"])
    offsets, matches, errors, notes = {}, {}, [], []
    sources = dict(raw.get("cameras") or {})
    if raw.get("face_video"):
        sources["face_video"] = raw["face_video"]
    for name, relative in sources.items():
        try:
            result = align(reference, media.audio(take_folder / relative))
        except (SyncError, media.MediaError) as exc:
            raise SyncError(f"{name}: {exc}") from exc
        offsets[name], matches[name] = result.offset_s, result.match
        errors.append(abs(result.drift_ms) if result.drift_ms is not None else 1000 / media.SYNC_RATE)
    if raw.get("face_csv"):
        if "face_video" not in offsets:
            raise SyncError("face_csv needs face_video (the iPhone's own video) to be lined up.")
        video_tc = media.info(take_folder / raw["face_video"])["timecode_s"]
        csv_tc = csv_start_timecode(take_folder / raw["face_csv"])
        if video_tc is not None and csv_tc is not None:
            # An event at audio time T is at video time T + video_offset, i.e. at timecode
            # video_tc + T + video_offset, which is CSV time T + video_offset - (csv_tc - video_tc).
            offsets["face_csv"] = round(offsets["face_video"] - (csv_tc - video_tc), 5)
        else:
            offsets["face_csv"] = offsets["face_video"]
            notes.append("face_csv assumed to start with face_video (no timecode to compare)")
    offsets.pop("face_video", None)  # the video itself is only a carrier for the CSV's offset
    result = {"method": "clap+xcorr", "reference": "audio", "offsets_s": offsets,
              "max_error_ms": round(max(errors), 2) if errors else 0.0, "match": matches}
    if notes:
        result["assumed"] = notes
    return result
