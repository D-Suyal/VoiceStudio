"""The listeners' rating pack for a bake-off run, and their results.

``build`` writes a folder a listener opens in any browser, offline:

    listening-pack/index.html            the rating page (rating_page.html + the line data)
    listening-pack/audio/<take>.wav      every take, 16-bit 48 kHz, under a random name
    listening-pack/audio/reference.wav   the voice's real clip, for "sounds like the teacher"

The pack is blind: file names are random and the page holds no engine names.
Which take came from which engine is kept only in the run folder
(``rating_key.json``), never in the pack. Each listener types their listener
number; the line order and the order of a line's takes are shuffled per
listener (seeded, so reloading keeps them).

``import_results`` checks a listener's returned file against the key and keeps
it under ``ratings/``; ``summarize`` turns all of them into each engine's
naturalness, voice match and how often the intended emotion was heard.
"""

from __future__ import annotations

import json
import math
import secrets
import shutil
import statistics
from collections import Counter
from pathlib import Path

from lingo.core import taxonomy
from lingo.eval import bakeoff

PAGE = Path(__file__).with_name("rating_page.html")
PACK_FOLDER = "listening-pack"
KEY_FILE = "rating_key.json"
RATINGS_FOLDER = "ratings"
FORMAT = "lingo-ratings"
UNSURE = "unsure"
#: Two engines whose naturalness differs by less than this many standard errors
#: of the difference are reported as too close to call (95 %).
Z_95 = 1.96


class InvalidResults(ValueError):
    pass


def key_path(run: bakeoff.Run) -> Path:
    return run.folder / KEY_FILE


def pack_dir(run: bakeoff.Run) -> Path:
    return run.folder / PACK_FOLDER


def _to_pcm16(source: Path, target: Path) -> None:
    import soundfile as sf

    audio, rate = sf.read(str(source), dtype="float32", always_2d=False)
    sf.write(str(target), audio, rate, subtype="PCM_16")


def _page(data: dict) -> str:
    # "</" inside the JSON would end the script element early.
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.read_text(encoding="utf-8").replace("/*PACK_DATA*/null", blob, 1)


def build(run: bakeoff.Run, reference: Path) -> Path:
    """Write the pack (replacing an earlier one) and its key; returns the pack folder."""
    lines = {line["id"]: line for line in bakeoff.line_set()["script"]["lines"]}
    folder = pack_dir(run)
    if folder.exists():
        shutil.rmtree(folder)
    audio = folder / "audio"
    audio.mkdir(parents=True)
    _to_pcm16(reference, audio / "reference.wav")
    takes: dict[str, dict] = {}
    items = []
    for line_id in run.line_ids:
        ids = []
        for engine in run.engines:
            source = bakeoff.take_dir(run, engine, line_id) / "audio.wav"
            if not source.is_file():
                continue
            take = secrets.token_hex(6)
            _to_pcm16(source, audio / f"{take}.wav")
            takes[take] = {"engine": engine, "line_id": line_id}
            ids.append(take)
        if len(ids) >= 2:  # one take alone compares nothing
            items.append({"id": line_id, "text": lines[line_id]["text"], "takes": ids})
        else:
            for take in ids:
                (audio / f"{take}.wav").unlink()
                del takes[take]
    if not items:
        shutil.rmtree(folder)
        raise ValueError("No line has takes from two engines yet: generate the run first.")
    pack_id = f"{run.run_id}-{secrets.token_hex(3)}"
    data = {
        "pack_id": pack_id,
        "seed": secrets.randbelow(2**31),
        "reference": "audio/reference.wav",
        "items": items,
        "emotions": [{"id": e["id"], "label": e["label"], "note": e["note"]}
                     for e in taxonomy.load("emotions.v1")["emotions"]],
    }
    (folder / "index.html").write_text(_page(data), encoding="utf-8")
    key = {"pack_id": pack_id, "takes": takes}
    key_path(run).write_text(json.dumps(key, indent=2), encoding="utf-8")
    return folder


def load_key(run: bakeoff.Run) -> dict:
    path = key_path(run)
    if not path.is_file():
        raise InvalidResults("This run has no rating pack yet.")
    return json.loads(path.read_text(encoding="utf-8"))


def _score(value, name: str, number: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
        raise InvalidResults(f"Rating {number}: {name} must be a whole number from 1 to 5.")
    return value


def check_results(run: bakeoff.Run, results: dict) -> dict:
    """The listener's file, checked against the key; raises InvalidResults."""
    key = load_key(run)
    if not isinstance(results, dict) or results.get("format") != FORMAT or results.get("version") != 1:
        raise InvalidResults("This is not a Lingo ratings file.")
    if results.get("pack_id") != key["pack_id"]:
        raise InvalidResults("These ratings are for a different listening pack.")
    listener = results.get("listener")
    if not isinstance(listener, int) or isinstance(listener, bool) or not 1 <= listener <= 99:
        raise InvalidResults("The listener number must be from 1 to 99.")
    ratings = results.get("ratings")
    if not isinstance(ratings, list) or not ratings:
        raise InvalidResults("The file has no ratings.")
    emotions = set(taxonomy.emotion_ids()) | {UNSURE}
    clean, seen = [], set()
    for number, rating in enumerate(ratings, start=1):
        if not isinstance(rating, dict):
            raise InvalidResults(f"Rating {number} is not a rating.")
        take = rating.get("take")
        if take not in key["takes"] or rating.get("item") != key["takes"][take]["line_id"]:
            raise InvalidResults(f"Rating {number} names a recording this pack doesn't have.")
        if take in seen:
            raise InvalidResults(f"Rating {number} repeats a recording.")
        seen.add(take)
        if rating.get("emotion") not in emotions:
            raise InvalidResults(f"Rating {number}: unknown feeling {rating.get('emotion')!r}.")
        clean.append({"item": rating["item"], "take": take,
                      "natural": _score(rating.get("natural"), "natural", number),
                      "voice": _score(rating.get("voice"), "voice", number),
                      "emotion": rating["emotion"]})
    return {"format": FORMAT, "version": 1, "pack_id": key["pack_id"], "listener": listener,
            "complete": bool(results.get("complete")), "saved_at": results.get("saved_at"),
            "ratings": clean}


def import_results(run: bakeoff.Run, results: dict, *, replace: bool = False) -> dict:
    checked = check_results(run, results)
    folder = run.folder / RATINGS_FOLDER
    folder.mkdir(exist_ok=True)
    target = folder / f"listener-{checked['listener']:02d}.json"
    if target.exists() and not replace:
        raise FileExistsError(f"Listener {checked['listener']} already has ratings; send replace to overwrite.")
    target.write_text(json.dumps(checked, indent=2), encoding="utf-8")
    return {"listener": checked["listener"], "ratings": len(checked["ratings"]),
            "complete": checked["complete"]}


def _listener_files(run: bakeoff.Run) -> list[dict]:
    folder = run.folder / RATINGS_FOLDER
    if not folder.is_dir():
        return []
    files = []
    for path in sorted(folder.glob("listener-*.json")):
        try:
            files.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return files


def _stats(rows: list[dict]) -> dict:
    def mean_se(values: list[int]) -> tuple[float | None, float | None]:
        if not values:
            return None, None
        se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        return round(statistics.fmean(values), 3), (round(se, 3) if se is not None else None)

    natural, natural_se = mean_se([r["natural"] for r in rows])
    voice, voice_se = mean_se([r["voice"] for r in rows])
    heard = [r for r in rows if r["emotion"]]
    hits = sum(1 for r in heard if r["emotion"] == r["intended"])
    return {"ratings": len(rows), "natural": natural, "natural_se": natural_se, "voice": voice,
            "voice_se": voice_se, "emotion_heard_pct": round(100 * hits / len(heard), 1) if heard else None}


def _choice(by_engine: dict[str, dict]) -> dict:
    """The most natural engine, and whether the next one is within the noise."""
    ranked = sorted((e for e, s in by_engine.items() if s["natural"] is not None),
                    key=lambda e: (-by_engine[e]["natural"], -(by_engine[e]["emotion_heard_pct"] or 0),
                                   -(by_engine[e]["voice"] or 0)))
    if not ranked:
        return {"engine": None, "close": False}
    if len(ranked) == 1:
        return {"engine": ranked[0], "close": False}
    first, second = by_engine[ranked[0]], by_engine[ranked[1]]
    spread = math.hypot(first["natural_se"] or 0, second["natural_se"] or 0)
    close = first["natural"] - second["natural"] < Z_95 * spread if spread else first["natural"] == second["natural"]
    return {"engine": ranked[0], "close": close, "runner_up": ranked[1]}


def summarize(run: bakeoff.Run) -> dict | None:
    """Listener results per engine, per emotion and per kind of line; None without any."""
    files = _listener_files(run)
    if not files or not key_path(run).is_file():
        return None
    key = load_key(run)
    data = bakeoff.line_set()
    lines = {line["id"]: line for line in data["script"]["lines"]}
    rows = []
    for listener in files:
        if listener.get("pack_id") != key["pack_id"]:
            continue  # ratings of an older pack of this run
        for rating in listener["ratings"]:
            take = key["takes"].get(rating["take"])
            if take is None:
                continue
            line = lines[take["line_id"]]
            rows.append({**rating, "listener": listener["listener"], "engine": take["engine"],
                         "intended": line["emotion"], "kind": data["tags"][take["line_id"]][0]})
    listeners = sorted({r["listener"] for r in rows})

    def grouped(field: str, values: list[str]) -> dict:
        out = {}
        for value in values:
            by_engine = {engine: _stats([r for r in rows if r["engine"] == engine and r[field] == value])
                         for engine in run.engines}
            if any(s["ratings"] for s in by_engine.values()):
                out[value] = {"engines": by_engine, "choice": _choice(by_engine)}
        return out

    overall = {engine: _stats([r for r in rows if r["engine"] == engine]) for engine in run.engines}
    confusion = {engine: {intended: dict(Counter(r["emotion"] for r in rows
                                                 if r["engine"] == engine and r["intended"] == intended))
                          for intended in taxonomy.emotion_ids()}
                 for engine in run.engines}
    return {
        "pack_id": key["pack_id"],
        "listeners": listeners,
        "complete_listeners": sorted(f["listener"] for f in files
                                     if f.get("pack_id") == key["pack_id"] and f.get("complete")),
        "overall": {"engines": overall, "choice": _choice(overall)},
        "by_emotion": grouped("intended", list(taxonomy.emotion_ids())),
        "by_kind": grouped("kind", list(data["tag_names"])),
        "emotion_heard": confusion,
    }
