"""The listening-test bake-off: every engine reads the same lines in one voice.

Each engine reads the 48 lines of ``bakeoff_set.v1.json`` with the line's fixed
seed, one take per line, through the normal script runner (so emotion, English
words and mastering are exactly what a lesson gets). Every take is then scored
by ``lingo.eval.scorers``, and the scores are summed up per engine, per
emotion and per kind of line::

    <DATA_DIR>/lingo/bakeoff/<run_id>/run.json                 what was asked
    <DATA_DIR>/lingo/bakeoff/<run_id>/<engine>/<line>/         audio.wav, raw.wav, meta.json
    <DATA_DIR>/lingo/bakeoff/<run_id>/<engine>/<line>/score.json
    <DATA_DIR>/lingo/bakeoff/<run_id>/summary.json, report.md

Starting the same run again only generates and scores what is missing, so a
crash or a newly installed engine costs only the missing takes.

The automatic scores catch failures (wrong, missing or repeated words, a voice
that drifts, clipping, noise). They can't hear naturalness or emotion: the
listeners decide those (docs/lingo/listening-test.md).
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from lingo.core import paths
from lingo.eval import review_sheets, scorers, signal
from lingo.tts import runner, script

RUN_ID = re.compile(r"^bo_\d{8}_\d{6}$")
ENGINE_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
ENGINE_NAMES = {"voxcpm2": "VoxCPM2", "indicf5": "IndicF5", "chatterbox-hi": "Chatterbox Hindi"}

Progress = Callable[[dict], None]


class UnknownRun(LookupError):
    pass


@dataclass(frozen=True)
class Run:
    run_id: str
    profile_id: str
    engines: tuple[str, ...]
    line_ids: tuple[str, ...]
    set_version: int
    created_at: float

    @property
    def folder(self) -> Path:
        return run_dir(self.run_id)


def root() -> Path:
    return paths.data_dir() / "bakeoff"


def run_dir(run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise UnknownRun(f"Invalid run id: {run_id!r}")
    return root() / run_id


def new_run_id(now: float | None = None) -> str:
    return time.strftime("bo_%Y%m%d_%H%M%S", time.localtime(now))


def line_set() -> dict:
    return review_sheets.load_set()


def load_script() -> script.Script:
    return script.parse(line_set()["script"])


def create(profile_id: str, engines: Iterable[str] = (), line_ids: Iterable[str] = (),
           *, now: float | None = None) -> Run:
    data = line_set()
    engines = tuple(dict.fromkeys(engines)) or tuple(data["engines"])
    for engine in engines:
        if not ENGINE_ID.fullmatch(engine):
            raise ValueError(f"Invalid engine id: {engine!r}")
    known = [line["id"] for line in data["script"]["lines"]]
    wanted = tuple(dict.fromkeys(line_ids)) or tuple(known)
    unknown = sorted(set(wanted) - set(known))
    if unknown:
        raise ValueError(f"Unknown line ids: {', '.join(unknown)}")
    now = time.time() if now is None else now
    run_id = new_run_id(now)
    while run_dir(run_id).exists():  # two runs in the same second
        now += 1
        run_id = new_run_id(now)
    run = Run(run_id, profile_id, engines, wanted, data["version"], now)
    run.folder.mkdir(parents=True)
    (run.folder / "run.json").write_text(json.dumps(asdict(run), indent=2), encoding="utf-8")
    return run


def load(run_id: str) -> Run:
    path = run_dir(run_id) / "run.json"
    if not path.is_file():
        raise UnknownRun(f"No listening-test run {run_id}.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Run(raw["run_id"], raw["profile_id"], tuple(raw["engines"]), tuple(raw["line_ids"]),
               raw["set_version"], raw["created_at"])


def runs() -> list[dict]:
    found = []
    if root().is_dir():
        for folder in sorted(root().iterdir(), reverse=True):
            try:
                run = load(folder.name)
            except (UnknownRun, OSError, ValueError, KeyError):
                continue
            found.append({**asdict(run), "report": (folder / "report.md").is_file()})
    return found


def take_dir(run: Run, engine: str, line_id: str) -> Path:
    return run.folder / engine / line_id


def _generated(folder: Path) -> bool:
    return (folder / "audio.wav").is_file() and (folder / "meta.json").is_file()


def missing_takes(run: Run, engine: str) -> list[str]:
    return [line_id for line_id in run.line_ids if not _generated(take_dir(run, engine, line_id))]


# ── Generating ───────────────────────────────────────────────────────────────

async def generate(run: Run, synthesize: runner.Synthesize, normalize: runner.Normalize,
                   master: runner.Master | None) -> AsyncIterator[dict]:
    """Every missing take, engine by engine; one engine failing doesn't stop the others."""
    parsed = load_script()
    for number, engine in enumerate(run.engines):
        todo = missing_takes(run, engine)
        base = {"phase": "generate", "engine": engine, "engine_index": number,
                "engines": len(run.engines)}
        if not todo:
            yield {"type": "progress", **base, "skipped": True}
            continue
        request = runner.RunRequest(script=parsed, engine=engine, profile_id=run.profile_id,
                                    line_ids=tuple(todo), takes=1, root=run.folder / engine)
        async for event in runner.run(request, synthesize, normalize, master):
            if event["type"] == "done":
                yield {**event, **base, "type": "engine_done"}
            elif event["type"] == "error":
                yield {**event, **base, "type": "engine_failed"}
            else:
                yield {**event, **base}


# ── Scoring ──────────────────────────────────────────────────────────────────

def unscored(run: Run) -> list[Path]:
    return [take_dir(run, engine, line_id) for engine in run.engines for line_id in run.line_ids
            if _generated(take_dir(run, engine, line_id))
            and not (take_dir(run, engine, line_id) / "score.json").is_file()]


def voice_target(scorer: scorers.Scorers, clips: Iterable[Path]) -> scorers.Voice:
    """The voice the takes should sound like: the mean of its reference clips."""
    embeddings = [scorer.embed(signal.load(clip)) for clip in clips]
    return scorers.Voice(embedding=scorers.centroid(embeddings) if embeddings else None)


def score_run(run: Run, scorer: scorers.Scorers, clips: Iterable[Path],
              progress: Progress | None = None) -> int:
    """Score every take that has no ``score.json`` yet; returns how many were scored."""
    todo = unscored(run)
    if not todo:
        return 0
    voice = voice_target(scorer, clips)
    for index, folder in enumerate(todo):
        if progress:
            progress({"type": "progress", "phase": "score", "engine": folder.parent.name,
                      "line_id": folder.name, "index": index, "total": len(todo),
                      "pct": round(100 * index / len(todo))})
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        try:
            result = scorer.score(folder / "audio.wav", meta["spoken_text"], emotion=meta["emotion"],
                                  voice=voice)
        except scorers.ScorerUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 — one bad take is a finding, not a crash
            result = {"sane": False, "problems": [f"not scored: {type(exc).__name__}: {exc}"]}
        (folder / "score.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return len(todo)


# ── Summing up ───────────────────────────────────────────────────────────────

def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def take_rows(run: Run) -> list[dict]:
    """One row per engine and line, with the numbers the report sums up."""
    data = line_set()
    lines = {line["id"]: line for line in data["script"]["lines"]}
    rows = []
    for engine in run.engines:
        for line_id in run.line_ids:
            folder = take_dir(run, engine, line_id)
            meta = _read(folder / "meta.json") if _generated(folder) else None
            score = _read(folder / "score.json") or {}
            row = {"engine": engine, "line_id": line_id, "emotion": lines[line_id]["emotion"],
                   "kind": data["tags"][line_id][0], "generated": meta is not None}
            if meta is not None:
                duration = score.get("duration_s") or meta.get("duration_s")
                generation = meta.get("generation_s")
                loudness = meta.get("loudness") or {}
                dns = score.get("dnsmos") or {}
                row.update(
                    scored="sane" in score, usable=bool(score.get("sane")), cer=score.get("cer"),
                    sim=score.get("sim"), dnsmos=dns.get("ovrl"), problems=score.get("problems", []),
                    transcript=score.get("transcript"), duration_s=duration,
                    generation_s=generation,
                    rtf=round(generation / duration, 3) if generation is not None and duration else None,
                    loudness_ok=loudness.get("within_spec"),
                    unreviewed_words=len(meta.get("unreviewed_words") or ()),
                )
            rows.append(row)
    return rows


def _mean(values: Iterable) -> float | None:
    found = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.fmean(found), 4) if found else None


def _median(values: Iterable) -> float | None:
    found = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.median(found), 3) if found else None


def _share(flags: list) -> float | None:
    return round(100 * sum(1 for f in flags if f) / len(flags), 1) if flags else None


def aggregate(rows: list[dict]) -> dict:
    made = [row for row in rows if row["generated"]]
    scored = [row for row in made if row.get("scored")]
    return {
        "lines": len(rows),
        "generated": len(made),
        "scored": len(scored),
        # Usable out of every line asked for: a take that failed to generate
        # counts as unusable too.
        "usable_pct": _share([row.get("usable") for row in rows]) if scored else None,
        "cer": _mean(row.get("cer") for row in scored),
        "sim": _mean(row.get("sim") for row in scored),
        "dnsmos": _mean(row.get("dnsmos") for row in scored),
        "loudness_ok_pct": _share([row.get("loudness_ok") for row in made]),
        # Median: each engine's first line also loads its model.
        "rtf": _median(row.get("rtf") for row in made),
        "problems": dict(Counter(p for row in scored for p in row.get("problems", ()))),
    }


def _rank_key(stats: dict) -> tuple:
    """More usable takes first, then fewer word errors, then the closer voice."""
    usable = stats["usable_pct"] if stats["usable_pct"] is not None else -1
    cer = stats["cer"] if stats["cer"] is not None else 99
    sim = stats["sim"] if stats["sim"] is not None else -1
    return (-usable, cer, -sim)


def leader(by_engine: dict[str, dict]) -> str | None:
    ranked = [engine for engine, stats in by_engine.items() if stats["scored"]]
    return min(ranked, key=lambda engine: _rank_key(by_engine[engine])) if ranked else None


def summarize(run: Run) -> dict:
    rows = take_rows(run)
    data = line_set()

    def grouped(field: str, values: list[str]) -> dict:
        out = {}
        for value in values:
            by_engine = {engine: aggregate([r for r in rows if r["engine"] == engine and r[field] == value])
                         for engine in run.engines}
            if any(stats["lines"] for stats in by_engine.values()):
                out[value] = {"engines": by_engine, "leader": leader(by_engine)}
        return out

    from lingo.eval import rating_pack  # imports this module

    emotions = list(dict.fromkeys(line["emotion"] for line in data["script"]["lines"]))
    overall = {engine: aggregate([r for r in rows if r["engine"] == engine]) for engine in run.engines}
    return {
        "run": asdict(run),
        "overall": {"engines": overall, "leader": leader(overall)},
        "by_emotion": grouped("emotion", emotions),
        "by_kind": grouped("kind", list(data["tag_names"])),
        "takes": rows,
        "listening": rating_pack.summarize(run),
    }


# ── The report ───────────────────────────────────────────────────────────────

def _name(engine: str) -> str:
    return ENGINE_NAMES.get(engine, engine)


def _fmt(value, suffix: str = "", digits: int = 2) -> str:
    if value is None:
        return "–"
    return f"{value:.{digits}f}{suffix}" if isinstance(value, float) else f"{value}{suffix}"


_PROBLEMS = {
    "words": "wrong, missing or extra words",
    "leading_silence": "long silence before speaking",
    "trailing_silence": "long silence after speaking",
    "clipping": "clipping",
    "too_slow": "much too slow",
    "too_fast": "much too fast",
    "silent": "no speech",
}


def report_markdown(summary: dict) -> str:
    run = summary["run"]
    engines = run["engines"]
    overall = summary["overall"]["engines"]
    out = [
        "# Listening test: automatic scores",
        "",
        f"Run `{run['run_id']}`, voice `{run['profile_id']}`, line set v{run['set_version']}, "
        f"{len(run['line_ids'])} lines per engine, generated "
        + time.strftime("%Y-%m-%d %H:%M", time.localtime(run["created_at"])) + ".",
        "",
        "These checks catch failures: wrong, missing or repeated words, a voice that",
        "drifts, clipping and noise. They can't hear naturalness or emotion, which the",
        "listeners rate. The engine to use per emotion is decided with both.",
        "",
        "## Overall",
        "",
        "| | " + " | ".join(_name(e) for e in engines) + " |",
        "|---|" + "---|" * len(engines),
    ]
    rows = [
        ("Lines generated", lambda s: f"{s['generated']} of {s['lines']}"),
        ("Usable takes (no failure found)", lambda s: _fmt(s["usable_pct"], "%", 1)),
        ("Word error rate (lower is better)", lambda s: _fmt(s["cer"], "", 3)),
        ("Voice similarity to the reference (higher is better)", lambda s: _fmt(s["sim"], "", 3)),
        ("Sound quality, DNSMOS 1–5 (higher is better)", lambda s: _fmt(s["dnsmos"], "", 2)),
        ("Loudness on target", lambda s: _fmt(s["loudness_ok_pct"], "%", 1)),
        ("Generation time per second of audio (median)", lambda s: _fmt(s["rtf"], " s", 2)),
    ]
    for label, cell in rows:
        out.append(f"| {label} | " + " | ".join(cell(overall[e]) for e in engines) + " |")
    lead = summary["overall"]["leader"]
    out += ["", f"**Best by the automatic checks:** {_name(lead) if lead else '–'}.", ""]

    for title, key in (("By emotion", "by_emotion"), ("By kind of line", "by_kind")):
        names = line_set()["tag_names"] if key == "by_kind" else {}
        out += [f"## {title}", "", "Usable takes, then word error rate, per engine.", "",
                "| | " + " | ".join(_name(e) for e in engines) + " | Best |",
                "|---|" + "---|" * (len(engines) + 1)]
        for value, group in summary[key].items():
            cells = [f"{_fmt(group['engines'][e]['usable_pct'], '%', 0)} · {_fmt(group['engines'][e]['cer'], '', 3)}"
                     for e in engines]
            best = _name(group["leader"]) if group["leader"] else "–"
            out.append(f"| {names.get(value, value)} | " + " | ".join(cells) + f" | {best} |")
        out.append("")

    out += _listening_markdown(summary)

    failed = [r for r in summary["takes"] if not r["generated"] or r.get("problems")]
    out += ["## Takes with a problem", ""]
    if not failed:
        out += ["None.", ""]
    else:
        out += ["| Engine | Line | Problem | Heard |", "|---|---|---|---|"]
        for row in failed:
            if not row["generated"]:
                problem, heard = "not generated", ""
            else:
                problem = ", ".join(_PROBLEMS.get(p, p) for p in row["problems"])
                heard = (row.get("transcript") or "").replace("|", "/")
            out.append(f"| {_name(row['engine'])} | {row['line_id']} | {problem} | {heard} |")
        out.append("")
    return "\n".join(out)


#: Pass marks from docs/lingo/requirements.md (QR-1, QR-2).
PASS_NATURAL = 4.0
PASS_VOICE = 4.0


def _choice_cell(choice: dict) -> str:
    if not choice.get("engine"):
        return "–"
    if choice.get("close"):
        return f"{_name(choice['engine'])} (too close to call with {_name(choice['runner_up'])})"
    return _name(choice["engine"])


def recognised(heard: dict[str, int], intended: str) -> bool | None:
    """QR-4: the intended feeling was named more often than any other one."""
    if not heard:
        return None
    others = [count for emotion, count in heard.items() if emotion != intended]
    return heard.get(intended, 0) > max(others, default=0)


def _listening_markdown(summary: dict) -> list[str]:
    listening = summary.get("listening")
    out = ["## Listener ratings", ""]
    if not listening:
        return out + ["No listener ratings yet. Build the rating pack, send it to the listeners, and "
                      "import their results files.", ""]
    engines = summary["run"]["engines"]
    stats = listening["overall"]["engines"]
    out += [f"{len(listening['listeners'])} listeners ({len(listening['complete_listeners'])} finished every line). "
            "Naturalness and voice match are from 1 to 5; the pass mark is 4.", "",
            "| | " + " | ".join(_name(e) for e in engines) + " |", "|---|" + "---|" * len(engines)]
    rows = [
        ("Ratings", lambda s: str(s["ratings"])),
        ("Naturalness (QR-1)", lambda s: _fmt(s["natural"], "", 2) + (" ✓" if (s["natural"] or 0) >= PASS_NATURAL else "")),
        ("Sounds like the teacher (QR-2)", lambda s: _fmt(s["voice"], "", 2) + (" ✓" if (s["voice"] or 0) >= PASS_VOICE else "")),
        ("Feeling heard as intended", lambda s: _fmt(s["emotion_heard_pct"], "%", 0)),
    ]
    for label, cell in rows:
        out.append(f"| {label} | " + " | ".join(cell(stats[e]) for e in engines) + " |")
    out += ["", f"**Most natural overall:** {_choice_cell(listening['overall']['choice'])}.", ""]

    out += ["### By emotion: the engine to use", "",
            "Naturalness, then whether listeners recognised the feeling (QR-4: named more often than any other).",
            "",
            "| | " + " | ".join(_name(e) for e in engines) + " | Use |", "|---|" + "---|" * (len(engines) + 1)]
    for emotion, group in listening["by_emotion"].items():
        cells = []
        for engine in engines:
            ok = recognised(listening["emotion_heard"][engine].get(emotion, {}), emotion)
            mark = {True: "recognised", False: "not recognised", None: "–"}[ok]
            cells.append(f"{_fmt(group['engines'][engine]['natural'], '', 2)} · {mark}")
        out.append(f"| {emotion} | " + " | ".join(cells) + f" | {_choice_cell(group['choice'])} |")
    names = line_set()["tag_names"]
    out += ["", "### By kind of line", "", "Naturalness per engine.", "",
            "| | " + " | ".join(_name(e) for e in engines) + " | Most natural |",
            "|---|" + "---|" * (len(engines) + 1)]
    for kind, group in listening["by_kind"].items():
        cells = [_fmt(group["engines"][e]["natural"], "", 2) for e in engines]
        out.append(f"| {names.get(kind, kind)} | " + " | ".join(cells) + f" | {_choice_cell(group['choice'])} |")
    out.append("")
    return out


def write_report(run: Run) -> dict:
    summary = summarize(run)
    (run.folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    (run.folder / "report.md").write_text(report_markdown(summary), encoding="utf-8")
    return summary
