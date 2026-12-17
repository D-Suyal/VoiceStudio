"""Running a trainer process: its events, its scoring requests, its stop.

Shared by fine-tuning (``voxcpm_lora``) and GRPO (``voxcpm_grpo``). The
trainer runs in the engine's venv; the scorers run here, in the app. When the
trainer sends a ``score`` request, ``Bridge`` scores the takes and writes the
reply to the trainer's stdin:

* ``purpose: eval``: the evaluation lines of one checkpoint. The summary is
  kept (``evals.json`` in the run folder, so a resumed run still knows it)
  and the reply says whether training should go on: it stops early once
  ``PATIENCE`` checkpoints in a row fail to beat the best one so far, but
  never before the run's minimum steps, and not while the voice is still
  being learned (see ``Evaluations.keep_going``).
* ``purpose: rollout``: GRPO takes. The reply carries their advantages.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

from lingo.eval import gate
from lingo.eval import scorers as scorers_mod

#: Checkpoints in a row that may fail to improve before training stops.
PATIENCE = 2
#: How long a cancelled trainer gets to stop by itself before it is killed.
STOP_GRACE_S = 30.0


def step_of(label: str) -> int:
    """``step-000015`` -> 15."""
    return int(label.rsplit("-", 1)[1])


class Evaluations:
    def __init__(self, path: Path, baseline: str, min_steps: int = 0):
        self.path = path
        self.baseline = baseline
        #: No early stop before this step.
        self.min_steps = min_steps
        self.by_label: dict[str, dict] = {}
        if path.is_file():
            self.by_label = json.loads(path.read_text(encoding="utf-8"))

    def add(self, label: str, items: list[dict]) -> dict:
        self.by_label[label] = {"summary": gate.summary(items), "items": items}
        tmp = self.path.with_suffix(".part")
        tmp.write_text(json.dumps(self.by_label, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)
        return self.by_label[label]["summary"]

    def checkpoints(self) -> list[str]:
        return [label for label in self.by_label if label.startswith("step-")]

    def keep_going(self) -> bool:
        """Go on unless the last ``PATIENCE`` checkpoints improved nothing.

        The rank weighs words three times the voice, and words settle within a
        pass or two while a new voice is learned slowly. So a voice match still
        rising while it is below the baseline's keeps training going, even when
        word-error noise hides the gain in the rank.
        """
        labels = self.checkpoints()
        if len(labels) <= PATIENCE or step_of(labels[-1]) < self.min_steps:
            return True
        summaries = [self.by_label[label]["summary"] for label in labels]
        ranks = [gate.rank(s) for s in summaries]
        if any(r > max(ranks[:-PATIENCE]) for r in ranks[-PATIENCE:]):
            return True
        return self._voice_still_learning(summaries)

    def _voice_still_learning(self, summaries: list[dict]) -> bool:
        target = ((self.by_label.get(self.baseline) or {}).get("summary") or {}).get("sim")
        sims = [s.get("sim") for s in summaries]
        if target is None or None in sims:
            return False
        rise = gate.TOLERANCE["sim"]  # smaller changes are noise
        below_target = max(sims) < target - rise
        return below_target and max(sims[-PATIENCE:]) > max(sims[:-PATIENCE]) + rise

    def choose(self) -> dict | None:
        """The best checkpoint that passes against the baseline, else the best one."""
        baseline = (self.by_label.get(self.baseline) or {}).get("summary")
        if baseline is None:
            return None
        results = []
        for label in self.checkpoints():
            summary = self.by_label[label]["summary"]
            results.append({"label": label, "summary": summary, "rank": gate.rank(summary),
                            "gate": gate.compare(summary, baseline)})
        if not results:
            return None
        passing = [r for r in results if r["gate"]["passed"]]
        best = max(passing or results, key=lambda r: r["rank"])
        return {**best, "baseline_label": self.baseline, "baseline": baseline,
                "checkpoints": {r["label"]: {"summary": r["summary"], "passed": r["gate"]["passed"]}
                                for r in results}}


class Bridge:
    def __init__(self, scorer: scorers_mod.Scorers, voice: scorers_mod.Voice, evaluations: Evaluations):
        self.scorer = scorer
        self.voice = voice
        self.evaluations = evaluations
        self.events: list[dict] = []  # job events produced while answering

    def _score(self, items: list[dict], quality: bool = True) -> list[dict]:
        scored = []
        for item in items:
            result = self.scorer.score(item["wav"], item["spoken"], emotion=item.get("emotion"),
                                       voice=self.voice, quality=quality)
            scored.append({**result, "key": item["key"], "emotion": item.get("emotion"),
                           "group": item.get("group"), "wav": item["wav"]})
        return scored

    async def handle(self, request: dict) -> dict:
        items = request.get("items") or []
        if request.get("purpose") == "eval":
            scored = await asyncio.to_thread(self._score, items)
            summary = self.evaluations.add(request["label"], scored)
            keep = self.evaluations.keep_going()
            self.events.append({"type": "evaluation", "label": request["label"], "summary": summary,
                                "continue": keep})
            return {"id": request["id"], "continue": keep}
        if request.get("purpose") == "rollout":
            scored = await asyncio.to_thread(self._score, items)
            advantages = [0.0] * len(scored)
            groups: dict[str, list[int]] = {}
            for index, item in enumerate(scored):
                groups.setdefault(str(item.get("group")), []).append(index)
            for members in groups.values():
                for index, value in zip(members, gate.advantages([scored[i] for i in members])):
                    advantages[index] = value
            reward = round(sum(sum(gate.REWARD_WEIGHTS[k] * v for k, v in gate.reward_parts(s).items())
                               for s in scored) / max(1, len(scored)), 4)
            return {"id": request["id"], "advantages": advantages, "reward": reward}
        return {"id": request.get("id"), "error": f"unknown purpose {request.get('purpose')!r}"}


def spawn(python: Path, script: Path, config_path: Path, run_dir: Path, log):
    from core.contained_subprocess import spawn_owned

    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1",  # training reads local weights only
        "HF_DATASETS_CACHE": str(run_dir / "datasets-cache"),
    })
    # -I ignores PYTHON* variables, so UTF-8 and unbuffered output are flags.
    return spawn_owned(
        [str(python), "-I", "-X", "utf8", "-u", str(script), str(config_path)],
        stdout=subprocess.PIPE, stderr=log, stdin=subprocess.PIPE,
        cwd=str(run_dir), env=env, text=True, encoding="utf-8", errors="replace",
    )


async def _stop(proc, run_dir: Path) -> None:
    (run_dir / "STOP").touch()
    try:
        await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=STOP_GRACE_S)
    except asyncio.TimeoutError:
        proc.kill()
        await asyncio.to_thread(proc.wait)


async def drive(proc, run_dir: Path, bridge: Bridge | None, outcome: dict) -> AsyncIterator[dict]:
    """Yield the trainer's job events; fill ``outcome`` with ``done``/``failure``/``code``."""
    try:
        while True:
            line = await asyncio.to_thread(proc.stdout.readline)
            if not line:
                break
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "progress":
                pct = round(100 * event["step"] / max(1, event["steps"]))
                yield {"type": "progress", "stage": "training", "pct": pct, **{
                    k: event[k] for k in ("step", "steps", "loss", "eta_s", "epoch", "reward", "kl",
                                          "gpu_peak_gb") if k in event}}
            elif kind == "stage":
                yield {"type": "progress", "pct": 0, **{k: v for k, v in event.items() if k != "type"}}
            elif kind in ("validation", "notice"):
                yield event
            elif kind == "score":
                if bridge is None:
                    reply = {"id": event.get("id"), "error": "scoring is not available"}
                else:
                    try:
                        reply = await bridge.handle(event)
                    except Exception as exc:  # noqa: BLE001 — the trainer reports it and stops
                        reply = {"id": event.get("id"), "error": f"{type(exc).__name__}: {exc}"}
                    while bridge.events:
                        yield bridge.events.pop(0)
                try:
                    proc.stdin.write(json.dumps(reply) + "\n")
                    proc.stdin.flush()
                except OSError:
                    # The trainer exited before reading the reply; its exit code says why.
                    break
            elif kind == "done":
                outcome["done"] = event
            elif kind == "error":
                outcome["failure"] = event.get("message")
        outcome["code"] = await asyncio.to_thread(proc.wait)
    except (asyncio.CancelledError, GeneratorExit):
        # Cancelled mid-read, or the job's stream was closed between events.
        await _stop(proc, run_dir)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
