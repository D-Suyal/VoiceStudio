"""Problems and the report that collects them."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Problem:
    code: str          # stable id, e.g. "take.script_missing"
    severity: str      # ERROR blocks approval; WARNING doesn't
    where: str         # path relative to the data root ("" for the root)
    message: str       # what is wrong and what to do

    def __str__(self) -> str:
        return f"{self.severity.upper()} {self.where or '.'}: {self.message} [{self.code}]"


@dataclass
class Report:
    root: Path
    problems: list[Problem] = field(default_factory=list)

    def where(self, path: Path | str) -> str:
        path = Path(path)
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def error(self, code: str, path: Path | str, message: str) -> None:
        self.problems.append(Problem(code, ERROR, self.where(path), message))

    def warning(self, code: str, path: Path | str, message: str) -> None:
        self.problems.append(Problem(code, WARNING, self.where(path), message))

    def extend(self, other: Report) -> None:
        self.problems.extend(other.problems)

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == ERROR]

    @property
    def warnings(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def about(self, prefix: str) -> list[Problem]:
        """Problems in files under ``prefix`` (a path relative to the root)."""
        prefix = prefix.rstrip("/")
        return [p for p in self.problems if p.where == prefix or p.where.startswith(prefix + "/")]

    def codes(self) -> set[str]:
        return {p.code for p in self.problems}

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": len(self.errors), "warnings": len(self.warnings),
                "problems": [asdict(p) for p in self.problems]}
