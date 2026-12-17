"""Is the director's language model running, and starting it when it isn't.

The director (``lingo.tts.director``) needs Ollama on this computer. When it
isn't running, the app offers one action: turn Ollama on and try again. This
finds the installed ``ollama`` program, starts ``ollama serve`` on its own
(it keeps running after VoiceStudio closes, as when the user starts it) and
waits until it answers. Only a local Ollama can be started; a remote one set
with ``LINGO_LLM_URL`` must be started where it runs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from lingo.tts import director

#: How long ``start`` waits for a fresh ``ollama serve`` to answer.
START_TIMEOUT_S = 30.0
_POLL_S = 0.5
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class NotInstalled(RuntimeError):
    pass


class CannotStart(RuntimeError):
    pass


def url() -> str:
    return (os.environ.get("LINGO_LLM_URL") or director.DEFAULT_URL).rstrip("/")


def model() -> str:
    return os.environ.get("LINGO_LLM_MODEL") or director.DEFAULT_MODEL


def _installed_models(base: str) -> list[str] | None:
    """Model names Ollama has, or None when it doesn't answer."""
    import httpx

    try:
        res = httpx.get(f"{base}/api/tags", timeout=3)
    except httpx.HTTPError:
        return None
    if res.status_code != 200:
        return None
    try:
        return [m.get("name", "") for m in res.json().get("models", [])]
    except ValueError:
        return None


def _has(models: list[str], wanted: str) -> bool:
    # "qwen3:8b" matches itself; a bare "qwen3" means its ":latest" tag.
    names = set(models)
    return wanted in names or (":" not in wanted and f"{wanted}:latest" in names)


def executable() -> str | None:
    """The installed ``ollama`` program, from PATH or its installer's usual place."""
    found = shutil.which("ollama")
    if found:
        return found
    candidates: list[Path] = []
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            candidates.append(Path(local) / "Programs" / "Ollama" / "ollama.exe")
        for env in ("ProgramFiles", "ProgramW6432"):
            if os.environ.get(env):
                candidates.append(Path(os.environ[env]) / "Ollama" / "ollama.exe")
    elif sys.platform == "darwin":
        candidates += [Path("/Applications/Ollama.app/Contents/Resources/ollama"),
                       Path.home() / "Applications/Ollama.app/Contents/Resources/ollama",
                       Path("/opt/homebrew/bin/ollama"), Path("/usr/local/bin/ollama")]
    else:
        candidates += [Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama"),
                       Path.home() / ".local/bin/ollama"]
    return next((str(p) for p in candidates if p.is_file()), None)


def status() -> dict:
    """``running``, ``model_present``, ``installed``, ``local`` (can be started here), ``model``, ``url``."""
    base, wanted = url(), model()
    models = _installed_models(base)
    local = (urlparse(base).hostname or "") in _LOCAL_HOSTS
    return {
        "running": models is not None,
        "model": wanted,
        "model_present": models is not None and _has(models, wanted),
        "installed": models is not None or executable() is not None,
        "local": local,
        "url": base,
    }


def start(timeout_s: float = START_TIMEOUT_S) -> dict:
    """Start ``ollama serve`` unless it already answers; the status once it does."""
    found = status()
    if found["running"]:
        return found
    if not found["local"]:
        raise CannotStart(f"Ollama at {found['url']} isn't on this computer; start it there.")
    program = executable()
    if program is None:
        raise NotInstalled("Ollama isn't installed. Install it from ollama.com, then try again.")
    env = dict(os.environ)
    parsed = urlparse(found["url"])
    if parsed.port and parsed.port != 11434:
        env["OLLAMA_HOST"] = f"{parsed.hostname}:{parsed.port}"
    kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL, "env": env}
    if sys.platform == "win32":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                                   | subprocess.CREATE_NO_WINDOW)
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen([program, "serve"], **kwargs)  # noqa: S603 — the user's own Ollama
    except OSError as exc:
        raise CannotStart(f"Ollama couldn't be started: {exc}") from exc
    # Even if this copy exits at once (another one already starting), keep
    # waiting: what matters is that Ollama answers.
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        found = status()
        if found["running"]:
            return found
        time.sleep(_POLL_S)
    raise CannotStart(f"Ollama was started but didn't answer within {int(timeout_s)} seconds.")
