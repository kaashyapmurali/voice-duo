"""Session log: one JSONL file per session in ``runs/sessions/``, only if the user turned logs on (`/voice logs on`).

It holds what was said, Pi's answers, tool calls and timings, so the files are readable by their owner only.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from voice_duo.audio import REPO


class TraceLog:
    """Append-only event log with session-relative timestamps."""

    def __init__(self, directory: Path | None = None, save: bool = True) -> None:
        self._start = time.monotonic()
        self.path: Path | None = None
        self._file: TextIO | None = None
        if not save:
            return
        directory = directory or REPO / "runs" / "sessions"
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}.jsonl"
        self._file = os.fdopen(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w")

    def elapsed(self) -> float:
        return round(time.monotonic() - self._start, 3)

    def write(self, event: str, **data: Any) -> None:
        if self._file is None:
            return
        self._file.write(json.dumps({"t": self.elapsed(), "event": event, **data}) + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
