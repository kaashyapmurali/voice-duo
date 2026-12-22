"""What is running right now, and how long it may take: the worker's tool calls and Pi's background jobs.

- Tool calls come from the worker's events (all of them, whether the talker or the user started the work).
- Background jobs are read from ~/.pi/agent/kit-jobs/ if a Pi extension writes them there, only those of the user's
  own Pi session.
- Estimates come from how long the same kind of command took before: tool calls earlier in this session and
  finished background jobs on disk. With no history, the estimate is "unknown"; never a guess.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KIT_JOBS = Path.home() / ".pi" / "agent" / "kit-jobs"


def signature(text: str) -> str:
    """A coarse key for 'the same kind of command': tool name or program plus its first argument."""
    text = re.sub(r"^bash:\s*", "", text.strip())
    text = re.sub(r"^(cd\s+\S+\s*&&\s*)+", "", text)
    words = re.findall(r"[\w.\-/]+", text)[:3]
    return " ".join(words).lower()


@dataclass
class RunningTool:
    call_id: str
    summary: str
    started: float = field(default_factory=time.monotonic)


@dataclass
class Job:
    id: str
    name: str
    command: str
    state: str
    started_at: float  # epoch seconds
    ended_at: float | None = None
    exit: int | None = None

    @property
    def elapsed(self) -> float:
        return (self.ended_at or time.time()) - self.started_at


@dataclass
class Activity:
    session_id: str | None = None  # the user's Pi session, to pick its background jobs
    jobs_dir: Path = KIT_JOBS
    running: dict[str, RunningTool] = field(default_factory=dict)
    busy: bool = False  # the worker is in a run
    _durations: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    _recent: list[tuple[str, float, bool]] = field(default_factory=list)  # (summary, seconds, error)
    _job_states: dict[str, str] = field(default_factory=dict)

    # --- tool calls ---------------------------------------------------------------------------------------

    def tool_started(self, call_id: str, summary: str) -> None:
        self.running[call_id] = RunningTool(call_id, summary)

    def tool_finished(self, call_id: str, is_error: bool) -> None:
        tool = self.running.pop(call_id, None)
        if tool is None:
            return
        seconds = time.monotonic() - tool.started
        self._durations[signature(tool.summary)].append(seconds)
        self._recent.append((tool.summary, seconds, is_error))
        del self._recent[:-10]

    def run_started(self) -> None:
        self.busy = True

    def run_settled(self) -> None:
        self.busy = False
        self.running.clear()

    # --- background jobs ------------------------------------------------------------------------------------

    def read_jobs(self) -> list[Job]:
        jobs: list[Job] = []
        if self.session_id is None or not self.jobs_dir.exists():
            return jobs  # without a session to match, these could be another project's jobs
        for path in self.jobs_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("sessionId") != self.session_id:
                continue
            jobs.append(Job(
                id=str(data.get("id", path.stem)), name=str(data.get("name") or data.get("id")),
                command=str(data.get("command", "")), state=str(data.get("state", "unknown")),
                started_at=float(data.get("startedAt", 0)) / 1000,
                ended_at=float(data["endedAt"]) / 1000 if data.get("endedAt") else None,
                exit=data.get("exit"),
            ))
        return sorted(jobs, key=lambda j: j.started_at)

    def job_log_tail(self, job_id: str, lines: int = 3) -> str:
        path = self.jobs_dir / f"{job_id}.log"
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])[-300:]

    def finished_jobs_since_last_check(self) -> list[Job]:
        """Jobs that changed from running to finished since the previous call (for proactive updates)."""
        finished: list[Job] = []
        for job in self.read_jobs():
            before = self._job_states.get(job.id)
            self._job_states[job.id] = job.state
            if before == "running" and job.state != "running":
                finished.append(job)
        return finished

    def _job_history(self) -> dict[str, list[float]]:
        """Durations of finished jobs on disk (any session), by name and by command signature."""
        history: dict[str, list[float]] = defaultdict(list)
        if not self.jobs_dir.exists():
            return history
        for path in self.jobs_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("state") == "running" or not data.get("endedAt"):
                continue
            seconds = (float(data["endedAt"]) - float(data.get("startedAt", data["endedAt"]))) / 1000
            history[f"name:{data.get('name')}"].append(seconds)
            history[signature(str(data.get("command", "")))].append(seconds)
        return history

    # --- estimates ------------------------------------------------------------------------------------------

    @staticmethod
    def _from_command(command: str) -> float | None:
        """Durations stated in the command itself, e.g. `sleep 40`."""
        match = re.search(r"\bsleep\s+(\d+(?:\.\d+)?)\b", command)
        return float(match.group(1)) if match else None

    def _estimate_for(self, command: str, past: list[float], elapsed: float) -> dict[str, Any]:
        stated = self._from_command(command)
        if stated is not None and not past:
            return {"typical_seconds": round(stated), "remaining_seconds": round(max(0.0, stated - elapsed)),
                    "basis": "the command's own sleep time"}
        return self._estimate(past, elapsed)

    @staticmethod
    def _estimate(past: list[float], elapsed: float) -> dict[str, Any]:
        if not past:
            return {"estimate": "unknown (no earlier runs to compare)"}
        typical = statistics.median(past)
        remaining = max(0.0, typical - elapsed)
        if elapsed > typical * 1.5:
            return {"estimate": f"taking longer than usual (usually about {typical:.0f}s)", "runs_compared": len(past)}
        return {"typical_seconds": round(typical), "remaining_seconds": round(remaining), "runs_compared": len(past)}

    def snapshot(self) -> dict[str, Any]:
        """Everything the talker may say about current activity. Plain values only."""
        now = time.monotonic()
        history = self._job_history()
        tools = []
        for tool in self.running.values():
            elapsed = now - tool.started
            tools.append({"step": tool.summary, "elapsed_seconds": round(elapsed),
                          **self._estimate_for(tool.summary, self._durations.get(signature(tool.summary), []),
                                               elapsed)})
        jobs = []
        for job in self.read_jobs():
            if job.state != "running":
                continue
            past = history.get(f"name:{job.name}") or history.get(signature(job.command), [])
            jobs.append({"name": job.name, "command": job.command[:120], "elapsed_seconds": round(job.elapsed),
                         "last_output": self.job_log_tail(job.id),
                         **self._estimate_for(job.command, past, job.elapsed)})
        recent = [{"step": s, "seconds": round(d, 1), "failed": e} for s, d, e in self._recent[-3:]]
        return {"worker_busy": self.busy, "running_steps": tools, "background_jobs": jobs,
                "recently_finished_steps": recent}
