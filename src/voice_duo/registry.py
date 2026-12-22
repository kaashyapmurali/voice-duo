"""Task registry: the facts about each task, built only from worker events.

The talker never keeps task state itself; it asks the registry (`task_status`) and receives results from it. The
terminal UI shows the same registry.
"""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from voice_duo.worker import AssistantText, Settled, ToolFinished, ToolStarted, WorkerEvent, WorkerExited


class TaskState(Enum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in {TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED}


@dataclass
class Step:
    summary: str
    started: float
    call_id: str = ""
    ended: float | None = None
    is_error: bool = False


@dataclass
class Task:
    id: str
    request: str
    state: TaskState = TaskState.RUNNING
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    steps: list[Step] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    unprompted: bool = False  # a run the worker started on its own (woken by a job or a helper's report)
    last_text: str = ""
    error: str = ""
    cancel_requested: bool = False

    def elapsed(self) -> float:
        return (self.ended or time.monotonic()) - self.started

    def current_step(self) -> Step | None:
        """The most recently started step that is still running (the worker may run tools in parallel)."""
        running = [s for s in self.steps if s.ended is None]
        return running[-1] if running else None

    def result_summary(self, limit: int = 400) -> str:
        """The start of the worker's final answer, for the screen."""
        text = " ".join(self.last_text.split())
        return text[:limit]

    def spoken_answer(self, limit: int = 2500) -> str:
        """The part of the worker's answer meant to be heard: everything before a line with just "---", as plain
        speech. Seen live: cutting the answer at 400 characters dropped items 4 and 5 of a list of five."""
        return spoken_part(self.last_text, limit)


def spoken_part(text: str, limit: int = 2500) -> str:
    """The speakable part of a worker answer: up to a "---" line, without code blocks or markdown symbols."""
    text = re.split(r"(?m)^\s*---+\s*$", text, maxsplit=1)[0]
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)  # code blocks are for the screen
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)  # screen markers are never spoken
    text = re.sub(r"(?m)^\s*#+\s*", "", text)  # headings
    text = re.sub(r"(?m)^\s*[-*]\s+", "", text)  # bullets (numbered items keep their numbers)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    spoken = " ".join(line if line[-1] in ".!?:;" else line + "." for line in lines)
    return spoken[:limit]


@dataclass
class TaskRegistry:
    tasks: dict[str, Task] = field(default_factory=dict)
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _active: str | None = None  # v1: one task at a time

    @property
    def active(self) -> Task | None:
        return self.tasks.get(self._active) if self._active else None

    def create(self, request: str) -> Task:
        task = Task(id=str(next(self._ids)), request=request)
        self.tasks[task.id] = task
        self._active = task.id
        return task

    def get(self, task_id: str | None) -> Task | None:
        if task_id:
            return self.tasks.get(str(task_id))
        return self.active or (self.tasks[max(self.tasks, key=int)] if self.tasks else None)

    def apply(self, event: WorkerEvent) -> Task | None:
        """Update the active task from a worker event; returns the task if it just finished."""
        task = self.active
        if task is None:
            return None
        match event:
            case ToolStarted(call_id=call_id, summary=summary):
                task.steps.append(Step(summary=summary, started=time.monotonic(), call_id=call_id))
            case ToolFinished(call_id=call_id, is_error=is_error):
                step = next((s for s in reversed(task.steps) if s.call_id == call_id and s.ended is None), None)
                if step is not None:
                    step.ended = time.monotonic()
                    step.is_error = is_error
            case AssistantText(text=text):
                task.last_text = text
            case Settled(aborted=aborted):
                task.ended = time.monotonic()
                task.state = TaskState.CANCELLED if (aborted or task.cancel_requested) else TaskState.DONE
                self._active = None
                return task
            case WorkerExited(returncode=code, stderr_tail=tail):
                task.ended = time.monotonic()
                task.state = TaskState.FAILED
                task.error = f"worker exited ({code}): {tail[-200:]}"
                self._active = None
                return task
        return None

    def snapshot(self, task: Task) -> dict[str, Any]:
        """What the talker may say about a task. Plain values only."""
        current = task.current_step()
        done = [s for s in task.steps if s.ended is not None]
        data: dict[str, Any] = {
            "task_id": task.id,
            "request": task.request,
            "state": task.state.value,
            "elapsed_seconds": round(task.elapsed()),
            "steps_done": len(done),
            "current_step": current.summary if current else None,
            "last_finished_step": done[-1].summary if done else None,
            "failed_steps": sum(1 for s in done if s.is_error),
            "corrections_queued": task.corrections,
        }
        if task.state.finished:
            # Only the speakable answer goes to the voice: seen in the suite, the raw markdown (lists, "---") made it
            # read "---" aloud or say nothing at all.
            data["say"] = task.spoken_answer()
            if task.error:
                data["error"] = task.error
        return data
