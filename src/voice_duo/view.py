"""What the user sees. The voice loop reports to a `View`; the plain view prints lines, the TUI renders a full screen."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from typing import Protocol

from voice_duo.registry import Task, TaskRegistry


@dataclass(frozen=True)
class Status:
    listening: bool = False
    speaking: bool = False
    muted: bool = False
    recording: bool = False  # tap mode: the user's turn is being recorded
    thinking: bool = False  # Pi-voice mode: the user's turn went to Pi, nothing said yet
    turn_mode: str = "open"
    captions: bool = True
    tier: str = "free tier"
    model: str = ""
    project: str = ""
    approvals: str | None = None  # how risky actions are allowed right now
    paid_cost: float = 0.0  # what the session would cost on the paid tier


class View(Protocol):
    def agent_text(self, text: str) -> None: ...
    def user_live(self, text: str) -> None: ...
    def user_final(self, text: str) -> None: ...
    def note(self, text: str) -> None: ...
    def status(self, status: Status) -> None: ...
    def tasks_changed(self, registry: TaskRegistry) -> None: ...


def task_line(task: Task, registry: TaskRegistry) -> str:
    snap = registry.snapshot(task)
    step = snap.get("current_step") or snap.get("last_finished_step") or "starting"
    return f"task {task.id} · {task.state.value} · {snap['elapsed_seconds']}s · {snap['steps_done']} steps · {step}"


@dataclass
class PlainView:
    """Line-based output for plain terminals: alternating `you:` / `duo:` lines and a dim live caption line."""

    speaker: str = ""
    interim: str = ""

    def _clear_interim(self) -> None:
        if self.interim:
            sys.stdout.write("\r\033[2K")
            self.interim = ""

    def user_live(self, text: str) -> None:
        if self.speaker and not self.interim:
            sys.stdout.write("\n")
            self.speaker = ""
        width = shutil.get_terminal_size((100, 20)).columns - 12
        shown = text if len(text) <= width else "…" + text[-width:]
        sys.stdout.write(f"\r\033[2K\033[2myou … {shown}\033[0m")
        sys.stdout.flush()
        self.interim = text

    def _write(self, speaker: str, text: str) -> None:
        self._clear_interim()
        if speaker != self.speaker:
            if self.speaker:
                sys.stdout.write("\n")
            sys.stdout.write(f"{speaker}: ")
            self.speaker = speaker
            text = text.lstrip()
        sys.stdout.write(text)
        sys.stdout.flush()

    def agent_text(self, text: str) -> None:
        self._write("duo", text)

    def user_final(self, text: str) -> None:
        self._write("you", text)

    def note(self, text: str) -> None:
        self._clear_interim()
        if self.speaker:
            sys.stdout.write("\n")
            self.speaker = ""
        sys.stdout.write(f"  · {text}\n")
        sys.stdout.flush()

    def status(self, status: Status) -> None:
        pass  # the plain view reports state changes through notes

    def tasks_changed(self, registry: TaskRegistry) -> None:
        pass  # step lines arrive as notes
