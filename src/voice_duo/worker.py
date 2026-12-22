"""The worker: a coding agent that does the actual work. v1 uses Pi in RPC mode.

`PiWorker` starts ``pi --mode rpc --no-session`` in the project folder, sends JSONL commands on its stdin and turns its
JSONL event stream into a few typed events. Stdout is read as bytes and split on LF only, as Pi's RPC docs require.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

# --- events -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunStarted:
    pass


@dataclass(frozen=True)
class ToolStarted:
    call_id: str
    name: str
    summary: str  # short human-readable description, e.g. "bash: python -m unittest"


@dataclass(frozen=True)
class ToolFinished:
    call_id: str
    name: str
    is_error: bool
    duration_ms: int | None
    output_tail: str


@dataclass(frozen=True)
class AssistantText:
    """A complete text block from the worker (its explanations and final answer)."""

    text: str
    msg: int = 0  # which assistant message, when known (Pi-voice mode)


@dataclass(frozen=True)
class Settled:
    """The worker has no more automatic work for this run."""

    aborted: bool


@dataclass(frozen=True)
class UIRequest:
    """An extension asks the user something (for example an approval); answer with `respond_ui`."""

    request_id: str
    method: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class WorkerExited:
    returncode: int | None
    stderr_tail: str


@dataclass(frozen=True)
class AssistantPartial:
    """The worker's message so far, while it is being written (Pi-voice mode speaks its first sentence early)."""

    text: str
    msg: int = 0  # which assistant message (matches AssistantText.msg)


WorkerEvent = (RunStarted | ToolStarted | ToolFinished | AssistantText | AssistantPartial | Settled | UIRequest
               | WorkerExited)


class Worker(Protocol):
    async def start(self) -> None: ...
    async def prompt(self, text: str) -> str: ...
    async def steer(self, text: str) -> None: ...
    async def abort(self) -> None: ...
    async def respond_ui(self, request_id: str, response: dict[str, Any]) -> None: ...
    def events(self) -> AsyncIterator[WorkerEvent]: ...
    async def close(self) -> None: ...


# --- Pi -----------------------------------------------------------------------------------------------------

APPROVAL_GATE = Path(__file__).resolve().parents[2] / "extensions" / "voice-duo-approval-gate.ts"

WORKER_PROMPT = """\
You are the worker behind a voice interface: the user talks to a separate voice agent, which relays their words and \
speaks your answers. You are the one who decides and does the work. Interpret requests from the user's words, even \
if relayed loosely; if a request is genuinely unclear, has several reasonable meanings, or is large or expensive, ask \
first with the ask_user tool (one short question, or 2-4 options); otherwise just do it or just answer. Big \
decisions always need the user's confirmation through ask_user: committing, merging, pushing, opening or merging \
pull requests, deleting files or branches. Run risky steps as their own commands, not inside longer command chains. \
Your final answer is spoken aloud, so write it the way you would say it to a colleague on a call: casual, \
contractions, rounded numbers, no code, file paths, symbols or markdown. Make it as complete as the question needs \
(every item of a list, your reasoning, what you found), then drive the conversation: recommend what to do next and \
ask whether to go ahead. Take the time to look properly before you answer; a thorough answer is worth a wait. Put \
anything only useful on screen (code, paths, tables, long details) after a line with just "---"; it is not spoken. Requests come \
verbatim: if the user asks for a sub-agent or another agent, start one if you have a way to, say it started, and report \
its findings when it finishes; if you have no way to, say so."""


def summarize_tool(name: str, args: dict[str, Any]) -> str:
    """One short line describing a tool call, for the task board and status answers."""
    if name == "bash":
        command = " ".join(str(args.get("command", "")).split())
        return f"bash: {command[:80]}"
    path = args.get("path") or args.get("file_path") or args.get("filePath")
    if path:
        return f"{name}: {path}"
    return name


def _tail(result: Any, limit: int = 400) -> str:
    """Last part of a tool result's text content."""
    if not isinstance(result, dict):
        return ""
    texts = [c.get("text", "") for c in result.get("content", []) if isinstance(c, dict)]
    text = "\n".join(t for t in texts if t)
    return text[-limit:]


def _worker_env() -> dict[str, str]:
    """The user's environment without terminal-multiplexer variables, so the worker never drives the user's panes."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("TUIOS_", "TMUX"))}


@dataclass
class PiWorker:
    cwd: Path
    model: str | None = None
    extra_args: list[str] = field(default_factory=list)
    _proc: asyncio.subprocess.Process | None = None
    _events: asyncio.Queue[WorkerEvent] = field(default_factory=asyncio.Queue)
    _pending: dict[str, asyncio.Future[dict[str, Any]]] = field(default_factory=dict)
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _reader: asyncio.Task[None] | None = None
    _stderr: asyncio.Task[None] | None = None
    _stderr_tail: str = ""

    async def start(self) -> None:
        args = ["pi", "--mode", "rpc", "--no-session", "--append-system-prompt", WORKER_PROMPT,
                "-e", str(APPROVAL_GATE)]
        if self.model:
            args += ["--model", self.model]
        args += self.extra_args
        self._proc = await asyncio.create_subprocess_exec(
            *args, cwd=str(self.cwd), env=_worker_env(),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,  # single JSONL records can be large (file contents in tool results)
        )
        self._reader = asyncio.create_task(self._read_stdout())
        self._stderr = asyncio.create_task(self._read_stderr())

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout
        try:
            while True:
                line = await stdout.readuntil(b"\n")  # split on LF only
                line = line.rstrip(b"\r\n")
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                await self._dispatch(record)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        returncode = await self._proc.wait()
        await self._events.put(WorkerExited(returncode, self._stderr_tail[-800:]))

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        async for raw in self._proc.stderr:
            self._stderr_tail = (self._stderr_tail + raw.decode(errors="replace"))[-4000:]

    async def _dispatch(self, record: dict[str, Any]) -> None:
        kind = record.get("type")
        if kind == "response":
            future = self._pending.pop(str(record.get("id")), None)
            if future is not None and not future.done():
                future.set_result(record)
        elif kind == "agent_start":
            await self._events.put(RunStarted())
        elif kind == "tool_execution_start":
            name = str(record.get("toolName", "tool"))
            await self._events.put(ToolStarted(
                str(record.get("toolCallId")), name, summarize_tool(name, record.get("args") or {})))
        elif kind == "tool_execution_end":
            await self._events.put(ToolFinished(
                str(record.get("toolCallId")), str(record.get("toolName", "tool")), bool(record.get("isError")),
                record.get("durationMs"), _tail(record.get("result"))))
        elif kind == "message_update":
            update = record.get("assistantMessageEvent") or {}
            if update.get("type") == "text_end" and update.get("content"):
                await self._events.put(AssistantText(str(update["content"])))
        elif kind == "agent_settled":
            await self._events.put(Settled(bool(record.get("aborted"))))
        elif kind == "extension_ui_request" and record.get("method") in {"confirm", "select", "input", "editor"}:
            await self._events.put(UIRequest(str(record.get("id")), str(record.get("method")), record))

    async def _command(self, command: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        request_id = f"voice-duo-{next(self._ids)}"
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        self._proc.stdin.write((json.dumps({"id": request_id, **command}) + "\n").encode())
        await self._proc.stdin.drain()
        response = await asyncio.wait_for(future, timeout=timeout)
        if not response.get("success", False):
            raise RuntimeError(f"pi {command.get('type')} failed: {response.get('error')}")
        return response

    async def prompt(self, text: str) -> str:
        """Start a run; if one is running, queue the text as a follow-up. Returns Pi's disposition."""
        response = await self._command({"type": "prompt", "message": text, "streamingBehavior": "followUp"})
        return str((response.get("data") or {}).get("disposition", "started"))

    async def steer(self, text: str) -> None:
        """Delivered after the current tool calls finish, before the next model call."""
        await self._command({"type": "steer", "message": text})

    async def abort(self) -> None:
        await self._command({"type": "clear_queue"})
        await self._command({"type": "abort"}, timeout=60.0)

    async def respond_ui(self, request_id: str, response: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        message = {"type": "extension_ui_response", "id": request_id, **response}
        self._proc.stdin.write((json.dumps(message) + "\n").encode())
        await self._proc.stdin.drain()

    async def events(self) -> AsyncIterator[WorkerEvent]:
        while True:
            yield await self._events.get()

    async def close(self) -> None:
        if self._proc is None:
            return
        with contextlib.suppress(Exception):
            assert self._proc.stdin is not None
            self._proc.stdin.close()
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=10)
        except TimeoutError:
            self._proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._proc.wait(), timeout=5)
        for task in (self._reader, self._stderr):
            if task is not None:
                task.cancel()
