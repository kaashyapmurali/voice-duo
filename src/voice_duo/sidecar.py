"""`voice-duo sidecar`: the voice core, used by the Pi extension, speaking JSON lines on stdin and stdout.

The Pi extension (`extensions/voice-duo`) starts this process when the user turns voice mode on. The sidecar owns the
microphone and speaker (with echo cancellation), turn-taking, transcripts, the voice (Gemini Live), keys and the checks
on answers. The worker is the user's Pi session: the sidecar asks the extension to send it messages, and the
extension forwards that session's events back.

Protocol: one JSON object per line, each with a "type".

Sidecar -> extension (stdout)
  ready         {model, tier, approvals, work_start}
  state         {listening, speaking, muted, captions, approvals, work_start, paid_cost}
  level         {mic, speaker}                       ~10 times a second while voice is on
  user_live     {text}                               the user's current turn so far
  user_said     {text}                               a final transcript of the user
  agent_text    {text}                               the agent's speech, as it is generated (deltas)
  agent_cut     {heard, unheard, by, note}           the reply stopped before its end: by the user's voice or the button
  agent_progress {words}                             words of the current line heard so far (highlighting)
  agent_done    {}                                   the agent finished speaking a turn
  interrupted   {heard_s, generated_s}               the user cut the agent off
  note          {text}
  tasks         {tasks: [snapshot...], pending: [question...]}
  worker_prompt {text, mode: "start" | "steer"}      send this to the Pi session
  worker_abort  {}                                   abort the Pi session's run
  answer_ui     {request_id, response}               answer to a question the extension asked
  paid_key      {slot, id}                           this key is marked as paid: ask before using it
  ask_microphone                                     macOS is asking the user for microphone access
  start_failed  {message}                            the microphone did not start; voice mode stops
  no_key        {slot}                               no Gemini key stored (the extension starts the setup)
  key_switched  {kind, old, new, tier, repeat}       a key was used up or rejected; the next free one took over
  key_problem   {kind, slot, paid}                   no free key is left; voice mode stops
  error         {message}

Extension -> sidecar (stdin)
  start | stop | toggle | mute | unmute | quit
  text          {text}                               typed message for the talker
  correct       {text}                               correction of the last utterance (new names are learned)
  word          {text}                               add names to the vocabulary
  typed         {text}                               the user typed a request straight to Pi
  talk          {}                                   tap mode: start recording, or end the turn and send it
  answer_key    {request_id?, answer}                the user answered a question with a key
  settings      {approvals?, work_start?, captions?}
  worker_event  {event: run_start | tool_start | tool_end | assistant_text | assistant_partial | settled, ...}
  ui_request    {request_id, method, title, message?, options?}   a question from the approval gate or ask_user
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace, field
from pathlib import Path
from typing import Any

from voice_duo.activity import Activity
from voice_duo.audio import AudioBridge, HelperBuildFailed, MicrophoneDenied
from voice_duo.captions import CaptionStream
from voice_duo.config import Settings, user_settings
from voice_duo.keys import NoKey, get_key, next_free_key, paid_keys, problem_kind, scrub
from voice_duo.orchestrator import ApprovalMode, Orchestrator, WorkStart
from voice_duo.pi_voice import PiVoiceLoop
from voice_duo.registry import TaskRegistry
from voice_duo.speaker import GeminiSpeaker
from voice_duo.talker import GeminiLiveTalker
from voice_duo.trace import TraceLog
from voice_duo.vocabulary import Vocabulary
from voice_duo.view import Status
from voice_duo.voice_loop import VoiceLoop
from voice_duo.worker import (
    AssistantPartial,
    AssistantText,
    RunStarted,
    Settled,
    ToolFinished,
    ToolStarted,
    UIRequest,
    WorkerEvent,
    summarize_tool,
)


class Wire:
    """Writes protocol events to stdout as JSON lines."""

    def __init__(self) -> None:
        self._out = sys.stdout

    def send(self, event: str, /, **data: Any) -> None:  # positional only: `data` may have any name, e.g. "kind"
        self._out.write(json.dumps({"type": event, **data}) + "\n")
        self._out.flush()


@dataclass
class ExtensionWorker:
    """The worker is the user's Pi session; the extension relays commands to it and its events back."""

    wire: Wire
    _events: asyncio.Queue[WorkerEvent] = field(default_factory=asyncio.Queue)

    async def start(self) -> None:
        return None

    async def prompt(self, text: str) -> str:
        self.wire.send("worker_prompt", text=text, mode="start")
        return "started"

    async def steer(self, text: str) -> None:
        self.wire.send("worker_prompt", text=text, mode="steer")

    async def abort(self) -> None:
        self.wire.send("worker_abort")

    async def respond_ui(self, request_id: str, response: dict[str, Any]) -> None:
        self.wire.send("answer_ui", request_id=request_id, response=response)

    async def events(self) -> AsyncIterator[WorkerEvent]:
        while True:
            yield await self._events.get()

    async def close(self) -> None:
        return None

    def feed(self, message: dict[str, Any]) -> None:
        """A worker event or question forwarded by the extension."""
        if message.get("type") == "ui_request":
            self._events.put_nowait(UIRequest(str(message.get("request_id")), str(message.get("method", "confirm")),
                                              message))
            return
        event = message.get("event")
        if event == "run_start":
            self._events.put_nowait(RunStarted())
        elif event == "tool_start":
            name = str(message.get("name", "tool"))
            self._events.put_nowait(ToolStarted(str(message.get("call_id")), name,
                                                summarize_tool(name, message.get("args") or {})))
        elif event == "tool_end":
            self._events.put_nowait(ToolFinished(str(message.get("call_id")), str(message.get("name", "tool")),
                                                 bool(message.get("is_error")), message.get("duration_ms"),
                                                 str(message.get("output_tail", ""))))
        elif event == "assistant_text" and message.get("text"):
            self._events.put_nowait(AssistantText(str(message["text"]), int(message.get("msg") or 0)))
        elif event == "assistant_partial" and message.get("text"):
            self._events.put_nowait(AssistantPartial(str(message["text"]), int(message.get("msg") or 0)))
        elif event == "settled":
            self._events.put_nowait(Settled(bool(message.get("aborted"))))


@dataclass
class SidecarView:
    """Reports what the voice loop would show as protocol events."""

    wire: Wire
    orchestrator: Orchestrator | None = None

    def agent_text(self, text: str) -> None:
        self.wire.send("agent_text", text=text)

    def key_switched(self, kind: str, old: int, new: int, repeat: bool, key_id: str) -> None:
        """Another key took over; `repeat`: the user was talking, and those words may be lost."""
        self.wire.send("key_switched", kind=kind, old=old, new=new, tier=f"key {new}", repeat=repeat, key_id=key_id)

    def key_problem(self, kind: str, slot: int, tried: set[int]) -> None:
        """The last free key reached its limit ("limit") or was rejected ("invalid"); `paid` keys can be offered."""
        self.wire.send("key_problem", kind=kind, slot=slot, paid=[{"slot": k.slot, "id": k.id} for k in paid_keys(tried)])

    def agent_done(self) -> None:
        """The answer (one or more lines spoken back to back) has finished playing."""
        self.wire.send("agent_done")

    def agent_progress(self, words: int) -> None:
        """How many words of the line being spoken have been heard (for highlighting as it plays)."""
        self.wire.send("agent_progress", words=words)

    def agent_cut(self, heard: str, unheard: str = "", by: str = "", note: str = "") -> None:
        """The reply stopped before its end; `note` is for Pi, if the next message is typed."""
        self.wire.send("agent_cut", heard=heard, unheard=unheard, by=by, note=note)

    def user_live(self, text: str) -> None:
        self.wire.send("user_live", text=text)

    def user_final(self, text: str) -> None:
        self.wire.send("user_said", text=text)

    def note(self, text: str) -> None:
        self.wire.send("note", text=text)

    def status(self, status: Status) -> None:
        orchestrator = self.orchestrator
        self.wire.send(
            "state", listening=status.listening, speaking=status.speaking, muted=status.muted,
            recording=status.recording, turn_mode=status.turn_mode, thinking=status.thinking,
            captions=status.captions, tier=status.tier, model=status.model, paid_cost=round(status.paid_cost, 4),
            approvals=orchestrator.approval_mode.value if orchestrator else status.approvals,
            work_start=orchestrator.work_start.value if orchestrator else None,
        )

    def tasks_changed(self, registry: TaskRegistry) -> None:
        pending = [q.speakable() for q in self.orchestrator.pending.values()] if self.orchestrator else []
        self.wire.send("tasks", tasks=[registry.snapshot(t) for t in registry.tasks.values()], pending=pending)


async def _read_commands(loop: VoiceLoop, worker: ExtensionWorker, wire: Wire) -> None:
    reader = asyncio.StreamReader(limit=4 * 1024 * 1024)
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    orchestrator = loop.orchestrator
    assert orchestrator is not None
    while True:
        line = await reader.readline()
        if not line:
            loop.stop("extension closed")
            return
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = message.get("type")
        try:
            match kind:
                case "start":
                    await loop.start_listening()
                case "stop":
                    await loop.stop_listening()
                case "toggle":
                    await loop.toggle_listening()
                case "talk":  # the talk button in tap mode: start recording, or send
                    await loop.press_talk()
                case "mute" | "unmute":
                    await loop.handle_input(f"/{kind}")
                case "quit":
                    loop.stop("quit")
                    return
                case "text":
                    await loop.handle_input(str(message.get("text", "")))
                case "correct":
                    await loop.correct_last(str(message.get("text", "")))
                case "typed":
                    orchestrator.external_task(str(message.get("text", "")))
                    with contextlib.suppress(Exception):
                        await loop.talker.add_context(  # type: ignore[attr-defined]
                            f"[The user typed this directly to the worker: {message.get('text', '')!r}. It is working "
                            "on it; the result will come to you. Do not reply now.]")
                case "word":
                    loop.add_words(str(message.get("text", "")).split())
                case "answer_key":
                    question = orchestrator.pending.get(str(message.get("request_id", ""))) or orchestrator.oldest_pending
                    if question is not None:
                        result = await orchestrator.answer_request(question.id, str(message.get("answer", "")),
                                                                   by_voice=False)
                        with contextlib.suppress(Exception):
                            await loop.talker.send_text(f"[The user answered the pending question by key: {result}]")
                case "settings":
                    if message.get("approvals") in {m.value for m in ApprovalMode}:
                        orchestrator.approval_mode = ApprovalMode(message["approvals"])
                    if message.get("work_start") in {m.value for m in WorkStart}:
                        orchestrator.work_start = WorkStart(message["work_start"])
                        with contextlib.suppress(Exception):
                            await loop.talker.set_work_start(message["work_start"])  # type: ignore[attr-defined]
                    if "captions" in message and loop.captions is not None:
                        await loop.captions.set_enabled(bool(message["captions"]))
                    loop._push_status()
                case "worker_event" | "ui_request":
                    worker.feed(message)
        except Exception as error:  # report and keep going
            wire.send("error", message=f"{kind}: {scrub(repr(error))}")


async def _send_levels(loop: VoiceLoop, wire: Wire) -> None:
    while True:
        await asyncio.sleep(0.1)
        if loop.listening:
            wire.send("level", mic=round(loop.mic_level, 2), speaker=round(loop.current_speaker_level(), 2))


async def run_sidecar(settings: Settings, workdir: Path, autostart: bool) -> int:
    """Pi is the only brain: every word the user hears is Pi's (see pi_voice.py)."""
    return await run_pi_sidecar(settings, workdir, autostart)


# --- Pi-voice mode: Pi writes every word, Gemini Live only speaks --------------------------------------------------


async def _read_pi_commands(loop: PiVoiceLoop, worker: ExtensionWorker, wire: Wire) -> None:
    reader = asyncio.StreamReader(limit=4 * 1024 * 1024)
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    while True:
        line = await reader.readline()
        if not line:
            loop.stop("extension closed")
            return
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = message.get("type")
        try:
            match kind:
                case "start":
                    await loop.start_listening()
                case "stop":
                    await loop.stop_listening()
                case "toggle":
                    await loop.toggle_listening()
                case "talk":  # the talk button: tap mode records or sends; hands-free toggles listening
                    await loop.press_talk()
                case "mute" | "unmute":
                    await loop.set_muted(kind == "mute")
                case "quit":
                    loop.stop("quit")
                    return
                case "text":
                    if str(message.get("text", "")).strip() == "/hush":
                        await loop.hush()
                case "answer_key":
                    await loop.answer_key(str(message.get("answer", "")), message.get("request_id"))
                case "settings":
                    if message.get("approvals") in {m.value for m in ApprovalMode}:
                        loop.approval_mode = ApprovalMode(message["approvals"])
                    if "cue" in message:
                        loop.cue = bool(message["cue"])
                    if "highlight_delay_ms" in message:
                        loop.highlight_delay_ms = int(message["highlight_delay_ms"])
                    loop._push_status()
                case "worker_event" | "ui_request":
                    worker.feed(message)
                case "ui_expired":
                    loop.expire(str(message.get("request_id", "")))
                case "word":
                    loop.add_words([str(message.get("text", ""))])
                case "correct":
                    loop.correct(str(message.get("heard", "")), str(message.get("text", "")))
                case "typed":
                    loop.typed()
                case _:
                    pass
        except Exception as error:
            wire.send("error", message=f"{kind}: {scrub(repr(error))}")


async def _send_pi_levels(loop: PiVoiceLoop, wire: Wire) -> None:
    while True:
        await asyncio.sleep(0.1)
        if loop.listening:
            wire.send("level", mic=round(loop.mic_level, 2), speaker=round(loop.current_speaker_level(), 2))


async def run_pi_sidecar(settings: Settings, workdir: Path, autostart: bool) -> int:
    wire = Wire()
    try:
        key = get_key(settings.key_slot, settings.key_id)
    except NoKey:
        wire.send("no_key", slot=settings.key_slot)
        return 0
    if key.paid and key.id not in settings.allow_paid:
        wire.send("paid_key", slot=key.slot, id=key.id)  # the extension asks, then starts again with --allow-paid
        return 0
    settings = replace(settings, key_slot=key.slot)
    api_key, tier = key.value, f"key {key.slot}"
    vocabulary = Vocabulary.build(workdir)
    speaker = GeminiSpeaker(api_key=api_key, model=settings.speaker_model, voice=settings.speaker_voice)
    captions = CaptionStream(api_key=api_key, vocabulary=list(vocabulary.terms), language=settings.language,
                             speech_events=True)
    bridge = AudioBridge(voice_processing=settings.voice_processing)
    trace = TraceLog(save=user_settings().get("logs") is True)
    worker = ExtensionWorker(wire)
    view = SidecarView(wire)
    loop = PiVoiceLoop(settings=settings, speaker=speaker, captions=captions, bridge=bridge, worker=worker,
                       trace=trace, view=view, project=workdir.name, approval_mode=ApprovalMode(settings.approvals),
                       cue=user_settings().get("cue", True) is not False, turn_mode=settings.turn_mode, vocabulary=vocabulary,
                       # From a paid key, never move to a free one by itself: Google may train on what free keys send.
                       next_key=(lambda tried: None) if key.paid else next_free_key,
                       highlight_delay_ms=int(user_settings().get("highlight_delay_ms", 0)))
    loop.publish_questions = lambda pending: wire.send("tasks", tasks=[], pending=pending)
    captions.on_error = lambda error: loop.connection_problem(error) if problem_kind(error) else None
    try:
        wire.send("note", text="opening the microphone (the first time also builds a small audio helper)…")
        await bridge.start(on_wait=lambda: wire.send("ask_microphone"))
    except (MicrophoneDenied, HelperBuildFailed, TimeoutError) as error:
        if isinstance(error, MicrophoneDenied):
            problem = ("your terminal app may not use the microphone. Allow it under System Settings > Privacy & Security > "
                       "Microphone, restart the terminal, then type /voice on")
        elif isinstance(error, HelperBuildFailed):
            problem = f"{error}, then try /voice on again"
        else:
            problem = f"{error}. Try /voice on again"
        wire.send("start_failed", message=problem)
        await bridge.close()
        return 0
    trace.write("start", mode="sidecar", brain="pi", model=settings.speaker_model, tier=tier, workdir=str(workdir))
    wire.send("ready", key_id=key.id, model=settings.speaker_model, tier=tier, approvals=settings.approvals, work_start="pi",
              vocabulary=len(vocabulary.terms))
    extra = [asyncio.create_task(_read_pi_commands(loop, worker, wire)),
             asyncio.create_task(_send_pi_levels(loop, wire))]
    reason = "error"
    try:
        if autostart:
            await loop.start_listening()
        running = asyncio.create_task(loop.run())
        if settings.record_now and settings.turn_mode == "tap":
            await asyncio.sleep(0)
            await loop.press_talk()  # the tap that started voice mode is already recording
        reason = await running
    finally:
        for task in extra:
            task.cancel()
        summary = loop.summary()
        await speaker.close()
        await captions.close()
        await bridge.close()
        trace.write("stop", reason=reason, **summary)
        trace.close()
        wire.send("stopped", reason=reason, summary=summary, trace=str(trace.path or ""))
    return 0
