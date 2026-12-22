"""Orchestrator: connects the talker's tools to the worker and the task registry, and decides when results reach
the talker (the update policy in docs/design.md section 3.3).

- start_task answers at once ("started") and sends the final result later on the same call, scheduled WHEN_IDLE.
- task_status, steer_task and cancel_task answer at once from the registry or the worker.
- Routine progress is not pushed to the talker; status questions read the registry instead.
- If the original call can no longer be answered (cancelled after a barge-in, or the session reconnected), the result
  is sent as a short text note instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from difflib import SequenceMatcher
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from voice_duo.activity import Activity
from voice_duo.registry import Task, TaskRegistry, TaskState
from voice_duo.talker import Scheduling, Talker, ToolCall
from voice_duo.trace import TraceLog
from voice_duo.worker import (
    RunStarted,
    Settled,
    ToolFinished,
    ToolStarted,
    UIRequest,
    Worker,
    WorkerEvent,
    WorkerExited,
)

Notify = Callable[[str], None]


class ApprovalMode(Enum):
    VOICE = "voice"  # allow or deny by voice or key
    KEY = "key"  # allow only by key (Enter); deny by voice or key
    AUTO = "auto"  # approvals are granted without asking (voice-duo answers the gate itself)


class WorkStart(Enum):
    """When the talker may start work."""

    AUTO = "auto"  # the voice agent forwards everything to the worker at once; the worker decides (default)
    CHATTY = "chatty"  # the voice agent acts on clear requests right away
    CONFIRMING = "confirming"  # restate the task and wait for the user's go-ahead (default)
    DICTATION = "dictation"  # never: the user's words go into the editor, and the user sends them


GO_AHEAD = re.compile(
    r"^\W*(yes|yeah|yep|yup|yea|yah|ya|sure|ok|okay|go|go ahead|do it|please do|start|sounds good|correct|right|"
    r"confirm|let'?s do it|let'?s go|go for it)\b", re.IGNORECASE)
CLEAR_NO = re.compile(r"^\W*(no|nope|nah|don'?t|do not|not yet|stop|cancel|never mind|wait)\b", re.IGNORECASE)
# A one-word reply that transcribers produce for a mumbled "yeah".
MISHEARD_YES = re.compile(r"^\W*(year|yay|yeh|yes+|yah+)\W*$", re.IGNORECASE)
# A yes counts only if the whole utterance is one: it starts with a yes, and goes on only with another yes, a courtesy, or
# the action that was asked about ("yes, commit it please"). Anything else ("yes, but...", "right, what does that do?",
# "correct the file", "yeah, skip it") is asked again.
_YES = (r"(?:yes|yeah|yep|yup|yea|yah|sure(?: thing)?|okay|ok|absolutely|definitely|of course|go ahead|go for it|do it|please do|"
        r"sounds good|let'?s do it|let'?s go|that'?s (?:fine|right|correct|ok|okay)|(?:correct|right|confirm|confirmed|approve|"
        r"approved|go)(?=[\s,.!]*(?:$|yes\b|yeah\b|go ahead\b|do it\b|please[\s.!]*$|thanks|thank you)))")
_COURTESY = r"(?:please|thanks|thank you|now|and)"
_VERBS = "commit|push|merge|delete|remove|install|publish|write|edit|change|discard|rewrite|run|open|close"
_ACTION = rf"(?P<verb>{_VERBS}) (?:it|that|this|them|all of (?:it|them)|the [a-z]+(?: request)?)"
_YES_START = re.compile(rf"(?:(?:um|uh|oh|well|hmm)[\s,.!]+)*{_YES}(?![\w'])", re.IGNORECASE)
_YES_MORE = re.compile(rf"[\s,.!]+(?:{_YES}|{_COURTESY}|{_ACTION})(?![\w'])", re.IGNORECASE)


def yes_or_no(text: str, asked: str = "") -> bool | None:
    """The user's answer to a yes/no question, or None if it is not clearly one. `asked` is the question (never the
    command itself): an action in the answer must be the one asked about, so "okay, delete it" is not a yes to a push."""
    if CLEAR_NO.match(text):
        return False
    text = text.strip().replace("\u2019", "'")
    match = _YES_START.match(text)
    while match is not None:
        rest = match.end()
        if not text[rest:].strip(" ,.!"):
            return True
        match = _YES_MORE.match(text, rest)
        if match is not None and match["verb"] and match["verb"].lower() not in re.findall(r"[a-z]+", asked.lower()):
            return None
    return None


@dataclass
class UserRequest:
    """A question from the worker to the user: an approval (yes/no), a choice among options, or free text."""

    id: str  # the worker's extension_ui_request id
    task_id: str
    kind: str  # "approval" (risky-action gate) | "yesno" | "choice" | "text"
    title: str  # e.g. "push to a remote" or "Which database?"
    detail: str = ""  # e.g. the shell command
    options: list[str] = field(default_factory=list)
    asked_at: float = field(default_factory=time.monotonic)
    line: str = ""  # how it is asked aloud

    def speakable(self) -> dict[str, Any]:
        data: dict[str, Any] = {"request_id": self.id, "kind": self.kind, "question": self.title}
        if self.detail:
            data["detail"] = self.detail
        if self.options:
            data["options"] = [f"{i}. {o}" for i, o in enumerate(self.options, 1)]
        return data


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "last": -1}
_CARDINALS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


_STOP = {"a", "an", "the", "it", "i", "we", "you", "should", "think", "let's", "lets", "go", "with", "to", "do", "be",
         "for", "of", "and", "or", "just", "please", "option", "one", "that", "this", "is", "would", "like", "want",
         "pick", "choose", "choosing", "i'm", "im", "use", "so", "yeah", "yes", "okay", "ok", "um", "uh", "hey"}
_CORRECTION = re.compile(r".*\b(?:sorry|i mean|no wait|wait no|actually|rather|scratch that)\b[,.]?\s*", re.I)


def _option_tokens(text: str) -> set[str]:
    """Content words, with CamelCase split ("ValueError" -> value, error) and a crude plural strip."""
    text = re.sub(r"([a-z])([A-Z][a-z])", r"\1 \2", text)  # ValueError -> Value Error; NaN stays
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOP}


def match_option(answer: str, options: list[str]) -> str | None:
    """Map a spoken or typed answer ("2", "the second one", "raise a value error") to one option, or None if unclear.

    A self-correction counts from its last part ("return... sorry, raise a value error" -> the raise option). Option
    names are matched by their words, so speech that splits or respells them ("value error" for ValueError) works.
    """
    text = answer.strip()
    if not text or not options:
        return None
    corrected = _CORRECTION.sub("", text)
    if corrected.strip():
        text = corrected
    lowered = text.lower()
    clean = [re.sub(r"^\s*\d+[.)]\s*", "", o) for o in options]  # "1. Raise ValueError" -> "Raise ValueError"
    tokens = re.findall(r"[a-z]+", lowered)
    ordinals = [_ORDINALS[w] for w in tokens if w in _ORDINALS]
    explicit = re.findall(r"\b(?:option|number)\s+(\d+|one|two|three|four|five|six)\b", lowered)
    explicit_n = [int(n) if n.isdigit() else _CARDINALS[n] for n in explicit]
    for picks in (explicit_n, ordinals):
        if len(set(picks)) == 1:
            index = picks[0] if picks[0] > 0 else len(options)
            if 1 <= index <= len(options):
                return options[index - 1]
    exact = [o for o, c in zip(options, clean) if c.lower() == lowered.strip(" .!?") or o.lower() == lowered.strip(" .!?")]
    if exact:
        return exact[0]
    # by the option's words
    said = _option_tokens(text)
    scores = [(len(said & _option_tokens(c)), o) for o, c in zip(options, clean)]
    ranked = sorted(scores, key=lambda x: -x[0])
    # One shared word is enough only in a short answer. Seen live: "let's run the tests first, and then we can work
    # on fixing these bugs" picked the option "Fix issues 1 and 2 (bugs)" through the word "bugs".
    needed = 1 if len(tokens) <= 6 else 2
    if ranked[0][0] >= needed and (len(ranked) == 1 or ranked[0][0] > ranked[1][0]):
        return ranked[0][1]
    # a bare number or "one"/"two" in a short answer
    if len(tokens) <= 4:
        numbers = [int(n) for n in re.findall(r"\b\d+\b", lowered)] + [_CARDINALS[w] for w in tokens if w in _CARDINALS]
        if len(set(numbers)) == 1 and 1 <= numbers[0] <= len(options):
            return options[numbers[0] - 1]
    return None


# Small talk the voice model handles itself, in auto mode; everything else goes to the worker. Scored on real,
# hand-labeled turns from past sessions (local tooling, not in the repo).
_LEAD = re.compile(r"^(?:(?:okay|ok|yeah|yes|so|now|alright|all right|and|oh|ah|um|uh|well|hey|hi|hello|actually|"
                   r"cool|great|awesome|right|hmm+|no)\b[\s,.!?]*)+", re.I)
_SOCIAL = re.compile(
    r"^(?:(?:hey|hi|hello|yo|thanks|thank you|cool|nice|great|ok|okay|got it|sounds good|alright|all right|mm-?hm|"
    r"oh|ah|aha|hmm+|mm+|i see|gotcha|makes sense|interesting|wow|that's good|that's great|good|"
    r"uh-?huh|yeah|yes|yep|no|nope|sure|right|perfect|awesome|bye|goodbye|see you|never ?mind)[\s,.!?]*)+$"
    r"|^(?:hey|hi|hello)?[\s,]*how(?:'s| is| are)\s+(?:it|you|things)(?:\s+going)?[\s,.!?]*$", re.I)
# Status of running work, answered from live data and progress notes.
_STATUS = re.compile(
    r"\b(?:what(?:'s| is) (?:running|going on|happening)|what(?:'s| is) the status|status update|how long|"
    r"how much longer|are you (?:still )?(?:busy|done|working)|is it (?:done|finished)|"
    r"(?:is|are) (?:it|they|the \w+(?: \w+)?) still (?:running|working|going)|"
    r"(?:any|active)\b.{0,25}\bjobs?\b|what are you (?:doing|working on)|how(?:'s| is) it going|"
    r"keep me (?:posted|updated)|(?:tell|let) me (?:know )?(?:when|once)\b.{0,50}\b(?:done|finished|back|ready))", re.I)
# About the conversation itself: hearing, repeating, mishearings, pausing or ending.
_META = re.compile(
    r"\b(?:can you hear me|are you there|you there|say that again|repeat that|come again|what did you (?:just )?say|"
    r"i didn't (?:say|speak)|i wasn't talking|let's (?:stop|pause|wait)\b|stop here|pause here|that's (?:all|it)\b|"
    r"we're done|it's (?:okay|fine)\b|never ?mind|talk (?:to you )?later|(?:we'll|i'll) wait)", re.I)
# Short commands to voice-duo itself; with more words after them ("stop, and commit it") they are requests.
_COMMAND = re.compile(r"^(?:stop|cancel|abort|pause|quiet|shh|be quiet|wait|hold on|go ahead|continue|keep going|"
                      r"carry on|go on)\b", re.I)
_REQUEST = re.compile(r"\b(?:start|run|fix|add|create|spin|commit|push|merge|delete|remove|rename|open|show|explain|"
                      r"review|implement|write|update|change|make|build|install|close|kill|tell me (?:what|about|how|why))"
                      r"\b", re.I)


@dataclass
class Utterance:
    """One update waiting to be spoken."""

    text: str
    ready_at: float = 0.0  # not before this time
    job_ended_at: float | None = None  # a job notice: skipped if the worker reports on its own after the job ended
    kind: str = "result"  # "result" | "notice" | "question" | "status"
    topic: str | None = None  # the task id or job name it is about
    urgent: bool = False  # may stop voice-duo mid-reply (at a sentence end) instead of waiting for it to finish


CUT_NOTE = ("You were stopped mid-reply for a more important update. The user heard: {heard!r}. They did NOT hear: "
            "{unheard!r}. Open with a short natural transition (\"Oh, actually,\" or \"Wait, something just came "
            "in:\"), give the update, then say the part they did not hear only if it still matters, briefly; "
            "otherwise drop it.")


# Background jobs that are plumbing, not work the user asked for: a wait for a helper agent's mail.
INTERNAL_JOB = re.compile(r"wait-for\b|agent-message|read-agent-messages|\bwait[-_](report|mail|reply|agent)", re.I)


def is_conversational(text: str) -> bool:
    """Greetings, thanks, backchannels, status, short commands and talk about the conversation itself: the talker
    handles these. Anything else, in auto mode, belongs to the worker."""
    text = text.strip()
    if len(re.findall(r"\w+", text)) <= 1 or _SOCIAL.search(text):
        return True
    rest = _LEAD.sub("", text)  # "Okay, stop." is "stop."
    if not rest or _SOCIAL.search(rest):
        return True
    if _COMMAND.match(rest):
        return len(re.findall(r"\w+", rest)) <= 3
    asks_work = bool(_REQUEST.search(rest))
    if _STATUS.search(rest) and (text.endswith("?") or not asks_work):
        return True
    return bool(_META.search(rest)) and not asks_work


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


@dataclass
class Orchestrator:
    worker: Worker
    registry: TaskRegistry
    talker: Talker
    trace: TraceLog
    notify: Notify = print  # one-line updates for the screen
    on_change: Callable[[], None] = lambda: None  # the task registry changed (for the task board)
    normalize: Callable[[str], str] = lambda text: text  # snaps spoken project names to their spelling
    # Called just before voice-duo itself asks the talker to speak (a result, a question, an update, a notice), so the
    # response gate lets that reply through instead of judging it as an answer to the user's last words.
    on_speech_request: Callable[[], None] = lambda: None
    activity: Activity = field(default_factory=Activity)
    is_idle: Callable[[], bool] = lambda: True  # nobody is speaking (set by the voice loop)
    user_speaking: Callable[[], bool] = lambda: False  # the user is mid-turn (set by the voice loop)
    updates: str = "quiet"  # "quiet": one update on long waits · "periodic": every update_interval seconds
    update_interval: float = 30.0
    long_wait_seconds: float = 20.0
    ack_after_seconds: float = 2.0
    auto_ack_after_seconds: float = 0.7  # auto mode: if the talker said nothing this long after a handoff, ask it to
    last_agent_audio: float = 0.0  # set by the voice loop for every chunk of the talker's audio
    _forwarded_at: float = 0.0
    _last_tool_call_at: float = 0.0
    _turn_start_audio: list[float] = field(default_factory=list)
    forward_grace_seconds: float = 1.2  # auto: if the talker has not routed a substantive turn by then, code does
    _last_progress: tuple[Any, ...] | None = None
    _progress_at: float = 0.0
    _confirm_asked_at: float | None = None  # when the talker last had to ask "should I go ahead?"
    _acked: set[str] = field(default_factory=set)  # task ids that got their "working" note
    _updated_at: dict[str, float] = field(default_factory=dict)  # task id -> time of the last spoken update
    # Things to tell the user unprompted (worker results, job notices), spoken one reply at a time when nobody is
    # talking. Seen live: sending a second update while the first was being spoken cut the first one off mid-sentence.
    _say_queue: list[Utterance] = field(default_factory=list)
    _last_said_at: float = 0.0  # when the last queued update was handed to the talker
    _last_unprompted_at: float = 0.0  # when the worker last started reporting on its own
    # What voice-duo is saying right now, as far as the orchestrator asked for it: (kind, topic). An update about the same
    # topic that supersedes it (a result after a "still running" status) may cut it short.
    _speaking_about: tuple[str, str | None] = ("reply", None)
    _cutting: bool = False
    agent_speaking: Callable[[], bool] = lambda: False  # voice-duo's audio is playing (set by the voice loop)
    # Stop voice-duo's reply at the end of the sentence being heard; returns (heard, not heard) or None (set by the voice loop)
    cut_speech: Callable[[], Awaitable[tuple[str, str] | None]] | None = None
    approval_mode: ApprovalMode = ApprovalMode.KEY
    work_start: WorkStart = WorkStart.AUTO
    pending: dict[str, UserRequest] = field(default_factory=dict)
    # What the user actually said (time, text), from the talker's and the captions' transcripts. Spoken answers are
    # decided from these words, never from the talker's claim about what the user said.
    _user_speech: list[tuple[float, str]] = field(default_factory=list)
    _task_calls: dict[str, str] = field(default_factory=dict)  # task id -> start_task call id still answerable
    _dead_calls: set[str] = field(default_factory=set)
    _background: set[asyncio.Task[None]] = field(default_factory=set)

    # --- talker -> worker -----------------------------------------------------------------------------------

    def handle_tool_call(self, call: ToolCall) -> None:
        """Called for each tool call from the talker; never blocks the talker's event loop."""
        if call.name in {"start_task", "steer_task", "cancel_task", "answer_request"}:
            self._last_tool_call_at = time.monotonic()  # the talker routed the turn itself
        task = asyncio.create_task(self._handle(call))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def calls_cancelled(self, call_ids: tuple[str, ...]) -> None:
        self._dead_calls.update(call_ids)

    async def _handle(self, call: ToolCall) -> None:
        self.trace.write("tool_call", name=call.name, args=call.args, call_id=call.call_id)
        try:
            match call.name:
                case "start_task":
                    await self._start_task(call)
                case "task_status":
                    await self._reply(call, self._status(call.args.get("task_id")))
                case "steer_task":
                    await self._reply(call, await self._steer(self.normalize(str(call.args.get("instruction", "")))))
                case "cancel_task":
                    result = await self._cancel()
                    if result.get("status") == "no running task" and self.work_start is not WorkStart.DICTATION:
                        result = await self._forward_stop()
                    await self._reply(call, result)
                case "whats_running":
                    active = self.registry.active
                    await self._reply(call, {**self.activity.snapshot(),
                                             "task": self.registry.snapshot(active) if active else None})
                case "set_updates":
                    mode = str(call.args.get("mode", "quiet"))
                    self.updates = "periodic" if mode == "periodic" else "quiet"
                    if call.args.get("interval_seconds"):
                        self.update_interval = max(10.0, float(call.args["interval_seconds"]))
                    self.trace.write("updates", mode=self.updates, interval=self.update_interval)
                    await self._reply(call, {"status": "ok", "updates": self.updates,
                                             "interval_seconds": self.update_interval})
                case "answer_request":
                    await self._reply(call, await self.answer_request(
                        str(call.args.get("request_id", "")), str(call.args.get("answer", "")), by_voice=True))
                case _:
                    await self._reply(call, {"error": f"unknown tool {call.name}"})
        except Exception as error:  # report, never crash the loop
            self.trace.write("tool_error", name=call.name, error=repr(error))
            with contextlib.suppress(Exception):
                await self._reply(call, {"error": str(error)})

    async def _reply(self, call: ToolCall, response: dict[str, Any], scheduling: Scheduling | None = None,
                     will_continue: bool | None = None) -> None:
        self.trace.write("tool_response", name=call.name, call_id=call.call_id, response=response,
                         scheduling=scheduling.value if scheduling else None, will_continue=will_continue)
        await self.talker.send_tool_response(call.call_id, call.name, response, scheduling, will_continue)

    def _user_gave_go_ahead(self) -> bool:
        """True if the user said a go-ahead ("yes", "go ahead") since the talker last asked for confirmation.

        Looks at everything said since the question, not only the last utterance: a late caption of the previous
        sentence can arrive after the "yes".
        """
        if self._confirm_asked_at is None:
            return False
        return any(yes_or_no(text) or MISHEARD_YES.match(text)
                   for at, text in self._user_speech if at >= self._confirm_asked_at)

    async def _start_task(self, call: ToolCall) -> None:
        request = self.normalize(str(call.args.get("request", "")).strip())
        if self.work_start is WorkStart.DICTATION:
            await self._reply(call, {"status": "not_started", "note": "Dictation mode: the user sends work "
                                                                       "themselves. Do not start tasks."},
                              scheduling=Scheduling.WHEN_IDLE)
            return
        if self.work_start is WorkStart.CONFIRMING and not self._user_gave_go_ahead():
            if self._confirm_asked_at is not None and not self._spoken_since(self._confirm_asked_at):
                # Already asked and the user has not spoken since: do not ask again, and do not loop.
                self.trace.write("start_waiting_for_user", request=request)
                await self._reply(call, {"status": "waiting_for_user",
                                         "note": "You already asked. Wait silently for the user's answer; do not "
                                                 "call start_task again until they speak."},
                                  scheduling=Scheduling.SILENT)
                return
            self._confirm_asked_at = time.monotonic()
            self.trace.write("start_needs_confirmation", request=request)
            await self._reply(call, {"status": "needs_confirmation",
                                     "note": "Confirming mode: restate the task in one short sentence and ask the "
                                             "user whether to go ahead. Call start_task again only after they say "
                                             "yes."},
                              scheduling=Scheduling.WHEN_IDLE)
            return
        self._confirm_asked_at = None
        if (self.work_start is WorkStart.AUTO and self._user_speech
                and self._forwarded_at >= self._user_speech[-1][0]):
            # Seen live: the talker called start_task twice for one turn (or after the code had passed it on), so
            # Pi got the request twice and the user heard "Let me review the report." twice.
            self.trace.write("start_duplicate", request=request)
            await self._reply(call, {"status": "already_passed_on",
                                     "note": "The worker already has this. Say nothing; its answer follows."},
                              scheduling=Scheduling.SILENT)
            return
        active = self.registry.active
        if active is not None and self.work_start is WorkStart.AUTO and request:
            request = self._auto_request(request)
            await self.worker.prompt(request)  # Pi queues it as a follow-up and handles it after the current work
            active.request = f"{active.request}\nThen: {request}"
            self.trace.write("task_queued", task_id=active.id, request=request)
            self.notify(f"▸ queued for task {active.id}: {request}")
            self.on_change()
            await self._reply(call, {"status": "queued", "note": "The worker will do this right after its current "
                                     "step; one combined result follows. Acknowledge in two to five words (e.g. "
                                     "'Sure, after that.'). Never say you can only do one thing at a time."},
                              scheduling=Scheduling.WHEN_IDLE)
            return
        if active is not None:
            await self._reply(call, {"status": "busy", "active_task": self.registry.snapshot(active),
                                     "note": "One task at a time. Offer to steer or cancel the current task."},
                              scheduling=Scheduling.WHEN_IDLE)
            return
        if not request:
            await self._reply(call, {"error": "empty request"}, scheduling=Scheduling.WHEN_IDLE)
            return
        if self.work_start is WorkStart.AUTO:
            request = self._auto_request(request)
        task = self.registry.create(request)
        self._task_calls[task.id] = call.call_id
        disposition = await self.worker.prompt(request)
        self.notify(f"▸ task {task.id} started: {request}")
        self.on_change()
        self.trace.write("task_started", task_id=task.id, request=request, disposition=disposition)
        # SILENT: no "On it" yet. If the task is still running after ack_after_seconds, a "working" note asks for a
        # short acknowledgment (the wait tiers); quick tasks go straight to their result.
        await self._reply(call, {"task_id": task.id, "status": "started",
                                 "note": "Say nothing yet; a note or the result follows."},
                          scheduling=Scheduling.SILENT, will_continue=True)
        if self.work_start is WorkStart.AUTO:
            self._spawn(self._auto_ack(task.id, time.monotonic()))

    def _auto_request(self, talker_request: str) -> str:
        """Auto mode: the worker decides, so it gets the user's own words, not the talker's rewording.

        The talker has been seen to turn a remark ("the parser is kind of messy") into an order ("clean up the
        parser"). Everything the user said since the last handoff goes to the worker verbatim, with the talker's
        reading as a hint.
        """
        words = " ".join(self._current_turn())
        self._forwarded_at = time.monotonic()
        if not words:
            return talker_request
        if self.normalize(words).lower().strip(" .?!") == talker_request.lower().strip(" .?!"):
            return self.normalize(words)
        return (f"{self.normalize(words)}\n(The voice agent understood this as: {talker_request!r}. Go by the "
                "user's words: if they made a remark rather than a request, do not change anything; reply briefly "
                "or ask what they want.)")

    async def _auto_ack(self, task_id: str, handed_off: float) -> None:
        """Auto mode: the user should hear something right away. If the talker did not acknowledge the handoff on
        its own, ask it for a few words (the worker's answer can take many seconds)."""
        await asyncio.sleep(self.auto_ack_after_seconds)
        task = self.registry.get(task_id)
        call_id = self._task_calls.get(task_id)
        if (task is None or task.state is not TaskState.RUNNING or call_id is None or call_id in self._dead_calls
                or self.last_agent_audio >= self._last_user_turn(handed_off) or task_id in self._acked):
            self._acked.add(task_id)
            return
        self._acked.add(task_id)
        self.trace.write("ack_note", task_id=task_id, auto=True)
        self.on_speech_request()
        await self.talker.send_tool_response(
            call_id, "start_task", {"status": "working", "note": "Acknowledge in two to five natural words, like "
                                                                 "'Let me check.' Nothing more."},
            Scheduling.WHEN_IDLE, will_continue=True)

    def brain_turn(self, text: str) -> bool:
        """Auto mode: this turn is for the worker (the talker may only acknowledge it)."""
        return self.work_start is WorkStart.AUTO and not self.pending and not is_conversational(text)

    def _current_turn(self) -> list[str]:
        """The user's current turn: their latest utterances with no voice-duo speech in between, not yet forwarded.

        voice-duo's quick "Let me check." often starts before the talker's tool call, so "since voice-duo last spoke" alone would
        miss the request; what counts is whether voice-duo spoke between the user's utterances."""
        if not self._user_speech:
            return []
        n = len(self._user_speech)
        audio = self._turn_start_audio[-n:] if len(self._turn_start_audio) >= n else [0.0] * n
        turn: list[str] = []
        for i in range(n - 1, -1, -1):
            at, text = self._user_speech[i]
            if at <= self._forwarded_at:
                break
            turn.insert(0, text)
            if i > 0 and audio[i] > self._user_speech[i - 1][0]:
                break  # voice-duo spoke before this utterance: earlier ones were already answered
        return turn

    async def _ensure_forwarded(self, said_at: float, text: str) -> None:
        """Auto mode: Pi is the brain, so a substantive turn must reach it even if the talker answers by itself.

        Seen live: asked to "spin up a sub-agent", the talker replied "our system does not use sub-agents" from its
        own imagination, and the request never reached Pi."""
        if is_conversational(text):
            return
        await asyncio.sleep(self.forward_grace_seconds)
        for _ in range(50):  # the user may still be talking (a pause mid-sentence): wait for the whole turn
            if not self.user_speaking():
                break
            await asyncio.sleep(0.2)
        later = [t for at, t in self._user_speech if at > said_at]
        if any(not is_conversational(t) for t in later):
            return  # a later request continues this turn; its own check forwards the whole turn
        # (A later "Hello." or "okay" does not: seen live, it swallowed "So what are we doing today?".)
        if self._last_tool_call_at >= said_at - 0.5 or self._forwarded_at >= said_at or self.pending:
            return  # the talker routed it (or the user is answering a question)
        turn = self._current_turn()
        if turn and all(is_conversational(t) for t in turn):
            return  # seen live: a caption fragment "Okay, let's" became "Okay, let's stop here."
        words = " ".join(t for t in turn if not is_conversational(t)) or text
        self._forwarded_at = time.monotonic()
        active = self.registry.active
        if active is not None:
            await self.worker.prompt(words)
            active.request = f"{active.request}\nThen: {words}"
            self.trace.write("task_queued", task_id=active.id, request=words, by="code")
        else:
            task = self.registry.create(words)
            await self.worker.prompt(words)
            self.trace.write("task_started", task_id=task.id, request=words, by="code")
            self.notify(f"▸ task {task.id} started: {words}")
        self.on_change()
        with contextlib.suppress(Exception):
            await self.talker.add_context(  # type: ignore[attr-defined]
                f"[The user's words {words!r} went to the worker, which answers them; its answer follows. Do not "
                "answer this yourself, and never say what you or the worker can or cannot do. If you said something "
                "about it already, don't repeat it.]")

    def _last_user_turn(self, before: float) -> float:
        times = [at for at, _ in self._user_speech if at <= before + 0.5]
        return times[-1] if times else before

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _status(self, task_id: Any) -> dict[str, Any]:
        task = self.registry.get(str(task_id) if task_id else None)
        if task is None:
            return {"status": "no tasks yet"}
        return self.registry.snapshot(task)

    async def _steer(self, instruction: str) -> dict[str, Any]:
        task = self.registry.active
        if task is None:
            return {"status": "no running task"}
        await self.worker.steer(instruction)
        task.corrections.append(instruction)
        self.notify(f"  ↳ task {task.id} correction queued: {instruction}")
        self.trace.write("task_steered", task_id=task.id, instruction=instruction)
        return {"status": "queued", "task_id": task.id,
                "note": "The worker got it and will apply it after its current step. Acknowledge once, in two to "
                        "five natural words (e.g. 'Sure, after that.'), and say nothing more until the result."}

    async def _forward_stop(self) -> dict[str, Any]:
        """Nothing is running in the worker's turn, so the user means something else: background jobs, servers,
        processes. Only the worker can stop those: pass the user's words on."""
        recent = [text for at, text in self._user_speech if at > self.last_agent_audio]
        words = " ".join(recent) or (self._user_speech[-1][1] if self._user_speech else "Stop all background jobs.")
        task = self.registry.create(words)
        self._forwarded_at = time.monotonic()
        await self.worker.prompt(words)
        self.trace.write("stop_forwarded", task_id=task.id, request=words)
        self.notify(f"▸ task {task.id} started: {words}")
        self.on_change()
        return {"status": "forwarded_to_worker", "task_id": task.id,
                "note": "The worker is stopping it now; its result follows. Say two to four words (e.g. 'Stopping "
                        "it.'). Do not say it is stopped until the result says so."}

    async def _cancel(self) -> dict[str, Any]:
        task = self.registry.active
        if task is None:
            return {"status": "no running task"}
        task.cancel_requested = True
        self.on_change()
        self.notify(f"  ✕ cancelling task {task.id}")
        self.trace.write("task_cancel_requested", task_id=task.id)
        background = asyncio.create_task(self.worker.abort())  # can take a moment; answer the user now
        self._background.add(background)
        background.add_done_callback(self._background.discard)
        return {"status": "cancelling", "task_id": task.id}

    # --- worker -> registry -> talker -----------------------------------------------------------------------

    async def run(self) -> None:
        """Consume worker events and keep the user informed during long waits, for the lifetime of the session."""
        self.activity.finished_jobs_since_last_check()  # remember current job states; announce only changes
        ticker = asyncio.create_task(self._tick())
        try:
            async for event in self.worker.events():
                await self._on_worker_event(event)
        finally:
            ticker.cancel()

    async def _tick(self) -> None:
        jobs_checked = 0.0
        while True:
            await asyncio.sleep(0.5)
            with contextlib.suppress(Exception):
                await self._long_wait_update()
                if self.is_idle():
                    await self._progress_note()
                now = time.monotonic()
                if now - jobs_checked >= 2.0:
                    jobs_checked = now
                    for job in self.activity.finished_jobs_since_last_check():
                        if INTERNAL_JOB.search(f"{job.name} {getattr(job, 'command', '')}"):
                            continue  # waiting for a helper's mail etc.: the worker reports the content itself
                        outcome = "finished" if job.state == "succeeded" else f"ended: {job.state}"
                        exit_text = f", exit code {job.exit}" if job.exit not in (None, 0) else ""
                        self.notify(f"  ◆ background job {job.name} {outcome} ({job.elapsed:.0f}s{exit_text})")
                        # Pi is usually woken by the job's end and reports it itself; give it a few seconds, and
                        # speak this notice only if it does not (seen live: the job was announced twice).
                        self._say_queue.append(Utterance(
                            f"Background job '{job.name}' {outcome} after {job.elapsed:.0f} seconds{exit_text}. Say "
                            "that it finished, by what it is for. You do not know what it found: never guess "
                            "results; the worker reports them.", ready_at=now + 8.0, job_ended_at=now - 2.0,
                            kind="notice", topic=job.name, urgent=job.state not in ("succeeded", "running")))
                await self._flush_say_queue()

    async def _flush_say_queue(self) -> None:
        """Speak waiting updates when the conversation is quiet; several ready ones become one reply."""
        now = time.monotonic()
        self._say_queue = [u for u in self._say_queue
                           if u.job_ended_at is None or self._last_unprompted_at < u.job_ended_at]
        ready = [u for u in self._say_queue if u.ready_at <= now]
        if not ready:
            return
        cut: tuple[str, str] | None = None
        if not self.is_idle():
            urgent = [u for u in ready if u.urgent or self._supersedes(u)]
            if not urgent or not await self._may_cut():
                return  # wait for a quiet moment
            cut = await self._cut()
            if cut is None and not self.is_idle():
                return
        # The talker takes a moment to start speaking after a note: don't send the next one into that gap.
        elif now - self._last_said_at < 6.0 and self.last_agent_audio < self._last_said_at:
            return
        ready = [u for u in self._say_queue if u.ready_at <= time.monotonic()]
        for u in ready:
            self._say_queue.remove(u)
        if len(ready) == 1:
            note = ready[0].text
        else:
            note = ("Several updates arrived; tell the user in one natural reply, most important first: "
                    + " ".join(f"({i}) {u.text}" for i, u in enumerate(ready, 1)))
        if cut is not None:
            note = CUT_NOTE.format(heard=cut[0][-200:], unheard=cut[1][:400]) + " The update: " + note
        first = max(ready, key=lambda u: (u.urgent, u.kind == "result"))
        self._speaking_about = (first.kind, first.topic)
        self._last_said_at = time.monotonic()
        self.trace.write("proactive_notice", text=note, cut=cut is not None)
        self.on_speech_request()
        await self.talker.send_text(f"[{note}]")

    def _supersedes(self, update: Utterance) -> bool:
        """A result about what voice-duo is saying a status or notice about right now makes that speech outdated."""
        kind, topic = self._speaking_about
        return (update.kind == "result" and update.topic is not None and topic == update.topic
                and kind in {"status", "notice"})

    async def _may_cut(self) -> bool:
        """Only voice-duo's own speech is ever cut, never the user's, and one cut at a time."""
        return (self.cut_speech is not None and self.agent_speaking() and not self.user_speaking()
                and not self._cutting)

    async def _cut(self) -> tuple[str, str] | None:
        assert self.cut_speech is not None
        self._cutting = True
        try:
            cut = await self.cut_speech()
        finally:
            self._cutting = False
        if cut is not None:
            self.trace.write("cut_for_update", heard=cut[0], unheard=cut[1])
        return cut

    def external_task(self, request: str) -> None:
        """The user typed a request straight to the worker: track it like a task (no talker call to answer)."""
        self.note_user_speech(request)
        active = self.registry.active
        if active is not None and active.unprompted:  # Pi's run start can arrive before this message
            active.request, active.unprompted = request, False
        if self.registry.active is None:
            task = self.registry.create(request)
            self.trace.write("task_typed", task_id=task.id, request=request)
            self.on_change()

    async def _progress_note(self) -> None:
        """Keep the voice agent aware of what the worker is doing (silent context, at most every 5 s)."""
        task = self.registry.active
        if task is None or not hasattr(self.talker, "add_context"):
            return
        step = task.current_step() or (task.steps[-1] if task.steps else None)
        said = " ".join(task.last_text.split())[-200:]
        state = (task.id, len(task.steps), said)
        if state == self._last_progress or time.monotonic() - self._progress_at < 5.0:
            return
        self._last_progress, self._progress_at = state, time.monotonic()
        note = f"[Silent progress note, do not read it out: task {task.id} ({task.request!r}) has run " \
               f"{task.elapsed():.0f} s; current step: {step.summary if step else 'thinking'}"
        if said:
            note += f"; the worker just wrote: {said!r}"
        await self.talker.add_context(note + ".]")  # type: ignore[attr-defined]

    async def _long_wait_update(self) -> None:
        """Quiet mode: one short update once a task runs longer than long_wait_seconds. Periodic: every interval."""
        task = self.registry.active
        if task is None or task.state is not TaskState.RUNNING or not self.is_idle():
            return
        call_id = self._task_calls.get(task.id)
        if call_id is None or call_id in self._dead_calls:
            return
        if task.id not in self._acked:
            if self.work_start is WorkStart.AUTO:
                return  # _auto_ack handles it
            if self.work_start is WorkStart.CONFIRMING:
                self._acked.add(task.id)  # the "should I go ahead?" exchange already acknowledged it
            elif task.elapsed() >= self.ack_after_seconds:
                self._acked.add(task.id)
                self.trace.write("ack_note", task_id=task.id)
                self.on_speech_request()
                await self.talker.send_tool_response(
                    call_id, "start_task", {"status": "working", "note": "Acknowledge in two or three words, like "
                                                                         "'On it.' Nothing more."},
                    Scheduling.WHEN_IDLE, will_continue=True)
            return
        last = self._updated_at.get(task.id)
        due = (task.elapsed() >= self.long_wait_seconds and last is None) if self.updates == "quiet" else (
            time.monotonic() - (last or task.started) >= self.update_interval)
        if not due:
            return
        self._updated_at[task.id] = time.monotonic()
        update = {"status": "still_running", **self.registry.snapshot(task), "activity": self.activity.snapshot(),
                  "note": "Say in one short sentence that it is still working and what it is doing. Mention how "
                          "long it may take only if an estimate is given. Then stay quiet."}
        self.trace.write("long_wait_update", task_id=task.id, elapsed=round(task.elapsed()))
        self.on_speech_request()
        self._speaking_about = ("status", task.id)
        await self.talker.send_tool_response(call_id, "start_task", update, Scheduling.WHEN_IDLE, will_continue=True)

    # --- questions from the worker (approvals, choices, free text) ---------------------------------------------

    @property
    def oldest_pending(self) -> UserRequest | None:
        return next(iter(self.pending.values()), None)

    async def _ask_user(self, request: UIRequest) -> None:
        payload = request.payload
        task = self.registry.active
        task_id = task.id if task else ""
        title = str(payload.get("title", "")).strip()
        gate = request.method == "confirm" and title.startswith("Approve:")  # the risky-action gate
        if request.method == "confirm" and not gate:
            # A yes/no decision the worker asked for with ask_user; answered by voice or key in every mode.
            question = UserRequest(request.request_id, self.registry.active.id if self.registry.active else "",
                                   "yesno", title)
            await self._publish(question)
            return
        if gate and self.approval_mode is ApprovalMode.AUTO:
            await self.worker.respond_ui(request.request_id, {"confirmed": True})
            self.notify(f"  ✓ auto-approved: {title.removeprefix('Approve:').strip().rstrip('?')}")
            self.trace.write("user_request_auto_approved", title=title, detail=str(payload.get("message", "")))
            return
        if request.method == "confirm":
            action = title.removeprefix("Approve:").strip().rstrip("?").strip() or title
            question = UserRequest(request.request_id, task_id, "approval", action, str(payload.get("message", "")))
        elif request.method == "select":
            options = [str(o) for o in payload.get("options") or []]
            question = UserRequest(request.request_id, task_id, "choice", title, options=options)
        elif request.method in {"input", "editor"}:
            question = UserRequest(request.request_id, task_id, "text", title,
                                   str(payload.get("placeholder") or payload.get("prefill") or ""))
        else:
            await self.worker.respond_ui(request.request_id, {"cancelled": True})
            return
        await self._publish(question)

    async def _publish(self, question: UserRequest) -> None:
        """Make a question pending, show it, and ask the talker to put it to the user."""
        task = self.registry.tasks.get(question.task_id)
        task_id = question.task_id
        self.pending[question.id] = question
        if task is not None:
            task.state = TaskState.AWAITING_APPROVAL
        self.trace.write("user_request", **question.speakable(), mode=self.approval_mode.value)
        self.on_change()

        data = question.speakable()
        if question.kind == "approval":
            hard = self.approval_mode is not ApprovalMode.VOICE
            self.notify(f"⚠ approval needed: {question.title} · {question.detail} · "
                        + ("press Enter to allow, or say no" if hard else "say yes or no, or press Enter to allow"))
            data["how_to_answer"] = (
                "Explain the action briefly and give your recommendation. Approval needs a key press: tell the user "
                "to press Enter to allow it. If they say no, call answer_request with answer 'no'." if hard else
                "Explain the action briefly, give your recommendation, and ask yes or no. Then call answer_request.")
        elif question.kind == "yesno":
            self.notify(f"? {question.title} · say yes or no, or press Enter for yes")
            data["how_to_answer"] = "Ask the question as is, then call answer_request with yes or no."
        elif question.kind == "choice":
            listed = "  ".join(data["options"])
            self.notify(f"? {question.title} · {listed} · answer by voice or type a number")
            data["how_to_answer"] = ("Read the question and the numbered options (at most four at a time; offer the "
                                     "rest if there are more). Then call answer_request with the user's answer in "
                                     "their words or the option number. If it is unclear, ask again.")
        else:
            self.notify(f"? {question.title} · answer by voice or type it")
            data["how_to_answer"] = ("Ask the question. Spell back names, numbers or paths before you call "
                                     "answer_request with the answer.")

        call_id = self._task_calls.get(task_id)
        message = {"status": "question_for_user", **data}
        # A question from the worker is urgent: if voice-duo is talking, let the sentence being heard finish, then ask.
        if not self.is_idle() and await self._may_cut():
            cut = await self._cut()
            if cut is not None:
                message["you_were_cut_off"] = CUT_NOTE.format(heard=cut[0][-200:], unheard=cut[1][:400])
        self._speaking_about = ("question", question.id)
        if call_id is not None and call_id not in self._dead_calls:
            try:
                self.on_speech_request()
                await self.talker.send_tool_response(call_id, "start_task", message, Scheduling.INTERRUPT,
                                                     will_continue=True)
                return
            except Exception as error:
                self.trace.write("tool_response_failed", call_id=call_id, error=repr(error))
        self.on_speech_request()
        await self.talker.send_text(f"[The worker needs an answer before it can continue: {message}]")

    def note_user_speech(self, text: str) -> None:
        """Record a transcript of something the user said (call for every final user transcript).

        If a question is pending and the user clearly answered it, resolve it right away from their words: the
        talker has been seen to drop the user's "no" and to claim things were done that were not.
        """
        text = text.strip()
        if not text:
            return
        now = time.monotonic()
        self._speaking_about = ("reply", None)
        key = _words(text)
        for i in range(len(self._user_speech) - 1, -1, -1):
            at, previous = self._user_speech[i]
            if now - at > 6.0:
                break
            old_key = _words(previous)
            if key == old_key or key in old_key or SequenceMatcher(None, key, old_key).ratio() >= 0.8:
                return  # the same turn reported twice (captions and the talker's transcript)
            if old_key in key:
                self._user_speech[i] = (at, text)  # a fuller version of the same turn
                return
        self._user_speech.append((now, text))
        del self._user_speech[:-50]
        self._turn_start_audio.append(self.last_agent_audio)  # voice-duo's last speech before this utterance
        del self._turn_start_audio[:-50]
        if self.work_start is WorkStart.AUTO and not self.pending:
            self._spawn(self._ensure_forwarded(now, text))
        question = self.oldest_pending
        if question is not None and self._clear_answer(question, text):
            task = asyncio.create_task(self._resolve_from_speech(question))
            self._background.add(task)
            task.add_done_callback(self._background.discard)

    def _clear_answer(self, question: UserRequest, text: str) -> bool:
        if question.kind in {"approval", "yesno"}:
            return yes_or_no(text, question.title) is not None
        if question.kind == "choice":  # a long utterance is more likely a new request than an answer
            return len(re.findall(r"\w+", text)) <= 12 and match_option(text, question.options) is not None
        return False  # free text: the talker spells it back and confirms first

    async def _resolve_from_speech(self, question: UserRequest) -> None:
        if question.id not in self.pending:
            return
        result = await self.answer_request(question.id, "", by_voice=True)
        self.trace.write("resolved_from_speech", request_id=question.id, result=result)
        if result.get("status") == "answered":
            with contextlib.suppress(Exception):
                await self.talker.add_context(
                    f"[The user's answer was passed on: {result.get('result')}. The question is closed; do not call "
                    "answer_request for it. Acknowledge in at most two words.]")

    def _spoken_since(self, moment: float) -> str:
        return " ".join(text for at, text in self._user_speech if at >= moment)

    async def answer_request(self, request_id: str, answer: str, by_voice: bool) -> dict[str, Any]:
        """Answer a pending question. In key mode, approvals can be allowed only by key; denying is always fine.

        A spoken answer (by_voice) only counts if the user actually spoke after the question was asked, and the
        answer is read from the user's own words: the talker may misreport or invent it.
        """
        question = self.pending.get(request_id) or self.oldest_pending
        if question is None:
            return {"status": "nothing pending"}
        text = answer.strip()
        if by_voice:
            heard = self._spoken_since(question.asked_at)
            for _ in range(20):  # the user's transcript can arrive shortly after the talker's tool call
                if heard:
                    break
                await asyncio.sleep(0.1)
                heard = self._spoken_since(question.asked_at)
            if not heard:
                self.trace.write("answer_rejected", request_id=question.id, claimed=answer, reason="user silent")
                return {"status": "waiting_for_user",
                        "note": "The user has not answered yet, so nothing has happened: the question is still open "
                                "and the action has NOT been done. Never say it is done. Never answer for the user; "
                                "wait until they say it."}
            text = heard  # decide from what the user said, not from the talker's version
            latest = self._user_speech[-1][1] if self._user_speech else ""
            if question.kind == "choice" and match_option(latest, question.options) is not None:
                text = latest  # the latest utterance is the answer; earlier ones may be "say that again"
        text = text.strip()
        lowered = text.lower()
        if lowered in {"cancel", "skip", "none", "none of these"}:
            response: dict[str, Any] = {"cancelled": True}
            verdict = "skipped"
        elif question.kind == "yesno":
            yes = yes_or_no(text, question.title) is True
            response, verdict = {"confirmed": yes}, ("yes" if yes else "no")
        elif question.kind == "approval":
            allow = yes_or_no(text, question.title) is True or lowered == "allow"
            if allow and by_voice and self.approval_mode is not ApprovalMode.VOICE:
                return {"status": "needs_key_press", "note": "Ask the user to press Enter to allow it."}
            response, verdict = {"confirmed": allow}, ("allowed" if allow else "denied")
        elif question.kind == "choice":
            choice = match_option(text, question.options)
            if choice is None:
                return {"status": "unclear", "options": question.speakable()["options"],
                        "note": "Ask the user to pick one option."}
            response, verdict = {"value": choice}, f"chose {choice}"
        else:
            if not text:
                return {"status": "unclear", "note": "Ask again."}
            response, verdict = {"value": text}, f"answered {text}"
        await self.worker.respond_ui(question.id, response)
        del self.pending[question.id]
        task = self.registry.tasks.get(question.task_id)
        if task is not None and task.state is TaskState.AWAITING_APPROVAL and not self.pending:
            task.state = TaskState.RUNNING
        mark = "✕" if verdict in {"denied", "skipped", "no"} else "✓"
        self.notify(f"  {mark} {verdict}" + (" (by voice)" if by_voice else "") + f" · {question.title}")
        self.trace.write("user_request_answered", request_id=question.id, verdict=verdict, by_voice=by_voice)
        self.on_change()
        return {"status": "answered", "result": verdict}

    # --- worker events ----------------------------------------------------------------------------------------

    async def _on_worker_event(self, event: WorkerEvent) -> None:
        if isinstance(event, UIRequest):
            await self._ask_user(event)
            return
        match event:
            case RunStarted():
                self.activity.run_started()
                if self.registry.active is None:
                    # Pi woke up on its own (a background job or a helper agent's report): track the run so its
                    # answer reaches the user. Seen live: without this, the talker invented "all tests pass".
                    task = self.registry.create("(follow-up: the worker reports on earlier work)")
                    task.unprompted = True
                    self._last_unprompted_at = time.monotonic()
                    self.trace.write("task_unprompted", task_id=task.id)
            case ToolStarted(call_id=call_id, summary=summary):
                self.activity.tool_started(call_id, summary)
            case ToolFinished(call_id=call_id, is_error=is_error):
                self.activity.tool_finished(call_id, is_error)
            case Settled() | WorkerExited():
                self.activity.run_settled()
        finished = self.registry.apply(event)
        self.on_change()
        if isinstance(event, ToolStarted) and self.registry.active is not None:
            self.notify(f"  · task {self.registry.active.id}: {event.summary}")
            self.trace.write("task_step", task_id=self.registry.active.id, step=event.summary)
        if finished is not None:
            await self._deliver_result(finished)

    async def _deliver_result(self, task: Task) -> None:
        if task.unprompted and not task.last_text.strip():
            self.trace.write("task_unprompted_silent", task_id=task.id)  # nothing to tell the user
            return
        snapshot = self.registry.snapshot(task)
        mark = {"done": "✓", "cancelled": "✕"}.get(task.state.value, "!")
        self.notify(f"{mark} task {task.id} {task.state.value} ({task.elapsed():.0f}s): {task.result_summary(160)}")
        self.trace.write("task_finished", **snapshot)
        scheduling = Scheduling.SILENT if task.state is TaskState.CANCELLED else Scheduling.WHEN_IDLE
        call_id = self._task_calls.pop(task.id, None)
        if call_id is not None and call_id not in self._dead_calls:
            update = Utterance("", kind="result", topic=task.id, urgent=task.state is TaskState.FAILED)
            if (scheduling is not Scheduling.SILENT and not self.is_idle()
                    and (update.urgent or self._supersedes(update)) and await self._may_cut()):
                cut = await self._cut()
                if cut is not None:
                    snapshot = {**snapshot, "you_were_cut_off": CUT_NOTE.format(heard=cut[0][-200:],
                                                                                unheard=cut[1][:400])}
                    scheduling = Scheduling.INTERRUPT
            if scheduling is not Scheduling.SILENT:
                self._speaking_about = ("result", task.id)
            try:
                if scheduling is not Scheduling.SILENT:
                    self.on_speech_request()
                await self.talker.send_tool_response(call_id, "start_task", snapshot, scheduling, will_continue=False)
                self.trace.write("tool_response", name="start_task", call_id=call_id, response=snapshot,
                                 scheduling=scheduling.value, will_continue=False)
                return
            except Exception as error:
                self.trace.write("tool_response_failed", call_id=call_id, error=repr(error))
        if task.state is not TaskState.CANCELLED:
            # Fallback: the call can no longer be answered; tell the talker in a text note, when it is quiet.
            lead = ("The worker has news on earlier work (the user did not just ask)" if task.unprompted
                    else f"Task {task.id} finished ({task.state.value})")
            self._say_queue.append(Utterance(f"{lead}. Say the worker's answer to the user, nearly word for "
                                             "word: you may smooth the phrasing, but keep every item and fact and "
                                             "add nothing. If the user already heard part of it, say only what is "
                                             f"new. Answer: {snapshot.get('say', '')}",
                                             kind="result", topic=task.id,
                                             urgent=task.state is TaskState.FAILED))
            self.trace.write("result_queued", task_id=task.id)
            await self._flush_say_queue()
