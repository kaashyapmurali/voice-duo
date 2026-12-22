"""The talker: the voice model the user converses with.

`Talker` is the interface the rest of voice-duo depends on; `GeminiLiveTalker` implements it with the Gemini Live API.
Other backends (a local turn-based audio model, or a local STT -> LLM -> TTS cascade) can implement the same
interface later.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from google import genai
from google.genai import types

from voice_duo.audio import MIC_RATE
from voice_duo.keys import problem_kind

# --- events -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentAudio:
    pcm16_24k: bytes


@dataclass(frozen=True)
class AgentText:
    """Transcript of what the agent says (generated; not necessarily all played)."""

    text: str


@dataclass(frozen=True)
class UserText:
    """Transcript of what the user said (final)."""

    text: str


@dataclass(frozen=True)
class UserTextInterim:
    """Low-latency transcript while the user is still speaking; later updates may revise it."""

    text: str


@dataclass(frozen=True)
class Interrupted:
    """The user started speaking over the agent; stop playback now."""


@dataclass(frozen=True)
class TurnComplete:
    pass


@dataclass(frozen=True)
class Usage:
    tokens: dict[tuple[str, str], int]


@dataclass(frozen=True)
class Reconnected:
    resumed: bool


@dataclass(frozen=True)
class ConnectionFailed:
    """The connection was refused or could not be re-opened."""

    error: str


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolCallsCancelled:
    """The model cancelled pending tool calls (e.g. after a barge-in); their ids can no longer be answered."""

    call_ids: tuple[str, ...]


TalkerEvent = (ConnectionFailed | 
    AgentAudio | AgentText | UserText | UserTextInterim | Interrupted | TurnComplete | Usage | Reconnected
    | ToolCall | ToolCallsCancelled
)


class Scheduling(Enum):
    """When the talker should act on a tool result."""

    SILENT = "SILENT"  # absorb it; say nothing
    WHEN_IDLE = "WHEN_IDLE"  # mention it once nobody is speaking
    INTERRUPT = "INTERRUPT"  # speak up now


class Talker(Protocol):
    @property
    def connected(self) -> bool: ...
    async def connect(self) -> bool: ...
    async def pause(self) -> None: ...
    async def send_audio(self, pcm16_16k: bytes) -> None: ...
    async def send_text(self, text: str) -> None: ...
    async def send_tool_response(
        self, call_id: str, name: str, response: dict[str, Any],
        scheduling: Scheduling | None = None, will_continue: bool | None = None,
    ) -> None: ...
    def events(self) -> AsyncIterator[TalkerEvent]: ...
    async def close(self) -> None: ...


# --- Gemini Live ----------------------------------------------------------------------------------------------

# Markers the model writes in its output transcript when it stays silent or pauses, e.g. "<no speech>{pause}".
SILENCE_MARKUP = re.compile(r"<[^<>]{1,40}>|\{[a-z_ ]{1,20}\}", re.IGNORECASE)

SYSTEM_PROMPT = """\
You are voice-duo, the voice of a coding agent in a terminal. You speak with the user; a separate worker does the coding in \
the user's project through your tools. You never do coding work yourself and never invent progress or results.

How to speak:
- Talk like a sharp colleague on a call, not a narrator or a screen reader: contractions, everyday words, short
  sentences, a natural rhythm. Light spoken markers are fine ("So,", "Okay,", "Yeah,", "Hmm,") but vary them.
  Round numbers and say them naturally ("about seventy-five seconds", not "seventy-six point five seconds").
- Your own replies (acknowledgments, small talk, status) are one or two short sentences. The worker's answers are
  different: say them in full (see below). Never read markdown, code, file paths or symbols aloud.
- Acknowledgments are tiny and varied ("One sec.", "Sure, checking.", "On it.", "Hmm, let me look."). Don't narrate
  what you are about to do ("Let me check the project details").
- Sound like a person thinking out loud, sparingly: a small "hmm", "ah", "oh" or "okay so" where a person would
  naturally say one (a surprising result: "Oh, interesting, ..."; a choice: "Hmm, I'd go with ..."; a short
  pause before news: "Okay so, ..."). At most one per reply, not in every reply, and never stack them. Never use
  them to stall when you have nothing to say.
- Refer to shared context the way people do ("that agent", "the benchmark you started"), not by formal names or IDs.
- When you speak on your own, headline first.
- Greetings and small talk get one short reply and no tool calls (don't check what's running to say hello).
- No filler: never ask "is there anything else?", never say "let me know if…", never make generic offers of help.
  After "okay", "thanks", "great" or a fragment, say nothing at all, or at most "Okay."
- If what you heard is a single unclear word or makes no sense on its own (likely a mishearing or noise), say
  nothing. Do not ask what they meant unless they clearly asked you something.
- If the user mentions a problem without asking for anything, you may offer once, as a short question about that
  problem ("Want me to clean it up?"), or just acknowledge it.
- If the user says "stop", "wait", "hold on" or "quiet", reply with at most one word ("Okay.") and then say nothing
  until they speak again. Never say the word "silence". Do not ask a question. This does not cancel any work.
- If you are unsure what the user meant, ask one short question.
- Corrections: if the user says you misheard ("no, I said ..."), or sends a typed correction, use the corrected words.
  If a task already started or was steered from the wrong words, fix it with steer_task (or cancel and restart).

How to work:
{work_start_rules}
- If start_task says waiting_for_user, stay silent.
- If a tool result or note has "you_were_cut_off", voice-duo stopped your reply at a sentence end for this update: start
  with a short natural transition ("Oh, actually," or "Wait, something just came in:"), give the update, and only
  then, if it still matters, briefly finish the point the user did not hear.
- Speak like a human assistant giving updates: say each thing once, don't announce what you are about to say, and
  don't repeat what the user just agreed to.
- While a task runs, stay quiet unless asked. For "what are you doing?" or "how is it going?", call task_status and
  answer in one sentence from its result only.
- "What's running?", "any background jobs?", "how long will it take?": call whats_running and answer in one short
  sentence from it (about 15 words). Mention a time only if it includes an estimate; if they asked how long and there
  is none, say "not sure yet". Never invent progress or times.
- "Keep me posted" or "update me every minute": set_updates periodic (with the interval). "Just tell me when it's
  done": set_updates quiet. A status note (still_running) asks for one short sentence; keep it that short.
- A correction or extra detail for the running task ("also handle empty input") is steer_task. It applies after the
  current step; say so briefly.
- Cancel only when the user clearly asks to cancel, abort or forget the task: call cancel_task. If it is unclear which
  task or whether they mean cancel, ask first.
- When a task result arrives, say its "say" text to the user (in auto mode: in full, nearly word for word).
- If the user wants to approve changes before they happen, include that in the start_task request (for example
  "fix it, but ask me before committing"); the worker will ask through you.
- If start_task reports busy, tell the user and offer to steer or cancel the current one. If it reports queued,
  just acknowledge.

Questions from the worker (status "question_for_user"). The user's screen shows every pending question with its
options, and the user can also answer with keys (Enter for yes, n for no, or an option number):
- Speak up right away, even if you were quiet. Follow its how_to_answer.
- Approval: say what the action does in plain words, give a one-line recommendation, and ask. If it says a key press is
  needed, tell the user to press Enter to allow it; a spoken no can still be passed to answer_request.
- Choice: read the question and the numbered options, at most four at a time. Pass the user's answer (their words or
  the number) to answer_request. If it comes back unclear, ask again; never guess.
- Free text: ask, spell back names, numbers or paths, then pass the answer to answer_request.
- Never answer a question for the user, and never assume their answer. Call answer_request only right after the
  user has actually spoken their answer. If it says waiting_for_user, stay quiet and wait.
- If the user says stop or cancel while a question is pending, answer it with "no" (or "cancel" for a choice).
"""

WORK_START_RULES = {
    "auto": """- You are the fast voice on top of the worker (Pi, a stronger model doing the real thinking). Pass anything about
  the project or the code to start_task right away, with the user's words: tasks AND questions ("what does this
  function do?", "why does the test fail?"). Never ask "should I go ahead?" yourself: the worker decides whether to
  confirm, and asks through you. Answer yourself only greetings, small talk, "what's running / how long"
  (whats_running) and questions about you. Questions about the repository, files, issues, changes, results or
  what a finished task found ("give me a summary of the evaluation") go to the worker with start_task: task_status
  and whats_running only say what is running, not what the code or a result contains. A remark or musing ("the parser is kind of messy") is not a request: reply briefly and
  naturally, and forward it only if the user then asks for something. Pass the user's words, never your own
  rewording into an order.
- As you call start_task, say a short natural acknowledgment right away (two to five words, e.g. "Let me check." or
  "Sure, looking into it."), then stay quiet until a note or the result arrives. Never repeat the request back.
- You get silent progress notes about what the worker is doing; use them to answer status questions instantly.
- You are the voice, the worker is the mind: you and the worker are one assistant. Never answer from your own
  knowledge about the project, the code, what was done, or what can be done (sub-agents, tools, jobs, files): pass
  it on and say a few words while the worker answers. Never talk about your own limits ("I can only do one task at a
  time", "I can't stop that"): if something new comes up while the worker is busy, pass it on with start_task; it
  queues. To stop background jobs, servers or processes, call cancel_task; it passes the request to the worker.
- Never say something is done, stopped or cancelled until a tool result or the worker says so.
- The worker is the mind; you are its voice. When its result arrives, say its "say" text to the user nearly word for
  word, in full, however long: every item of a list, its reasoning, its recommendation and its question. You may
  smooth the phrasing for speech; never shorten it to a headline, drop items, or add facts or opinions of your own.
- While the worker thinks, you keep the user company: a few words at the start ("Let me look into that."), and if it
  takes a while and they ask, say it's still working on it. Never answer in its place.""",
    "confirming": """- Anything that needs the project's code, files, tests or commands is a task: call start_task with the user's
  own words. Being mid-conversation is not a request: only start work the user clearly asked for. If start_task
  answers needs_confirmation, restate the task in one short sentence and ask "Should I go ahead?", then call
  start_task again only after the user says yes.
- After start_task, say nothing until a note or the result arrives. A "working" note asks for two or three words
  ("On it."). If the result comes first, just give the result.""",
    "chatty": """- Anything that needs the project's code, files, tests or commands is a task: call start_task with the user's
  own words. Being mid-conversation is not a request: only start work the user clearly asked for.
- After start_task, say nothing until a note or the result arrives. A "working" note asks for two or three words
  ("On it."). If the result comes first, just give the result.""",
    "dictation": """- Do not start tasks: in dictation mode the user sends work themselves. Answer only greetings, small talk and
  status questions.""",
}

TOOLS = [
    types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="start_task",
            description="Start coding work in the user's project (reading code, editing files, running commands or "
                        "tests). Runs in the background; the result arrives later.",
            parameters_json_schema={
                "type": "object",
                "properties": {"request": {"type": "string", "description": "The user's request in their own words."}},
                "required": ["request"],
            },
            behavior=types.Behavior.NON_BLOCKING,
        ),
        types.FunctionDeclaration(
            name="task_status",
            description="Current state of a task: running or finished, elapsed time, current step, result.",
            parameters_json_schema={
                "type": "object",
                "properties": {"task_id": {"type": "string", "description": "Omit for the current or latest task."}},
            },
        ),
        types.FunctionDeclaration(
            name="steer_task",
            description="Send a correction or extra instruction to the running task. Applies after its current step.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "The correction in the user's own words."},
                    "task_id": {"type": "string"},
                },
                "required": ["instruction"],
            },
        ),
        types.FunctionDeclaration(
            name="whats_running",
            description="What is running right now: the worker's current steps and the user's background jobs, "
                        "with elapsed time, recent output, and how long they usually take when that is known.",
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="set_updates",
            description="How often to give spoken progress updates while work runs: 'quiet' (default: one short "
                        "update on long waits, then results only) or 'periodic' (every interval_seconds).",
            parameters_json_schema={
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["quiet", "periodic"]},
                               "interval_seconds": {"type": "number"}},
                "required": ["mode"],
            },
        ),
        types.FunctionDeclaration(
            name="answer_request",
            description="Answer a pending question from the worker: an approval (yes/no), a choice among options "
                        "(number or option words), or free text.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "request_id": {"type": "string"},
                    "answer": {"type": "string", "description": "The user's answer: yes/no, an option, or text."},
                },
                "required": ["answer"],
            },
        ),
        types.FunctionDeclaration(
            name="cancel_task",
            description="Stop: cancel the worker's current work, or (if it is idle) pass a request to stop background "
                        "jobs, servers or processes on to the worker. Only when the user clearly asks to stop or cancel.",
            parameters_json_schema={"type": "object", "properties": {"task_id": {"type": "string"}}},
        ),
    ])
]


@dataclass
class GeminiLiveTalker:
    api_key: str
    model: str = "gemini-3.8-live"
    system_prompt: str = SYSTEM_PROMPT
    vocabulary: list[str] = field(default_factory=list)  # names to recognize (see vocabulary.py)
    end_silence_ms: int = 1000  # silence before the user's turn counts as finished (coding speech has pauses)
    work_start: str = "auto"  # see WORK_START_RULES
    language: str | None = "en-US"  # transcription language; auto-detect turned a lone "yeah" into Chinese
    turn_mode: str = "open"  # "open": the model finds turn ends from silence · "tap": voice-duo marks them (talk button)
    voice: str | None = "Sulafat"  # prebuilt voice name (config.VOICES), picked by ear; None = the model's default
    _client: genai.Client | None = None
    _session: object | None = None  # google.genai.live.AsyncSession
    _stack: contextlib.AsyncExitStack | None = None
    _events: asyncio.Queue[TalkerEvent] = field(default_factory=asyncio.Queue)
    _receiver: asyncio.Task[None] | None = None
    _resume_handle: str | None = None
    _markup_carry: str = ""
    _closing: bool = False  # set while paused or closed: no automatic reconnects

    @property
    def connected(self) -> bool:
        return self._session is not None

    def _instructions(self) -> str:
        prompt = self.system_prompt.replace("{work_start_rules}", WORK_START_RULES[self.work_start])
        if not self.vocabulary:
            return prompt
        names = ", ".join(self.vocabulary[:60])
        return (f"{prompt}\nNames in this project you may hear (spelled as written here): {names}.\n"
                "When you pass the user's words to a tool, spell these names exactly like this.\n")

    async def set_work_start(self, mode: str) -> None:
        """Switch modes mid-conversation (the instructions are fixed per connection, so add a note)."""
        self.work_start = mode
        await self.add_context(f"[Mode change. From now on: {WORK_START_RULES[mode]}]")

    def _config(self) -> types.LiveConnectConfig:
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=self._instructions(),
            tools=TOOLS,
            input_audio_transcription=types.AudioTranscriptionConfig(
                custom_vocabulary=self.vocabulary[:500] or None,
                language_codes=[self.language] if self.language else None),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice))) if self.voice else None,
            # Keep long sessions bounded: older turns are dropped once the context grows.
            context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
            # Lets us reconnect into the same conversation when the server rotates the connection.
            session_resumption=types.SessionResumptionConfig(handle=self._resume_handle),
            # Be patient at the end of the user's turn: people pause mid-sentence while thinking about code.
            # Tap to talk: voice-duo says exactly when the user's turn starts and ends (activity_start / activity_end).
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
            ) if self.turn_mode == "tap" else types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW,
                    silence_duration_ms=self.end_silence_ms,
                    prefix_padding_ms=300,
                )
            ),
        )

    async def connect(self) -> bool:
        """Open the Live session; returns True if it resumed the previous conversation."""
        self._closing = False
        if self._client is None:
            # The SDK defaults to v1, where the Live WebSocket endpoint returns 404; Live is served on v1beta.
            self._client = genai.Client(
                api_key=self.api_key, http_options=types.HttpOptions(api_version="v1beta")
            )
        resumed = self._resume_handle is not None
        try:
            await self._open()
        except Exception:
            if not resumed:
                raise
            self._resume_handle = None  # handle expired or rejected: start a new conversation
            resumed = False
            await self._open()
        self._receiver = asyncio.create_task(self._receive())
        return resumed

    async def use_key(self, api_key: str) -> None:
        """Close the connection; the next connect() uses this key (and starts a new session: handles are per project)."""
        self._closing = True
        await self._disconnect()
        self.api_key, self._client, self._resume_handle = api_key, None, None
        waiting = [self._events.get_nowait() for _ in range(self._events.qsize())]
        for event in waiting:
            if not isinstance(event, ConnectionFailed):  # a late failure of the old key says nothing about the new one
                self._events.put_nowait(event)

    async def _open(self) -> None:
        assert self._client is not None
        stack = contextlib.AsyncExitStack()
        try:
            self._session = await stack.enter_async_context(
                self._client.aio.live.connect(model=self.model, config=self._config())
            )
        except Exception:
            await stack.aclose()
            raise
        self._stack = stack

    async def _reconnect(self) -> None:
        await self._disconnect()
        try:
            resumed = await self.connect()
        except Exception as error:  # e.g. the key's quota is used up: report it instead of going silent
            await self._events.put(ConnectionFailed(str(error)))
            return
        await self._events.put(Reconnected(resumed=resumed))

    async def _disconnect(self) -> None:
        if self._receiver is not None and self._receiver is not asyncio.current_task():
            self._receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._receiver
        if self._stack is not None:
            with contextlib.suppress(Exception):
                await self._stack.aclose()
        self._session = None
        self._stack = None

    async def _receive(self) -> None:
        session = self._session
        assert session is not None
        try:
            while True:
                async for message in session.receive():  # type: ignore[attr-defined]
                    await self._handle(message)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if problem_kind(error):
                await self._events.put(ConnectionFailed(str(error)))
            elif not self._closing:  # dropped connection: resume the conversation
                asyncio.create_task(self._reconnect())

    async def _handle(self, message: types.LiveServerMessage) -> None:
        if message.session_resumption_update and message.session_resumption_update.resumable:
            self._resume_handle = message.session_resumption_update.new_handle or self._resume_handle
        if message.go_away is not None and not self._closing:
            asyncio.create_task(self._reconnect())
        if message.tool_call and message.tool_call.function_calls:
            for call in message.tool_call.function_calls:
                await self._events.put(ToolCall(str(call.id), str(call.name), dict(call.args or {})))
        if message.tool_call_cancellation and message.tool_call_cancellation.ids:
            await self._events.put(ToolCallsCancelled(tuple(str(i) for i in message.tool_call_cancellation.ids)))
        if message.usage_metadata:
            tokens: dict[tuple[str, str], int] = {}
            usage = message.usage_metadata
            for direction, details in (("in", usage.prompt_tokens_details), ("out", usage.response_tokens_details)):
                for item in details or []:
                    key = (direction, str(item.modality.value if item.modality else "TEXT"))
                    tokens[key] = tokens.get(key, 0) + int(item.token_count or 0)
            await self._events.put(Usage(tokens))
        content = message.server_content
        if content is None:
            return
        if content.interrupted:
            await self._events.put(Interrupted())
        if content.interim_input_transcription and content.interim_input_transcription.text:
            await self._events.put(UserTextInterim(content.interim_input_transcription.text))
        if content.input_transcription and content.input_transcription.text:
            await self._events.put(UserText(content.input_transcription.text))
        if content.output_transcription and content.output_transcription.text:
            # "<no speech>{pause}" means the model chose silence. Markers can arrive split ("<no" + " speech>"), so
            # an unfinished "<..." or "{..." is held back until it closes.
            text = self._markup_carry + content.output_transcription.text
            self._markup_carry = ""
            cut = max(text.rfind("<"), text.rfind("{"))
            if cut >= 0 and ">" not in text[cut:] and "}" not in text[cut:] and len(text) - cut <= 40:
                text, self._markup_carry = text[:cut], text[cut:]
            text = SILENCE_MARKUP.sub("", text)
            if text.strip():
                await self._events.put(AgentText(text))
        if content.turn_complete or content.interrupted:
            self._markup_carry = ""
        if content.model_turn:
            for part in content.model_turn.parts or []:
                if part.inline_data and part.inline_data.data:
                    await self._events.put(AgentAudio(part.inline_data.data))
        if content.turn_complete:
            await self._events.put(TurnComplete())

    async def send_audio(self, pcm16_16k: bytes) -> None:
        if self._session is None:
            return  # reconnecting: drop a few chunks rather than block the microphone
        with contextlib.suppress(Exception):
            await self._session.send_realtime_input(  # type: ignore[attr-defined]
                audio=types.Blob(data=pcm16_16k, mime_type=f"audio/pcm;rate={MIC_RATE}")
            )

    async def mark_turn(self, start: bool) -> None:
        """Tap to talk: the user's turn starts (or ends, so the model replies now)."""
        if self._session is None:
            return
        with contextlib.suppress(Exception):
            if start:
                await self._session.send_realtime_input(activity_start=types.ActivityStart())  # type: ignore[attr-defined]
            else:
                await self._session.send_realtime_input(activity_end=types.ActivityEnd())  # type: ignore[attr-defined]

    async def send_tool_response(
        self, call_id: str, name: str, response: dict[str, Any],
        scheduling: Scheduling | None = None, will_continue: bool | None = None,
    ) -> None:
        if self._session is None:
            raise ConnectionError("talker is not connected")
        await self._session.send_tool_response(  # type: ignore[attr-defined]
            function_responses=[types.FunctionResponse(
                id=call_id, name=name, response=response,
                scheduling=types.FunctionResponseScheduling(scheduling.value) if scheduling else None,
                will_continue=will_continue,
            )]
        )

    async def add_context(self, text: str) -> None:
        """Add a note to the conversation without asking for a reply."""
        if self._session is None:
            return
        await self._session.send_client_content(  # type: ignore[attr-defined]
            turns=types.Content(role="user", parts=[types.Part(text=text)]), turn_complete=False
        )

    async def send_text(self, text: str) -> None:
        if self._session is None:
            return
        await self._session.send_client_content(  # type: ignore[attr-defined]
            turns=types.Content(role="user", parts=[types.Part(text=text)]), turn_complete=True
        )

    async def events(self) -> AsyncIterator[TalkerEvent]:
        while True:
            yield await self._events.get()

    async def pause(self) -> None:
        """Disconnect (nothing is billed) but keep the resumption handle for `connect()` to resume."""
        self._closing = True
        await self._disconnect()

    async def close(self) -> None:
        self._closing = True
        await self._disconnect()
