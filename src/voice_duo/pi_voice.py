"""Pi-voice mode: Pi writes every word the user hears; Gemini Live is only the voice.

    mic ──► Silero VAD + captions (local turn detection) ──► the user's turn ──► Pi (every turn)
                                                                                 │ its text, step by step
    speaker ◄── GeminiSpeaker (says Pi's words, nothing of its own) ◄────────────┘

- Turns: the caption stream's voice detector reports when speech starts and stops; a turn ends after a short grace
  period of silence once its final transcript is in. Nothing is routed or classified: every turn goes to Pi.
- Pi replies first (one or two sentences), then works, then gives its full answer; each assistant message is spoken
  as it arrives (its speakable part, see registry.spoken_part).
- Interruptions: real words from the user (not an echo of voice-duo's own voice, not a backchannel) while voice-duo speaks stop the
  audio at once. Pi's next prompt says what the user heard and did not hear.
- Questions from Pi (approvals, choices, yes/no) are spoken, and answered from the user's own words or by key.
- The only words not written by Pi: a fixed hold line when Pi is in the middle of a step and cannot answer yet, and
  short prompts when an answer to a question was unclear.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from voice_duo.captions import CaptionFinal, CaptionInterim, CaptionStream, LiveText, SpeechEnded, SpeechStarted
from voice_duo.config import LIVE_PRICE_PER_M, Settings, user_settings
from voice_duo.cues import heard_chime, thinking_pulse
from voice_duo.orchestrator import ApprovalMode, UserRequest, match_option, yes_or_no
from voice_duo.registry import spoken_part
from voice_duo.speaker import GeminiSpeaker
from voice_duo.speech_track import SpeechTrack, script_words_heard
from voice_duo.keys import Key, problem_kind, scrub
from voice_duo.talker import AgentAudio, AgentText, ConnectionFailed, Reconnected, TurnComplete, Usage
from voice_duo.trace import TraceLog
from voice_duo.view import Status, View
from voice_duo.vocabulary import Vocabulary, learned_from_correction
from voice_duo.voice_loop import looks_like_echo, pcm_level
from voice_duo.worker import (
    AssistantPartial,
    AssistantText,
    RunStarted,
    Settled,
    ToolStarted,
    UIRequest,
    Worker,
    WorkerExited,
)

SPEAKER_RATE = 24_000

ENTER_REMINDER = "To allow it, press Enter."
UNCLEAR_YES_NO, UNCLEAR_CHOICE = "Sorry, was that a yes or a no?", "Sorry, which one?"


class QuestionLine(str):
    """A spoken line that belongs to one question from Pi, and is only said while that question is open."""

    question_id: str

    def __new__(cls, text: str, question_id: str) -> "QuestionLine":
        line = super().__new__(cls, text)
        line.question_id = question_id
        return line


HOLD_LINE = "Hang on, I'm in the middle of something. I'll get back to you in a moment."
BACKCHANNEL = re.compile(r"^\W*(?:yeah|yes|yep|mm+-?hm+|uh-?huh|okay|ok|right|sure|got it|i see|cool|nice|hmm+)\W*$",
                         re.I)


SAY_LINE = re.compile(r"(?im)^[ \t>*_]*(?:🔊\s*)?say:\s*")
SENTENCE_END = re.compile(r"[.!?](?=\s)")
# The voice describing its own delivery instead of saying the line ("Based on the script provided, I'll deliver...").
STAGE_DIRECTION = re.compile(r"\b(?:based on the script|the script provided|i'?ll (?:deliver|perform|read)|"
                             r"deliver (?:that|this|the) line|here(?:'s| is) the line|in a (?:friendly|natural|warm)[\w ,]* "
                             r"tone|as (?:written|scripted))\b", re.I)

# A turn that ends like this is probably not finished ("can you spin up another agent to check if").
UNFINISHED = re.compile(r"(?:\b(?:and|or|but|so|if|to|the|a|an|of|for|with|that|because|then|also|like|about|my|your|"
                        r"um|uh|is|are|can|could|would|should|will|what|which|when|where|how)|,)\W*$", re.I)


def speech_for(text: str) -> str:
    """What to say of a worker message: its "Say:" line if it has one; otherwise the message itself if it is short
    speech; otherwise its first sentences, pointing to the screen for the rest (Pi forgot the Say line)."""
    found = [*SAY_LINE.finditer(text)][-1:]  # the last one: an earlier one may be quoted
    if found:
        return spoken_part(text[found[0].end():])
    spoken = spoken_part(text)
    if len(spoken) <= 450 and not re.search(r"(?m)^\s*(?:[-*]|\d+[.)])\s", text):
        return spoken
    sentences = re.split(r"(?<=[.!?])\s+", spoken)
    return " ".join(sentences[:3]) + " The rest is on screen."


def opening_sentence(partial: str) -> str | None:
    """The first complete sentence of a message being written, if it is plain speech (not a list or a Say line)."""
    head = partial.lstrip()
    if not head or re.match(r"(?:[-*#>|`]|\d+[.)]|say:)", head, re.I):
        return None
    end = SENTENCE_END.search(head)
    if end is None or end.end() > 300:
        return None
    sentence = head[:end.end()].strip()
    return spoken_part(sentence) or None


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


class Bridge(Protocol):
    """Microphone in, speaker out (audio.AudioBridge, or a simulated one in the scenario harness)."""

    def mic_chunks(self) -> Any: ...
    async def play(self, pcm16_24k: bytes) -> None: ...
    async def flush(self) -> Any: ...


@dataclass
class PiVoiceLoop:
    settings: Settings
    speaker: GeminiSpeaker
    captions: CaptionStream
    bridge: Bridge
    worker: Worker
    trace: TraceLog
    view: View
    project: str = ""
    publish_questions: Callable[[list[dict[str, Any]]], None] = lambda pending: None
    end_grace_s: float = 0.25  # after the voice detector's own ~0.8 s hangover: total silence before a turn ends
    hold_after_s: float = 4.0
    unfinished_wait_s: float = 1.5  # extra wait when a turn sounds unfinished
    cue: bool = True  # non-verbal cues while Pi writes its first words (/voice cue on|off)
    highlight_delay_ms: int = 0  # /voice sync: shift the word highlight later (+) or earlier (-) to match the voice
    turn_mode: str = "open"  # "open": hands-free · "tap": tap the talk button to start, tap again to send
    recording: bool = False  # tap mode: the user's turn is being recorded
    # "Thinking" sounds, in seconds after the turn went to Pi: a few, further and further apart, then silence (the
    # screen still says Pi is thinking). A sound that kept repeating was annoying.
    pulse_times: tuple[float, ...] = (5.0, 15.0, 30.0)
    cue_limit_s: float = 120.0  # Pi is busy and has not answered for this long: say the hold line
    approval_mode: ApprovalMode = ApprovalMode.KEY
    # The next key to use by itself when one is used up or rejected, given the slots already tried (never a paid one).
    next_key: Callable[[set[int]], Key | None] = lambda tried: None
    silent_retry_s: float = 6.0  # no sound from the voice for this long in the middle of a line: say it again
    limit_retry_s: float = 120.0  # some limits are per minute: a used-up key may be tried again after this long
    vocabulary: Vocabulary | None = None
    listening: bool = False
    muted: bool = False
    mic_level: float = 0.0
    agent_seconds: float = 0.0
    tokens: dict[tuple[str, str], int] = field(default_factory=dict)
    track: SpeechTrack = field(default_factory=SpeechTrack)
    # --- state ---
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _stop_reason: str = "quit"
    _mic: asyncio.Queue[bytes] = field(default_factory=lambda: asyncio.Queue(maxsize=200))
    _says: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    _reply_done: asyncio.Event = field(default_factory=asyncio.Event)
    _line_audio: asyncio.Event = field(default_factory=asyncio.Event)  # the voice sent audio for the current line
    _speaking_until: float = 0.0
    _speaker_levels: list[tuple[float, float]] = field(default_factory=list)
    _dropping_reply: bool = False  # the current reply was cut (barge-in): play nothing more of it
    _turn: list[str] = field(default_factory=list)  # final transcripts of the user's current turn
    _turn_question: str | None = None  # the question that was open when the user started this turn: what they answer
    _user_active: bool = False  # the voice detector hears the user right now
    _interim: str = ""  # the live transcript of the current utterance
    _live: LiveText = field(default_factory=LiveText)
    _final_replaced: bool = False  # the live transcript was used because the final one never came
    _awaiting_final: bool = False  # speech ended; its transcript has not arrived yet
    _speech_ended_at: float = 0.0
    _turn_task: asyncio.Task[None] | None = None
    _pi_busy: bool = False
    _pi_spoke_at: float = 0.0
    _sent_at: float = 0.0  # when the user's last turn went to Pi
    _hold_said_for: float = -1.0
    _busy_at_send: bool = False  # Pi was already in the middle of a step when the user's turn went in
    _opened: dict[int, str] = field(default_factory=dict)  # message -> its first sentence, already spoken
    _opening_due: bool = False  # the user's turn awaits Pi's first sentence
    _current_say: str = ""  # the text being spoken now
    _preroll: list[bytes] = field(default_factory=list)  # tap mode: the last half second before a tap
    _sent_by_tap: bool = False  # tap mode: the user ended the turn; don't wait for more
    _voiced: str = ""  # what the voice said of the current line (its transcript)
    _voiced_audio: float = 0.0
    _retried_line: bool = False
    _failed_keys: dict[int, float] = field(default_factory=dict)  # slot -> when it may be tried again
    _key_ready: asyncio.Event = field(default_factory=asyncio.Event)  # cleared while switching to another key
    _turn_open: bool = False  # the voice was given a line and has not said it is finished
    _stale_turn: bool = False  # a newer line replaced one that was still open: ignore the rest of the old one
    _key_switches: int = 0
    _last_audio_at: float = 0.0  # when the voice last sent audio
    _waiting_since: float = 0.0  # the user's turn went to Pi and nothing has been said yet (0: not waiting)
    _last_cue_at: float = 0.0
    _pulses: int = 0  # thinking sounds played in this wait
    _cut_note: str = ""  # what Pi is told with the next message about a reply the user cut off
    pending: dict[str, UserRequest] = field(default_factory=dict)  # the open question (at most one)
    _questions_waiting: list[UserRequest] = field(default_factory=list)  # asked by Pi, shown when the open one is closed
    _background: set[asyncio.Task[Any]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self._key_ready.set()

    # --- status --------------------------------------------------------------------------------------------

    @property
    def speaking(self) -> bool:
        return time.monotonic() < self._speaking_until

    def current_status(self) -> Status:
        return Status(listening=self.listening, speaking=self.speaking, muted=self.muted, recording=self.recording,
                      thinking=self._waiting_since > 0,
                      turn_mode=self.turn_mode, captions=True,
                      tier=f"key {self.settings.key_slot or 1}",
                      model=getattr(self.speaker, "model", self.settings.speaker_model), project=self.project,
                      approvals=self.approval_mode.value, paid_cost=self.paid_cost())

    def _push_status(self) -> None:
        self.view.status(self.current_status())

    def paid_cost(self) -> float:
        live = sum(LIVE_PRICE_PER_M.get(key, 0.0) * n / 1e6 for key, n in self.tokens.items())
        return live + self.captions.cost()

    def current_speaker_level(self) -> float:
        now = time.monotonic()
        if not self.speaking:
            return 0.0
        while len(self._speaker_levels) > 1 and self._speaker_levels[1][0] <= now:
            self._speaker_levels.pop(0)
        return self._speaker_levels[0][1] if self._speaker_levels else 0.0

    def summary(self) -> dict[str, Any]:
        return {"agent_audio_seconds": round(self.agent_seconds, 1),
                "speaker_tokens": {f"{d}_{m}": n for (d, m), n in self.tokens.items()},
                "caption_seconds_sent": round(self.captions.seconds_sent, 1),
                "paid_tier_cost_usd": round(self.paid_cost(), 4)}

    # --- control -------------------------------------------------------------------------------------------

    def stop(self, reason: str) -> None:
        self._stop_reason = reason
        self._stop.set()

    async def start_listening(self) -> None:
        if self.listening:
            return
        if not self.speaker.connected:
            self.view.note("connecting…")
            try:
                await self.speaker.connect()
            except Exception as error:
                if problem_kind(error) is None:
                    raise
                self.connection_problem(error)  # tries the next key, or ends voice mode with a clear message
        self.listening = True
        self.trace.write("listening", mode="pi-voice")
        self.view.note("listening · Pi answers every turn")
        self._push_status()

    async def stop_listening(self, reason: str = "paused") -> None:
        if not self.listening:
            return
        self.listening = False
        await self.captions.pause()
        self.trace.write("stopped_listening", reason=reason)
        self.view.note(reason)
        self._push_status()

    async def toggle_listening(self) -> None:
        await (self.stop_listening() if self.listening else self.start_listening())

    async def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            while not self._mic.empty():
                self._mic.get_nowait()  # nothing recorded before the mute is sent after it
            self._preroll.clear()
            self.recording = False
            await self.captions.pause()
            self._forget_turn()
        self.view.note("microphone muted" if muted else "microphone on")
        self._push_status()

    def _forget_turn(self) -> None:
        """Drop a half-finished utterance: its end will not be heard, and the voice must not wait for it."""
        self._turn.clear()
        self._interim = ""
        self._user_active = self._awaiting_final = False

    async def press_talk(self) -> None:
        """The talk button. Hands-free: listening on or off. Tap mode: start recording (stopping voice-duo if it talks),
        or send the turn."""
        if self.turn_mode != "tap":
            await self.toggle_listening()
            return
        if not self.listening:
            await self.start_listening()
        if self.muted:
            await self.set_muted(False)
        if not self.recording:
            if self.speaking:
                await self._cut_reply("button")
            self.recording = True
            for chunk in self._preroll:
                self._mic.put_nowait(chunk)
            self._preroll.clear()
            await self._play_cue(heard_chime(volume=0.06))
            self.trace.write("talk_start")
        else:
            self.recording = False
            self._sent_by_tap = True
            self._schedule_turn_end()  # the last words may have ended before the tap
            for _ in range(32):  # about a second of silence so the voice detector closes the utterance now
                self._mic.put_nowait(bytes(1024))
            self.trace.write("talk_end")
        self._push_status()

    def typed(self) -> None:
        """The user typed instead of speaking: the extension sent the note about the cut-off reply with that message."""
        self._cut_note = ""

    async def hush(self) -> None:
        """The talk button while voice-duo speaks: stop now, as if the user had interrupted."""
        if self.speaking:
            await self._cut_reply("button")

    # --- main ----------------------------------------------------------------------------------------------

    async def run(self) -> str:
        tasks = [asyncio.create_task(c) for c in (self._pump_mic(), self._send_mic(), self._pump_captions(),
                                                  self._pump_speaker(), self._speak_loop(), self._pump_worker(),
                                                  self._watch(), self._cue_loop(), self._progress())]
        try:
            await self._stop.wait()
        finally:
            for task in [*tasks, *self._background]:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        return self._stop_reason

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # --- microphone and turns ------------------------------------------------------------------------------

    async def _pump_mic(self) -> None:
        async for chunk in self.bridge.mic_chunks():
            self.mic_level = 0.6 * self.mic_level + 0.4 * pcm_level(chunk)
            if not self.listening or self.muted:
                continue
            if self.turn_mode == "tap" and not self.recording:
                self._preroll.append(chunk)  # people start talking as they tap: keep the last half second
                del self._preroll[:-16]
                continue
            if self._mic.full():
                self._mic.get_nowait()
            self._mic.put_nowait(chunk)

    async def _send_mic(self) -> None:
        while True:
            chunk = await self._mic.get()
            with contextlib.suppress(Exception):
                await self.captions.feed(chunk)

    async def _pump_captions(self) -> None:
        async for event in self.captions.events():
            try:
                match event:
                    case SpeechStarted():
                        if not self._turn:
                            self._turn_question = next(iter(self.pending), None)
                        self._user_active = True
                        self._interim, self._final_replaced = "", False
                        self._live.start()
                        await self._stop_waiting(flush=True)
                        self._awaiting_final = True
                    case SpeechEnded():
                        self._user_active = False
                        self._speech_ended_at = time.monotonic()
                        self._schedule_turn_end()
                    case CaptionInterim(text=text):
                        self.trace.write("caption_interim", text=text)
                        shown = self._live.clean(text)
                        if shown is None:
                            continue  # not speech: never shown, never sent
                        self._interim = text = shown
                        if not text.strip():
                            continue  # only a piece of the previous sentence so far
                        self.view.user_live(" ".join([*self._turn, text]))
                        if self.speaking and self._is_barge_in(text):
                            await self._cut_reply("user")
                    case CaptionFinal() if self._final_replaced:
                        self._final_replaced = False  # late: these words already went to Pi
                        self._live.finish(event.text)
                    case CaptionFinal(text=text):
                        self._awaiting_final, self._interim = False, ""
                        self.trace.write("caption_final", text=text)
                        self._live.finish(text)
                        if self._is_echo(text):
                            self.trace.write("echo_ignored", text=text)
                        elif text.strip():
                            self._turn.append(text.strip())
                        self._schedule_turn_end()
            except Exception as error:  # one bad event must never stop this loop (seen in tests: it went silent)
                self.trace.write("loop_error", where="_pump_captions", error=repr(error))

    def _is_echo(self, text: str) -> bool:
        if self.pending and yes_or_no(text) is False:
            return False  # "no" right after "or say no" is the user's answer; if it is not, denying is the safe side
        recent = self.speaking or time.monotonic() - self._speaking_until < 2.0
        return recent and looks_like_echo(text, self.track.text)

    def _is_barge_in(self, interim: str) -> bool:
        """Real words from the user while voice-duo speaks: not its own voice coming back, not "mm-hm"."""
        words = re.findall(r"[\w']+", interim)
        return len(words) >= 2 and not BACKCHANNEL.match(interim) and not looks_like_echo(interim, self.track.text)

    def _schedule_turn_end(self) -> None:
        if self._turn_task is not None:
            self._turn_task.cancel()
        self._turn_task = asyncio.create_task(self._end_turn_when_quiet())

    async def _end_turn_when_quiet(self) -> None:
        """The turn ends after a short silence, once its last transcript has arrived (at most 2.5 s wait)."""
        await asyncio.sleep(self.end_grace_s)
        deadline = time.monotonic() + 2.5
        while self._awaiting_final and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._awaiting_final and not self._user_active and self._interim.strip():
            # Seen live: the whole sentence was on screen, but its final transcript never came and it was lost.
            text, self._interim = self._interim.strip(), ""
            self._awaiting_final, self._final_replaced = False, True
            self.trace.write("caption_final_missing", text=text)
            self._live.finish(text)
            if not self._is_echo(text):
                self._turn.append(text)
        if self._user_active or not self._turn:
            return
        if self.turn_mode == "tap" and self.recording:
            return  # a pause while recording: only the second tap sends the turn
        if self._sent_by_tap:
            self._sent_by_tap = False  # the user said it's done: no extra wait for unfinished-sounding turns
        elif UNFINISHED.search(" ".join(self._turn)):
            # Sounds unfinished ("...another agent to check if"): give them a moment to go on.
            await asyncio.sleep(self.unfinished_wait_s)
            if self._user_active or self._awaiting_final or not self._turn:
                return
        text = " ".join(self._turn).strip()
        self._turn.clear()
        await self._user_turn(text)

    async def _user_turn(self, text: str) -> None:
        self.view.user_final(text)
        self.trace.write("user_said", text=text, shown=text)
        # Only words the user started saying after a question count as its answer, and never for another question.
        question = self.pending.get(self._turn_question or "")
        if question is not None:
            await self._answer_by_voice(question, text)
            return
        prompt = text
        if self._cut_note:
            prompt, self._cut_note = f"{text}\n{self._cut_note}", ""
        self._sent_at = time.monotonic()
        self._busy_at_send = self._pi_busy
        if self.cue:
            self._waiting_since = self._last_cue_at = time.monotonic()
            self._pulses = 0
            await self._play_cue(heard_chime())
            self._push_status()
        self._opening_due = True
        if self._pi_busy:
            await self.worker.steer(prompt)  # Pi reads it after its current step
            self.trace.write("to_pi", text=prompt, mode="steer")
        else:
            await self.worker.prompt(prompt)
            self.trace.write("to_pi", text=prompt, mode="prompt")

    # --- Pi -------------------------------------------------------------------------------------------------

    async def _pump_worker(self) -> None:
        async for event in self.worker.events():
            try:
                match event:
                    case RunStarted():
                        self._pi_busy = True
                    case AssistantPartial(text=text, msg=msg):
                        if self._opening_due and msg not in self._opened:
                            sentence = opening_sentence(text)
                            if sentence:
                                self._opened[msg] = sentence
                                self._opening_due = False
                                self._pi_spoke_at = time.monotonic()
                                self.trace.write("pi_opening", text=sentence)
                                await self._says.put(sentence)
                    case AssistantText(text=text, msg=msg):
                        self._pi_spoke_at = time.monotonic()
                        self._opening_due = False
                        spoken = speech_for(text)
                        opened = self._opened.pop(msg, None)
                        if opened and _norm(spoken).startswith(_norm(opened)):
                            # Its first sentence was already spoken while it was being written.
                            cut = len(opened)
                            spoken = spoken[cut:].strip() if spoken[:cut].strip() == opened.strip() else \
                                " ".join(spoken.split()[len(opened.split()):])
                        self.trace.write("pi_said", text=text[:2000], spoken=spoken, opened=opened)
                        if spoken:
                            await self._says.put(spoken)
                    case Settled() | WorkerExited():
                        self._pi_busy = False
                    case ToolStarted(summary=summary):
                        self.trace.write("pi_step", step=summary)
                    case UIRequest() as request:
                        await self._question(request)
            except Exception as error:  # one bad event must never stop this loop (seen in tests: it went silent)
                self.trace.write("loop_error", where="_pump_worker", error=repr(error))

    async def _progress(self) -> None:
        """While voice-duo speaks, tell the screen how many words of the line have been heard (about 10 times a second)."""
        last = -1
        shown: tuple[str, bool] | None = None
        while True:
            await asyncio.sleep(0.05)
            if not self.speaking or self._dropping_reply:
                last = -1
                continue
            at = time.monotonic() - self.highlight_delay_ms / 1000
            heard = script_words_heard(self.track.heard_text(at), self._current_say)
            line = (self._current_say, self._retried_line)
            heard = max(heard, last) if line == shown else heard  # within a line the highlight never moves back
            shown = line
            if heard != last:
                last = heard
                progress = getattr(self.view, "agent_progress", None)
                if progress is not None:
                    progress(heard)

    async def _watch(self) -> None:
        """The hold line: the user asked something while Pi is in the middle of a step, and it has not answered."""
        while True:
            await asyncio.sleep(0.25)
            now = time.monotonic()
            waiting = self._sent_at > self._pi_spoke_at and self._sent_at != self._hold_said_for
            # Only when Pi was already busy when the user spoke: seen live, the hold line fired while Pi was simply
            # taking four seconds to write its answer.
            if (waiting and self._pi_busy and self._busy_at_send and now - self._sent_at > self.hold_after_s
                    and not self.speaking):
                self._hold_said_for = self._sent_at
                self.trace.write("hold_line")
                await self._says.put(HOLD_LINE)
            if self.speaking:
                pass
            elif getattr(self, "_was_speaking", False):
                self._push_status()
            self._was_speaking = self.speaking  # type: ignore[attr-defined]

    # --- questions from Pi ----------------------------------------------------------------------------------

    async def _question(self, request: UIRequest) -> None:
        payload = request.payload
        title = str(payload.get("title", "")).strip()
        if request.method == "confirm" and title.startswith("Approve:"):
            if self.approval_mode is ApprovalMode.AUTO:
                await self.worker.respond_ui(request.request_id, {"confirmed": True})
                return
            action = title.removeprefix("Approve:").strip().rstrip("?")
            question = UserRequest(request.request_id, "", "approval", action, str(payload.get("message", "")))
            how = ("Press Enter to allow it, or say no." if self.approval_mode is ApprovalMode.KEY
                   else "Should I go ahead?")
            line = f"I need your OK to {action}. {how}"
        elif request.method == "confirm":
            question = UserRequest(request.request_id, "", "yesno", title)
            line = title
        elif request.method == "select":
            options = [str(o) for o in payload.get("options") or []]
            question = UserRequest(request.request_id, "", "choice", title, options=options)
            line = f"{title} " + " ".join(f"{i}: {o}." for i, o in enumerate(options, 1))
        elif request.method in {"input", "editor"}:
            question = UserRequest(request.request_id, "", "text", title)
            line = title
        else:
            await self.worker.respond_ui(request.request_id, {"cancelled": True})
            return
        question.line = line
        self._questions_waiting.append(question)
        self._present_next()

    def _present_next(self) -> None:
        """One question at a time, on screen and aloud, so an answer can only be meant for the one that was asked."""
        if self.pending or not self._questions_waiting:
            return
        question = self._questions_waiting.pop(0)
        self.pending[question.id] = question
        self.publish_questions([question.speakable()])
        self.trace.write("user_request", **question.speakable())
        self._says.put_nowait(QuestionLine(question.line, question.id))

    def _outdated(self, line: str) -> bool:
        """The line asks or reminds about a question that is no longer open: it must not be heard next to another one."""
        return isinstance(line, QuestionLine) and line.question_id not in self.pending

    async def _stop_playback(self) -> None:
        self._dropping_reply = True
        with contextlib.suppress(Exception):
            await self.bridge.flush()
        self._speaking_until = 0.0
        self._speaker_levels.clear()

    async def _answer_by_voice(self, question: UserRequest, text: str) -> None:
        lowered = text.lower()
        response: dict[str, Any] | None = None
        if question.kind in {"approval", "yesno"}:
            answer = yes_or_no(text, question.title)
            if answer is False:
                response = {"confirmed": False}
            elif answer:
                if question.kind == "approval" and self.approval_mode is ApprovalMode.KEY:
                    await self._says.put(QuestionLine(ENTER_REMINDER, question.id))
                    return
                response = {"confirmed": True}
        elif question.kind == "choice":
            choice = match_option(text, question.options)
            if lowered.strip(" .!") in {"cancel", "none", "skip", "never mind"}:
                response = {"cancelled": True}
            elif choice is not None:
                response = {"value": re.sub(r"^\s*\d+[.)]\s*", "", choice)}
        elif text.strip():
            response = {"value": text.strip()}
        if response is None:
            unclear = UNCLEAR_YES_NO if question.kind != "choice" else UNCLEAR_CHOICE
            await self._says.put(QuestionLine(unclear, question.id))
            return
        await self.resolve(question.id, response, by_voice=True)

    async def resolve(self, request_id: str, response: dict[str, Any], by_voice: bool) -> None:
        question = self.pending.pop(request_id, None)
        if question is None:
            return
        await self.worker.respond_ui(request_id, response)
        self.publish_questions([])
        self.trace.write("user_request_answered", request_id=request_id, response=response, by_voice=by_voice)
        self._present_next()

    def expire(self, request_id: str) -> None:
        """Pi stopped waiting for this answer: a late one must not count for it, or for the next question."""
        self._questions_waiting = [q for q in self._questions_waiting if q.id != request_id]
        if self.pending.pop(request_id, None) is not None:
            self.publish_questions([])
            self.trace.write("user_request_expired", request_id=request_id)
            self._present_next()

    def add_words(self, words: list[str]) -> None:
        """Names to recognize, from the next utterance on; saved for this project."""
        added = self.vocabulary.add(words) if self.vocabulary is not None else []
        if added and self.vocabulary is not None:
            self.captions.vocabulary = list(self.vocabulary.terms)
            self._spawn(self.captions.refresh())
            self.trace.write("vocabulary_added", words=added)
        self.view.note(f"will listen for: {', '.join(added)}" if added else "nothing new to learn")

    def correct(self, heard: str, corrected: str) -> None:
        """The user fixed a transcript (Pi gets the correction directly): learn the names in it."""
        self.add_words(learned_from_correction(heard, corrected))

    async def answer_key(self, answer: str, request_id: str | None = None) -> None:
        question = self.pending.get(request_id) if request_id else next(iter(self.pending.values()), None)
        if question is None:
            return
        typed = answer.strip()
        answer = typed.lower()
        if question.kind in {"approval", "yesno"}:
            await self.resolve(question.id, {"confirmed": answer in {"yes", "y", "enter", "allow"}}, by_voice=False)
        elif question.kind == "choice":
            choice = match_option(answer, question.options)
            if choice is not None:
                await self.resolve(question.id, {"value": re.sub(r"^\s*\d+[.)]\s*", "", choice)}, by_voice=False)
        elif answer:
            await self.resolve(question.id, {"value": typed}, by_voice=False)

    # --- speaking -------------------------------------------------------------------------------------------

    async def _speak_loop(self) -> None:
        """Say queued texts one at a time, never while the user is talking."""
        while True:
            text = await self._says.get()
            while self._user_active or not self._key_ready.is_set():
                await asyncio.sleep(0.05)
            if self._outdated(text):
                continue
            await self._stop_waiting(flush=True)
            self._reply_done.clear()
            self._dropping_reply = False
            self.trace.write("say", text=text)
            self._voiced, self._voiced_audio, self._retried_line = "", 0.0, False
            self._current_say = text
            self.view.agent_text(text + " ")  # Pi's exact words (the voice's own transcript can drop spaces)
            for attempt in range(4):
                if await self._perform(text):
                    break
                # Seen in test runs: the voice never answered a line, or its connection dropped in the middle.
                self.trace.write("speaker_silent", text=text[:120], attempt=attempt)
            while self.speaking and not self._dropping_reply:  # let it finish playing before the next one
                if self._outdated(text):
                    await self._stop_playback()
                await asyncio.sleep(0.05)
            # What the voice actually said for this line, to compare with the script when something sounds off.
            self.trace.write("spoken", text=self._voiced.strip(), audio_s=round(self._voiced_audio, 1),
                             cut=self._dropping_reply, retried=self._retried_line)
            # Lines that follow each other directly are one answer on screen, so the box closes after the last one.
            # (Seen live: the pause between two lines closed it early, and the second line was never highlighted.)
            done = getattr(self.view, "agent_done", None)
            if done is not None and self._says.empty() and (not self._dropping_reply or self._outdated(text)):
                done()

    async def _send_line(self, text: str) -> None:
        """Give the voice a line. If it is still busy with an older one (the user cut it off), what is left of that one,
        including its end, must not be taken for this line. (Seen live: after an interruption the next line was
        counted as spoken before it made a sound.)"""
        self._stale_turn = self._turn_open
        self._turn_open = True
        with contextlib.suppress(Exception):
            await self.speaker.say(text)

    async def _perform(self, text: str) -> bool:
        """Have the voice say one line. False if it has to be said again: no sound, or the connection or key changed."""
        await self._key_ready.wait()
        if self._outdated(text):
            return True
        switches = self._key_switches
        with contextlib.suppress(Exception):
            if not self.speaker.connected:
                await self.speaker.connect()
        if self._voiced_audio and not self._dropping_reply:  # part of it was heard: start the line over
            with contextlib.suppress(Exception):
                await self.bridge.flush()
            self._speaking_until = 0.0
        self._voiced, self._voiced_audio = "", 0.0
        self._line_audio.clear()
        self._reply_done.clear()
        self._last_audio_at = time.monotonic()
        if self._outdated(text):  # answered while the connection was opening
            return True
        await self._send_line(text)
        while not self._reply_done.is_set():
            if self._outdated(text):
                await self._stop_playback()
                return True
            if self._key_switches != switches or not self._key_ready.is_set():
                return self._dropping_reply  # said again with the new key, unless the user cut it off
            silent_for = time.monotonic() - max(self._last_audio_at, self._speaking_until)
            if silent_for > self.silent_retry_s:
                if self._dropping_reply:
                    return True
                with contextlib.suppress(Exception):
                    await self.speaker._reconnect()  # type: ignore[attr-defined]
                self._turn_open = self._stale_turn = False  # nothing more comes from the old connection
                return False
            await asyncio.sleep(0.05)
        return True

    def connection_problem(self, error: object) -> None:
        """Gemini refused or dropped the connection. If the key is used up or rejected, go on with the next free key;
        without one, end voice mode with a clear message (Pi keeps working by text)."""
        kind = problem_kind(error)
        if self._stop.is_set() or (kind and not self._key_ready.is_set()):
            return  # already switching: both connections report the same used-up key
        self.trace.write("connection_problem", kind=kind, slot=self.settings.key_slot, error=scrub(error))
        if kind is None:
            self.view.note("lost the voice connection; reconnecting")
            return
        self._key_ready.clear()
        self._spawn(self._switch_key(kind))

    async def _connect_speaker(self) -> Exception | None:
        """Connect, trying again if the network is the problem. Returns what went wrong, if it did."""
        for attempt in range(3):
            try:
                await self.speaker.connect()
                return None
            except Exception as error:
                if problem_kind(error) is not None or attempt == 2:
                    return error
                await asyncio.sleep(1)
        return None

    async def _switch_key(self, kind: str) -> None:
        """Move both connections to the next free key and say the interrupted line again."""
        utterance_lost = self._user_active or self._awaiting_final
        failed = self.settings.key_slot or 1
        try:
            while True:
                now = time.monotonic()
                self._failed_keys[failed] = now + self.limit_retry_s if kind == "limit" else float("inf")
                tried = {slot for slot, again in self._failed_keys.items() if again > now}
                key = await asyncio.to_thread(self.next_key, tried)
                if key is None:
                    report = getattr(self.view, "key_problem", None)
                    if report is not None:
                        report(kind, failed, tried)
                    self.stop(f"key {failed}: {kind}")
                    return
                await self.captions.use_key(key.value)
                self._forget_turn()
                await self.speaker.use_key(key.value)
                error = await self._connect_speaker()
                if error is None:
                    break
                next_kind = problem_kind(error)
                if next_kind is None:
                    raise error
                kind, failed = next_kind, key.slot  # this one is used up too
            self.trace.write("key_switched", kind=kind, old=self.settings.key_slot, new=key.slot)
            old, self.settings = self.settings.key_slot or 1, replace(self.settings, key_slot=key.slot)
            switched = getattr(self.view, "key_switched", None)
            if switched is not None:
                switched(kind, old, key.slot, utterance_lost, key.id)
            self._push_status()
            self._turn_open = self._stale_turn = False
            self._key_switches += 1  # the speak loop says the interrupted line again
        except Exception as error:  # never leave the voice waiting for a switch that failed
            self.trace.write("loop_error", where="_switch_key", error=scrub(repr(error)))
            self.stop(f"could not switch keys: {type(error).__name__}")
        finally:
            self._key_ready.set()

    async def _pump_speaker(self) -> None:
        async for event in self.speaker.events():
            try:
                match event:
                    case AgentAudio() | AgentText() if self._stale_turn:
                        pass
                    case AgentAudio(pcm16_24k=audio):
                        self.track.audio_received(len(audio))
                        self._line_audio.set()
                        self._last_audio_at = time.monotonic()
                        self._voiced_audio += len(audio) / 2 / SPEAKER_RATE
                        if not self._dropping_reply:
                            await self._play(audio)
                    case AgentText(text=text):
                        self.track.text_received(text)  # for what was heard; the screen shows Pi's exact words
                        self._voiced += text
                        if (not self._retried_line and STAGE_DIRECTION.search(self._voiced[:160])
                                and not STAGE_DIRECTION.search(self._current_say)):
                            await self._redo_line()
                    case TurnComplete():
                        if self._stale_turn:
                            self._stale_turn = False
                        elif self._line_audio.is_set() or not self._turn_open:  # an end without a sound is not this line's
                            self._turn_open = False
                            self.track.reply_ended()
                            self._reply_done.set()
                    case Usage(tokens=tokens):
                        for key, n in tokens.items():
                            self.tokens[key] = self.tokens.get(key, 0) + n
                    case ConnectionFailed(error=error_text):
                        self.connection_problem(error_text)
                    case Reconnected(resumed=resumed):
                        self.trace.write("speaker_reconnected", resumed=resumed)
            except Exception as error:  # one bad event must never stop this loop (seen in tests: it went silent)
                self.trace.write("loop_error", where="_pump_speaker", error=repr(error))

    async def _play(self, audio: bytes) -> None:
        seconds = len(audio) / 2 / SPEAKER_RATE
        self.agent_seconds += seconds
        now = time.monotonic()
        was_speaking = self.speaking
        start = max(self._speaking_until, now)
        self.track.audio_scheduled(len(audio), start)
        step = int(SPEAKER_RATE * 0.05) * 2
        for i in range(0, len(audio), step):
            self._speaker_levels.append((start + i / 2 / SPEAKER_RATE, pcm_level(audio[i:i + step])))
        del self._speaker_levels[:-400]
        self._speaking_until = start + seconds
        await self.bridge.play(audio)
        if not was_speaking:
            self._push_status()

    async def _redo_line(self) -> None:
        """The voice started describing its delivery instead of saying the line: cut it and say the line again."""
        self._retried_line = True
        self.trace.write("stage_direction_cut", voiced=self._voiced[:200])
        await self._say_again()

    async def _say_again(self) -> None:
        """Drop what is left of the current line and say it from the start."""
        self._dropping_reply = True
        with contextlib.suppress(Exception):
            await self.bridge.flush()
        self._speaking_until = 0.0
        self._speaker_levels.clear()
        self._voiced = ""
        await self._send_line(self._current_say)  # a new script interrupts the current one
        self._reply_done.clear()  # wait for the redone line, not the one that was cut
        self._dropping_reply = False

    # --- non-verbal cues -----------------------------------------------------------------------------------

    async def _cue_loop(self) -> None:
        """While Pi writes its first words: a low, muted swell now and then (never words)."""
        while True:
            await asyncio.sleep(0.1)
            if not self._waiting_since or self.speaking or self._user_active:
                continue
            now = time.monotonic()
            if now - self._waiting_since > self.cue_limit_s:
                await self._stop_waiting(flush=False)  # the hold line or the answer takes over from here
            elif self._pulses < len(self.pulse_times) and now - self._waiting_since >= self.pulse_times[self._pulses]:
                self._pulses += 1
                self._last_cue_at = now
                await self._play_cue(thinking_pulse())

    async def _play_cue(self, pcm: bytes) -> None:
        """Through the same speaker path (echo cancellation removes it from the mic); not counted as speech."""
        with contextlib.suppress(Exception):
            await getattr(self.bridge, "play_cue", self.bridge.play)(pcm)

    async def _stop_waiting(self, flush: bool) -> None:
        if not self._waiting_since:
            return
        recent = time.monotonic() - self._last_cue_at < 1.7  # a pulse may still be playing
        self._waiting_since = 0.0
        if flush and recent and not self.speaking:
            with contextlib.suppress(Exception):
                await self.bridge.flush()  # Pi's first word must not wait behind a pulse
        self._push_status()

    @staticmethod
    def _describe_cut(by: str, heard: str, unheard: str) -> str:
        """Pi's history holds its whole answer, so it has to be told how much of it the user heard."""
        what = "stopped the voice" if by == "button" else "interrupted you"
        seen = (" They are not looking at the screen, so they have not seen that part either: treat it as missed."
                if user_settings().get("screen") is False
                else " That part is on their screen, so they may have read it.")
        return (f"(The user {what}. They heard: {heard[-300:]!r}. They did not hear: {unheard[:500]!r}."
                f"{seen if unheard else ''})")

    async def _cut_reply(self, by: str) -> None:
        """Stop voice-duo's speech now (the user interrupted, or pressed the button), and remember what was heard."""
        voiced = self.track.text[:self.track.heard_index()].strip()
        # What was not heard: the rest of the whole text being said, not just what the voice had generated so far.
        # (Seen with Gemini 4 Live: it generates just ahead of playback, so its transcript held only a few words.)
        words = self._current_say.split()
        count = script_words_heard(voiced, self._current_say)  # the voice may smooth a word: count in Pi's own text
        heard, unheard = " ".join(words[:count]), " ".join(words[count:])
        while not self._says.empty():  # Pi's queued words were not heard either
            unheard += " " + self._says.get_nowait()
        self._dropping_reply = True
        with contextlib.suppress(Exception):
            await self.bridge.flush()
        self._speaking_until = 0.0
        self._speaker_levels.clear()
        unheard = unheard.strip()
        self._cut_note = self._describe_cut(by, heard, unheard)
        self._reply_done.set()
        cut = getattr(self.view, "agent_cut", None)
        if cut is not None:
            cut(heard, unheard, by, self._cut_note)
        self.trace.write("barge_in", by=by, heard=heard, unheard=unheard)
        self._push_status()
