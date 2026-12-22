"""The voice loop: microphone -> talker -> speaker, with barge-in, captions, typing, commands and safety limits.

The loop reports everything to a `View` (plain lines or the full-screen TUI) and takes typed input through
`handle_input`, so both front ends share the same behavior.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
import sys
import time
from array import array
from dataclasses import dataclass, field

import numpy as np

from voice_duo.audio import MIC_RATE, SPEAKER_RATE, AudioBridge
from voice_duo.captions import CaptionFinal, CaptionInterim, CaptionStream
from voice_duo.config import LIVE_PRICE_PER_M, Settings
from voice_duo.gate import ResponseGate, Verdict
from voice_duo.orchestrator import Orchestrator
from voice_duo.speech_track import SpeechTrack, wait_for_cut_point
from voice_duo.talker import (
    AgentAudio,
    AgentText,
    Interrupted,
    Reconnected,
    Talker,
    ToolCall,
    ToolCallsCancelled,
    TurnComplete,
    Usage,
    UserText,
    UserTextInterim,
)
from voice_duo.trace import TraceLog
from voice_duo.view import PlainView, Status, View, task_line
from voice_duo.vocabulary import Vocabulary, learned_from_correction

def pcm_level(pcm16: bytes) -> float:
    """Loudness of 16-bit PCM as 0..1 (RMS on a log scale: about -60 dB -> 0, 0 dB -> 1)."""
    samples = array("h", pcm16[: len(pcm16) - len(pcm16) % 2])
    if not samples:
        return 0.0
    rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768.0
    return max(0.0, min(1.0, 1.0 + 20.0 * math.log10(max(rms, 1e-6)) / 60.0))


HELP = ("/start · /stop (or Enter on an empty line) · /status · /mute · /unmute · /transcription on|off · "
        "/approvals voice|key|auto · /allow · /deny · /answer <text> · /last · /correct <text> · /word <name> · /words · "
        "/quit — anything "
        "else you type is sent to voice-duo")


# What to ask after cutting a reply mid-way (gate.take_cut reasons).
RETRY_NOTES = {
    "not English": "[Your last reply was not in English, so it was not played. Say it again, in English only.]",
    "not speech": "[Your last reply was not played: it contained notes, code or symbols instead of speech. Say what "
                  "you meant to tell the user again, as plain spoken words only. If you were giving the worker's "
                  "answer, give it again in full.]",
}


def looks_like_echo(heard_text: str, duo_text: str) -> bool:
    """True if a short "user" transcript is made of voice-duo's own current words (partial words count: "shelf" from
    "Shelfwise"), i.e. voice-duo's voice came back through the microphone."""
    said = set(re.findall(r"[a-z']+", duo_text.lower()))
    heard = re.findall(r"[a-z']+", heard_text.lower())
    if not heard or not said or len(heard) > 8:
        return False
    matches = sum(1 for w in heard if w in said or (len(w) >= 4 and any(s.startswith(w) for s in said)))
    return matches / len(heard) >= 0.8


@dataclass
class VoiceLoop:
    settings: Settings
    talker: Talker
    bridge: AudioBridge
    trace: TraceLog
    captions: CaptionStream | None = None
    orchestrator: Orchestrator | None = None
    view: View = field(default_factory=PlainView)
    vocabulary: Vocabulary | None = None
    gate: ResponseGate = field(default_factory=ResponseGate)
    _held_text: list[str] = field(default_factory=list)  # agent text waiting for the gate's decision
    project: str = ""
    muted: bool = False
    mic_seconds: float = 0.0
    agent_seconds: float = 0.0
    tokens: dict[tuple[str, str], int] = field(default_factory=dict)
    _last_activity: float = field(default_factory=time.monotonic)
    _started: float = field(default_factory=time.monotonic)
    _connected_at: float = 0.0
    _connected_total: float = 0.0
    _speaking_until: float = 0.0
    _toggle_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _stop_reason: str = ""
    # ~0.02 s per chunk: about 4 s of audio may wait for a slow sender before the oldest is dropped
    _talker_audio: asyncio.Queue[bytes | str] = field(default_factory=lambda: asyncio.Queue(maxsize=200))
    recording: bool = False  # tap mode: the user's turn is being recorded
    _early_audio: list[bytes] = field(default_factory=list)  # tap mode: recorded while reconnecting
    _preroll: list[bytes] = field(default_factory=list)  # tap mode: the last half second before a tap
    _recording_since: float = 0.0
    _caption_audio: asyncio.Queue[bytes] = field(default_factory=lambda: asyncio.Queue(maxsize=200))
    _mic_iter: object | None = None
    _turn_captions: list[str] = field(default_factory=list)
    track: SpeechTrack = field(default_factory=SpeechTrack)  # which words of the current reply were heard
    _user_heard_at: float = 0.0  # when the user's words last came in (interim transcripts)
    _duo_voice_until: float = 0.0  # when voice-duo's voice last stopped coming out of the speaker
    _interrupted_at: float = 0.0  # when the talker last stopped itself mid-reply
    _last_echo_at: float = 0.0
    _retried_at: float = 0.0  # when voice-duo last asked the talker to redo a reply it cut
    _background: set[asyncio.Task[None]] = field(default_factory=set)
    _last_user_final: float = 0.0
    mic_level: float = 0.0  # 0..1, smoothed loudness of the microphone (for the level meter)
    speaker_level: float = 0.0  # 0..1, loudness of the agent's voice as it plays (for the waveform)
    _speaker_levels: list[tuple[float, float]] = field(default_factory=list)  # (play time, level) schedule
    last_user_text: str = ""  # the last thing the user said (for corrections)
    _dropped_chunks: int = 0

    # --- state -------------------------------------------------------------------------------------------------

    @property
    def listening(self) -> bool:
        return self.talker.connected

    @property
    def speaking(self) -> bool:
        return time.monotonic() < self._speaking_until

    def paid_cost(self) -> float:
        cost = sum(LIVE_PRICE_PER_M.get(key, 0.0) * n / 1e6 for key, n in self.tokens.items())
        return cost + (self.captions.cost() if self.captions else 0.0)

    def current_status(self) -> Status:
        return Status(
            listening=self.listening, speaking=self.speaking, muted=self.muted,
            recording=self.recording, turn_mode=self.settings.turn_mode,
            captions=bool(self.captions and self.captions.enabled),
            tier=f"key {self.settings.key_slot}",
            model=self.settings.model, project=self.project, paid_cost=self.paid_cost(),
        )

    def _push_status(self) -> None:
        self.view.status(self.current_status())

    def stop(self, reason: str) -> None:
        if not self._stop.is_set():
            self._stop_reason = reason
            self._stop.set()

    # --- listening ---------------------------------------------------------------------------------------------

    async def start_listening(self) -> None:
        async with self._toggle_lock:
            if self.talker.connected:
                return
            self.view.note("connecting…")
            resumed = await self.talker.connect()
            self._connected_at = self._last_activity = time.monotonic()
            self.view.note("listening" + (" (conversation resumed)" if resumed else ""))
            self.trace.write("listening", resumed=resumed)
            self._push_status()

    async def stop_listening(self, why: str = "stopped") -> None:
        async with self._toggle_lock:
            if not self.talker.connected:
                return
            await self.bridge.flush()  # cut any speech in progress
            self._speaking_until = 0.0
            await self.talker.pause()
            if self.captions is not None:
                await self.captions.pause()
            for queue in (self._talker_audio, self._caption_audio):
                while not queue.empty():
                    queue.get_nowait()
            self._connected_total += time.monotonic() - self._connected_at
            self.view.note(f"{why} · not listening, nothing is billed")
            self.trace.write("paused", reason=why)
            self._push_status()

    async def press_talk(self) -> None:
        """Tap mode: the talk button. Starts recording (stopping voice-duo if it is talking), or ends the turn so voice-duo replies."""
        if self.settings.turn_mode != "tap":
            await self.toggle_listening()
            return
        if not self.recording:
            if self.speaking:
                await self.handle_input("/hush")
            self.recording, self._recording_since = True, time.monotonic()
            self._last_activity = time.monotonic()
            self._early_audio = list(self._preroll)
            self._preroll.clear()
            self._push_status()
            if not self.talker.connected:
                await self.start_listening()  # paused after a quiet spell: reconnect, keeping what was said meanwhile
            self._send_marker("start")
            for chunk in [*self._preroll, *self._early_audio]:
                self._offer(self._talker_audio, chunk)
                if self.captions is not None and self.captions.enabled:
                    self._offer(self._caption_audio, chunk)
            self._preroll.clear()
            self._early_audio.clear()
            await self._earcon(rising=True)
            self.trace.write("talk_start")
        else:
            self.recording = False
            self._last_activity = time.monotonic()
            self._send_marker("end")
            await self._earcon(rising=False)
            self._push_status()
            self.trace.write("talk_end", seconds=round(time.monotonic() - self._recording_since, 1))

    async def _earcon(self, rising: bool) -> None:
        """A short tick: recording started (rising) or the turn was sent (falling), so the user knows when to talk
        without looking at the screen."""
        n = int(SPEAKER_RATE * 0.07)
        t = np.arange(n) / SPEAKER_RATE
        f0, f1 = (660.0, 990.0) if rising else (880.0, 550.0)
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * t[-1]))
        tone = 0.12 * np.sin(phase) * np.hanning(n)
        with contextlib.suppress(Exception):
            await self.bridge.play((tone * 32767).astype("<i2").tobytes())

    def _idle_limit(self) -> float:
        """Tap mode keeps the connection open longer, so a tap starts recording at once (nothing is sent between
        taps, so an idle connection costs nothing); it still closes after 15 quiet minutes."""
        return 900.0 if self.settings.turn_mode == "tap" else self.settings.idle_disconnect_seconds

    def _send_marker(self, marker: str) -> None:
        if self._talker_audio.full():
            self._talker_audio.get_nowait()
        self._talker_audio.put_nowait(marker)

    async def toggle_listening(self) -> None:
        if self.talker.connected:
            await self.stop_listening()
        else:
            await self.start_listening()

    # --- main loop ---------------------------------------------------------------------------------------------

    async def run(self, read_stdin: bool = True) -> str:
        tasks = [
            asyncio.create_task(self._pump_mic()),
            asyncio.create_task(self._send_to_talker()),
            asyncio.create_task(self._send_to_captions()),
            asyncio.create_task(self._pump_events()),
            asyncio.create_task(self._pump_captions()),
            asyncio.create_task(self._run_orchestrator()),
            asyncio.create_task(self._watchdog()),
            asyncio.create_task(self._run_gate()),
        ]
        if read_stdin:
            tasks.append(asyncio.create_task(self._read_stdin()))
        try:
            await self._stop.wait()
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        return self._stop_reason

    async def _pump_mic(self) -> None:
        """Fan the microphone out to independent senders, so a slow captions stream can never delay the talker."""
        while True:
            chunk = await self._next_mic_chunk()
            self.mic_level = 0.6 * self.mic_level + 0.4 * pcm_level(chunk)
            if self.settings.turn_mode == "tap":
                if not self.recording:
                    # The mic is closed between turns, but the last half second is kept: people start talking as
                    # they tap, and the tap reaches us a moment later.
                    self._preroll.append(chunk)
                    del self._preroll[:-max(1, int(0.5 * MIC_RATE * 2 / max(1, len(chunk))))]
                    continue
                if not self.talker.connected:
                    self._early_audio.append(chunk)  # tapped while reconnecting: keep the first words
                    del self._early_audio[:-400]
                    continue
            if self.muted or not self.talker.connected:
                continue  # nothing is sent (or billed) while muted or paused
            self.mic_seconds += len(chunk) / 2 / MIC_RATE
            self._offer(self._talker_audio, chunk)
            if self.captions is not None and self.captions.enabled:
                self._offer(self._caption_audio, chunk)

    async def _next_mic_chunk(self) -> bytes:
        if self._mic_iter is None:
            self._mic_iter = self.bridge.mic_chunks().__aiter__()
        return await self._mic_iter.__anext__()

    def _offer(self, queue: asyncio.Queue[bytes], chunk: bytes) -> None:
        if queue.full():  # the sender is stuck: drop the oldest audio rather than everything behind it
            queue.get_nowait()
            self._dropped_chunks += 1
        queue.put_nowait(chunk)

    async def _send_to_talker(self) -> None:
        while True:
            chunk = await self._talker_audio.get()
            started = time.monotonic()
            if isinstance(chunk, str):  # a turn marker, kept in order with the audio around it
                await self.talker.mark_turn(chunk == "start")  # type: ignore[attr-defined]
                continue
            await self.talker.send_audio(chunk)
            self._note_slow("talker_send_audio", started)

    async def _send_to_captions(self) -> None:
        if self.captions is None:
            return
        while True:
            chunk = await self._caption_audio.get()
            started = time.monotonic()
            await self.captions.feed(chunk)  # only speech reaches the transcription model
            self._note_slow("captions_feed", started)

    def _note_slow(self, what: str, started: float) -> None:
        elapsed = time.monotonic() - started
        if elapsed > 0.2:
            self.trace.write("slow_send", what=what, seconds=round(elapsed, 3),
                             talker_backlog=self._talker_audio.qsize(), caption_backlog=self._caption_audio.qsize(),
                             dropped_chunks=self._dropped_chunks)

    async def _pump_events(self) -> None:
        async for event in self.talker.events():
            match event:
                case AgentAudio(pcm16_24k=audio):
                    self.track.audio_received(len(audio))
                    if self.orchestrator is not None:
                        self.orchestrator.last_agent_audio = time.monotonic()
                    self._last_activity = time.monotonic()
                    for chunk in self.gate.agent_audio(audio):
                        await self._play(chunk)
                case AgentText(text=text):
                    self.track.text_received(text)
                    self.gate.agent_text(text)
                    self.trace.write("agent_said", text=text)
                    if self.gate.holding:
                        self._held_text.append(text)
                    elif not self.gate.silenced:
                        self.view.agent_text(text)
                case UserTextInterim(text=text):
                    self.gate.user_activity()
                    self._last_activity = self._user_heard_at = time.monotonic()
                    self.view.user_live(text)
                    self.trace.write("user_interim", text=text)
                case UserText(text=text):
                    if self._is_echo(text):
                        # Seen live: voice-duo's own "Shelfwise..." leaked into the mic, came back as the user saying
                        # "shelf", and voice-duo cut itself off twice and said "Sorry, I missed that."
                        self.trace.write("echo_ignored", text=text, duo_said=self.track.text[-120:])
                        self._turn_captions.clear()
                        self._last_echo_at = time.monotonic()
                        if time.monotonic() - self._interrupted_at < 3.0:
                            await self._resume_after_echo()
                        continue
                    self._last_activity = time.monotonic()
                    # Show the captions' version when there is one: that transcriber follows the project's
                    # vocabulary much better than the talker's own transcript.
                    brain = self.orchestrator.brain_turn(text) if self.orchestrator is not None else False
                    self.gate.user_final(text, brain_turn=brain)
                    shown = self._names(" ".join(self._turn_captions) or text)
                    self._turn_captions.clear()
                    self._last_user_final = time.monotonic()
                    self.last_user_text = shown.strip()
                    if self.orchestrator is not None:
                        self.orchestrator.note_user_speech(text)
                    self.view.user_final(shown)
                    self.trace.write("user_said", text=text, shown=shown)
                case Interrupted():
                    if self.speaking:
                        self._interrupted_at = self._duo_voice_until = time.monotonic()
                    if time.monotonic() - self._last_echo_at < 3.0:
                        await self._resume_after_echo()  # the echo's transcript came first
                    self.track.reply_ended()
                    self.gate.interrupted()
                    self._held_text.clear()
                    report = await self.bridge.flush()
                    self._speaking_until = 0.0
                    self._speaker_levels.clear()
                    self._push_status()
                    unheard = report.scheduled_seconds - report.played_seconds
                    if unheard > 0.2:  # a real cut-off, not a reply that had already finished playing
                        self.view.note(f"interrupted after {report.played_seconds:.1f}s "
                                       f"(of {report.scheduled_seconds:.1f}s generated)")
                        self.trace.write("interrupted", heard_s=round(report.played_seconds, 2),
                                         generated_s=round(report.scheduled_seconds, 2))
                case TurnComplete():
                    self.track.reply_ended()
                    self.gate.turn_end()
                    self._held_text.clear()
                    self.trace.write("turn_complete")
                case Usage(tokens=tokens):
                    for key, count in tokens.items():
                        self.tokens[key] = self.tokens.get(key, 0) + count
                    self._push_status()
                case ToolCall() as call:
                    if self.orchestrator is not None:
                        self.orchestrator.handle_tool_call(call)
                case ToolCallsCancelled(call_ids=ids):
                    if self.orchestrator is not None:
                        self.orchestrator.calls_cancelled(ids)
                    self.trace.write("tool_calls_cancelled", call_ids=list(ids))
                case Reconnected(resumed=resumed):
                    self.view.note("reconnected" + (" (conversation resumed)" if resumed else " (new conversation)"))
                    self.trace.write("reconnected", resumed=resumed)

    async def _run_orchestrator(self) -> None:
        if self.orchestrator is not None:
            self.orchestrator.notify = self.view.note
            self.orchestrator.on_speech_request = self.gate.pass_next
            # Quiet: the agent is not speaking and the user has not spoken in the last 1.5 s.
            self.orchestrator.is_idle = lambda: (not self.speaking and not self._turn_captions
                                                 and time.monotonic() - self._last_activity > 1.5)
            # Talking right now = new words in the last moment. (Not "captions pending": seen live, a late caption
            # kept this true for 20 s, and the user's question never reached the worker.)
            self.orchestrator.user_speaking = lambda: time.monotonic() - self._user_heard_at < 0.8
            self.orchestrator.agent_speaking = lambda: self.speaking
            self.orchestrator.cut_speech = self.cut_for_update
            self.orchestrator.on_change = lambda: self.view.tasks_changed(self.orchestrator.registry)
            await self.orchestrator.run()

    async def _pump_captions(self) -> None:
        if self.captions is None:
            return
        async for event in self.captions.events():
            match event:
                case CaptionInterim(text=text):
                    self._last_activity = self._user_heard_at = time.monotonic()
                    self.gate.user_activity()
                    # Show the whole turn so far: earlier sentences plus the one being spoken.
                    self.view.user_live(self._names(" ".join([*self._turn_captions, text])))
                    self.trace.write("caption_interim", text=text)
                case CaptionFinal(text=text):
                    if not self._turn_captions and time.monotonic() - self._last_user_final < 1.5:
                        # The caption of the turn that just ended arrived after the talker's transcript.
                        if self.orchestrator is not None:
                            self.orchestrator.note_user_speech(text)
                        self.trace.write("caption_final", text=text, late=True)
                        continue
                    self._turn_captions.append(text.strip().lstrip(".,;: ").strip())
                    self.gate.caption_final(text)
                    if self.orchestrator is not None:
                        self.orchestrator.note_user_speech(text)
                    self.view.user_live(self._names(" ".join(self._turn_captions)))
                    self.trace.write("caption_final", text=text)

    async def _watchdog(self) -> None:
        """Pause (never quit) when nobody speaks for a while or one connection runs too long."""
        was_speaking = False
        while True:
            await asyncio.sleep(0.5)
            if was_speaking and not self.speaking:
                self._push_status()  # speech finished playing
            was_speaking = self.speaking
            if not self.talker.connected or self._toggle_lock.locked():
                continue
            now = time.monotonic()
            if self.recording and now - self._recording_since > 120:
                self.view.note("recording stopped after 2 minutes; tap to talk again")
                await self.press_talk()
            if self.speaking or self.recording:
                self._last_activity = now
            elif now - self._connected_at > self.settings.max_session_seconds:
                await self.stop_listening(f"paused after {self.settings.max_session_seconds / 60:.0f} min connected")
            elif now - self._last_activity > self._idle_limit():
                await self.stop_listening(f"paused after {self._idle_limit():.0f}s of silence")

    async def _play(self, audio: bytes) -> None:
        seconds = len(audio) / 2 / SPEAKER_RATE
        self.agent_seconds += seconds
        now = time.monotonic()
        was_speaking = self.speaking
        start = max(self._speaking_until, now)
        self.track.audio_scheduled(len(audio), start)
        self._duo_voice_until = start + seconds
        self._schedule_levels(audio, start)
        self._speaking_until = start + seconds
        await self.bridge.play(audio)
        if not was_speaking:
            self._push_status()

    async def _resume_after_echo(self) -> None:
        """The talker stopped because it heard itself: let it finish its point (once per echo)."""
        self._last_echo_at = self._interrupted_at = 0.0
        self.trace.write("echo_resume")
        with contextlib.suppress(Exception):
            self.gate.pass_next()
            await self.talker.send_text("[That was your own voice picked up by the microphone, not the user. Finish "
                                        "what you were saying, from where you stopped, without starting over.]")

    def _is_echo(self, text: str) -> bool:
        """A "user" transcript that is just voice-duo's own current words coming back through the mic."""
        if not self.speaking and time.monotonic() - self._duo_voice_until > 2.0:
            return False
        return looks_like_echo(text, self.track.text)

    async def cut_for_update(self) -> tuple[str, str] | None:
        """An urgent update arrived while voice-duo is talking: let the sentence being heard finish, stop playback there,
        and return (heard, not heard) of the reply. None if the reply finished playing first."""
        if not self.speaking:
            return None
        index = await wait_for_cut_point(self.track)
        if index is None:
            return None
        await self.bridge.flush()
        self.gate.cut_turn()
        self._speaking_until = 0.0
        self._speaker_levels.clear()
        self._push_status()
        heard, unheard = self.track.text[:index].strip(), self.track.text[index:].strip()
        self.trace.write("speech_cut", heard=heard, unheard=unheard)
        cut = getattr(self.view, "agent_cut", None)
        if cut is not None:
            cut(heard)
        return heard, unheard

    async def _run_gate(self) -> None:
        """Release, drop or replace the held reply once the gate decides."""
        while True:
            await asyncio.sleep(0.05)
            cut = self.gate.take_cut()
            if cut is not None and time.monotonic() - self._retried_at > 20.0:  # one retry, never a loop
                self._retried_at = time.monotonic()
                self.trace.write("gate_cut", reason=cut)
                with contextlib.suppress(Exception):
                    self.gate.pass_next()
                    await self.talker.send_text(RETRY_NOTES[cut])
            decision, released = self.gate.poll()
            if decision is None:
                continue
            self.trace.write("gate", verdict=decision.verdict.value, score=round(decision.score, 2),
                             reasons=list(decision.reasons))
            if decision.verdict is Verdict.PLAY:
                for chunk in released:
                    await self._play(chunk)
                for text in self._held_text:
                    self.view.agent_text(text)
                self._held_text.clear()
                continue
            self._held_text.clear()
            if decision.reasons == ("no words in the reply",):
                continue  # a silent turn: nothing was said, nothing to tell the talker
            if decision.reasons == ("answered instead of the worker",):
                # No replacement acknowledgment: seen live, asked for one, the talker repeated its last update.
                with contextlib.suppress(Exception):
                    await self.talker.add_context(  # type: ignore[attr-defined]
                        "[Your reply was not played: the worker answers this, not you. Say nothing now; its answer follows.]")
                continue
            note = ("[Your last reply was not played to the user: it answered what was most likely a mishearing, "
                    "noise or an unfinished thought. Do not refer to it. ")
            with contextlib.suppress(Exception):
                if decision.verdict is Verdict.CLARIFY:
                    self.gate.pass_next()
                    await self.talker.send_text(note + 'Say only: "Sorry, I missed that."]')
                else:
                    await self.talker.add_context(note + "Wait for the user.]")  # type: ignore[attr-defined]

    def _schedule_levels(self, audio: bytes, start: float, step: float = 0.05) -> None:
        """Remember how loud each 50 ms of the agent's audio is and when it plays, for the waveform."""
        frames = int(SPEAKER_RATE * step) * 2
        for i in range(0, len(audio), frames):
            self._speaker_levels.append((start + i / 2 / SPEAKER_RATE, pcm_level(audio[i:i + frames])))
        del self._speaker_levels[:-400]

    def current_speaker_level(self) -> float:
        now = time.monotonic()
        if not self.speaking:
            self._speaker_levels.clear()
            return 0.0
        while len(self._speaker_levels) > 1 and self._speaker_levels[1][0] <= now:
            self._speaker_levels.pop(0)
        return self._speaker_levels[0][1] if self._speaker_levels else 0.0

    # --- typed input and commands ------------------------------------------------------------------------------

    async def handle_input(self, line: str) -> None:
        text = line.strip()
        if await self._answer_pending(text):
            return
        if text.startswith("/approvals"):
            self._set_approvals(text.removeprefix("/approvals").strip())
            return
        if text in {"", "/start", "/stop"}:
            if text == "/start":
                await self.start_listening()
            elif text == "/stop":
                await self.stop_listening()
            else:
                await self.toggle_listening()
        elif text in {"/quit", "/q", "/exit"}:
            self.stop("quit")
        elif text.startswith("/correct "):
            await self.correct_last(text.removeprefix("/correct ").strip())
        elif text.startswith("/word "):
            self.add_words(text.removeprefix("/word ").split())
        elif text == "/words":
            terms = self.vocabulary.terms if self.vocabulary else []
            self.view.note(f"{len(terms)} names: " + ", ".join(terms[:30]) + (" …" if len(terms) > 30 else ""))
        elif text == "/last":
            self.view.note(f"last heard: {self.last_user_text or '(nothing yet)'} · fix it with /correct <text>")
        elif text in {"/status", "/tasks"}:
            self._show_status()
        elif text.startswith("/transcription"):
            await self._set_transcription(text.removeprefix("/transcription").strip())
        elif text == "/hush":  # the talk button while voice-duo talks: stop it now, like a spoken "stop"
            if self.speaking:
                heard = self.track.text[:self.track.heard_index()].strip()
                await self.bridge.flush()
                self.gate.cut_turn()
                self._speaking_until = 0.0
                self._speaker_levels.clear()
                self._push_status()
                cut = getattr(self.view, "agent_cut", None)
                if cut is not None:
                    cut(heard)
                self.trace.write("hushed", heard=heard)
                with contextlib.suppress(Exception):
                    await self.talker.add_context(  # type: ignore[attr-defined]
                        f"[The user stopped you with the talk button. They heard only: {heard!r}. Say nothing "
                        "until they speak; don't repeat it unless asked.]")
        elif text in {"/mute", "/unmute"}:
            self.muted = text == "/mute"
            self.view.note("microphone muted" if self.muted else "microphone on")
            self._push_status()
        elif text in {"/help", "/?"} or text.startswith("/"):
            self.view.note(HELP)
        else:
            if not self.talker.connected:
                await self.start_listening()
            self._last_activity = time.monotonic()
            self.view.user_final(text)
            if self.orchestrator is not None:
                self.orchestrator.note_user_speech(text)  # typed words count as the user's own words too
            self.trace.write("user_typed", text=text)
            await self.talker.send_text(text)

    async def correct_last(self, corrected: str) -> None:
        """The user fixed a mistranscription of what they last said."""
        if not corrected:
            return
        if not self.talker.connected:
            await self.start_listening()
        heard, self.last_user_text = self.last_user_text, corrected
        self.view.user_final(f"✎ {corrected}")
        self.trace.write("user_corrected", heard=heard, corrected=corrected)
        self.add_words(learned_from_correction(heard, corrected), learned=True)
        await self.talker.send_text(
            f'[Correction from the user, typed: my last message was transcribed as "{heard}", but I said: '
            f'"{corrected}". Use the corrected version. If you started or steered a task based on the wrong words, '
            "fix it now with steer_task, or cancel and restart it if that is clearer. Confirm in a few words.]")

    def _names(self, text: str) -> str:
        return self.vocabulary.normalize(text) if self.vocabulary is not None else text

    def add_words(self, words: list[str], learned: bool = False) -> None:
        """Add names to the vocabulary and apply them right away (no reconnect needed)."""
        if self.vocabulary is None or not words:
            return
        added = self.vocabulary.add(words)
        if not added:
            return
        for target in (self.talker, self.captions):
            if target is not None and hasattr(target, "vocabulary"):
                target.vocabulary = list(self.vocabulary.terms)
        task = asyncio.create_task(self._apply_new_words(added))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        self.view.note(("learned: " if learned else "added: ") + ", ".join(added))
        self.trace.write("vocabulary_added", words=added, learned=learned)

    async def _apply_new_words(self, added: list[str]) -> None:
        if self.captions is not None:
            await self.captions.refresh()  # reconnects with the new words at the next utterance
        if self.talker.connected and hasattr(self.talker, "add_context"):
            with contextlib.suppress(Exception):
                await self.talker.add_context(  # type: ignore[attr-defined]
                    "[New project names to recognize, and to spell exactly like this when passing the user's words "
                    f"to a tool: {', '.join(added)}. No reply needed.]")

    async def _answer_pending(self, text: str) -> bool:
        """Typed answers to a pending worker question. Returns True if the input was used as an answer."""
        orchestrator = self.orchestrator
        question = orchestrator.oldest_pending if orchestrator else None
        if orchestrator is None or question is None:
            return False
        lowered = text.lower()
        if question.kind in {"approval", "yesno"}:
            if lowered in {"", "/allow", "/yes", "y", "yes"}:
                answer = "yes"  # Enter on an empty input allows (the hard approval)
            elif lowered in {"/deny", "/no", "n", "no"}:
                answer = "no"
            else:
                return False
        elif text.startswith("/answer "):
            answer = text.removeprefix("/answer ").strip()
        elif text and not text.startswith("/"):
            answer = text  # a number, option words, or free text
        else:
            return False
        result = await orchestrator.answer_request(question.id, answer, by_voice=False)
        if result.get("status") == "unclear":
            self.view.note("not clear which option; type its number")
        else:
            # Tell the talker, so it does not keep asking.
            with contextlib.suppress(Exception):
                await self.talker.send_text(f"[The user answered the pending question by keyboard: {result}]")
        return True

    def _set_approvals(self, arg: str) -> None:
        from voice_duo.orchestrator import ApprovalMode

        if self.orchestrator is None:
            return
        if arg in {mode.value for mode in ApprovalMode}:
            self.orchestrator.approval_mode = ApprovalMode(arg)
        mode = self.orchestrator.approval_mode
        explanation = {
            "voice": "yes or no by voice, or Enter to allow",
            "key": "risky actions need Enter to allow; voice can say no",
            "auto": "risky actions run without asking",
        }[mode.value]
        self.view.note(f"approvals: {mode.value} ({explanation})")
        self.trace.write("approvals", mode=mode.value)

    def _show_status(self) -> None:
        if self.orchestrator is None or not self.orchestrator.registry.tasks:
            self.view.note("no tasks yet")
            return
        registry = self.orchestrator.registry
        for task in registry.tasks.values():
            self.view.note(task_line(task, registry))

    async def _set_transcription(self, arg: str) -> None:
        if self.captions is None:
            self.view.note("live transcription is not available")
            return
        if arg in {"on", "off"}:
            await self.captions.set_enabled(arg == "on")
        state = "on" if self.captions.enabled else "off"
        self.view.note(f"live transcription {state} (speech-gated, {self.captions.model})")
        self.trace.write("transcription", enabled=self.captions.enabled)
        self._push_status()

    async def _read_stdin(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if line == "":  # end of input
                self.stop("input closed")
                return
            await self.handle_input(line)

    # --- summary ----------------------------------------------------------------------------------------------

    def summary(self) -> dict[str, object]:
        connected = self._connected_total + (time.monotonic() - self._connected_at if self.talker.connected else 0)
        return {
            "app_seconds": round(time.monotonic() - self._started, 1),
            "connected_seconds": round(connected, 1),
            "mic_seconds_sent": round(self.mic_seconds, 1),
            "agent_audio_seconds": round(self.agent_seconds, 1),
            "tokens": {f"{d}_{m}": n for (d, m), n in sorted(self.tokens.items())},
            "caption_seconds_sent": round(self.captions.seconds_sent, 1) if self.captions else 0.0,
            "caption_tokens": ({f"{d}_{m}": n for (d, m), n in sorted(self.captions.tokens.items())}
                               if self.captions else {}),
            "paid_tier_cost_usd": round(self.paid_cost(), 4),
        }
