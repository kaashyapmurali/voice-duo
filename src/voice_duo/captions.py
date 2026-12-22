"""Live captions of what the user is saying, gated by a local voice activity detector.

The conversational Live models only send a final transcript after the user stops speaking. For a live caption line
we stream the microphone to a dedicated transcription model (`gemini-transcribe-live-1`), which sends interim
transcripts while the user talks. To keep cost down, audio is sent only while a local Silero VAD hears speech
(echo cancellation has already removed the agent's own voice from the microphone).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from enum import Enum

from google import genai
from google.genai import types
from pysilero_vad import SileroVoiceActivityDetector

from voice_duo.audio import MIC_RATE

CAPTION_MODEL = "gemini-transcribe-live-1"
# Paid-tier prices per 1M tokens for gemini-transcribe-live-1 (checked 2026-12-12).
CAPTION_PRICE_PER_M = {("in", "AUDIO"): 2.50, ("out", "TEXT"): 15.00}

_BYTES_PER_SAMPLE = 2


class GateAction(Enum):
    START = "start"  # speech began: open the utterance (payload: pre-roll audio)
    AUDIO = "audio"  # speech audio to send
    END = "end"  # speech ended: close the utterance


@dataclass
class SpeechGate:
    """Turns a microphone stream into speech-only segments using Silero VAD.

    Feed arbitrary-size 16 kHz 16-bit mono chunks; get back (action, payload) pairs. Speech starts when the speech
    probability stays above `threshold` for `start_frames` frames and ends after `hangover_s` of non-speech.
    `preroll_s` of audio before the start is included so the first word is not clipped.
    """

    threshold: float = 0.5
    start_frames: int = 2
    hangover_s: float = 0.8
    preroll_s: float = 0.5
    _vad: SileroVoiceActivityDetector = field(default_factory=SileroVoiceActivityDetector)
    _pending: bytearray = field(default_factory=bytearray)
    _preroll: deque[bytes] = field(default_factory=deque)
    _speaking: bool = False
    _above: int = 0
    _silent_frames: int = 0

    @property
    def frame_bytes(self) -> int:
        return self._vad.chunk_bytes()

    @property
    def speaking(self) -> bool:
        return self._speaking

    def _frames_for(self, seconds: float) -> int:
        return max(1, int(seconds * MIC_RATE / self._vad.chunk_samples()))

    def feed(self, pcm16: bytes) -> list[tuple[GateAction, bytes]]:
        actions: list[tuple[GateAction, bytes]] = []
        self._pending.extend(pcm16)
        size = self.frame_bytes
        while len(self._pending) >= size:
            frame = bytes(self._pending[:size])
            del self._pending[:size]
            is_speech = self._vad.process_chunk(frame) > self.threshold
            if not self._speaking:
                self._preroll.append(frame)
                while len(self._preroll) > self._frames_for(self.preroll_s):
                    self._preroll.popleft()
                self._above = self._above + 1 if is_speech else 0
                if self._above >= self.start_frames:
                    self._speaking = True
                    self._silent_frames = 0
                    actions.append((GateAction.START, b"".join(self._preroll)))
                    self._preroll.clear()
            else:
                actions.append((GateAction.AUDIO, frame))
                self._silent_frames = 0 if is_speech else self._silent_frames + 1
                if self._silent_frames >= self._frames_for(self.hangover_s):
                    self._speaking = False
                    self._above = 0
                    actions.append((GateAction.END, b""))
        return actions

    def reset(self) -> None:
        self._vad.reset()
        self._pending.clear()
        self._preroll.clear()
        self._speaking = False
        self._above = self._silent_frames = 0


# --- caption events ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CaptionInterim:
    """The current utterance so far (cumulative; replaces the previous interim)."""

    text: str


@dataclass(frozen=True)
class CaptionFinal:
    text: str


@dataclass(frozen=True)
class SpeechStarted:
    """The local voice detector heard speech begin (before any words are transcribed)."""


@dataclass(frozen=True)
class SpeechEnded:
    """The local voice detector heard the speech stop (after its hangover)."""


CaptionEvent = CaptionInterim | CaptionFinal | SpeechStarted | SpeechEnded


@dataclass
class CaptionStream:
    """VAD-gated live transcription with `gemini-transcribe-live-1`."""

    api_key: str
    model: str = CAPTION_MODEL
    enabled: bool = True
    vocabulary: list[str] = field(default_factory=list)  # names to recognize (see vocabulary.py)
    language: str | None = "en-US"
    speech_events: bool = False  # also report SpeechStarted / SpeechEnded (Pi-voice mode does its own turn-taking)
    on_error: Callable[[Exception], None] = lambda error: None
    seconds_sent: float = 0.0
    tokens: dict[tuple[str, str], int] = field(default_factory=dict)
    _gate: SpeechGate = field(default_factory=SpeechGate)
    _client: genai.Client | None = None
    _session: object | None = None
    _stack: contextlib.AsyncExitStack | None = None
    _receiver: asyncio.Task[None] | None = None
    _events: asyncio.Queue[CaptionEvent] = field(default_factory=asyncio.Queue)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def _ensure_connected(self) -> None:
        if self._session is not None:
            return
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key, http_options=types.HttpOptions(api_version="v1beta"))
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.TEXT],
            input_audio_transcription=types.AudioTranscriptionConfig(
                custom_vocabulary=self.vocabulary[:1000] or None,
                language_codes=[self.language] if self.language else None),
        )
        stack = contextlib.AsyncExitStack()
        try:
            self._session = await stack.enter_async_context(
                self._client.aio.live.connect(model=self.model, config=config)
            )
        except Exception:
            await stack.aclose()
            raise
        self._stack = stack
        self._receiver = asyncio.create_task(self._receive())

    async def _receive(self) -> None:
        session = self._session
        try:
            while True:
                async for message in session.receive():  # type: ignore[union-attr]
                    if message.usage_metadata:
                        usage = message.usage_metadata
                        for direction, details in (("in", usage.prompt_tokens_details),
                                                   ("out", usage.response_tokens_details)):
                            for item in details or []:
                                key = (direction, str(item.modality.value if item.modality else "TEXT"))
                                self.tokens[key] = self.tokens.get(key, 0) + int(item.token_count or 0)
                    content = message.server_content
                    if content is None:
                        continue
                    if content.interim_input_transcription and content.interim_input_transcription.text:
                        await self._events.put(CaptionInterim(content.interim_input_transcription.text))
                    if content.input_transcription and content.input_transcription.text:
                        await self._events.put(CaptionFinal(content.input_transcription.text))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.on_error(error)
            # Stream ended (e.g. the 10-minute cap) or dropped: reconnect on the next utterance.
            self._session = None

    async def _send(self, pcm16: bytes) -> None:
        if not pcm16 or self._session is None:
            return
        self.seconds_sent += len(pcm16) / _BYTES_PER_SAMPLE / MIC_RATE
        await self._session.send_realtime_input(  # type: ignore[attr-defined]
            audio=types.Blob(data=pcm16, mime_type=f"audio/pcm;rate={MIC_RATE}")
        )

    async def feed(self, pcm16: bytes) -> None:
        """Pass every microphone chunk here; only speech reaches the transcription model."""
        if not self.enabled:
            return
        async with self._lock:
            for action, payload in self._gate.feed(pcm16):
                try:
                    if action is GateAction.START:
                        if self.speech_events:
                            self._events.put_nowait(SpeechStarted())
                        await self._ensure_connected()
                        await self._send(payload)
                    elif action is GateAction.AUDIO:
                        await self._send(payload)
                    elif action is GateAction.END:
                        if self.speech_events:
                            self._events.put_nowait(SpeechEnded())
                        if self._session is not None:
                            await self._session.send_realtime_input(audio_stream_end=True)  # type: ignore[attr-defined]
                except Exception as error:
                    self.on_error(error)
                    await self._disconnect()  # retried at the next utterance

    async def events(self) -> AsyncIterator[CaptionEvent]:
        while True:
            yield await self._events.get()

    async def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            async with self._lock:
                self._gate.reset()
                await self._disconnect()

    async def refresh(self) -> None:
        """Drop the connection so the next utterance reconnects with the current vocabulary."""
        async with self._lock:
            if not self._gate.speaking:  # never cut an utterance in the middle
                await self._disconnect()

    async def use_key(self, api_key: str) -> None:
        """Drop the connection; the next utterance connects with this key."""
        async with self._lock:
            await self._disconnect()
            self.api_key, self._client = api_key, None

    async def pause(self) -> None:
        """Listening stopped: drop any half-open utterance and the connection (re-opened on the next speech)."""
        async with self._lock:
            self._gate.reset()
            await self._disconnect()

    async def _disconnect(self) -> None:
        if self._receiver is not None:
            self._receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._receiver
            self._receiver = None
        if self._stack is not None:
            with contextlib.suppress(Exception):
                await self._stack.aclose()
            self._stack = None
        self._session = None

    async def close(self) -> None:
        await self._disconnect()

    def cost(self) -> float:
        """Paid-tier cost estimate. The model may not report usage; then estimate from seconds sent, using
        Google's stated 25 audio tokens per second and about 175 transcript tokens per minute."""
        if self.tokens:
            return sum(CAPTION_PRICE_PER_M.get(key, 0.0) * n / 1e6 for key, n in self.tokens.items())
        audio_tokens = self.seconds_sent * 25
        text_tokens = self.seconds_sent / 60 * 175
        return (audio_tokens * CAPTION_PRICE_PER_M[("in", "AUDIO")]
                + text_tokens * CAPTION_PRICE_PER_M[("out", "TEXT")]) / 1e6
