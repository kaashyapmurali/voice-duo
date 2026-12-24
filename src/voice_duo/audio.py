"""Async bridge to the native audio helper (`build/voice-duo-audio stream`).

The helper owns the microphone and speaker (with macOS voice processing, i.e. echo cancellation) and talks to this
process through framed binary messages on its stdin and stdout: a 1-byte type, a 4-byte little-endian payload
length, then the payload. See ``helpers/voice-duo-audio/main.swift`` for the protocol.
"""

from __future__ import annotations

import asyncio
import json
import struct
import subprocess
from collections.abc import Callable, AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HELPER_SOURCE = REPO / "helpers" / "voice-duo-audio" / "main.swift"
HELPER_BINARY = REPO / "build" / "voice-duo-audio"

MIC_RATE = 16_000  # Hz, 16-bit mono PCM from the helper
SPEAKER_RATE = 24_000  # Hz, 16-bit mono PCM to the helper
_HEADER = struct.Struct("<cI")


class HelperBuildFailed(RuntimeError):
    """The Swift audio helper could not be compiled, usually because Apple's command line tools are missing."""


def ensure_helper() -> Path:
    """Compile the Swift helper if it is missing or older than its source."""
    if not HELPER_BINARY.exists() or HELPER_BINARY.stat().st_mtime < HELPER_SOURCE.stat().st_mtime:
        HELPER_BINARY.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["swiftc", "-O", "-suppress-warnings", str(HELPER_SOURCE), "-o", str(HELPER_BINARY)], check=True
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise HelperBuildFailed(
                "the audio helper could not be built. Install Apple's command line tools (xcode-select --install)"
            ) from error
    return HELPER_BINARY


class MicrophoneDenied(RuntimeError):
    """The user has not allowed the terminal app to use the microphone."""


@dataclass
class FlushReport:
    """What the speaker actually played of the stream that a flush cut off."""

    played_frames: int
    scheduled_frames: int

    @property
    def played_seconds(self) -> float:
        return self.played_frames / SPEAKER_RATE

    @property
    def scheduled_seconds(self) -> float:
        return self.scheduled_frames / SPEAKER_RATE


@dataclass
class AudioBridge:
    """Runs the helper and exposes microphone chunks, playback and barge-in flushes."""

    voice_processing: bool = True
    info: dict[str, object] = field(default_factory=dict)
    _proc: asyncio.subprocess.Process | None = None
    _mic: asyncio.Queue[bytes] = field(default_factory=lambda: asyncio.Queue(maxsize=200))
    _flushes: asyncio.Queue[FlushReport] = field(default_factory=asyncio.Queue)
    _reader: asyncio.Task[None] | None = None
    _ready: asyncio.Event = field(default_factory=asyncio.Event)
    _asking: bool = False  # macOS is asking the user for microphone access
    _denied: bool = False

    async def start(self, on_wait: Callable[[], None] = lambda: None) -> None:
        """Open the microphone and speaker. `on_wait` is called if macOS asks the user for access first."""
        helper = await asyncio.to_thread(ensure_helper)
        self._proc = await asyncio.create_subprocess_exec(
            str(helper), "stream", "--vp", "on" if self.voice_processing else "off",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        self._reader = asyncio.create_task(self._read_frames())
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=10)
        except TimeoutError:
            raise TimeoutError("the audio helper did not start") from None
        if self._asking and self._ready.is_set():
            self._ready.clear()
            on_wait()
            await asyncio.wait_for(self._ready.wait(), timeout=180)  # people need time to read the question
        if self._denied:
            raise MicrophoneDenied
        if not self.info:
            raise TimeoutError("the audio helper stopped before it was ready")

    async def _read_frames(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout
        try:
            while True:
                header = await stdout.readexactly(_HEADER.size)
                kind, length = _HEADER.unpack(header)
                payload = await stdout.readexactly(length) if length else b""
                if kind == b"M":
                    if self._mic.full():  # drop the oldest chunk rather than stall the helper
                        self._mic.get_nowait()
                    self._mic.put_nowait(payload)
                elif kind == b"W":
                    self._asking = True
                    self._ready.set()
                elif kind == b"D":
                    self._denied = True
                    self._ready.set()
                elif kind == b"R":
                    self.info = json.loads(payload)
                    self._ready.set()
                elif kind == b"X":
                    data = json.loads(payload)
                    self._flushes.put_nowait(FlushReport(int(data["played_frames"]), int(data["scheduled_frames"])))
        except asyncio.IncompleteReadError:
            self._ready.set()  # the helper ended: don't wait for it

    async def mic_chunks(self) -> AsyncIterator[bytes]:
        """Yield microphone audio (16 kHz, 16-bit mono PCM) as it arrives."""
        while True:
            yield await self._mic.get()

    async def _send(self, kind: bytes, payload: bytes = b"") -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(_HEADER.pack(kind, len(payload)) + payload)
        await self._proc.stdin.drain()

    async def play(self, pcm16_24k: bytes) -> None:
        """Queue speaker audio (24 kHz, 16-bit mono PCM)."""
        await self._send(b"A", pcm16_24k)

    async def flush(self) -> FlushReport:
        """Stop playback at once (barge-in); return how much of the cut stream was heard."""
        await self._send(b"F")
        return await asyncio.wait_for(self._flushes.get(), timeout=5)

    async def close(self) -> None:
        if self._proc is None:
            return
        try:
            await self._send(b"Q")
            self._proc.stdin.close()  # type: ignore[union-attr]
            await asyncio.wait_for(self._proc.wait(), timeout=5)
        except (ConnectionResetError, BrokenPipeError, TimeoutError):
            self._proc.kill()
        if self._reader is not None:
            self._reader.cancel()
