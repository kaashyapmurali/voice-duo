"""Where the talker's current reply is in the user's ears: which words have been heard so far.

Gemini Live generates speech faster than it plays, so several seconds of a reply can be scheduled but not yet heard.
To stop a reply at a natural point (the end of the sentence being heard) when an urgent update arrives, we line up
the reply's transcript with its audio and the audio with the wall-clock time it plays.

The transcript arrives in pieces; each piece is matched to how much audio had arrived with it. Transcription tends to
come slightly after its audio, so a sentence end is placed a little before the audio that came with it (MARGIN_S).
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field

SPEAKER_RATE = 24_000  # Hz, 16-bit mono
BYTES_PER_S = SPEAKER_RATE * 2
MARGIN_S = 0.15
SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
CLAUSE_END = re.compile(r"[,;:—](?=\s)")


def script_words_heard(heard: str, script: str) -> int:
    """How many words of `script` the `heard` transcript covers, compared by letters: the voice's transcript drops
    spaces ("andready", "doyou"), so counting its words made the highlight fall behind. Words it writes differently
    (numbers) are skipped until a longer word matches again."""
    letters = re.sub(r"[^a-z0-9]", "", heard.lower())
    pos = count = 0
    for i, word in enumerate(script.split(), 1):
        w = re.sub(r"[^a-z0-9]", "", word.lower())
        if pos >= len(letters) or i - count > 6:
            break
        in_order = i == count + 1
        if in_order and letters.startswith(w, pos):
            pos, count = pos + len(w), i
        elif in_order and w.startswith(letters[pos:]):
            break  # this word is being said right now
        elif len(w) >= 4 and (at := letters.find(w, pos, pos + 30)) >= 0:
            pos, count = at + len(w), i
        # Otherwise skip it. Short words never match out of order: the "a" of a half-said "and" used to match a later
        # "a", and everything up to it lit up for a moment.
    return count


@dataclass
class SpeechTrack:
    """Text-to-audio-to-time alignment for the current (or most recent) reply."""

    text: str = ""
    _received: int = 0  # audio bytes of this reply received so far
    _marks: list[tuple[int, int]] = field(default_factory=list)  # (text length, audio bytes received with it)
    _scheduled: list[tuple[int, float, int]] = field(default_factory=list)  # (audio offset, play start, bytes)
    _offset: int = 0  # audio bytes of this reply handed to the speaker
    _ended: bool = False  # the reply's generation is complete; the next audio or text starts a new reply

    def reply_ended(self) -> None:
        self._ended = True

    def _maybe_new_reply(self) -> None:
        if self._ended:
            self.text, self._received, self._marks, self._scheduled, self._offset = "", 0, [], [], 0
            self._ended = False

    def audio_received(self, n_bytes: int) -> None:
        self._maybe_new_reply()
        self._received += n_bytes

    def text_received(self, piece: str) -> None:
        self._maybe_new_reply()
        self.text += piece
        self._marks.append((len(self.text), self._received))

    def audio_scheduled(self, n_bytes: int, start: float) -> None:
        """A chunk of this reply was handed to the speaker and starts playing at `start` (monotonic time)."""
        self._scheduled.append((self._offset, start, n_bytes))
        self._offset += n_bytes

    # --- mapping ---------------------------------------------------------------------------------------------

    def _audio_offset_of(self, char_index: int) -> int | None:
        """Audio offset where the text up to `char_index` has been spoken, or None if not generated yet."""
        previous = 0
        for length, received in self._marks:
            if length >= char_index:
                return max(previous, received - int(MARGIN_S * BYTES_PER_S))
            previous = received
        return None

    def _play_time(self, offset: int) -> float | None:
        for start_offset, start, n in self._scheduled:
            if start_offset <= offset < start_offset + n:
                return start + (offset - start_offset) / BYTES_PER_S
        if self._scheduled and offset == self._offset:  # exactly the end of what is scheduled
            start_offset, start, n = self._scheduled[-1]
            return start + n / BYTES_PER_S
        return None

    def heard_index(self, now: float | None = None) -> int:
        """How much of the text has been heard by `now` (an estimate, at piece granularity)."""
        now = time.monotonic() if now is None else now
        heard = 0
        for length, received in self._marks:
            t = self._play_time(max(0, received - int(MARGIN_S * BYTES_PER_S)))
            if t is None or t > now:
                break
            heard = length
        return heard

    def heard_words(self, now: float | None = None) -> int:
        return len(self.heard_text(now).split())

    def heard_text(self, now: float | None = None) -> str:
        """The part of the text heard by `now`, interpolated within the transcript piece being played
        (pieces are a few words long), for word-by-word highlighting on screen."""
        now = time.monotonic() if now is None else now
        margin = int(MARGIN_S * BYTES_PER_S)
        prev_len, prev_t = 0, self._play_time(0)  # the line starts playing with its first audio
        for length, received in self._marks:
            t = self._play_time(max(0, received - margin))
            if t is None:
                break
            if t > now:
                if prev_t is None or t <= prev_t:
                    return self.text[:prev_len]
                frac = max(0.0, min(1.0, (now - prev_t) / (t - prev_t)))
                return self.text[:prev_len + int(frac * (length - prev_len))]
            prev_len, prev_t = length, t
        return self.text[:prev_len]

    def next_boundary(self, after: float, clauses: bool = False) -> tuple[int, float] | None:
        """The first sentence end (or clause end) heard after time `after`: (text index, play time)."""
        pattern = CLAUSE_END if clauses else SENTENCE_END
        for match in pattern.finditer(self.text):
            index = match.end()
            offset = self._audio_offset_of(index)
            if offset is None:
                return None  # not generated yet
            t = self._play_time(offset)
            if t is None:
                return None  # not scheduled yet (held, or still arriving)
            if t >= after:
                return index, t
        return None

    @property
    def generation_done(self) -> bool:
        """The reply has been fully generated (it may still be playing)."""
        return self._ended

    @property
    def playing_until(self) -> float:
        if not self._scheduled:
            return 0.0
        start_offset, start, n = self._scheduled[-1]
        return start + n / BYTES_PER_S


async def wait_for_cut_point(track: SpeechTrack, max_wait: float = 4.0, lead: float = 0.08) -> int | None:
    """Wait until the end of the sentence being heard, and return the text index there.

    Returns None if the reply finishes playing first (nothing to cut). If no sentence ends within `max_wait`, cuts at
    the next clause end (a comma), or at the current word after `max_wait` plus one second.
    """
    deadline = time.monotonic() + max_wait
    while True:
        now = time.monotonic()
        if track.playing_until <= now:
            return None
        found = track.next_boundary(now + lead) or (track.next_boundary(now + lead, clauses=True)
                                                    if now >= deadline else None)
        if found is not None:
            index, at = found
            await asyncio.sleep(max(0.0, at - time.monotonic()))
            return index if track.playing_until > time.monotonic() else None
        if now >= deadline + 1.0:
            return track.heard_index(now)
        await asyncio.sleep(0.05)
