"""Non-verbal cues: short sounds that say "heard you" and "thinking", never words.

In Pi-voice mode the first spoken words take a few seconds (Pi writes them). A soft two-tone chime marks that the
user's turn went to Pi, and if Pi has not started speaking after a moment, a low, muted swell every few seconds says it is still working. Both are
generated here (no API, no latency) as 24 kHz 16-bit mono PCM, the speaker's format.
"""

from __future__ import annotations

import numpy as np

RATE = 24_000


def _tone(freq: float, seconds: float, volume: float) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    wave = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t)  # a soft overtone, less beepy
    envelope = np.minimum(1.0, t / 0.01) * np.exp(-t * 9.0)  # quick attack, gentle decay (a bell, not a beep)
    return volume * wave * envelope


def _pcm(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def heard_chime(volume: float = 0.10) -> bytes:
    """Two soft rising notes (about 0.25 s): the user's turn went to Pi."""
    first = _tone(660.0, 0.16, volume)
    second = _tone(880.0, 0.22, volume)
    gap = int(RATE * 0.07)
    out = np.zeros(gap + len(second))
    out[: len(first)] += first
    out[gap:] += second
    return _pcm(out)


def thinking_pulse(volume: float = 0.03) -> bytes:
    """A low, muted swell (about 1.6 s, no attack, so it never beeps): Pi is still working on its answer."""
    t = np.arange(int(RATE * 1.6)) / RATE
    swell = np.sin(np.pi * t / t[-1]) ** 2  # rises and falls
    wave = np.sin(2 * np.pi * 196.0 * t) + 0.35 * np.sin(2 * np.pi * 294.0 * t)
    return _pcm(volume * swell * wave)
