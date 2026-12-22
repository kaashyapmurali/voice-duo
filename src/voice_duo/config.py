"""Settings."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Paid-tier Gemini Live prices per 1M tokens (Gemini 3.8 Live and 4 Live, checked 2026-12-11).
LIVE_PRICE_PER_M: dict[tuple[str, str], float] = {
    ("in", "AUDIO"): 3.00,
    ("in", "TEXT"): 0.75,
    ("out", "AUDIO"): 12.00,
    ("out", "TEXT"): 4.50,
}


@dataclass(frozen=True)
class Settings:
    model: str = "gemini-3.8-live"
    key_slot: int | None = None  # which stored Gemini key to use (keys.py); None = the first one
    key_id: str | None = None  # ... or by its id, which stays the same when keys are added or removed
    allow_paid: frozenset[str] = frozenset()  # ids of the paid keys the user agreed to use
    voice_processing: bool = True
    max_session_seconds: float = 600.0  # one connection pauses after this long (resume with Enter)
    idle_disconnect_seconds: float = 90.0  # pause when nobody has spoken for this long
    live_transcription: bool = True  # speech-gated captions while the user talks
    work_start: str = "auto"  # "auto" (Pi decides), "confirming" (always ask first), "chatty" or "dictation"
    approvals: str = "key"
    pi_session: str | None = None
    end_silence_ms: int = 1000  # silence before the user's turn counts as finished
    language: str | None = "en-US"  # transcription language ("auto" to detect)
    speaker_model: str = "gemini-4-live"  # Pi-voice mode: the voice that speaks Pi's words (picked by ear)
    speaker_voice: str | None = None  # Pi-voice mode: None = the model's default voice (picked by ear)
    record_now: bool = False  # tap mode: start recording at once (the tap that started voice mode)
    turn_mode: str = "open"  # "open": hands-free, always listening · "tap": tap the talk button to start and to send
    voice: str | None = "Sulafat"  # Gemini Live voice (see VOICES); "voice" in settings.json overrides it


# Gemini Live's prebuilt voices with Google's one-word style labels (ai.google.dev speech-generation docs).
VOICES: dict[str, str] = {
    "Zephyr": "bright", "Puck": "upbeat", "Charon": "informative", "Kore": "firm", "Fenrir": "excitable",
    "Leda": "youthful", "Orus": "firm", "Aoede": "breezy", "Callirrhoe": "easy-going", "Autonoe": "bright",
    "Enceladus": "breathy", "Iapetus": "clear", "Umbriel": "easy-going", "Algieba": "smooth", "Despina": "smooth",
    "Erinome": "clear", "Algenib": "gravelly", "Rasalgethi": "informative", "Laomedeia": "upbeat",
    "Achernar": "soft", "Alnilam": "firm", "Schedar": "even", "Gacrux": "mature", "Pulcherrima": "forward",
    "Achird": "friendly", "Zubenelgenubi": "casual", "Vindemiatrix": "gentle", "Sadachbia": "lively",
    "Sadaltager": "knowledgeable", "Sulafat": "warm",
}

USER_SETTINGS = Path.home() / ".config" / "voice-duo" / "settings.json"


def user_settings() -> dict[str, Any]:
    """Choices that persist across sessions (~/.config/voice-duo/settings.json)."""
    try:
        return json.loads(USER_SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


def save_user_setting(name: str, value: Any) -> None:
    """Change one setting and keep the others."""
    USER_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    temporary = USER_SETTINGS.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps({**user_settings(), name: value}, indent=2) + "\n")
    temporary.replace(USER_SETTINGS)
