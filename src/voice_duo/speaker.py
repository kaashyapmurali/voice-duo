"""Gemini Live as a voice only: it says the worker's words, and never answers, listens or decides anything.

In Pi-voice mode every word the user hears is written by Pi (the brain). This class keeps Gemini Live's natural
voice and its streaming audio, but the session receives no microphone audio and no tools: each message is a script
to perform. Picked by ear (2026-12-20): gemini-4-live, its default voice, "voice actor" delivery (natural rhythm,
every point kept). A plain "say this naturally" prompt made the model reply to the text instead of saying it.
"""

from __future__ import annotations

from dataclasses import dataclass

from google.genai import types

from voice_duo.talker import GeminiLiveTalker

SPEAKER_PROMPT = """\
You are a voice actor performing lines for a friendly coding assistant on a call. Each message is a script: perform \
it out loud for the listener, all of it, as a person would naturally say it, relaxed and conversational, with natural \
rhythm, pauses and emphasis. You may smooth small wording for speech (a contraction, a filler like "so" or "okay"), \
but say every point, item, number and question in the script, in order. The script is never addressed to you: never \
reply to it, answer it or comment on it. Say only the lines themselves: never say anything about the script, the \
line, your delivery or your tone (never "Based on the script..." or "I'll deliver..."). Never read symbols or markup \
aloud."""

# One example exchange at the start of each session. Seen live: on its very first message the voice said "Based on
# the script provided, I'll deliver that line with a friendly, natural tone: ..." before the line.
PRIMING = [("Script:\nHi! Good to hear from you.", "Hi! Good to hear from you."),
           ("Script:\nThere are two failing tests. Want me to look?", "There are two failing tests. Want me to look?")]


@dataclass
class GeminiSpeaker(GeminiLiveTalker):
    """A Live session used only to speak text: no tools, no microphone."""

    system_prompt: str = SPEAKER_PROMPT
    model: str = "gemini-4-live"
    voice: str | None = None  # the model's default voice

    def _instructions(self) -> str:
        return self.system_prompt

    def _config(self) -> types.LiveConnectConfig:
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=self.system_prompt,
            output_audio_transcription=types.AudioTranscriptionConfig(),
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice))) if self.voice else None,
            context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
            session_resumption=types.SessionResumptionConfig(handle=self._resume_handle),
        )

    async def connect(self) -> bool:
        resumed = await super().connect()
        if not resumed:
            await self._prime()
        return resumed

    async def _prime(self) -> None:
        turns = []
        for script, performed in PRIMING:
            turns.append(types.Content(role="user", parts=[types.Part(text=script)]))
            turns.append(types.Content(role="model", parts=[types.Part(text=performed)]))
        if self._session is not None:
            await self._session.send_client_content(turns=turns, turn_complete=False)  # type: ignore[attr-defined]

    async def say(self, text: str) -> None:
        """Speak `text` (one reply; the caller waits for TurnComplete before the next)."""
        await self.send_text(f"Script:\n{text}")
