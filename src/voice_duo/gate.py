"""Response gate: hold the agent's reply briefly before it is heard, and decide whether to play it.

Why: the user's turn is sometimes a fragment (a misheard lone word, "uh", noise, a thinking pause), and the talker
answers it anyway ("Telepathy not active."). The gate holds the start of each reply for `hold_s` (about 0.4 s; the
talker already takes 0.5-1.5 s to reply) and scores how likely it is that the reply answers a fragment:

- high confidence -> drop the reply silently (the talker is told it was not played),
- medium -> do not play it; ask the talker for a short "Sorry, I missed that." instead,
- low -> play it as usual.

A reply that is only filler ("let me know if...") is dropped too. Replies the gate cannot judge (proactive results,
answers to a question the agent asked) are never held up. The scoring is plain rules, so it is predictable and
testable.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum

SHORT_REPLIES = re.compile(
    r"^\W*(yes|yeah|yep|yup|yea|yah|ya|no|nope|nah|ok|okay|sure|thanks|thank you|stop|wait|hold on|go|go ahead|"
    r"cancel|never mind|right|correct|great|cool|nice|perfect|done|next|again|repeat|what|why|how|hello|hi|hey|"
    r"one|two|three|four|first|second|third|last|\d+)\W*$", re.IGNORECASE)
FILLER_ONLY = re.compile(r"^\W*(let me know if|is there anything else|anything else|feel free|happy to help|"
                         r"how can i (help|assist)|i'?m here if)", re.IGNORECASE)
HESITATION = re.compile(r"^\W*(uh+|um+|er+|hm+|mm+|ah+|oh+)\W*$", re.IGNORECASE)


class Verdict(Enum):
    PLAY = "play"
    CLARIFY = "clarify"  # do not play; ask for a short "Sorry, I missed that."
    DROP = "drop"  # do not play; say nothing


ACK_START = re.compile(r"\s*(sure|got it|okay|ok|alright|all right|on it|will do|understood|noted|right|let me|let's|"
                       r"one sec|one moment|checking|looking|give me)\b", re.I)
# How a reply to a turn that belongs to the worker may start: an acknowledgment, never an answer.
ACK_FIRST_WORDS = {"sure", "okay", "ok", "alright", "all", "got", "on", "let", "let's", "lets", "one", "checking",
                   "looking", "give", "i'll", "ill", "right", "hmm", "good", "just", "sec", "will", "on", "sounds",
                   "absolutely", "of", "yep", "mhm", "cool", "great", "nice", "fine", "understood", "noted", "pulling",
                   "starting", "running", "asking", "digging", "having"}
INTERJECTIONS = {"hmm", "hm", "hmmm", "mm", "ah", "ahh", "oh", "uh", "um", "well", "so", "okay", "ok", "alright",
                 "right", "yeah"}
NOT_ENGLISH = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
# Seen live: "One sec, checking. * Determine language: English. * Identify intent: ... * Output: ..." -- the talker
# spoke its own reasoning about an instruction.
META_LEAK = re.compile(r"(?:^|\s)\*\s+(?:Determine|Identify|Output|Plan|Action|Intent)\b|\b(?:Determine language|"
                       r"Identify intent|Determine action)\b|\bOutput:\s*[\"']", re.I)
TOOL_SYNTAX = re.compile(r"[{}]|\b\w+_id\s*[:=]|\b(request|task)_id\b|\"\w+\"\s*:")


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    score: float
    reasons: tuple[str, ...]


def fragment_score(user_text: str, other_transcript: str = "", agent_asked: bool = False) -> tuple[float, list[str]]:
    """How likely (0..1) the user's turn is a fragment that should not get a normal reply."""
    text = user_text.strip()
    reasons: list[str] = []
    if agent_asked:
        return 0.0, ["answers the agent's question"]
    if not text:
        return 0.5, ["no transcript of the user's turn"]
    if SHORT_REPLIES.match(text):
        return 0.0, ["known short reply"]
    score = 0.0
    words = re.findall(r"[^\W_]+", text)
    if HESITATION.match(text):
        score += 0.9
        reasons.append("hesitation only")
    if len(words) <= 1:
        score += 0.5
        reasons.append("one word")
    elif len(words) == 2:
        score += 0.3
        reasons.append("two words")
    if re.search(r"[^\x00-\u024F\s\W]", text):  # characters outside Latin scripts, e.g. "月" for a mumbled "yeah"
        score += 0.4
        reasons.append("unexpected script")
    other = other_transcript.strip().lower()
    if other and other != text.lower() and not (set(re.findall(r"\w+", other)) & set(re.findall(r"\w+", text.lower()))):
        score += 0.2
        reasons.append("transcripts disagree")
    return min(score, 1.0), reasons


@dataclass
class ResponseGate:
    """Feed it the conversation's events; it says when to start playing the held reply, or to drop it."""

    hold_s: float = 0.4
    max_hold_s: float = 1.5  # wait at most this long for the reply's first words before deciding
    drop_at: float = 0.8
    clarify_at: float = 0.5
    enabled: bool = True
    _user_text: str = ""  # the talker's transcript of the user's latest turn
    _caption_text: str = ""  # the captions' transcript of the same turn
    _user_spoke_at: float = 0.0
    _last_played_at: float = 0.0
    _brain_turn: bool = False  # the user's turn is for the worker: the talker may only acknowledge it
    _cut: str | None = None
    _agent_asked: bool = False  # the agent's previous line ended with a question
    _agent_text: str = ""
    _held: list[bytes] = field(default_factory=list)
    _hold_started: float | None = None
    _decision: Decision | None = None
    _responding: bool = False  # this reply answers a user turn (otherwise it is proactive and not gated)
    _resumed: bool = False  # the user started speaking again during the hold
    # Replies to let through, one per speech request (results, questions, the clarification the gate asked for).
    # Several can be pending at once (an acknowledgment and then the worker's answer); each expires after 15 s so a
    # request that produced no speech cannot wave through a later, unrelated reply.
    _passes: list[float] = field(default_factory=list)

    def pass_next(self) -> None:
        self._passes.append(time.monotonic() + 15.0)

    # --- events ---------------------------------------------------------------------------------------------

    def user_final(self, text: str, brain_turn: bool = False) -> None:
        self._brain_turn = brain_turn
        self._user_text = text
        self._user_spoke_at = time.monotonic()

    def caption_final(self, text: str) -> None:
        self._caption_text = (self._caption_text + " " + text).strip()
        self._user_spoke_at = time.monotonic()

    def user_activity(self) -> None:
        """The user is speaking (interim caption or VAD) - matters only while a reply is held."""
        if self._hold_started is not None and self._decision is None:
            self._resumed = True

    def agent_text(self, text: str) -> None:
        self._agent_text += text
        if NOT_ENGLISH.search(self._agent_text):
            # Seen live: the talker answered in Chinese. Cut it; the caller asks for an English retry.
            if not self.silenced:
                self._cut = "not English"
            self._decision = Decision(Verdict.DROP, 1.0, ("not English",))
            self._held = []
            return
        if META_LEAK.search(self._agent_text):
            if not self.silenced:
                self._cut = "not speech"
            self._decision = Decision(Verdict.DROP, 1.0, ("reasoning in speech",))
            self._held = []
            return
        if TOOL_SYNTAX.search(self._agent_text):
            if not self.silenced:
                self._cut = "not speech"
            # Seen live: the talker spoke a tool call's arguments (",request_id:voice-duo-q1}"). Cut the rest of the turn,
            # whatever the earlier decision was.
            self._decision = Decision(Verdict.DROP, 1.0, ("tool syntax in speech",))
            self._held = []

    def agent_audio(self, chunk: bytes) -> list[bytes]:
        """Returns audio to play now (possibly earlier held chunks); holds it while the decision is pending."""
        if self._hold_started is None:
            self._hold_started = time.monotonic()
            # A reply within a few seconds of the user's turn answers it; anything else is proactive (results).
            self._responding = self.enabled and time.monotonic() - self._user_spoke_at < 6.0
            now = time.monotonic()
            self._passes = [until for until in self._passes if until > now]
            if self._passes:
                self._passes.pop(0)
                self._decision = Decision(Verdict.PLAY, 0.0, ("requested clarification",))
            elif not self._responding and not (self.enabled and now - self._last_played_at < 5.0):
                self._decision = Decision(Verdict.PLAY, 0.0, ("proactive",))
            # Otherwise held until its first words: a spontaneous reply right after voice-duo spoke may be a second
            # acknowledgment ("Got it, adding those." then "Sure, after that step.").
        if self._decision is None:
            self._held.append(chunk)
            return []
        if self._decision.verdict is Verdict.PLAY:
            released, self._held = [*self._held, chunk], []
            return released
        return []  # dropped or replaced

    def poll(self) -> tuple[Decision | None, list[bytes]]:
        """Call often (every ~50 ms). Returns (a new decision, audio to play now)."""
        if self._decision is not None or self._hold_started is None:
            return None, []
        held = time.monotonic() - self._hold_started
        if held < self.hold_s:
            return None, []
        if not self._resumed and not re.search(r"\w", self._agent_text) and held < self.max_hold_s:
            return None, []  # judge the reply only once it has words; a silent turn says nothing anyway
        if (self._brain_turn and self._responding and not self._resumed and held < self.max_hold_s
                and len(re.findall(r"[\w']+", self._agent_text)) < 5 and not re.search(r"[.!?]", self._agent_text)):
            return None, []  # a worker turn: judge the first sentence, not just "Sure,"
        self._decision = self.decide()
        if self._decision.verdict is Verdict.PLAY:
            released, self._held = self._held, []
            return self._decision, released
        self._held = []
        return self._decision, []

    def decide(self) -> Decision:
        if self._resumed:
            return Decision(Verdict.DROP, 1.0, ("the user resumed speaking",))
        if not re.search(r"\w", self._agent_text):
            return Decision(Verdict.DROP, 0.0, ("no words in the reply",))  # silence: never replace with "Sorry"
        if not self._responding:  # spontaneous speech right after voice-duo spoke: only the repeat check applies
            if ACK_START.match(self._agent_text) and self._last_played_at > self._user_spoke_at:
                return Decision(Verdict.DROP, 0.9, ("second acknowledgment",))
            return Decision(Verdict.PLAY, 0.0, ("proactive",))
        if FILLER_ONLY.match(self._agent_text):
            return Decision(Verdict.DROP, 0.9, ("filler-only reply",))
        if self._brain_turn:
            words = re.findall(r"[a-z']+", self._agent_text.lower())
            while words and words[0] in INTERJECTIONS:
                words = words[1:]  # "Hmm, one sec." is an acknowledgment; "Oh, yes, it's closed" is not
            if not words and len(re.findall(r"[a-z']+", self._agent_text.lower())) < 3:
                words = ["hmm"]  # only an interjection so far: fine
            first = words[:1]
            sentence = re.split(r"(?<=[.!?])\s", self._agent_text.strip(), maxsplit=1)[0]
            if "?" in sentence or len(re.findall(r"[\w']+", sentence)) > 7:
                # Seen live: "Okay, let's get started." got "Sure, what would you like to work on?" while the worker
                # was already answering. An acknowledgment is short and asks nothing.
                return Decision(Verdict.DROP, 0.95, ("answered instead of the worker",))
            if first and first[0] not in ACK_FIRST_WORDS:
                # Seen live: asked "could you close the other agent's pane?", the talker said "Yes, it's closed" on
                # its own while the worker had not done anything yet. Only the worker answers such turns.
                return Decision(Verdict.DROP, 0.95, ("answered instead of the worker",))
        if (ACK_START.match(self._agent_text) and self._last_played_at > self._user_spoke_at
                and time.monotonic() - self._last_played_at < 5.0):
            # Seen in the suite: "Got it, I'll run the tests afterward." then "Sure, after that."
            return Decision(Verdict.DROP, 0.9, ("second acknowledgment",))
        user = self._caption_text or self._user_text
        other = self._user_text if self._caption_text else ""
        score, reasons = fragment_score(user, other, self._agent_asked)
        if score >= self.drop_at:
            return Decision(Verdict.DROP, score, tuple(reasons))
        if score >= self.clarify_at:
            return Decision(Verdict.CLARIFY, score, tuple(reasons))
        return Decision(Verdict.PLAY, score, tuple(reasons) or ("normal turn",))

    def cut_turn(self) -> None:
        """voice-duo stopped this reply for an urgent update: play nothing more of it."""
        self._decision = Decision(Verdict.DROP, 1.0, ("cut for an update",))
        self._held = []

    def take_cut(self) -> str | None:
        """A reason the current reply was cut mid-way (e.g. "not English"), once, for the caller to act on."""
        cut, self._cut = self._cut, None
        return cut

    def turn_end(self) -> str:
        """The agent's turn ended; returns its text and resets for the next turn."""
        text = self._agent_text.strip()
        played = self._decision is None or self._decision.verdict is Verdict.PLAY
        if played and text:
            self._agent_asked = text.endswith("?")
            self._last_played_at = time.monotonic()
        self._agent_text = ""
        self._held = []
        self._hold_started = None
        self._decision = None
        self._responding = False
        self._resumed = False
        self._caption_text = ""
        return text

    def interrupted(self) -> None:
        self.turn_end()

    @property
    def holding(self) -> bool:
        return self._hold_started is not None and self._decision is None

    @property
    def silenced(self) -> bool:
        """The current reply was dropped or replaced: nothing of it should be shown or played."""
        return self._decision is not None and self._decision.verdict is not Verdict.PLAY
