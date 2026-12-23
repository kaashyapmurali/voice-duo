"""Pi-voice mode with fakes: every turn goes to Pi, Pi's words are spoken, barge-in, questions, the hold line."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voice_duo.captions import CaptionFinal, CaptionInterim, SpeechEnded, SpeechStarted
from voice_duo.config import Settings
from voice_duo.keys import Key
from voice_duo.orchestrator import ApprovalMode
from voice_duo.pi_voice import HOLD_LINE, PiVoiceLoop
from voice_duo.talker import AgentAudio, AgentText, ConnectionFailed, TurnComplete
from voice_duo.trace import TraceLog
from voice_duo.worker import AssistantText, RunStarted, Settled, UIRequest


@dataclass
class FakeCaptions:
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    seconds_sent: float = 0.0

    async def events(self):
        while True:
            yield await self.queue.get()

    async def feed(self, chunk: bytes) -> None: ...
    async def pause(self) -> None: ...
    def cost(self) -> float:
        return 0.0


@dataclass
class FakeSpeaker:
    """Speaks each text as 0.5 s of audio, with its words as the transcript."""

    said: list[str] = field(default_factory=list)
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    connected: bool = True

    async def connect(self) -> bool:
        return False

    async def say(self, text: str) -> None:
        self.said.append(text)
        await self.queue.put(AgentText(text))
        await self.queue.put(AgentAudio(bytes(24_000)))  # 0.5 s
        await self.queue.put(TurnComplete())

    async def events(self):
        while True:
            yield await self.queue.get()

    async def close(self) -> None: ...


@dataclass
class FakeBridge:
    flushed: int = 0

    async def mic_chunks(self):
        await asyncio.Event().wait()
        yield b""

    async def play(self, audio: bytes) -> None: ...

    async def flush(self) -> None:
        self.flushed += 1


@dataclass
class FakeWorker:
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    prompts: list[str] = field(default_factory=list)
    steers: list[str] = field(default_factory=list)
    answers: list[tuple[str, dict]] = field(default_factory=list)

    async def prompt(self, text: str) -> str:
        self.prompts.append(text)
        return "started"

    async def steer(self, text: str) -> None:
        self.steers.append(text)

    async def respond_ui(self, request_id: str, response: dict[str, Any]) -> None:
        self.answers.append((request_id, response))

    async def events(self):
        while True:
            yield await self.queue.get()


class NullView:
    def __getattr__(self, name: str):
        return lambda *args, **kwargs: None


def make(tmp_path: Path) -> tuple[PiVoiceLoop, FakeCaptions, FakeSpeaker, FakeWorker, FakeBridge]:
    captions, speaker, worker, bridge = FakeCaptions(), FakeSpeaker(), FakeWorker(), FakeBridge()
    loop = PiVoiceLoop(settings=Settings(), speaker=speaker, captions=captions, bridge=bridge,  # type: ignore[arg-type]
                       worker=worker, trace=TraceLog(tmp_path), view=NullView(), end_grace_s=0.05)  # type: ignore[arg-type]
    loop.listening = True
    return loop, captions, speaker, worker, bridge


async def user_says(captions: FakeCaptions, text: str) -> None:
    await captions.queue.put(SpeechStarted())
    await captions.queue.put(CaptionInterim(text))
    await captions.queue.put(SpeechEnded())
    await captions.queue.put(CaptionFinal(text))


def test_every_turn_goes_to_pi_and_pi_is_spoken(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await user_says(captions, "Hey, how's it going?")  # small talk goes to Pi too
        await asyncio.sleep(0.3)
        assert worker.prompts == ["Hey, how's it going?"]
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantText("Pretty good! What are we working on?\n---\n`notes`"))
        await worker.queue.put(Settled(False))
        await asyncio.sleep(0.2)
        assert speaker.said == ["Pretty good! What are we working on?"]  # nothing after "---"
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_barge_in_cuts_and_tells_pi_what_was_heard(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, bridge = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(AssistantText("There are five items. One, the late fee. Two, search. Three, CSV."))
        await asyncio.sleep(0.15)
        assert loop.speaking
        await captions.queue.put(SpeechStarted())
        await captions.queue.put(CaptionInterim("wait, what about"))  # real words while voice-duo talks
        await asyncio.sleep(0.1)
        assert bridge.flushed == 1 and not loop.speaking
        await captions.queue.put(SpeechEnded())
        await captions.queue.put(CaptionFinal("Wait, what about renewals?"))
        await asyncio.sleep(0.3)
        assert worker.prompts[-1].startswith("Wait, what about renewals?") and "interrupted" in worker.prompts[-1]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_backchannel_does_not_cut(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, _, worker, bridge = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(AssistantText("A long answer goes here."))
        await asyncio.sleep(0.15)
        await captions.queue.put(CaptionInterim("mm-hm"))
        await asyncio.sleep(0.1)
        assert bridge.flushed == 0
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_approval_by_voice_needs_a_key_in_key_mode(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        loop.approval_mode = ApprovalMode.KEY
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(UIRequest("q1", "confirm", {"title": "Approve: commit changes?"}))
        await asyncio.sleep(0.1)
        assert "commit changes" in speaker.said[-1]
        await asyncio.sleep(0.6)  # let it finish speaking
        await user_says(captions, "Yes.")
        await asyncio.sleep(0.3)
        assert worker.answers == [] and "Enter" in speaker.said[-1]
        await loop.answer_key("yes")
        assert worker.answers == [("q1", {"confirmed": True})]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_choice_answered_in_own_words(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(UIRequest("q2", "select", {"title": "Empty list?",
                                                          "options": ["Raise ValueError", "Return NaN"]}))
        await asyncio.sleep(0.7)
        await user_says(captions, "It should raise a value error.")
        await asyncio.sleep(0.3)
        assert worker.answers == [("q2", {"value": "Raise ValueError"})]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_hold_line_when_pi_is_busy(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        loop.hold_after_s = 0.3
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(RunStarted())
        await asyncio.sleep(0.05)
        await user_says(captions, "How's the benchmark going?")
        await asyncio.sleep(0.8)
        assert worker.steers == ["How's the benchmark going?"] and speaker.said[-1] == HOLD_LINE
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_echo_is_not_a_turn(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(AssistantText("Shelfwise is a lending system for community libraries."))
        await asyncio.sleep(0.15)
        await captions.queue.put(SpeechStarted())
        await captions.queue.put(SpeechEnded())
        await captions.queue.put(CaptionFinal("shelf"))  # voice-duo's own voice through the mic
        await asyncio.sleep(0.3)
        assert worker.prompts == []
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_opening_spoken_early_then_only_the_say_line(tmp_path: Path) -> None:
    """Fixes 1 and 2: the first sentence is spoken while Pi is still writing; of the long answer, only "Say:"."""
    from voice_duo.worker import AssistantPartial

    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await user_says(captions, "What are the open issues?")
        await asyncio.sleep(0.3)
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantPartial("Sure, let me pull up the issues. Then", msg=1))
        await asyncio.sleep(0.1)
        assert speaker.said == ["Sure, let me pull up the issues."]  # before the message is even finished
        await worker.queue.put(AssistantText("Sure, let me pull up the issues.", msg=1))
        await worker.queue.put(AssistantText(
            "There are five open issues:\n1. **Late fee** (`loans.py`)\n2. Search\n3. CSV\n4. Renewals\n5. Speed\n\n"
            "Say: Five open issues; the two bugs are quick wins. Want me to start with those?", msg=2))
        await worker.queue.put(Settled(False))
        await asyncio.sleep(1.5)
        assert speaker.said == ["Sure, let me pull up the issues.",
                                "Five open issues; the two bugs are quick wins. Want me to start with those?"]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_no_hold_line_when_pi_was_idle(tmp_path: Path) -> None:
    """Fix 3. Seen live: the hold line fired while Pi was simply taking four seconds to write."""
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        loop.hold_after_s = 0.2
        runner = asyncio.create_task(loop.run())
        await user_says(captions, "Explain it like I'm five.")
        await asyncio.sleep(0.15)
        await worker.queue.put(RunStarted())  # Pi starts on this very turn
        await asyncio.sleep(0.6)
        assert HOLD_LINE not in speaker.said
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_unfinished_turn_waits_for_the_rest(tmp_path: Path) -> None:
    """Fix 5: "...another agent to check if" is not sent; the rest of the sentence joins it."""
    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        loop.unfinished_wait_s = 0.4
        runner = asyncio.create_task(loop.run())
        await user_says(captions, "Can you spin up another agent to check if")
        await asyncio.sleep(0.2)
        assert worker.prompts == []
        await user_says(captions, "the tests pass?")
        await asyncio.sleep(0.8)
        assert worker.prompts == ["Can you spin up another agent to check if the tests pass?"]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_thinking_cue_until_pi_speaks(tmp_path: Path) -> None:
    """A chime when the turn goes to Pi, pulses while it writes, nothing once its words start."""
    async def scenario() -> None:
        loop, captions, speaker, worker, bridge = make(tmp_path)
        cues: list[float] = []

        async def play_cue(pcm: bytes) -> None:
            cues.append(asyncio.get_running_loop().time())
        bridge.play_cue = play_cue  # type: ignore[attr-defined]
        loop.pulse_times = (0.1, 0.2)
        runner = asyncio.create_task(loop.run())
        await user_says(captions, "Explain the late fee bug.")
        await asyncio.sleep(0.75)
        assert len(cues) == 3 and loop.current_status().thinking  # the chime and two sounds, then no more
        await worker.queue.put(AssistantText("Sure, here it is."))
        await asyncio.sleep(0.3)
        count = len(cues)
        await asyncio.sleep(0.6)
        assert len(cues) == count and not loop.current_status().thinking  # Pi speaks: no more cues
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_tap_to_talk_sends_on_the_second_tap(tmp_path: Path) -> None:
    """Tap mode: the first tap records, the second sends at once, even if the sentence sounds unfinished."""
    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        loop.turn_mode = "tap"
        loop.unfinished_wait_s = 5.0  # would delay "...check if" in hands-free mode
        runner = asyncio.create_task(loop.run())
        await loop.press_talk()
        assert loop.recording and loop.current_status().recording
        await captions.queue.put(SpeechStarted())
        await captions.queue.put(CaptionInterim("can you check if"))
        await loop.press_talk()  # send
        assert not loop.recording
        await captions.queue.put(SpeechEnded())
        await captions.queue.put(CaptionFinal("Can you check if"))
        await asyncio.sleep(0.4)
        assert worker.prompts == ["Can you check if"]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_back_to_back_lines_are_one_answer_on_screen(tmp_path: Path) -> None:
    """Seen live: the pause between Pi's opening and the rest closed the box, so the rest was never highlighted."""
    class View(NullView):
        def __init__(self) -> None:
            self.events: list[str] = []

        def agent_text(self, text: str) -> None:
            self.events.append(text.strip())

        def agent_done(self) -> None:
            self.events.append("DONE")

    async def scenario() -> None:
        loop, _, _, worker, _ = make(tmp_path)
        loop.view = view = View()  # type: ignore[assignment]
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(AssistantText("Hey, going well!"))
        await worker.queue.put(AssistantText("What are we working on?"))
        await asyncio.sleep(1.6)
        assert view.events == ["Hey, going well!", "What are we working on?", "DONE"]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


class KeyedSpeaker(FakeSpeaker):
    """Works only with the keys in `good`; with another key the connection fails as a used-up key does."""

    def __init__(self, key: str, good: set[str]) -> None:
        super().__init__(connected=key in good)
        self.key, self.good, self.keys_used = key, good, [key]

    async def use_key(self, api_key: str) -> None:
        self.key, self.connected = api_key, False
        self.keys_used.append(api_key)

    async def connect(self) -> bool:
        if self.key not in self.good:
            raise RuntimeError("1011 You exceeded your current quota")
        self.connected = True
        return False

    async def say(self, text: str) -> None:
        if self.key in self.good:
            await super().say(text)
        else:
            self.connected = False
            await self.queue.put(ConnectionFailed("1011 You exceeded your current quota"))
            await self.queue.put(ConnectionFailed("1011 You exceeded your current quota"))  # reported twice


class KeyView(NullView):
    def __init__(self) -> None:
        self.switched: list[tuple] = []
        self.problems: list[tuple] = []

    def key_switched(self, *args: object) -> None:
        self.switched.append(args)

    def key_problem(self, *args: object) -> None:
        self.problems.append(args)


def _with_keys(tmp_path: Path, good: set[str], free: dict[int, str]) -> tuple[PiVoiceLoop, KeyedSpeaker, FakeWorker, KeyView]:
    loop, captions, _, worker, _ = make(tmp_path)
    speaker, view = KeyedSpeaker("one", good), KeyView()

    async def use_key(api_key: str) -> None: ...

    captions.use_key = use_key  # type: ignore[attr-defined]
    loop.speaker, loop.view = speaker, view  # type: ignore[assignment]
    loop.next_key = lambda tried: next((Key(s, v) for s, v in free.items() if s not in tried), None)
    return loop, speaker, worker, view


def test_used_up_key_moves_to_the_next_working_one_and_repeats_the_line(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, speaker, worker, view = _with_keys(tmp_path, {"three"}, {1: "one", 2: "two", 3: "three"})
        speaker.connected = True  # connected with key 1, which runs out on the next line
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantText("The tests pass."))
        await worker.queue.put(Settled(False))
        await asyncio.sleep(0.5)
        assert speaker.keys_used == ["one", "two", "three"]  # key 2 was used up too
        assert speaker.said == ["The tests pass."] and view.switched == [("limit", 1, 3, False, "")]
        assert loop.current_status().tier == "key 3" and not runner.done()
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_no_free_key_left_stops_and_says_so(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, _, _, view = _with_keys(tmp_path, set(), {1: "one", 2: "two"})
        loop.listening = False
        await loop.start_listening()  # the first connection already fails
        reason = await asyncio.wait_for(loop.run(), timeout=2)
        assert reason == "key 2: limit" and view.problems == [("limit", 2, {1, 2})] and view.switched == []

    asyncio.run(scenario())


def test_words_begun_before_the_question_are_not_its_answer(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        loop.approval_mode = ApprovalMode.VOICE
        runner = asyncio.create_task(loop.run())
        await captions.queue.put(SpeechStarted())
        await asyncio.sleep(0.05)
        await worker.queue.put(UIRequest("q1", "confirm", {"title": "Approve: push to a remote?"}))
        await asyncio.sleep(0.05)
        await captions.queue.put(SpeechEnded())
        await captions.queue.put(CaptionFinal("Yes."))
        await asyncio.sleep(0.3)
        assert worker.answers == [] and "q1" in loop.pending
        loop.expire("q1")  # Pi gave up waiting
        await loop.answer_key("yes", "q1")
        assert worker.answers == [] and not loop.pending
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_tap_mode_sends_only_on_the_second_tap(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        loop.turn_mode = "tap"
        runner = asyncio.create_task(loop.run())
        await loop.press_talk()
        await user_says(captions, "Look at the parser.")
        await asyncio.sleep(0.4)
        assert worker.prompts == []  # a pause while recording is not the end
        await user_says(captions, "And the tests.")
        await asyncio.sleep(0.2)
        await loop.press_talk()
        await asyncio.sleep(0.3)
        assert worker.prompts == ["Look at the parser. And the tests."]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_a_limit_can_pass_so_the_key_is_tried_again_later(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, speaker, _, view = _with_keys(tmp_path, {"one", "two"}, {1: "one", 2: "two"})
        loop.limit_retry_s = 0.05
        await loop._switch_key("limit")
        await asyncio.sleep(0.1)
        await loop._switch_key("limit")
        assert [args[1:3] for args in view.switched] == [(1, 2), (2, 1)] and view.problems == []

    asyncio.run(scenario())


def test_one_question_at_a_time_and_no_outdated_lines(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        loop.approval_mode = ApprovalMode.VOICE
        shown: list[list[str]] = []
        loop.publish_questions = lambda pending: shown.append([q["request_id"] for q in pending])
        await loop._question(UIRequest("q1", "confirm", {"title": "Approve: push to a remote?"}))
        await loop._question(UIRequest("q2", "confirm", {"title": "Approve: delete files?"}))
        assert list(loop.pending) == ["q1"] and shown == [["q1"]]  # the second waits
        await loop.answer_key("yes", "q2")  # not shown yet: cannot be answered
        await loop.answer_key("no", "q1")  # before it was even said
        assert worker.answers == [("q1", {"confirmed": False})] and shown[-1] == ["q2"]
        runner = asyncio.create_task(loop.run())
        await asyncio.sleep(0.9)
        assert len(speaker.said) == 1 and "delete files" in speaker.said[0]
        await user_says(captions, "Yes.")
        await asyncio.sleep(0.3)
        assert worker.answers[1:] == [("q2", {"confirmed": True})]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_a_line_the_voice_drops_is_said_again(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, _, speaker, worker, _ = make(tmp_path)
        loop.silent_retry_s = 0.1
        say, tries = speaker.say, []

        async def flaky(text: str) -> None:
            tries.append(text)
            if len(tries) > 1:
                await say(text)

        speaker.say = flaky  # type: ignore[method-assign]
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantText("All done."))
        await worker.queue.put(Settled(False))
        await asyncio.sleep(0.5)
        assert tries == ["All done.", "All done."] and speaker.said == ["All done."]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_a_key_switch_reaches_pi_through_the_real_protocol(tmp_path: Path, monkeypatch, capsys) -> None:
    """Seen in review: the fake view hid that reporting the switch crashed, which ended voice mode."""
    from voice_duo import sidecar

    monkeypatch.setattr(sidecar, "paid_keys", lambda tried: [Key(3, "three", True, "id3")])

    async def scenario() -> None:
        loop, speaker, _, _ = _with_keys(tmp_path, {"two"}, {1: "one", 2: "two"})
        loop.view = sidecar.SidecarView(sidecar.Wire())
        await loop._switch_key("limit")
        assert not loop._stop.is_set() and speaker.key == "two"
        await loop._switch_key("invalid")
        assert loop._stop.is_set()

    asyncio.run(scenario())
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {"type": "key_switched", "kind": "limit", "old": 1, "new": 2, "tier": "key 2", "repeat": False,
            "key_id": ""} in events
    assert {"type": "key_problem", "kind": "invalid", "slot": 2, "paid": [{"slot": 3, "id": "id3"}]} in events


def test_muting_mid_sentence_does_not_block_the_voice(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await captions.queue.put(SpeechStarted())
        await asyncio.sleep(0.05)
        await loop.set_muted(True)
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantText("All done."))
        await worker.queue.put(Settled(False))
        await asyncio.sleep(0.3)
        assert speaker.said == ["All done."]
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_a_closed_question_is_never_heard_while_the_next_one_is_open(tmp_path: Path) -> None:
    """Seen in review: a retried line for a denied commit was said while a push was waiting for its answer."""

    async def scenario() -> None:
        loop, _, speaker, worker, bridge = make(tmp_path)
        loop.silent_retry_s = 0.2
        heard: list[tuple[list[str], str]] = []

        async def silent(text: str) -> None:
            heard.append((list(loop.pending), text))  # never any sound, so it is tried again

        speaker.say = silent  # type: ignore[method-assign]
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(UIRequest("a", "confirm", {"title": "Approve: commit changes?"}))
        await worker.queue.put(UIRequest("b", "confirm", {"title": "Approve: push to a remote?"}))
        await asyncio.sleep(0.1)
        await loop.answer_key("no", "a")
        await asyncio.sleep(0.5)
        assert heard[0][0] == ["a"] and len(heard) > 1 and bridge.flushed
        assert all(pending == ["b"] and "push" in text for pending, text in heard[1:])
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_stopping_with_the_button_keeps_the_rest_and_tells_pi_once(tmp_path: Path) -> None:
    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        cuts: list[tuple] = []

        class CutView(NullView):
            def agent_cut(self, *args: str) -> None:
                cuts.append(args)

        async def in_pieces(text: str) -> None:  # like the real voice: a few words, then their sound
            words = text.split()
            for i in range(0, len(words), 3):
                await speaker.queue.put(AgentText(" ".join(words[i:i + 3]) + " "))
                await speaker.queue.put(AgentAudio(bytes(24_000)))  # 0.5 s
            await speaker.queue.put(TurnComplete())

        loop.view = CutView()  # type: ignore[assignment]
        speaker.say = in_pieces  # type: ignore[method-assign]
        runner = asyncio.create_task(loop.run())
        line = "The parser drops the last row because the loop ends one step early."
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantText(line))
        await worker.queue.put(Settled(False))
        await asyncio.sleep(0.9)
        await loop.hush()
        heard, unheard, by, note = cuts[0]
        assert by == "button" and f"{heard} {unheard}".strip() == line and heard and unheard
        assert "stopped the voice" in note and "interrupted" not in note
        await asyncio.sleep(0.1)
        await user_says(captions, "What about renewals?")
        await asyncio.sleep(0.3)
        assert worker.prompts[-1] == f"What about renewals?\n{note}"
        await user_says(captions, "Thanks.")
        await asyncio.sleep(0.3)
        assert (worker.prompts + worker.steers)[-1] == "Thanks."  # told only once
        loop._cut_note = note
        loop.typed()  # a typed message carried it already
        assert loop._cut_note == ""
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_pi_is_told_whether_the_unheard_part_could_be_read(monkeypatch) -> None:
    from voice_duo import pi_voice

    for screen, expected, other in ((True, "may have read it", "treat it as missed"),
                                    (False, "treat it as missed", "may have read it")):
        monkeypatch.setattr(pi_voice, "user_settings", lambda: {"screen": screen})
        note = PiVoiceLoop._describe_cut("button", "Two tests fail.", "I'd fix the parser first.")
        assert expected in note and other not in note
        assert "screen" not in PiVoiceLoop._describe_cut("button", "All of it.", "")  # nothing was missed


def test_the_line_after_an_interruption_is_really_spoken(tmp_path: Path) -> None:
    """Seen live: the end of the interrupted reply arrived after the next line was sent, and that line was skipped."""

    async def scenario() -> None:
        loop, captions, speaker, worker, _ = make(tmp_path)
        spoken: list[tuple[str, float]] = []
        write = loop.trace.write
        loop.trace.write = lambda event, **data: (  # type: ignore[method-assign]
            spoken.append((data["text"], data["audio_s"])) if event == "spoken" else None, write(event, **data))[1]
        lines = 0

        async def like_gemini(text: str) -> None:
            nonlocal lines
            lines += 1
            if lines == 2:  # the new line interrupts the old one, whose rest and end come first
                await speaker.queue.put(AgentText("old words "))
                await speaker.queue.put(AgentAudio(bytes(24_000)))
                await speaker.queue.put(TurnComplete())
                await speaker.queue.put(TurnComplete())  # "interrupted" and "complete" may both arrive
                await asyncio.sleep(0.1)
            await speaker.queue.put(AgentText(text))
            await speaker.queue.put(AgentAudio(bytes(48_000)))  # 1 s
            if lines == 2:
                await speaker.queue.put(TurnComplete())

        speaker.say = like_gemini  # type: ignore[method-assign]
        runner = asyncio.create_task(loop.run())
        await worker.queue.put(RunStarted())
        await worker.queue.put(AssistantText("Here is a long answer about the parser."))
        await asyncio.sleep(0.3)
        await loop.hush()
        await user_says(captions, "Also round it up.")
        await asyncio.sleep(0.3)
        await worker.queue.put(AssistantText("Sure, rounding up."))
        await asyncio.sleep(1.6)
        assert spoken[-1] == ("Sure, rounding up.", 1.0)
        loop.stop("done")
        await runner

    asyncio.run(scenario())


def test_words_are_not_lost_when_the_final_transcript_never_comes(tmp_path: Path) -> None:
    """Seen live: the sentence was on screen, Gemini never finished it, and Pi never got it."""

    async def scenario() -> None:
        loop, captions, _, worker, _ = make(tmp_path)
        runner = asyncio.create_task(loop.run())
        await captions.queue.put(SpeechStarted())
        await captions.queue.put(CaptionInterim("Can you draw me"))
        await captions.queue.put(CaptionInterim("Can you draw me a diagram?"))
        await captions.queue.put(SpeechEnded())
        await asyncio.sleep(3.0)
        assert worker.prompts == ["Can you draw me a diagram?"]
        await captions.queue.put(CaptionFinal("Can you draw me a diagram?"))  # late: not a second request
        await asyncio.sleep(0.3)
        await user_says(captions, "Thanks.")
        await asyncio.sleep(0.4)
        assert worker.prompts == ["Can you draw me a diagram?", "Thanks."]
        loop.stop("done")
        await runner

    asyncio.run(scenario())
