"""Response gate: hold, play, drop, clarify, pass-through."""

from __future__ import annotations

import time

from voice_duo.gate import ResponseGate, Verdict


def wait_decision(gate: ResponseGate):
    for _ in range(100):
        decision, released = gate.poll()
        if decision is not None:
            return decision, released
        time.sleep(0.01)
    raise AssertionError("no decision")


def test_normal_reply_is_held_then_played() -> None:
    gate = ResponseGate(hold_s=0.05)
    gate.user_final("run the tests please")
    assert gate.agent_audio(b"a") == [] and gate.holding
    gate.agent_text("Running them now.")
    decision, released = wait_decision(gate)
    assert decision.verdict is Verdict.PLAY and released == [b"a"]
    assert gate.agent_audio(b"b") == [b"b"]  # after the decision, audio flows straight through


def test_fragment_is_dropped_and_lone_word_clarified() -> None:
    gate = ResponseGate(hold_s=0.05)
    gate.user_final("uh")
    gate.agent_audio(b"a")
    gate.agent_text("To respond I need")
    assert wait_decision(gate)[0].verdict is Verdict.DROP and gate.silenced
    gate.turn_end()
    gate.user_final("banana")
    gate.agent_audio(b"a")
    gate.agent_text("Bananas are")
    decision, released = wait_decision(gate)
    assert decision.verdict is Verdict.CLARIFY and released == []
    gate.turn_end()
    gate.pass_next()  # the clarification the gate asked for plays
    assert gate.agent_audio(b"sorry") == [b"sorry"]


def test_resumed_speech_and_filler_are_dropped() -> None:
    gate = ResponseGate(hold_s=0.05)
    gate.user_final("can you run sleep")
    gate.agent_audio(b"a")
    gate.user_activity()  # the user keeps talking during the hold
    assert wait_decision(gate)[0].reasons == ("the user resumed speaking",)
    gate.turn_end()
    gate.user_final("the parser module is kind of messy")
    gate.agent_text("Let me know if you want me to clean it up.")
    gate.agent_audio(b"a")
    assert wait_decision(gate)[0].verdict is Verdict.DROP


def test_answers_to_questions_and_proactive_lines_pass() -> None:
    gate = ResponseGate(hold_s=0.05)
    gate.user_final("can you run it")
    gate.agent_text("I'll run it. Should I go ahead?")
    gate.agent_audio(b"a")
    wait_decision(gate)
    gate.turn_end()
    gate.user_final("ya")  # short, but it answers the agent's question
    gate.agent_audio(b"b")
    gate.agent_text("Starting it.")
    assert wait_decision(gate)[0].verdict is Verdict.PLAY
    gate.turn_end()
    proactive = ResponseGate(hold_s=0.05)  # no recent user turn: a result announcement, not held
    assert proactive.agent_audio(b"result") == [b"result"]


def test_silent_turn_is_never_replaced_with_sorry() -> None:
    """Seen in the suite: the gate judged a reply before it had words and said 'Sorry' where the model was silent."""
    gate = ResponseGate(hold_s=0.02, max_hold_s=0.1)
    gate.user_final("uh")
    gate.agent_audio(b"silence")  # no words arrive
    decision, released = wait_decision(gate)
    assert decision.verdict is Verdict.DROP and decision.reasons == ("no words in the reply",) and released == []


def test_spoken_tool_syntax_is_cut_even_after_play() -> None:
    gate = ResponseGate(hold_s=0.0)
    gate.pass_next()  # e.g. a proactive turn that would play right away
    assert gate.agent_audio(b"a") == [b"a"]
    gate.agent_text(",request_id:voice-duo-q1}")
    assert gate.silenced and gate.agent_audio(b"b") == []


def test_second_acknowledgment_is_dropped() -> None:
    gate = ResponseGate(hold_s=0.0)
    gate.user_final("and also run the tests after")
    gate.agent_audio(b"a")
    gate.agent_text("Got it, I'll run them after.")
    wait_decision(gate)
    gate.turn_end()
    gate.agent_audio(b"b")  # a second turn, no new user speech
    gate.agent_text("Sure, after that.")
    gate._responding = True  # within the user's reply window
    assert gate.decide().reasons == ("second acknowledgment",)


def test_brain_turn_allows_only_an_acknowledgment() -> None:
    """Seen live: asked to close a pane, the talker said "Yes, it's closed" before the worker did anything."""
    gate = ResponseGate(hold_s=0.0)
    gate.user_final("could you close the other agent's pane", brain_turn=True)
    gate.agent_audio(b"a")
    gate.agent_text("Yes, the pane is closed.")
    assert gate.decide().reasons == ("answered instead of the worker",)
    gate.turn_end()
    gate.user_final("could you close the other agent's pane", brain_turn=True)
    gate.agent_audio(b"a")
    gate.agent_text("One sec.")
    assert gate.decide().verdict is Verdict.PLAY


def test_non_english_speech_is_cut() -> None:
    gate = ResponseGate(hold_s=0.0)
    gate.pass_next()
    gate.agent_audio(b"a")
    gate.agent_text("的三个测试正在运行")
    assert gate.silenced and gate.take_cut() == "not English" and gate.take_cut() is None


def test_two_speech_requests_both_pass() -> None:
    """Seen in the suite: an acknowledgment and the worker's answer were both requested; the answer got cut."""
    gate = ResponseGate(hold_s=0.0)
    gate.user_final("did the sub agent find anything yet", brain_turn=True)
    gate.pass_next()
    gate.pass_next()
    for text in ["Let me check.", "Not yet; the sub-agent is still reviewing."]:
        assert gate.agent_audio(b"a") == [b"a"], text
        gate.agent_text(text)
        assert not gate.silenced
        gate.turn_end()


def test_interjection_before_an_acknowledgment_is_fine() -> None:
    for text, ok in [("Hmm, one sec.", True), ("Oh, let me look.", True), ("Hmm.", True),
                     ("Oh, yes, it's closed.", False), ("Well, the pane is closed.", False)]:
        gate = ResponseGate(hold_s=0.0)
        gate.user_final("could you close the other agent's pane", brain_turn=True)
        gate.agent_audio(b"a")
        gate.agent_text(text)
        assert (gate.decide().verdict is Verdict.PLAY) is ok, text


def test_late_second_acknowledgment_is_dropped_too() -> None:
    """Seen in the suite: the second ack came more than 6 s after the user spoke, so it counted as proactive."""
    gate = ResponseGate(hold_s=0.0)
    gate.user_final("and also run the tests after")
    gate._user_spoke_at -= 10  # long ago
    gate._last_played_at = time.monotonic() - 1  # voice-duo just said "Got it, adding those tests."
    gate.agent_audio(b"a")
    gate.agent_text("Sure, after that step.")
    assert wait_decision(gate)[0].reasons == ("second acknowledgment",)


def test_a_question_is_not_an_acknowledgment() -> None:
    """Seen live: "Okay, let's get started." (for Pi) got "Sure, what would you like to work on?" from the talker."""
    gate = ResponseGate(hold_s=0.0)
    gate.user_final("okay, let's get started", brain_turn=True)
    gate.agent_audio(b"a")
    gate.agent_text("Sure, what would you like to work on?")
    assert gate.decide().reasons == ("answered instead of the worker",)
    gate.turn_end()
    gate.user_final("okay, let's get started", brain_turn=True)
    gate.agent_audio(b"a")
    gate.agent_text("Sure, let me look.")
    assert gate.decide().verdict is Verdict.PLAY
