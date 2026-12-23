"""Live transcript cleaning, with cases seen in real use."""

from voice_duo.captions import LiveText


def after(previous: str, now: list[float] | None = None) -> LiveText:
    live = LiveText(clock=lambda: now[0] if now else 0.0)
    live.finish(previous)
    live.start()
    return live


def test_a_piece_of_the_previous_sentence_is_not_shown() -> None:
    live = after("Hey, what am I looking at in this repo?")
    assert live.clean(" am I looking at") == ""
    assert live.clean(" am I looking at? So, I was testing it") == "So, I was testing it"
    live = after("Spin up a Sonnet agent to write more tests and an Opus agent to review the change.")
    assert live.clean(" Opus agent to") == ""
    assert live.clean(" Opus agent to Oh, and start a") == "Oh, and start a"


def test_a_leftover_that_is_still_growing() -> None:
    live = after("I want to see how long this takes.")
    assert live.clean(" how long this") == ""
    assert live.clean(" how long this takes.") == ""
    assert live.clean(" how long this takes. While they work") == "While they work"


def test_a_leftover_with_a_cut_word() -> None:
    live = after("I want to see how long this takes.")
    assert live.clean(" how long this") == ""
    assert live.clean(" how long this take. While they work") == "While they work"


def test_a_leftover_that_comes_together_with_new_words() -> None:
    live = after("Ask for a short summary from the reviewer.")
    assert live.clean(" summary from the reviewer. Okay, close") == "Okay, close"


def test_the_same_opening_words_are_kept() -> None:
    live = after("Can you check the tests?")
    assert live.clean("Can you check the server too") == "Can you check the server too"


def test_a_new_sentence_may_open_like_a_piece_of_the_previous_one() -> None:
    live = after("Checkout takes about 3 seconds. Can you pinpoint why?")
    assert live.clean(" Can you") == ""
    assert live.clean(" Can you draw me") == " Can you draw me"
    assert live.clean(" Can you draw me a diagram? Get into") == " Can you draw me a diagram? Get into"


def test_a_leftover_stays_hidden_when_its_punctuation_disappears() -> None:
    live = after("I want to see how long this takes.")
    assert live.clean(" how long this") == ""
    assert live.clean(" how long this takes. While they") == "While they"
    assert live.clean(" how long this takes while they") == "while they"
    assert live.clean(" how long this takes. While they work,") == "While they work,"


def test_new_sentences_are_untouched() -> None:
    live = after("Start the timer.")
    assert live.clean("Actually, stop") == "Actually, stop"
    assert live.clean("Actually, stop the timer") == "Actually, stop the timer"


def test_really_repeating_yourself_is_shown() -> None:
    now = [0.0]
    live = after("Stop the timer.", now)
    assert live.clean("Stop the") == ""
    now[0] = 1.3
    assert live.clean("Stop the timer.") == "Stop the timer."


def test_text_that_is_not_speech_is_dropped() -> None:
    live = after("What else is failing?")
    assert live.clean("    *   *Constraint 1: $N \\le 10^5$.*") is None
    assert live.clean("Can you check") == "Can you check"
