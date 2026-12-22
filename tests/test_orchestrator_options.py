"""Choosing an option by voice: the user's words, not the talker's version, pick the option."""

from voice_duo.orchestrator import match_option

OPTIONS = ["1. Raise ValueError", "2. Return NaN", "3. Keep 0.0"]


def test_option_by_its_words_even_when_split_or_respelled() -> None:
    # Seen live: "raise a value error" was rejected three times because "ValueError" is one word in the option.
    for said in ["It should raise a value error.", "I think it should raise an error.", "raise ValueError"]:
        assert match_option(said, OPTIONS) == OPTIONS[0], said


def test_self_correction_counts_from_its_last_part() -> None:
    assert match_option("It should return Sorry, it should raise a value error.", OPTIONS) == OPTIONS[0]
    assert match_option("keep it, actually return nan", OPTIONS) == OPTIONS[1]


def test_numbers_and_ordinals() -> None:
    assert match_option("2", OPTIONS) == OPTIONS[1]
    assert match_option("the second one", OPTIONS) == OPTIONS[1]
    assert match_option("option three", OPTIONS) == OPTIONS[2]


def test_unclear_stays_unclear() -> None:
    assert match_option("Say that again. What do we need to do?", OPTIONS) is None
    assert match_option("an error or nan", ["Raise an error", "Return NaN"]) is None
