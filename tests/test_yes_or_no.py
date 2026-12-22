"""What counts as a yes: only a clear one, since it can allow a push or a delete."""

import pytest

from voice_duo.orchestrator import yes_or_no


@pytest.mark.parametrize("text", ["Yes.", "Yeah, go ahead.", "Yes, commit it", "Okay.", "Sure, do it", "Go ahead", "Right.",
                                  "Okay, go", "Sounds good, thanks", "Yes please, merge the branch", "Let's do it"])
def test_clear_yes(text: str) -> None:
    assert yes_or_no(text, "commit changes or merge branches") is True


@pytest.mark.parametrize("text", ["No.", "Nope", "Don't", "Wait, what?", "Stop", "Not yet", "Cancel that"])
def test_clear_no(text: str) -> None:
    assert yes_or_no(text) is False


@pytest.mark.parametrize("text", [
    "Yes but don't push", "Okay wait", "Right, what does that do?", "Go back", "Start over", "Sure, but run the tests first",
    "Yes, if the tests pass", "Okay so tell me about the parser", "Yeah I was thinking about the other file and how it works",
    "Year.", "Yes, actually no", "Thanks.", "Please.", "Yes, on second thought, skip it.", "Yeah, I changed my mind.",
    "Go on without it", "Please confirm the branch.", "Correct the file.", "Edit the right file.", "Go delete the file",
    "Okay, delete the file", "Right the ship", "Sure thing, delete everything else instead", "Yes, only the first file", "Hmm", "Yes, what is it?"])
def test_anything_else_is_asked_again(text: str) -> None:
    assert yes_or_no(text, "push to a remote") is None


def test_words_of_the_command_do_not_make_a_yes() -> None:
    assert yes_or_no("Yes, skip it.", "commit changes: git commit -m 'Skip flaky test'") is None
    assert yes_or_no("Yes, push it.", "commit changes") is None
    assert yes_or_no("Yes, push it.", "push to a remote") is True
