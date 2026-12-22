from voice_duo.voice_loop import looks_like_echo

SPOKEN = "Shelfwise is a command-line lending system for community libraries, that manages book catalogs."


def test_own_words_are_echo() -> None:
    assert looks_like_echo("shelf", SPOKEN)  # seen live
    assert looks_like_echo("lending system", SPOKEN)


def test_the_users_words_are_not() -> None:
    assert not looks_like_echo("No, go ahead.", SPOKEN)
    assert not looks_like_echo("stop", SPOKEN)
    assert not looks_like_echo("wait, what about the tests?", SPOKEN)
