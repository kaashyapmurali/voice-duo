"""Lining up a reply's words with when they are heard, to stop at the end of a sentence."""

import asyncio
import time

from voice_duo.speech_track import BYTES_PER_S, SpeechTrack, wait_for_cut_point


def track_of(pieces: list[tuple[str, float]], start: float) -> SpeechTrack:
    """pieces: (text, seconds of audio that came with it), played back to back from `start`."""
    track = SpeechTrack()
    t = start
    for text, seconds in pieces:
        n = int(seconds * BYTES_PER_S)
        track.audio_received(n)
        track.text_received(text)
        track.audio_scheduled(n, t)
        t += seconds
    return track


def test_boundary_is_the_end_of_the_sentence_being_heard() -> None:
    now = time.monotonic()
    track = track_of([("The tests ran. ", 1.0), ("Three failed, ", 1.0), ("all from the late-fee bug. ", 1.5),
                      ("Want me to fix it?", 1.0)], start=now - 1.2)  # we are 0.2 s into "Three failed"
    index, at = track.next_boundary(now)
    assert track.text[:index] == "The tests ran. Three failed, all from the late-fee bug."
    assert now < at < now + 2.5
    assert track.heard_index(now) == len("The tests ran. ")


def test_cut_point_waits_for_the_sentence_end() -> None:
    async def run() -> None:
        now = time.monotonic()
        track = track_of([("Okay, so. ", 0.3), ("Second sentence here. ", 0.4), ("Third one.", 0.5)], start=now)
        index = await wait_for_cut_point(track)
        assert track.text[:index] == "Okay, so."
        assert time.monotonic() - now >= 0.1

    asyncio.run(run())


def test_nothing_to_cut_when_the_reply_has_finished_playing() -> None:
    async def run() -> None:
        track = track_of([("Done.", 0.2)], start=time.monotonic() - 5)
        assert await wait_for_cut_point(track) is None

    asyncio.run(run())


def test_new_reply_resets() -> None:
    track = track_of([("Old reply.", 0.5)], start=time.monotonic() - 5)
    track.reply_ended()
    track.audio_received(100)
    track.text_received("New")
    assert track.text == "New"


def test_heard_words_interpolates_within_a_piece() -> None:
    now = time.monotonic()
    # one 2-second piece of four words, which started playing 1 s ago: about half of it is heard
    track = track_of([("a quick brown fox ", 2.0)], start=now - 1.0)
    assert track.heard_words(now) in (1, 2, 3)
    assert track.heard_words(now + 5) == 4 and track.heard_words(now - 2) == 0


def test_highlight_follows_letters_not_spaces() -> None:
    from voice_duo.speech_track import script_words_heard

    script = "I'm set up in the shelfwise project and ready when you are. What do you want to work on?"
    assert script_words_heard("I'm set up in the shelfwise project andready", script) == 9
    assert script_words_heard("I'm set up in the shelfwise project andready when you are. What doyou want to work on?",
                              script) == len(script.split())
    assert script_words_heard("", script) == 0
    assert script_words_heard("It costs twenty-five cents today", "It costs 25 cents today.") == 5


def test_highlight_never_jumps_ahead_while_a_word_is_half_said() -> None:
    """Seen live: far more words lit up for a moment, then went back."""
    from voice_duo.speech_track import script_words_heard

    script = "Two bugs and an export, plus a slow search on a big catalog. I would start with it."
    counts = [script_words_heard(script[:n], script) for n in range(len(script) + 1)]
    assert counts == sorted(counts) and max(b - a for a, b in zip(counts, counts[1:])) == 1
    assert counts[-1] == len(script.split())
