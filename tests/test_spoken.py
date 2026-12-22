"""The worker's answer reaches the voice in full; reasoning never does."""

from voice_duo.gate import ResponseGate
from voice_duo.registry import spoken_part

FIVE = """There are five open items.
1. **Late fee bug:** charged on the due date.
2. **Search:** case-sensitive.
3. **CSV export** for the overdue report.
4. **Renewals**, half done on a branch.
5. **Search speed**: too slow at 60,000 books.

I'd start with the bugs. Want me to?
---
- `src/shelfwise/loans.py`: `+ 1`
"""


def test_all_items_are_kept_and_screen_details_dropped() -> None:
    """Seen live: the answer was cut at 400 characters, after item 3."""
    spoken = spoken_part(FIVE * 3)  # long answers too
    for word in ["Late fee", "case-sensitive", "CSV", "Renewals", "Search speed", "Want me to?"]:
        assert word in spoken
    assert "loans.py" not in spoken and "**" not in spoken and "`" not in spoken


def test_reasoning_in_speech_is_cut() -> None:
    gate = ResponseGate(hold_s=0.0)
    gate.pass_next()
    gate.agent_audio(b"a")
    gate.agent_text("One sec, checking.    *   Determine language: English.")
    assert gate.silenced
