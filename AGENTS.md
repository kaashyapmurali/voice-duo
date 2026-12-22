# voice-duo: notes for agents and contributors

If `AGENTS.private.md` exists next to this file, read it too: local notes, git-ignored. Never copy its content into this
repo.

## What this is

A voice layer for coding agents, with Pi as the first (and so far only) one. The agent writes what the user
hears; Gemini Live only performs it. Read `docs/design.md`
(sections 0 and 0.1) before changing anything structural, and `docs/ux.md` before changing what the user sees or hears.
Keep both in sync with the code.

- `extensions/voice-duo/index.ts`: the Pi side (commands, boxes, Pi's voice-mode rules, `ask_user`);
  `risky.ts` next to it: which tool calls need approval
- `src/voice_duo/sidecar.py`: JSON lines between the extension and the Python voice process
- `src/voice_duo/pi_voice.py`: turns, interruptions, questions, cues; `speaker.py`: the voice; `captions.py`: speech
  detection and transcripts; `speech_track.py`: which words were heard; `keys.py`: Gemini keys
- `helpers/voice-duo-audio/main.swift`: microphone and speaker with Apple's echo cancellation
- `voice_loop.py`, `talker.py`, `orchestrator.py`, `gate.py`, `tui.py`: the first version (the voice model as the talker),
  kept for comparison as `uv run voice-duo`

## Rules

- The voice model never decides or adds anything. If something should be said, Pi says it; voice-duo itself has only a few
  fixed lines (questions, the hold line).
- Safety lives in code, not in prompts: approvals, what counts as a yes, which key is used.
- Gemini keys switch by themselves only from a free key to a free key. Using a paid key asks first, on screen; moving from a paid
  to a free key is never automatic (privacy). An unmarked key counts as paid.
- Never log or print a key. Session logs (`runs/`, git-ignored) hold the user's speech, so they stay off by default.
- Only a clear, whole-utterance yes, begun after the question, counts as a yes (`yes_or_no`). When unsure, ask again.
- Python 3.12 with `uv` only, typed and small modules. Macs with Apple silicon only.

## Checks

- `uv run pytest -q tests` and `node --test tests/risky.test.ts` must pass; add a unit test for every bug you fix. Unit tests
  use fakes: no key, network or microphone.
- Load the extension with `pi -e <this folder>` in a scratch project, not in this repo.
- When behavior, a command or a default changes, update README.md, docs/ and `USAGE` in the same change.
