# voice-duo: design

Status (2026-12-22): section 0 describes the current design, used inside Pi. Section 1 is the first version, where Gemini
Live was the talker with tools.

## 0. Current design: Pi writes, Gemini Live only speaks

```text
 mic ─► Swift helper (echo cancellation) ─► Silero VAD + captions ─► the user's turn ─► Pi (every turn)
                                            (local turn-taking)                         │ its text, as it is written
 speaker ◄── Gemini Live speaker (performs Pi's words, nothing of its own) ◄────────────┘
                                                                          screen: Pi's message (visuals) + voice-duo boxes
```

Why: with Gemini Live as the talker, the voice model kept making decisions of its own (answering for Pi, inventing
results, double answers, routing guesses), and every fix was another rule. In this design the brain (Pi, with its
context and history) writes what the user hears, and the voice model has nothing to decide. The exceptions are a few
fixed lines from voice-duo itself: the hold line, approval questions and "was that a yes or a no?".

- **Turns** (`pi_voice.py`): the caption stream's local voice detector (Silero) reports speech start and end; a turn
  ends after a short silence once its final transcript is in (`gemini-transcribe-live-1`), with 1.5 s more when it
  sounds unfinished ("...to check if"). Echo of voice-duo's own words is ignored. No routing: every turn goes to Pi, small
  talk included. While Pi is busy, the turn is sent as a steer.
- **Pi's answers** (voice-mode rules in `extensions/voice-duo/index.ts`, sent with every turn):
  1. one short opening sentence before any tool call, spoken the moment it is written (from Pi's streamed message);
  2. the work;
  3. the full answer for the screen, ending with a `Say:` line: 2 to 4 sentences (about 15 s) for the ear, with a
     recommendation and a question. Only the opening and the Say line are spoken; short replies are spoken whole.
- **Speaker** (`speaker.py`): a Gemini Live session with no microphone and no tools that performs each text as a
  script. Picked by ear: `gemini-4-live`, its default voice, "voice actor" delivery (natural rhythm, every point
  kept). A plain "say it naturally" prompt made the model reply to the text instead; reading word for word was flatter.
- **Hold line:** a fixed line ("Hang on, I'm in the middle of something...") when Pi was already
  in the middle of a step when the user spoke and has not answered after 4 s.
- **Interruptions:** real words from the user while voice-duo speaks (two or more, not an echo, not a backchannel) stop playback at once;
  the next prompt to Pi says what was heard and what was not (from the speech alignment in `speech_track.py`).
- **Questions from Pi** (approval gate, `ask_user`): spoken, answered from the user's own words or by key; approvals in
  `key` mode need Enter. Only a clear yes, begun after the question, counts (`yes_or_no` in `orchestrator.py`). What needs
  approval is matched by pattern in `extensions/voice-duo/risky.ts`: a safety net, not a sandbox.
- **Keys** (`keys.py`): any number, in order. A free key that is used up or rejected is replaced by the next free one
  mid-conversation: both connections move over and the cut-off line is said again. A paid key is only used after the
  user confirms on screen (once per Pi session), and a paid key is never replaced by a free one (Google may train on what free keys send). A
  used-up key may be tried again after two minutes, since some limits are per minute; if every key fails, voice mode ends.
- **Screen:** filled 🎙 you and 🔊 duo boxes are the conversation. Pi's message shows only its visuals (Mermaid,
  tables, formulas, images); its prose is folded into "Pi's notes" (opt+r or `/voice notes`), separate from tool
  output (Ctrl+O). Pi draws only when asked or when a picture is clearly easier, and only with a screen
  (`/voice screen on|off` is sent with every turn); the Say line then walks through the picture.
- **Measured:** about 4 s from the user's last word to voice-duo's first word with a real model (one spoken session, 7 turns, 3.7
  to 5.8 s; Claude Opus 5.6, low thinking): about 1.25 s to be sure the turn is over, 2 s for Pi's first sentence, 0.5 s
  for the voice to start. With a scripted Pi, about 3 s. A sentence followed by a tool call is passed on when its text block
  ends (`opening.ts`), not when the whole call is written.

### 0.1 Compared with "talker decides"

"Talker decides" is voice-duo's first design (section 1) and a common way to build voice agents: a realtime voice model
hears the user, answers quick things itself, and hands bigger jobs to the coding agent, whose results it rephrases.
voice-duo was built both ways (2026-12); the observations below come from using those two versions, not from a controlled
comparison or from other products.

| | Talker decides | voice-duo (Pi writes) |
|---|---|---|
| Deciding what the user meant, what gets said | the voice model | Pi |
| Turn-taking, interruptions | the voice model (server side) | voice-duo (local voice detector and transcriber) |
| Time to first sound | about 1 to 2 s, a filler acknowledgment | about 4 s, Pi's real opening sentence |
| Invented claims ("the pane is closed", "all tests pass" before anything ran) | several per session | none seen |
| Double answers, repeated updates, reworded requests | frequent | rare; Pi gets the transcript as it is |
| Long answers | cut or shortened to a headline | Pi writes a spoken version for the length needed |
| Code needed to keep it honest | routing rules, a response gate, keyword lists, duplicate guards, echo fixes; every live session found new failures | turn detection, interruptions, the hold line |
| Quick small talk | instant, native | waits for Pi |
| Cost | the voice model listens all the time | only speech is sent, to the transcriber |

The trade-off: "talker decides" buys responsiveness with a second mind that knows the least, and its confident
mistakes are the worst failure for a coding agent. voice-duo buys truthfulness and coherence with about 2 to 3 s more latency.
For developers and long agentic work, Pi drives: voice-duo's design is the default. The gap is responsiveness, to be closed
without giving decisions back to the voice: a non-verbal thinking cue (built), then possibly a fast first sentence
from a small model limited to acknowledgments, measured first. Claim still to be tested: one mind reduces invented
claims and double answers to near zero, at a latency cost that non-verbal cues can hide.

## 1. The first version

`uv run voice-duo` in a clone starts the first version: a standalone terminal app in which Gemini Live is the talker. It is kept
for comparison and is not developed further.

```text
 mic ──► audio (echo cancellation) ──► talker (Gemini Live) ──tools──► orchestrator ──RPC──► Pi worker
 speaker ◄──────────────────────────── talker ◄──── updates ─────────  tasks, update policy, approvals
```

- **Talker** (`talker.py`): hears the user, decides what to say, and starts, steers or cancels work through tools.
- **Orchestrator** (`orchestrator.py`): knows the facts (tasks, from the worker's events) and decides which updates reach the
  talker and when: silently, when idle, or as an interruption.
- **Response gate** (`gate.py`): holds back fragments, filler and repeated replies.
- **Worker** (`worker.py`): Pi in RPC mode, with `extensions/voice-duo-approval-gate.ts` for approvals.

Unlike the Pi extension, it streams the microphone to Gemini Live all the time while connected, and shares the worker's
results, running commands and their latest output with it.

Shared with the current version: the audio helper, transcripts, the worker's event types, matching of spoken answers, logs.

## 2. Next

- Smart Turn (a local end-of-turn model) instead of a fixed silence.
- Possibly a fast first sentence from a small model, limited to acknowledgments; measured first.

## 3. Adding another agent

The voice side (microphone, turns, transcripts, voice, keys) is a separate process that knows nothing about Pi's interface. It
speaks JSON lines on stdin and stdout; the messages are listed at the top of `src/voice_duo/sidecar.py`. Pi's connector is
`extensions/voice-duo/index.ts`. A connector for another agent goes in its own folder next to it and has to:

1. Start `voice-duo sidecar`, and pass each `worker_prompt` to the agent as the user's message.
2. Give the agent the voice-mode rules (`VOICE_MODE_RULES`): one short opening sentence, then the work, then a `Say:` line.
3. Send the agent's text back while it is being written (`assistant_partial`, `assistant_text`), and when it is done.
4. Hold risky actions until the user answers (`ui_request`, `answer_ui`); `risky.ts` has no Pi code and can be reused.
5. Handle keys (`no_key`, `paid_key`, `key_switched`, `key_problem`) and show the state, as far as its interface allows.

The first four decide whether an agent fits: without its text while it is written, the first spoken sentence comes late, and
without a hook before tool calls there are no approvals. The boxes and word highlighting are Pi interface code and would be
rebuilt or left out.
