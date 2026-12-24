# voice-duo: what you see and hear, and why

Status (2026-12-22): describes the Pi extension as built. How it works inside is in [design.md](design.md).

## 1. Principles

- **Voice native.** Speaking is the main way in; the screen supports it. What is spoken is also visible, and every pending
  decision is visible and answerable by voice or key.
- **One mind.** Pi writes what the user hears, with its context and history; the voice model only performs it. voice-duo
  itself adds only a few fixed lines (approval questions, "was that a yes or a no?", "hang on").
- **Talking is not acting.** Pi decides when a remark is a request, and is told to ask when one is unclear, large or risky.
- **The user's words decide.** Answers to questions and approvals are read from the user's own transcript, never from the
  voice model's report of it. By default a risky action needs a key press.
- **Built on Pi.** Pi's own interface shows the conversation, tool calls and dialogs; voice-duo adds voice to it.

## 2. Who said what

| What | Where | Look |
|---|---|---|
| The user, speaking now | live box above the editor | green "🎙 you" box that grows as they speak |
| The user, spoken | conversation entry | filled green "🎙 you" box |
| The user, typed | conversation | "typed:" line |
| The voice, speaking now | live box above the editor | the line, up to five rows; words already spoken are bright, the rest dulled |
| The voice, spoken | conversation entry | filled purple "🔊 duo" box with the words Pi wrote for it. If it was cut short, the unheard part stays readable, dimmed, marked "(stopped)" (button) or "(interrupted)" (talked over) |
| Pi's visuals | Pi's message | diagrams, formulas, images, and tables the user asked to see; always visible |
| Pi's written answer | "▸ Pi's notes · N lines" | folded; `opt+r` or `/voice notes` opens all notes. Very short ones are left out |
| Tool rows | Pi's tool rows | Pi's own key (`ctrl+o`) expands them |
| A pending question | above the editor | the question, the whole command for approvals, and how to answer |

The voice may smooth small wording, so a box can differ from the audio by a word or two.

Visuals are the exception: Pi is told to draw only when the user asks, or when a picture is clearly easier than words, and
only when the user can see the screen (`/voice screen on|off`). The spoken part then walks through the picture. Drawing
Mermaid as boxes needs a Pi extension that renders it; without one, its source is shown.

## 3. Settings

Saved in `~/.config/voice-duo/settings.json`, unless noted.

| Setting | Options | Default |
|---|---|---|
| End of the user's turn (`/voice talk`) | open (hands-free, a pause ends the turn) · tap (tap `opt+v` to start, tap again to send) | open |
| Risky actions (`/voice approvals`) | key (only Enter allows; a spoken no works) · voice (a clear yes works too) · auto (never asks; this session only) | key |
| Screen (`/voice screen`) | on · off (voice only: Pi is told to put everything in words) | on |
| Boxes (`/voice boxes`) | filled · plain | filled |
| Thinking cue (`/voice cue`) | on (a chime when Pi has the turn; a low swell at 5, 15 and 30 s, then silence) · off | on |
| Highlight timing (`/voice sync <ms>`) | -2000 to 2000: positive if it runs ahead of the voice, negative if it lags | 0 |
| Button while voice is off (`/voice button`) | on · off | on |
| Session logs (`/voice logs`) | on · off | off |
| Pi's notes (`/voice notes`, `opt+r`) | folded · open (not saved) | folded |

## 4. Talk button

In a new session voice is off: only `○ VOICE-DUO OFF · opt+v to talk` shows above the editor (`/voice button off` hides it).
No microphone, voice process or extra Pi tool is active until the user presses it.

While voice is on, the button is at the start of the widget, and Pi's footer shows its state. `opt+v` presses it, and so does a click in fullscreen mode:

- ◌ STARTING (after 3 s it says what it is doing; after 45 s a warning says how to stop or check it) · 🎙 MIC ON (press to turn it off) · ⏸ MIC OFF · 🔊 DUO TALKING (press to stop it) · ○ VOICE PAUSED
- In tap mode: 🎙 TAP TO TALK and ● RECORDING (press to send). While recording, pauses do not send the turn to Pi (speech is
  still transcribed as you talk). About half a second before the tap is included, so the first word is not lost.

Next to it is a level meter: the microphone while listening, the voice while it speaks.

## 5. Interruptions and silence

- Talking over the voice (two or more words, not "mm-hm") stops it at once. The talk button stops it too.
- Pi's own history always holds its whole answer, so with the next message, spoken or typed, it is told roughly what was heard
  and what was not, and whether the user talked over it or only stopped the voice.
- If Pi was already busy when the user spoke and has not answered after 4 seconds, a fixed line says so ("Hang on, I'm in the
  middle of something...").

## 6. Questions and approvals

- Only words the user began saying after the question count as its answer.
- A yes must be the whole answer. "Yes, but...", "okay, wait" or "right, what does that do?" are asked again; "no", "stop"
  and "wait" count as no.
- A question nobody answers within two minutes counts as no.
- A command too long to check on screen is refused instead of asked.
- With an empty editor: for approvals and yes/no questions, Enter means yes and `n` means no; for a choice, 1 to 9 pick an
  option. An open question that needs words can be typed and sent with Enter.
- Work that began by voice still asks before risky actions if voice mode is turned off meanwhile, with a normal Pi dialog.

## 7. Names

- When voice mode starts, up to 500 names (the user's own words, git branches, files, folders, functions and classes) are given
  to the transcriber.
- `/voice word <name>` adds one for this project. `/voice fix <text>` corrects the last thing heard: Pi gets the correction,
  and new names in it are learned. Both usually take effect from the next utterance.
- The lists are plain text: `~/.config/voice-duo/words.txt` for all projects (edit it by hand) and one file per project in
  `~/.config/voice-duo/projects/`.

## 8. Keys

- When a free key runs out, a short message names the new key, and the voice repeats the line that was cut off. If the user
  was talking at that moment, the message asks them to repeat.
- Before a paid key is used, a dialog on screen asks, once per Pi session. When only a paid key is left, voice mode stops and
  the same dialog appears.
- When no key is left, voice mode stops and Pi keeps working by text.

## 9. Open questions

- A local end-of-turn model instead of a fixed pause.
- Charts as images.
- Speaking speed and more languages.
