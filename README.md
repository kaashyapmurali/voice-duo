# voice-duo

Talk to your coding agent. You speak, the agent does the work in your terminal, and a live voice tells you what
happened. voice-duo works with [Pi](https://pi.dev) today; the voice side is a separate process, so other agents can be
added.

**The one design rule: the voice model never thinks.** The agent writes what you hear, and Gemini Live only performs it.
In the first version the voice model did the talking itself, and it kept making things up ("the pane is closed", "all
tests pass") before anything had run. Now it has nothing to decide.

```text
 mic ─► echo cancellation ─► voice detection (local) ─► transcript (Gemini) ─► your turn ─► Pi (your session, your model)
 speaker ◄── Gemini Live (performs the words) ◄── Pi's first sentence and short spoken answer ◄────────┘
```

## What it does

- **Hands-free conversation** on laptop speakers. Interrupt by talking over it; Pi is told roughly what you heard and
  what you missed.
- **Short spoken answers.** Pi is asked to say one sentence right away, do the work, then give a 2 to 4 sentence spoken
  summary. Its full written answer is folded on screen (`opt+r`).
- **Follow along.** Words light up as they are spoken.
- **Asks before risky steps.** See [Approvals](#approvals).
- **Shows as well as tells.** Ask "explain it visually" and Pi draws a diagram, then talks you through it.

## Install

You need a Mac with Apple silicon, [Pi](https://pi.dev) with a model set up, [uv](https://docs.astral.sh/uv/), and
Apple's command line tools (`xcode-select --install`).

```bash
pi install git:github.com/kaashyapmurali/voice-duo
```

Restart Pi (or type `/reload`), then:

```text
/voice setup
```

voice-duo uses Google's Gemini to hear you and to speak, so you need your own Gemini API key. **A free one is enough to
start:** sign in at [aistudio.google.com/apikey](https://aistudio.google.com/apikey), create a key and copy it. Setup checks
your machine, asks you to paste the key into a hidden field, checks it with Google and stores it in your macOS keychain.

Voice is off until you turn it on. A small `VOICE-DUO OFF · opt+v to talk` button above the editor is all you see, and
nothing runs behind it.

Press `opt+v` (or type `/voice on`) and start talking; without a key, setup opens first. The first start takes longer (it
builds a small audio helper), and macOS asks to let your terminal app use the microphone. If you said no by mistake: System
Settings > Privacy & Security > Microphone, then restart the terminal.

The `opt` shortcuts need a terminal that sends Option as Alt (in Ghostty: `macos-option-as-alt = true`). `/voice on` and
`/voice notes` do the same without them.

## Keys

Add as many Gemini keys as you like with `/voice setup`. They are used in order, starting with key 1.

- **Automatic switch:** when a free key runs out or is rejected, voice-duo moves to the next free key, repeats the line that
  was cut off, and tells you.
- **It asks before spending money.** A key marked as paid is only used after you confirm on screen, once per Pi session.
  voice-duo cannot see whether a key is billed, so you say so when you add it; "not sure" counts as paid.
- **Paid to free is never automatic,** because Google may train on what free keys send.
- Google counts limits per project, so a second key from the same Google project does not add quota.
- `/voice key 3` uses key 3 for this session. Without a stored key, the `GEMINI_API_KEY` environment variable is
  used, and counts as paid.

## Commands

| Command | What it does |
|---|---|
| `/voice on`, `/voice off`, `/voice status` | Start, stop, show the current state |
| `opt+v` | Start; then microphone on or off; while the voice is talking, stop it |
| `/voice setup`, `/voice key <n>` | Add, replace or remove keys; use another key for this session |
| `/voice talk open\|tap` | Hands-free (default), or tap `opt+v` to talk and again to send |
| `/voice approvals key\|voice\|auto` | How risky steps are allowed (default: `key`) |
| `/voice screen on\|off` | Whether you can see the screen (off: Pi is told to put everything in words) |
| `/voice notes`, `opt+r` | Open or fold Pi's written answers |
| `/voice mute`, `/voice unmute` | Microphone off or on |
| `/voice word <name>`, `/voice fix <text>` | Teach it a name; correct what it heard |
| `/voice cue on\|off`, `/voice boxes filled\|plain`, `/voice sync <ms>` | Sounds while Pi thinks, look, highlight timing |
| `/voice button on\|off` | Show the button while voice is off (default: on) |
| `/voice logs on\|off` | Save session logs (default: off) |

## Approvals

While you work by voice, common risky steps wait for your OK: committing, pushing, merging, deleting, installing packages,
`sudo`, and writing files outside the project.

- `key` (default): only Enter allows it. Saying "no" turns it down.
- `voice`: a clear "yes" also allows it. "Yes, but..." does not count.
- `auto`: these steps run without asking, for this session only. Pi can still ask you other questions.

**This is a safety net, not a sandbox.** It recognizes common shell commands by pattern, plus Pi's `write` and `edit` tools.
A script or an unusual command can get past it, and approving a command runs all of it. When voice mode is off, only Pi's
own permission settings apply (work that began by voice still asks until Pi finishes it).

## Privacy and cost

- **Sent to Google:** your speech, for transcription, whenever the microphone hears someone talking; the words that are
  spoken to you; and about 500 names from your project (files, folders, functions, branches) and your own word list, to
  recognize them better.
- **Not sent to Google by voice-duo:** your files as such. But anything that is spoken to you is sent, and that can include
  parts of Pi's written answers, names, or bits of code: short answers are spoken in full, and if Pi leaves out the spoken
  version of a long one, the start of its text is spoken. Pi itself sends your code to
  whichever model you use with it.
- **Free Gemini keys:** Google may use what they send for training. Use a paid key for private work. In our own sessions in
  December 2026 that came to roughly $1 an hour, not counting Pi's model.
- **Logs are off by default.** With `/voice logs on`, starting with the next `/voice on`, what you say, Pi's answers and its commands are saved in the `runs/`
  folder of this package, readable only by you, until you delete them. Pi keeps its own session history either way.

## Limits

- Macs with Apple silicon only, and Pi is the only agent supported so far. English by default.
- Pi's first sentence takes a few seconds, since a full model writes it.
- Speech recognition gets names wrong at times; `/voice word` and `/voice fix` help.
- Early software, used daily by one person so far.

## How it works

- [docs/design.md](docs/design.md): the architecture, and how it compares with letting the voice model decide
- [docs/ux.md](docs/ux.md): what you see and hear, and why
- `src/voice_duo/pi_voice.py` is the voice loop; `extensions/voice-duo/index.ts` is the Pi side

## Contributing

From a clone of this repository, run the unit tests before and after a change (they need no key and no microphone):

```bash
uv run pytest -q tests
node --test tests/*.test.ts   # which commands need approval, and start messages; needs Node 22.18 or later
```

[AGENTS.md](AGENTS.md) has the code map and the rules to keep.

MIT license.
