/**
 * voice-duo: voice mode for Pi.
 *
 * `/voice on` starts the voice-duo sidecar (Python: microphone and speaker with echo cancellation, turn detection,
 * transcripts, and Gemini Live as the voice) and connects it to this Pi session. Each thing the user says arrives here
 * as a message; Pi's words go back to be spoken. See docs/design.md and docs/ux.md.
 *
 * On screen: a widget above the editor (talk button, level meter, what is being said, pending questions). In the
 * conversation, spoken turns are boxed (green for the user, purple for the voice); typed messages are plain text.
 *
 * Also here: the approval gate for risky tool calls (risky.ts) and the `ask_user` tool. With voice on, their questions
 * show in the widget and are answered by voice (the user's own words) or keys (Enter = yes, n = no, 1-4 = option).
 * With voice off, Pi's normal dialogs are used and nothing is gated.
 *
 * Commands: see USAGE. Settings are saved in ~/.config/voice-duo/settings.json.
 */

import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type ExtensionAPI, type ExtensionContext, getMarkdownTheme } from "@earendil-works/pi-coding-agent";
import { Box, Markdown, Text, truncateToWidth, visibleWidth, wrapTextWithAnsi } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { partialToSend } from "./opening.ts";
import { riskOf, TOO_LONG } from "./risky.ts";
import { EXPLAIN_AFTER_MS, EXPLANATION, slowStart, WARN_AFTER_MS } from "./startup.ts";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const USER_SETTINGS = resolve(homedir(), ".config", "voice-duo", "settings.json"); // read by the sidecar too

// Gemini Live's prebuilt voices (keep in sync with VOICES in src/voice_duo/config.py).
const VOICES: Record<string, string> = {
	Zephyr: "bright", Puck: "upbeat", Charon: "informative", Kore: "firm", Fenrir: "excitable", Leda: "youthful",
	Orus: "firm", Aoede: "breezy", Callirrhoe: "easy-going", Autonoe: "bright", Enceladus: "breathy", Iapetus: "clear",
	Umbriel: "easy-going", Algieba: "smooth", Despina: "smooth", Erinome: "clear", Algenib: "gravelly",
	Rasalgethi: "informative", Laomedeia: "upbeat", Achernar: "soft", Alnilam: "firm", Schedar: "even", Gacrux: "mature",
	Pulcherrima: "forward", Achird: "friendly", Zubenelgenubi: "casual", Vindemiatrix: "gentle", Sadachbia: "lively",
	Sadaltager: "knowledgeable", Sulafat: "warm",
};

function readUserSettings(): Record<string, unknown> {
	try {
		return JSON.parse(readFileSync(USER_SETTINGS, "utf8"));
	} catch {
		return {};
	}
}

function writeUserSetting(key: string, value: unknown) {
	mkdirSync(dirname(USER_SETTINGS), { recursive: true });
	const temporary = `${USER_SETTINGS}.${process.pid}.tmp`;
	writeFileSync(temporary, `${JSON.stringify({ ...readUserSettings(), [key]: value }, null, 2)}\n`);
	renameSync(temporary, USER_SETTINGS);
}

/** Error text without anything shaped like a key. */
function scrub(text: string): string {
	return text.replace(/AIza[\w-]{10,}|(?<=key=)[^\s&"']+/g, "<key>");
}


/** What `voice-duo keys` prints: the stored keys in order, and the number a new one gets. */
type StoredKeys = { keys: { slot: number; paid: boolean }[]; next: number; environment?: boolean };

const USAGE = "/voice on|off|status · setup · key <n> · approvals key|voice|auto · talk open|tap · screen on|off · " +
	"boxes filled|plain · cue on|off · sync <ms> · notes [on|off] · logs on|off · button on|off · mute|unmute · word <name> · fix <text>";
const APPROVALS: Record<string, string> = {
	key: "only Enter allows a risky action; a spoken no works",
	voice: "a clear spoken yes or Enter allows a risky action",
	auto: "risky actions run without asking, until voice mode stops",
};
const QUESTION_TIMEOUT_MS = 120_000;

// Instructions for Pi (the brain) in voice mode, sent with each request. The voice agent is only the interface.
const VOICE_MODE_RULES = `[Voice mode] The user is talking to you by voice. Everything you write as text is spoken aloud to
them, word for word, by a text-to-speech voice: you are the only one who talks to them.
- Speak first, then work. Start every turn with ONE short sentence, before any tool call: greet back, answer directly
  if you can, or say what you're about to look at ("Good question, let me check the fee code."). It is spoken the
  moment you write it. Don't write other text between tool calls.
- Your answer has two parts. First the full answer for the screen, as thorough as the question needs (lists, code,
  paths, reasoning). Then, on its own line at the very end, the spoken version, starting with "Say:". Only the opening
  sentence and the Say line are spoken.
- The Say line is for the ear: 2 to 4 short sentences, about 15 seconds, the way you'd say it to a colleague on a call
  (casual, contractions, rounded numbers, no code, file paths, symbols or markdown). Give the gist and the main points
  (for a list: how many, and the top ones by name), then drive the conversation: your recommendation and a question.
  Offer the rest instead of reading it all ("want the other three?"). Don't repeat your opening sentence.
- Short replies (small talk, a one-line answer) need no Say line: write them as speech; they are spoken as written.
- Visuals are the exception, not the default (see the screen note). Draw only when the user asks to see or visualize
  something, or when a picture is clearly easier than words (an architecture, a pipeline, a data flow, a state
  machine, a model architecture, a comparison). Then put it in your screen answer: Mermaid (flowchart, sequence,
  state, class, ER; the terminal draws it as boxes) for flows and structures, a small ASCII sketch for layouts and
  shapes, a table for comparisons, LaTeX for the math. Keep it small: a few boxes with short labels.
- Your written answer is folded away as notes; only visuals stay in view. Ordinary tables fold with it. If a table IS
  the visual (the user asked to see a comparison), put a line with just <!-- visual --> right before it.
- When you draw something, the Say line is a guided tour of the picture, not a reading of it: point to it ("Take a
  look at the diagram."), walk through it in the order it reads, name the one thing that matters most, and offer to
  zoom into a part.
- Take the time to look properly before answering; a thorough answer is worth a wait.
- The user's words come from speech recognition: they may contain filler, mishearings or half sentences. Interpret
  them sensibly; if a turn is just noise or a fragment, reply briefly or ask what they meant. Small talk gets a short,
  natural reply and no tools.
- If a message says the user interrupted you or stopped the voice, they only heard part of your last answer: go with
  what they say now, and repeat anything they missed only if it still matters. Stopping the voice only means they
  wanted quiet; it is not a no.
- If it is genuinely unclear, has several reasonable meanings, or is large or expensive, ask first with the ask_user
  tool (one short question, or 2-4 options). Otherwise just do it, or just answer.
- Big decisions always need the user's confirmation: committing, merging, pushing, opening or merging pull requests,
  deleting files or branches. If they asked for it, don't ask again: just run the command. voice-duo holds these
  commands and asks them itself, so a question from you would be the second one. If they did not ask for it, ask first
  with ask_user.
- Run risky steps as their own commands, not inside longer command chains.
- If they ask for a sub-agent or another agent, start one if you have a way to, say it started, and report its
  findings when it finishes. If you have no way to, say so; never quietly do the work yourself instead.`;
// Whether the user can see the screen, sent with every turn (/voice screen on|off).
const SCREEN_ON = "[Screen: on] The user is at the terminal and can see your answers, including diagrams.";
const SCREEN_OFF = "[Screen: off] The user is listening only and cannot see the screen: never rely on visuals; " +
	"describe things in words in the Say line, and keep spoken answers self-contained.";
const BARS = "▁▂▃▄▅▆▇█";

// Spoken turns are boxed: green for the user, purple (accent) for voice-duo. Typed messages and the instructions voice-duo sends
// to Pi are plain colored text, so spoken and typed are easy to tell apart.
type ThemeLike = { fg: (color: never, text: string) => string; appearance?: string };

// --- box colors ---
// Filled boxes use their own colors, chosen by contrast: the theme's purple on its own purple background was hard to
// read. `text` is what was said (or heard), `soon` is what voice-duo has not said yet. /voice boxes filled|plain.
type BoxColors = { bg: string; text: string; soon: string; border: string };
const BOX_COLORS: Record<"dark" | "light", Record<string, BoxColors>> = {
	dark: {
		accent: { bg: "#34264f", text: "#ffffff", soon: "#8c7fa8", border: "#b794f6" },
		success: { bg: "#1d3b2a", text: "#d3f5de", soon: "#8fb39c", border: "#6fcf97" },
	},
	light: {
		accent: { bg: "#ece3fb", text: "#2e0f63", soon: "#85799b", border: "#7c4ddb" },
		success: { bg: "#dcf2e1", text: "#14532d", soon: "#4f6858", border: "#2a8f52" },
	},
};
let boxesFilled = readUserSettings().boxes !== "plain";

function rgb(hex: string): string {
	return [1, 3, 5].map((at) => Number.parseInt(hex.slice(at, at + 2), 16)).join(";");
}

function boxColors(theme: ThemeLike, color: string): BoxColors | undefined {
	return boxesFilled ? BOX_COLORS[theme.appearance === "light" ? "light" : "dark"][color] : undefined;
}

/** Text inside a box: "text" = said or heard, "soon" = not spoken yet. */
function boxInk(theme: ThemeLike, color: string, kind: "text" | "soon", text: string): string {
	const own = boxColors(theme, color);
	if (own) return `\x1b[38;2;${rgb(own[kind])}m${text}\x1b[39m`;
	return theme.fg((kind === "text" ? color : "dim") as never, text);
}

function fill(theme: ThemeLike, color: string, line: string): string {
	const own = boxColors(theme, color);
	if (!own) return line;
	const bg = `\x1b[48;2;${rgb(own.bg)}m`;
	return `${bg}${line.replace(/\x1b\[(?:0|49)?m/g, (reset) => reset + bg)}\x1b[49m`; // resets inside keep the fill
}

function boxLines(label: string, text: string, color: string, theme: ThemeLike, width: number, note = "",
	maxBodyLines = Infinity, focusChars?: number): string[] {
	const own = boxColors(theme, color);
	const paint = (s: string) => (own ? `\x1b[38;2;${rgb(own.border)}m${s}\x1b[39m` : theme.fg(color as never, s));
	const inner = Math.max(10, width - 4);
	const title = ` ${label} `;
	const top = paint(`╭─${title}${"─".repeat(Math.max(0, inner - visibleWidth(title)))}─╮`);
	let wrapped = wrapTextWithAnsi(text + (note ? `  ${note}` : ""), inner);
	if (wrapped.length > maxBodyLines) {
		if (focusChars === undefined) {
			wrapped = wrapped.slice(-maxBodyLines); // keep the latest lines
		} else {
			// Keep the line being spoken in view, with a line of context above it.
			let seen = 0;
			let at = wrapped.length - 1;
			for (let i = 0; i < wrapped.length; i++) {
				seen += visibleWidth(wrapped[i]) + 1;
				if (seen >= focusChars) {
					at = i;
					break;
				}
			}
			const start = Math.max(0, Math.min(at - 1, wrapped.length - maxBodyLines));
			wrapped = wrapped.slice(start, start + maxBodyLines);
		}
	}
	const body = wrapped.map((line) =>
		fill(theme, color, `${paint("│")} ${line}${" ".repeat(Math.max(0, inner - visibleWidth(line)))} ${paint("│")}`),
	);
	return [fill(theme, color, top), ...body, fill(theme, color, paint(`╰${"─".repeat(inner + 2)}╯`))];
}

function spokenBox(label: string, text: string, color: string, theme: ThemeLike, note = "", rest = "") {
	// `rest` was written but not heard: readable, in the dim color.
	const body = [text && boxInk(theme, color, "text", text), rest && boxInk(theme, color, "soon", rest)].filter(Boolean).join(" ");
	return {
		render: (width: number) => boxLines(label, body, color, theme, width,
			note && boxInk(theme, color, "soon", note)),
		invalidate() {},
	};
}

// --- folding Pi's notes ---

/** Everything but the visual blocks (the inverse of visualsOnly): what "Pi's notes" holds. */
function proseOnly(markdown: string): string {
	const kept = new Set(visualsOnly(markdown).split("\n").filter((l) => l.trim()));
	const lines = markdown.split("\n");
	const out: string[] = [];
	for (let i = 0; i < lines.length; i++) {
		const fence = lines[i].match(/^\s*(```+|~~~+)\s*([\w-]*)/);
		if (fence && fence[2].toLowerCase() === "mermaid") {
			const end = lines.findIndex((l, j) => j > i && l.trim().startsWith(fence[1]));
			i = end === -1 ? lines.length : end;
			continue;
		}
		if (fence) { // other code blocks are details: keep them in the notes
			const end = lines.findIndex((l, j) => j > i && l.trim().startsWith(fence[1]));
			out.push(...lines.slice(i, (end === -1 ? lines.length - 1 : end) + 1));
			i = end === -1 ? lines.length : end;
			continue;
		}
		if (VISUAL_MARK.test(lines[i])) continue;
		if (!kept.has(lines[i]) || !lines[i].trim()) out.push(lines[i]);
	}
	return out.join("\n").replace(/\n{3,}/g, "\n\n");
}

const VISUAL_MARK = /^\s*<!--\s*visual\s*-->\s*$/i;
const BOX_DRAWING = /[\u2500-\u257f\u2580-\u259f\u25b2-\u25c4\u2190-\u21ff]{2,}|[│┃║]/;

/** Only the visual blocks of a Markdown answer (Mermaid, math, images, tables marked as visuals); the prose lives in "Pi's notes". */
function visualsOnly(markdown: string): string {
	const lines = markdown.split("\n");
	const out: string[] = [];
	for (let i = 0; i < lines.length; i++) {
		const line = lines[i];
		const fence = line.match(/^\s*(```+|~~~+)\s*([\w-]*)/);
		if (fence) {
			const end = lines.findIndex((l, j) => j > i && l.trim().startsWith(fence[1]));
			const last = end === -1 ? lines.length - 1 : end;
			if (fence[2].toLowerCase() === "mermaid") out.push(...lines.slice(i, last + 1), "");
			i = last;
			continue;
		}
		if (line.trim().startsWith("$$")) {
			const end = line.trim().length > 2 && line.trim().endsWith("$$") ? i
				: lines.findIndex((l, j) => j > i && l.trim().endsWith("$$"));
			const last = end === -1 ? i : end;
			out.push(...lines.slice(i, last + 1), "");
			i = last;
			continue;
		}
		if (/^\s*\|.*\|\s*$/.test(line)) {
			// A table is usually just a tidy written answer, so it folds with the notes. It stays visible only when Pi
			// marked it as a visual (the user asked to see a comparison).
			let last = i;
			while (/^\s*\|.*\|\s*$/.test(lines[last + 1] ?? "")) last += 1;
			let before = i - 1;
			while (before >= 0 && !lines[before].trim()) before -= 1;
			if (before >= 0 && VISUAL_MARK.test(lines[before])) out.push(...lines.slice(i, last + 1), "");
			i = last;
			continue;
		}
		if (/!\[[^\]]*\]\([^)]+\)/.test(line)) {
			out.push(line, "");
			continue;
		}
		// A diagram another renderer already drew (an extension such as pi-better-render turns Mermaid into box drawings before this
		// runs): keep its lines. Seen in testing: without this, a Mermaid-only answer vanished.
		if (BOX_DRAWING.test(line)) {
			out.push(line);
			if (!BOX_DRAWING.test(lines[i + 1] ?? "")) out.push("");
		}
	}
	while (out.length && !out[out.length - 1].trim()) out.pop();
	return out.join("\n");
}

// --- the talk button ---

type ButtonState = { starting?: boolean; listening: boolean; speaking: boolean; muted: boolean; recording?: boolean; turnMode?: string;
	thinking?: boolean };

function talkButton(s: ButtonState): { icon: string; label: string; hint: string; fg: string; bg: string } {
	if (s.turnMode === "tap") {
		// Tap to talk: tap once to record, tap again to send.
		if (s.recording) return { icon: "●", label: "RECORDING", hint: "tap to send · click or opt+v", fg: "error", bg: "toolErrorBg" };
		if (s.speaking) return { icon: "🔊", label: "DUO TALKING", hint: "tap to interrupt and talk", fg: "accent", bg: "toolPendingBg" };
		return { icon: "🎙", label: "TAP TO TALK", hint: s.listening ? "click or opt+v" : "click or opt+v (reconnects)", fg: "success", bg: "toolSuccessBg" };
	}
	if (s.starting) return { icon: "◌", label: "STARTING", hint: "one moment", fg: "dim", bg: "toolPendingBg" };
	if (!s.listening) return { icon: "○", label: "VOICE PAUSED", hint: "click or opt+v to listen", fg: "dim", bg: "toolPendingBg" };
	if (s.muted) return { icon: "⏸", label: "MIC OFF", hint: "click or opt+v to talk", fg: "warning", bg: "toolPendingBg" };
	if (s.speaking) return { icon: "🔊", label: "DUO TALKING", hint: "click or opt+v to stop it", fg: "accent", bg: "toolPendingBg" };
	if (s.thinking) return { icon: "💭", label: "Pi THINKING", hint: "heard you · Pi is writing its answer", fg: "accent", bg: "toolPendingBg" };
	return { icon: "🎙", label: "MIC ON", hint: "listening · click or opt+v to mute", fg: "success", bg: "toolSuccessBg" };
}

const WAITING_FOR_ACCESS = "waiting for microphone access";
const OFF_BUTTON = { icon: "○", label: "VOICE-DUO OFF", hint: "opt+v to talk", fg: "dim", bg: "toolPendingBg" };

function buttonWidth(b: { icon: string; label: string }): number {
	return visibleWidth(` ${b.icon} ${b.label} `);
}

// --- state ---------------------------------------------------------------------------------------------------

interface Question {
	request_id: string;
	kind: "approval" | "yesno" | "choice" | "text";
	question: string;
	detail?: string;
	options?: string[];
}

interface VoiceState {
	starting: boolean; // from /voice on until it listens
	listening: boolean;
	speaking: boolean;
	muted: boolean;
	captions: boolean;
	approvals: string;
	workStart: string;
	recording: boolean;
	turnMode: string;
	thinking: boolean;
	agentBase: number; // words already in `agent` before the line being spoken now
	agentHeard: number; // words of `agent` heard so far
	tier: string;
	model: string;
	cost: number;
	live: string; // what the user is saying right now (this turn)
	agent: string; // what voice-duo is saying (this turn)
	note: string; // last short status note
	micLevels: number[];
	speakerLevels: number[];
	pending: Question[];
	tasks: Array<Record<string, unknown>>;
	lastUserText: string;
}

const freshState = (): VoiceState => ({
	starting: false, listening: false, speaking: false, muted: false, recording: false, turnMode: "open", thinking: false, agentBase: 0, agentHeard: 0, captions: true, approvals: "key", workStart: "auto",
	tier: "", model: "", cost: 0, live: "", agent: "", note: "", micLevels: [], speakerLevels: [], pending: [],
	tasks: [], lastUserText: "",
});

type Resolver = (response: Record<string, unknown>) => void;

export default function voiceDuo(pi: ExtensionAPI) {
	let sidecar: ChildProcessWithoutNullStreams | undefined;
	let state = freshState();
	let ctxRef: ExtensionContext | undefined;
	let animation: ReturnType<typeof setInterval> | undefined;
	let requestRender: (() => void) | undefined;
	let unsubscribeInput: (() => void) | undefined;
	let stderrTail = "";
	let nextQuestionId = 1;
	const waiting = new Map<string, Resolver>();

	const voiceOn = () => sidecar !== undefined;
	const send = (message: Record<string, unknown>) => {
		if (sidecar?.stdin.writable) sidecar.stdin.write(`${JSON.stringify(message)}\n`);
	};
	const forward = (event: string, data: Record<string, unknown> = {}) => {
		if (voiceOn()) send({ type: "worker_event", event, ...data });
	};

	// --- the widget -------------------------------------------------------------------------------------------

	function widgetLines(width: number, theme: ExtensionContext["ui"]["theme"]): string[] {
		const s = state;
		const lines: string[] = [];
		let dot: string;
		let label: string;
		let meter = "";
		const bars = (levels: number[], color: string) =>
			theme.fg(color, levels.slice(-24).map((l) => BARS[Math.min(7, Math.floor(l * 8))]).join(""));
		// The talk button: what the mic is doing, in words, and what a click (or alt+v) does.
		const button = talkButton(s);
		if (s.speaking && !s.muted) meter = bars(s.speakerLevels, "accent");
		else if (s.listening && !s.muted && (s.turnMode !== "tap" || s.recording)) meter = bars(s.micLevels, s.recording ? "error" : "success");
		const settings = theme.fg(
			"dim",
			`${s.workStart} · approvals ${s.approvals}${s.captions ? "" : " · captions off"} · ${s.tier}`,
		);
		dot = theme.bg(button.bg as never, theme.fg(button.fg as never, ` ${button.icon} ${button.label} `));
		label = theme.fg("dim", button.hint);
		const head = `${dot} ${label}  ${meter}`;
		const gap = Math.max(1, width - visibleWidth(head) - visibleWidth(settings));
		lines.push(truncateToWidth(head + " ".repeat(gap) + settings, width));
		// While you speak, your words fill a green box; while voice-duo speaks, its words fill a purple one.
		if (s.live) lines.push(...boxLines("🎙 you", boxInk(theme as unknown as ThemeLike, "success", "text", s.live), "success", theme as unknown as ThemeLike, width, "", 6));
		const voice = "🔊 duo";
		if (s.agent.trim()) { // from the moment the line is known (all gray) until it has finished
			// Word by word: what has been heard so far in the box's color, the rest dim, following the voice.
			const words = s.agent.trim().split(/\s+/);
			const heard = Math.max(0, Math.min(words.length, s.agentHeard));
			const said = words.slice(0, heard).join(" ");
			const rest = words.slice(heard).join(" ");
			const text = [said && boxInk(theme as unknown as ThemeLike, "accent", "text", said),
				rest && boxInk(theme as unknown as ThemeLike, "accent", "soon", rest)].filter(Boolean).join(" ");
			lines.push(...boxLines(voice, text, "accent", theme as unknown as ThemeLike, width, "", 5, said.length));
		}
		for (const q of s.pending) {
			let text: string;
			if (q.kind === "approval") {
				const how = s.approvals === "voice" ? "say yes or no · Enter = yes" : "Enter to allow · say or press n for no";
				text = `⚠ approve: ${q.question} — ${q.detail ?? ""}  [${how}]`;
			} else if (q.kind === "yesno") {
				text = `? ${q.question}  [say yes or no · Enter = yes · n = no]`;
			} else if (q.kind === "choice") {
				text = `? ${q.question}  ${(q.options ?? []).join("  ")}  [say it · or press 1-${(q.options ?? []).length}]`;
			} else {
				text = `? ${q.question}  [say it, or type it and press Enter]`;
			}
			lines.push(...wrapTextWithAnsi(theme.fg("warning", text), width));
		}
		if (s.note) lines.push(truncateToWidth(theme.fg("dim", s.note), width));
		return lines;
	}

	// One action for the talk button (a click on it, or alt+v): pause or resume the mic, start listening when voice
	// is paused, or stop voice-duo mid-sentence when it is talking.
	function pressTalk(ctx: ExtensionContext) {
		ctxRef = ctx;
		const tap = String(readUserSettings().turn_mode ?? "open") === "tap";
		if (!voiceOn()) {
			// Tap mode: the tap that starts voice mode is already recording (the mic runs while it connects).
			failedKeys.clear();
			startVoice(ctx, tap ? ["--record-now"] : []);
			if (tap) Object.assign(state, { recording: true, turnMode: "tap" });
		} else if (state.turnMode === "tap") {
			state.recording = !state.recording; // show it at once; the sidecar confirms
			send({ type: "talk" });
		}
		else if (state.starting) return;
		else if (!state.listening) send({ type: "toggle" });
		else if (state.speaking && !state.muted) send({ type: "text", text: "/hush" });
		else send({ type: state.muted ? "unmute" : "mute" });
		updateFooter(ctx);
	}

	function updateFooter(ctx: ExtensionContext) {
		const b = talkButton(state);
		ctx.ui.setStatus("voice-duo", voiceOn() ? `${b.icon} ${b.label}` : undefined);
	}

	function showWidget(ctx: ExtensionContext) {
		ctx.ui.setWidget("voice-duo", (tui, theme) => {
			requestRender = () => {
				updateFooter(ctx);
				tui.requestRender();
			};
			return {
				render: (width: number) => (voiceOn() ? widgetLines(width, theme) : [
					truncateToWidth(theme.bg(OFF_BUTTON.bg as never, theme.fg(OFF_BUTTON.fg as never, ` ${OFF_BUTTON.icon} ${OFF_BUTTON.label} `))
						+ theme.fg("dim", ` ${OFF_BUTTON.hint}`), width)]),
				invalidate() {},
				// Fullscreen mode routes clicks here: the first line holds the talk button.
				handleMouse(event: { type: string; button: string; x: number; y: number }) {
					if (event.type !== "click" || event.button !== "left" || event.y !== 0) return undefined;
					if (event.x > buttonWidth(voiceOn() ? talkButton(state) : OFF_BUTTON) + 1) return undefined;
					pressTalk(ctx);
					return { handled: true, render: true };
				},
			};
		});
		if (voiceOn()) animation ??= setInterval(() => requestRender?.(), 50); // smooth word highlighting
	}

	/** Voice is off: only the button stays, unless the user hid it (/voice button off). Nothing runs behind it. */
	function showIdle(ctx: ExtensionContext) {
		hideWidget(ctx);
		if (readUserSettings().button !== false) showWidget(ctx);
	}

	function hideWidget(ctx: ExtensionContext) {
		if (animation) clearInterval(animation);
		animation = undefined;
		requestRender = undefined;
		ctx.ui.setWidget("voice-duo", undefined);
		ctx.ui.setStatus("voice-duo", undefined);
	}

	// --- entries in the conversation ------------------------------------------------------------------------------

	pi.registerEntryRenderer("voice-duo-user-voice", (entry, _opts, theme) =>
		spokenBox("🎙 you", (entry.data as { text: string }).text, "success",
			theme as unknown as ThemeLike),
	);
	pi.registerEntryRenderer("voice-duo-agent-voice", (entry, _opts, theme) => {
		const data = entry.data as { text: string; rest?: string; cut?: string; interrupted?: boolean; label?: string };
		const note = data.cut ? `(${data.cut})` : data.interrupted ? "(cut off)" : "";
		return spokenBox(data.label === "duo" || !data.label ? "🔊 duo" : data.label.replace("🔊 Pi", "🔊 duo"), data.text,
			"accent", theme as unknown as ThemeLike, note, data.rest);
	});
	pi.registerMessageRenderer("voice-duo-task", (message, _opts, theme) =>
		new Text(`${theme.fg("dim", "to Pi:")} ${theme.fg("warning", String((message.details as { request?: string } | undefined)?.request ?? message.content))}`, 1, 0),
	);
	pi.registerMessageRenderer("voice-duo-typed", (message, _opts, theme) =>
		new Text(`${theme.fg("dim", "typed:")} ${theme.fg("mdLink", String((message.details as { request?: string } | undefined)?.request ?? message.content))}`, 1, 0),
	);

	// --- sidecar events -------------------------------------------------------------------------------------------

	function onSidecarEvent(message: Record<string, any>) {
		const ctx = ctxRef;
		switch (message.type) {
			case "ready":
				state.tier = message.tier;
				keyId = message.key_id;
				state.model = message.model;
				state.approvals = message.approvals ?? state.approvals;
				state.workStart = message.work_start ?? state.workStart; // "pi" in Pi-voice mode
				state.note = `voice on · ${message.model} · ${message.tier} · ${message.vocabulary ?? 0} project names`;
				break;
			case "no_key":
				if (ctx && !message.slot) { // nothing stored yet: set it up now
					void setupVoice(ctx).then((ready) => {
						if (ready) startVoice(ctx);
					});
				} else {
					ctx?.ui.notify(`no Gemini key ${message.slot} is stored; add one with /voice setup`, "warning");
				}
				break;
			case "key_switched": {
				state.tier = message.tier;
				keyId = message.key_id;
				const what = message.kind === "limit" ? "reached its limit" : "was rejected by Google";
				const repeat = message.repeat ? " Please repeat what you just said." : "";
				ctx?.ui.notify(`Gemini key ${message.old} ${what}; now using key ${message.new}.${repeat}`, "info");
				break;
			}
			case "key_problem": {
				const what = message.kind === "limit" ? "has reached its limit" : "was rejected by Google";
				const stopped = `Voice stopped: Gemini key ${message.slot} ${what}`;
				if (keyId) failedKeys.add(keyId); // not offered again until the user starts voice mode: no endless switching
				const next = (message.paid as PaidKey[]).find((k) => !failedKeys.has(k.id));
				if (ctx && next) {
					void askPaid(ctx, next, `${stopped}. `).then((yes) => yes && useKey(ctx, next));
				} else {
					ctx?.ui.notify(`${stopped}, and there is no other key to switch to by itself. Try again later, pick one with /voice key <n>, or add one with /voice setup. Pi keeps working by text.`, "warning");
				}
				break;
			}
			case "state":
				if (message.listening && state.starting) {
					state.starting = false;
					if (ctx && readUserSettings().welcomed !== true) { // the very first time
						writeUserSetting("welcomed", true);
						ctx.ui.notify('You can talk now. Try: "What does this project do?" · opt+v turns the mic off and on · /voice off stops', "info");
					}
				}
				Object.assign(state, {
					listening: message.listening, speaking: message.speaking, muted: message.muted,
					recording: Boolean(message.recording), turnMode: message.turn_mode ?? state.turnMode,
					thinking: Boolean(message.thinking),
					captions: message.captions, approvals: message.approvals ?? state.approvals,
					workStart: message.work_start ?? state.workStart, cost: message.paid_cost ?? state.cost,
				});
				break;
			case "level":
				state.micLevels = [...state.micLevels, message.mic].slice(-48);
				state.speakerLevels = [...state.speakerLevels, message.speaker].slice(-48);
				break;
			case "user_live":
				state.live = message.text;
				break;
			case "user_said":
				state.live = "";
				state.lastUserText = message.text;
				pi.appendEntry("voice-duo-user-voice", { text: message.text });
				break;
			case "agent_text":
				state.agentBase = state.agent.trim() ? state.agent.trim().split(/\s+/).length : 0;
				state.agentHeard = state.agentBase;
				state.agent += message.text;
				break;
			case "agent_progress":
				state.agentHeard = state.agentBase + Number(message.words ?? 0);
				break;
			case "agent_cut":
				// Keep the lines already finished plus what was heard of this one; the rest stays readable, dimmed.
				state.agent = [...state.agent.trim().split(/\s+/).slice(0, state.agentBase), String(message.heard ?? "")].join(" ");
				cutNote = String(message.note ?? "");
				commitAgentTurn({ rest: String(message.unheard ?? ""), by: message.by });
				break;
			case "agent_done":
				commitAgentTurn();
				break;
			case "interrupted":
				state.note = `cut off after ${message.heard_s}s`;
				break;
			case "note":
				state.note = String(message.text).trim();
				break;
			case "tasks":
				state.tasks = message.tasks;
				state.pending = message.pending;
				break;
			case "worker_prompt":
				deliver(String(message.text), message.mode === "steer");
				break;
			case "worker_abort":
				ctx?.abort();
				break;
			case "answer_ui": {
				const resolve = waiting.get(message.request_id);
				waiting.delete(message.request_id);
				resolve?.(message.response ?? {});
				break;
			}
			case "paid_key":
				if (ctx) void askPaid(ctx, message as PaidKey).then((yes) => yes && useKey(ctx, message as PaidKey));
				break;
			case "ask_microphone":
				state.note = WAITING_FOR_ACCESS;
				ctx?.ui.notify("macOS is asking whether your terminal app may use the microphone. Choose Allow to talk.", "info");
				break;
			case "start_failed":
				ctx?.ui.notify(`Voice did not start: ${message.message}.`, "error");
				break;
			case "error":
				state.note = `voice error: ${message.message}`;
				break;
			case "stopped":
				state.note = `voice off (${message.reason})`;
				break;
		}
		requestRender?.();
	}

	let cutNote = ""; // tells Pi how much of its last reply was heard, if the next message is typed

	function commitAgentTurn(cut?: { rest: string; by?: string }) {
		const text = state.agent.replace(/<[^<>]{1,40}>|\{[a-z_ ]{1,20}\}/gi, "").trim();
		state.agent = "";
		state.agentBase = state.agentHeard = 0;
		// Pi-voice mode: the box holds what was actually spoken (the short version); Pi's message around it holds
		// the full answer, diagrams and details.
		const label = "🔊 duo"; // voice-duo speaks; in Pi-voice mode the words are Pi's, wrapped by voice-duo
		// Only lines with actual words: "..." or a silence marker is not something that was said.
		if (/[\p{L}\p{N}]/u.test(text + (cut?.rest ?? ""))) {
			pi.appendEntry("voice-duo-agent-voice", {
				text, label, rest: cut?.rest, cut: cut && (cut.by === "button" ? "stopped" : "interrupted"),
			});
		}
	}

	// Instructions from the voice agent go to Pi as custom messages (shown as plain text, sent to the model as a user
	// message), so they do not look like something the user typed.
	/** Pi has the ask_user tool only while voice mode needs it, so installing this changes nothing by itself. */
	let addedAskUser = false;
	function allowAskUser(on: boolean) {
		const active = pi.getActiveTools();
		if (on && !active.includes("ask_user")) {
			pi.setActiveTools([...active, "ask_user"]);
			addedAskUser = true;
		} else if (!on && addedAskUser) {
			pi.setActiveTools(active.filter((name) => name !== "ask_user"));
			addedAskUser = false;
		}
	}

	let voiceWork = false; // Pi is working on something that came through voice mode

	function sendToPi(customType: "voice-duo-task" | "voice-duo-typed", text: string, steer: boolean, forPi = text) {
		const ctx = ctxRef;
		voiceWork = true;
		// The model gets the voice-mode rules with the request; the screen shows only the request.
		const screen = readUserSettings().screen === false ? SCREEN_OFF : SCREEN_ON;
		const content = `${VOICE_MODE_RULES}\n${screen}\n\n${customType === "voice-duo-task" ? "The user said" : "The user typed"}: ${forPi}`;
		// Spoken turns already show as the green "you" box; only typed ones need their own line.
		const message = { customType, content, display: customType === "voice-duo-typed", details: { request: text } };
		if (!ctx || ctx.isIdle()) pi.sendMessage(message, { triggerTurn: true });
		else pi.sendMessage(message, { triggerTurn: true, deliverAs: steer ? "steer" : "followUp" });
	}

	function deliver(text: string, steer: boolean) {
		cutNote = ""; // a spoken message already carries it
		sendToPi("voice-duo-task", text, steer);
	}

	// With voice on, typed messages are shown as plain colored text too (spoken ones are boxed).
	pi.on("input", async (event, ctx) => {
		if (!voiceOn() || event.source !== "interactive" || event.images?.length) return { action: "continue" };
		const text = event.text.trim();
		if (!text || text.startsWith("/") || text.startsWith("!")) return { action: "continue" };
		ctxRef = ctx;
		const question = state.pending[0];
		if (question?.kind === "text") { // a typed answer to the open question, not a new request
			send({ type: "answer_key", request_id: question.request_id, answer: text });
			return { action: "handled" };
		}
		const heard = cutNote ? `${text}\n${cutNote}` : text;
		cutNote = "";
		sendToPi("voice-duo-typed", text, event.streamingBehavior === "steer", heard);
		send({ type: "typed", text }); // so the voice agent knows about typed work (status questions, results)
		return { action: "handled" };
	});

	// --- start and stop -----------------------------------------------------------------------------------------

	// --- setup: the Gemini key(s), typed or pasted hidden, checked, and kept in the macOS keychain ----------------------

	/** Run `voice-duo <args>`; `input` goes to stdin (never on the command line). Resolves with its last JSON line. */
	function runVoiceDuo(args: string[], input?: string): Promise<{ code: number; json?: Record<string, any>; err: string }> {
		return new Promise((done) => {
			const child = spawn("uv", ["run", "--no-dev", "--project", REPO, "voice-duo", ...args], { env: process.env });
			let out = "";
			let err = "";
			child.stdout.on("data", (chunk) => (out += chunk));
			child.stderr.on("data", (chunk) => (err = (err + chunk).slice(-2000)));
			child.on("error", (error) => done({ code: -1, err: String(error) }));
			child.on("close", (code) => {
				let json: Record<string, any> | undefined;
				try {
					json = JSON.parse(out.trim().split("\n").pop() ?? "");
				} catch {}
				done({ code: code ?? -1, json, err });
			});
			child.stdin.on("error", () => {});
			child.stdin.end(input === undefined ? "" : `${input}\n`);
		});
	}

	/** A one-line prompt that shows dots, never the text. Undefined when cancelled (Esc). */
	const KEY_INTRO = [
		"voice-duo uses Google's Gemini to hear you and to speak. For that you need your own Gemini API key.",
		"A free one is enough to start:",
		"  1. Open https://aistudio.google.com/apikey and sign in with a Google account.",
		"  2. Create an API key and copy it.",
		"  3. Paste it here. It is kept in your macOS keychain and never shown.",
		"Free keys have usage limits, and Google may use what they send for training. For private work, use a paid key.",
	];

	function askHidden(ctx: ExtensionContext, title: string, hint: string, intro: string[] = []): Promise<string | undefined> {
		return ctx.ui.custom<string | undefined>((tui, theme, _keys, done) => {
			let value = "";
			return {
				render: (width: number) => [
					...intro.flatMap((line) => wrapTextWithAnsi(line, width)), ...(intro.length ? [""] : []),
					truncateToWidth(theme.fg("accent", title), width),
					truncateToWidth(`  ${value ? "•".repeat(Math.min(value.length, 40)) : theme.fg("dim", "(paste your key)")}`, width),
					truncateToWidth(theme.fg("dim", hint), width),
				],
				invalidate() {},
				handleInput(data: string) {
					if (data === "\x1b" || data === "\x03") return done(undefined);
					if (data === "\r" || data === "\n") return done(value.trim() || undefined);
					if (data === "\x7f" || data === "\b") value = value.slice(0, -1);
					else value += data.replace(/\x1b\[20[01]~/g, "").replace(/\x1b\[[0-9;?]*[A-Za-z~]/g, "").replace(/[^\x21-\x7e]/g, "");
					tui.requestRender();
				},
			};
		});
	}

	/** Ask for a key, check it with Google and store it. Returns the stored keys, or undefined when cancelled. */
	async function addKey(ctx: ExtensionContext, slot: number): Promise<StoredKeys | undefined> {
		const free = slot === 1 ? "No, it is a free key" : "No, it is a free key: switch to it automatically when an earlier one runs out";
		for (;;) {
			const key = await askHidden(ctx, `Gemini API key ${slot}`, "Enter to save · Esc to cancel · get one: https://aistudio.google.com/apikey",
				slot === 1 ? KEY_INTRO : []);
			if (!key) return undefined;
			const kind = await ctx.ui.select("Does this key cost money?", [
				free, "Yes, or not sure (billing is on in its Google project): ask me before using it"]);
			if (!kind) return undefined;
			ctx.ui.notify("checking the key with Google…", "info");
			const result = await runVoiceDuo(["keys", "set", String(slot), kind === free ? "--free" : "--paid"], key);
			if (result.json?.ok) {
				ctx.ui.notify(`key ${slot} works and is saved in your macOS keychain`, "info");
				return result.json as StoredKeys;
			}
			ctx.ui.notify(`key ${slot} was not saved: ${result.json?.problem ?? (scrub(result.err).slice(-200) || "unknown error")}`, "error");
		}
	}

	/** `/voice setup`: check the machine, then add, replace or remove keys. True when voice mode can start. */
	function setupVoice(ctx: ExtensionContext): Promise<boolean> {
		return withDialog(() => runSetup(ctx));
	}

	async function runSetup(ctx: ExtensionContext): Promise<boolean> {
		if (process.platform !== "darwin") {
			ctx.ui.notify("voice mode needs macOS (it uses Apple's echo cancellation)", "error");
			return false;
		}
		const has = (command: string, args: string[]) => pi.exec(command, args).then((r) => r.code === 0, () => false);
		if (!(await has("uv", ["--version"]))) {
			ctx.ui.notify("voice mode needs uv: https://docs.astral.sh/uv/getting-started/installation/", "error");
			return false;
		}
		if (!(await has("xcrun", ["--find", "swiftc"]))) {
			ctx.ui.notify("voice mode needs Apple's command line tools; run: xcode-select --install", "error");
			return false;
		}
		ctx.ui.notify("preparing voice-duo (the first time downloads its Python packages)…", "info");
		const listed = await runVoiceDuo(["keys", "list"]);
		if (!listed.json) {
			ctx.ui.notify(`could not prepare voice-duo: ${scrub(listed.err).slice(-300)}`, "error");
			return false;
		}
		let stored = listed.json as StoredKeys;
		if (stored.keys.length === 0) {
			const added = await addKey(ctx, stored.next);
			if (!added) return false;
			stored = added;
		}
		for (;;) {
			const name = (k: StoredKeys["keys"][number]) => `key ${k.slot} (${k.paid ? "paid" : "free"})`;
			if (stored.environment) ctx.ui.notify("using the key in GEMINI_API_KEY; adding a key here replaces it", "info");
			const choices = ["Done", `Add key ${stored.next}`,
				...(stored.environment ? [] : stored.keys).flatMap((k) => [`Replace ${name(k)}`, `Remove ${name(k)}`])];
			const choice = await ctx.ui.select(`Gemini keys, used in this order: ${stored.keys.map(name).join(", ") || "none"}`, choices);
			if (!choice || choice === "Done") return stored.keys.length > 0;
			const slot = Number.parseInt(choice.replace(/^\D+/, ""), 10);
			if (choice.startsWith("Remove")) {
				const result = await runVoiceDuo(["keys", "remove", String(slot)]);
				if (result.json?.ok) stored = result.json as StoredKeys;
				else ctx.ui.notify(`key ${slot} was not removed: ${result.json?.problem ?? scrub(result.err).slice(-200)}`, "error");
			} else {
				stored = (await addKey(ctx, slot)) ?? stored;
			}
		}
	}

	// Keys are tracked by id, not by number: numbers change when keys are added or removed.
	type PaidKey = { slot: number; id: string };
	let keyId: string | undefined; // the key in use
	const paidOk = new Set<string>(); // paid keys the user agreed to use, for as long as Pi runs
	const failedKeys = new Set<string>(); // used up or rejected since the user last started voice mode

	/** Asked on screen, never by voice, before a key marked as paid is used. */
	async function askPaid(ctx: ExtensionContext, key: PaidKey, why = ""): Promise<boolean> {
		if (paidOk.has(key.id)) return true;
		const yes = await withDialog(() => ctx.ui.confirm(`${why}Use Gemini key ${key.slot}?`, "It is marked as paid (roughly $1 an hour)."));
		if (yes) paidOk.add(key.id);
		return yes;
	}

	/** Run a dialog; its keys must not answer a pending question. */
	async function withDialog<T>(show: () => Promise<T>): Promise<T> {
		dialogs += 1;
		try {
			return await show();
		} finally {
			dialogs -= 1;
		}
	}
	let dialogs = 0;

	/** Start or restart voice mode with one stored key, for this session only; without one, with the key in use. */
	function useKey(ctx: ExtensionContext, key?: number | PaidKey) {
		const muted = voiceOn() && state.muted;
		const id = typeof key === "object" ? key.id : key === undefined ? keyId : undefined;
		const flags = typeof key === "number" ? ["--key", String(key)] : id ? ["--key-id", id] : [];
		const start = () => {
			startVoice(ctx, flags);
			if (muted) send({ type: "mute" }); // still off after a restart
		};
		const child = sidecar;
		if (!child) return start();
		stopVoice();
		child.once("exit", start);
	}

	function startVoice(ctx: ExtensionContext, flags: string[] = []) {
		if (voiceOn()) {
			send({ type: "start" });
			return;
		}
		ctxRef = ctx;
		state = freshState();
		state.starting = true;
		allowAskUser(true);
		const args = [
			"run", "--no-dev", "--project", REPO, "voice-duo", "sidecar", "--workdir", ctx.cwd,
			"--pi-session", ctx.sessionManager.getSessionId(), ...flags, ...[...paidOk].flatMap((id) => ["--allow-paid", id]),
		];
		const child = spawn("uv", args, { cwd: ctx.cwd, env: process.env });
		sidecar = child;
		stderrTail = "";
		// The voice process reports its own steps, but not before uv has it running: a first start can sit there a while.
		const timers = [
			setTimeout(() => {
				if (sidecar !== child || !state.starting || state.note) return;
				state.note = EXPLANATION;
				requestRender?.();
			}, EXPLAIN_AFTER_MS),
			setTimeout(() => {
				if (sidecar === child && state.starting && state.note !== WAITING_FOR_ACCESS) ctx.ui.notify(slowStart(stderrTail), "warning");
			}, WARN_AFTER_MS),
		];
		for (const timer of timers) timer.unref();
		child.once("exit", () => timers.forEach(clearTimeout));
		let buffer = "";
		child.stdout.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			buffer += chunk;
			let newline = buffer.indexOf("\n");
			while (newline >= 0) {
				const line = buffer.slice(0, newline).trim();
				buffer = buffer.slice(newline + 1);
				newline = buffer.indexOf("\n");
				if (!line) continue;
				let message: Record<string, any>;
				try {
					message = JSON.parse(line);
				} catch {
					continue;
				}
				onSidecarEvent(message);
				if (message.type === "interrupted") commitAgentTurn({ rest: "" });
			}
		});
		child.stderr.setEncoding("utf8");
		child.stderr.on("data", (chunk: string) => {
			stderrTail = (stderrTail + chunk).slice(-4000);
		});
		child.on("error", (error) => {
			sidecar = undefined;
			allowAskUser(false);
			showIdle(ctx);
			ctx.ui.notify(`could not start voice-duo (${error.message}); run /voice setup`, "error");
		});
		child.stdin.on("error", () => {});
		child.on("exit", (code) => {
			sidecar = undefined;
			for (const resolve of waiting.values()) resolve({ cancelled: true });
			waiting.clear();
			commitAgentTurn();
			state.starting = state.listening = state.speaking = false;
			state.pending = [];
			if (!voiceWork) allowAskUser(false);
			if (code && ctxRef) ctxRef.ui.notify(`voice stopped (exit ${code}): ${scrub(stderrTail).slice(-300)}`, "error");
			if (ctxRef) showIdle(ctxRef);
			unsubscribeInput?.();
			unsubscribeInput = undefined;
		});
		showWidget(ctx);
		unsubscribeInput ??= ctx.ui.onTerminalInput((data) => handleKey(data, ctx));
	}

	function stopVoice() {
		if (!sidecar) return;
		send({ type: "quit" });
		const child = sidecar;
		setTimeout(() => child.kill("SIGTERM"), 5000).unref();
	}

	// Keys answer a pending question while the editor is empty: Enter = yes, n = no, 1-4 = option.
	function handleKey(data: string, ctx: ExtensionContext) {
		const question = state.pending[0];
		if (!question || dialogs > 0 || ctx.ui.getEditorText().trim() !== "") return undefined;
		const yesNo = question.kind === "approval" || question.kind === "yesno";
		let answer: string | undefined;
		if (data === "\r" || data === "\n") answer = yesNo ? "yes" : undefined;
		else if ((data === "n" || data === "N") && yesNo) answer = "no";
		else if (/^[1-9]$/.test(data) && question.kind === "choice") answer = data;
		if (answer === undefined) return undefined;
		send({ type: "answer_key", request_id: question.request_id, answer });
		return { consume: true };
	}

	// --- questions: the approval gate and ask_user ---------------------------------------------------------

	async function askThroughVoice(question: Omit<Question, "request_id">, method: string): Promise<Record<string, unknown>> {
		const request_id = `voice-duo-q${nextQuestionId++}`;
		const answer = new Promise<Record<string, unknown>>((resolve) => {
			waiting.set(request_id, resolve);
			setTimeout(() => {
				if (!waiting.delete(request_id)) return;
				resolve({ cancelled: true });
				send({ type: "ui_expired", request_id });
			}, QUESTION_TIMEOUT_MS).unref();
		});
		send({
			type: "ui_request", request_id, method,
			title: question.kind === "approval" ? `Approve: ${question.question}?` : question.question,
			message: question.detail ?? "", options: question.options ?? [],
		});
		return answer;
	}

	pi.on("tool_call", async (event, ctx) => {
		// Work that started by voice stays gated until Pi is done with it, even if voice mode stops meanwhile.
		if (!voiceOn() && !voiceWork) return undefined;
		const risk = riskOf(event.toolName, event.input, ctx.cwd);
		if (!risk) return undefined;
		const { reason, detail } = risk;
		if (risk.tooLong) return { block: true, reason: TOO_LONG };
		const allowed = voiceOn()
			? (await askThroughVoice({ kind: "approval", question: reason, detail }, "confirm")).confirmed === true
			: ctx.hasUI && (await ctx.ui.confirm(`Approve: ${reason}?`, detail, { timeout: QUESTION_TIMEOUT_MS }));
		if (allowed) return undefined;
		return {
			block: true,
			reason:
				`The user did not approve this action (${reason}), so the whole command did not run. Do not retry the ` +
				"risky part. Run safe steps as separate commands, and risky steps (push, delete, install) as their own " +
				"commands so each can be approved on its own.",
		};
	});

	pi.registerTool({
		name: "ask_user",
		label: "Ask user",
		description:
			"Ask the user a question and wait for the answer: yes/no (default), one of 2-4 options, or free text. Use it " +
			"whenever you need the user's decision to continue, instead of ending your turn with a question. Not for a " +
			"commit, push or delete they already asked for: running the command asks them.",
		parameters: Type.Object({
			question: Type.String({ description: "The question, in one short plain sentence that can be read aloud." }),
			options: Type.Optional(Type.Array(Type.String(), { description: "2 to 4 short options for a choice." })),
			free_text: Type.Optional(Type.Boolean({ description: "True to ask for a free-text answer." })),
		}),
		executionMode: "sequential",
		defaultActive: false, // see allowAskUser
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const reply = (text: string) => ({ content: [{ type: "text" as const, text }], details: {} });
			const options = (params.options ?? []).filter((o) => o.trim());
			if (voiceOn()) {
				const kind = options.length >= 2 ? "choice" : params.free_text ? "text" : "yesno";
				const method = kind === "choice" ? "select" : kind === "text" ? "input" : "confirm";
				const response = await askThroughVoice({ kind, question: params.question, options }, method);
				if (response.cancelled) return reply("The user did not answer; do not proceed with it.");
				if (kind === "yesno") return reply(response.confirmed ? "The user said yes." : "The user said no. Do not proceed with it.");
				return reply(`The user answered: ${String(response.value ?? "")}`);
			}
			if (!ctx.hasUI) return reply("No one is available to answer; continue without asking or stop.");
			if (options.length >= 2) {
				const choice = await ctx.ui.select(params.question, options, { timeout: QUESTION_TIMEOUT_MS });
				return reply(choice ? `The user chose: ${choice}` : "The user did not choose; do not proceed with it.");
			}
			if (params.free_text) {
				const text = await ctx.ui.input(params.question, "", { timeout: QUESTION_TIMEOUT_MS });
				return reply(text ? `The user answered: ${text}` : "The user gave no answer.");
			}
			const yes = await ctx.ui.confirm(params.question, "", { timeout: QUESTION_TIMEOUT_MS });
			return reply(yes ? "The user said yes." : "The user said no (or did not answer). Do not proceed with it.");
		},
	});

	// --- this session's events go to the talker -------------------------------------------------------------

	pi.on("agent_start", async (_event, ctx) => {
		ctxRef = ctx;
		forward("run_start");
	});
	pi.on("tool_execution_start", async (event) => {
		forward("tool_start", { call_id: event.toolCallId, name: event.toolName, args: event.args });
	});
	pi.on("tool_execution_end", async (event) => {
		const content = (event.result as { content?: Array<{ type: string; text?: string }> } | undefined)?.content ?? [];
		const text = content.map((c) => c.text ?? "").join("\n");
		forward("tool_end", {
			call_id: event.toolCallId, name: event.toolName, is_error: event.isError,
			duration_ms: event.durationMs, output_tail: text.slice(-400),
		});
	});
	// Pi-voice mode speaks Pi's first sentence as soon as it is written: forward the message while it streams (only
	// its start, and only when a sentence may have ended), then the whole message at the end.
	let messageIndex = 0;
	let partialSentAt = 0;
	const textOf = (message: { content?: Array<{ type: string; text?: string }> }) =>
		(message.content ?? []).filter((c) => c.type === "text").map((c) => c.text ?? "").join("\n").trim();
	pi.on("message_start", async (event) => {
		if ((event.message as { role?: string }).role !== "assistant") return;
		messageIndex += 1;
		partialSentAt = 0;
	});
	pi.on("message_update", async (event) => {
		const message = event.message as { role?: string; content?: Array<{ type: string; text?: string }> };
		if (message.role !== "assistant") return;
		const text = textOf(message);
		const kind = (event.assistantMessageEvent as { type?: string } | undefined)?.type;
		const partial = partialToSend(text, partialSentAt, kind === "text_end" || kind === "toolcall_start");
		if (partial === undefined) return;
		partialSentAt = text.length;
		forward("assistant_partial", { text: partial, msg: messageIndex });
	});
	pi.on("message_end", async (event) => {
		const message = event.message as { role?: string; content?: Array<{ type: string; text?: string }> };
		if (message.role !== "assistant") return;
		const text = textOf(message);
		if (text) forward("assistant_text", { text, msg: messageIndex });
		// The written answer behind the spoken one, folded: prose only (visuals stay in Pi's message; the Say line is
		// in the voice-duo box). A short spoken-only reply needs none. Added a moment later, so it lands below Pi's message.
		const notes = proseOnly(text.replace(/^[ \t>*_]*(?:🔊\s*)?say:[\s\S]*$/im, "")).trim();
		const lines = notes.split("\n").filter((l) => l.trim()).length;
		if (foldActive() && notes && (lines > 2 || notes.length > 240)) {
			setTimeout(() => pi.appendEntry("voice-duo-notes", { text: notes, lines }), 50);
		}
	});
	pi.on("agent_settled", async (event) => {
		voiceWork = false;
		if (!voiceOn()) allowAskUser(false);
		forward("settled", { aborted: event.aborted });
	});
	pi.on("session_shutdown", async () => {
		stopVoice();
	});

	// --- commands -------------------------------------------------------------------------------------------

	pi.registerCommand("voice", {
		description: `Voice mode: ${USAGE}`,
		handler: async (args, ctx) => {
			ctxRef = ctx;
			const [sub = "on", ...rest] = args.trim().split(/\s+/).filter(Boolean);
			const value = rest.join(" ");
			switch (sub) {
				case "on":
					failedKeys.clear();
					startVoice(ctx);
					break;
				case "off":
					stopVoice();
					break;
				case "setup":
					if (await setupVoice(ctx)) ctx.ui.notify("ready: /voice on (or opt+v) to start talking", "info");
					break;
				case "key": {
					const slot = Number.parseInt(value, 10);
					if (slot >= 1) {
						failedKeys.clear();
						useKey(ctx, slot);
					} else ctx.ui.notify(`using ${state.tier || "key 1"} · /voice key <n> to switch for this session · /voice setup to add, replace or remove keys`, "info");
					break;
				}
				case "status":
					ctx.ui.notify(
						voiceOn()
							? `voice on · ${state.listening ? "listening" : "not listening"} · ${state.workStart} · approvals ${state.approvals} · ${state.tier} · ≈ $${state.cost.toFixed(4)} if paid`
							: "voice off · /voice on to start",
						"info",
					);
					break;
				case "approvals": {
					const now = voiceOn() ? state.approvals : String(readUserSettings().approvals ?? "key");
					if (!(value in APPROVALS)) {
						ctx.ui.notify(`approvals: ${now} (${APPROVALS[now] ?? ""}) · /voice approvals key|voice|auto`, "info");
					} else if (value === "auto" && !voiceOn()) {
						ctx.ui.notify("approvals auto is never saved: turn voice on first, then use it for that session", "info");
					} else {
						if (value !== "auto") writeUserSetting("approvals", value);
						send({ type: "settings", approvals: value });
						ctx.ui.notify(`approvals: ${value} (${APPROVALS[value]})`, value === "auto" ? "warning" : "info");
					}
					break;
				}
				case "talk": {
					if (value !== "tap" && value !== "open") {
						ctx.ui.notify(`talk mode: ${String(readUserSettings().turn_mode ?? "open")} · /voice talk open (hands-free) | tap (tap opt+v to talk, again to send)`, "info");
						break;
					}
					writeUserSetting("turn_mode", value);
					ctx.ui.notify(`talk mode: ${value === "tap" ? "tap opt+v to talk, tap again to send" : "hands-free"}${voiceOn() ? "; restarting voice mode" : ""}`, "info");
					if (voiceOn()) {
						useKey(ctx); // the same key
					}
					break;
				}
				case "sync": {
					const ms = Number.parseInt(value, 10);
					if (!value || Number.isNaN(ms) || Math.abs(ms) > 2000) {
						ctx.ui.notify(`highlight sync: ${Number(readUserSettings().highlight_delay_ms ?? 0)} ms · /voice sync <ms>: positive if the highlight runs ahead of the voice, negative if it lags`, "info");
						break;
					}
					writeUserSetting("highlight_delay_ms", ms);
					send({ type: "settings", highlight_delay_ms: ms });
					ctx.ui.notify(`highlight sync: ${ms} ms`, "info");
					break;
				}
				case "boxes": {
					if (value !== "filled" && value !== "plain") {
						ctx.ui.notify(`boxes: ${boxesFilled ? "filled" : "plain"} · /voice boxes filled|plain`, "info");
						break;
					}
					writeUserSetting("boxes", value);
					boxesFilled = value === "filled";
					(redraw ?? requestRender)?.();
					ctx.ui.notify(`boxes: ${value}`, "info");
					break;
				}
				case "cue": {
					if (value !== "on" && value !== "off") {
						ctx.ui.notify(`thinking cue: ${readUserSettings().cue === false ? "off" : "on"} · /voice cue on|off`, "info");
						break;
					}
					writeUserSetting("cue", value === "on");
					send({ type: "settings", cue: value === "on" });
					ctx.ui.notify(value === "on" ? "thinking cue on: a chime when Pi has your turn, soft pulses while it writes" : "thinking cue off", "info");
					break;
				}
				case "button": {
					if (value === "on" || value === "off") writeUserSetting("button", value === "on");
					if (!voiceOn()) showIdle(ctx);
					ctx.ui.notify(readUserSettings().button === false
						? "the button is hidden while voice is off · opt+v and /voice on still work"
						: "the button shows while voice is off · /voice button off hides it", "info");
					break;
				}
				case "logs": {
					if (value === "on" || value === "off") writeUserSetting("logs", value === "on");
					const on = readUserSettings().logs === true;
					ctx.ui.notify(on
						? `session logs on (starting with the next /voice on): what you say, Pi's answers and its commands are saved in ${resolve(REPO, "runs", "sessions")}`
						: `session logs off: nothing new is saved from the next /voice on · older logs: ${resolve(REPO, "runs", "sessions")}`, "info");
					break;
				}
				case "notes": {
					if (value !== "on" && value !== "off") setNotesOpen(!notesOpen, ctx);
					else setNotesOpen(value === "on", ctx);
					break;
				}
				case "screen": {
					if (value !== "on" && value !== "off") {
						ctx.ui.notify(`screen: ${readUserSettings().screen === false ? "off (voice only)" : "on (voice + screen)"} · /voice screen on|off`, "info");
						break;
					}
					writeUserSetting("screen", value === "on");
					ctx.ui.notify(value === "on" ? "voice + screen: Pi may show diagrams when they help" : "voice only: Pi describes everything in words", "info");
					break;
				}
				case "word":
				case "fix":
					if (!value) {
						if (sub === "fix") ctx.ui.setEditorText(`/voice fix ${state.lastUserText}`);
						else ctx.ui.notify("/voice word <name>: a name to recognize", "info");
					} else if (!voiceOn()) {
						ctx.ui.notify(`turn voice on first, then /voice ${sub}`, "info");
					} else if (sub === "word") {
						send({ type: "word", text: value });
					} else {
						const heard = state.lastUserText;
						send({ type: "correct", heard, text: value });
						state.lastUserText = value;
						sendToPi("voice-duo-typed", `Correction: my last message was transcribed as "${heard}", but I said: "${value}". Go by the corrected version.`, true);
					}
					break;
				case "mute":
				case "unmute":
					send({ type: sub });
					break;
				default:
					ctx.ui.notify(`usage: ${USAGE}`, "info");
			}
		},
	});

	// --- Pi's notes, folded ---------------------------------------------------------------------------------
	// In voice mode the conversation is the 🎙 you / 🔊 duo boxes. Pi's own message shows only its visuals (diagrams,
	// tables, formulas, images); its written answer goes into a "Pi's notes" entry right after it, folded to one line,
	// which Pi's expand key (Ctrl+O) opens and closes live. Display only: the session and Pi's context keep the full
	// text. (A Markdown transform alone can't be toggled: Pi caches transformed messages.)
	// VOICE_DUO_FOLD_PREVIEW=1 folds without voice mode (to look at the layout without a microphone).
	const foldActive = () => voiceOn() || process.env.VOICE_DUO_FOLD_PREVIEW === "1";
	pi.registerMarkdownTransformer((markdown, { messageType }) => {
		if (!foldActive() || messageType !== "assistant") return markdown;
		return visualsOnly(markdown);
	});

	// Pi's notes have their own toggle (opt+r or /voice notes), separate from tool output (Ctrl+O). The component
	// reads the toggle each time it is drawn, so flipping it redraws every notes entry at once.
	let notesOpen = false;
	let redraw: (() => void) | undefined;
	pi.registerEntryRenderer("voice-duo-notes", (entry, _opts, theme) => {
		const data = entry.data as { text: string; lines: number };
		const folded = new Text(
			theme.fg("dim", `▸ Pi's notes · ${data.lines} line${data.lines === 1 ? "" : "s"} · opt+r to expand`), 1, 0);
		const open = new Markdown(data.text, 1, 0, getMarkdownTheme());
		return {
			render: (width: number) => (notesOpen ? open : folded).render(width),
			invalidate() {
				folded.invalidate();
				open.invalidate();
			},
		};
	});

	function setNotesOpen(open: boolean, ctx?: ExtensionContext) {
		notesOpen = open;
		(redraw ?? requestRender)?.();
		ctx?.ui.notify(open ? "Pi's notes expanded · opt+r or /voice notes off to fold" : "Pi's notes folded · opt+r or /voice notes on to expand", "info");
	}

	pi.registerShortcut("alt+r", {
		description: "Voice (opt+r): expand or fold Pi's notes, its written answer behind the spoken one; Ctrl+O is tool output",
		handler: async (ctx) => setNotesOpen(!notesOpen, ctx),
	});

	pi.on("session_start", async (_event, ctx) => {
		if (!voiceOn()) showIdle(ctx);
		// A redraw handle that exists even before voice mode starts (an empty widget below the editor).
		ctx.ui.setWidget("voice-duo-notes-redraw", (tui) => {
			redraw = () => tui.requestRender();
			return { render: () => [], invalidate() {} };
		}, { placement: "belowEditor" });
	});

	pi.registerShortcut("alt+v", {
		description: "Voice (opt+v): the talk button (mic on/off; stops voice-duo mid-sentence; starts voice mode if it is off)",
		handler: async (ctx) => pressTalk(ctx),
	});
}
