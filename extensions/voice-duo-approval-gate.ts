/**
 * voice-duo approval gate: asks the user before risky actions by the voice-duo worker.
 *
 * Loaded by voice-duo with `pi -e`. Before a risky tool call it calls `ctx.ui.confirm`, which reaches voice-duo over
 * RPC as an `extension_ui_request`; voice-duo asks the user (by voice or key) and answers. No answer within the timeout
 * counts as "no". Set VOICE_DUO_APPROVAL_MODE=auto to allow everything (voice-duo --approvals auto).
 *
 * What counts as risky is in voice-duo/risky.ts, shared with the voice mode extension.
 *
 * It also gives the worker an `ask_user` tool for decisions (yes/no, a choice among options, or free text). The
 * questions reach voice-duo the same way, so the user sees them on screen and can answer by voice or key.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { riskOf, TOO_LONG } from "./voice-duo/risky.ts";

const TIMEOUT_MS = Number(process.env.VOICE_DUO_APPROVAL_TIMEOUT_MS ?? 120_000);

const AskParams = Type.Object({
	question: Type.String({ description: "The question, in one short plain sentence that can be read aloud." }),
	options: Type.Optional(
		Type.Array(Type.String(), {
			description: "2 to 4 short options for a choice. Omit for a yes/no question or a free-text answer.",
		}),
	),
	free_text: Type.Optional(Type.Boolean({ description: "True to ask for a free-text answer instead of yes/no." })),
});

export default function (pi: ExtensionAPI) {
	pi.registerTool({
		name: "ask_user",
		label: "Ask user",
		description:
			"Ask the user a question and wait for the answer: yes/no (default), one of 2-4 options, or free text. " +
			"Use it whenever you need the user's decision or approval to continue, instead of ending your turn with a " +
			"question. The user answers by voice or key.",
		parameters: AskParams,
		executionMode: "sequential",
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const reply = (text: string) => ({ content: [{ type: "text" as const, text }], details: {} });
			if (!ctx.hasUI) return reply("No one is available to answer; continue without asking or stop.");
			const options = (params.options ?? []).filter((o) => o.trim());
			if (options.length >= 2) {
				const choice = await ctx.ui.select(params.question, options, { timeout: TIMEOUT_MS });
				return reply(choice ? `The user chose: ${choice}` : "The user did not choose; do not proceed with it.");
			}
			if (params.free_text) {
				const text = await ctx.ui.input(params.question, "", { timeout: TIMEOUT_MS });
				return reply(text ? `The user answered: ${text}` : "The user gave no answer.");
			}
			const yes = await ctx.ui.confirm(params.question, "", { timeout: TIMEOUT_MS });
			return reply(yes ? "The user said yes." : "The user said no (or did not answer). Do not proceed with it.");
		},
	});

	pi.on("tool_call", async (event, ctx) => {
		if ((process.env.VOICE_DUO_APPROVAL_MODE ?? "ask") === "auto") return undefined;

		const risk = riskOf(event.toolName, event.input, ctx.cwd);
		if (!risk) return undefined;
		const { reason, detail } = risk;
		if (risk.tooLong) return { block: true, reason: TOO_LONG };

		if (!ctx.hasUI) return { block: true, reason: `Blocked (no one to approve): ${reason}` };
		const allowed = await ctx.ui.confirm(`Approve: ${reason}?`, detail, { timeout: TIMEOUT_MS });
		if (allowed) return undefined;
		return {
			block: true,
			reason:
				`The user did not approve this action (${reason}), so the whole command did not run. Do not retry the ` +
				"risky part. Run any safe steps from it as separate commands, and run risky steps (push, delete, " +
				"install) as their own commands so each can be approved on its own.",
		};
	});
}
