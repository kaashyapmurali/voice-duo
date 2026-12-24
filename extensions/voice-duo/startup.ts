/** What to tell the user while voice mode starts. Pure functions, so they can be tested without Pi. */

export const EXPLAIN_AFTER_MS = 3_000; // a normal start is over by then
export const WARN_AFTER_MS = 45_000;

/** The last thing uv reported, such as "Downloading numpy (5.1MiB)": the part of the start that needs the network. */
export function lastStep(stderr: string): string {
	const plain = stderr.replace(/\x1b\[[0-9;]*[A-Za-z]/g, "");
	return plain.split(/[\r\n]+/).map((line) => line.trim()).filter(Boolean).at(-1)?.slice(0, 120) ?? "";
}

export const EXPLANATION = "getting voice-duo ready (the first start downloads its Python packages)… · /voice off cancels";

export function slowStart(stderr: string): string {
	const step = lastStep(stderr);
	return `Voice is still starting${step ? ` (last step: ${step})` : ""}. On a slow connection the first start can take ` +
		"a few minutes. To stop it: /voice off. To check your setup: /voice setup.";
}
