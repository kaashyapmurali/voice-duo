/**
 * When to pass on a message that Pi is still writing, so its first sentence can be spoken right away. `sent` is how much
 * of the text was passed on before. Returns the text to send, or undefined if no new sentence can have ended yet.
 */
export function partialToSend(text: string, sent: number, blockEnded: boolean): string | undefined {
	if (text.length > 600 || text.length <= sent) return undefined;
	// "I'll make the fix first." followed by a tool call: no next word ever comes, but the text block has ended. Without
	// this, the sentence waited until the whole tool call was written (5 s and more for an edit).
	if (blockEnded) return `${text}\n`;
	return /[.!?:]\s|\n/.test(text.slice(sent)) ? text : undefined;
}
