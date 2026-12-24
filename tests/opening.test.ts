// node --test tests/opening.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { partialToSend } from "../extensions/voice-duo/opening.ts";

test("a sentence is passed on once the next one has begun", () => {
	assert.equal(partialToSend("Let me check", 0, false), undefined);
	assert.equal(partialToSend("Let me check.", 0, false), undefined); // "3." may still become "3.5"
	assert.equal(partialToSend("Let me check. The", 0, false), "Let me check. The");
});

test("a sentence before a tool call is passed on when its text block ends", () => {
	assert.equal(partialToSend("I'll make the fix first.", 0, true), "I'll make the fix first.\n");
});

test("nothing is sent twice, and long texts are left for the end", () => {
	assert.equal(partialToSend("Let me check.", 13, true), undefined);
	assert.equal(partialToSend("x".repeat(601), 0, true), undefined);
});
