// node --test tests/startup.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { lastStep, slowStart } from "../extensions/voice-duo/startup.ts";

test("the last step is uv's last line, without colors", () => {
	assert.equal(lastStep("Using CPython 3.12\n\x1b[36mDownloading\x1b[0m numpy (5.1MiB)\n\n"), "Downloading numpy (5.1MiB)");
	assert.equal(lastStep(""), "");
});

test("a slow start says what it is doing and how to stop it", () => {
	assert.match(slowStart("Downloading numpy (5.1MiB)\n"), /last step: Downloading numpy.*\/voice off.*\/voice setup/);
	assert.doesNotMatch(slowStart(""), /last step/);
});
