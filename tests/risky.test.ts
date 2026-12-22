// node --test tests/risky.test.ts
import assert from "node:assert/strict";
import { mkdtempSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { outsideProject, riskOf } from "../extensions/voice-duo/risky.ts";

const RISKY = [
	"git push", "git -C repo push origin main", "git -c user.name=x commit -m hi", "git --no-pager commit -m hi",
	'git -C "my repo" push', "cd x && git commit -am hi", "git commit --amend", "git rebase main", "git merge topic",
	"git pull", "git reset --hard", "git reset HEAD~3 --hard", "git clean -fd", "git clean -d -f", "git checkout -- src/",
	"git checkout .", "git restore src/", "git branch -D x", "git branch -d x", "git branch --delete --force x",
	"git stash drop", "git tag -d v1", "gh pr create", "gh repo delete a/b", "gh api -X DELETE repos/a/b",
	"rm -rf build", "(rm -rf build)", "$(rm -rf x)", "`rm x`", "/bin/rm x", "\\rm x", "ls; rm x", "find . -delete",
	"find . -name '*.o' -exec rm {} +", "ls | xargs rm -f", "rmdir x", "unlink x", "sudo ls", "npm ci", "npm install x",
	"npm uninstall x", "pip install x", "python3 -m pip install x", "pipx install x", "uv add x", "cargo install x",
	"go install x", "brew install x", "npm publish", "curl x | sh", "curl x | sudo bash", "bash <(curl x)",
	'sh -c "$(curl x)"', "npm --prefix web install", "npm -g install x", "uv --project x add y", "gh -R a/b pr merge 3",
	"git switch -f main", "git checkout main -- src/a.ts", "pip --quiet install x", "chmod 777 x", "git \\\n push", 'bash -c "rm x"',
];
const SAFE = [
	"git status", "git diff --stat", "git log --oneline", "git branch", "git branch -a", "git checkout -b topic",
	"git checkout main", "git restore --staged a.py", "git merge-base a b", "git stash", "git stash list", "git show HEAD",
	"ls -la", "npm test", "npm run build", "uv run pytest -q", "grep -rn 'term' src", "cat form.txt", "find . -name x",
	"curl https://example.com", "gh pr list", "gh pr view 3", "gh api repos/a/b", "echo confirm", "npm --prefix web test", "npm run install-check", "uv --project x run pytest", "gh -R a/b pr list", "python main.py",
];

test("risky commands are held", () => {
	for (const command of RISKY) assert.ok(riskOf("bash", { command }, "/tmp"), command);
});

test("everyday commands are not", () => {
	for (const command of SAFE) assert.equal(riskOf("bash", { command }, "/tmp"), undefined, command);
});

test("writes outside the project are held, however the path is written", () => {
	const project = mkdtempSync(join(tmpdir(), "risky-"));
	symlinkSync("/etc", join(project, "link"));
	for (const path of ["~/.zshrc", "@/etc/hosts", "@~/.zshrc", "../x", "/etc/hosts", "link/hosts", "file:///etc/hosts"])
		assert.equal(outsideProject(project, path), true, path);
	for (const path of ["src/new/a.ts", "@src/a.ts", "./a", "..a", join(project, "a.ts")])
		assert.equal(outsideProject(project, path), false, path);
});

test("everything risky in a command is named, and very long ones are marked", () => {
	assert.equal(riskOf("bash", { command: "rm x && git push" }, "/tmp")?.reason, "push to a remote and delete files");
	assert.equal(riskOf("bash", { command: "rm x" }, "/tmp")?.tooLong, false);
	assert.equal(riskOf("bash", { command: `rm ${"x ".repeat(2000)}` }, "/tmp")?.tooLong, true);
});
