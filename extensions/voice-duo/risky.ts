/**
 * Which tool calls need the user's OK. Pattern-based and best effort: it catches the common ways an agent commits,
 * pushes, deletes, installs or writes outside the project. It is not a sandbox.
 */

import { realpathSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** `tooLong`: more than anyone can check on screen, so it is refused instead of asked. */
export type Risk = { reason: string; detail: string; tooLong?: boolean };

// git with its global options: `git -C repo push`, `git -c user.name=x commit`, `git --no-pager commit`.
const GIT = String.raw`\bgit(?:\s+-[Cc]\s+(?:"[^"]*"|'[^']*'|\S+)|\s+--[\w-]+(?:=\S+)?)*\s+`;
const git = (rest: string) => new RegExp(GIT + rest);
// Where a command name can start: the beginning, after a separator, inside ( ) $( ) or backticks, or after a path.
const START = String.raw`(?:^|[\s;&|({\x60"'\\/])`;
const command = (rest: string) => new RegExp(START + rest, "m");
// Options before the subcommand: `npm --prefix web install`, `gh -R a/b pr merge`.
const OPT = String.raw`(?:\s+-[^\s;&|]+(?:\s+[^\s;&|-][^\s;&|]*)?)*?`;
const SHELL = String.raw`(?:ba|z|da)?sh\b`;

const RISKY_COMMANDS: Array<[RegExp, string]> = [
	[git(String.raw`push\b`), "push to a remote"],
	[git(String.raw`(?:rebase|filter-branch|filter-repo)\b|${GIT}commit\b[^;&|\n]*--amend\b`), "rewrite git history"],
	[git(String.raw`(?:commit|cherry-pick|revert|am)\b`), "commit changes"],
	[git(String.raw`(?:merge(?!-)|pull)\b`), "merge branches"],
	[command(String.raw`gh${OPT}\s+pr${OPT}\s+(?:create|merge|close)\b`), "open, merge or close a pull request"],
	[command(String.raw`gh${OPT}\s+(?:repo|release|issue|secret|variable)\s+(?:create|delete|edit|archive|rename|close|set)\b`), "change something on GitHub"],
	[command(String.raw`gh${OPT}\s+api\b[^;&|\n]*(?:-X|--method)[\s=]*(?:POST|PUT|PATCH|DELETE)\b`), "change something on GitHub"],
	[git(String.raw`reset\b[^;&|\n]*--(?:hard|merge|keep)\b`), "discard local changes (git reset)"],
	[git(String.raw`clean\b[^;&|\n]*\s(?:-[a-zA-Z]*f|--force\b)`), "delete untracked files (git clean)"],
	[git(String.raw`checkout\b[^;&|\n]*\s(?:--\s|-f\b|--force\b|\.(?:\s|$))`), "discard local changes"],
	[git(String.raw`restore\b(?![^;&|\n]*--staged\b(?![^;&|\n]*--worktree\b))`), "discard local changes"],
	[git(String.raw`switch\b[^;&|\n]*\s(?:-f\b|--force\b|--discard-changes\b)`), "discard local changes"],
	[git(String.raw`branch\b[^;&|\n]*\s(?:-[a-zA-Z]*[dD]\b|--delete\b)`), "delete a branch"],
	[git(String.raw`tag\b[^;&|\n]*\s(?:-d\b|--delete\b)`), "delete a tag"],
	[git(String.raw`stash\s+(?:drop|clear)\b`), "delete stashed changes"],
	[git(String.raw`worktree\s+remove\b`), "delete a worktree"],
	[command(String.raw`(?:rm|rmdir|unlink|shred|trash)\s`), "delete files"],
	[/\bfind\b[^;|\n]*\s-delete\b/, "delete files"],
	[command(String.raw`(?:sudo|doas)\s`), "run with sudo"],
	[command(String.raw`(?:pip3?|pipx)${OPT}\s+(?:install|uninstall)\b|\buv${OPT}\s+(?:add|remove|pip\s+(?:install|uninstall)|tool\s+(?:install|uninstall))\b`), "change Python packages"],
	[/\bpython[\d.]*\s+-m\s+pip\s+(?:install|uninstall)\b/, "change Python packages"],
	[command(String.raw`(?:npm|pnpm|yarn|bun)${OPT}\s+(?:i|ci|install|add|remove|rm|uninstall|un)\b`), "change JavaScript packages"],
	[command(String.raw`(?:npm|pnpm|yarn|bun|cargo|twine|uv)${OPT}\s+(?:publish|upload)\b`), "publish a package"],
	[command(String.raw`(?:cargo|go|gem)${OPT}\s+install\b`), "install packages"],
	[command(String.raw`brew${OPT}\s+(?:install|reinstall|upgrade|uninstall|remove|tap)\b`), "change Homebrew packages"],
	[new RegExp(String.raw`\b(?:curl|wget)\b[^;\n]*\|\s*(?:\S*/)?(?:sudo\s+)?${SHELL}`), "run a downloaded script"],
	[new RegExp(String.raw`${SHELL}[^;|\n]*(?:<\(|\$\(|\x60)\s*(?:curl|wget)\b`), "run a downloaded script"],
	[/\bchmod\s+(?:-R\s+)?0?777\b/, "make files world-writable"],
];

const MAX_SHOWN = 2000;
export const TOO_LONG = "This command contains a risky step but is too long to show the user for approval, so it did not run. " +
	"Run the risky step as its own short command.";

/** Follow symlinks in the part of the path that exists. */
function real(path: string): string {
	try {
		return realpathSync(path);
	} catch {
		const parent = dirname(path);
		return parent === path ? path : join(real(parent), basename(path));
	}
}

/** Reads the path the way Pi's write and edit tools do: a leading "@" is dropped, "~" and file:// URLs are expanded. */
export function outsideProject(cwd: string, path: string | undefined): boolean {
	if (!path) return false;
	let target = path.trim().replace(/^@/, "");
	if (target.startsWith("file://")) target = fileURLToPath(target);
	if (target === "~" || target.startsWith("~/")) target = homedir() + target.slice(1);
	const rel = relative(real(cwd), real(resolve(cwd, target)));
	return rel === ".." || rel.startsWith("../") || isAbsolute(rel);
}

export function riskOf(toolName: string, input: unknown, cwd: string): Risk | undefined {
	if (toolName === "bash") {
		const text = String((input as { command?: unknown }).command ?? "").replace(/\\\n/g, " ");
		const reasons = [...new Set(RISKY_COMMANDS.filter(([pattern]) => pattern.test(text)).map(([, reason]) => reason))];
		if (reasons.length === 0) return undefined;
		// The whole command is shown: approving it runs all of it, not only the risky part.
		const detail = text.trim().replace(/\s*\n\s*/g, " ⏎ ");
		return { reason: reasons.join(" and "), detail, tooLong: detail.length > MAX_SHOWN };
	}
	if (toolName === "write" || toolName === "edit") {
		const path = (input as { path?: string }).path;
		if (outsideProject(cwd, path)) return { reason: `${toolName} a file outside the project`, detail: path ?? "" };
	}
	return undefined;
}
