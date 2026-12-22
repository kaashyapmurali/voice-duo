"""Custom vocabulary: names and code words the speech models should recognize.

Sources, most important first:
1. the user's own words (all projects, then this project), including words learned from corrections,
2. git branch names,
3. file and folder names in the project,
4. function and class names found in the code.

The list is passed to both transcribers (`custom_vocabulary`): it turned "sorbitalator" into "Zorbulator" and
"cache slash ui" into "kash/ui" in a test. User word lists live in ~/.config/voice-duo/, never in the project.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "voice-duo"
MAX_TERMS = 500  # gemini-transcribe-live-1 accepts up to 1,000 terms
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "build", "dist", "target", ".next", "runs",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode"}
CODE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".kt", ".swift", ".rb", ".c", ".h",
                 ".cpp", ".hpp", ".cs"}
SYMBOL = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|func|fn|struct|interface|type|enum|trait|impl)\s+"
    r"([A-Za-z_][A-Za-z0-9_]{2,})", re.MULTILINE)
COMMON = set("""the and for with this that from into your you are was were have has had not but all any can will
would should could about what when where which while there their them then than test tests main init self none true
false print return import class def function const let var type data value values item items list dict string
index file files path name names new old get set run start stop open close read write make build util utils
config setup helper helpers base core common lib src app""".split())


def _project_key(workdir: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(workdir.resolve()).strip("/"))[-120:]


def user_word_files(workdir: Path) -> tuple[Path, Path]:
    """(all projects, this project)."""
    return CONFIG_DIR / "words.txt", CONFIG_DIR / "projects" / f"{_project_key(workdir)}.txt"


def _read_words(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def _interesting(term: str) -> bool:
    """Worth biasing towards: names with capitals inside, digits, underscores, dots, or uncommon words."""
    if len(term) < 3 or term.lower() in COMMON:
        return False
    return bool(re.search(r"[A-Z].*[A-Z]|[a-z][A-Z]|[_./\-\d]", term)) or len(term) >= 5


def _git(workdir: Path, *args: str) -> list[str]:
    try:
        out = subprocess.run(["git", *args], cwd=workdir, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return out.stdout.splitlines() if out.returncode == 0 else []


def _project_files(workdir: Path, limit: int = 3000) -> list[Path]:
    tracked = _git(workdir, "ls-files")
    if tracked:
        return [workdir / f for f in tracked[:limit]]
    found: list[Path] = []
    for path in workdir.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(workdir).parts):
            continue
        if path.is_file():
            found.append(path)
            if len(found) >= limit:
                break
    return found


def _symbols(files: Iterable[Path], max_files: int = 400, max_bytes: int = 200_000) -> list[str]:
    names: list[str] = []
    for path in [f for f in files if f.suffix in CODE_SUFFIXES][:max_files]:
        try:
            if path.stat().st_size > max_bytes:
                continue
            names.extend(SYMBOL.findall(path.read_text(errors="ignore")))
        except OSError:
            continue
    return names


def _parts(term: str) -> list[tuple[str, str]]:
    """Split a name into (kind, text) parts: words from camelCase/snake/kebab and the separators '.' and '/'."""
    parts: list[tuple[str, str]] = []
    for token in re.findall(r"[./]|[A-Za-z0-9]+", term):
        if token in "./":
            parts.append(("sep", token))
            continue
        for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", token) or [token]:
            parts.append(("word", word))
    return parts


def spoken_pattern(term: str) -> re.Pattern[str] | None:
    """A regex for how a name sounds when transcribed, or None if snapping it would be too risky.

    Multi-part names match their words with optional spaces, underscores or dashes between them ("average test",
    "average_test"); '.' may be spoken as "dot" and '/' as "slash". Single words match case-insensitively only if
    they are distinctive (not common words, at least five letters).
    """
    parts = _parts(term)
    words = [text for kind, text in parts if kind == "word"]
    if not words:
        return None
    if len(words) == 1 and (len(words[0]) < 5 or words[0].lower() in COMMON or term == term.lower()):
        return None  # short, common, or nothing to fix beyond case
    if len(words) > 1 and all(w.lower() in COMMON for w in words) and "." not in term and "/" not in term:
        return None
    pieces: list[str] = []
    for i, (kind, text) in enumerate(parts):
        if kind == "sep":
            spoken = "dot" if text == "." else "slash"
            pieces.append(rf"\s*(?:{re.escape(text)}|\b{spoken}\b)\s*")
        else:
            if i > 0 and parts[i - 1][0] == "word":
                pieces.append(r"[\s_\-]*")
            pieces.append(re.escape(text))
    return re.compile(r"(?<![\w./])" + "".join(pieces) + r"(?![\w/])", re.IGNORECASE)


@dataclass
class Vocabulary:
    workdir: Path
    terms: list[str] = field(default_factory=list)
    _patterns: list[tuple[re.Pattern[str], str]] | None = field(default=None, repr=False)

    @classmethod
    def build(cls, workdir: Path, max_terms: int = MAX_TERMS) -> Vocabulary:
        workdir = workdir.resolve()
        everywhere, project = user_word_files(workdir)
        user = _read_words(everywhere) + _read_words(project)
        branches = [b.strip() for b in _git(workdir, "branch", "--format=%(refname:short)")]
        files = _project_files(workdir)
        file_terms: list[str] = []
        for path in files:
            rel = path.relative_to(workdir)
            file_terms.append(rel.name)
            file_terms.extend(part for part in rel.parts[:-1])
        candidates = [*user, *branches, *file_terms, *_symbols(files)]
        terms: list[str] = []
        seen: set[str] = set()
        for index, term in enumerate(candidates):
            key = term.lower()
            is_user = index < len(user)
            if key in seen or not (is_user or _interesting(term)):
                continue
            seen.add(key)
            terms.append(term)
            if len(terms) >= max_terms:
                break
        return cls(workdir=workdir, terms=terms)

    def normalize(self, text: str) -> str:
        """Snap spoken forms of project names to their spelling: "average test" -> "AverageTest",
        "test calc dot py" -> "test_calc.py", "zorbulator" -> "Zorbulator"."""
        if not text or not self.terms:
            return text
        if self._patterns is None:
            self._patterns = [(p, t) for t in self.terms if (p := spoken_pattern(t)) is not None]
        for pattern, term in self._patterns:
            text = pattern.sub(term, text)
        return text

    def top(self, n: int = 60) -> list[str]:
        return self.terms[:n]

    def add(self, words: Iterable[str]) -> list[str]:
        """Add words to this project's user list (and to the live list); returns the newly added ones."""
        _, project = user_word_files(self.workdir)
        existing = {w.lower() for w in _read_words(project)}
        added = [w for w in dict.fromkeys(w.strip() for w in words) if w and w.lower() not in existing]
        if added:
            project.parent.mkdir(parents=True, exist_ok=True)
            with project.open("a") as handle:
                handle.writelines(f"{w}\n" for w in added)
            known = {t.lower() for t in self.terms}
            self.terms = [w for w in added if w.lower() not in known] + self.terms
            self._patterns = None
        return added


def learned_from_correction(heard: str, corrected: str) -> list[str]:
    """Words the user typed in a correction that the transcriber did not produce (likely names it got wrong)."""
    heard_words = {w.lower() for w in re.findall(r"[\w./\-]+", heard)}
    return [w for w in re.findall(r"[\w./\-]+", corrected)
            if w.lower() not in heard_words and len(w) >= 3 and w.lower() not in COMMON and not w.isdigit()]
