"""Vocabulary: project names, user lists in a temporary config dir, learning from corrections."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import voice_duo.vocabulary as vocab
from voice_duo.vocabulary import Vocabulary, learned_from_correction


@pytest.fixture()
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(vocab, "CONFIG_DIR", tmp_path / "config")
    repo = tmp_path / "repo"
    (repo / "src" / "voice_duo").mkdir(parents=True)
    (repo / "src" / "voice_duo" / "task_registry.py").write_text(
        "class TaskRegistry:\n    pass\n\ndef apply_event(x):\n    return x\n")
    (repo / "README.md").write_text("hello\n")
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x"],
                   cwd=repo, check=True)
    subprocess.run(["git", "branch", "kash/voice-mode"], cwd=repo, check=True)
    return repo


def test_build_collects_names(project: Path) -> None:
    terms = Vocabulary.build(project).terms
    for name in ["kash/voice-mode", "task_registry.py", "voice_duo", "TaskRegistry", "apply_event", "README.md"]:
        assert name in terms
    assert "main" not in terms and "src" not in terms  # too common to be useful


def test_user_words_come_first_and_persist(project: Path) -> None:
    v = Vocabulary.build(project)
    assert v.add(["Zorbulator", "TaskRegistry"]) == ["Zorbulator", "TaskRegistry"]
    assert v.terms[0] == "Zorbulator"
    rebuilt = Vocabulary.build(project)
    assert rebuilt.terms[:2] == ["Zorbulator", "TaskRegistry"]
    assert v.add(["zorbulator"]) == []  # already known (case-insensitive)


def test_learned_from_correction() -> None:
    assert learned_from_correction("open the sorbitalator module", "open the Zorbulator module") == ["Zorbulator"]
    assert learned_from_correction("fix the posture test", "fix the parser test") == ["parser"]
    assert learned_from_correction("run it", "run it") == []


def test_normalize_snaps_spoken_names(tmp_path: Path) -> None:
    v = Vocabulary(tmp_path, ["Zorbulator", "AverageTest", "test_calc.py", "kash/ui", "average", "README.md"])
    assert v.normalize("Tell me what average test checks.") == "Tell me what AverageTest checks."
    assert v.normalize("Open test calc dot py.") == "Open test_calc.py."
    assert v.normalize("rename it to zorbulator") == "rename it to Zorbulator"
    assert v.normalize("check the kash slash ui branch") == "check the kash/ui branch"
    assert v.normalize("Average the numbers") == "Average the numbers"  # plain lowercase names are left alone
    assert v.normalize("the readme dot md") == "the README.md"
