"""A failed build of the audio helper must tell the user what to install, not show a traceback."""

import subprocess
from pathlib import Path

import pytest

from voice_duo import audio


@pytest.mark.parametrize("problem", [FileNotFoundError("swiftc"), subprocess.CalledProcessError(1, "swiftc")])
def test_a_failed_build_names_the_missing_tools(tmp_path: Path, monkeypatch, problem: Exception) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise problem

    monkeypatch.setattr(audio, "HELPER_BINARY", tmp_path / "build" / "helper")
    monkeypatch.setattr(audio.subprocess, "run", fail)
    with pytest.raises(audio.HelperBuildFailed, match="xcode-select --install"):
        audio.ensure_helper()
