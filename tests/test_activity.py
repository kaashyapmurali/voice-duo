"""Activity: running steps, background jobs from job files, estimates, proactive updates."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from tests.test_orchestrator import make, settle
from voice_duo.activity import Activity, signature
from voice_duo.talker import Scheduling, ToolCall
from voice_duo.worker import ToolFinished, ToolStarted


def write_job(directory: Path, job_id: str, name: str, command: str, state: str, started_s_ago: float,
              took_s: float | None = None, session: str = "s1") -> None:
    now = time.time() * 1000
    data = {"id": job_id, "name": name, "command": command, "sessionId": session, "state": state,
            "startedAt": now - started_s_ago * 1000}
    if took_s is not None:
        data["endedAt"] = data["startedAt"] + took_s * 1000
        data["exit"] = 0 if state == "succeeded" else 1
    (directory / f"{job_id}.json").write_text(json.dumps(data))
    (directory / f"{job_id}.log").write_text("collecting\nran 120 tests\n")


def test_jobs_and_estimates(tmp_path: Path) -> None:
    for i, took in enumerate([60, 70, 80]):
        write_job(tmp_path, f"old{i}", "test suite", "uv run pytest -q", "succeeded", 3600, took, session="older")
    write_job(tmp_path, "now", "test suite", "uv run pytest -q", "running", 30)
    write_job(tmp_path, "other", "elsewhere", "make all", "running", 5, session="someone-else")
    activity = Activity(session_id="s1", jobs_dir=tmp_path)
    jobs = activity.snapshot()["background_jobs"]
    assert [j["name"] for j in jobs] == ["test suite"]  # only this Pi session's running jobs
    assert jobs[0]["typical_seconds"] == 70 and 35 <= jobs[0]["remaining_seconds"] <= 45
    assert "ran 120 tests" in jobs[0]["last_output"]


def test_tool_steps_and_unknown_estimate(tmp_path: Path) -> None:
    activity = Activity(jobs_dir=tmp_path)
    activity.tool_started("a", "bash: cd /x && python3 -m unittest")
    step = activity.snapshot()["running_steps"][0]
    assert step["estimate"].startswith("unknown")  # no history: never guess
    activity.tool_finished("a", False)
    activity.tool_started("b", "bash: python3 -m unittest -q")
    assert "typical_seconds" in activity.snapshot()["running_steps"][0]
    assert signature("bash: cd /tmp/x && python3 -m unittest") == signature("python3 -m unittest -v")


def test_finished_job_transitions(tmp_path: Path) -> None:
    write_job(tmp_path, "j", "build", "make", "running", 10)
    activity = Activity(session_id="s1", jobs_dir=tmp_path)
    assert activity.finished_jobs_since_last_check() == []
    write_job(tmp_path, "j", "build", "make", "succeeded", 40, 35)
    assert [j.name for j in activity.finished_jobs_since_last_check()] == ["build"]
    assert activity.finished_jobs_since_last_check() == []


def test_long_wait_update_and_whats_running(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        orch.activity = Activity(jobs_dir=tmp_path / "none")
        orch.long_wait_seconds = 0.5
        orch.ack_after_seconds = 0.2
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "run the full test suite"}))
        await settle()
        await worker.queue.put(ToolStarted("t1", "bash", "bash: uv run pytest"))
        await asyncio.sleep(3.3)  # past ack_after_seconds and long_wait_seconds; the ticker runs every second
        assert [r[2]["status"] for r in talker.responses if r[2].get("status") == "working"] == ["working"]
        updates = [r for r in talker.responses if r[2].get("status") == "still_running"]
        assert len(updates) == 1 and updates[0][3] is Scheduling.WHEN_IDLE  # quiet mode: only once
        assert updates[0][2]["activity"]["running_steps"][0]["step"] == "bash: uv run pytest"

        orch.handle_tool_call(ToolCall("c2", "whats_running", {}))
        await settle()
        snapshot = talker.responses[-1][2]
        assert snapshot["worker_busy"] is False and snapshot["task"]["state"] == "running"
        await worker.queue.put(ToolFinished("t1", "bash", False, 100, "ok"))
        runner.cancel()

    asyncio.run(scenario())


def test_estimate_from_sleep_command(tmp_path: Path) -> None:
    activity = Activity(jobs_dir=tmp_path)
    activity.tool_started("s", "bash: sleep 40 && echo done")
    step = activity.snapshot()["running_steps"][0]
    assert step["typical_seconds"] == 40 and step["basis"].startswith("the command")
