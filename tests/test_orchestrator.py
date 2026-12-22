"""Orchestrator tool logic with a fake talker and a fake worker (no network, no audio)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voice_duo.orchestrator import ApprovalMode, Orchestrator, WorkStart, match_option
from voice_duo.registry import TaskRegistry
from voice_duo.talker import Scheduling, ToolCall
from voice_duo.trace import TraceLog
from voice_duo.worker import AssistantText, Settled, ToolFinished, ToolStarted, UIRequest, WorkerEvent


@dataclass
class FakeTalker:
    responses: list[tuple[str, str, dict[str, Any], Scheduling | None, bool | None]] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    fail_tool_responses: bool = False

    async def send_tool_response(self, call_id, name, response, scheduling=None, will_continue=None) -> None:
        if self.fail_tool_responses:
            raise ConnectionError("not connected")
        self.responses.append((call_id, name, response, scheduling, will_continue))

    async def send_text(self, text: str) -> None:
        self.texts.append(text)


@dataclass
class FakeWorker:
    queue: asyncio.Queue[WorkerEvent] = field(default_factory=asyncio.Queue)
    prompts: list[str] = field(default_factory=list)
    steers: list[str] = field(default_factory=list)
    aborted: bool = False
    ui_responses: list[tuple[str, dict]] = field(default_factory=list)

    async def respond_ui(self, request_id: str, response: dict) -> None:
        self.ui_responses.append((request_id, response))

    async def prompt(self, text: str) -> str:
        self.prompts.append(text)
        return "started"

    async def steer(self, text: str) -> None:
        self.steers.append(text)

    async def abort(self) -> None:
        self.aborted = True
        await self.queue.put(Settled(aborted=True))

    async def events(self):
        while True:
            yield await self.queue.get()


def make(tmp_path: Path) -> tuple[Orchestrator, FakeTalker, FakeWorker]:
    talker, worker = FakeTalker(), FakeWorker()
    orch = Orchestrator(worker=worker, registry=TaskRegistry(), talker=talker,  # type: ignore[arg-type]
                        trace=TraceLog(tmp_path), notify=lambda _: None, work_start=WorkStart.CHATTY)
    return orch, talker, worker


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def test_task_lifecycle(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "fix the failing test"}))
        await settle()
        assert worker.prompts == ["fix the failing test"]
        assert talker.responses[0][2]["status"] == "started"
        assert talker.responses[0][3] is Scheduling.SILENT and talker.responses[0][4] is True  # no "On it" yet

        await worker.queue.put(ToolStarted("t1", "bash", "bash: python3 -m unittest"))
        await settle()
        orch.handle_tool_call(ToolCall("c2", "task_status", {}))
        await settle()
        status = talker.responses[-1][2]
        assert status["state"] == "running" and status["current_step"] == "bash: python3 -m unittest"

        orch.handle_tool_call(ToolCall("c3", "steer_task", {"instruction": "also handle empty input"}))
        await settle()
        assert worker.steers == ["also handle empty input"] and talker.responses[-1][2]["status"] == "queued"

        orch.handle_tool_call(ToolCall("c4", "start_task", {"request": "another thing"}))
        await settle()
        assert talker.responses[-1][2]["status"] == "busy"

        await worker.queue.put(ToolFinished("t1", "bash", False, 120, "OK"))
        await worker.queue.put(AssistantText("Fixed the average function; both tests pass now."))
        await worker.queue.put(Settled(aborted=False))
        await settle()
        call_id, name, final, scheduling, will_continue = talker.responses[-1]
        assert (call_id, name) == ("c1", "start_task")
        assert final["state"] == "done" and "both tests pass" in final["say"]
        assert scheduling is Scheduling.WHEN_IDLE and will_continue is False
        runner.cancel()

    asyncio.run(scenario())


def test_cancel_and_text_fallback(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "long refactor"}))
        await settle()
        orch.handle_tool_call(ToolCall("c2", "cancel_task", {}))
        await settle()
        await settle()
        assert worker.aborted
        by_call = {r[0]: r for r in talker.responses}
        assert by_call["c2"][2]["status"] == "cancelling"
        final = [r for r in talker.responses if r[0] == "c1" and r[4] is False][-1]
        assert final[2]["state"] == "cancelled" and final[3] is Scheduling.SILENT

        # A finished task whose start_task call was cancelled after a barge-in: result goes out as text.
        orch.handle_tool_call(ToolCall("c3", "start_task", {"request": "run tests"}))
        await settle()
        orch.calls_cancelled(("c3",))
        await worker.queue.put(AssistantText("All tests pass."))
        await worker.queue.put(Settled(aborted=False))
        await settle()
        assert talker.texts and "All tests pass." in talker.texts[-1]
        runner.cancel()

    asyncio.run(scenario())


def test_parallel_tool_steps() -> None:
    """The worker may run tools in parallel; steps are matched by call id."""
    registry = TaskRegistry()
    task = registry.create("fix it")
    registry.apply(ToolStarted("a", "edit", "edit: calc.py"))
    registry.apply(ToolStarted("b", "bash", "bash: python3 -m unittest"))
    registry.apply(ToolFinished("a", "edit", False, 5, ""))
    assert task.current_step() is not None and task.current_step().summary == "bash: python3 -m unittest"
    registry.apply(ToolFinished("b", "bash", True, 90, "FAILED"))
    snap = registry.snapshot(task)
    assert snap["steps_done"] == 2 and snap["failed_steps"] == 1 and snap["current_step"] is None


def test_hard_approval_needs_key(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        orch.approval_mode = ApprovalMode.KEY
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "push the fix"}))
        await settle()
        await worker.queue.put(UIRequest("q1", "confirm", {"title": "Approve: push to a remote?",
                                                          "message": "git push origin main"}))
        await settle()
        asked = talker.responses[-1]
        assert asked[2]["status"] == "question_for_user" and asked[3] is Scheduling.INTERRUPT
        assert orch.registry.active is not None and orch.registry.active.state.value == "awaiting_approval"

        orch.note_user_speech("yes, do it")
        refused = await orch.answer_request("q1", "yes, do it", by_voice=True)
        assert refused["status"] == "needs_key_press" and worker.ui_responses == []
        allowed = await orch.answer_request("q1", "yes", by_voice=False)  # Enter
        assert allowed["status"] == "answered" and worker.ui_responses == [("q1", {"confirmed": True})]
        assert orch.registry.active.state.value == "running"
        runner.cancel()

    asyncio.run(scenario())


def test_voice_approval_and_deny(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "clean up"}))
        await settle()
        for qid in ("q1", "q2"):
            await worker.queue.put(UIRequest(qid, "confirm", {"title": "Approve: delete files?", "message": "rm x"}))
        await settle()
        orch.approval_mode = ApprovalMode.KEY
        orch.note_user_speech("no")
        assert (await orch.answer_request("q1", "no", by_voice=True))["status"] == "answered"  # voice can deny
        orch.approval_mode = ApprovalMode.VOICE
        orch._user_speech.clear()
        orch.note_user_speech("yes please")
        assert (await orch.answer_request("q2", "yes please", by_voice=True))["status"] == "answered"
        assert worker.ui_responses == [("q1", {"confirmed": False}), ("q2", {"confirmed": True})]
        runner.cancel()

    asyncio.run(scenario())


def test_choice_by_voice_and_auto_mode(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "set up a database"}))
        await settle()
        await worker.queue.put(UIRequest("s1", "select", {"title": "Which database?",
                                                         "options": ["Postgres", "SQLite", "MySQL"]}))
        await settle()
        assert talker.responses[-1][2]["options"] == ["1. Postgres", "2. SQLite", "3. MySQL"]
        orch.note_user_speech("hmm, maybe redis")
        assert (await orch.answer_request("s1", "hmm, maybe redis", by_voice=True))["status"] == "unclear"
        orch._user_speech.clear()
        orch.note_user_speech("the second one")
        assert (await orch.answer_request("s1", "the second one", by_voice=True))["status"] == "answered"
        assert worker.ui_responses[-1] == ("s1", {"value": "SQLite"})

        orch.approval_mode = ApprovalMode.AUTO
        await worker.queue.put(UIRequest("q9", "confirm", {"title": "Approve: push to a remote?", "message": "git push"}))
        await settle()
        assert worker.ui_responses[-1] == ("q9", {"confirmed": True}) and not orch.pending
        runner.cancel()

    asyncio.run(scenario())


def test_match_option() -> None:
    options = ["Postgres", "SQLite", "MySQL"]
    assert match_option("2", options) == "SQLite"
    assert match_option("the second one", options) == "SQLite"
    assert match_option("last", options) == "MySQL"
    assert match_option("I think postgres", options) == "Postgres"
    assert match_option("one or two", options) is None


def test_talker_cannot_answer_for_the_user(tmp_path: Path) -> None:
    """The bug from the live session: the talker said "yes" one second after the question; the user was silent."""
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        runner = asyncio.create_task(orch.run())
        orch.note_user_speech("fix the failing test, but ask me before you commit")  # before the question
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "fix it, ask before committing"}))
        await settle()
        await worker.queue.put(UIRequest("y1", "confirm", {"title": "Commit the fix?"}))  # ask_user yes/no
        await settle()
        result = await orch.answer_request("y1", "yes", by_voice=True)
        assert result["status"] == "waiting_for_user" and worker.ui_responses == []

        orch.note_user_speech("no, not yet")  # the talker claims yes, the user said no
        result = await orch.answer_request("y1", "yes", by_voice=True)
        assert result["status"] == "answered" and worker.ui_responses == [("y1", {"confirmed": False})]
        runner.cancel()

    asyncio.run(scenario())


def test_confirming_mode_needs_a_go_ahead(tmp_path: Path) -> None:
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        orch.work_start = WorkStart.CONFIRMING
        orch.note_user_speech("I was thinking we could maybe fix the parser at some point")
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "fix the parser"}))
        await settle()
        assert talker.responses[-1][2]["status"] == "needs_confirmation" and worker.prompts == []
        # The model retries before the user spoke: no second question, no loop.
        orch.handle_tool_call(ToolCall("c1b", "start_task", {"request": "fix the parser"}))
        await settle()
        assert talker.responses[-1][2]["status"] == "waiting_for_user" and worker.prompts == []
        # The user says yes, then a late caption of their previous sentence arrives: still a go-ahead.
        orch.note_user_speech("Yeah.")
        orch.note_user_speech("we could maybe fix the parser at some point")
        orch.handle_tool_call(ToolCall("c2", "start_task", {"request": "fix the parser"}))
        await settle()
        assert talker.responses[-1][2]["status"] == "started" and worker.prompts == ["fix the parser"]
        orch.work_start = WorkStart.DICTATION
        orch.handle_tool_call(ToolCall("c3", "start_task", {"request": "anything"}))
        await settle()
        assert talker.responses[-1][2]["status"] == "not_started"

    asyncio.run(scenario())


def test_user_words_resolve_a_pending_question(tmp_path: Path) -> None:
    """Seen in a scenario: the talker dropped the user's 'No, don't commit yet' and claimed it was committed."""
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        talker.add_context = lambda text: asyncio.sleep(0)  # type: ignore[attr-defined]
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "fix it, ask before committing"}))
        await settle()
        await worker.queue.put(UIRequest("y1", "confirm", {"title": "Commit the fix?"}))
        await settle()
        result = await orch.answer_request("y1", "yes", by_voice=True)  # the talker answers for the silent user
        assert result["status"] == "waiting_for_user" and "NOT been done" in result["note"]
        orch.note_user_speech("No, don't commit yet.")  # the user answers; the talker never calls answer_request
        await settle()
        assert worker.ui_responses == [("y1", {"confirmed": False})] and not orch.pending

        await worker.queue.put(UIRequest("s1", "select", {"title": "Which one?", "options": ["Postgres", "SQLite"]}))
        await settle()
        orch.note_user_speech("let's go with SQLite")
        await settle()
        assert worker.ui_responses[-1] == ("s1", {"value": "SQLite"})
        runner.cancel()

    asyncio.run(scenario())


def test_back_to_back_reports_are_not_spoken_over_each_other(tmp_path: Path) -> None:
    """Seen live: Pi's test report was being spoken when its job report arrived; the second cut the first off."""
    from voice_duo.worker import RunStarted

    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        speaking = {"now": False}
        orch.is_idle = lambda: not speaking["now"]
        runner = asyncio.create_task(orch.run())
        for text in ["The test agent finished: 22 pass, 3 fail.", "The 29-second job finished cleanly."]:
            await worker.queue.put(RunStarted())  # Pi reports on its own
            await worker.queue.put(AssistantText(text))
            await worker.queue.put(Settled(False))
            await settle()
            if text.startswith("The test"):
                assert len(talker.texts) == 1  # spoken right away (quiet)
                speaking["now"] = True  # ...and the talker is now saying it
                import time
                orch.last_agent_audio = time.monotonic()
        assert len(talker.texts) == 1  # the second waits while the first is spoken
        speaking["now"] = False
        await asyncio.sleep(0.7)  # the tick sees the quiet moment
        assert len(talker.texts) == 2 and "29-second" in talker.texts[1]
        runner.cancel()

    asyncio.run(scenario())


def test_job_notice_skipped_when_worker_reports_it(tmp_path: Path) -> None:
    """Seen live: Pi said the job finished, then voice-duo's own job watcher said it again."""
    import time

    from voice_duo.orchestrator import Utterance

    async def scenario() -> None:
        orch, talker, _ = make(tmp_path)
        ended = time.monotonic() - 1
        orch._say_queue.append(Utterance("Background job 'sleep-29s' finished", ready_at=0, job_ended_at=ended))
        orch._last_unprompted_at = time.monotonic()  # Pi woke up and reported after the job ended
        await orch._flush_say_queue()
        assert talker.texts == [] and orch._say_queue == []

    asyncio.run(scenario())


def test_question_while_speaking_cuts_at_a_sentence_end(tmp_path: Path) -> None:
    """An urgent update (a question from the worker) stops voice-duo's reply at a sentence end, with what was heard."""
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        cuts: list[str] = []

        async def cut() -> tuple[str, str]:
            cuts.append("cut")
            return "The benchmark took a minute.", "It scans every book on every query."

        orch.is_idle = lambda: False
        orch.agent_speaking = lambda: True
        orch.cut_speech = cut
        runner = asyncio.create_task(orch.run())
        orch.handle_tool_call(ToolCall("c1", "start_task", {"request": "speed up search"}))
        await settle()
        await worker.queue.put(UIRequest("q1", "confirm", {"title": "Approve: commit changes?"}))
        await settle()
        assert cuts == ["cut"]
        question = [r for r in talker.responses if r[2].get("status") == "question_for_user"][-1]
        assert "did NOT hear" in question[2]["you_were_cut_off"]
        runner.cancel()

    asyncio.run(scenario())


def test_minor_update_waits_while_speaking(tmp_path: Path) -> None:
    import time

    from voice_duo.orchestrator import Utterance

    async def scenario() -> None:
        orch, talker, _ = make(tmp_path)
        cuts: list[str] = []

        async def cut() -> tuple[str, str]:
            cuts.append("cut")
            return "", ""

        orch.is_idle = lambda: False
        orch.agent_speaking = lambda: True
        orch.cut_speech = cut
        orch._say_queue.append(Utterance("Background job 'bench' finished", kind="notice", topic="bench"))
        await orch._flush_say_queue()
        assert cuts == [] and talker.texts == []  # waits for the reply to finish
        orch._speaking_about = ("status", "7")  # voice-duo is saying "still running" about task 7...
        orch._say_queue.append(Utterance("Task 7 finished: 61 s.", kind="result", topic="7"))  # ...which is outdated
        await orch._flush_say_queue()
        assert cuts == ["cut"] and len(talker.texts) == 1 and "Oh, actually" in talker.texts[0]
        _ = time

    asyncio.run(scenario())


def test_question_reaches_the_worker_even_if_small_talk_follows(tmp_path: Path) -> None:
    """Seen live: "So what are we doing today?" then "Hello." -- the question never reached Pi."""
    async def scenario() -> None:
        orch, talker, worker = make(tmp_path)
        orch.work_start = WorkStart.AUTO
        orch.forward_grace_seconds = 0.05
        orch.note_user_speech("So what are we doing today?")
        await asyncio.sleep(0.01)
        orch.note_user_speech("Hello.")
        await asyncio.sleep(0.2)
        assert worker.prompts == ["So what are we doing today?"]

    asyncio.run(scenario())
