"""Full-screen terminal UI for voice-duo (Textual), styled after pi: a scrolling conversation, inline task rows, a live task
board, a live caption line, an input box and a status bar.

Keys: space (on an empty input) or ctrl+l starts/stops listening · ctrl+o mutes · ctrl+c quits. Typed text is sent to
voice-duo; slash commands work as in the plain mode (/help).
"""

from __future__ import annotations

import asyncio
import time
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.widgets import Input, Static

from voice_duo.registry import TaskRegistry, TaskState
from voice_duo.view import Status, task_line
from voice_duo.voice_loop import VoiceLoop

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
PLACEHOLDER = "talk, or type here · space: listen on/off · ↑: correct what you last said · /help"


class Message(Static):
    """One block in the conversation."""


class PromptInput(Input):
    """The input box. On an empty box: space starts/stops listening; up arrow edits the last thing you said."""

    class ToggleListening(events.Message):
        pass

    class EditLast(events.Message):
        pass

    async def _on_key(self, event: events.Key) -> None:
        if self.value == "" and event.key in {"space", "up"}:
            event.prevent_default()
            event.stop()
            self.post_message(self.ToggleListening() if event.key == "space" else self.EditLast())
            return
        await super()._on_key(event)


class VoiceDuoApp(App[str]):
    CSS = """
    Screen { layout: vertical; }
    #header { height: 1; padding: 0 1; background: $panel; }
    #conversation { height: 1fr; padding: 0 1; scrollbar-size-vertical: 1; }
    Message { margin: 0 0 1 0; }
    Message.user { background: $success 15%; padding: 0 1; }
    Message.agent { padding: 0 1; }
    Message.note { color: $text-muted; margin: 0; padding: 0 1; }
    Message.task { color: $text-muted; margin: 0; padding: 0 1; }
    #board { height: auto; max-height: 6; padding: 0 1; border-top: solid $panel; display: none; }
    #board.active { display: block; }
    #caption { height: auto; max-height: 5; padding: 0 1; color: $text-muted; text-style: italic;
               border-top: dashed $panel; display: none; }
    #caption.active { display: block; }
    #prompt { margin: 0 0; }
    #footer { height: 1; padding: 0 1; color: $text-muted; background: $panel; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+l", "toggle_listening", "listen on/off", priority=True),
        Binding("ctrl+o", "toggle_mute", "mute", priority=True),
        Binding("ctrl+c", "quit_app", "quit", priority=True),
    ]

    def __init__(self, voice: VoiceLoop, autostart: bool = True) -> None:
        super().__init__()
        self.voice = voice
        self.voice.view = self
        self.autostart = autostart
        self._status = voice.current_status()
        self._agent_block: Message | None = None
        self._agent_text = ""
        self._task_registry: TaskRegistry | None = None
        self._runner: asyncio.Task[str] | None = None
        self._spin = 0
        self._correcting = False

    # --- layout ---------------------------------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static(id="header")
        yield VerticalScroll(id="conversation")
        yield Static(id="board")
        yield Static(id="caption")
        yield PromptInput(placeholder=PLACEHOLDER, id="prompt")
        yield Static(id="footer")

    async def on_mount(self) -> None:
        self.query_one("#prompt", Input).focus()
        self._render_header()
        self._render_footer()
        self.set_interval(0.25, self._tick)
        self._runner = asyncio.create_task(self.voice.run(read_stdin=False))
        self._runner.add_done_callback(lambda task: self.exit(task.result() if not task.cancelled() else "quit"))
        if self.autostart:
            await self.voice.start_listening()
        else:
            self.note("not listening · press space or ctrl+l to start")

    # --- View protocol -----------------------------------------------------------------------------------------

    def _append(self, widget: Static) -> None:
        conversation = self.query_one("#conversation", VerticalScroll)
        at_bottom = conversation.scroll_y >= conversation.max_scroll_y - 2
        conversation.mount(widget)
        if at_bottom:
            conversation.scroll_end(animate=False)

    def agent_text(self, text: str) -> None:
        if self._agent_block is None:
            self._agent_text = text.lstrip()
            self._agent_block = Message(Text(self._agent_text), classes="agent")
            self._append(self._agent_block)
        else:
            self._agent_text += text
            self._agent_block.update(Text(self._agent_text))
            self.query_one("#conversation", VerticalScroll).scroll_end(animate=False)

    def user_live(self, text: str) -> None:
        """Everything the user has said in this turn so far, wrapped; the last four lines if it is long."""
        caption = self.query_one("#caption", Static)
        width = max(self.size.width - 4, 20)
        budget = width * 4 - 8
        shown = text if len(text) <= budget else "…" + text[-budget:]
        caption.update(Text(f"you: {shown}"))
        caption.add_class("active")

    def user_final(self, text: str) -> None:
        self._agent_block = None  # the next agent text starts a new block
        caption = self.query_one("#caption", Static)
        caption.remove_class("active")
        caption.update("")
        self._append(Message(Text(text), classes="user"))

    def note(self, text: str) -> None:
        self._agent_block = None
        css = "task" if text.lstrip().startswith(("▸", "·", "↳", "✓", "✕", "!")) else "note"
        self._append(Message(Text(text), classes=css))

    def status(self, status: Status) -> None:
        self._status = status
        self._render_header()
        self._render_footer()

    def tasks_changed(self, registry: TaskRegistry) -> None:
        self._task_registry = registry
        self._render_board()

    # --- rendering ---------------------------------------------------------------------------------------------

    def _render_header(self) -> None:
        s = self._status
        if s.muted:
            state = Text("● muted", style="yellow")
        elif s.speaking:
            state = Text("◉ speaking", style="cyan")
        elif s.listening:
            state = Text("● listening", style="green")
        else:
            state = Text("○ not listening", style="dim")
        left = Text.assemble(("voice-duo", "bold"), f" · {s.project} · {s.model} · {s.tier}", style="")
        width = max(self.size.width - 2, 20)
        gap = max(width - len(left.plain) - len(state.plain), 1)
        self.query_one("#header", Static).update(Text.assemble(left, " " * gap, state))

    def _render_footer(self) -> None:
        s = self._status
        captions = "captions on" if s.captions else "captions off"
        if self.voice.orchestrator is not None:
            captions += f" · approvals {self.voice.orchestrator.approval_mode.value}"
        cost = f"≈ ${s.paid_cost:.4f} if paid" + (" (free tier: $0)" if s.tier == "free tier" else "")
        self.query_one("#footer", Static).update(
            Text(f"space/ctrl+l listen · ctrl+o mute · ctrl+c quit · {captions} · {cost}"))

    def _render_board(self) -> None:
        board = self.query_one("#board", Static)
        registry = self._task_registry
        running = [t for t in registry.tasks.values() if not t.state.finished] if registry else []
        question = self.voice.orchestrator.oldest_pending if self.voice.orchestrator else None
        if not running and question is None:
            board.remove_class("active")
            return
        spinner = SPINNER[self._spin % len(SPINNER)]
        lines = Text()
        for task in running:
            icon = "⏸" if task.state is TaskState.AWAITING_APPROVAL else spinner
            minutes, seconds = divmod(int(task.elapsed()), 60)
            lines.append(f"{icon} ", style="cyan")
            lines.append(task_line(task, registry).replace(f" · {round(task.elapsed())}s", f" · {minutes}:{seconds:02d}"))
            lines.append("\n")
        if question is not None:
            if question.kind == "approval":
                hint = ("Enter to allow · say or type no" if self.voice.orchestrator.approval_mode.value != "voice"
                        else "say yes/no · Enter to allow")
                lines.append(f"⚠ approve: {question.title} — {question.detail}  [{hint}]", style="bold yellow")
            elif question.kind == "yesno":
                lines.append(f"? {question.title}  [say yes or no · Enter = yes · n = no]", style="bold yellow")
            else:
                options = "  ".join(f"{i}. {o}" for i, o in enumerate(question.options, 1))
                lines.append(f"? {question.title}  {options}  [say it, or type it]", style="bold yellow")
        board.update(lines)
        board.add_class("active")

    def _tick(self) -> None:
        self._spin += 1
        if self._task_registry is not None:
            self._render_board()
        status = self.voice.current_status()
        if status != self._status:
            self.status(status)

    # --- input -------------------------------------------------------------------------------------------------

    async def on_prompt_input_toggle_listening(self, _: PromptInput.ToggleListening) -> None:
        await self.voice.toggle_listening()

    def on_prompt_input_edit_last(self, _: PromptInput.EditLast) -> None:
        prompt = self.query_one("#prompt", PromptInput)
        if not self.voice.last_user_text:
            self.note("nothing to correct yet")
            return
        self._correcting = True
        prompt.value = self.voice.last_user_text
        prompt.cursor_position = len(prompt.value)
        prompt.placeholder = "edit, then Enter to send the correction · Esc to cancel"

    def _end_correction(self) -> None:
        self._correcting = False
        self.query_one("#prompt", PromptInput).placeholder = PLACEHOLDER

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        value = event.value
        event.input.value = ""
        if self._correcting:
            self._end_correction()
            await self.voice.correct_last(value.strip())
            return
        await self.voice.handle_input(value)

    def key_escape(self) -> None:
        if self._correcting:
            self.query_one("#prompt", PromptInput).value = ""
            self._end_correction()

    async def action_toggle_listening(self) -> None:
        await self.voice.toggle_listening()

    async def action_toggle_mute(self) -> None:
        await self.voice.handle_input("/unmute" if self.voice.muted else "/mute")

    def action_quit_app(self) -> None:
        self.voice.stop("quit")

    def on_resize(self, _: events.Resize) -> None:
        self._render_header()


async def run_tui(voice: VoiceLoop, autostart: bool) -> str:
    app = VoiceDuoApp(voice, autostart=autostart)
    started = time.monotonic()
    reason = await app.run_async()
    return reason or f"closed after {time.monotonic() - started:.0f}s"
