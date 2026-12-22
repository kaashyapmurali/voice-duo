"""Command line entry point: ``uv run voice-duo``."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from dataclasses import replace
from pathlib import Path

from voice_duo.audio import AudioBridge
from voice_duo.captions import CaptionStream
from voice_duo.orchestrator import ApprovalMode, Orchestrator, WorkStart
from voice_duo.registry import TaskRegistry
from voice_duo.config import Settings, user_settings
from voice_duo.keys import get_key
from voice_duo.talker import GeminiLiveTalker
from voice_duo.trace import TraceLog
from voice_duo.vocabulary import Vocabulary
from voice_duo.tui import run_tui
from voice_duo.voice_loop import HELP, VoiceLoop
from voice_duo.worker import PiWorker


def saved_approvals() -> str:
    """The user's saved choice. "auto" is only ever chosen for one session, so it is not accepted from the file."""
    saved = user_settings().get("approvals")
    return saved if saved in ("voice", "key") else Settings.approvals


def parse_args(argv: list[str] | None) -> tuple[Settings, bool, Path, str | None, bool]:
    parser = argparse.ArgumentParser(prog="voice-duo", description="Talk to a coding agent in your terminal.")
    parser.add_argument("--model", default=Settings.model)
    parser.add_argument("--key", type=int, default=None, help="which stored Gemini key to start with (default: the first)")
    parser.add_argument("--allow-paid", action="append", default=[], nargs="?", const="any",
                        help="agree to use a key marked as paid")
    parser.add_argument("--key-id", default=None, help=argparse.SUPPRESS)  # set by the Pi extension
    parser.add_argument("--max-minutes", type=float, default=Settings.max_session_seconds / 60,
                        help="pause listening after this many minutes connected")
    parser.add_argument("--idle-seconds", type=float, default=Settings.idle_disconnect_seconds,
                        help="pause listening after this many seconds of silence")
    parser.add_argument("--no-autostart", action="store_true", help="start paused; press Enter to listen")
    parser.add_argument("--no-transcription", action="store_true",
                        help="start with live transcription (captions) off; toggle with /transcription on|off")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="project folder the worker works in")
    parser.add_argument("--worker-model", default=None, help="model for the Pi worker (default: Pi's configured model)")
    parser.add_argument("--approvals", choices=["voice", "key", "auto"], default=None,
                        help="voice: allow risky actions by voice or Enter · key: Enter only (default) · auto: never ask")
    parser.add_argument("--work-start", choices=["auto", "confirming", "chatty", "dictation"],
                        default=Settings.work_start,
                        help="auto: Pi decides (default) · confirming: always ask first · chatty · dictation")
    parser.add_argument("--end-silence-ms", type=int, default=Settings.end_silence_ms,
                        help="silence (ms) before your turn counts as finished; longer = fewer cut-offs, slower replies")
    parser.add_argument("--language", default=Settings.language,
                        help="transcription language, e.g. en-US (default) or de-DE; 'auto' to detect per utterance")
    parser.add_argument("--talk", choices=["tap", "open"], default=None,
                        help="open: hands-free (default) · tap: tap the talk button (alt+v) to start and to send")
    parser.add_argument("--record-now", action="store_true", help=argparse.SUPPRESS)  # set by the Pi extension
    parser.add_argument("--voice", default=None,
                        help="Gemini Live voice, e.g. Kore or Puck (default: ~/.config/voice-duo/settings.json, else Sulafat)")
    parser.add_argument("--pi-session", default=None, help=argparse.SUPPRESS)  # set by the Pi extension
    parser.add_argument("--plain", action="store_true", help="line-based output instead of the full-screen interface")
    parser.add_argument("--no-echo-cancel", action="store_true", help="disable macOS voice processing")
    args = parser.parse_args(argv)
    settings = Settings(
        model=args.model,
        key_slot=args.key,
        key_id=args.key_id,
        allow_paid=frozenset(args.allow_paid),
        voice_processing=not args.no_echo_cancel,
        max_session_seconds=args.max_minutes * 60,
        idle_disconnect_seconds=args.idle_seconds,
        live_transcription=not args.no_transcription,
        approvals=args.approvals or saved_approvals(),
        work_start=args.work_start,
        pi_session=args.pi_session,
        end_silence_ms=args.end_silence_ms,
        language=None if args.language == "auto" else args.language,
        voice=args.voice or user_settings().get("voice") or Settings.voice,
        turn_mode=args.talk or user_settings().get("turn_mode") or Settings.turn_mode,
        record_now=args.record_now,
        speaker_voice=user_settings().get("speaker_voice", Settings.speaker_voice),
    )
    return settings, not args.no_autostart, args.workdir.resolve(), args.worker_model, args.plain


async def run(settings: Settings, autostart: bool, workdir: Path, worker_model: str | None, plain: bool) -> int:
    key = get_key(settings.key_slot, settings.key_id)
    if key.paid and not settings.allow_paid & {"any", key.id}:
        print(f"key {key.slot} is marked as paid; add --allow-paid to use it, or --key <n> for another one")
        return 1
    settings = replace(settings, key_slot=key.slot)
    tier, api_key = f"key {key.slot}", key.value
    vocabulary = Vocabulary.build(workdir)
    talker = GeminiLiveTalker(api_key=api_key, model=settings.model, vocabulary=list(vocabulary.terms),
                              end_silence_ms=settings.end_silence_ms, language=settings.language,
                              work_start=settings.work_start, voice=settings.voice,
                              turn_mode=settings.turn_mode)
    captions = CaptionStream(api_key=api_key, enabled=settings.live_transcription, vocabulary=list(vocabulary.terms),
                             language=settings.language)
    bridge = AudioBridge(voice_processing=settings.voice_processing)
    trace = TraceLog(save=user_settings().get("logs") is True)
    worker = PiWorker(cwd=workdir, model=worker_model)
    orchestrator = Orchestrator(worker=worker, registry=TaskRegistry(), talker=talker, trace=trace,
                                approval_mode=ApprovalMode(settings.approvals),
                                work_start=WorkStart(settings.work_start))
    orchestrator.normalize = vocabulary.normalize
    loop = VoiceLoop(settings=settings, talker=talker, bridge=bridge, trace=trace, captions=captions,
                     orchestrator=orchestrator, project=workdir.name, vocabulary=vocabulary)

    await bridge.start()
    await worker.start()
    trace.write("start", model=settings.model, tier=tier, helper=bridge.info, workdir=str(workdir))
    reason = "error"
    try:
        if plain:
            running = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                running.add_signal_handler(sig, loop.stop, "interrupted by user")
            print(f"voice-duo · {workdir.name} · {settings.model} · {tier} · pauses after "
                  f"{settings.idle_disconnect_seconds:.0f}s of silence or {settings.max_session_seconds / 60:.0f} min "
                  f"connected · live transcription {'on' if settings.live_transcription else 'off'}")
            print(f"  {HELP}\n")
            if autostart:
                await loop.start_listening()
            else:
                print("  · not listening · press Enter to start")
            reason = await loop.run()
        else:
            reason = await run_tui(loop, autostart)
    finally:
        summary = loop.summary()  # before closing, so the time still connected is counted
        await talker.close()
        await captions.close()
        await worker.close()
        await bridge.close()
        trace.write("stop", reason=reason, **summary)
        trace.close()
        print(f"\n\nstopped: {reason}")
        print(json.dumps(summary, indent=2))
        if trace.path:
            print(f"log: {trace.path}")
    return 0


def keys_command(argv: list[str]) -> int:
    """`voice-duo keys list | set <n> [--free] | remove <n>`. `set` prompts for the key hidden, or reads it from stdin."""
    from getpass import getpass

    from voice_duo import keys

    parser = argparse.ArgumentParser(prog="voice-duo keys", description="Gemini keys, kept in the macOS keychain.")
    parser.add_argument("action", nargs="?", choices=["list", "set", "remove"], default="list")
    parser.add_argument("slot", nargs="?", type=int, help="key number: 1 is used first; the next number adds a key")
    cost = parser.add_mutually_exclusive_group()
    cost.add_argument("--free", action="store_true", help="a free key: switch to it automatically")
    cost.add_argument("--paid", action="store_true", help="costs money: ask before switching to it (the default)")
    args = parser.parse_args(argv)
    if args.action != "list" and args.slot is None:
        parser.error(f"{args.action} needs a key number")
    problem: str | None = None
    try:
        if args.action == "set":
            value = getpass(f"Gemini API key {args.slot} (hidden): ") if sys.stdin.isatty() else sys.stdin.readline()
            problem = keys.check(value) if value.strip() else "no key given"
            if problem is None:
                keys.store(args.slot, value, paid=not args.free)
        elif args.action == "remove":
            keys.remove(args.slot)
    except (ValueError, RuntimeError) as error:
        problem = str(error)
    print(json.dumps({"ok": problem is None, "problem": problem,
                      "keys": [{"slot": slot, "paid": paid} for slot, paid in keys.stored()],
                      "next": keys.next_slot(), "environment": keys.from_environment_only()}))
    return 0 if problem is None else 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["keys"]:
        return keys_command(args[1:])
    if args[:1] == ["sidecar"]:
        from voice_duo.sidecar import run_sidecar

        settings, autostart, workdir, _, _ = parse_args(args[1:])
        return asyncio.run(run_sidecar(settings, workdir, autostart))
    settings, autostart, workdir, worker_model, plain = parse_args(argv)
    return asyncio.run(run(settings, autostart, workdir, worker_model, plain))


if __name__ == "__main__":
    sys.exit(main())
