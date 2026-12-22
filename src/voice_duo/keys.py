"""Gemini API keys, any number of them, in order of preference, kept in the macOS login keychain.

The first key is used first. When a key reaches its limit or is rejected, voice mode moves on to the next free key by
itself. A key marked as paid is never used without asking (once per Pi session), and neither is a free key when a paid one stops, since
Google may train on what free keys send. The order and the paid marks are in settings.json ("keys");
the values are only in the keychain. Without stored keys, the GEMINI_API_KEY environment variable is used.
Keys are never logged, printed, or passed on a command line.
"""

from __future__ import annotations

import getpass
import os
import re
import subprocess
import uuid
from dataclasses import dataclass

from voice_duo.config import save_user_setting, user_settings

PREFIX = "voice-duo-gemini-key-"  # keychain entries made by voice-duo; settings.json can also name existing ones
ENVIRONMENT = "GEMINI_API_KEY"  # the id of the key from the environment variable
LIMIT = re.compile(r"quota|resource.?exhausted|rate.?limit|\b429\b|billing|spend", re.I)
INVALID = re.compile(r"api.?key.{0,40}(?:invalid|not valid|expired|not found)|invalid.{0,20}api.?key|permission.?denied"
                     r"|unauthenticated|\b40[13]\b", re.I)


class NoKey(RuntimeError):
    """No Gemini API key is stored in the requested slot."""


@dataclass(frozen=True)
class Key:
    slot: int
    value: str
    paid: bool = True
    id: str = ""  # its keychain entry: stays with this key when the numbering changes, and is never reused

    def __repr__(self) -> str:  # never show the value in a traceback or log
        return f"Key(slot={self.slot})"


@dataclass(frozen=True)
class Entry:
    name: str  # keychain entry
    paid: bool = True  # unless marked as free: whether a key costs money cannot be detected


def entries() -> list[Entry]:
    """The configured keys in order. In settings.json each is {"name": ..., "paid": false}, or just a name (counts as paid)."""
    configured = user_settings().get("keys")
    if not isinstance(configured, list) or not configured:
        return [Entry(f"{PREFIX}1")]
    return [Entry(str(e.get("name", "")), e.get("paid") is not False) if isinstance(e, dict) else Entry(str(e))
            for e in configured]


def _save(items: list[Entry]) -> None:
    save_user_setting("keys", [{"name": e.name, "paid": e.paid} for e in items])


def _read(entry: str) -> str | None:
    result = subprocess.run(["security", "find-generic-password", "-a", getpass.getuser(), "-s", entry, "-w"],
                            capture_output=True, text=True)
    return result.stdout.strip() or None if result.returncode == 0 else None


def _from_environment() -> str | None:
    return os.environ.get("GEMINI_API_KEY", "").strip() or None


def usable() -> list[Key]:
    """Every key that can be used, in order. Value and paid mark come from one read, so they always belong together."""
    found = [Key(slot, value, entry.paid, entry.name) for slot, entry in enumerate(entries(), 1) if (value := _read(entry.name))]
    environment = _from_environment()
    return found or ([Key(1, environment, id=ENVIRONMENT)] if environment else [])


def stored() -> list[tuple[int, bool]]:
    """(slot, paid) of every key that can be used."""
    return [(key.slot, key.paid) for key in usable()]


def from_environment_only() -> bool:
    return not any(_read(entry.name) for entry in entries()) and _from_environment() is not None


def next_slot() -> int:
    """The number a newly added key gets: the first gap, or one after the last."""
    items = entries()
    return next((slot for slot, entry in enumerate(items, 1) if not _read(entry.name)), len(items) + 1)


def get_key(slot: int | None = None, key_id: str | None = None) -> Key:
    """The key with this id or in this slot; without either, the first one."""
    key = next((key for key in usable() if (key.id == key_id if key_id else slot is None or key.slot == slot)), None)
    if key is None:
        raise NoKey(f"no Gemini API key in slot {slot or 1}; run /voice setup in Pi, or: voice-duo keys set {slot or 1}")
    return key


def next_free_key(tried: set[int]) -> Key | None:
    """The first key, in order, that is neither tried nor paid."""
    return next((key for key in usable() if not key.paid and key.slot not in tried), None)


def free_key() -> str:
    """For test runs, which must never cost money."""
    key = next_free_key(set())
    if key is None:
        raise SystemExit("this needs a Gemini key marked as free; add one with: voice-duo keys set <n> --free")
    return key.value


def paid_keys(tried: set[int]) -> list[Key]:
    """Paid keys to offer once the free ones are used up."""
    return [key for key in usable() if key.paid and key.slot not in tried]


def store(slot: int, value: str, paid: bool = True) -> None:
    """Save a key in an existing slot, or in the next new one."""
    value = value.strip()
    if not re.fullmatch(r"[\w.\-]{20,200}", value):
        raise ValueError("that does not look like a Gemini API key")
    items = entries()
    if not 1 <= slot <= len(items) + 1:
        raise ValueError(f"the next free slot is {len(items) + 1}")
    if any(_read(e.name) == value for i, e in enumerate(items, 1) if i != slot):
        raise ValueError("this key is already stored in another slot")
    # Always a new entry: the old value and its paid mark stay together until the list below is saved in one step.
    name = f"{PREFIX}{uuid.uuid4().hex[:12]}"
    # Through stdin (`security -i`), so the key never shows up in the process list.
    command = f'add-generic-password -U -a "{getpass.getuser()}" -s "{name}" -w "{value}"\n'
    subprocess.run(["security", "-i"], input=command, capture_output=True, text=True)
    if _read(name) != value:
        raise RuntimeError("the keychain did not save the key")
    replaced = items[slot - 1:slot]
    items[slot - 1:slot] = [Entry(name, paid)]
    _save(items)
    for entry in replaced:
        _delete(entry.name)


def _delete(name: str) -> None:
    """Delete a keychain entry, unless voice-duo did not create it."""
    if name.startswith(PREFIX):
        subprocess.run(["security", "delete-generic-password", "-a", getpass.getuser(), "-s", name], capture_output=True)


def remove(slot: int) -> None:
    """Forget a key; later keys move up. Keychain entries that voice-duo did not create are left alone."""
    items = entries()
    if from_environment_only():
        raise ValueError("this key comes from the GEMINI_API_KEY environment variable; unset it there")
    if not 1 <= slot <= len(items):
        raise ValueError(f"there is no key {slot}")
    entry = items.pop(slot - 1)
    _save(items)
    _delete(entry.name)


def scrub(error: object) -> str:
    """Error text that is safe to log or show: anything shaped like a key is removed."""
    return re.sub(r"AIza[\w\-]{10,}|(?<=key=)[^\s&\"']+", "<key>", str(error))[:300]


def problem_kind(error: object) -> str | None:
    """"limit" (quota or spending limit reached), "invalid" (key rejected), or None for anything else."""
    text = str(error)
    return "limit" if LIMIT.search(text) else "invalid" if INVALID.search(text) else None


def check(value: str) -> str | None:
    """Try the key with a free request (listing models). Returns a problem in plain words, or None if it works."""
    from google import genai

    try:
        client = genai.Client(api_key=value.strip())  # keep a reference: a temporary client closes mid-request
        next(iter(client.models.list()), None)
    except Exception as error:
        kind = problem_kind(error)
        return {"invalid": "Google rejected this key", "limit": "this key has reached its limit"}.get(
            kind or "", f"could not reach Gemini ({type(error).__name__})")
    return None
