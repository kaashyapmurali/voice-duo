"""Gemini keys: preference order, hidden values, and telling a used-up key from other errors."""

import pytest

from voice_duo import keys


@pytest.fixture
def chain(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    store: dict[str, str] = {}
    monkeypatch.setattr(keys, "_read", store.get)
    monkeypatch.setattr(keys, "user_settings", dict)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return store


def configure(monkeypatch: pytest.MonkeyPatch, *items: object) -> None:
    monkeypatch.setattr(keys, "user_settings", lambda: {"keys": list(items)})


def test_free_keys_in_order_and_never_a_paid_one(chain: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    free = [{"name": n, "paid": False} for n in ("a", "c", "missing", "e")]
    configure(monkeypatch, free[0], "b", *free[1:])  # "b" is not marked, so it counts as paid
    chain.update(a="A", b="B", c="C", e="E")
    assert keys.stored() == [(1, False), (2, True), (3, False), (5, False)]
    order, tried = [], set()
    while key := keys.next_free_key(tried):
        order.append(key.value)
        tried.add(key.slot)
    assert order == ["A", "C", "E"]  # the paid key is skipped, not used
    assert [k.slot for k in keys.paid_keys(tried)] == [2] and keys.paid_keys(tried | {2}) == []


def test_missing_key_is_an_error(chain: dict[str, str]) -> None:
    with pytest.raises(keys.NoKey):
        keys.get_key(3)


def test_add_and_remove_keep_order_and_foreign_entries(chain: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    settings: dict[str, object] = {"keys": [{"name": "my-own-entry", "paid": False}], "turn_mode": "tap"}
    monkeypatch.setattr(keys, "user_settings", lambda: settings)
    monkeypatch.setattr(keys, "save_user_setting", settings.__setitem__)
    deleted: list[str] = []

    def security(command: list[str], **kwargs: object) -> None:
        if command[1] == "-i":
            parts = str(kwargs["input"]).split('"')
            chain[parts[3]] = parts[5]
        else:
            deleted.append(command[-1])
            chain.pop(command[-1], None)

    monkeypatch.setattr(keys.subprocess, "run", security)
    chain["my-own-entry"] = "x" * 30
    keys.store(2, "y" * 30, paid=True)
    keys.store(3, "z" * 30, paid=False)
    assert keys.stored() == [(1, False), (2, True), (3, False)] and settings["turn_mode"] == "tap"
    with pytest.raises(ValueError):
        keys.store(5, "w" * 30)  # no gaps
    with pytest.raises(ValueError):
        keys.store(4, "y" * 30)  # the same key twice would only look like a spare
    second = keys.get_key(2)
    keys.store(2, "v" * 30, paid=False)
    assert deleted == [second.id] and keys.get_key(2).id != second.id  # a replaced key is a different key
    third = keys.get_key(3)
    keys.remove(1)
    assert deleted == [second.id] and "my-own-entry" in chain  # not made by voice-duo: only forgotten
    assert keys.get_key(2) == keys.Key(2, "z" * 30, False, third.id) == keys.get_key(key_id=third.id)  # moved up, same id


def test_environment_variable_when_nothing_is_stored(chain: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert keys.get_key().value == "from-env" and keys.stored() == [(1, True)]


def test_key_value_is_never_shown() -> None:
    assert "secret" not in repr(keys.Key(1, "secret"))


def test_problem_kinds() -> None:
    assert keys.problem_kind("1011 None. You exceeded your current quota, please check your plan") == "limit"
    assert keys.problem_kind("API key not valid. Please pass a valid API key.") == "invalid"
    assert keys.problem_kind("1006 connection closed abnormally") is None


def test_rejects_text_that_is_not_a_key(chain: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        keys.store(1, 'abc" -w "x')


def test_key_like_text_is_scrubbed_from_errors() -> None:
    assert "AIzaSyA1234567890abc" not in keys.scrub("400 for wss://x?key=AIzaSyA1234567890abc&alt=ws")
