"""Unit tests for the wake-word regex matching in verifier/server.py."""
from __future__ import annotations

import re
from pathlib import Path


def _load_wake_re() -> re.Pattern[str]:
    src = (Path(__file__).parent / "server.py").read_text(encoding="utf-8")
    m = re.search(r'WAKE_RE\s*=\s*re\.compile\(\s*r"([^"]+)"', src)
    assert m is not None, "WAKE_RE definition not found in server.py"
    return re.compile(m.group(1), re.IGNORECASE)


def test_accepts_valid_wake_variants() -> None:
    rx = _load_wake_re()
    for text in [
        "домовой",
        "Домовой",
        "домовой включи свет",
        "эй домовой тише",
        "домавой",
        "домомой",
        "доловой",
        "сомовой",
        "амовой",
        "хомовой",
        "холовой",
    ]:
        assert rx.search(text), f"expected accept for {text!r}"


def test_rejects_false_positives() -> None:
    rx = _load_wake_re()
    for text in [
        "",
        "а",
        "головой",
        "домой",
        "домофон",
        "дом",
        "домовые",
        "домовым",
        "домового",
        "я думала",
        "привет",
    ]:
        assert not rx.search(text), f"expected reject for {text!r}"


if __name__ == "__main__":
    test_accepts_valid_wake_variants()
    test_rejects_false_positives()
    print("ALL VERIFIER REGEX TESTS PASSED")
