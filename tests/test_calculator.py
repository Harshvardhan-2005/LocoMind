"""Tests for the safe AST calculator tool."""

from __future__ import annotations

import pytest

from locomind.tools.calculator import calculator


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3", "5"),
        ("(125 * 8) + 42", "1042"),
        ("10 / 4", "2.5"),
        ("10 // 3", "3"),
        ("2 ** 10", "1024"),
        ("-5 + 12", "7"),
    ],
)
def test_calculator_valid_expressions(expression: str, expected: str) -> None:
    assert calculator.invoke({"expression": expression}) == expected


def test_calculator_division_by_zero() -> None:
    result = calculator.invoke({"expression": "10 / 0"})
    assert result.startswith("Error:")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "True + 1",
        "2 ** 1000",
        "x + 1",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(bad_expr: str) -> None:
    result = calculator.invoke({"expression": bad_expr})
    assert result.startswith("Error:")
