"""The date calculator: both questions it answers, month ends, and what it refuses."""

import asyncio
import json
from datetime import date

import pytest
from pydantic import JsonValue

from orchestrator.tools import DateCalculator, ToolArgumentsError, ToolError, shift


def ask(**arguments: JsonValue) -> JsonValue:
    return asyncio.run(DateCalculator().invoke(arguments))


@pytest.mark.parametrize(
    ("start", "end", "days"),
    [
        ("2026-12-03", "2027-01-14", 42),
        ("2027-01-14", "2026-12-03", -42),
        ("2026-12-19", "2026-12-19", 0),
        ("2028-02-28", "2028-03-01", 2),
        ("2027-02-28", "2027-03-01", 1),
    ],
)
def test_counts_the_days_between_two_dates(start: str, end: str, days: int) -> None:
    result = ask(start=start, end=end)
    assert isinstance(result, dict)
    assert result["days"] == days


def test_difference_names_both_weekdays() -> None:
    assert ask(start="2026-12-19", end="2027-01-14") == {
        "days": 26,
        "start_weekday": "Saturday",
        "end_weekday": "Thursday",
    }


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        ({"days": 0}, "2027-01-31"),
        ({"days": 1}, "2027-02-01"),
        ({"weeks": -2}, "2027-01-17"),
        ({"months": 1}, "2027-02-28"),
        ({"months": 13}, "2028-02-29"),
        ({"months": -2}, "2026-11-30"),
        ({"years": 1, "months": 1}, "2028-02-29"),
        ({"months": 1, "days": 1}, "2027-03-01"),
        ({"years": -1, "weeks": 1, "days": 3}, "2026-02-10"),
    ],
)
def test_moves_a_date_by_an_offset(offset: dict[str, JsonValue], expected: str) -> None:
    result = ask(start="2027-01-31", **offset)
    assert isinstance(result, dict)
    assert result["date"] == expected


def test_leap_day_plus_one_year_is_the_last_day_of_february() -> None:
    assert ask(start="2028-02-29", years=1) == {"date": "2029-02-28", "weekday": "Wednesday"}


@pytest.mark.parametrize(
    ("start", "offset"),
    [
        ("9999-12-31", {"days": 1}),
        ("0001-01-01", {"months": -1}),
        ("2026-12-19", {"years": 10**30}),
        ("2026-12-19", {"days": -(10**30)}),
    ],
)
def test_results_outside_the_calendar_are_refused(start: str, offset: dict[str, JsonValue]) -> None:
    with pytest.raises(ToolError, match="outside the years 1 to 9999"):
        ask(start=start, **offset)


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"days": 1}, "start: Field required"),
        ({"start": "19/12/2026", "days": 1}, "start: Value error, must be a date written as"),
        ({"start": "20261219", "days": 1}, "start: Value error, must be a date written as"),
        ({"start": 0, "days": 1}, "start: Value error, must be a date written as"),
        ({"start": "2027-02-29", "days": 1}, "start: Value error, day"),
        ({"start": "2026-12-19", "days": 1.5}, "days: Input should be a valid integer"),
        ({"start": "2026-12-19", "days": True}, "days: Input should be a valid integer"),
        ({"start": "2026-12-19"}, "<root>: Value error, set either end or at least one of"),
        (
            {"start": "2026-12-19", "end": "2026-12-20", "days": 0},
            "<root>: Value error, set either end or at least one of",
        ),
        ({"start": "2026-12-19", "business_days": 3}, "business_days: Extra inputs"),
    ],
)
def test_invalid_arguments_are_named(arguments: dict[str, JsonValue], error: str) -> None:
    with pytest.raises(ToolArgumentsError) as caught:
        ask(**arguments)
    assert any(message.startswith(error) for message in caught.value.errors)


def test_description_gives_the_model_both_modes_as_a_schema() -> None:
    text = DateCalculator().describe()
    assert text.startswith("- date_calculator: Calendar arithmetic.")
    schema = json.loads(text.split("arguments (JSON schema): ")[1])
    assert set(schema["properties"]) == {"start", "end", "years", "months", "weeks", "days"}
    assert schema["required"] == ["start"]
    assert "does not know today's date" in text


def test_shift_without_an_offset_is_the_same_day() -> None:
    assert shift(date(2026, 12, 19)) == date(2026, 12, 19)
