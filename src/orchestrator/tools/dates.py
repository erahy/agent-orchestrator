"""Calendar arithmetic on ISO dates: move a date by an offset, or count the days between two.

The tool never reads the clock, so a retried attempt gets the same answer and a trace can be
checked later. A task that depends on today's date must state that date.
"""

import calendar
import re
from datetime import date, timedelta
from typing import Annotated, Final, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    model_validator,
)

from orchestrator.tools.base import Tool, ToolError

_ISO_DATE: Final = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_OFFSETS: Final = ("years", "months", "weeks", "days")


def _iso_date(value: object) -> date:
    """Only ``YYYY-MM-DD``. Pydantic alone would also read numbers as timestamps."""
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        raise ValueError("must be a date written as YYYY-MM-DD")
    return date.fromisoformat(value)


type IsoDate = Annotated[date, BeforeValidator(_iso_date)]


class DateCalculatorInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    start: IsoDate = Field(description="Date to count from, YYYY-MM-DD.")
    end: IsoDate | None = Field(
        default=None, description="Set this, and no offset, to count the days from start to end."
    )
    years: StrictInt | None = Field(default=None, description="Offset; negative goes back.")
    months: StrictInt | None = Field(default=None, description="Offset; negative goes back.")
    weeks: StrictInt | None = Field(default=None, description="Offset; negative goes back.")
    days: StrictInt | None = Field(default=None, description="Offset; negative goes back.")

    @model_validator(mode="after")
    def _one_question(self) -> Self:
        has_offset = any(getattr(self, name) is not None for name in _OFFSETS)
        if has_offset == (self.end is not None):
            raise ValueError(f"set either end or at least one of {', '.join(_OFFSETS)}")
        return self


class DateCalculator(Tool[DateCalculatorInput]):
    name = "date_calculator"
    description = (
        "Calendar arithmetic. With end: the days from start to end (negative if end is earlier; "
        'the start day is not counted), as {"days": number, "start_weekday", "end_weekday"}. With '
        "years, months, weeks or days: the date that far from start, as "
        '{"date": "YYYY-MM-DD", "weekday"}. It does not know today\'s date, working days or '
        "holidays."
    )
    input_model = DateCalculatorInput

    async def run(self, arguments: DateCalculatorInput) -> JsonValue:
        start = arguments.start
        if arguments.end is not None:
            return {
                "days": (arguments.end - start).days,
                "start_weekday": _weekday(start),
                "end_weekday": _weekday(arguments.end),
            }
        moved = shift(
            start,
            months=(arguments.years or 0) * 12 + (arguments.months or 0),
            days=(arguments.weeks or 0) * 7 + (arguments.days or 0),
        )
        return {"date": moved.isoformat(), "weekday": _weekday(moved)}


def shift(start: date, *, months: int = 0, days: int = 0) -> date:
    """Move by whole months first, then by days.

    A day the target month does not have becomes that month's last day: one month after
    31 January is 28 or 29 February.

    Raises:
        ToolError: the result is outside the years 1 to 9999.
    """
    year, month_index = divmod(start.year * 12 + start.month - 1 + months, 12)
    month = month_index + 1
    if not date.min.year <= year <= date.max.year:
        raise ToolError(_OUT_OF_RANGE)
    last_day = calendar.monthrange(year, month)[1]
    try:
        return date(year, month, min(start.day, last_day)) + timedelta(days=days)
    except OverflowError as error:
        raise ToolError(_OUT_OF_RANGE) from error


_OUT_OF_RANGE: Final = "the result is outside the years 1 to 9999"
_WEEKDAYS: Final = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _weekday(day: date) -> str:
    """English name; ``strftime`` would follow the machine's locale."""
    return _WEEKDAYS[day.weekday()]
