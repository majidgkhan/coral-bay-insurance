"""Exposure calculations for Coral Bay Insurance."""

from datetime import date

DAYS_PER_YEAR = 365.25


def exposure_years(start_date: date, end_date: date) -> float:
    """Return the fraction of a year between two dates.

    Raises ValueError if end_date is before start_date.
    """
    if end_date < start_date:
        raise ValueError("end_date must not be before start_date")

    days = (end_date - start_date).days
    return days / DAYS_PER_YEAR
