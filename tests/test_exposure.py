from datetime import date

import pytest

from coral_bay.exposure import exposure_years


def test_full_year_is_about_one():
    result = exposure_years(date(2026, 1, 1), date(2027, 1, 1))
    assert result == pytest.approx(1.0, abs=0.01)


def test_half_year_is_about_half():
    result = exposure_years(date(2026, 1, 1), date(2026, 7, 2))
    assert result == pytest.approx(0.5, abs=0.01)


def test_end_before_start_raises_error():
    with pytest.raises(ValueError):
        exposure_years(date(2026, 6, 1), date(2026, 1, 1))
