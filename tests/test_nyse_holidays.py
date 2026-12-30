import pandas as pd
import pytest

from trendline.data.providers import expected_equity_session
from trendline.data.store import equity_session_coverage


@pytest.mark.parametrize(
    "end, expected",
    [
        ("2026-09-14", "2026-09-11"),
        ("2026-12-26", "2026-12-24"),
        ("2026-12-28", "2026-12-24"),
        ("2027-01-01", "2026-12-31"),
        ("2027-01-02", "2026-12-31"),
        ("2027-01-03", "2026-12-31"),
        ("2027-01-04", "2026-12-31"),
        ("2027-01-05", "2027-01-04"),
        ("2027-01-19", "2027-01-15"),
        ("2027-03-28", "2027-03-25"),
        ("2027-11-27", "2027-11-26"),  # Early close remains a session.
        ("2027-12-26", "2027-12-23"),
        ("2028-01-03", "2027-12-31"),
    ],
)
def test_expected_session_skips_nyse_closures(end, expected):
    assert expected_equity_session(end) == pd.Timestamp(expected)


@pytest.mark.parametrize(
    "last_day, complete",
    [
        ("2026-12-31", True),
        ("2026-12-30", False),
    ],
)
def test_holiday_coverage_still_rejects_stale_data(monkeypatch, last_day, complete):
    from trendline import universe

    monkeypatch.setattr(universe, "load_sp500", lambda: pd.DataFrame({"ticker": ["AAA"]}))
    df = pd.DataFrame({"date": [last_day], "ticker": ["AAA"], "close": [100.0]})
    cov = equity_session_coverage(df, expected=expected_equity_session("2027-01-03"))
    assert cov["complete"] is complete
