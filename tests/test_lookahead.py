from __future__ import annotations

import pandas as pd

from src.lookahead import validate_point_in_time


def test_point_in_time_safe_same_date():
    result = validate_point_in_time(
        current_date=pd.Timestamp("2024-01-10"),
        feature_date=pd.Timestamp("2024-01-10"),
    )
    assert result.is_safe is True


def test_point_in_time_safe_past_date():
    result = validate_point_in_time(
        current_date=pd.Timestamp("2024-01-10"),
        feature_date=pd.Timestamp("2024-01-09"),
    )
    assert result.is_safe is True


def test_point_in_time_detects_future_date():
    result = validate_point_in_time(
        current_date=pd.Timestamp("2024-01-10"),
        feature_date=pd.Timestamp("2024-01-11"),
    )
    assert result.is_safe is False
