from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class LookAheadCheck:
    """Result of a point-in-time validation check."""

    is_safe: bool
    current_date: str
    feature_date: str
    message: str


def validate_point_in_time(
    current_date: pd.Timestamp,
    feature_date: pd.Timestamp,
    extra_message: Optional[str] = None,
) -> LookAheadCheck:
    """
    Ensure that a feature row used by the reasoning gate is not from the future.

    The gate is allowed to use features at date t to choose the allocation that will
    be applied between t and t+1. It is not allowed to use data after t.
    """
    current_date = pd.Timestamp(current_date)
    feature_date = pd.Timestamp(feature_date)

    is_safe = feature_date <= current_date

    message = (
        "Point-in-time check passed: feature_date <= current_date."
        if is_safe
        else "Look-ahead bias detected: feature_date is after current_date."
    )

    if extra_message:
        message = f"{message} {extra_message}"

    return LookAheadCheck(
        is_safe=bool(is_safe),
        current_date=str(current_date.date()),
        feature_date=str(feature_date.date()),
        message=message,
    )
