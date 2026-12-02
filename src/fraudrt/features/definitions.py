"""Feature definitions: the single list both the offline and online builders read.

Boundary rules (both builders must follow these exactly):

- A window covers events strictly before the current event's time, and at or
  after that time minus the window: window_start <= t < event_time.
- Two events with the same timestamp do not see each other. This holds for
  every feature, including secs_since_prev: "previous" means the latest event
  of the entity with a strictly earlier time, so a same-second event is not it.
- Time is always event_time from the data, never the wall clock.

Value rules (both builders must follow these exactly):

- Empty window: count, sum and distinct_count are 0; mean and secs_since_prev
  are missing.
- Missing entity: if the entity column is missing for an event (for example no
  P_emaildomain), every feature of that entity is missing for that event.
- Missing is always represented as NaN.
- card_amt_ratio_7d is derived: TransactionAmt / card_amt_mean_7d. It is missing
  when the mean is missing, which is when the card has no events in the window.
"""

from dataclasses import dataclass
from datetime import timedelta

AGGREGATIONS = {"count", "sum", "mean", "distinct_count", "secs_since_prev"}
ZERO_WHEN_EMPTY = {"count", "sum", "distinct_count"}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    entity: str
    aggregation: str
    window: timedelta | None = None
    value_column: str | None = None

    def __post_init__(self):
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"{self.name}: unknown aggregation {self.aggregation!r}")
        needs_value = {"sum", "mean", "distinct_count"}
        if self.aggregation in needs_value and self.value_column is None:
            raise ValueError(f"{self.name}: {self.aggregation} needs a value_column")
        if self.aggregation != "secs_since_prev" and self.window is None:
            raise ValueError(f"{self.name}: {self.aggregation} needs a window")


WINDOWS = {
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
}

FEATURES = [
    *[FeatureSpec(f"card_cnt_{k}", "card_id", "count", w) for k, w in WINDOWS.items()],
    *[
        FeatureSpec(f"card_amt_sum_{k}", "card_id", "sum", w, "TransactionAmt")
        for k, w in WINDOWS.items()
    ],
    FeatureSpec("card_amt_mean_7d", "card_id", "mean", WINDOWS["7d"], "TransactionAmt"),
    FeatureSpec("card_secs_since_prev", "card_id", "secs_since_prev"),
    FeatureSpec(
        "email_distinct_cards_24h",
        "P_emaildomain",
        "distinct_count",
        WINDOWS["24h"],
        "card_id",
    ),
]

DERIVED_FEATURES = ["card_amt_ratio_7d"]
FEATURE_NAMES = [f.name for f in FEATURES] + DERIVED_FEATURES


def add_derived(features, amount):
    """Add the derived features. Works on one event (a dict and a number) and on
    a whole table (a DataFrame and a column), so both builders share it."""
    features["card_amt_ratio_7d"] = amount / features["card_amt_mean_7d"]
    return features