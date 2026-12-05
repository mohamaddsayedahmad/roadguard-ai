"""Generate clearly labelled SYNTHETIC accident-like events for software tests only.

These rows are random. They are not Lebanese accident records and must never be used
for training, evaluation, maps or any research claim. Guards in this package refuse to
mix them with real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SYNTHETIC_SOURCE = "SYNTHETIC_TEST_ONLY"


def synthetic_events(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2000-01-01", tz="UTC")  # deliberately implausible epoch
    return pd.DataFrame(
        {
            "accident_id": [f"SYN-{i:06d}" for i in range(n)],
            "occurred_at": start + pd.to_timedelta(rng.integers(0, 365 * 24, n), unit="h"),
            "lon": rng.uniform(35.1, 36.6, n),
            "lat": rng.uniform(33.05, 34.69, n),
            "severity": rng.choice(["unknown"], n),
            "source": SYNTHETIC_SOURCE,
            "is_synthetic": True,
        }
    )


class SyntheticDataError(ValueError):
    pass


def assert_no_synthetic(df: pd.DataFrame) -> None:
    """Raise if a research dataset contains synthetic rows."""
    if "is_synthetic" in df and df["is_synthetic"].astype(bool).any():
        raise SyntheticDataError("Synthetic rows found in a research dataset.")
    if "source" in df and (df["source"] == SYNTHETIC_SOURCE).any():
        raise SyntheticDataError("Rows with the synthetic source tag found.")
