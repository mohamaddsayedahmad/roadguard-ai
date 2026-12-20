"""Year windows for the risk and severity models, read from ``configs/model.yaml``.

A window has a data range, periods left out (2020 by default), a validation period and a
test period. Training data is everything in range, before the test period, outside the
excluded periods. ``regime_break`` marks the change in LOCR reporting volume after 2020:
rows from that date on get ``reporting_regime = 1``. With ``balance_regimes`` the two
reporting periods get equal total weight in training.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from roadguard.config import load_yaml

WEEK = pd.Timedelta(days=7)  # span of one row of the district-week panel


def _ts(x) -> pd.Timestamp:
    return pd.Timestamp(str(x))


@dataclass(frozen=True)
class Window:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    val: tuple[pd.Timestamp, pd.Timestamp]
    test: tuple[pd.Timestamp, pd.Timestamp]
    exclude: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = field(default_factory=tuple)
    regime_break: pd.Timestamp | None = None
    balance_regimes: bool = False
    description: str = ""

    def __post_init__(self):
        if not (self.start < self.val[0] <= self.val[1] <= self.test[0] < self.test[1]
                <= self.end):
            raise ValueError(f"Window {self.name}: need start < val <= test <= end")

    @classmethod
    def from_dict(cls, name: str, d: dict) -> Window:
        return cls(
            name=name, start=_ts(d["start"]), end=_ts(d["end"]),
            val=(_ts(d["val"][0]), _ts(d["val"][1])),
            test=(_ts(d["test"][0]), _ts(d["test"][1])),
            exclude=tuple((_ts(a), _ts(b)) for a, b in d.get("exclude") or []),
            regime_break=_ts(d["regime_break"]) if d.get("regime_break") else None,
            balance_regimes=bool(d.get("balance_regimes", False)),
            description=" ".join(str(d.get("description", "")).split()))

    @property
    def has_regime(self) -> bool:
        return self.regime_break is not None and self.start < self.regime_break < self.end

    def excluded(self, t: pd.Series, span: pd.Timedelta | None = None) -> pd.Series:
        """Rows that touch an excluded period. With ``span``, row ``t`` covers [t, t + span)."""
        out = pd.Series(False, index=t.index)
        for a, b in self.exclude:
            out |= ((t >= a) & (t < b)) if span is None else ((t < b) & (t + span > a))
        return out

    def masks(self, t: pd.Series, span: pd.Timedelta | None = None) -> dict[str, pd.Series]:
        """Boolean masks for train, val, test (and trainval) over timestamps ``t``.

        Rows go to train, validation or test by their start ``t``. Pass ``span`` (``WEEK``
        for the district-week panel) when each row covers [t, t + span): a row is then
        usable only if it ends by the window's end and does not touch an excluded period.
        So the week of 30 December 2019 is not in the classic 2019 test year, and the
        extended window does not train on it (it is mostly 2020), whichever window the
        panel was built for.
        """
        ends_in = (t < self.end) if span is None else (t + span <= self.end)
        usable = (t >= self.start) & ends_in & ~self.excluded(t, span)
        val = usable & (t >= self.val[0]) & (t < self.val[1])
        test = usable & (t >= self.test[0]) & (t < self.test[1])
        train = usable & (t < self.val[0])
        return {"train": train, "val": val, "test": test, "trainval": usable & (t < self.test[0])}

    def regime(self, t: pd.Series) -> pd.Series:
        if self.regime_break is None:
            return pd.Series(0.0, index=t.index)
        return (t >= self.regime_break).astype(float)

    def weights(self, t: pd.Series) -> np.ndarray | None:
        """Training weights giving each reporting regime the same total weight, or None.

        The post-2020 years hold far fewer rows than 2016-2019; without weights the fit is
        dominated by the old reporting pattern.
        """
        if not (self.balance_regimes and self.has_regime):
            return None
        post = (t >= self.regime_break).to_numpy()
        n_post, n_pre = post.sum(), (~post).sum()
        if n_post == 0 or n_pre == 0:
            return None
        return np.where(post, n_pre / n_post, 1.0)

    def label(self, period: str) -> str:
        """'2019' for a calendar year, else 'Jul 2023 - Jul 2024'."""
        a, b = getattr(self, period)
        if a.month == a.day == b.month == b.day == 1 and b.year == a.year + 1:
            return str(a.year)
        last = b - pd.Timedelta(days=1)
        return f"{a:%b %Y} - {last:%b %Y}"

    def summary(self) -> dict:
        f = "%Y-%m-%d"
        return {"name": self.name, "start": f"{self.start:{f}}", "end": f"{self.end:{f}}",
                "exclude": [[f"{a:{f}}", f"{b:{f}}"] for a, b in self.exclude],
                "regime_break": None if self.regime_break is None
                else f"{self.regime_break:{f}}",
                "balance_regimes": self.balance_regimes,
                "val": [f"{x:{f}}" for x in self.val], "test": [f"{x:{f}}" for x in self.test],
                "test_label": self.label("test")}


def window_names() -> list[str]:
    return [k for k in load_yaml("model")["windows"] if k != "default"]


def load_window(name: str | None = None) -> Window:
    cfg = load_yaml("model")["windows"]
    name = name or cfg["default"]
    if name not in cfg or name == "default":
        raise KeyError(f"Unknown window {name!r}; choose from {window_names()}")
    return Window.from_dict(name, cfg[name])
