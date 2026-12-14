"""Baseline count models for district-week risk (Task A).

All models expose ``fit(train_df)`` and ``predict(df) -> (mu, p_any)``, where ``mu`` is
the expected count and ``p_any`` the probability of at least one report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from roadguard.features.district_week import TARGET


class HistoricalMean:
    """Per-caza mean weekly count over the training period; P(any) under Poisson."""

    name = "historical_mean"

    def fit(self, train: pd.DataFrame) -> HistoricalMean:
        self.means_ = train.groupby("caza_code")[TARGET].mean()
        self.global_ = float(train[TARGET].mean())
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu = df["caza_code"].map(self.means_).fillna(self.global_).to_numpy(float)
        return mu, 1 - np.exp(-mu)


class RecentMean:
    """Mean of the caza's previous 4 weeks (a feature, so no fitting)."""

    name = "recent_4wk_mean"

    def fit(self, train: pd.DataFrame) -> RecentMean:
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu = df["roll_mean_4"].to_numpy(float)
        return mu, 1 - np.exp(-mu)


class _GLMBase:
    """Standardised features + intercept; history counts enter as log1p."""

    log_features = {"lag_1", "lag_2", "lag_4", "roll_mean_4", "roll_mean_13", "roll_mean_52",
                    "national_lag_1", "national_roll_mean_4", "national_roll_mean_13"}

    def __init__(self, features: list[str]):
        self.features = features

    def _design(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        x = df[self.features].astype(float).copy()
        for c in self.features:
            if c in self.log_features:
                x[c] = np.log1p(x[c])
        if fit:
            self.mean_, self.std_ = x.mean(), x.std().replace(0, 1)
        x = (x - self.mean_) / self.std_
        return sm.add_constant(x.to_numpy(), has_constant="add")


class PoissonGLM(_GLMBase):
    name = "poisson_glm"

    def fit(self, train: pd.DataFrame, weights: np.ndarray | None = None) -> PoissonGLM:
        """``weights``: optional per-row weights (e.g. to balance reporting periods)."""
        self.result_ = sm.GLM(train[TARGET].to_numpy(float), self._design(train, True),
                              family=sm.families.Poisson(), freq_weights=weights).fit()
        self.coef_ = np.asarray(self.result_.params[1:])
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu = self.result_.predict(self._design(df, False))
        return mu, 1 - np.exp(-mu)


class NegativeBinomialGLM(_GLMBase):
    """NB2 with the dispersion ``alpha`` estimated by maximum likelihood."""

    name = "negative_binomial"

    def fit(self, train: pd.DataFrame, weights: np.ndarray | None = None) -> NegativeBinomialGLM:
        """Maximum likelihood NB2. With ``weights``, alpha comes from the unweighted fit and
        the coefficients from a weighted NB GLM with that alpha."""
        y, x = train[TARGET].to_numpy(float), self._design(train, True)
        model = sm.NegativeBinomial(y, x, loglike_method="nb2")
        self.result_ = model.fit(disp=False, maxiter=500)
        self.alpha_ = float(self.result_.params[-1])
        self.coef_ = np.asarray(self.result_.params[1:-1])
        if weights is not None:
            fam = sm.families.NegativeBinomial(alpha=max(self.alpha_, 1e-8))
            self.result_ = sm.GLM(y, x, family=fam, freq_weights=weights).fit()
            self.coef_ = np.asarray(self.result_.params[1:])
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu = self.result_.predict(self._design(df, False))
        a = max(self.alpha_, 1e-8)
        p_zero = (1 + a * mu) ** (-1 / a)
        return mu, 1 - p_zero
