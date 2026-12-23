"""Synthetic tabular data: one multivariate Gaussian per crop with Ledoit-Wolf shrinkage covariance.

Upgrades over the original script:
  * clipping uses per-crop bounds (observed range +10 %) intersected with the global valid ranges,
    instead of the global min/max, so samples stay agronomically plausible;
  * N/P/K are rounded to integers like the real data;
  * generation is reproducible (seeded Generator) and reusable at request time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from app.core.constants import FEATURES, INT_FEATURES, RANGES

MARGIN = 0.10


class CropGenerator:
    def __init__(self) -> None:
        self.params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.sizes: dict[str, int] = {}

    def fit(self, df: pd.DataFrame) -> "CropGenerator":
        g_lo = np.array([RANGES[f][0] for f in FEATURES], dtype=float)
        g_hi = np.array([RANGES[f][1] for f in FEATURES], dtype=float)
        for crop, grp in df.groupby("label"):
            X = grp[FEATURES].to_numpy(dtype=float)
            lw = LedoitWolf().fit(X)
            self.params[crop] = (lw.location_, lw.covariance_)
            lo, hi = X.min(axis=0), X.max(axis=0)
            pad = (hi - lo) * MARGIN
            self.bounds[crop] = (np.maximum(lo - pad, g_lo), np.minimum(hi + pad, g_hi))
            self.sizes[crop] = len(grp)
        return self

    @property
    def crops(self) -> list[str]:
        return sorted(self.params)

    def sample(self, crop: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
        if crop not in self.params:
            raise KeyError(crop)
        mean, cov = self.params[crop]
        lo, hi = self.bounds[crop]
        S = np.clip(rng.multivariate_normal(mean, cov, size=n), lo, hi)
        df = pd.DataFrame(S, columns=FEATURES)
        for f in INT_FEATURES:
            df[f] = df[f].round().astype(int)
        df["label"] = crop
        return df


def generate_synthetic(train: pd.DataFrame, factor: float, seed: int) -> tuple[pd.DataFrame, CropGenerator]:
    gen = CropGenerator().fit(train)
    rng = np.random.default_rng(seed)
    parts = [gen.sample(c, max(1, int(round(factor * gen.sizes[c]))), rng) for c in gen.crops]
    return pd.concat(parts, ignore_index=True), gen
