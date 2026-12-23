"""Loads trained artifacts once and exposes them to the API and the AI layer."""
from __future__ import annotations

import json
import logging
import threading

import joblib
import numpy as np
import pandas as pd

from app.config import Settings
from app.core.constants import FEATURES, MODEL_NAMES
from app.services import training
from app.services.synthetic import CropGenerator

log = logging.getLogger(__name__)


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.models: dict = {}
        self.profiles: dict = {}
        self.metrics: dict = {}
        self.classes: np.ndarray = np.array([])
        self._generator: CropGenerator | None = None
        self._lock = threading.Lock()

    # ---- lifecycle ----
    def _artifacts_ready(self) -> bool:
        a = self.settings.artifacts_dir
        return all((a / f"model_{n}.joblib").exists() for n in MODEL_NAMES) and \
            (a / "profiles.json").exists() and (a / "metrics.json").exists() and \
            (self.settings.data_dir / "train.csv").exists()

    def load(self) -> "ModelRegistry":
        with self._lock:
            if not self._artifacts_ready():
                if not self.settings.auto_train:
                    raise RuntimeError("Model artifacts missing. Run `python -m scripts.train_all`.")
                log.info("Artifacts missing -> training models (one-off, ~20s)")
                training.train_all(self.settings)
            a = self.settings.artifacts_dir
            try:
                self.models = {n: joblib.load(a / f"model_{n}.joblib") for n in MODEL_NAMES}
            except Exception as exc:  # e.g. scikit-learn version mismatch
                log.warning("Could not load artifacts (%s) -> retraining", exc)
                training.train_all(self.settings)
                self.models = {n: joblib.load(a / f"model_{n}.joblib") for n in MODEL_NAMES}
            self.profiles = json.loads((a / "profiles.json").read_text())
            self.metrics = json.loads((a / "metrics.json").read_text())
            self.classes = self.models["real"].classes_
            for n, m in self.models.items():
                if not np.array_equal(m.classes_, self.classes):
                    raise RuntimeError(f"Model '{n}' was trained on a different label set")
            self._generator = None
        return self

    def retrain(self) -> dict:
        m = training.train_all(self.settings)
        self.load()
        return m

    # ---- helpers ----
    @property
    def crops(self) -> list[str]:
        return [str(c) for c in self.classes]

    def frame(self, rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows)[FEATURES]

    def train_df(self) -> pd.DataFrame:
        return pd.read_csv(self.settings.data_dir / "train.csv")

    def test_df(self) -> pd.DataFrame:
        return pd.read_csv(self.settings.data_dir / "test.csv")

    def synthetic_df(self) -> pd.DataFrame:
        return pd.read_csv(self.settings.data_dir / "synthetic_data.csv")

    @property
    def generator(self) -> CropGenerator:
        if self._generator is None:
            self._generator = CropGenerator().fit(self.train_df())
        return self._generator
