"""Training pipeline: real / synthetic / hybrid RandomForests, evaluated on the same REAL held-out set."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from app.config import ROOT, Settings, get_settings
from app.core.constants import FEATURES
from app.services.synthetic import generate_synthetic

log = logging.getLogger(__name__)


def find_real_csv(settings: Settings) -> Path:
    for p in (settings.data_dir / "crop_recommendation.csv",
              settings.data_dir / "Crop_recommendation.csv",
              ROOT / "Crop_recommendation.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(
        "Crop recommendation CSV not found. Put the Kaggle file at data/crop_recommendation.csv")


def build_profiles(df: pd.DataFrame) -> dict:
    """Per-crop descriptive statistics; the 'ideal band' is the p10-p90 interval."""
    profiles = {}
    for crop, grp in df.groupby("label"):
        prof = {"n_samples": int(len(grp)), "features": {}}
        for f in FEATURES:
            s = grp[f]
            prof["features"][f] = {
                "mean": float(s.mean()), "std": float(s.std(ddof=0)),
                "min": float(s.min()), "max": float(s.max()),
                "p10": float(s.quantile(0.10)), "p90": float(s.quantile(0.90)),
            }
        profiles[crop] = prof
    return profiles


def _rf(n_estimators: int, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=1,
                                  random_state=seed, n_jobs=-1)


def _score(model, X, y) -> dict:
    pred = model.predict(X)
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, average="weighted"))}


def train_all(settings: Settings | None = None, n_estimators: int = 300) -> dict:
    s = settings or get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(find_real_csv(s))
    missing = set(FEATURES + ["label"]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    df = df[FEATURES + ["label"]].dropna().drop_duplicates().reset_index(drop=True)

    train, test = train_test_split(df, test_size=0.2, random_state=s.random_state, stratify=df["label"])
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    # Synthetic data is generated from the TRAIN split only -> the test split never leaks into it.
    synth, _ = generate_synthetic(train, s.synth_factor, s.random_state)
    hybrid = pd.concat([train, synth], ignore_index=True)

    train.to_csv(s.data_dir / "train.csv", index=False)
    test.to_csv(s.data_dir / "test.csv", index=False)
    synth.to_csv(s.data_dir / "synthetic_data.csv", index=False)

    datasets = {"real": train, "synthetic": synth, "hybrid": hybrid}
    metrics = {"test_rows": len(test), "train_rows": len(train), "synthetic_rows": len(synth), "models": {}}
    for name, d in datasets.items():
        model = _rf(n_estimators, s.random_state).fit(d[FEATURES], d["label"])
        joblib.dump(model, s.artifacts_dir / f"model_{name}.joblib")
        metrics["models"][name] = {**_score(model, test[FEATURES], test["label"]), "train_rows": len(d)}
        log.info("trained %-9s %s", name, metrics["models"][name])

    (s.artifacts_dir / "profiles.json").write_text(json.dumps(build_profiles(train), indent=2))
    (s.artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(train_all(), indent=2))
