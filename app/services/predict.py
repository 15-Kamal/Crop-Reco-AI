from __future__ import annotations

import numpy as np

from app.core.constants import FEATURES, MODEL_NAMES
from app.schemas import CropScore, FeatureFit, ModelPrediction, PredictResponse, SoilInput
from app.services.registry import ModelRegistry

OOD_Z = 2.5  # mean |z| against the best-fitting crop above which the input is flagged as unusual


def feature_fit(registry: ModelRegistry, crop: str, values: dict) -> tuple[list[FeatureFit], float]:
    prof = registry.profiles[crop]["features"]
    fits, ok = [], 0
    for f in FEATURES:
        p, v = prof[f], float(values[f])
        status = "low" if v < p["p10"] else "high" if v > p["p90"] else "ok"
        ok += status == "ok"
        z = (v - p["mean"]) / (p["std"] or 1.0)
        fits.append(FeatureFit(feature=f, value=v, ideal_low=round(p["p10"], 2),
                               ideal_high=round(p["p90"], 2), status=status, z=round(z, 2)))
    return fits, ok / len(FEATURES)


def predict_frame(registry: ModelRegistry, soils: list[SoilInput]) -> list[PredictResponse]:
    X = registry.frame([s.model_dump() for s in soils])
    classes = registry.crops
    probas = {n: registry.models[n].predict_proba(X) for n in MODEL_NAMES}
    soft = np.mean([probas[n] for n in MODEL_NAMES], axis=0)

    out = []
    for i, soil in enumerate(soils):
        preds = []
        for n in MODEL_NAMES:
            p = probas[n][i]
            top = np.argsort(p)[::-1][:3]
            preds.append(ModelPrediction(
                model=n, crop=classes[top[0]], confidence=round(float(p[top[0]]), 4),
                top3=[CropScore(crop=classes[j], score=round(float(p[j]), 4)) for j in top]))
        order = np.argsort(soft[i])[::-1][:5]
        ranking = [CropScore(crop=classes[j], score=round(float(soft[i][j]), 4)) for j in order]
        consensus = ranking[0]
        fit, fit_score = feature_fit(registry, consensus.crop, soil.model_dump())

        warnings = []
        agreement = len({p.crop for p in preds}) == 1
        if not agreement:
            warnings.append("Models disagree: " + ", ".join(f"{p.model}→{p.crop}" for p in preds))
        if consensus.score < 0.5:
            warnings.append(f"Low consensus confidence ({consensus.score:.0%}); several crops are plausible.")
        mean_abs_z = float(np.mean([abs(f.z) for f in fit]))
        if mean_abs_z > OOD_Z:
            warnings.append("Input is unusual compared with the training data for every crop; "
                            "treat the recommendation with caution.")
        out.append(PredictResponse(inputs=soil, models=preds, consensus=consensus, ranking=ranking,
                                   agreement=agreement, fit=fit, fit_score=round(fit_score, 3),
                                   warnings=warnings))
    return out


def predict_one(registry: ModelRegistry, soil: SoilInput) -> PredictResponse:
    return predict_frame(registry, [soil])[0]
