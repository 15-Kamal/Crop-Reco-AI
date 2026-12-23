"""Synthetic-data-driven tests for the recommendation models.

  fidelity   - how close is the synthetic set to the real training set? (KS test, correlation drift)
  utility    - TSTR: a model trained on Synthetic, Tested on Real, versus the real-trained baseline
  robustness - do predictions stay stable under small sensor-style noise, and do the models agree?
  scenarios  - run a list of (LLM- or sampler-generated) scenarios through all models
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from app.core.constants import FEATURES, MODEL_NAMES, RANGES
from app.schemas import Scenario, ScenarioResult
from app.services.registry import ModelRegistry


def fidelity_report(reg: ModelRegistry) -> dict:
    real, synth = reg.train_df(), reg.synthetic_df()
    feats = {}
    for f in FEATURES:
        ks = ks_2samp(real[f], synth[f])
        feats[f] = {"ks_statistic": round(float(ks.statistic), 4), "p_value": float(ks.pvalue),
                    "real_mean": round(float(real[f].mean()), 3), "synth_mean": round(float(synth[f].mean()), 3),
                    "real_std": round(float(real[f].std()), 3), "synth_std": round(float(synth[f].std()), 3)}
    corr_gap = float(np.abs(real[FEATURES].corr().to_numpy() - synth[FEATURES].corr().to_numpy()).mean())
    # per-class mean shift in units of the class' real std (how well each crop's centre is preserved)
    shifts = []
    for crop, g in real.groupby("label"):
        s = synth[synth["label"] == crop]
        sd = g[FEATURES].std(ddof=0).replace(0, 1)
        shifts.append(float(((s[FEATURES].mean() - g[FEATURES].mean()).abs() / sd).mean()))
    return {
        "features": feats,
        "mean_ks": round(float(np.mean([v["ks_statistic"] for v in feats.values()])), 4),
        "correlation_gap": round(corr_gap, 4),
        "mean_class_shift_in_std": round(float(np.mean(shifts)), 4),
        "rows": {"real_train": len(real), "synthetic": len(synth)},
    }


def utility_report(reg: ModelRegistry) -> dict:
    m = reg.metrics["models"]
    return {
        "real": m["real"], "synthetic": m["synthetic"], "hybrid": m["hybrid"],
        "tstr_accuracy_gap": round(m["real"]["accuracy"] - m["synthetic"]["accuracy"], 4),
        "evaluated_on": f"{reg.metrics['test_rows']} real held-out rows",
    }


def robustness_report(reg: ModelRegistry, n: int = 300, noise: float = 0.02, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    test = reg.test_df()
    X = test[FEATURES].sample(min(n, len(test)), random_state=seed).reset_index(drop=True)
    lo = np.array([RANGES[f][0] for f in FEATURES]); hi = np.array([RANGES[f][1] for f in FEATURES])
    span = hi - lo
    Xn = pd.DataFrame(np.clip(X.to_numpy() + rng.normal(0, noise, X.shape) * span, lo, hi), columns=FEATURES)

    base = {nme: reg.models[nme].predict(X) for nme in MODEL_NAMES}
    pert = {nme: reg.models[nme].predict(Xn) for nme in MODEL_NAMES}
    stability = {nme: round(float(np.mean(base[nme] == pert[nme])), 4) for nme in MODEL_NAMES}

    # agreement on real rows and on fresh synthetic rows
    def agreement(frame):
        p = [reg.models[nme].predict(frame) for nme in MODEL_NAMES]
        return float(np.mean((p[0] == p[1]) & (p[1] == p[2])))

    rng2 = np.random.default_rng(seed + 1)
    fresh = pd.concat([reg.generator.sample(c, 8, rng2) for c in reg.generator.crops], ignore_index=True)
    # extreme corners of the valid input space: models must still return valid probability vectors
    corners = pd.DataFrame([[RANGES[f][(i >> j) & 1] for j, f in enumerate(FEATURES)] for i in range(2 ** 7)],
                           columns=FEATURES)
    corner_ok = all(np.allclose(reg.models[nme].predict_proba(corners).sum(axis=1), 1.0) for nme in MODEL_NAMES)

    return {
        "noise_level": f"{noise:.0%} of each feature's valid range",
        "samples": len(X),
        "prediction_stability": stability,
        "cross_model_agreement_real": round(agreement(X), 4),
        "cross_model_agreement_synthetic": round(agreement(fresh[FEATURES]), 4),
        "corner_cases_checked": len(corners),
        "corner_cases_valid": bool(corner_ok),
    }


def run_scenarios(reg: ModelRegistry, scenarios: list[Scenario]) -> list[ScenarioResult]:
    X = reg.frame([s.inputs.model_dump() for s in scenarios])
    preds = {n: reg.models[n].predict(X) for n in MODEL_NAMES}
    soft = np.mean([reg.models[n].predict_proba(X) for n in MODEL_NAMES], axis=0)
    out = []
    for i, sc in enumerate(scenarios):
        per_model = {n: str(preds[n][i]) for n in MODEL_NAMES}
        consensus = reg.crops[int(np.argmax(soft[i]))]
        out.append(ScenarioResult(
            scenario=sc, predictions=per_model, consensus=consensus,
            all_models_agree=len(set(per_model.values())) == 1,
            matches_expected=None if sc.expected_crop is None else consensus == sc.expected_crop))
    return out


def summarize_scenarios(results: list[ScenarioResult]) -> dict[str, float]:
    n = max(len(results), 1)
    exp = [r for r in results if r.matches_expected is not None]
    return {
        "scenarios": float(len(results)),
        "model_agreement_rate": round(sum(r.all_models_agree for r in results) / n, 3),
        "expected_match_rate": round(sum(bool(r.matches_expected) for r in exp) / max(len(exp), 1), 3),
    }


def full_report(reg: ModelRegistry) -> dict:
    fid, util, rob = fidelity_report(reg), utility_report(reg), robustness_report(reg)

    def chk(name, value, op, thr, note):
        passed = value <= thr if op == "<=" else value >= thr
        return {"name": name, "value": round(float(value), 4), "threshold": f"{op} {thr}", "passed": bool(passed), "note": note}

    checks = [
        chk("Synthetic marginals match real (mean KS)", fid["mean_ks"], "<=", 0.10, "Lower is closer to the real distribution"),
        chk("Correlation structure preserved", fid["correlation_gap"], "<=", 0.15, "Mean absolute gap between correlation matrices"),
        chk("TSTR: synthetic-trained accuracy on real data", util["synthetic"]["accuracy"], ">=", 0.95, "Train on Synthetic, Test on Real"),
        chk("TSTR gap vs real-trained model", abs(util["tstr_accuracy_gap"]), "<=", 0.03, "Utility lost by training on synthetic only"),
        chk("Hybrid not worse than real-only", util["hybrid"]["accuracy"] - util["real"]["accuracy"], ">=", -0.01, "Real + synthetic should not hurt"),
        chk("Stability under sensor noise (min over models)", min(rob["prediction_stability"].values()), ">=", 0.90, rob["noise_level"]),
        chk("Cross-model agreement on real rows", rob["cross_model_agreement_real"], ">=", 0.95, "All three models give the same crop"),
        chk("Cross-model agreement on fresh synthetic rows", rob["cross_model_agreement_synthetic"], ">=", 0.90, "Generalisation to new synthetic points"),
        {"name": "Valid probabilities at input-space corners", "value": float(rob["corner_cases_valid"]),
         "threshold": "== 1", "passed": rob["corner_cases_valid"], "note": f"{rob['corner_cases_checked']} corner points"},
    ]
    return {"passed": all(c["passed"] for c in checks), "checks": checks,
            "fidelity": fid, "utility": util, "robustness": rob}
