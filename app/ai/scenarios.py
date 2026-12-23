"""Test-scenario generation for synthetic-data-driven testing.

LLM path: ask the model for realistic typical / edge / adversarial farm scenarios for a crop, then
VALIDATE every scenario against the strict input ranges (LLM output is never trusted blindly).
Offline path: sample the per-crop Gaussian generator and push single features to the crop's extremes.
"""
from __future__ import annotations

import logging

import numpy as np
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from app.ai.llm import get_chat_model, llm_label, structured
from app.core.constants import FEATURES, RANGES
from app.schemas import Scenario, SoilInput
from app.services.registry import ModelRegistry

log = logging.getLogger(__name__)


class RawScenario(BaseModel):
    description: str
    kind: str = Field(description="typical | edge | adversarial")
    N: float; P: float; K: float
    temperature: float; humidity: float; ph: float; rainfall: float


class RawBatch(BaseModel):
    scenarios: list[RawScenario]


PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You design test cases for a crop-recommendation ML system. Output realistic numeric field "
               "conditions. Valid ranges: " + ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in RANGES.items()) +
               ". Mix kinds: 'typical' (well inside the crop's band), 'edge' (one or two features at the "
               "boundary of the crop's band) and 'adversarial' (conflicting signals that could confuse a model)."),
    ("human", "Crop under test: {crop}\nIts typical band (p10-p90) in the training data:\n{profile}\n\n"
              "Create {n} diverse scenarios. The intended crop for typical and edge scenarios is {crop}."),
])


def _profile_text(reg: ModelRegistry, crop: str) -> str:
    return "\n".join(f"{f}: {p['p10']:.1f} to {p['p90']:.1f} (min {p['min']:.1f}, max {p['max']:.1f})"
                     for f, p in reg.profiles[crop]["features"].items())


def _offline(reg: ModelRegistry, crop: str, n: int, seed: int) -> list[Scenario]:
    rng = np.random.default_rng(seed)
    prof = reg.profiles[crop]["features"]
    out: list[Scenario] = []
    n_typ = max(1, n // 2)
    typ = reg.generator.sample(crop, n_typ, rng)
    for i, row in typ.iterrows():
        out.append(Scenario(description=f"Typical {crop} conditions (sampled #{i + 1})", expected_crop=crop,
                            kind="typical", inputs=SoilInput(**{f: float(row[f]) for f in FEATURES})))
    base = typ.iloc[0]
    for j in range(n - n_typ):
        f = FEATURES[j % len(FEATURES)]
        side = "p10" if (j // len(FEATURES)) % 2 == 0 else "p90"
        vals = {k: float(base[k]) for k in FEATURES}
        vals[f] = float(np.clip(prof[f][side], *RANGES[f]))
        out.append(Scenario(description=f"Edge: {f} pushed to the {side} of the {crop} band",
                            expected_crop=crop, kind="edge", inputs=SoilInput(**vals)))
    return out


async def generate_scenarios(reg: ModelRegistry, crop: str, n: int, seed: int = 11) -> tuple[list[Scenario], str, int]:
    if crop not in reg.profiles:
        raise KeyError(crop)
    llm = get_chat_model()
    if llm is not None:
        try:
            raw = await (PROMPT | structured(llm, RawBatch)).ainvoke(
                {"crop": crop, "profile": _profile_text(reg, crop), "n": n})
            if isinstance(raw, dict):
                raw = RawBatch(**raw)
            valid, dropped = [], 0
            for r in raw.scenarios:
                try:
                    kind = r.kind if r.kind in ("typical", "edge", "adversarial") else "typical"
                    d = r.model_dump()
                    valid.append(Scenario(description=r.description, kind=kind,
                                          expected_crop=None if kind == "adversarial" else crop,
                                          inputs=SoilInput(**{f: d[f] for f in FEATURES})))
                except ValidationError:
                    dropped += 1
            if valid:
                return valid[:n], llm_label(), dropped
        except Exception as exc:
            log.warning("LLM scenario generation failed (%s) -> sampler", exc)
    return _offline(reg, crop, n, seed), "synthetic sampler (offline)", 0
