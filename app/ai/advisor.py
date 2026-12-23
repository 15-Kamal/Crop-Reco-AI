"""LangChain advisor: RAG context + prediction -> structured, grounded advice.

LCEL chain:  prompt | chat_model.with_structured_output(Advice)
Falls back to a deterministic rule-based advisor if no LLM is configured or the call fails.
"""
from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.ai.knowledge import KnowledgeBase
from app.ai.llm import get_chat_model, llm_label, structured
from app.core.constants import UNITS
from app.schemas import Advice, AdviceResult, Alternative, PredictResponse
from app.services.predict import feature_fit
from app.services.registry import ModelRegistry

log = logging.getLogger(__name__)

SYSTEM = (
    "You are an agronomy decision-support assistant inside a crop-recommendation tool. "
    "Three ML models (trained on real, synthetic and hybrid data) produced the prediction below. "
    "Use ONLY the numbers and reference notes provided; never invent measurements, yields, prices or "
    "product doses. If notes do not cover something, say so. Be concrete and brief. Mention when the "
    "models disagree or the input is unusual. Remind the farmer that a local agronomist and a lab soil "
    "test should confirm the decision."
)
HUMAN = "Prediction (JSON):\n{prediction}\n\nReference notes:\n{context}\n\n{task}"
STRUCTURED_TASK = "Produce the advice in the required structure."
NARRATIVE_TASK = ("Write the advice as short markdown with these headings: Recommendation, Why it fits, "
                  "Watch-outs, Soil actions, Alternatives. Max 220 words.")

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])

ACTIONS = {
    ("N", "low"): "Nitrogen is below the typical band: use split nitrogen applications or compost/manure (or a legume rotation).",
    ("N", "high"): "Nitrogen is above the typical band: hold back N fertiliser to avoid waste and root burn.",
    ("P", "low"): "Phosphorus is low: band-apply phosphate or add well-rotted manure, and keep pH near neutral.",
    ("P", "high"): "Phosphorus is high: skip phosphate fertiliser this season.",
    ("K", "low"): "Potassium is low: add potash or composted residues.",
    ("K", "high"): "Potassium is high: skip potash this season.",
    ("ph", "low"): "Soil is more acidic than typical: lime according to a soil test and re-test after a season.",
    ("ph", "high"): "Soil is more alkaline than typical: elemental sulfur or acidifying organic matter can help, based on a soil test.",
    ("rainfall", "low"): "Rainfall is below typical: plan supplemental/drip irrigation and mulch.",
    ("rainfall", "high"): "Rainfall is above typical: make sure fields drain (raised beds, ditches).",
    ("temperature", "low"): "It is cooler than typical for this crop: adjust the sowing window or pick a cold-tolerant variety.",
    ("temperature", "high"): "It is hotter than typical for this crop: adjust the sowing window and protect against heat stress.",
    ("humidity", "low"): "Air is drier than typical: consider mulching and irrigation scheduling.",
    ("humidity", "high"): "Air is more humid than typical: scout for fungal disease and improve airflow/spacing.",
}


def _query_from(pred: PredictResponse) -> str:
    off = [f"{f.status} {f.feature}" for f in pred.fit if f.status != "ok"]
    return " ".join(off) + " " + pred.consensus.crop if off else pred.consensus.crop + " growing conditions"


def _prediction_json(pred: PredictResponse) -> str:
    return json.dumps({
        "inputs": pred.inputs.model_dump(),
        "models": {m.model: {"crop": m.crop, "confidence": m.confidence} for m in pred.models},
        "consensus": pred.consensus.model_dump(),
        "ranking": [r.model_dump() for r in pred.ranking[:4]],
        "feature_fit_for_consensus_crop": [f.model_dump() for f in pred.fit],
        "warnings": pred.warnings,
    }, indent=1)


def rule_based_advice(reg: ModelRegistry, pred: PredictResponse, kb: KnowledgeBase) -> Advice:
    crop = pred.consensus.crop
    ok = [f for f in pred.fit if f.status == "ok"]
    off = [f for f in pred.fit if f.status != "ok"]
    u = lambda f: f" {UNITS[f]}" if UNITS[f] else ""
    why = [f"{f.feature} = {f.value:g}{u(f.feature)} is inside the typical {f.ideal_low:g}–{f.ideal_high:g} band for {crop}."
           for f in ok] or ["None of the inputs sits inside the typical band for this crop."]
    notes = [d for d in kb.crop_docs(crop) if d.metadata["kind"] == "note"]
    if notes:
        why.append(notes[0].page_content)
    watch = list(pred.warnings) + [
        f"{f.feature} = {f.value:g}{u(f.feature)} is {f.status} versus the typical {f.ideal_low:g}–{f.ideal_high:g}."
        for f in off]
    actions = [ACTIONS[(f.feature, f.status)] for f in off if (f.feature, f.status) in ACTIONS] or \
        ["No corrective action needed: all inputs are within the typical band for this crop."]
    alts = []
    for r in pred.ranking[1:3]:
        _, fs = feature_fit(reg, r.crop, pred.inputs.model_dump())
        alts.append(Alternative(crop=r.crop, reason=f"Soft-vote score {r.score:.0%}; {fs:.0%} of inputs inside its typical band."))
    conf = (f"Consensus score {pred.consensus.score:.0%}; "
            f"{'all three models agree' if pred.agreement else 'the models disagree, so verify before committing'}.")
    summary = (f"{crop.capitalize()} is the best match, with {len(ok)} of {len(pred.fit)} inputs inside its typical range"
               f"{' and ' + str(len(off)) + ' to watch' if off else ''}. Confirm with a lab soil test and local agronomist.")
    return Advice(summary=summary, why_it_fits=why, watch_outs=watch or ["No major concerns detected."],
                  soil_actions=actions, alternatives=alts, confidence_note=conf)


def advice_markdown(a: Advice) -> str:
    bl = lambda xs: "\n".join(f"- {x}" for x in xs)
    alt = "\n".join(f"- **{x.crop}**: {x.reason}" for x in a.alternatives) or "- none"
    return (f"### Recommendation\n{a.summary}\n\n### Why it fits\n{bl(a.why_it_fits)}\n\n"
            f"### Watch-outs\n{bl(a.watch_outs)}\n\n### Soil actions\n{bl(a.soil_actions)}\n\n"
            f"### Alternatives\n{alt}\n\n*{a.confidence_note}*")


class Advisor:
    def __init__(self, reg: ModelRegistry, kb: KnowledgeBase):
        self.reg, self.kb = reg, kb

    def _inputs(self, pred: PredictResponse) -> tuple[dict, list]:
        docs = self.kb.context_for(pred.consensus.crop, _query_from(pred))
        ctx = "\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)
        return {"prediction": _prediction_json(pred), "context": ctx}, docs

    async def advise(self, pred: PredictResponse) -> AdviceResult:
        llm = get_chat_model()
        values, docs = self._inputs(pred)
        sources = [d.metadata["source"] for d in docs]
        if llm is not None:
            try:
                chain = PROMPT.partial(task=STRUCTURED_TASK) | structured(llm, Advice)
                advice = await chain.ainvoke(values)
                if isinstance(advice, dict):
                    advice = Advice(**advice)
                return AdviceResult(prediction=pred, advice=advice, sources=sources, generated_by=llm_label())
            except Exception as exc:
                log.warning("LLM advice failed (%s) -> rule-based fallback", exc)
                return AdviceResult(prediction=pred, advice=rule_based_advice(self.reg, pred, self.kb),
                                    sources=sources, generated_by="rule-based (LLM call failed)")
        return AdviceResult(prediction=pred, advice=rule_based_advice(self.reg, pred, self.kb),
                            sources=sources, generated_by=llm_label())

    async def stream(self, pred: PredictResponse) -> AsyncIterator[str]:
        llm = get_chat_model()
        values, _ = self._inputs(pred)
        if llm is not None:
            try:
                chain = PROMPT.partial(task=NARRATIVE_TASK) | llm | StrOutputParser()
                async for tok in chain.astream(values):
                    if tok:
                        yield tok
                return
            except Exception as exc:
                log.warning("LLM stream failed (%s) -> rule-based fallback", exc)
                yield "_(LLM unavailable, showing rule-based advice)_\n\n"
        text = advice_markdown(rule_based_advice(self.reg, pred, self.kb))
        for i in range(0, len(text), 24):   # chunked so the UI behaves the same offline
            yield text[i:i + 24]
