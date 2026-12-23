"""Tool-calling agent (LangChain `create_agent` on LangGraph) with per-session memory.

Tools give the LLM grounded access to the trained models, the knowledge base, the synthetic data
generator and the test suite - it never has to guess numbers.
Without an LLM, `offline_chat` still answers by parsing the message and running the models.
"""
from __future__ import annotations

import json
import logging
import uuid

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from app.ai import scenarios as scen
from app.ai.knowledge import KnowledgeBase
from app.ai.llm import get_chat_model, llm_label
from app.ai.parser import parse_text
from app.core.constants import FEATURES
from app.schemas import ChatResponse, SoilInput
from app.services import testing
from app.services.predict import predict_one
from app.services.registry import ModelRegistry

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the assistant of a crop-recommendation app. Help farmers and students choose crops and "
    "understand the models. ALWAYS use tools for numbers: predict_crop for recommendations, "
    "crop_profile for a crop's typical conditions, search_agronomy_knowledge for guidance, "
    "generate_test_scenarios / data_quality_report for synthetic-data testing questions. "
    "If a measurement is missing, ask for it instead of guessing. Never invent doses, yields or prices. "
    "Keep answers short and mention that a local agronomist/soil test should confirm important decisions."
)


def build_tools(reg: ModelRegistry, kb: KnowledgeBase) -> list:
    @tool
    def predict_crop(N: float, P: float, K: float, temperature: float, humidity: float,
                     ph: float, rainfall: float) -> str:
        """Recommend a crop. N,P,K in kg/ha (N 0-140, P 5-145, K 5-205), temperature °C (8-43),
        humidity % (20-100), ph (3.5-9.5), rainfall mm (20-300)."""
        try:
            soil = SoilInput(N=N, P=P, K=K, temperature=temperature, humidity=humidity, ph=ph, rainfall=rainfall)
        except ValidationError as e:
            return "INVALID INPUT: " + "; ".join(f"{x['loc'][0]}: {x['msg']}" for x in e.errors())
        p = predict_one(reg, soil)
        return json.dumps({
            "consensus": p.consensus.model_dump(), "top5": [r.model_dump() for r in p.ranking],
            "models": {m.model: {"crop": m.crop, "confidence": m.confidence} for m in p.models},
            "models_agree": p.agreement, "fit_score": p.fit_score,
            "features_outside_typical_band": [f"{f.feature} is {f.status} (typical {f.ideal_low}-{f.ideal_high})"
                                              for f in p.fit if f.status != "ok"],
            "warnings": p.warnings})

    @tool
    def crop_profile(crop: str) -> str:
        """Typical (10th-90th percentile) growing conditions for a crop from the training data."""
        crop = crop.strip().lower()
        if crop not in reg.profiles:
            return f"Unknown crop. Available: {', '.join(reg.crops)}"
        return "\n".join(d.page_content for d in kb.crop_docs(crop))

    @tool
    def search_agronomy_knowledge(query: str) -> str:
        """Search the agronomy notes (soil pH, nutrient deficiencies, rainfall, disease, limits of ML)."""
        docs = kb.search(query)
        return "\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs) or "No matching notes."

    @tool
    async def generate_test_scenarios(crop: str, n: int = 5) -> str:
        """Create synthetic test scenarios for a crop and run all three models on them."""
        crop = crop.strip().lower()
        if crop not in reg.profiles:
            return f"Unknown crop. Available: {', '.join(reg.crops)}"
        sc, by, dropped = await scen.generate_scenarios(reg, crop, max(1, min(int(n), 10)))
        res = testing.run_scenarios(reg, sc)
        return json.dumps({"generated_by": by, "dropped_invalid": dropped,
                           "summary": testing.summarize_scenarios(res),
                           "cases": [{"description": r.scenario.description, "consensus": r.consensus,
                                      "agree": r.all_models_agree, "matches_expected": r.matches_expected}
                                     for r in res]})

    @tool
    def data_quality_report() -> str:
        """Run the synthetic-data test suite (fidelity, TSTR utility, robustness) and return pass/fail checks."""
        rep = testing.full_report(reg)
        return json.dumps({"all_passed": rep["passed"],
                           "checks": [{k: c[k] for k in ("name", "value", "threshold", "passed")} for c in rep["checks"]]})

    return [predict_crop, crop_profile, search_agronomy_knowledge, generate_test_scenarios, data_quality_report]


class ChatService:
    def __init__(self, reg: ModelRegistry, kb: KnowledgeBase):
        self.reg, self.kb = reg, kb
        self._agent = None
        self._agent_llm = None
        self._memory = MemorySaver()

    def _get_agent(self):
        llm = get_chat_model()
        if llm is None:
            return None
        if self._agent is None or self._agent_llm is not llm:
            self._agent = create_agent(llm, build_tools(self.reg, self.kb),
                                       system_prompt=SYSTEM_PROMPT, checkpointer=self._memory)
            self._agent_llm = llm
        return self._agent

    async def chat(self, message: str, session_id: str | None) -> ChatResponse:
        sid = session_id or uuid.uuid4().hex[:12]
        agent = self._get_agent()
        if agent is None:
            return await self._offline(message, sid)
        try:
            result = await agent.ainvoke({"messages": [HumanMessage(message)]},
                                         config={"configurable": {"thread_id": sid}})
        except Exception as exc:
            log.warning("Agent failed (%s) -> offline chat", exc)
            r = await self._offline(message, sid)
            r.generated_by = "rule-based (LLM call failed)"
            return r
        msgs = result["messages"]
        last_human = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
        tools_used = [tc["name"] for m in msgs[last_human:] if isinstance(m, AIMessage) for tc in m.tool_calls]
        content = msgs[-1].content
        if isinstance(content, list):  # providers that return content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return ChatResponse(reply=content, session_id=sid, tools_used=tools_used, generated_by=llm_label())

    async def _offline(self, message: str, sid: str) -> ChatResponse:
        parsed = await parse_text(message)
        data = parsed.values.model_dump()
        if parsed.missing:
            have = ", ".join(f"{k}={data[k]:g}" for k in FEATURES if data[k] is not None) or "nothing yet"
            reply = (f"I understood: {have}. To recommend a crop I still need: {', '.join(parsed.missing)}. "
                     "(Offline mode: no LLM configured, so I can only parse explicit numbers like “N 90, pH 6.5”.)")
            return ChatResponse(reply=reply, session_id=sid, tools_used=[], generated_by=llm_label())
        if parsed.out_of_range:
            return ChatResponse(reply="These values are outside the supported ranges: " + ", ".join(parsed.out_of_range),
                                session_id=sid, tools_used=[], generated_by=llm_label())
        p = predict_one(self.reg, SoilInput(**data))
        top = ", ".join(f"{r.crop} ({r.score:.0%})" for r in p.ranking[:3])
        reply = (f"Best match: **{p.consensus.crop}** ({p.consensus.score:.0%}). Top 3: {top}. "
                 f"{'All models agree.' if p.agreement else 'Models disagree: ' + ', '.join(m.model + '→' + m.crop for m in p.models) + '.'}"
                 + (" " + " ".join(p.warnings) if p.warnings else ""))
        return ChatResponse(reply=reply, session_id=sid, tools_used=["predict_crop"], generated_by=llm_label())
