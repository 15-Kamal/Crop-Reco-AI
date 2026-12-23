"""LLM code paths exercised with a scripted fake model (no network)."""
from langchain_core.messages import AIMessage

from app.ai.knowledge import KnowledgeBase, TfidfRetriever
from app.schemas import Advice, Alternative
from tests.fakes import ScriptedChat

FAKE_ADVICE = Advice(summary="LLM says rice.", why_it_fits=["a"], watch_outs=["b"], soil_actions=["c"],
                     alternatives=[Alternative(crop="jute", reason="r")], confidence_note="n")


def test_structured_advice_via_chain(client, soil, use_llm):
    use_llm(ScriptedChat(structured=FAKE_ADVICE))
    j = client.post("/api/v1/advice", json=soil).json()
    assert j["generated_by"] == "llm:fake" and j["advice"]["summary"] == "LLM says rice."


def test_advice_falls_back_when_llm_errors(client, soil, use_llm):
    use_llm(ScriptedChat(fail=True))
    j = client.post("/api/v1/advice", json=soil).json()
    assert j["generated_by"] == "rule-based (LLM call failed)" and j["advice"]["summary"]


def test_stream_from_llm(client, soil, use_llm):
    use_llm(ScriptedChat(replies=[AIMessage("Plant rice.")]))
    r = client.post("/api/v1/advice/stream", json=soil)
    assert "Plant rice." in r.text


def test_llm_parser(client, use_llm):
    from app.schemas import ParsedSoil
    use_llm(ScriptedChat(structured=ParsedSoil(N=50, temperature=21.0)))
    j = client.post("/api/v1/parse", json={"text": "fifty nitrogen, about 70F"}).json()
    assert j["generated_by"] == "llm:fake" and j["values"]["N"] == 50 and "P" in j["missing"]


def test_llm_scenarios_are_validated(client, use_llm):
    from app.ai.scenarios import RawBatch, RawScenario
    good = dict(N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)
    bad = {**good, "ph": 14}  # LLM hallucinated an impossible pH -> must be dropped, not crash
    use_llm(ScriptedChat(structured=RawBatch(scenarios=[
        RawScenario(description="ok", kind="typical", **good),
        RawScenario(description="bad", kind="edge", **bad),
        RawScenario(description="tricky", kind="adversarial", **good)])))
    j = client.post("/api/v1/testing/scenarios", json={"crop": "rice", "n": 5}).json()
    assert j["generated_by"] == "llm:fake" and j["dropped_invalid"] == 1 and len(j["results"]) == 2
    assert j["results"][1]["scenario"]["expected_crop"] is None  # adversarial has no expected label


def test_agent_calls_tool_and_remembers_session(client, use_llm):
    call = AIMessage(content="", tool_calls=[{"name": "predict_crop", "id": "t1", "args": dict(
        N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)}])
    fake = use_llm(ScriptedChat(replies=[call, AIMessage("Rice is the best match."), AIMessage("Second turn.")]))
    r1 = client.post("/api/v1/chat", json={"message": "what should I grow?"}).json()
    assert r1["tools_used"] == ["predict_crop"] and r1["reply"] == "Rice is the best match."
    r2 = client.post("/api/v1/chat", json={"message": "thanks", "session_id": r1["session_id"]}).json()
    assert r2["session_id"] == r1["session_id"] and r2["reply"] == "Second turn." and r2["tools_used"] == []


def test_agent_tool_rejects_invalid_input(client, use_llm):
    from app.ai.agent import build_tools
    reg, kb = client.app.state.registry, client.app.state.kb
    predict = build_tools(reg, kb)[0]
    out = predict.invoke(dict(N=500, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203))
    assert out.startswith("INVALID INPUT") and "N" in out


def test_agent_failure_falls_back_offline(client, use_llm):
    use_llm(ScriptedChat(fail=True))
    j = client.post("/api/v1/chat", json={"message": "N 90"}).json()
    assert j["generated_by"] == "rule-based (LLM call failed)"


def test_retriever_is_a_langchain_retriever(client):
    kb: KnowledgeBase = client.app.state.kb
    assert isinstance(kb.retriever, TfidfRetriever)
    docs = kb.retriever.invoke("acidic soil low pH lime")
    assert docs and any("pH" in d.page_content for d in docs)
