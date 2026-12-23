import pytest


def test_advice_rule_based(client, soil):
    j = client.post("/api/v1/advice", json=soil).json()
    assert j["generated_by"].startswith("rule-based")
    assert j["advice"]["summary"] and j["sources"]
    assert any("dataset:rice" == s for s in j["sources"])


def test_advice_flags_off_band_feature(client, soil):
    j = client.post("/api/v1/advice", json={**soil, "ph": 4.0}).json()
    text = " ".join(j["advice"]["watch_outs"] + j["advice"]["soil_actions"]).lower()
    assert "ph" in text


def test_stream_sse(client, soil):
    r = client.post("/api/v1/advice/stream", json=soil)
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "event: done" in r.text and r.text.count("data:") > 3


@pytest.mark.parametrize("text,expected", [
    ("nitrogen 90, P 42, K 43, 21°C, 82% humidity, pH 6.5, 203 mm rainfall",
     dict(N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)),
    ("N=60 P=55 K=44 temperature: 23.5 humidity=82 ph=6.0 rainfall=230",
     dict(N=60, P=55, K=44, temperature=23.5, humidity=82, ph=6.0, rainfall=230)),
    ("Nitrogen is 120 and pH is 5.5", dict(N=120, ph=5.5)),
])
def test_regex_parser(client, text, expected):
    j = client.post("/api/v1/parse", json={"text": text}).json()
    for k, v in expected.items():
        assert j["values"][k] == v
    assert j["generated_by"].startswith("regex")


def test_parser_flags_out_of_range_and_missing(client):
    j = client.post("/api/v1/parse", json={"text": "ph 12 and nitrogen 50"}).json()
    assert j["out_of_range"] == ["ph"] and "P" in j["missing"]


def test_chat_offline_asks_for_missing_then_predicts(client):
    j = client.post("/api/v1/chat", json={"message": "N 90 P 42"}).json()
    assert j["tools_used"] == [] and "still need" in j["reply"]
    j = client.post("/api/v1/chat", json={"message": "N 90, P 42, K 43, temperature 21, humidity 82, pH 6.5, rainfall 203"}).json()
    assert j["tools_used"] == ["predict_crop"] and "rice" in j["reply"]


def test_scenarios_offline(client):
    j = client.post("/api/v1/testing/scenarios", json={"crop": "chickpea", "n": 8}).json()
    assert len(j["results"]) == 8 and j["dropped_invalid"] == 0
    assert j["summary"]["expected_match_rate"] >= 0.5
    assert client.post("/api/v1/testing/scenarios", json={"crop": "x", "n": 3}).status_code == 404


def test_full_test_report(client):
    j = client.get("/api/v1/testing/report").json()
    assert j["passed"], [c for c in j["checks"] if not c["passed"]]
    assert set(j["fidelity"]["features"]) == {"N", "P", "K", "temperature", "humidity", "ph", "rainfall"}
