import pytest

from app.core.constants import FEATURES, RANGES


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and set(j["models"]) == {"real", "synthetic", "hybrid"} and j["crops"] == 22


def test_ui_and_docs_served(client):
    assert client.get("/").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_predict(client, soil):
    j = client.post("/api/v1/predict", json=soil).json()
    assert j["consensus"]["crop"] == "rice"
    assert len(j["models"]) == 3 and len(j["fit"]) == 7
    assert 0 <= j["fit_score"] <= 1
    assert abs(sum(r["score"] for r in j["ranking"]) - 1) < 0.01 or j["ranking"][0]["score"] > 0.5


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("side", [0, 1])
def test_server_side_range_validation(client, soil, feature, side):
    lo, hi = RANGES[feature]
    bad = {**soil, feature: (lo - 1) if side == 0 else (hi + 1)}
    assert client.post("/api/v1/predict", json=bad).status_code == 422


def test_boundaries_are_accepted(client, soil):
    for f in FEATURES:
        for v in RANGES[f]:
            assert client.post("/api/v1/predict", json={**soil, f: v}).status_code == 200


def test_missing_and_non_numeric(client, soil):
    soil.pop("ph")
    assert client.post("/api/v1/predict", json=soil).status_code == 422
    assert client.post("/api/v1/predict", json={**soil, "ph": "acidic"}).status_code == 422


def test_batch(client, soil):
    r = client.post("/api/v1/predict/batch", json={"rows": [soil, {**soil, "N": 10}]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2
    assert client.post("/api/v1/predict/batch", json={"rows": []}).status_code == 422


def test_crops_metrics_synthetic(client):
    assert len(client.get("/api/v1/crops").json()["crops"]) == 22
    m = client.get("/api/v1/metrics").json()["models"]
    assert all(m[k]["accuracy"] > 0.9 for k in ("real", "synthetic", "hybrid"))
    rows = client.post("/api/v1/synthetic/generate", params={"crop": "coffee", "n": 5, "seed": 1}).json()["rows"]
    assert len(rows) == 5 and all(r["label"] == "coffee" for r in rows)
    assert client.post("/api/v1/synthetic/generate", params={"crop": "unicorn"}).status_code == 404


def test_synthetic_rows_respect_ranges(client):
    rows = client.post("/api/v1/synthetic/generate", params={"crop": "rice", "n": 300, "seed": 3}).json()["rows"]
    for r in rows:
        for f in FEATURES:
            assert RANGES[f][0] <= r[f] <= RANGES[f][1]


def test_admin_retrain_disabled_by_default(client):
    assert client.post("/api/v1/admin/retrain").status_code == 403


def test_unusual_input_warns(client, soil):
    odd = {"N": 0, "P": 145, "K": 205, "temperature": 43, "humidity": 20, "ph": 3.5, "rainfall": 300}
    w = client.post("/api/v1/predict", json=odd).json()["warnings"]
    assert w  # either disagreement, low confidence or the OOD warning
