from typing import Literal

from pydantic import BaseModel, Field

from app.core.constants import RANGES


def _f(name: str, desc: str):
    lo, hi = RANGES[name]
    return Field(..., ge=lo, le=hi, description=f"{desc} (valid {lo}–{hi})")


class SoilInput(BaseModel):
    N: float = _f("N", "Nitrogen")
    P: float = _f("P", "Phosphorus")
    K: float = _f("K", "Potassium")
    temperature: float = _f("temperature", "Temperature in °C")
    humidity: float = _f("humidity", "Relative humidity in %")
    ph: float = _f("ph", "Soil pH")
    rainfall: float = _f("rainfall", "Rainfall in mm")

    model_config = {"json_schema_extra": {"example": {
        "N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 203}}}


class CropScore(BaseModel):
    crop: str
    score: float


class ModelPrediction(BaseModel):
    model: str
    crop: str
    confidence: float
    top3: list[CropScore]


class FeatureFit(BaseModel):
    feature: str
    value: float
    ideal_low: float
    ideal_high: float
    status: Literal["low", "ok", "high"]
    z: float


class PredictResponse(BaseModel):
    inputs: SoilInput
    models: list[ModelPrediction]
    consensus: CropScore
    ranking: list[CropScore]
    agreement: bool
    fit: list[FeatureFit]
    fit_score: float = Field(description="Share of features inside the crop's typical (p10–p90) band")
    warnings: list[str]


class BatchRequest(BaseModel):
    rows: list[SoilInput] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    results: list[PredictResponse]


# ---------- AI ----------
class Alternative(BaseModel):
    crop: str
    reason: str


class Advice(BaseModel):
    summary: str = Field(description="2-3 sentence plain-language recommendation")
    why_it_fits: list[str] = Field(description="Reasons grounded in the supplied numbers")
    watch_outs: list[str] = Field(description="Risks, model disagreement or out-of-range values")
    soil_actions: list[str] = Field(description="Concrete agronomic actions to close gaps")
    alternatives: list[Alternative]
    confidence_note: str


class AdviceResult(BaseModel):
    prediction: PredictResponse
    advice: Advice
    sources: list[str]
    generated_by: str


class ParsedSoil(BaseModel):
    """Loose model used for extraction; every field optional."""
    N: float | None = Field(None, description="Nitrogen, only if stated")
    P: float | None = Field(None, description="Phosphorus, only if stated")
    K: float | None = Field(None, description="Potassium, only if stated")
    temperature: float | None = Field(None, description="°C, only if stated")
    humidity: float | None = Field(None, description="%, only if stated")
    ph: float | None = Field(None, description="Soil pH, only if stated")
    rainfall: float | None = Field(None, description="mm, only if stated")


class ParseRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000)


class ParseResult(BaseModel):
    values: ParsedSoil
    missing: list[str]
    out_of_range: list[str]
    generated_by: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    tools_used: list[str]
    generated_by: str


class Scenario(BaseModel):
    description: str
    expected_crop: str | None = None
    kind: Literal["typical", "edge", "adversarial"] = "typical"
    inputs: SoilInput


class ScenarioRequest(BaseModel):
    crop: str
    n: int = Field(6, ge=1, le=25)


class ScenarioResult(BaseModel):
    scenario: Scenario
    predictions: dict[str, str]
    consensus: str
    all_models_agree: bool
    matches_expected: bool | None


class ScenarioReport(BaseModel):
    crop: str
    generated_by: str
    dropped_invalid: int
    results: list[ScenarioResult]
    summary: dict[str, float]
