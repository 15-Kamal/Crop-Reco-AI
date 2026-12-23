from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from app.core.constants import RANGES, UNITS
from app.deps import get_registry
from app.schemas import BatchRequest, BatchResponse, PredictResponse, SoilInput
from app.services.predict import predict_frame, predict_one
from app.services.registry import ModelRegistry

router = APIRouter(prefix="/api/v1", tags=["prediction"])


@router.post("/predict", response_model=PredictResponse, summary="Recommend a crop with 3 models + consensus")
async def predict(soil: SoilInput, reg: ModelRegistry = Depends(get_registry)):
    return await run_in_threadpool(predict_one, reg, soil)


@router.post("/predict/batch", response_model=BatchResponse, summary="Predict up to 500 rows at once")
async def predict_batch(body: BatchRequest, reg: ModelRegistry = Depends(get_registry)):
    return BatchResponse(results=await run_in_threadpool(predict_frame, reg, body.rows))


@router.get("/crops", summary="Supported crops and their typical growing conditions")
async def crops(reg: ModelRegistry = Depends(get_registry)):
    return {"crops": reg.crops, "profiles": reg.profiles,
            "ranges": {k: {"min": v[0], "max": v[1], "unit": UNITS[k]} for k, v in RANGES.items()}}


@router.get("/metrics", summary="Accuracy/F1 of the real, synthetic and hybrid models on the real test split")
async def metrics(reg: ModelRegistry = Depends(get_registry)):
    return reg.metrics


@router.post("/synthetic/generate", summary="Generate synthetic rows for one crop")
async def synthetic(crop: str, n: int = Query(10, ge=1, le=1000), seed: int | None = None,
                    reg: ModelRegistry = Depends(get_registry)):
    import numpy as np
    if crop not in reg.profiles:
        raise HTTPException(404, f"Unknown crop '{crop}'. Available: {', '.join(reg.crops)}")
    df = reg.generator.sample(crop, n, np.random.default_rng(seed))
    return {"crop": crop, "n": n, "rows": df.to_dict(orient="records")}
