from fastapi import APIRouter, Depends, HTTPException
from starlette.concurrency import run_in_threadpool

from app.ai import scenarios
from app.deps import get_registry
from app.schemas import ScenarioReport, ScenarioRequest
from app.services import testing
from app.services.registry import ModelRegistry

router = APIRouter(prefix="/api/v1/testing", tags=["synthetic-data testing"])


@router.get("/report", summary="Full synthetic-data test suite with pass/fail checks")
async def report(reg: ModelRegistry = Depends(get_registry)):
    return await run_in_threadpool(testing.full_report, reg)


@router.get("/fidelity", summary="Real vs synthetic distribution comparison (KS, correlation drift)")
async def fidelity(reg: ModelRegistry = Depends(get_registry)):
    return await run_in_threadpool(testing.fidelity_report, reg)


@router.get("/robustness", summary="Noise stability, cross-model agreement, corner cases")
async def robustness(noise: float = 0.02, n: int = 300, reg: ModelRegistry = Depends(get_registry)):
    return await run_in_threadpool(testing.robustness_report, reg, n, max(0.0, min(noise, 0.2)))


@router.post("/scenarios", response_model=ScenarioReport,
             summary="Generate scenarios for a crop (LLM if configured, sampler otherwise) and run all models")
async def scenario_run(body: ScenarioRequest, reg: ModelRegistry = Depends(get_registry)):
    crop = body.crop.strip().lower()
    try:
        sc, by, dropped = await scenarios.generate_scenarios(reg, crop, body.n)
    except KeyError:
        raise HTTPException(404, f"Unknown crop '{crop}'. Available: {', '.join(reg.crops)}")
    res = await run_in_threadpool(testing.run_scenarios, reg, sc)
    return ScenarioReport(crop=crop, generated_by=by, dropped_invalid=dropped, results=res,
                          summary=testing.summarize_scenarios(res))
