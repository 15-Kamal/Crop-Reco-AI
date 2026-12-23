import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.ai.advisor import Advisor
from app.ai.agent import ChatService
from app.ai.knowledge import KnowledgeBase
from app.ai.llm import llm_label
from app.config import get_settings
from app.deps import get_registry
from app.routers import ai, predict, testing
from app.services.registry import ModelRegistry

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).parent / "static"


def build_state(app: FastAPI, settings) -> None:
    reg = ModelRegistry(settings).load()
    kb = KnowledgeBase(reg.profiles, settings)
    app.state.registry, app.state.kb = reg, kb
    app.state.advisor = Advisor(reg, kb)
    app.state.chat = ChatService(reg, kb)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(build_state, app, get_settings())
    logging.getLogger(__name__).info("Ready. AI backend: %s", llm_label())
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title=s.app_name, version="2.0.0", lifespan=lifespan,
        description="Crop recommendation with real / synthetic / hybrid models, synthetic-data testing, "
                    "and LangChain-powered advice, RAG, extraction and agents.")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.include_router(predict.router)
    app.include_router(ai.router)
    app.include_router(testing.router)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health", tags=["ops"])
    async def health(reg: ModelRegistry = Depends(get_registry)):
        return {"status": "ok", "models": list(reg.models), "crops": len(reg.crops), "ai_backend": llm_label()}

    @app.post("/api/v1/admin/retrain", tags=["ops"], summary="Retrain all models (needs ADMIN_API_KEY)")
    async def retrain(x_api_key: str | None = Header(None), reg: ModelRegistry = Depends(get_registry)):
        if not s.admin_api_key:
            raise HTTPException(403, "Retraining is disabled: set ADMIN_API_KEY to enable it.")
        if not x_api_key or not secrets.compare_digest(x_api_key, s.admin_api_key):
            raise HTTPException(401, "Invalid API key.")
        metrics = await run_in_threadpool(reg.retrain)
        app.state.kb = KnowledgeBase(reg.profiles, s)
        app.state.advisor = Advisor(reg, app.state.kb)
        app.state.chat = ChatService(reg, app.state.kb)
        return metrics

    return app


app = create_app()
