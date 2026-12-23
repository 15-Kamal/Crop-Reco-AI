import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.ai import parser
from app.ai.advisor import Advisor
from app.ai.agent import ChatService
from app.ai.llm import llm_label
from app.deps import get_advisor, get_chat, get_registry
from app.schemas import (AdviceResult, ChatRequest, ChatResponse, ParseRequest, ParseResult,
                         SoilInput)
from app.services.predict import predict_one
from app.services.registry import ModelRegistry

router = APIRouter(prefix="/api/v1", tags=["ai"])


@router.get("/ai/status", summary="Which LLM backend is active")
async def status():
    return {"backend": llm_label()}


@router.post("/advice", response_model=AdviceResult,
             summary="Prediction + RAG-grounded structured advice (LangChain chain)")
async def advice(soil: SoilInput, reg: ModelRegistry = Depends(get_registry),
                 advisor: Advisor = Depends(get_advisor)):
    return await advisor.advise(predict_one(reg, soil))


@router.post("/advice/stream", summary="Same advice, streamed token-by-token as Server-Sent Events")
async def advice_stream(soil: SoilInput, reg: ModelRegistry = Depends(get_registry),
                        advisor: Advisor = Depends(get_advisor)):
    pred = predict_one(reg, soil)

    async def events():
        async for tok in advisor.stream(pred):
            yield f"data: {json.dumps({'token': tok})}\n\n"
        yield f"event: done\ndata: {json.dumps({'generated_by': llm_label()})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/parse", response_model=ParseResult,
             summary="Turn a free-text field description into the 7 numeric inputs")
async def parse(body: ParseRequest):
    return await parser.parse_text(body.text)


@router.post("/chat", response_model=ChatResponse,
             summary="Tool-calling agent with session memory (offline fallback available)")
async def chat(body: ChatRequest, svc: ChatService = Depends(get_chat)):
    return await svc.chat(body.message, body.session_id)
