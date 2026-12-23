from fastapi import Request

from app.ai.advisor import Advisor
from app.ai.agent import ChatService
from app.ai.knowledge import KnowledgeBase
from app.services.registry import ModelRegistry


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def get_kb(request: Request) -> KnowledgeBase:
    return request.app.state.kb


def get_advisor(request: Request) -> Advisor:
    return request.app.state.advisor


def get_chat(request: Request) -> ChatService:
    return request.app.state.chat
