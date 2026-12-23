"""Scripted chat model: lets the tests exercise every LLM code path with no network or API key."""
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class ScriptedChat(BaseChatModel):
    replies: list[Any] = []          # AIMessage objects returned in order by _generate
    structured: Any = None           # object (or callable -> object) returned by with_structured_output chains
    calls: int = 0
    fail: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail:
            raise RuntimeError("boom")
        msg = self.replies[min(self.calls, len(self.replies) - 1)] if self.replies else AIMessage("ok")
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def run(_):
            if self.fail:
                raise RuntimeError("boom")
            return self.structured() if callable(self.structured) else self.structured
        return RunnableLambda(run)
