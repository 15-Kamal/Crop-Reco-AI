import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app

SOIL = {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 203}


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    # Force offline mode so tests never touch the network, whatever is in the environment/.env
    import app.ai.llm as llm
    llm.get_chat_model.cache_clear()
    from app.config import get_settings
    s = get_settings()
    s.llm_provider, s.anthropic_api_key, s.openai_api_key = "none", None, None
    llm.get_chat_model.cache_clear()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def soil():
    return dict(SOIL)


@pytest.fixture
def use_llm(monkeypatch):
    """Swap a fake LLM into every module that fetches the chat model."""
    def _use(fake):
        for mod in ("app.ai.advisor", "app.ai.parser", "app.ai.scenarios", "app.ai.agent", "app.ai.llm"):
            monkeypatch.setattr(f"{mod}.get_chat_model", lambda f=fake: f)
        for mod in ("app.ai.advisor", "app.ai.parser", "app.ai.scenarios", "app.ai.agent"):
            monkeypatch.setattr(f"{mod}.llm_label", lambda: "llm:fake")
        return fake
    return _use
