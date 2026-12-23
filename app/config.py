"""Central configuration. Every value can be overridden with an environment variable or a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Crop Recommendation AI"
    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"

    # --- ML / synthetic data ---
    random_state: int = 42
    synth_factor: float = 1.2          # synthetic rows per real training row (per class)
    auto_train: bool = True            # train on startup if artifacts are missing

    # --- LLM (LangChain) ---
    # auto -> anthropic if ANTHROPIC_API_KEY, else openai if OPENAI_API_KEY, else offline
    llm_provider: str = "auto"         # auto | anthropic | openai | groq | gemini | ollama | none
    llm_temperature: float = 0.2
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    groq_api_key: str | None = None       # free tier: https://console.groq.com
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str | None = None     # free tier: https://aistudio.google.com/apikey
    gemini_model: str = "gemini-2.5-flash"
    ollama_model: str = "llama3.1"
    embeddings_provider: str = "auto"  # auto | openai | tfidf

    # --- API ---
    admin_api_key: str | None = None   # enables POST /api/v1/admin/retrain when set
    cors_origins: list[str] = ["*"]

    @field_validator("openai_api_key", "anthropic_api_key", "groq_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _ignore_placeholder_keys(cls, v):
        """Blank or placeholder values like sk-xxxxxxxx count as 'no key'; stray spaces are stripped."""
        if isinstance(v, str):
            v = v.strip().strip("\"'")
            if not v or "xxxx" in v.lower():
                return None
        return v

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
        # .env file takes priority over OS environment variables (avoids stale/placeholder keys)
        return (init_settings, dotenv_settings, env_settings, file_secret_settings)


@lru_cache
def get_settings() -> Settings:
    return Settings()