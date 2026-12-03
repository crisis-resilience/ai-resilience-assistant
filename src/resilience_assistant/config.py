from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


def _default_content_dir() -> Path:
    env_dir = os.getenv("CONTENT_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    # Default relative to repo root
    return Path(__file__).resolve().parents[2] / "content"


@dataclass
class Settings:
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    default_language: str = field(default_factory=lambda: os.getenv("DEFAULT_LANGUAGE", "tr"))
    content_dir: Path = field(default_factory=_default_content_dir)

    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "heuristic"))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "ollama"))
    llm_model_name: str = field(default_factory=lambda: os.getenv("LLM_MODEL_NAME", "qwen2.5:14b"))
    llm_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "30")))
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2")))

    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    audit_log_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "AUDIT_LOG_PATH",
                str(Path(__file__).resolve().parents[2] / "logs" / "model_audit.jsonl"),
            )
        )
    )

    chatwoot_base_url: str = field(default_factory=lambda: os.getenv("CHATWOOT_BASE_URL", "http://localhost:3000"))
    chatwoot_api_token: str = field(default_factory=lambda: os.getenv("CHATWOOT_API_ACCESS_TOKEN", ""))
    chatwoot_account_id: int = field(default_factory=lambda: int(os.getenv("CHATWOOT_ACCOUNT_ID", "1")))
    chatwoot_webhook_secret: str = field(default_factory=lambda: os.getenv("CHATWOOT_WEBHOOK_SECRET", ""))


class ContentLibrary:
    """Loads staff-editable YAML prompts, action-card templates and hazard registries."""

    def __init__(self, content_dir: Path | None = None) -> None:
        self.content_dir = content_dir or _default_content_dir()
        self._questions: dict[str, dict[str, Any]] = {}
        self._templates: list[dict[str, Any]] = []
        self._hazard_registry: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        for lang in ("en", "tr"):
            q_path = self.content_dir / "questions" / f"intake_{lang}.yaml"
            if q_path.exists():
                self._questions[lang] = yaml.safe_load(q_path.read_text(encoding="utf-8"))

        t_path = self.content_dir / "action_cards" / "templates.yaml"
        if t_path.exists():
            data = yaml.safe_load(t_path.read_text(encoding="utf-8"))
            self._templates = data.get("templates", [])

        h_path = self.content_dir / "hazards" / "turkiye_registry.yaml"
        if h_path.exists():
            self._hazard_registry = yaml.safe_load(h_path.read_text(encoding="utf-8"))

    def questions(self, lang: str = "tr") -> dict[str, Any]:
        return self._questions.get(lang) or self._questions["en"]

    @property
    def templates(self) -> list[dict[str, Any]]:
        return list(self._templates)

    @property
    def hazard_registry(self) -> dict[str, Any]:
        return dict(self._hazard_registry)
