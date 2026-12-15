
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_list(name: str) -> list[str]:
    raw = os.environ.get(name, "")
    return [part.strip() for part in raw.split(",") if part.strip()]


@dataclass
class Settings:
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'triage.db').as_posix()}"
    model_path: Path = ROOT / "models" / "classifier.joblib"
    rules_path: Path = ROOT / "config" / "rules.yaml"
    teams_path: Path = ROOT / "config" / "teams.yaml"
    github_secret: str | None = None
    webhook_urls: list[str] = field(default_factory=list)
    webhook_max_attempts: int = 4
    webhook_backoff_seconds: float = 1.0
    llm_provider: str = "none"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    dedup_threshold: float = 0.6
    semantic_threshold: float = 0.7
    use_embeddings: bool = True
    sla_sweep_seconds: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        env = os.environ
        if env.get("TRIAGE_DATABASE_URL"):
            s.database_url = env["TRIAGE_DATABASE_URL"]
        if env.get("TRIAGE_MODEL_PATH"):
            s.model_path = Path(env["TRIAGE_MODEL_PATH"])
        if env.get("TRIAGE_RULES_PATH"):
            s.rules_path = Path(env["TRIAGE_RULES_PATH"])
        if env.get("TRIAGE_TEAMS_PATH"):
            s.teams_path = Path(env["TRIAGE_TEAMS_PATH"])
        s.github_secret = env.get("TRIAGE_GITHUB_SECRET") or None
        s.webhook_urls = _env_list("TRIAGE_WEBHOOK_URLS")
        s.llm_provider = env.get("TRIAGE_LLM_PROVIDER", "none").lower()
        s.llm_model = env.get("TRIAGE_LLM_MODEL") or None
        s.llm_base_url = env.get("TRIAGE_LLM_BASE_URL") or None
        s.llm_api_key = env.get("TRIAGE_LLM_API_KEY") or None
        if env.get("TRIAGE_DEDUP_THRESHOLD"):
            s.dedup_threshold = float(env["TRIAGE_DEDUP_THRESHOLD"])
        if env.get("TRIAGE_SEMANTIC_THRESHOLD"):
            s.semantic_threshold = float(env["TRIAGE_SEMANTIC_THRESHOLD"])
        if env.get("TRIAGE_EMBEDDINGS", "").lower() in ("0", "false", "no", "off"):
            s.use_embeddings = False
        if env.get("TRIAGE_SLA_SWEEP_SECONDS"):
            s.sla_sweep_seconds = int(env["TRIAGE_SLA_SWEEP_SECONDS"])
        return s


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
