"""Typed, validated configuration loaded from YAML with environment-variable interpolation.

Values in the YAML file may reference environment variables as ``${VAR}`` or
``${VAR:-default}``. Nothing environment-specific is hardcoded in the code base.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

DEFAULT_CONFIG_PATH = Path("config/pipeline.yaml")
CONFIG_ENV_VAR = "CNR_CONFIG"
DEMO_SECRET = "local-demo-only"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class ConfigError(ValueError):
    """Raised when configuration cannot be loaded or is invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    data_dir: Path
    artifacts_dir: Path

    @property
    def raw_notes(self) -> Path:
        return self.data_dir / "raw" / "notes.jsonl"

    @property
    def questions(self) -> Path:
        return self.data_dir / "raw" / "questions.jsonl"

    @property
    def safe_notes(self) -> Path:
        return self.data_dir / "deid" / "notes.jsonl"

    @property
    def deid_model(self) -> Path:
        return self.artifacts_dir / "deid_model.joblib"

    @property
    def index(self) -> Path:
        return self.artifacts_dir / "index.joblib"

    @property
    def audit_log(self) -> Path:
        return self.data_dir / "audit" / "requests.jsonl"


class GeneratorConfig(_Strict):
    seed: int = 42
    n_patients: int = Field(default=400, ge=40)


class DeidConfig(_Strict):
    train_hospitals: list[str] = Field(min_length=1)
    dev_hospital: str
    test_hospital: str
    heldout_fraction: float = Field(default=0.25, gt=0.0, lt=1.0)
    onboarding_notes: list[int] = Field(min_length=1)
    min_precision: float = Field(default=0.98, gt=0.5, le=1.0)
    secret: SecretStr
    max_shift_days: int = Field(default=365, ge=30)

    @model_validator(mode="after")
    def _check_hospitals(self) -> DeidConfig:
        roles = [*self.train_hospitals, self.dev_hospital, self.test_hospital]
        if len(set(roles)) != len(roles):
            raise ValueError("A hospital can only be one of train, dev or test")
        if sorted(set(self.onboarding_notes)) != self.onboarding_notes:
            raise ValueError("deid.onboarding_notes must be increasing, for example [0, 10, 25]")
        return self


class RetrievalConfig(_Strict):
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    expand_queries: bool = True
    top_k: int = Field(default=5, gt=0, le=50)
    dense_dimensions: int = Field(default=128, gt=1)
    rrf_k: int = Field(default=60, gt=0)


class AnswerConfig(_Strict):
    provider: Literal["extractive", "claude"] = "extractive"
    model: str
    max_tokens: int = Field(default=4000, gt=0)
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)


class GatesConfig(_Strict):
    min_deid_recall: float = Field(ge=0.0, le=1.0)
    min_deid_precision: float = Field(ge=0.0, le=1.0)
    min_clinical_retention: float = Field(ge=0.0, le=1.0)
    min_retrieval_recall: float = Field(ge=0.0, le=1.0)
    min_answer_accuracy: float = Field(ge=0.0, le=1.0)
    min_precision_when_answering: float = Field(ge=0.0, le=1.0)
    min_abstention_recall: float = Field(ge=0.0, le=1.0)


class Settings(_Strict):
    project_name: str
    environment: str = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    paths: PathsConfig
    generator: GeneratorConfig
    deid: DeidConfig
    retrieval: RetrievalConfig
    answer: AnswerConfig
    gates: GatesConfig

    @model_validator(mode="after")
    def _check_secret(self) -> Settings:
        secret = self.deid.secret.get_secret_value()
        if self.environment != "local" and (secret == DEMO_SECRET or len(secret) < 16):
            raise ValueError(
                "CNR_DEID_SECRET must be set to at least 16 characters outside the local "
                "environment: anyone who knows it can reverse the date shift"
            )
        return self


def _interpolate(value: Any) -> Any:
    """Recursively substitute ``${VAR}`` / ``${VAR:-default}`` in strings."""
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            env_value = os.environ.get(name)
            if env_value is not None and env_value != "":
                return env_value
            if default is not None:
                return default
            raise ConfigError(f"Environment variable '{name}' is not set and has no default")

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {key: _interpolate(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item) for item in value]
    return value


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from ``path``, ``$CNR_CONFIG`` or ``config/pipeline.yaml``."""
    config_path = Path(path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {config_path} must contain a mapping at the top level")
    try:
        return Settings.model_validate(_interpolate(raw))
    except ValueError as exc:
        raise ConfigError(f"Invalid configuration in {config_path}: {exc}") from exc
