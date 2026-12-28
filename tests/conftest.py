from __future__ import annotations

from pathlib import Path

import pytest

from notesrag.config import Settings, load_settings
from notesrag.pipeline import deid_step, generate_step, index_step
from notesrag.rag.service import NotesService

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_settings(root: Path, **sections: dict[str, object]) -> Settings:
    """Repository config with a small population, outputs under ``root`` and overrides."""
    data = load_settings(REPO_ROOT / "config" / "pipeline.yaml").model_dump()
    data["paths"] = {"data_dir": root / "data", "artifacts_dir": root / "artifacts"}
    data["generator"] |= {"seed": 7, "n_patients": 80}
    data["deid"] |= {"onboarding_notes": [0, 15]}
    for name, values in sections.items():
        data[name] |= values
    return Settings.model_validate(data)


@pytest.fixture(scope="session")
def built(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Settings whose generate, deid and index steps have already run once."""
    settings = make_settings(tmp_path_factory.mktemp("pipeline"))
    generate_step(settings)
    deid_step(settings)
    index_step(settings)
    return settings


@pytest.fixture(scope="session")
def service(built: Settings) -> NotesService:
    return NotesService.from_artifacts(built)
