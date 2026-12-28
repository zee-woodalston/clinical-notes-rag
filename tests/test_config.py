from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REPO_ROOT, make_settings
from notesrag.config import ConfigError, load_settings

CONFIG = REPO_ROOT / "config" / "pipeline.yaml"


def test_environment_variable_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CNR_N_PATIENTS", "123")
    assert load_settings(CONFIG).generator.n_patients == 123


def test_non_local_environment_requires_a_real_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CNR_ENV", "production")
    with pytest.raises(ConfigError, match="CNR_DEID_SECRET"):
        load_settings(CONFIG)
    monkeypatch.setenv("CNR_DEID_SECRET", "a-long-enough-secret-value")
    settings = load_settings(CONFIG)
    assert "a-long-enough" not in settings.model_dump_json()  # never printed


def test_invalid_config_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "missing.yaml")
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(CONFIG.read_text() + "\nsurprise: 1\n")
    with pytest.raises(ConfigError, match="surprise"):
        load_settings(unknown)
    unset = tmp_path / "unset.yaml"
    unset.write_text("project_name: ${CNR_DOES_NOT_EXIST}\n")
    with pytest.raises(ConfigError, match="CNR_DOES_NOT_EXIST"):
        load_settings(unset)


@pytest.mark.parametrize(
    "deid", [{"dev_hospital": "summit"}, {"onboarding_notes": [25, 10]}, {"train_hospitals": []}]
)
def test_deid_splits_are_validated(tmp_path: Path, deid: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        make_settings(tmp_path, deid=deid)
