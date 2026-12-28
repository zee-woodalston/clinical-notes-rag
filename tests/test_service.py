"""The running system: question redaction, audit log, API and quality gates."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import make_settings
from notesrag import cli
from notesrag.api import create_app
from notesrag.config import ConfigError, Settings
from notesrag.logging_utils import JsonFormatter, configure_logging
from notesrag.pipeline import GateError, evaluate_step
from notesrag.rag.service import NotesService, UnknownPatientError, redact_question

QUESTION = "Who does the patient live with?"


def test_question_is_redacted_before_search(service: NotesService) -> None:
    redacted = redact_question(
        "Why did Thaddeus Okonkwo stop Lisinopril on 3/4/2023, MRN 12345678?",
        service.deidentifier,
        service.index,
    )
    assert "Thaddeus" not in redacted and "Okonkwo" not in redacted
    assert "3/4/2023" not in redacted and "12345678" not in redacted
    assert "Lisinopril" in redacted


def test_ask_answers_with_citation_and_audits_without_text(service: NotesService) -> None:
    patient = service.index.patients()[0]
    result = service.ask(patient, QUESTION)
    assert not result.answer.abstained and "Lives with" in result.answer.citations[0].quote
    log = service.settings.paths.audit_log.read_text()
    record = json.loads(log.splitlines()[-1])
    assert record["request_id"] == result.request_id and record["outcome"] == "answered"
    assert record["cited_notes"] == [result.answer.citations[0].note_id]
    assert "live with" not in log.lower()
    with pytest.raises(UnknownPatientError):
        service.ask("patient-unknown", QUESTION)


def test_api(service: NotesService, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CNR_API_KEY", "test-key")
    client = TestClient(create_app(service.settings, service))
    body = {"patient_id": service.index.patients()[0], "question": QUESTION}
    headers = {"X-API-Key": "test-key"}
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.post("/v1/ask", json=body).status_code == 401
    assert client.post("/v1/ask", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    ok = client.post("/v1/ask", json=body, headers=headers)
    assert ok.status_code == 200 and ok.json()["citations"]
    missing = client.post("/v1/ask", json=body | {"patient_id": "nobody"}, headers=headers)
    assert missing.status_code == 404
    assert client.post("/v1/ask", json=body | {"question": ""}, headers=headers).status_code == 422


def test_api_requires_a_key_outside_local(
    service: NotesService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CNR_API_KEY", raising=False)
    secret = {"secret": "a-long-enough-secret-value"}
    settings = make_settings(tmp_path, deid=secret).model_copy(update={"environment": "production"})
    with pytest.raises(ConfigError, match="CNR_API_KEY"):
        create_app(settings, service)


@pytest.mark.slow
def test_evaluation_writes_report_and_enforces_gates(built: Settings, tmp_path: Path) -> None:
    shutil.copytree(built.paths.data_dir, tmp_path / "data")
    shutil.copytree(built.paths.artifacts_dir, tmp_path / "artifacts")
    relaxed = dict.fromkeys(built.gates.model_dump(), 0.0)
    evaluate_step(make_settings(tmp_path, gates=relaxed))
    metrics = json.loads((tmp_path / "artifacts" / "metrics.json").read_text())
    assert metrics["rag"]["answers"]["precision_when_answering"]["rate"] > 0.7
    assert metrics["rag"]["answers"]["abstention_recall"]["rate"] > 0.8
    ablation = metrics["rag"]["ablation"]
    assert ablation["Hybrid + expansion"]["all"]["recall"] > ablation["Hybrid"]["all"]["recall"]

    strict = relaxed | {"min_answer_accuracy": 1.0}
    with pytest.raises(GateError, match="Answer accuracy"):
        evaluate_step(make_settings(tmp_path, gates=strict))
    assert "FAIL" in (tmp_path / "artifacts" / "evaluation_report.md").read_text()


def test_cli(
    built: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CNR_DATA_DIR", str(built.paths.data_dir))
    monkeypatch.setenv("CNR_ARTIFACTS_DIR", str(built.paths.artifacts_dir))
    assert cli.main(["show-config"]) == 0
    assert "local-demo-only" not in capsys.readouterr().out
    assert cli.main(["index"]) == 0
    assert cli.main(["patients", "--limit", "1"]) == 0
    patient = capsys.readouterr().out.strip()
    assert cli.main(["ask", QUESTION, "--patient", patient]) == 0
    assert "Lives with" in capsys.readouterr().out
    assert cli.main(["ask", QUESTION, "--patient", "nobody"]) == 1
    assert cli.main(["--config", "does/not/exist.yaml", "run"]) == 2
    monkeypatch.setenv("CNR_ARTIFACTS_DIR", "does/not/exist")
    assert cli.main(["patients"]) == 1


def test_json_logs(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    import logging  # noqa: PLC0415

    assert isinstance(logging.getLogger().handlers[0].formatter, JsonFormatter)
    logging.getLogger("x").info("hello", extra={"notes": 3})
    assert json.loads(capsys.readouterr().err)["notes"] == 3
