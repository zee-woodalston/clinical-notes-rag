"""Command-line interface: ``cnrag <command>``."""

from __future__ import annotations

import argparse
import logging
import sys

from notesrag import __version__
from notesrag.config import ConfigError, Settings, load_settings
from notesrag.logging_utils import configure_logging
from notesrag.pipeline import STEPS, GateError, evaluate_step, run_steps
from notesrag.rag.index import NoteIndex
from notesrag.rag.service import NotesService, UnknownPatientError

logger = logging.getLogger("notesrag")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cnrag",
        description="De-identify synthetic clinical notes and answer questions about them.",
    )
    parser.add_argument(
        "--config", help="Path to pipeline YAML (default: $CNR_CONFIG or config/pipeline.yaml)"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="Run every step in order")
    for step, text in [
        ("generate", "Generate synthetic notes and evaluation questions"),
        ("deid", "Train the de-identifier and de-identify the notes"),
        ("index", "Build the search index from de-identified notes"),
    ]:
        sub.add_parser(step, help=text)
    evaluate = sub.add_parser("evaluate", help="Score everything and check the quality gates")
    evaluate.add_argument("--limit", type=int, help="Answer only the first N test questions")
    patients = sub.add_parser("patients", help="List pseudonymous patient ids")
    patients.add_argument("--limit", type=int, default=10)
    ask = sub.add_parser("ask", help="Ask a question about one patient")
    ask.add_argument("question")
    ask.add_argument("--patient", required=True, help="Pseudonymous patient id")
    serve = sub.add_parser("serve", help="Start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("show-config", help="Print the resolved configuration")
    return parser


def _ask(settings: Settings, patient_id: str, question: str) -> None:
    result = NotesService.from_artifacts(settings).ask(patient_id, question)
    print(result.answer.text)
    for c in result.answer.citations:
        print(f'  [{c.note_id}, {c.section}, {c.note_date}] "{c.quote}"')


def _dispatch(args: argparse.Namespace, settings: Settings) -> None:
    if args.command == "show-config":
        print(settings.model_dump_json(indent=2))
    elif args.command == "run":
        run_steps(settings)
    elif args.command == "evaluate":
        evaluate_step(settings, limit=args.limit)
    elif args.command in STEPS:
        run_steps(settings, [args.command])
    elif args.command == "patients":
        print("\n".join(NoteIndex.load(settings.paths.index).patients()[: args.limit]))
    elif args.command == "ask":
        _ask(settings, args.patient, args.question)
    elif args.command == "serve":
        import uvicorn  # noqa: PLC0415 - only this command needs the web stack

        from notesrag.api import create_app  # noqa: PLC0415

        uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        configure_logging()
        logger.error("%s", exc)
        return 2
    configure_logging(settings.log_level)
    try:
        _dispatch(args, settings)
    except GateError as exc:
        logger.error("Quality gate failed: %s", exc)
        return 1
    except UnknownPatientError:
        logger.error("Unknown patient id; `cnrag patients` lists valid ones")
        return 1
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
