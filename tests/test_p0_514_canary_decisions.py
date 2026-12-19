"""Interrupted-turn decision evidence: closed categories, no raw text."""

import contextlib
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path
from typing import Any

from aa.conversation.answer_causality import AnswerFailureCause, attach_answer_failure_cause
from aa.qualification.canary_decisions import (
    CAUSE_LOGGER,
    COVERAGE_MESSAGE,
    ONE_SHOT_MESSAGE,
    RETRIEVAL_LOGGER,
    capture_canary_decisions,
)


class CanaryDecisionTests(unittest.TestCase):
    def test_decisions_survive_timeout_without_text_or_handler_leak(self) -> None:
        retrieval = logging.getLogger(RETRIEVAL_LOGGER)
        cause = logging.getLogger(CAUSE_LOGGER)
        state = [
            (logger.level, logger.propagate, list(logger.handlers))
            for logger in (retrieval, cause)
        ]
        secret = "PRIVATE_PROMPT_OR_SESSION_SENTINEL"
        telemetry: dict[str, Any] = {}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (
                self.assertRaises(TimeoutError),
                contextlib.redirect_stdout(output),
                capture_canary_decisions(path),
            ):
                retrieval.info("raw prompt: %s", secret)
                retrieval.info(ONE_SHOT_MESSAGE, False, "invalid-evidence", 1, 25.0, 0, 0)
                retrieval.info(
                    COVERAGE_MESSAGE,
                    1,
                    2,
                    3,
                    4,
                    500,
                    "exhausted",
                    extra={
                        "retrieval_mode": "legacy",
                        "retrieval_llm_call_count": 4,
                        "private": secret,
                    },
                )
                attach_answer_failure_cause(
                    telemetry,
                    AnswerFailureCause.bounded(
                        "verdict-unsupported",
                        "verification",
                        "verification",
                        detail=secret,
                        causality_id=secret,
                    ),
                )
                retrieval.info(ONE_SHOT_MESSAGE, False, secret, secret, float("nan"), 0, 0)
                raise TimeoutError

            self.assertEqual(
                [
                    (logger.level, logger.propagate, list(logger.handlers))
                    for logger in (retrieval, cause)
                ],
                state,
            )
            evidence = path / "attempt-observer" / "semantic-decisions.jsonl"
            raw = evidence.read_text(encoding="utf-8")
        events = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(
            [item["event"] for item in events],
            ["one-shot", "coverage", "answer-rejection", "one-shot"],
        )
        self.assertEqual(events[0]["fallback"], "invalid-evidence")
        self.assertEqual(events[1]["coverage"], "exhausted")
        self.assertEqual(events[1]["calls"], 4)
        self.assertEqual(events[2]["reason"], "verdict-unsupported")
        self.assertEqual(events[3]["fallback"], "unknown")
        self.assertIsNone(events[3]["calls"])
        self.assertIsNone(events[3]["elapsed_ms"])
        self.assertNotIn(secret, raw)
        self.assertNotIn(secret, output.getvalue())
        self.assertEqual(telemetry["answer_failure_cause"]["reason"], "verdict-unsupported")

    def test_capture_starts_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()), capture_canary_decisions(path):
                logging.getLogger(RETRIEVAL_LOGGER).info(
                    ONE_SHOT_MESSAGE,
                    True,
                    "none",
                    1,
                    12.0,
                    1,
                    123,
                )
            with capture_canary_decisions(path):
                pass
            evidence = path / "attempt-observer" / "semantic-decisions.jsonl"
            self.assertEqual(evidence.read_text(encoding="utf-8"), "")
