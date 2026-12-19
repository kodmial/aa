"""Supplemental, privacy-safe decision evidence for an interrupted Gate C turn.

The ordinary graph snapshot is only available after delivery. Capture completed
decisions as they happen, without enabling unrestricted model or prompt logs.
This side channel never decides READY/PASS or changes turn/retry budgets.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

from aa.conversation.answer_causality import KNOWN_REASONS, STAGES

RETRIEVAL_LOGGER = "aa.conversation.retrieval_node"
CAUSE_LOGGER = "aa.conversation.answer_causality"
ONE_SHOT_MESSAGE = (
    "one-shot retrieval ready=%s fallback=%s calls=%d elapsed_ms=%.0f "
    "passages=%d tokens=%d"
)
COVERAGE_MESSAGE = "v2 evidence queries=%d pool=%d winners=%d passages=%d tokens=%d coverage=%s"
CAUSE_MESSAGE = "answer failure cause reason=%s stage=%s"
FALLBACKS = frozenset(
    {
        "none",
        "no-genuine-needs",
        "no-model",
        "no-candidates",
        "read-failed",
        "prompt-oversize",
        "pack-oversize",
        "latency-budget",
        "invalid-evidence",
        "invalid-schema",
        "incomplete-needs",
        "uncovered-needs",
        "fastpath-error",
        "local-retrieval-timeout",
    }
)
MAX_EVENTS = 256


def _category(value: object, allowed: frozenset[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "unknown"


def _number(value: object) -> int | float | None:
    if not isinstance(value, (int, float)) or type(value) not in (int, float):
        return None
    if not 0 <= value <= 1_000_000_000 or not math.isfinite(value):
        return None
    return round(value, 3)


def _decision(record: logging.LogRecord) -> dict[str, Any] | None:
    """Parse only known templates. Never format a raw logging record."""
    args = record.args
    if not isinstance(args, tuple):
        return None
    if record.name == RETRIEVAL_LOGGER:
        if record.msg == ONE_SHOT_MESSAGE and len(args) == 6:
            ready, reason, calls, elapsed, passages, tokens = args
            if type(ready) is not bool:
                return None
            return {
                "event": "one-shot",
                "ready": ready,
                "fallback": _category(reason, FALLBACKS),
                "calls": _number(calls),
                "elapsed_ms": _number(elapsed),
                "passages": _number(passages),
                "tokens": _number(tokens),
            }
        if record.msg == COVERAGE_MESSAGE and len(args) == 6:
            return {
                "event": "coverage",
                "mode": _category(
                    getattr(record, "retrieval_mode", None), frozenset({"legacy", "one_shot"})
                ),
                "coverage": _category(args[5], frozenset({"ready", "exhausted", "not_requested"})),
                "calls": _number(getattr(record, "retrieval_llm_call_count", None)),
                "passages": _number(args[3]),
                "tokens": _number(args[4]),
            }
    if record.name == CAUSE_LOGGER and record.msg == CAUSE_MESSAGE and len(args) == 2:
        return {
            "event": "answer-rejection",
            "reason": _category(args[0], KNOWN_REASONS),
            "stage": _category(args[1], frozenset(STAGES)),
        }
    return None


class _DecisionHandler(logging.Handler):
    def __init__(self, stream: TextIO) -> None:
        super().__init__(logging.INFO)
        self.stream = stream
        self.started = time.monotonic()
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if self.count >= MAX_EVENTS:
            return
        try:
            event = _decision(record)
            if event is None:
                return
            self.count += 1
            event["sequence"] = self.count
            event["elapsed_ms_since_probe"] = round((time.monotonic() - self.started) * 1000, 1)
            line = json.dumps(event, sort_keys=True, allow_nan=False)
            self.stream.write(line + "\n")
            self.stream.flush()
            print("Gate C semantic-decision " + line, flush=True)
        except Exception:  # noqa: BLE001 - supplemental evidence must not break the live turn
            # Do not use handleError(): it prints the original record and args.
            return


@contextmanager
def capture_canary_decisions(out_dir: Path) -> Iterator[None]:
    """Capture only the allow-listed records during the bounded real-path probe."""
    # The existing Actions artifact explicitly uploads the attempt-observer
    # directory; keep the supplemental trace there as well.
    observer_dir = out_dir / "attempt-observer"
    observer_dir.mkdir(parents=True, exist_ok=True)
    with (observer_dir / "semantic-decisions.jsonl").open("w", encoding="utf-8") as stream:
        handler = _DecisionHandler(stream)
        saved: list[tuple[logging.Logger, int, bool, bool, list[logging.Handler]]] = []
        try:
            for name in (RETRIEVAL_LOGGER, CAUSE_LOGGER):
                logger = logging.getLogger(name)
                saved.append(
                    (logger, logger.level, logger.propagate, logger.disabled, list(logger.handlers))
                )
                # This is the dedicated canary process. Do not forward arbitrary
                # INFO records to pre-existing handlers or the root logger.
                logger.handlers = [handler]
                logger.propagate = False
                logger.disabled = False
                logger.setLevel(logging.INFO)
            yield
        finally:
            for logger, level, propagate, disabled, handlers in reversed(saved):
                logger.handlers = handlers
                logger.propagate = propagate
                logger.disabled = disabled
                logger.setLevel(level)
            handler.close()
