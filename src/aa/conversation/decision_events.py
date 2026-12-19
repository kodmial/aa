"""Shared structured log-event contract for semantic-decision evidence.

Production retrieval and answer-causality paths attach a closed, structured
payload to their existing privacy-safe INFO log records. The canary-side
consumer reads those named fields instead of coupling itself to the exact
human-readable log template or positional argument order.
"""

from __future__ import annotations

from typing import Any

RETRIEVAL_LOGGER = "aa.conversation.retrieval_node"
CAUSE_LOGGER = "aa.conversation.answer_causality"
DECISION_EVENT_ATTR = "aa_decision_event"

ONE_SHOT_EVENT = "one-shot"
COVERAGE_EVENT = "coverage"
ANSWER_REJECTION_EVENT = "answer-rejection"

ONE_SHOT_MESSAGE = (
    "one-shot retrieval ready=%s fallback=%s calls=%d elapsed_ms=%.0f passages=%d tokens=%d"
)
COVERAGE_MESSAGE = "v2 evidence queries=%d pool=%d winners=%d passages=%d tokens=%d coverage=%s"
CAUSE_MESSAGE = "answer failure cause reason=%s stage=%s"


def decision_log_extra(event: str, **fields: Any) -> dict[str, dict[str, Any]]:
    """Build logging ``extra`` carrying one structured decision payload."""
    return {DECISION_EVENT_ATTR: {"event": event, **fields}}
