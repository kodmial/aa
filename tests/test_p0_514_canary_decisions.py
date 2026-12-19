"""Interrupted-turn decision evidence: closed categories, no raw text."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aa.conversation.answer_causality import AnswerFailureCause, attach_answer_failure_cause
from aa.qualification.canary_decisions import (
    CAUSE_LOGGER,
    RETRIEVAL_LOGGER,
    capture_canary_decisions,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record(chunk_id: str, *, text: str) -> Any:
    from aa.retrieval.index import ChunkRecord

    return ChunkRecord(
        chunk_id=chunk_id,
        logical_chunk_id=chunk_id,
        section="chapter-1",
        book="aa-big-book",
        parent="p-" + chunk_id,
        prev=None,
        next=None,
        source_id="ru-fourth-edition-txt",
        source_file="corpus/source/raw-ru/aa-big-book.txt",
        source_sha256="s" * 64,
        char_start=0,
        char_end=len(text),
        text_sha256=_sha(text),
        text=text,
        corpus_version="ru-v1",
    )


def _fake_index(records: list[Any]) -> Any:
    return SimpleNamespace(
        chunks={record.chunk_id: record for record in records},
        metadata={
            "ru_artifact_sha256": "r" * 64,
            "embedding_backend": "hashing",
            "embedding_dim": 64,
        },
        dense=None,
        lexical_conn=None,
        ram_resident=True,
    )


def _fused(chunk_id: str, score: float) -> Any:
    from aa.retrieval.fusion import FusedCandidate

    return FusedCandidate(
        chunk_id=chunk_id,
        fused_score=score,
        lexical_rank=1,
        dense_rank=1,
        lexical_score=score,
        dense_score=score,
    )


def _install_pool(monkeypatch: Any, fused: dict[str, Any]) -> None:
    import aa.retrieval.evidence as evidence_mod

    def _fake_branch(index_arg: Any, queries: list[str], **kwargs: Any) -> Any:
        _ = (index_arg, queries, kwargs)
        return ([], [list(fused)])

    def _fake_fuse(ranked: Any, per_ids: Any, **kwargs: Any) -> Any:
        _ = (ranked, per_ids, kwargs)
        return dict(fused), list(fused)

    monkeypatch.setattr(evidence_mod, "run_branch_searches", _fake_branch)
    monkeypatch.setattr(evidence_mod, "fuse_query_pool", _fake_fuse)


class _ScriptedCoverageModel:
    def __init__(self, marker: str) -> None:
        self._marker = marker

    async def ainvoke_structured(
        self, prompt: str, *, system: str, schema: dict[str, object], retry_count: int = 1
    ) -> dict[str, object]:
        _ = (system, schema, retry_count)
        if "<passages>" in prompt and "<original_request>" in prompt:
            passage_texts: dict[str, str] = {}
            for match in re.finditer(
                r'<passage id="([^"]+)"[^>]*>(.*?)</passage>', prompt, re.DOTALL
            ):
                passage_texts[match.group(1)] = " ".join(match.group(2).split())
            supporting = [pid for pid, body in passage_texts.items() if self._marker in body]
            return {
                "needs": [
                    {
                        "need_id": "need-1",
                        "covered": bool(supporting),
                        "supporting_passage_ids": supporting,
                        "supporting_quote": self._marker if supporting else "",
                        "missing": "" if supporting else "marker absent",
                    }
                ]
            }
        return {
            "selected_chunk_ids": [],
            "need_more_detail": False,
            "followup_queries": [],
        }


def _self_test_ready() -> Any:
    from aa.qualification.gate_c_canary import SelfTestEvidence

    return SelfTestEvidence(
        passed=True,
        snapshot_count=2,
        attempt_start_observed=True,
        trace_observed=True,
        flush_observed=True,
        process_alive_observed=True,
        scenario_correlation_observed=True,
        stage_attempt_stdout_observed=True,
        watchdog_marker_observed=True,
        server_evidence={"state": "supported", "progress_meaning": "none"},
        server_unobserved_verified=True,
        privacy_validated=True,
        orphan_absent=True,
    )


def _logger_state() -> list[tuple[int, bool, bool, list[logging.Handler]]]:
    return [
        (logger.level, logger.propagate, logger.disabled, list(logger.handlers))
        for logger in (
            logging.getLogger(RETRIEVAL_LOGGER),
            logging.getLogger(CAUSE_LOGGER),
        )
    ]


@pytest.mark.asyncio
async def test_run_canary_timeout_keeps_producer_decisions_and_restores_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aa.conversation.model_adapter import (
        clear_omitted_structured_cache,
        clear_primary_circuit,
        reset_llm_http_call_count,
    )
    from aa.conversation.retrieval_node import (
        aretrieve_with_semantic_selection,
        clear_canonical_read_cache,
    )
    from aa.qualification.gate_c_canary import (
        BUDGET_EXPIRED,
        STATUS_INCONCLUSIVE,
        RealPathEvidence,
        run_canary,
    )

    clear_primary_circuit()
    clear_omitted_structured_cache()
    reset_llm_http_call_count()
    clear_canonical_read_cache()
    monkeypatch.setenv("AA_RETRIEVAL_ONE_SHOT_FASTPATH", "true")

    marker = "CANARY_MARKER"
    text = "Вводный контекст разговора. " * 25 + f"BOOK_ANSWER: {marker}."
    record = _record("chapter-1:core", text=text)
    index = _fake_index([record])
    _install_pool(monkeypatch, {record.chunk_id: _fused(record.chunk_id, 50.0)})
    model = _ScriptedCoverageModel(marker)

    secret = "PRIVATE_PROMPT_OR_SESSION_SENTINEL"
    telemetry: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    state_before = _logger_state()
    output = io.StringIO()

    async def ready_self_test(_out: Path, _timeout: float) -> Any:
        return _self_test_ready()

    async def real_path_runner(_out: Path, _budget: float) -> RealPathEvidence:
        retrieval = logging.getLogger(RETRIEVAL_LOGGER)
        retrieval.info("raw prompt: %s", secret)
        pack = await aretrieve_with_semantic_selection(
            index,
            ["разговор о тяге и поддержке"],
            resolved_intent="разговор о тяге и поддержке",
            user_message="как спокойно разобрать тягу",
            selection_model=model,
            information_needs=[{"need_id": "need-1", "text": marker}],
            max_iterations=3,
        )
        metadata.update(dict(pack.retrieval_metadata or {}))
        try:
            await asyncio.sleep(5.0)
        finally:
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
            # A later fallback/terminal cause must not overwrite telemetry or
            # emit a duplicate answer-rejection event.
            attach_answer_failure_cause(
                telemetry,
                AnswerFailureCause.bounded(
                    "verifier-unavailable",
                    "verification",
                    "verification",
                    detail=secret,
                    causality_id=secret,
                ),
            )
        return RealPathEvidence(error="unexpected-completion")

    with contextlib.redirect_stdout(output):
        result = await run_canary(
            main_sha="a" * 40,
            run_id="514",
            out_dir=tmp_path,
            preflight_budget_s=10.0,
            live_probe_budget_s=0.2,
            self_test_runner=ready_self_test,
            real_path_runner=real_path_runner,
        )

    assert result.status == STATUS_INCONCLUSIVE
    assert result.budget_category == BUDGET_EXPIRED
    assert metadata["retrieval_mode"] == "one_shot"
    assert metadata["coverage_status"] == "ready"
    assert _logger_state() == state_before
    assert telemetry["answer_failure_cause"]["reason"] == "verdict-unsupported"

    evidence = tmp_path / "real-path" / "attempt-observer" / "semantic-decisions.jsonl"
    raw = evidence.read_text(encoding="utf-8")
    events = [json.loads(line) for line in raw.splitlines()]
    assert [item["event"] for item in events] == [
        "one-shot",
        "coverage",
        "answer-rejection",
    ]
    assert events[0]["ready"] is True
    assert events[0]["fallback"] == "none"
    assert events[0]["calls"] == 1
    assert events[1]["mode"] == "one_shot"
    assert events[1]["coverage"] == "ready"
    assert events[1]["calls"] == 1
    assert events[2]["reason"] == "verdict-unsupported"
    assert events[2]["stage"] == "verification"
    assert secret not in raw
    assert secret not in output.getvalue()
    assert secret not in json.dumps(metadata)


class CanaryDecisionTests(unittest.TestCase):
    def test_capture_starts_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()), capture_canary_decisions(path):
                attach_answer_failure_cause(
                    {},
                    AnswerFailureCause.bounded(
                        "verdict-unsupported", "verification", "verification"
                    ),
                )
            with capture_canary_decisions(path):
                pass
            evidence = path / "attempt-observer" / "semantic-decisions.jsonl"
            self.assertEqual(evidence.read_text(encoding="utf-8"), "")
