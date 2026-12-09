"""P0 kodmial/aa#525: qualification latency repair observability.

The exact-SHA qualification canary was blocked because the substantive turn
did not finish inside the bounded live budget. The trusted qualification
path must exercise the merged #538 one-shot retrieval path, and production
telemetry must expose the actual executed retrieval mode/fallback/call cost
instead of requiring operators to infer it from an environment flag.

These regressions pin the qualification-only admission and the privacy-safe
telemetry projection. They never start a provider, Telegram network, corpus
or real book turn.
"""

from __future__ import annotations

import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "aa-self-proving-qualification.yml"


def test_canary_and_gate_c_opt_into_one_shot_retrieval() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    canary_index = text.index("id: gate-c-canary")
    gate_index = text.index("id: gate-c\n")
    canary_step = text[canary_index:gate_index]
    gate_step = text[gate_index : text.index("id: gate-c-focus", gate_index)]

    # The bounded canary and the 18-case campaign use the same already-merged
    # one-shot retrieval path on this exact main SHA.
    assert 'AA_RETRIEVAL_ONE_SHOT_FASTPATH: "1"' in canary_step
    assert 'AA_RETRIEVAL_ONE_SHOT_FASTPATH: "1"' in gate_step

    # The repair must not widen the previously validated budgets.
    assert "timeout-minutes: 12" in canary_step
    assert "--preflight-budget-s 600" in canary_step
    assert "--live-probe-budget-s 300" in canary_step


def test_retrieval_path_log_fields_are_privacy_safe_and_truthful() -> None:
    from aa.conversation.retrieval_node import retrieval_path_log_fields

    fields = retrieval_path_log_fields(
        {
            "retrieval_mode": "one_shot",
            "fastpath_attempted": True,
            "fallback_reason": "",
            "coverage_status": "ready",
            "LLM_call_count": 1,
            "loop_model_calls": 1,
            "provider_call_count": 1,
            "selector_ms": 0.0,
            "coverage_ms": 812.5,
            "total_ms": 1200.0,
            "total_tokens": 4321,
            "selected_passages": 7,
            "typed_stage": "",
            "coverage_per_need": [{"supporting_spans": ["synthetic marker"]}],
        }
    )

    assert fields["retrieval_mode"] == "one_shot"
    assert fields["fastpath_attempted"] is True
    assert fields["fallback_reason"] == ""
    assert fields["retrieval_coverage_status"] == "ready"
    assert fields["retrieval_llm_call_count"] == 1
    assert fields["retrieval_total_ms"] == 1200.0
    assert fields["retrieval_pack_tokens"] == 4321
    assert fields["retrieval_selected_passages"] == 7
    # No per-passage/need payload or free text is exported by the log helper.
    assert "coverage_per_need" not in fields
    assert all("span" not in key.lower() for key in fields)


def test_legacy_fallback_log_fields_distinguish_attempted_fast_path() -> None:
    from aa.conversation.retrieval_node import retrieval_path_log_fields

    fields = retrieval_path_log_fields(
        {
            "retrieval_mode": "legacy",
            "fastpath_attempted": True,
            "fallback_reason": "invalid-evidence",
            "coverage_status": "exhausted",
            "LLM_call_count": 3,
            "loop_model_calls": 3,
            "selector_ms": 120.0,
            "coverage_ms": 340.0,
            "total_ms": 900.0,
            "total_tokens": 2048,
        }
    )

    assert fields["retrieval_mode"] == "legacy"
    assert fields["fastpath_attempted"] is True
    assert fields["fallback_reason"] == "invalid-evidence"
    assert fields["retrieval_llm_call_count"] == 3


def test_one_shot_schema_requires_evidence_but_legacy_schema_does_not() -> None:
    from aa.conversation.coverage_loop import coverage_schema

    def _required(schema: dict[str, Any]) -> list[str]:
        return list(schema["properties"]["needs"]["items"]["required"])

    legacy = coverage_schema(["need-1"])
    assert _required(legacy) == ["need_id", "covered"]

    one_shot = coverage_schema(["need-1"], require_supporting_quote=True)
    required = _required(one_shot)
    assert "supporting_passage_ids" in required
    assert "supporting_quote" in required


def test_graph_runtime_snapshot_carries_executed_retrieval_path_fields() -> None:
    from aa.conversation.graph_runtime import GraphTurnRuntime

    runtime = GraphTurnRuntime()
    result = {
        "retry_state": {
            "turn_telemetry": {
                "retrieval_outcome": "evidence-ready",
                "retrieval_mode": "one_shot",
                "fastpath_attempted": True,
                "fallback_reason": "",
                "retrieval_llm_call_count": 1,
                "retrieval_selector_ms": 0.0,
                "retrieval_coverage_ms": 812.5,
                "retrieval_total_ms": 1200.0,
                "retrieval_pack_tokens": 4321,
                "retrieval_provider_call_count": 1,
                "adequacy_repair_reason": "whole-turn-judge-rejected",
            }
        },
        "search_queries": ["synthetic query"],
        "evidence_pack": [{"passage_id": "synthetic-passage"}],
        "grounding_result": {"units": []},
    }

    runtime._record_stage_telemetry("thread-retrieval-path", result, 1500.0, 10)
    snapshot = runtime.last_telemetry_for_thread("thread-retrieval-path")

    assert snapshot["retrieval_mode"] == "one_shot"
    assert snapshot["fastpath_attempted"] is True
    assert snapshot["fallback_reason"] == ""
    assert snapshot["retrieval_llm_call_count"] == 1
    assert snapshot["retrieval_coverage_ms"] == 812.5
    assert snapshot["retrieval_total_ms"] == 1200.0
    assert snapshot["retrieval_pack_tokens"] == 4321
    assert snapshot["retrieval_provider_call_count"] == 1
    assert snapshot["adequacy_repair_reason"] == "whole-turn-judge-rejected"
