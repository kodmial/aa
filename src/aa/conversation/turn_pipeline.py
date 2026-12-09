"""Natural grounded answer pipeline with claim-level verification and repair.

Flow per normal turn::

    Evidence Pack -> AA Agent draft -> split into razdel units ->
    hidden model verifier -> [targeted re-plan/retrieve, at most 2 rounds] ->
    natural grounded Russian response inside the #83 envelope.

Retrieval and grounding stay invisible. Internal failures remain
internal: the user sees a natural Russian continuation or clarification,
never corpus/retrieval/provider mechanics and never a technical
fail-closed reply.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import time
from collections.abc import Sequence
from functools import cache
from typing import Any

import pymorphy3  # type: ignore[import-untyped]
from langchain_core.messages import BaseMessage

from aa.conversation.answer_causality import attach_answer_failure_cause as attach_failure_cause
from aa.conversation.answer_causality import (
    clear_answer_failure_cause,
    first_answer_failure_cause,
    terminal_unknown_cause,
)
from aa.conversation.answer_node import generate_draft, recent_history
from aa.conversation.failures import TurnFailed
from aa.conversation.output_limits import (
    HARD_CHARS,
    HARD_WORDS,
    MAX_TRANSPORT_SEGMENTS,
    QUOTE_BUDGET_CHARS,
    aggregate_quote_chars,
    compact_retry_instruction,
    compact_text_to_envelope,
    envelope_passes,
    is_bulk_reproduction_request,
    is_continuation_request,
    split_text_to_envelope_segments,
)
from aa.conversation.quote_state import (
    is_adjacent_to_recent,
    pack_pages_recent,
)
from aa.conversation.response_units import (
    ResponseUnitDraft,
    ResponseUnitError,
    split_response_units,
)
from aa.conversation.retrieval_node import state_passages_to_prompt
from aa.conversation.verifier import run_verifier
from aa.conversation.verifier_schema import GroundingResult, VerifierValidationError
from aa.time_policy import current_time_policy

logger = logging.getLogger("aa.conversation.turn_pipeline")

MAX_TARGETED_REPAIR_ROUNDS = 2
# Bounded Evidence Pack size (issue #295): wide enough that decisive
# deep-ranked candidates (fused rank >16) survive to generation and
# verification inside the 16k source-token budget; the budget selector
# stays authoritative so real RAM/latency/token limits still bind.
MAX_PACK_PASSAGES = 20

# The generator receives the entire retrieved Evidence Pack (no top-5/top-8
# evidence window). A passage's completeness is a source-fidelity invariant,
# independent of answer latency or qualification thresholds.
# Retained only for backwards import compatibility; zero means no
# generation-stage passage-count cap. Consume only via an explicit
# ``<= 0`` check (as in ``assess_evidence_window_coverage``) or
# :func:`apply_answer_generation_window`: never ``pack[:CONST]``
# (``pack[:0]`` is empty) or ``if CONST`` (``bool(0)`` is False).
ANSWER_GENERATION_MAX_PASSAGES = 0


def apply_answer_generation_window(
    pack: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the generation window for an Evidence Pack.

    A non-positive cap means the whole pack reaches generation with full
    text; a positive cap preserves legacy bounded slicing for
    observability. Centralizes the ``<= 0 means uncapped`` rule so callers
    never rely on ``pack[:CAP]`` or truthiness, both of which invert for
    ``0``.
    """
    if int(ANSWER_GENERATION_MAX_PASSAGES) <= 0:
        return pack
    return pack[: int(ANSWER_GENERATION_MAX_PASSAGES)]


# Bounded single answer-draft attempt (Gate C+E live repair,
# kodmial/aa#217 recurrence 9 on exact main 922dd07 run 37720236046:
# C:live-answer-no-generic-collapse plus E:latency-budget-exceeded p50
# 13.2s / p95 25.8s / max 31.6s with planner p50 4.8s / p95 6.9s /
# max 9.7s, retrieval p50 0.4s (healthy), answer p50 6.8s / p95 15.1s /
# max 17.4s, verifier p50 3.7s / p95 7.8s / max 8.7s, repair_turns=0,
# repair_rounds=0, answer_rounds=16, budget_exceeded=0,
# unavailable_units_total=0 over 19 units, clarifications=7, text-path
# p50 5.0s / p95 10.0s / max 12.7s. Per-stage comparison with
# recurrence 8 (46cf046 run 37717319855: planner 5.5/8.2s, answer
# 7.3/11.8/25.3s, verifier 5.0/12.0s, total 18.0/30.1/43.7s) proves the
# planner/verifier bounds converged (both down), leaving the ANSWER
# stage as the dominant persistent cause: it is the only stage whose
# p95 worsened (+3.3s to 15.1s, alone equal to the entire 15s P95
# target) while its max 17.4s exceeds the single-call message-text max
# 12.7s by ~5s, proving the recurrence-8 in-turn minimal retry
# accumulates (10s timeout + second serve) instead of capping the tail.
# The retry can then verify unsupported and clarify, adding to the 7
# generic clarifications (0 unavailable units proves transport healthy;
# the collapse is verifier-unsupported, not outage). Repeating
# timeout/trim tuning cannot converge. Strategy change at the same
# answer-generation boundary (not a retune): the single attempt stays
# individually bounded but a true deadline expiry now fails fast to
# the natural retry reply with no second model call in the same turn,
# capping answer at the budget and converting those tail turns to the
# retry reply (distinct from the generic clarification, so Gate C
# no-collapse and diversity are preserved) instead of grinding
# 10s+retry and risking a weak-prompt clarification. Provider 429
# always propagates for runner retire/restart; content failures still
# fail to retry (never a fake grounded plan). Turn-independent, never
# an exact-question special case. Product Contract #110 unchanged.
ANSWER_DRAFT_ATTEMPT_BUDGET_S = 35.0

# Deprecated recurrence-8 fast-path retry window (kept for import
# compatibility; recurrence 9 no longer issues a second in-turn answer
# call, so these are unused).
ANSWER_FAST_RETRY_MAX_PASSAGES = 2
ANSWER_FAST_RETRY_MAX_HISTORY = 2

# Live SLO guard (Gate C live repair, run 37615447071 on exact main
# e92385f): ordinary turns reached p50 34s / p95 59s / max 64s over the
# 30s hard budget while the repair loop burned up to two full
# planner+retrieval+answer+verifier rounds per slow turn. Each repair round
# costs several sequential provider calls on the free tier; when the
# initial draft+verify already approaches the budget, further re-planning
# cannot help grounding fast enough and only pushes the turn over budget.
# Skip remaining repair rounds once the turn exceeds this budget and narrow
# to supported material instead. Grounding stays strict (only validated
# supported units are served, otherwise clarification); no exact-question
# special case, Product Contract #110 unchanged. Fast turns (mocked tests,
# healthy provider) still use both rounds.
#
# Gate C+E live repair, kodmial/aa#269 on exact main 90ff8b8 run
# 37813016105 (C:live-answer-relevance-substantive-drinking-2 plus
# E:latency-budget-exceeded p50 25027ms / p95 71451ms / max 81435ms with
# planner p50 5926ms, answer p50 9162ms, verifier p50 9632ms, repair_turns=2,
# answer_rounds=24, message-text p50 5310ms / p95 14271ms over 150 text
# calls): the 90s budget never binds while the p95 tail breaches the 60s
# Gate E target, so slow tail turns still burn a second full
# planner+retrieval+answer+verifier sequence after an already-slow initial
# chain. Tightening to 50s keeps one full repair reachable on ordinary
# turns (initial draft+verify plus one repair round still fit) while slow
# tail turns skip further re-planning and narrow to verified supported
# material instead of grinding another ~20s sequence. Turn-independent,
# never an exact-question special case.
TURN_REPAIR_TIME_BUDGET_S = 50.0

# End-to-end turn guard (Gate C+E live repair, kodmial/aa#217 recurrence
# 10 on exact main 94fd5b5 run 37722464604, corrected by kodmial/aa#240
# on manual Telegram evidence 2026-10-08): the recurrence-10 guard above
# owned one end-to-end budget for the whole graph turn and failed fast
# to the natural retry reply once it expired. Live per-stage comparison
# (planner p50 ~5s / p95 ~9s, retrieval p50 <1s, answer p50 ~5-7s,
# verifier p50 ~4-5s) proves the sequential SUM of individually bounded
# stages routinely lands at 10-21s: ordinary answerable turns therefore
# expired the 14s guard while the provider tail was still serving, and
# finished as hash-selected bookless filler with zero verified book
# units (the #240 regression). Strategy change at the same
# turn-orchestration boundary: the end-to-end budget is aligned with
# the temporary Gate E hard SLO (max < 120s, delivery margin kept;
# 105s < 120s) instead of the 60s p95 target, so ordinary slow turns
# complete as verified
# grounded answers and Gate E honestly measures their latency; only a
# turn past the hard SLO still fails fast with explicit failure
# telemetry (turn_budget_exceeded, retry-turn-budget outcome, zero
# verified book units), which the hardened Gate C counts as failure,
# never as completion. Fast healthy turns behave byte-identically to
# before. Provider 429 always propagates for runner retire/restart;
# content failures still fail closed (never a fake grounded plan).
# Turn-independent, never an exact-question special case. Product
# Contract #110 unchanged.
TURN_END_TO_END_BUDGET_S = 105.0

# Minimum useful slices of the remaining end-to-end budget. Below the
# answer slice no answer call is started; below the verifier slice no
# verifier round is started (fail fast to narrowed/retry instead of
# launching a round that cannot complete and would clarify as
# unavailable). Values stay small so only truly doomed rounds skip.
TURN_ANSWER_MIN_SLICE_S = 1.0
TURN_VERIFIER_MIN_SLICE_S = 3.0

# Internal substantive helpfulness gate (kodmial/aa#372): per-turn bound
# on whole-turn judge invocations and per-call cap for one judge round.
# The judge uses the fast structured channel (no extra retrieval or
# verification round), so the bound only ever withholds an unhelpful
# delivery in favor of the existing bounded regen/narrow/fail path;
# Gate E latency is unchanged within one judge round.
SUBSTANTIVE_JUDGE_MAX_CALLS = 3
SUBSTANTIVE_JUDGE_CALL_CAP_S = 20.0


def _turn_time_limits_disabled() -> bool:
    """Whether AA-owned turn/stage time limits are disabled by policy."""
    return not current_time_policy().turn_time_limits_enabled


def _effective_turn_budget_s() -> float:
    policy = current_time_policy()
    return float("inf") if not policy.turn_time_limits_enabled else policy.turn_end_to_end_budget_s


def _effective_repair_budget_s() -> float:
    policy = current_time_policy()
    return float("inf") if not policy.turn_time_limits_enabled else policy.repair_time_budget_s


# Issue #301: no hardcoded AA conversational replies. Model/provider /
# retrieval / timeout / verifier failures are typed unsuccessful
# outcomes (:class:`TurnFailed`), never synthetic successful AA
# conversation. Greeting, identity/capabilities, clarification,
# follow-up, disambiguation and safety-recovered answers are composed
# by the AA model from the user message and conversational state; only
# the transport boundary may emit the clearly marked service-error
# signal (never a substantive answer).

# Outbound-safety recovery uses the same generic semantic fallback as any
# other retrieval need: the resolved intent plus bounded conversation
# context. No canned query-expansion tables are maintained here.
OUTBOUND_RECOVERY_QUERIES: tuple[str, ...] = ()


def safety_recovery_request(*, resolved_intent: str, user_message: str) -> str:
    """Return the intent-preserving request for safety recovery.

    The planner's resolved intent (with relevant history already folded
    in upstream) stays primary; the raw turn is only a fallback. No
    keyword, stem, domain-vocabulary or exact-utterance routing is
    applied here: the caller passes model-resolved text through verbatim.
    The safety control instruction is never merged into this string.
    """
    intent = " ".join(str(resolved_intent or "").split()).strip()
    if intent:
        return intent
    return " ".join(str(user_message or "").split()).strip()


def build_safety_recovery_queries(
    resolved_request: str,
    *,
    summary: str = "",
    recent_texts: Sequence[str] | None = None,
    max_queries: int = 12,
) -> list[str]:
    """Build safety-recovery retrieval queries from the genuine user need.

    Only the resolved request plus bounded conversation context travel
    here. The safety control instruction is never part of a semantic
    query, so retrieval cannot be polluted by policy wording.
    """
    from aa.conversation.answer_adequacy import build_generic_fallback_queries

    cleaned = " ".join(str(resolved_request or "").split()).strip()
    if not cleaned:
        return []
    recent = [str(item) for item in (recent_texts or []) if str(item).strip()]
    try:
        return build_generic_fallback_queries(
            cleaned, summary=summary, recent=recent, max_queries=max_queries
        )
    except Exception:
        return [cleaned]


def safety_candidate_fingerprint(text: str) -> str:
    """Return a privacy-safe digest identifying one recovery candidate.

    Delegates to the adequacy-layer digest so this hot-path module keeps
    no hash-selection machinery of its own (kodmial/aa#240 invariant).
    """
    from aa.conversation.answer_adequacy import safety_candidate_fingerprint as _fingerprint

    return _fingerprint(text)


async def generate_dialogue_reply(
    *,
    user_message: str,
    summary: str,
    recent: list[Any],
    answer_model: Any,
    telemetry: dict[str, Any] | None = None,
) -> str | None:
    """Generate one model-composed dialogue reply with no book evidence.

    Issue #301: greeting, identity/capabilities, clarification,
    follow-up and disambiguation are composed by the AA model from the
    user message and conversational state, never from a fixed string.
    The same generation contract is used (empty Evidence Pack, live
    request verbatim last); the caller still enforces envelope,
    language, leak, quote-budget and outbound-safety gates. Returns
    ``None`` when the model cannot produce a usable candidate (typed
    failure upstream, never a canned substitute).

    Causality contract (kodmial/aa#436): when ``telemetry`` is
    supplied, every candidate rejection or generation exception
    attaches its typed privacy-safe cause. Provider 429 and task
    cancellation always propagate instead of collapsing into ``None``
    so the runner retire/restart contract stays intact.
    """
    from aa.conversation.answer_causality import (
        GUARD_ENVELOPE as _GUARD_ENV,
    )
    from aa.conversation.answer_causality import (
        GUARD_INTERNAL_TERMS as _GUARD_TERMS,
    )
    from aa.conversation.answer_causality import (
        GUARD_LANGUAGE as _GUARD_LANG,
    )
    from aa.conversation.answer_causality import (
        GUARD_OUTBOUND_SAFETY as _GUARD_SAFETY,
    )
    from aa.conversation.answer_causality import (
        GUARD_QUOTE_BUDGET as _GUARD_QUOTE,
    )
    from aa.conversation.answer_causality import (
        AnswerFailureCause as _Cause,
    )
    from aa.conversation.answer_causality import attach_answer_failure_cause as _attach
    from aa.conversation.answer_causality import (
        cause_for_empty_candidate as _empty_candidate,
    )
    from aa.conversation.answer_causality import (
        cause_from_exception as _cause_from_exc,
    )
    from aa.conversation.answer_node import generate_draft
    from aa.opencode.errors import OpenCodeRateLimitError as _ProviderRateLimit

    cleaned = " ".join(str(user_message or "").split()).strip()
    if not cleaned or answer_model is None:
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded(
                    "unknown", "generation", "unknown", detail="missing-model-or-request"
                ),
            )
        return None
    try:
        candidate = await generate_draft(
            model=answer_model,
            recent=list(recent or []),
            summary=str(summary or ""),
            passages=[],
            user_message=cleaned,
        )
    except asyncio.CancelledError:
        raise
    except _ProviderRateLimit:
        # Provider 429 retires the runner (existing retire/restart
        # contract); it must never become None or a generic generation
        # failure.
        raise
    except Exception as exc:
        if telemetry is not None:
            _attach(telemetry, _cause_from_exc(exc, stage="generation"))
        return None
    text = str(candidate or "").strip()
    if not text:
        if telemetry is not None:
            _attach(telemetry, _empty_candidate())
        return None
    if not contains_cyrillic(text):
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded(_GUARD_LANG, "generation", "local", detail="output-language"),
            )
        return None
    matched_rule = _matched_internal_rule(text)
    if matched_rule:
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded(
                    _GUARD_TERMS,
                    "generation",
                    "local",
                    detail=f"rule:{matched_rule}",
                ),
            )
        return None
    if not envelope_passes(text):
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded(_GUARD_ENV, "generation", "local", detail="envelope"),
            )
        return None
    if aggregate_quote_chars(text) > QUOTE_BUDGET_CHARS:
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded(_GUARD_QUOTE, "generation", "local", detail="quote-budget"),
            )
        return None
    if not certify_outbound_safety(text):
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded(_GUARD_SAFETY, "generation", "local", detail="outbound-safety"),
            )
        return None
    return text


# Supplementary repair context label shared by all focused-regeneration
# prompts below. Generic wording only, never an exact live prompt.
MISSING_SUPPORT_PREFIX = "Недостающая поддержка"


def anchored_repair_focus(user_message: str, missing_texts: Sequence[str]) -> str:
    """Build a repair focus that keeps the live request topically primary.

    Gate C+E live repair, kodmial/aa#269 on exact main 90ff8b8 run
    37813016105 (C:live-answer-relevance-substantive-drinking-2): repair
    and fallback regeneration prompts previously carried the live user
    message first and appended model-generated unsupported unit texts
    after it, so the model attended to trailing supplementary material
    (which may itself be off-topic) instead of the actual request and
    served verified-but-irrelevant replies. Supplementary context now
    travels first and the live request travels last, matching the answer
    prompt contract where ``<user_message>`` is always last. Generic
    ordering only, never an exact-question special case.
    """
    cleaned = [text.strip() for text in missing_texts if text.strip()]
    if not cleaned:
        return user_message
    joined = " | ".join(cleaned)[:800]
    return f"{MISSING_SUPPORT_PREFIX}: {joined}\n{user_message}"


RELEVANCE_REPAIR_INSTRUCTION = (
    "Дайте один практичный ответ по существу запроса пользователя: "
    "конкретное объяснение и ближайший шаг только из приведённых отрывков. "
    "Общие сведения о теме вместо ответа на сам вопрос не подходят."
)


def anchored_relevance_repair_prompt(user_message: str) -> str:
    """Build the relevance-only repair prompt with the live request last.

    Qualification #7 (kodmial/aa#539): a draft can be fully supported by
    the pack yet answer only the background of the request, so the
    verifier rejects the whole turn as ``verdict-irrelevant``. Historical
    repair regeneration reused the raw request, which asks for exactly
    the background the model had already produced and repeated the same
    verified-but-irrelevant draft until the turn collapsed. The generic
    practical-guidance instruction travels first and the live request
    travels last, matching the answer contract. Instruction ordering
    only, never an exact-question special case.
    """
    return f"{RELEVANCE_REPAIR_INSTRUCTION}\n{user_message}"


def is_relevance_only_failure(result: GroundingResult | None) -> bool:
    """Whether verification failed only on whole-turn relevance.

    Structural predicate over verifier fields only: a complete verdict
    set (no unavailable units), every unit supported, at least one
    supported book unit, and the derived ``answer_relevant`` false. That
    is the background-only shape: book evidence was found and verified,
    but it does not address the resolved intent. Unsupported or
    partially undecided verdicts keep the historical unsupported-claim
    repair focus, which can still be improved by more evidence.
    """
    if result is None:
        return False
    if list(getattr(result, "unavailable_unit_ids", ()) or ()):
        return False
    units = tuple(getattr(result, "units", ()) or ())
    if not units:
        return False
    if not all(bool(getattr(verdict, "supported", False)) for verdict in units):
        return False
    # Require an explicit relevance verdict. An unset or undecided
    # ``answer_relevant`` (``None`` on a duck-typed/partial result) is not
    # a confirmed irrelevance, so it must not select the relevance repair.
    if getattr(result, "answer_relevant", None) is not False:
        return False
    return any(str(getattr(verdict, "scope", "")) == "book" for verdict in units)


def repair_focus_for_result(
    user_message: str,
    result: GroundingResult | None,
    missing_texts: Sequence[str],
) -> str:
    """Choose the anchored repair focus for the concrete verification failure.

    A relevance-only failure gets the practical-guidance focus, because
    the unsupported-text supplement is empty by construction (every unit
    is supported) and the raw request alone reproduces the background
    answer. Every other failure keeps the missing-support focus.
    """
    if is_relevance_only_failure(result):
        return anchored_relevance_repair_prompt(user_message)
    return anchored_repair_focus(user_message, missing_texts)


def anchored_adequacy_regen_prompt(resolved_request: str) -> str:
    """Build the adequacy-regeneration prompt with the request last.

    Same kodmial/aa#269 relevance mechanism as
    :func:`anchored_repair_focus`: the practical-answer instruction
    travels first and the resolved live request travels last, so the
    regeneration stays anchored to the user's actual topic instead of
    drifting toward trailing instruction prose. Generic ordering only,
    never an exact-question special case.
    """
    return (
        "Дайте один практичный ответ по книге: "
        "конкретное объяснение и ближайший шаг только из приведённых отрывков, "
        "сохраняя тот же предмет и шаг, о котором спрашивает пользователь.\n"
        f"{resolved_request}"
    )


def certify_outbound_safety(text: str) -> bool:
    """Certify one candidate reply with the mandatory outbound gate.

    Independent of book-grounding: an authentic book-supported draft
    still fails when it advises drinking. Only the boolean travels
    here; the category stays in the safety log.
    """
    try:
        from aa.safety.outbound import is_outbound_safe

        return is_outbound_safe(text)
    except Exception:
        logger.warning("outbound safety certification failed closed", exc_info=True)
        return False


def outbound_safety_category(text: str) -> str:
    """Return the privacy-safe outbound category for ``text``."""
    from aa.safety.outbound import classify_outbound_safety

    try:
        return classify_outbound_safety(text).category
    except Exception:
        return ""


def certified_user_span_texts(
    *,
    draft: str,
    units: Sequence[ResponseUnitDraft],
    result: GroundingResult | None,
    pack: list[dict[str, Any]],
    recent: Sequence[Any] | None = None,
    user_message: str = "",
) -> frozenset[str]:
    """Return trusted user-attributed span texts for one verified draft.

    Carries the #308 candidate-level origin trust across textual
    modifications owned by later stages (narrowing, compaction,
    transport splitting): a span counts as a faithful user quotation in
    repaired/final text only when it was certified ``user_report`` on
    the checked candidate AND still anchors verbatim to a trusted
    HumanMessage slice. Anything else counts toward the book quota fail
    closed. Never raises; empty set means no trusted exemption.

    When the verifier quarantined a deterministic gate rejection, the
    retained verdict for the rejected unit is demoted (``supported``
    false, citations cleared), so whole-candidate certification of the
    original draft fails on the rejected unit's own quotation. The
    trusted spans are then re-certified on exactly the still-supported
    subset (the same compacted kept candidate the verifier itself
    re-certified), so a faithful user quotation inside a kept sibling
    keeps its exemption; anything that still fails stays exempt-free.
    """
    if result is None or not units or not draft.strip():
        return frozenset()
    try:
        from aa.conversation.quote_provenance import (
            build_user_message_index,
            certify_answer_candidate,
            extract_answer_quotes,
        )
    except ImportError:
        return frozenset()
    user_index = build_user_message_index(list(recent or []), user_message)
    pack_dicts = [dict(item) for item in pack if isinstance(item, dict)]

    def _certified_spans(
        *,
        answer: str,
        subset_units: Sequence[ResponseUnitDraft],
        subset_verdicts: Sequence[Any],
    ) -> frozenset[str]:
        certificate = certify_answer_candidate(
            answer=answer,
            units=subset_units,
            verdicts=subset_verdicts,
            passages=pack_dicts,
            user_index=user_index,
        )
        user_ranges = {
            (span.answer_char_start, span.answer_char_end)
            for span in certificate.spans
            if span.origin == "user_report"
        }
        return frozenset(
            span.span_text
            for span in extract_answer_quotes(answer).spans
            if (span.answer_char_start, span.answer_char_end) in user_ranges
            and span.span_text.strip()
        )

    try:
        return _certified_spans(
            answer=draft,
            subset_units=list(units),
            subset_verdicts=list(result.units),
        )
    except Exception:
        pass
    supported_verdicts = [
        verdict for verdict in result.units if bool(getattr(verdict, "supported", False))
    ]
    if not supported_verdicts:
        return frozenset()
    supported_ids = {str(verdict.unit_id) for verdict in supported_verdicts}
    kept_units = [unit for unit in units if str(unit.unit_id) in supported_ids]
    # Only a genuinely narrowed subset is re-certified here: when every
    # unit is still supported the original certification failure was not
    # caused by a quarantined unit, so no re-anchored exemption is built.
    if not kept_units or len(kept_units) == len(units):
        return frozenset()
    try:
        texts = [str(unit.text) for unit in kept_units]
        compact_units: list[ResponseUnitDraft] = []
        cursor = 0
        for unit in kept_units:
            text = str(unit.text)
            start = cursor
            end = start + len(text)
            compact_units.append(
                dataclasses.replace(
                    unit,
                    unit_id=str(unit.unit_id),
                    text=text,
                    char_start=start,
                    char_end=end,
                )
            )
            cursor = end + 1
        return _certified_spans(
            answer=" ".join(texts),
            subset_units=compact_units,
            subset_verdicts=supported_verdicts,
        )
    except Exception:
        return frozenset()


def final_book_quote_chars(
    text: str,
    *,
    user_span_texts: frozenset[str] | set[str] | None = None,
    pack: list[dict[str, Any]] | None = None,
    recent: Sequence[Any] | None = None,
    user_message: str = "",
) -> int:
    """Return origin-specific verbatim-book quote chars for final text.

    The shared extractor detects every quoted span, but the book
    copyright quota applies to verified ``book_claim`` spans, not to
    faithful ``user_report`` quotations of a person's own messages.
    A span is exempt only when it carries trusted origin (certified
    ``user_report`` on the checked candidate) and still anchors
    verbatim to a HumanMessage slice; ambiguity or missing source
    mapping counts fail closed so an apparent book quote can never
    evade the quota by masquerading as a user report.
    """
    from aa.conversation.quote_provenance import anchor_user_span, extract_answer_quotes

    trusted = set(user_span_texts or set())
    try:
        from aa.conversation.quote_provenance import build_user_message_index

        user_index = build_user_message_index(list(recent or []), user_message)
    except ImportError:
        user_index = []
    _ = pack
    total = 0
    for span in extract_answer_quotes(text).spans:
        span_text = span.span_text
        if not span_text.strip():
            continue
        if span_text in trusted and anchor_user_span(span_text, user_index) is not None:
            continue
        total += len(span_text)
    return total


_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")

# Issue #450 audit: the historical list matched only English spellings,
# so a genuinely revealing Russian mechanics disclosure (for example
# transliterated tooling vocabulary) passed the guard while a perfectly
# ordinary Russian answer stayed silent-safe. Entries are additive only:
# every new rule is unambiguous implementation jargon (no ordinary
# book-grounded recovery wording contains it), and format variants were
# added for the multi-word phrases so hyphen/case permutations cannot
# bypass the prohibition (Product Contract #110 stays fail-closed).
# Review follow-up: matching is token-bounded, not an unbounded
# substring scan, so a rule embedded inside a longer ordinary word (for
# example "indexing", "providers", "planners") no longer trips the
# guard. The explicit English plural "embeddings" was added because the
# token boundary would otherwise skip it; every other historical rule
# is unchanged and direct leaks still match. A small closed set of
# ordinary English words is allowed only in an unambiguously benign
# sentence context; every mechanics-bearing use (Cyrillic text, another
# rule, technical/status vocabulary, code-shaped tokens) stays blocked.
_INTERNAL_TERMS = (
    "corpus",
    "retrieval",
    "grounding",
    "evidence",
    "index",
    "embedding",
    # Latin rules stop at the token boundary, so the regular English
    # plural is listed explicitly instead of widening the whole family
    # (which would also block ordinary words such as "providers").
    "embeddings",
    "planner",
    "provider",
    "qualification",
    "fail_closed",
    "fail closed",
    "fail-closed",
    "search failure",
    "search-failure",
    "structured output",
    "structured-output",
    "json_schema",
    "json schema",
    "json-schema",
    "rerank",
    "bm25",
    "bm-25",
    "faiss",
    # Russian mechanics jargon (issue #450): transliterated tooling names
    # and explicit architecture phrases that never occur in ordinary
    # book-grounded recovery answers but do occur in real implementation
    # disclosures.
    "эмбеддинг",
    "риранк",
    "фаисс",
    "бм25",
    "векторная база",
    "векторное хранилище",
    "поиск по корпусу",
    "корпус текстов",
)

# Ordinary English words that also occur in benign prose. They are
# evaluated contextually: a standalone rule word in an ordinary English
# sentence is not a mechanics disclosure, while the same token in a
# Russian draft or alongside technical/status vocabulary still blocks.
_AMBIGUOUS_ENGLISH_TERMS = frozenset(
    {
        "evidence",
        "index",
        "planner",
        "provider",
        "qualification",
    }
)

# Non-vocabulary context that makes an otherwise ambiguous English word a
# mechanics disclosure. These markers never include the ambiguous rule
# words themselves, so a plain benign sentence remains allowed.
_MECHANICS_MARKER_RE = re.compile(
    r"(?<!\w)(?:"
    r"pipeline|vector|query|queries|status|error|failed|failure|unavailable|"
    r"timeout|http|api|database|dataset|ranking|ranked|rerank|schema|json|"
    r"search|indexing|indexed|embeddings|retrieval|corpus|grounding|code|"
    r"passage|passages|chunk|chunks"
    r")(?!\w)",
    re.IGNORECASE,
)
_CODE_SHAPED_RE = re.compile(r"[={}\[\]<>\\|]|\b[45]\d{2}\b|\b[a-z0-9]+(?:[-_][a-z0-9]+){2,}\b")

# Productive Russian stems for every word used by the closed Cyrillic
# phrase vocabulary. Accepting any continuation after one of these stems
# keeps the guard closed against endings that are absent from the pinned
# dictionary (diminutives, augmentatives) without any suffix-stripping
# fallback. A future rule word must add explicit stems here.
_CYRILLIC_PRODUCTIVE_STEMS: dict[str, tuple[str, ...]] = {
    "база": ("баз",),
    "бм25": ("бм25",),
    "векторная": ("векторн", "векторен", "повекторн"),
    "векторное": ("векторн", "векторен", "повекторн"),
    "корпус": ("корпус",),
    "корпусу": ("корпус",),
    "по": ("по",),
    "поиск": ("поиск",),
    "риранк": ("риранк",),
    "текстов": ("текст",),
    "фаисс": ("фаисс",),
    "хранилище": ("хранилищ",),
    "эмбеддинг": ("эмбеддинг",),
}

# Complete Russian dictionary paradigm of every current rule word,
# pinned directly in the matcher rather than derived from a productive
# stem. A dictionary form that does not share the productive stem (a
# fleeting vowel, a comparative alt, or a suppletive form in a future
# addition) is therefore still an explicit matching alternant. The
# closed vocabulary is audited in full: a new rule word extends this
# table and the pinned audit forms together, and the regression suite
# fails if any dictionary form is missing from the matching table.
_CYRILLIC_WORD_FORMS: dict[str, tuple[str, ...]] = {
    "база": (
        "баз",
        "база",
        "базам",
        "базами",
        "базах",
        "базе",
        "базов",
        "базой",
        "базом",
        "базою",
        "базу",
        "базы",
    ),
    "бм25": ("бм25",),
    "векторная": (
        "векторен",
        "векторна",
        "векторная",
        "векторнее",
        "векторней",
        "векторно",
        "векторного",
        "векторное",
        "векторной",
        "векторном",
        "векторному",
        "векторною",
        "векторную",
        "векторны",
        "векторные",
        "векторный",
        "векторным",
        "векторными",
        "векторных",
        "повекторнее",
        "повекторней",
    ),
    "векторное": (
        "векторен",
        "векторна",
        "векторная",
        "векторнее",
        "векторней",
        "векторно",
        "векторного",
        "векторное",
        "векторной",
        "векторном",
        "векторному",
        "векторною",
        "векторную",
        "векторны",
        "векторные",
        "векторный",
        "векторным",
        "векторными",
        "векторных",
        "повекторнее",
        "повекторней",
    ),
    "корпус": (
        "корпус",
        "корпуса",
        "корпусам",
        "корпусами",
        "корпусах",
        "корпусе",
        "корпусов",
        "корпусом",
        "корпусу",
        "корпусы",
    ),
    "корпусу": (
        "корпус",
        "корпуса",
        "корпусам",
        "корпусами",
        "корпусах",
        "корпусе",
        "корпусов",
        "корпусом",
        "корпусу",
        "корпусы",
    ),
    "по": ("по",),
    "поиск": (
        "поиск",
        "поиска",
        "поискам",
        "поисками",
        "поисках",
        "поиске",
        "поиски",
        "поисков",
        "поиском",
        "поиску",
    ),
    "риранк": (
        "риранк",
        "риранка",
        "риранкам",
        "риранками",
        "риранках",
        "риранке",
        "риранки",
        "риранков",
        "риранком",
        "риранку",
    ),
    "текстов": (
        "текст",
        "текста",
        "текстам",
        "текстами",
        "текстах",
        "тексте",
        "текстов",
        "текстом",
        "тексту",
        "тексты",
    ),
    "фаисс": (
        "фаисс",
        "фаисса",
        "фаиссам",
        "фаиссами",
        "фаиссах",
        "фаиссе",
        "фаиссой",
        "фаиссою",
        "фаиссу",
        "фаиссы",
    ),
    "хранилище": (
        "хранилищ",
        "хранилища",
        "хранилищам",
        "хранилищами",
        "хранилищах",
        "хранилище",
        "хранилищем",
        "хранилищу",
    ),
    "эмбеддинг": (
        "эмбеддинг",
        "эмбеддинга",
        "эмбеддингам",
        "эмбеддингами",
        "эмбеддингах",
        "эмбеддинге",
        "эмбеддинги",
        "эмбеддингов",
        "эмбеддингом",
        "эмбеддингу",
    ),
}

# Suppletive Russian families have no shared productive stem. The table
# is merged automatically for any guarded word, so a future rule word
# from one of these lexemes cannot silently bypass the matcher merely
# because its irregular form is not derivable from the base stem.
_CYRILLIC_SUPPLETIVE_STEMS: dict[str, tuple[str, ...]] = {
    "человек": ("человек", "люд"),
    "ребёнок": ("ребён", "ребен", "дет"),
    "ребенок": ("ребён", "ребен", "дет"),
    "год": ("год", "лет"),
    "идти": ("идт", "шёл", "шел", "шл"),
    "брать": ("бра", "взя", "возьм"),
    "класть": ("клас", "полож"),
    "ловить": ("лов", "пойма"),
    "искать": ("иск", "ищ"),
}


def _cyrillic_suppletive_alternants(word: str) -> tuple[str, ...]:
    """Return audited irregular family stems for any known suppletive form.

    A future guarded word may itself be an inflected suppletive form
    rather than the dictionary lemma. The whole family is therefore
    recognized from any audited stem, not only from an exact table key,
    so a word such as ``люди`` inherits the ``человек``/``люд`` roots.
    """
    families: list[tuple[str, ...]] = []
    for lemma, stems in _CYRILLIC_SUPPLETIVE_STEMS.items():
        if word == lemma or word in stems:
            families.append(stems)
            continue
        if len(word) < 3:
            continue
        related = any(word.startswith(stem) or stem.startswith(word) for stem in stems)
        if related:
            families.append(stems)
    return tuple(dict.fromkeys(stem for stems in families for stem in stems))


_MORPH_ANALYZER = pymorphy3.MorphAnalyzer()


@cache
def _cyrillic_morphological_forms(word: str) -> tuple[str, ...]:
    """Return every Russian dictionary surface form of ``word``.

    The analyzer supplies a complete paradigm, including suppletive
    surface forms whose stem does not appear in the audited root tables.
    Exact forms are matched with a trailing boundary, so a future rule
    word cannot bypass the guard merely because an irregular form is not
    derivable from its base root, while short analyzer forms cannot widen
    into unrelated prefix words.
    """
    forms: set[str] = set()
    for parse in _MORPH_ANALYZER.parse(word):
        forms.add(parse.normal_form)
        forms.update(form.word for form in parse.lexeme)
    return tuple(sorted(forms))


def _build_cyrillic_word_roots() -> dict[str, tuple[str, ...]]:
    """Merge productive, dictionary, and suppletive alternants per word."""
    return {
        word: tuple(
            dict.fromkeys(
                (
                    *_CYRILLIC_PRODUCTIVE_STEMS[word],
                    *_CYRILLIC_WORD_FORMS[word],
                    *_cyrillic_suppletive_alternants(word),
                )
            )
        )
        for word in _CYRILLIC_PRODUCTIVE_STEMS
    }


# Audited matching alternants: productive stems cover open-ended Russian
# derivation, the complete pinned dictionary paradigm covers every
# lexical form that does not share a predictable stem, and the
# suppletive table covers irregular families with no shared stem. The
# morphological analyzer contributes exact dictionary surface forms that
# fall outside all audited roots (including future suppletive families).
_CYRILLIC_WORD_ROOTS: dict[str, tuple[str, ...]] = _build_cyrillic_word_roots()


def _cyrillic_word_fragment(word: str) -> str:
    """Build one token fragment that matches every Russian form of ``word``.

    Audited alternants keep the productive ``(root)\\w*`` continuation so
    diminutives and augmentatives stay blocked without suffix stripping.
    The morphological analyzer adds exact dictionary forms that do not
    share an audited root, which closes the suppletive gap for any future
    rule word whose base word is registered here. An unregistered base
    still raises at import instead of silently weakening the matcher.
    """
    suppletive = _cyrillic_suppletive_alternants(word)
    roots = _CYRILLIC_WORD_ROOTS.get(word)
    if roots is None:
        roots = (
            *_CYRILLIC_PRODUCTIVE_STEMS.get(word, ()),
            *_CYRILLIC_WORD_FORMS.get(word, ()),
        )
    if not roots and not suppletive:
        raise KeyError(word)
    morphological = _cyrillic_morphological_forms(word)
    if len(word) <= 3 and not suppletive and set(morphological) <= {word}:
        return re.escape(word)
    # Suppletion is merged at match time as well as at table build time,
    # so an audited irregular family can never bypass the guard merely
    # because a caller supplied only the base root or the guarded word is
    # itself a non-lemma suppletive form.
    alternants = tuple(dict.fromkeys((*roots, *suppletive)))
    pieces: list[str] = []
    if alternants:
        alternation = "|".join(re.escape(root) for root in alternants)
        pieces.append(rf"(?:{alternation})\w*")
    uncovered_forms = tuple(
        form for form in morphological if not any(form.startswith(root) for root in alternants)
    )
    if uncovered_forms:
        exact = "|".join(re.escape(form) for form in uncovered_forms)
        pieces.append(rf"(?:{exact})(?!\w)")
    if not pieces:
        raise KeyError(word)
    return rf"(?:{'|'.join(pieces)})"


def _internal_term_pattern_source(term: str) -> str:
    """Build the bounded matcher for one closed-vocabulary rule."""
    if not _CYRILLIC_RE.search(term):
        return rf"(?<!\w){re.escape(term)}(?!\w)"
    words = term.split()
    if len(words) == 1:
        return rf"(?<!\w){_cyrillic_word_fragment(term)}"
    phrase = r"\s+".join(_cyrillic_word_fragment(word) for word in words)
    return rf"(?<!\w){phrase}"


# Compile longest terms first so specific phrases win over substrings.
# Latin rules require a trailing word boundary so ordinary containing
# words ("indexing", "providers") stay allowed. Cyrillic rules keep the
# leading token boundary but allow an inflected continuation because
# Russian mechanics disclosures naturally carry case endings
# ("эмбеддинги"), which must not become a bypass. Multi-word Cyrillic
# rules inflect each word, not only the final one.
_INTERNAL_TERM_PATTERNS = tuple(
    (term, re.compile(_internal_term_pattern_source(term)))
    for term in sorted(_INTERNAL_TERMS, key=len, reverse=True)
)
_UNAMBIGUOUS_TERM_PATTERNS = tuple(
    (term, pattern)
    for term, pattern in _INTERNAL_TERM_PATTERNS
    if term not in _AMBIGUOUS_ENGLISH_TERMS
)
_AMBIGUOUS_TERM_PATTERNS = tuple(
    (term, pattern) for term, pattern in _INTERNAL_TERM_PATTERNS if term in _AMBIGUOUS_ENGLISH_TERMS
)


def contains_cyrillic(text: str) -> bool:
    """Whether user-visible text obeys the Russian-output contract.

    A single Cyrillic symbol is not enough to certify a Russian answer:
    a mostly-English draft with one Russian word must not pass the
    language gate. Genuine Russian text (including an answer that carries
    an English proper name or book title) has Cyrillic letters as at
    least one third of its alphabetic letters.
    """
    cyrillic = len(_CYRILLIC_RE.findall(text))
    if cyrillic == 0:
        return False
    latin = len(re.findall(r"[A-Za-z]", text))
    return cyrillic * 3 >= cyrillic + latin


def _benign_english_context(lowered: str, term: str) -> bool:
    """Whether an ambiguous English rule word is ordinary prose.

    The conservative direction is preserved: anything that looks like a
    draft answer (Cyrillic text), contains another rule or mechanics
    vocabulary, or carries status/code-shaped material is not benign.
    """
    if _CYRILLIC_RE.search(lowered):
        return False
    if len(re.findall(r"[A-Za-z]+", lowered)) < 3:
        return False
    if _MECHANICS_MARKER_RE.search(lowered) or _CODE_SHAPED_RE.search(lowered):
        return False
    for other, pattern in _AMBIGUOUS_TERM_PATTERNS:
        if other != term and pattern.search(lowered):
            return False
    return True


def _matched_internal_rule(text: str) -> str:
    """Return the closed-vocabulary internal-terms rule matched by ``text``.

    Issue #450 privacy contract: telemetry records only the fixed rule id
    from this module's own vocabulary and the stage, never user text,
    draft content or the raw matched span. Empty string means no rule
    matched.
    """
    lowered = text.casefold()
    for term, pattern in _UNAMBIGUOUS_TERM_PATTERNS:
        if pattern.search(lowered):
            return term
    for term, pattern in _AMBIGUOUS_TERM_PATTERNS:
        if pattern.search(lowered) and not _benign_english_context(lowered, term):
            return term
    return ""


def leaks_internal_terms(text: str) -> bool:
    """Whether user-visible text exposes hidden mechanics."""
    return _matched_internal_rule(text) != ""


# Issue #450: closed vocabulary of typed causes that reject a draft
# locally, BEFORE the semantic verifier is invoked. These rejections are
# never verifier outages and must stay distinct in orchestration
# telemetry from ``verifier-unavailable``, ``verifier-invalid-schema``,
# negative verdicts, outbound-safety blocks, provider 429 and budget
# exhaustion (the typed cause chain already distinguishes the rest).
_LOCAL_GUARD_REJECTION_REASONS = frozenset(
    {
        "guard-language",
        "guard-internal-terms",
    }
)

# Bounded repair admission for an initial local guard rejection (issue
# #450): at most one model regeneration, always from exactly the same
# verified Evidence Pack, the original resolved intent and the unchanged
# conversation history. No re-planning, no new retrieval, no third-party
# provider, no additional unconditional calls on already-successful
# turns, and every regenerated candidate rides the unchanged verifier +
# final-gate contract.
LOCAL_GUARD_REPAIR_MAX_REGENERATIONS = 1

# Clearly scoped control instruction (kodmial/aa#300 channel): the
# regeneration prompt stays the original request; the instruction travels
# only in the separate <safety_policy> block and never becomes a search
# query or user-visible text. Generic wording, never an exact live prompt.
_LOCAL_GUARD_REPAIR_POLICY = (
    "Сформулируй один естественный ответ на русском языке для пользователя "
    "только по приведённым отрывкам книги: без упоминания внутренних "
    "механик, источников, индексов и технических деталей устройства сервиса. "
    "Если содержательный ответ по книге невозможен, дай краткое естественное "
    "уточнение без технических формулировок."
)


def _typed_local_guard_reason(telemetry: dict[str, Any] | None) -> str:
    """Return the typed reason when a draft was rejected before verification.

    Reads the earliest recorded cause through ``first_answer_failure_cause``
    and matches the closed local-guard vocabulary. ``attach_answer_failure_cause``
    keeps the first cause in ``answer_failure_cause`` and as the first
    ``answer_failure_cause_chain`` entry, so later stages cannot replace
    the local-guard attribution (pinned by
    ``test_first_cause_is_preserved_later_distinct_causes_extend_chain``
    and ``test_typed_local_guard_reason_keeps_the_immutable_first_cause``).
    Empty string means the observed failure was not a pre-verifier local
    guard rejection.
    """
    if not isinstance(telemetry, dict):
        return ""
    cause = first_answer_failure_cause(telemetry)
    if not isinstance(cause, dict):
        return ""
    reason = str(cause.get("reason", "") or "")
    return reason if reason in _LOCAL_GUARD_REJECTION_REASONS else ""


def _latest_failure_reason(telemetry: dict[str, Any] | None) -> str:
    """Return the most recent bounded cause reason in the failure chain."""
    if not isinstance(telemetry, dict):
        return ""
    chain = telemetry.get("answer_failure_cause_chain")
    if isinstance(chain, list) and chain and isinstance(chain[-1], dict):
        return str(chain[-1].get("reason", "") or "")
    return ""


def verdict_by_id(result: GroundingResult) -> dict[str, Any]:
    """Index verifier verdicts by unit id."""
    return {verdict.unit_id: verdict for verdict in result.units}


def unsupported_unit_texts(
    units: Sequence[ResponseUnitDraft], result: GroundingResult | None
) -> list[str]:
    """Collect texts of unsupported book units for targeted re-planning."""
    if result is None:
        return [unit.text for unit in units]
    by_id = verdict_by_id(result)
    missing: list[str] = []
    for unit in units:
        verdict = by_id.get(unit.unit_id)
        if verdict is None:
            missing.append(unit.text)
            continue
        scope = str(getattr(verdict, "scope", ""))
        supported = bool(getattr(verdict, "supported", False))
        if scope == "book" and not supported:
            missing.append(unit.text)
        elif not supported:
            # Unsupported glue/meta also blocks the draft; include it so
            # the repair focuses on the same wording.
            missing.append(unit.text)
    return missing


def keep_supported_text(units: Sequence[ResponseUnitDraft], result: GroundingResult | None) -> str:
    """Narrow a failed draft to its supported units only."""
    if result is None:
        return ""
    by_id = verdict_by_id(result)
    kept: list[str] = []
    for unit in units:
        verdict = by_id.get(unit.unit_id)
        if verdict is not None and bool(getattr(verdict, "supported", False)):
            kept.append(unit.text)
    return " ".join(kept).strip()


def keep_supported_units(
    units: Sequence[ResponseUnitDraft], result: GroundingResult | None
) -> list[ResponseUnitDraft]:
    """Narrow units to the verifier-supported subset matching ``keep_supported_text``."""
    if result is None:
        return []
    by_id = verdict_by_id(result)
    kept: list[ResponseUnitDraft] = []
    for unit in units:
        verdict = by_id.get(unit.unit_id)
        if verdict is not None and bool(getattr(verdict, "supported", False)):
            kept.append(unit)
    return kept


def keep_relevant_supported_units(
    units: Sequence[ResponseUnitDraft], result: GroundingResult | None
) -> list[ResponseUnitDraft]:
    """Narrow units to the supported subset that also addresses the intent.

    Architecture-level granularity repair (kodmial/aa#284 systemic
    recurrence 2): the verifier derives turn relevance from per-unit
    model verdicts and requires every served supported book unit to
    carry ``addresses_intent == True`` (padding or an off-topic
    digression alongside one relevant sentence fails the whole turn).
    The historical support-only narrowing therefore cannot rescue a
    mixed draft: it keeps the irrelevant padding, the narrowed subset
    still fails adequacy as ``irrelevant-citation``, and the turn
    collapses to a generic retry while a clean sibling passes, moving
    the fingerprint across SHAs and paraphrases. This helper keeps
    only model-certified relevant material -- supported book units
    with an explicit ``addresses_intent`` true verdict plus supported
    non-book glue, which needs no book passage -- so the served subset
    is relevant by construction. Model verdicts only: no keyword,
    stem, step-number, token-overlap, or exact-question heuristics.
    """
    if result is None:
        return []
    by_id = verdict_by_id(result)
    kept: list[ResponseUnitDraft] = []
    for unit in units:
        verdict = by_id.get(unit.unit_id)
        if verdict is None or not bool(getattr(verdict, "supported", False)):
            continue
        if str(getattr(verdict, "scope", "")) == "book" and not bool(
            getattr(verdict, "addresses_intent", False)
        ):
            continue
        kept.append(unit)
    return kept


def keep_relevant_supported_text(
    units: Sequence[ResponseUnitDraft], result: GroundingResult | None
) -> str:
    """Join the relevant supported subset matching ``keep_relevant_supported_units``."""
    return " ".join(unit.text for unit in keep_relevant_supported_units(units, result)).strip()


def has_relevant_supported_book_unit(result: GroundingResult | None) -> bool:
    """Whether any supported book unit explicitly addresses the intent."""
    if result is None:
        return False
    return any(
        verdict.scope == "book"
        and bool(verdict.supported)
        and bool(getattr(verdict, "addresses_intent", False))
        for verdict in result.units
    )


def narrowed_grounding_state(
    kept_units: Sequence[ResponseUnitDraft], result: GroundingResult | None
) -> dict[str, Any]:
    """Build verification state for exactly the served narrowed subset."""
    if result is None or not kept_units:
        return {"verified": False, "units": [], "all_required_supported": False}
    kept_ids = {unit.unit_id for unit in kept_units}
    filtered = [
        {
            "unit_id": verdict.unit_id,
            "scope": str(verdict.scope),
            "supported": bool(verdict.supported),
            "evidence_passage_ids": list(verdict.evidence_passage_ids),
            "addresses_intent": bool(getattr(verdict, "addresses_intent", False)),
            "origin": str(getattr(verdict, "origin", "conversation_glue") or "conversation_glue"),
            "origin_ref": dict(getattr(verdict, "origin_ref", None) or {})
            if isinstance(getattr(verdict, "origin_ref", None), dict)
            else {},
        }
        for verdict in result.units
        if verdict.unit_id in kept_ids and bool(verdict.supported)
    ]
    if not filtered:
        return {"verified": False, "units": [], "all_required_supported": False}
    # kodmial/aa#286: every supported book unit in the served subset must
    # address the intent; one relevant sentence no longer passes padding.
    supported_book = [item for item in filtered if item.get("scope") == "book"]
    relevant = bool(supported_book) and all(
        bool(item.get("addresses_intent", False)) for item in supported_book
    )
    needs_book = any(item.get("scope") == "book" for item in filtered)
    return {
        "verified": True,
        "all_required_supported": True,
        "units": filtered,
        "answer_relevant": bool(relevant or not needs_book),
        "relevance_category": "" if (relevant or not needs_book) else "irrelevant-citation",
    }


def has_supported_book_unit(result: GroundingResult | None) -> bool:
    """Whether a failed/partial draft retains substantive grounded material."""
    if result is None:
        return False
    return any(verdict.scope == "book" and bool(verdict.supported) for verdict in result.units)


def has_supported_unit(result: GroundingResult | None) -> bool:
    """Whether the verifier retained at least one supported unit."""
    if result is None:
        return False
    return any(bool(getattr(verdict, "supported", False)) for verdict in result.units)


def has_only_unsupported_non_book_units(result: GroundingResult | None) -> bool:
    """Whether every unsupported verdict is conversational glue/meta.

    Qualification #532 (regression after #530 per-unit salvage): a
    deterministic gate rejection now demotes one unit instead of
    discarding the whole draft. When the surviving failure is a
    non-book glue/meta unit, full re-planning/retrieval cannot add book
    evidence for that wording: the model verdict already says it needs
    none. Classifying that salvage as a repair trigger burned several
    slow provider rounds and exhausted the Gate C canary budget. A
    relevant supported book sibling is served by the deterministic
    narrowing path; an all-non-book salvage reaches the existing
    judge-reconciled dialogue boundary. Book-scoped unsupported units
    keep the historical repair path.
    """
    if result is None:
        return False
    unsupported = [
        verdict for verdict in result.units if not bool(getattr(verdict, "supported", False))
    ]
    if not unsupported:
        return False
    return all(str(getattr(verdict, "scope", "")) != "book" for verdict in unsupported)


def grounding_result_to_state(result: GroundingResult | None) -> dict[str, Any]:
    """Serialize a verifier outcome into graph state (no prompt text)."""
    if result is None:
        return {"verified": False, "units": [], "all_required_supported": False}
    return {
        "verified": True,
        "all_required_supported": bool(result.all_required_supported),
        "answer_relevant": bool(getattr(result, "answer_relevant", False)),
        "relevance_category": str(getattr(result, "relevance_category", "") or ""),
        "units": [
            {
                "unit_id": verdict.unit_id,
                "scope": str(verdict.scope),
                "supported": bool(verdict.supported),
                "evidence_passage_ids": list(verdict.evidence_passage_ids),
                "addresses_intent": bool(getattr(verdict, "addresses_intent", False)),
                "origin": str(
                    getattr(verdict, "origin", "conversation_glue") or "conversation_glue"
                ),
                "origin_ref": dict(getattr(verdict, "origin_ref", None) or {})
                if isinstance(getattr(verdict, "origin_ref", None), dict)
                else {},
            }
            for verdict in result.units
        ],
    }


def _union_id_lists(first: Any, second: Any) -> list[str]:
    """Union two optional id lists preserving order (no fabrication)."""
    out: list[str] = []
    seen: set[str] = set()
    for source in (first, second):
        if not isinstance(source, list):
            continue
        for raw in source:
            clean = str(raw or "").strip()
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
    return out


def merge_pack_dicts(
    current: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    *,
    resolved_intent: str = "",
    conversation_context: str = "",
    budget_tokens: int | None = None,
    max_passages: int | None = None,
    information_needs: Any | None = None,
    need_ids_by_passage: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Merge new exact passages with coverage-aware budgeting (#311, #306).

    All eligible old and new candidates are unioned first (stable-id
    dedup with integrity failure on same-id/different-content, never a
    silent keep-older; duplicate passages union their ``need_ids`` /
    ``query_ids`` so shared evidence keeps all associations), then the
    combined pool is reconsidered under an explicit total token budget
    plus the pack count bound. A newly relevant source can therefore
    displace an older irrelevant one in an already full pack instead of
    being rejected for insertion order.

    Per-need associations (#311) drive budgeting round-robin so a second
    need's sole relevant passage survives the budget boundary even with
    lower lexical overlap. Generic token overlap via
    :func:`order_pack_semantically` is only an explicitly named
    lexical discovery hint for observability and never orders the
    budgeted selection, let alone constitutes ``assess_coverage`` or
    model-based re-selection (#306). After budgeting, representation is
    validated so no represented need silently loses all evidence to the
    budget boundary. Provenance and all stored passage fields are
    preserved verbatim.
    """
    from aa.corpus.budget import RETRIEVED_PASSAGES_BUDGET_TOKENS, estimate_text_tokens
    from aa.retrieval.evidence import check_passage_id_consistency, enrich_pack_provenance

    cap = int(MAX_PACK_PASSAGES if max_passages is None else max_passages)
    budget = int(RETRIEVED_PASSAGES_BUDGET_TOKENS if budget_tokens is None else budget_tokens)
    combined: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in [*list(current or []), *list(incoming or [])]:
        if not isinstance(item, dict):
            continue
        key = str(item.get("passage_id", ""))
        text = item.get("text")
        if not key or not isinstance(text, str) or not text:
            continue
        if key in combined:
            check_passage_id_consistency(key, combined[key], item)
            enrich_pack_provenance(combined[key], item)
            try:
                merged_needs = _union_id_lists(combined[key].get("need_ids"), item.get("need_ids"))
                if merged_needs:
                    combined[key]["need_ids"] = merged_needs
                merged_queries = _union_id_lists(
                    combined[key].get("query_ids"), item.get("query_ids")
                )
                if merged_queries:
                    combined[key]["query_ids"] = merged_queries
            except Exception:
                pass
            continue
        combined[key] = dict(item)
        order.append(key)
    # Explicit per-passage need map (same typed seam as retrieval)
    # supplements pack-embedded provenance without overwriting it.
    if isinstance(need_ids_by_passage, dict):
        for pid, nids in need_ids_by_passage.items():
            key = str(pid or "").strip()
            if not key or key not in combined:
                continue
            try:
                merged = _union_id_lists(combined[key].get("need_ids"), nids)
                if merged:
                    combined[key]["need_ids"] = merged
            except Exception:
                continue
    pool = [combined[key] for key in order]
    # Lexical discovery hint only (#306): generic token overlap is
    # computed for observability and explicitly never orders the
    # budgeted selection. Budgeting below follows insertion order plus
    # per-need round-robin, never lexical authority.
    context = f"{resolved_intent or ''} {conversation_context or ''}".strip()
    lexical_hint_order: list[str] = []
    if context:
        try:
            from aa.conversation.semantic_selection import (
                order_pack_semantically as _lexical_discovery_hint,
            )

            _hinted = _lexical_discovery_hint(
                pool,
                resolved_intent=str(resolved_intent or ""),
                conversation_context=str(conversation_context or ""),
            )
            lexical_hint_order = [str(item.get("passage_id", "")) for item in _hinted]
        except Exception:
            lexical_hint_order = []
    _ = lexical_hint_order
    # Coverage-aware budgeting: when need provenance exists, interleave
    # per-need best-first so each represented need keeps exposure at the
    # budget boundary; remaining slots fill in pool order.
    ordered_pool = pool
    try:
        need_order: list[str] = []
        if information_needs:
            for entry in list(information_needs):
                nid = ""
                try:
                    nid = str(
                        entry.get("need_id", "")
                        if isinstance(entry, dict)
                        else getattr(entry, "need_id", "")
                    )
                except Exception:
                    nid = ""
                nid = nid.strip()
                if nid and nid not in need_order:
                    need_order.append(nid)
        has_provenance = any(
            isinstance(item.get("need_ids"), list)
            and [n for n in item["need_ids"] if str(n).strip()]
            for item in pool
            if isinstance(item, dict)
        )
        if need_order and has_provenance:
            buckets: dict[str, list[dict[str, Any]]] = {nid: [] for nid in need_order}
            for item in pool:
                raw = item.get("need_ids", [])
                ids = (
                    [str(n).strip() for n in list(raw) if str(n or "").strip()]
                    if isinstance(raw, list)
                    else []
                )
                for nid in ids:
                    if nid in buckets and item not in buckets[nid]:
                        buckets[nid].append(item)
            interleaved: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            progressed = True
            while progressed:
                progressed = False
                for nid in need_order:
                    for candidate in list(buckets.get(nid, [])):
                        pid = str(candidate.get("passage_id", ""))
                        if pid not in seen_ids:
                            interleaved.append(candidate)
                            seen_ids.add(pid)
                            progressed = True
                            break
            for item in pool:
                pid = str(item.get("passage_id", ""))
                if pid not in seen_ids:
                    interleaved.append(item)
                    seen_ids.add(pid)
            if interleaved:
                ordered_pool = interleaved
    except Exception:
        ordered_pool = pool
    selected: list[dict[str, Any]] = []
    total = 0
    for item in ordered_pool:
        if cap > 0 and len(selected) >= cap:
            break
        try:
            need = int(estimate_text_tokens(str(item.get("text", ""))))
        except Exception:
            continue
        if need <= 0:
            continue
        if need > budget:
            continue
        if total + need > budget:
            continue
        selected.append(item)
        total += need
    # Post-budget representation validation (#306): a need represented
    # in the combined pool must not silently lose all evidence at the
    # budget boundary. Drops from an already-validated expansion fail
    # closed downstream (uncovered need, never fake coverage); the
    # warning here keeps the boundary observable.
    try:
        pool_needs: dict[str, int] = {}
        for item in pool:
            raw = item.get("need_ids", [])
            ids = (
                [str(n).strip() for n in list(raw) if str(n or "").strip()]
                if isinstance(raw, list)
                else []
            )
            for nid in ids:
                pool_needs[nid] = pool_needs.get(nid, 0) + 1
        kept_needs: set[str] = set()
        for item in selected:
            raw = item.get("need_ids", [])
            ids = (
                [str(n).strip() for n in list(raw) if str(n or "").strip()]
                if isinstance(raw, list)
                else []
            )
            kept_needs.update(ids)
        dropped = sorted(nid for nid in pool_needs if nid not in kept_needs)
        if dropped:
            logger.info(
                "evidence merge dropped need representation at budget boundary",
                extra={"dropped_need_ids": dropped, "kept": len(selected)},
            )
    except Exception:
        pass
    return selected


def compact_supported_to_envelope(
    units: Sequence[ResponseUnitDraft], result: GroundingResult | None, *, text: str
) -> str:
    """Deterministically keep leading supported units fitting the envelope."""
    if envelope_passes(text):
        return text
    by_id = verdict_by_id(result) if result is not None else {}
    kept: list[str] = []
    for unit in units:
        verdict = by_id.get(unit.unit_id)
        if verdict is not None and not bool(getattr(verdict, "supported", False)):
            continue
        candidate = " ".join([*kept, unit.text]) if kept else unit.text
        if not envelope_passes(candidate):
            break
        kept.append(unit.text)
    if kept:
        return " ".join(kept)
    return compact_text_to_envelope(text)


def strip_adjacent_quotes(
    text: str, *, pack_dicts: list[dict[str, Any]], recent: list[dict[str, Any]]
) -> str:
    """Prevent serial paging: drop verbatim quotes from adjacent ranges."""
    from aa.conversation.output_limits import extract_quoted_spans

    if not recent:
        return text
    adjacent_texts: list[str] = []
    for item in pack_dicts:
        candidate = {
            "source_id": str(item.get("source_id", item.get("source", ""))),
            "section_id": str(item.get("section_id", item.get("section", ""))),
            "char_start": item.get("char_start", 0),
            "char_end": item.get("char_end", 0),
        }

        if is_adjacent_to_recent(candidate, recent):
            passage_text = str(item.get("text", ""))
            if passage_text:
                adjacent_texts.append(passage_text)
    if not adjacent_texts:
        return text
    filtered = text
    for span in extract_quoted_spans(text):
        if not span.strip():
            continue
        if any(span in candidate for candidate in adjacent_texts):
            filtered = filtered.replace(span, "этот отрывок", 1)
    return " ".join(filtered.split()).strip()


async def _verify_draft(
    draft: str,
    pack_dicts: list[dict[str, Any]],
    *,
    verifier_model: Any,
    turn_budget_s: float | None = None,
    resolved_intent: str = "",
    user_message: str = "",
    conversation_context: str = "",
    recent: Sequence[Any] | None = None,
    context_digest: str = "",
    telemetry: dict[str, Any] | None = None,
) -> tuple[list[ResponseUnitDraft], GroundingResult | None, bool]:
    """Split and verify one draft; never raises verification errors.

    The same invocation returns groundedness and intent-relevance
    verdicts. ``turn_budget_s`` caps this verifier round with the
    remaining end-to-end turn budget; ``None`` keeps the verifier
    default. Provider 429 still propagates.

    Causality contract (kodmial/aa#436): when ``telemetry`` is supplied,
    every locally-provable rejection (split, language/leak guards,
    pre-HTTP verifier validation) and every transport/unavailability or
    negative-verdict result attaches distinct typed causes so
    ``verifier_outcome=unavailable`` no longer hides *which* boundary
    failed.
    """
    from aa.conversation.answer_causality import (
        AnswerFailureCause as _Cause,
    )
    from aa.conversation.answer_causality import (
        attach_answer_failure_cause as _attach,
    )
    from aa.conversation.answer_causality import (
        cause_for_empty_candidate as _empty_candidate,
    )
    from aa.conversation.answer_causality import cause_from_exception as _cause_from_exc
    from aa.conversation.answer_causality import (
        guard_cause_for_verifier_locale_message as _locale,
    )

    try:
        units = split_response_units(draft)
    except (ResponseUnitError, ValueError) as exc:
        logger.info("v2 draft split failed", extra={"category": "split-invalid"})
        _ = exc
        if telemetry is not None:
            _attach(telemetry, _Cause.bounded("split-invalid", "split", "local"))
        return [], None, False
    if not units:
        if telemetry is not None:
            _attach(telemetry, _empty_candidate(stage="split"))
        return [], None, False
    if not contains_cyrillic(draft):
        logger.info("v2 draft failed language/leak guard")
        if telemetry is not None:
            _attach(
                telemetry,
                _Cause.bounded("guard-language", "verification", "local", detail="draft-language"),
            )
        return units, None, False
    matched_rule = _matched_internal_rule(draft)
    if matched_rule:
        logger.info("v2 draft failed language/leak guard")
        if telemetry is not None:
            # Privacy-safe attribution only: the closed rule id and stage
            # travel, never the draft text or the raw matched span.
            _attach(
                telemetry,
                _Cause.bounded(
                    "guard-internal-terms",
                    "verification",
                    "local",
                    detail=f"rule:{matched_rule}",
                ),
            )
        return units, None, False

    async def _invoke_verifier() -> Any:
        # Backward-compatible: scripted test doubles may predate the
        # canonical digest parameter; retry without it on TypeError.
        try:
            if turn_budget_s is None:
                return await run_verifier(
                    units,
                    pack_dicts,
                    model=verifier_model,
                    resolved_intent=resolved_intent,
                    user_message=user_message,
                    conversation_context=conversation_context,
                    recent=recent,
                    answer_text=draft,
                    context_digest=context_digest,
                )
            return await run_verifier(
                units,
                pack_dicts,
                model=verifier_model,
                turn_budget_s=turn_budget_s,
                resolved_intent=resolved_intent,
                user_message=user_message,
                conversation_context=conversation_context,
                recent=recent,
                answer_text=draft,
                context_digest=context_digest,
            )
        except TypeError as exc:
            if "context_digest" not in str(exc) and "unexpected keyword" not in str(exc):
                raise
            if turn_budget_s is None:
                return await run_verifier(
                    units,
                    pack_dicts,
                    model=verifier_model,
                    resolved_intent=resolved_intent,
                    user_message=user_message,
                    conversation_context=conversation_context,
                    recent=recent,
                    answer_text=draft,
                )
            return await run_verifier(
                units,
                pack_dicts,
                model=verifier_model,
                turn_budget_s=turn_budget_s,
                resolved_intent=resolved_intent,
                user_message=user_message,
                conversation_context=conversation_context,
                recent=recent,
                answer_text=draft,
            )

    try:
        result = await _invoke_verifier()
    except (VerifierValidationError, ValueError) as exc:
        # Single-round verifier (kodmial/aa#190, #380): run_verifier runs
        # one batched round (or one bounded concurrent per-unit round on
        # capability-incompatible models) of minimal boolean decisions. A
        # validation-shaped failure fails closed immediately here without
        # re-running planner/retrieval/answer: only a verdict passing
        # full Pydantic + completeness + cite/quote/checksum gates is
        # accepted. Provider or transport
        # failures below never retry here (the model adapter already
        # exhausted primary/fallback).
        logger.info("v2 verification failed closed", extra={"category": "verifier-invalid"})
        if telemetry is not None:
            # Locally-provable pre-HTTP rejections stay distinct from
            # model/parse validation failures (kodmial/aa#436).
            _attach(telemetry, _locale(str(exc)))
        _ = exc
        return units, None, False
    except Exception as exc:  # provider/transient/timeout after fallback
        from aa.opencode.errors import OpenCodeRateLimitError as _VerifyRateLimit

        if isinstance(exc, (_VerifyRateLimit, asyncio.CancelledError)):
            # Provider 429 retires the runner; never collapse to unavailable.
            raise
        logger.info("v2 verifier unavailable", extra={"category": type(exc).__name__})
        if telemetry is not None:
            _attach(telemetry, _cause_from_exc(exc, stage="verification"))
        return units, None, False
    if not result.all_required_supported:
        if telemetry is not None:
            # Verdict *completeness* is separate from verdict *polarity*.
            # ``validate_grounding_result`` already guarantees one verdict
            # per response unit, so a result with at least one verdict and
            # no unavailable units is a complete terminal verdict whose
            # units were judged unsupported. An empty verdict set produced
            # no decision at all and is missing, never unsupported. Only
            # units that never produced a decision (transport/schema
            # outage) make the verdict set genuinely incomplete.
            unavailable_unit_ids = tuple(getattr(result, "unavailable_unit_ids", ()) or ())
            verdict_units = tuple(getattr(result, "units", ()) or ())
            if verdict_units and not unavailable_unit_ids:
                _attach(
                    telemetry,
                    _Cause.bounded("verdict-unsupported", "verification", "verification"),
                )
            elif len(unavailable_unit_ids) == len(verdict_units):
                _attach(
                    telemetry,
                    _Cause.bounded("verdict-missing", "verification", "verification"),
                )
            else:
                _attach(
                    telemetry,
                    _Cause.bounded(
                        "verifier-incomplete-verdict",
                        "verification",
                        "verification",
                        detail="required-support",
                    ),
                )
        return units, result, False
    if any(not verdict.supported for verdict in result.units):
        if telemetry is not None:
            _attach(
                telemetry, _Cause.bounded("verdict-unsupported", "verification", "verification")
            )
        return units, result, False
    if not bool(getattr(result, "answer_relevant", False)):
        if telemetry is not None:
            _attach(telemetry, _Cause.bounded("verdict-irrelevant", "verification", "verification"))
        return units, result, False
    return units, result, True


async def run_v2_answer_turn(
    *,
    user_message: str,
    summary: str,
    recent: list[BaseMessage],
    evidence_pack: list[dict[str, Any]],
    answer_model: Any,
    verifier_model: Any,
    planner_model: Any | None = None,
    retrieval_index: Any | None = None,
    retrieval_config: Any | None = None,
    recent_quote_ranges: list[dict[str, Any]] | None = None,
    max_repair_rounds: int = MAX_TARGETED_REPAIR_ROUNDS,
    initial_query_count: int | None = None,
    upstream_latency_ms: float = 0.0,
    planner_reason: str | None = None,
    planner_outcome_raw: str | None = None,
    turn_trace_id: str | None = None,
    planner_mode: str | None = None,
    resolved_intent: str | None = None,
    whole_turn_judge_model: Any | None = None,
    conversation_context: dict[str, Any] | None = None,
    resolved_turn: dict[str, Any] | None = None,
    context_digest: str | None = None,
    selection_events: dict[str, Any] | None = None,
    turn_dag: Any | None = None,
) -> dict[str, Any]:
    """Run draft -> verify -> bounded repair -> envelope for one turn.

    Returns ``{"text": ..., "units": ..., "verification": ...,
    "rounds": ..., "recent_quote_ranges": ..., "telemetry": ...}``.
    The returned text is always natural Russian inside the #83 envelope,
    with no unsupported substantive claim and no internal mechanics
    leaked. ``telemetry`` is a privacy-safe stage outcome + latency
    snapshot (counts/latencies/outcomes only, never user text or
    evidence text) so planner, retrieval, answer, verifier, repair and
    delivery stages can be distinguished in live qualification.

    ``upstream_latency_ms`` carries the already-spent graph-turn cost
    (planner + retrieval, measured upstream) so this phase can enforce
    the end-to-end turn budget (recurrence 10); callers without upstream
    state pass ``0.0`` and behave exactly as before.
    """
    turn_started = time.perf_counter()
    try:
        upstream_spent_s = max(0.0, float(upstream_latency_ms) / 1000.0)
    except (TypeError, ValueError):
        upstream_spent_s = 0.0
    from aa.conversation.answer_adequacy import (
        ADEQUACY_FAIL as _ADEQ_FAIL,
    )
    from aa.conversation.answer_adequacy import (
        ADEQUACY_PASS as _ADEQ_PASS,
    )
    from aa.conversation.answer_adequacy import (
        FAILURE_BUDGET_EXCEEDED as _FAIL_BUDGET,
    )
    from aa.conversation.answer_adequacy import (
        FAILURE_REPAIR_FAILED as _FAIL_REPAIR,
    )
    from aa.conversation.answer_adequacy import (
        assess_turn_adequacy as _assess_adequacy,
    )
    from aa.conversation.answer_adequacy import (
        build_generic_fallback_queries as _build_recovery,
    )
    from aa.conversation.answer_adequacy import (
        effective_request as _effective_request_fn,
    )
    from aa.conversation.answer_adequacy import (
        is_conversational_plan as _is_conversational,
    )
    from aa.conversation.answer_adequacy import (
        new_turn_trace_id as _new_trace_id,
    )
    from aa.conversation.answer_adequacy import (
        planner_reason_for as _planner_reason_for,
    )
    from aa.conversation.answer_adequacy import (
        runtime_sha as _runtime_sha,
    )

    recent_ranges = [dict(item) for item in (recent_quote_ranges or []) if isinstance(item, dict)]
    pack = [dict(item) for item in evidence_pack if isinstance(item, dict)]
    # Authoritative pack integrity before any answer/verifier model call
    # (kodmial/aa#310): corrupt packs fail here, before generation and
    # before verification, including every repair path below. Empty pack
    # (glue/user-report) passes.
    try:
        from aa.conversation.evidence_integrity import validate_book_pack_for_model_use

        validate_book_pack_for_model_use(pack)
    except Exception as exc:
        from aa.conversation.answer_causality import AnswerFailureCause as _PackCause
        from aa.conversation.failures import TurnFailed as _PackTurnFailed

        _ = exc
        _pack_telemetry: dict[str, Any] = {
            "answer_outcome": "failed",
            "verifier_outcome": "skipped",
            "failure_category": "evidence-integrity",
        }
        attach_failure_cause(
            _pack_telemetry,
            _PackCause.bounded(
                "evidence-integrity-invalid", "evidence-integrity", "local", detail="pre-model"
            ),
        )
        raise _PackTurnFailed(
            "evidence-integrity",
            "evidence pack invalid before any model call",
            telemetry=_pack_telemetry,
        ) from exc
    # Lexical discovery-hint ordering over the broad Evidence Pack
    # (issue #295 heuristic, #311 provenance, #306 discovery-only):
    # reorder by generic intent relevance without dropping any passage,
    # so decisive deep-ranked material surfaces for generation and
    # verification while the full pack stays available. Deterministic
    # and model-free here (the retrieval layer already applied the same
    # promotion); a dedicated selection-model pass may reorder again
    # upstream without ever pruning before budgeting. This is explicitly
    # a lexical discovery hint, never a model semantic verdict and never
    # coverage authority (#306).
    _pack_order = "fused"
    try:
        from aa.conversation.semantic_selection import (
            order_pack_semantically as _lexical_discovery_hint_order,
        )

        _order_intent = str(resolved_intent or "").strip() or " ".join(user_message.split()).strip()
        if pack and _order_intent:
            pack = _lexical_discovery_hint_order(
                pack, resolved_intent=_order_intent, conversation_context=str(summary or "")
            )
            _pack_order = "lexical_discovery_hint"
            logger.debug(
                "evidence pack lexically reordered",
                extra={"passages": len(pack)},
            )
        else:
            logger.debug(
                "evidence pack lexical reorder skipped; fused order kept",
                extra={"pack_empty": not pack, "intent_empty": not _order_intent},
            )
    except Exception as exc:
        _pack_order = "fused-fallback"
        logger.debug(
            "evidence pack lexical reorder failed; fused order kept",
            extra={"category": type(exc).__name__},
        )
    initial_pack_empty = not pack
    initial_pack_passages = len(pack)
    _query_hint = int(initial_query_count) if isinstance(initial_query_count, int) else 0
    _raw_reason_in = str(planner_reason or planner_outcome_raw or "")
    if _raw_reason_in:
        _effective_reason = (
            _raw_reason_in
            if _raw_reason_in
            in (
                "legitimate-glue",
                "substantive-with-queries",
                "provider-error",
                "timeout",
                "invalid",
                "unknown",
            )
            else _planner_reason_for(_query_hint, _raw_reason_in)
        )
    else:
        _effective_reason = _planner_reason_for(_query_hint, "ok" if _query_hint else "empty")
    # Model-driven turn understanding: the planner already resolved the
    # intent. When upstream did not supply a mode, derive it from the
    # reason without inspecting text; provider errors never count as glue.
    _mode = str(planner_mode or "").strip()
    if not _mode:
        _mode = (
            "conversational"
            if _effective_reason == "legitimate-glue" and _query_hint == 0
            else "retrieval"
        )
    _resolved_intent = str(resolved_intent or "").strip()
    if not _resolved_intent:
        _resolved_intent = " ".join(user_message.split()).strip()
    try:
        _resolved_request = _effective_request_fn(
            resolved_intent=_resolved_intent, user_message=user_message
        )
    except Exception:
        _resolved_request = user_message
    # Canonical shared view (#305): planner, selector, generator, repair
    # and verifier consume the same resolved-turn bytes and digest. The
    # canonical context (when supplied by the graph) is authoritative;
    # legacy ad-hoc assembly remains only for direct calls. Tail-preserving
    # truncation keeps end-of-message conditions; no stage secretly clips
    # first-N while claiming the same digest.
    _canonical_source: dict[str, Any] | None = None
    if isinstance(resolved_turn, dict) and resolved_turn.get("conversation_context"):
        try:
            _canonical_source = dict(resolved_turn["conversation_context"])
        except Exception:
            _canonical_source = None
    elif isinstance(conversation_context, dict) and conversation_context.get("snapshot_version"):
        _canonical_source = dict(conversation_context)
    _canonical_digest = str(context_digest or "")
    if not _canonical_digest and isinstance(resolved_turn, dict):
        _canonical_digest = str(resolved_turn.get("context_digest", "") or "")
    if _canonical_source is not None:
        try:
            from aa.conversation.conversation_context import canonical_model_view as _cc_view
            from aa.conversation.conversation_context import (
                truncate_preserving_tail as _cc_tail,
            )

            _view = _cc_view(_canonical_source)
            _conversation_context = str(_view.get("combined", "") or "")
            _recent_texts = [
                line for line in str(_view.get("conversation", "")).splitlines() if line.strip()
            ]
            # Resolve the canonical intent for downstream prompts.
            if (
                isinstance(resolved_turn, dict)
                and str(resolved_turn.get("resolved_intent", "")).strip()
            ):
                _resolved_intent = " ".join(str(resolved_turn["resolved_intent"]).split()).strip()
                try:
                    _resolved_request = _effective_request_fn(
                        resolved_intent=_resolved_intent, user_message=user_message
                    )
                except Exception:
                    _resolved_request = user_message
        except Exception:
            _canonical_source = None
    if _canonical_source is None:
        from aa.conversation.conversation_context import truncate_preserving_tail as _cc_tail

        _recent_texts = []
        for _msg in list(recent or []):
            _content = getattr(_msg, "content", "")
            if isinstance(_content, str) and _content.strip():
                _recent_texts.append(_cc_tail(_content.strip(), 1200))
        _conversation_context = _cc_tail(
            " ".join([summary.strip(), *_recent_texts[-8:]]).strip(), 4000
        )
    # Schema-only glue decision: conversational mode with zero queries.
    try:
        _proven_glue = bool(_is_conversational(mode=_mode, query_count=_query_hint))
    except Exception:
        _proven_glue = bool(_mode == "conversational" and _query_hint == 0)
    _trace_id = str(turn_trace_id or _new_trace_id())

    # Single coherent semantic work plan (kodmial/aa#380): one
    # budget-aware plan plus the privacy-safe critical-path DAG for
    # this turn. The caller (LangGraph answer node) shares its
    # graph-level DAG so planner/retrieval/answer/verifier/judge stages
    # record on one per-turn hashed id; direct callers get a fresh DAG.
    # The DAG stores counts/digests/durations only, never text.
    try:
        from aa.conversation.semantic_work_plan import SemanticTurnDAG as _PlanDAG
        from aa.conversation.semantic_work_plan import digest_bytes as _digest_bytes
        from aa.conversation.semantic_work_plan import estimate_tokens_for_chars as _estimate_tokens
        from aa.conversation.semantic_work_plan import new_work_plan as _new_work_plan

        _dag = turn_dag if isinstance(turn_dag, _PlanDAG) else _PlanDAG()
        _plan = _new_work_plan(_dag)
    except Exception:
        from aa.conversation.semantic_work_plan import SemanticTurnDAG as _PlanDAG
        from aa.conversation.semantic_work_plan import digest_bytes as _digest_bytes
        from aa.conversation.semantic_work_plan import estimate_tokens_for_chars as _estimate_tokens
        from aa.conversation.semantic_work_plan import new_work_plan as _new_work_plan

        _dag = _PlanDAG()
        _plan = _new_work_plan(_dag)
    try:
        from aa.conversation.verifier import model_supports_batched_verifier as _batched_capable

        _verifier_mode = (
            "batched-single-round"
            if bool(_batched_capable(verifier_model))
            else "per-unit-concurrent-fallback"
        )
    except Exception:
        _verifier_mode = "per-unit-concurrent-fallback"
    # Validated-decision reuse within the same turn (kodmial/aa#380):
    # a byte-identical draft reverified against a digest-identical pack
    # reuses its verdicts without a new model call. Keyed by exact
    # digests only, never text.
    _verified_cache: dict[
        tuple[str, str], tuple[list[ResponseUnitDraft], GroundingResult | None, bool]
    ] = {}
    _verifier_cache_hits = 0

    def _supported_book_unit_count(result: GroundingResult | None) -> int:
        """Count supported non-unavailable book units (progress marker)."""
        if result is None:
            return 0
        try:
            unavailable = set(getattr(result, "unavailable_unit_ids", ()) or ())
            count = 0
            for verdict in list(getattr(result, "units", []) or []):
                if str(getattr(verdict, "unit_id", "")) in unavailable:
                    continue
                if str(getattr(verdict, "scope", "")) == "book" and bool(
                    getattr(verdict, "supported", False)
                ):
                    count += 1
            return count
        except Exception:
            return 0

    # Truthful selection route (#312): derived exclusively from executed
    # selection events, never from pack size or heuristic ordering. A
    # nonempty pack with only the local lexical discovery hint reports
    # ``lexical_fallback``; an empty/no-run stage reports
    # ``selection_unavailable``/``not_requested``. Only a real selector
    # model verdict yields ``model_selection``.
    _selection_events: dict[str, Any] = (
        dict(selection_events) if isinstance(selection_events, dict) else {}
    )
    if _selection_events:
        try:
            from aa.conversation.retrieval_node import (
                selection_route_from_metadata as _route_from_events,
            )

            _selection_route = _route_from_events(_selection_events)
        except Exception:
            _selection_route = "selection_unavailable"
    elif initial_pack_empty and (_proven_glue or _query_hint == 0):
        _selection_route = "not_requested"
    elif initial_pack_empty:
        _selection_route = "selection_unavailable"
    else:
        _selection_route = "lexical_fallback"
    _semantic_applied = bool(_selection_route == "model_selection")
    if _selection_route == "model_selection":
        _truthful_pack_order = "model_selection"
    elif _selection_route == "lexical_fallback":
        _truthful_pack_order = "lexical_fallback"
    else:
        _truthful_pack_order = _selection_route
    _deep_promoted = False
    try:
        if _semantic_applied and bool(_selection_events.get("selection_deep_rank_gt16", False)):
            _deep_promoted = True
    except Exception:
        _deep_promoted = False
    try:
        from aa.conversation.finalization import evidence_digest_for_pack as _pack_digest_fn

        _pack_digest = _pack_digest_fn(pack)
    except Exception:
        _pack_digest = ""
    _evidence_source_ids: list[str] = []
    try:
        seen_sources: set[str] = set()
        for item in pack:
            sid = str(item.get("source_id", "") or "")
            if sid and sid not in seen_sources:
                seen_sources.add(sid)
                _evidence_source_ids.append(sid)
        _evidence_source_ids = sorted(_evidence_source_ids)[:16]
    except Exception:
        _evidence_source_ids = []

    def _event_count(name: str) -> int:
        try:
            value = _selection_events.get(name, [])
            return len(value) if isinstance(value, list) else 0
        except Exception:
            return 0

    telemetry: dict[str, Any] = {
        "planner_outcome": "skipped-initial",
        "planner_latency_ms": 0.0,
        "planner_query_count": 0,
        "planner_reason": _effective_reason,
        "retrieval_outcome": "skipped-initial" if not pack else "preloaded",
        "retrieval_latency_ms": 0.0,
        "retrieval_passages": initial_pack_passages,
        "retrieval_over_budget": False,
        "answer_outcome": "unknown",
        "answer_latency_ms": 0.0,
        "answer_rounds": 0,
        "verifier_outcome": "unknown",
        "verifier_latency_ms": 0.0,
        "verifier_unavailable_units": 0,
        "repair_rounds": 0,
        "repair_budget_exceeded": False,
        "turn_budget_exceeded": False,
        "total_latency_ms": 0.0,
        "initial_pack_empty": initial_pack_empty,
        "answer_generation_window": initial_pack_passages,
        "evidence_window_omitted_generation": 0,
        "evidence_window_omitted_verifier": 0,
        "semantic_selection_applied": _semantic_applied,
        "pack_order": _truthful_pack_order,
        "selection_route": _selection_route,
        "lexical_pack_hint": _pack_order,
        "semantic_deep_rank_promoted": _deep_promoted,
        "evidence_discovered": _event_count("discovered_ids"),
        "evidence_previewed": _event_count("previewed_ids"),
        "evidence_read": _event_count("read_ids"),
        "evidence_selected_in_pack": initial_pack_passages,
        "evidence_used_in_answer": 0,
        "evidence_quoted_to_user": 0,
        "evidence_delivered": "pending-delivery",
        "pack_digest": _pack_digest,
        "evidence_source_ids": list(_evidence_source_ids),
        "coverage_status": str(_selection_events.get("coverage_status", "unknown") or "unknown"),
        # Actual executed retrieval path (kodmial/aa#525): the owner needs
        # the real mode/fallback/call/timing/token split in production
        # telemetry, not an inference from the feature flag.
        "retrieval_mode": str(
            _selection_events.get(
                "retrieval_mode", "not_requested" if not _selection_events else "legacy"
            )
            or "legacy"
        )[:32],
        "fastpath_attempted": bool(_selection_events.get("fastpath_attempted", False)),
        "fallback_reason": str(_selection_events.get("fallback_reason", "") or "")[:64],
        "retrieval_llm_call_count": int(_selection_events.get("LLM_call_count", 0) or 0),
        "retrieval_selector_ms": float(_selection_events.get("selector_ms", 0.0) or 0.0),
        "retrieval_coverage_ms": float(_selection_events.get("coverage_ms", 0.0) or 0.0),
        "retrieval_total_ms": float(_selection_events.get("total_ms", 0.0) or 0.0),
        "retrieval_pack_tokens": int(_selection_events.get("total_tokens", 0) or 0),
        "retrieval_provider_call_count": int(_selection_events.get("provider_call_count", 0) or 0),
        "adequacy_repair_reason": "",
        "delivery_outcome": "provisional-certified",
        "adequacy_verdict": "unknown",
        "failure_category": "",
        "answers_request": False,
        "technically_grounded": False,
        "qualified": False,
        "turn_trace_id": _trace_id,
        "runtime_sha": _runtime_sha(),
        "context_digest": _canonical_digest,
    }

    def _record_adequacy(
        *,
        reply_text: str,
        verification_state: dict[str, Any] | None,
    ) -> None:
        """Assess the whole turn and record split statuses in telemetry."""
        try:
            assessment = _assess_adequacy(
                user_message=user_message,
                reply=reply_text,
                evidence_pack=pack,
                grounding_result=verification_state,
                planner_reason=str(telemetry.get("planner_reason", _effective_reason)),
                verifier_outcome=str(telemetry.get("verifier_outcome", "unknown")),
                unavailable_units=int(telemetry.get("verifier_unavailable_units", 0) or 0),
                turn_budget_exceeded=bool(telemetry.get("turn_budget_exceeded", False)),
                planner_mode=_mode,
                resolved_intent=_resolved_intent,
                planner_query_count=_query_hint,
            )
        except Exception as exc:
            # Fail closed: an assessment error on a substantive turn must
            # never fall through as unknown and serve as success.
            logger.info(
                "v2 adequacy assessment failed closed",
                extra={"category": type(exc).__name__},
            )
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            return
        telemetry["adequacy_verdict"] = assessment.verdict
        # Preserve a concrete earlier failure category (for example a
        # recovery or repair failure) instead of overwriting it with the
        # generic adequacy label for the same turn.
        if not str(telemetry.get("failure_category", "") or "").strip():
            telemetry["failure_category"] = assessment.failure_category
        telemetry["answers_request"] = bool(assessment.answers_request)
        telemetry["technically_grounded"] = bool(assessment.technically_grounded)
        telemetry["qualified"] = bool(
            assessment.verdict == _ADEQ_PASS and assessment.answers_request
        )

    def _safe_assess_adequacy(
        *,
        reply_text: str,
        verification_state: dict[str, Any] | None,
        verifier_outcome: str | None = None,
    ) -> Any:
        """Assess adequacy without ever falling through on unknown.

        Direct adequacy reads (repair gate) must fail closed like
        ``_record_adequacy``: an assessment error on a substantive turn
        returns an explicit failure instead of raising or serving the
        candidate as success. Pure glue keeps its pass.
        """
        try:
            return _assess_adequacy(
                user_message=user_message,
                reply=reply_text,
                evidence_pack=pack,
                grounding_result=verification_state,
                planner_reason=str(telemetry.get("planner_reason", _effective_reason)),
                verifier_outcome=str(
                    verifier_outcome
                    if verifier_outcome is not None
                    else telemetry.get("verifier_outcome", "unknown")
                ),
                unavailable_units=int(telemetry.get("verifier_unavailable_units", 0) or 0),
                turn_budget_exceeded=bool(telemetry.get("turn_budget_exceeded", False)),
                planner_mode=_mode,
                resolved_intent=_resolved_intent,
                planner_query_count=_query_hint,
            )
        except Exception as exc:
            logger.info(
                "v2 adequacy assessment failed closed",
                extra={"category": type(exc).__name__},
            )
            from aa.conversation.answer_adequacy import AdequacyAssessment as _AdequacyCls

            if _proven_glue:
                return _AdequacyCls(
                    substantive_request=False,
                    technically_grounded=False,
                    answers_request=True,
                    verdict=_ADEQ_PASS,
                    failure_category="",
                    verified_book_units=0,
                    evidence_passages=len(pack),
                )

            try:
                verified = len(
                    [
                        item
                        for item in (
                            (verification_state or {}).get("units", [])
                            if isinstance(verification_state, dict)
                            else []
                        )
                        if isinstance(item, dict)
                        and item.get("scope") == "book"
                        and item.get("supported") is True
                        and item.get("evidence_passage_ids")
                    ]
                )
            except Exception:
                verified = 0
            return _AdequacyCls(
                substantive_request=True,
                technically_grounded=False,
                answers_request=False,
                verdict=_ADEQ_FAIL,
                failure_category=_FAIL_REPAIR,
                verified_book_units=verified,
                evidence_passages=len(pack),
            )

    def _end_to_end_elapsed_s() -> float:
        """Already-spent graph-turn time: upstream plus this phase."""
        return upstream_spent_s + (time.perf_counter() - turn_started)

    def _remaining_budget_s() -> float:
        """Remaining end-to-end budget for further model calls."""
        return _effective_turn_budget_s() - _end_to_end_elapsed_s()

    def _mark_turn_budget_exceeded() -> None:
        telemetry["turn_budget_exceeded"] = True
        telemetry["repair_budget_exceeded"] = True

    def _sync_evidence_lifecycle() -> None:
        """Sync per-stage evidence counts from the executed path (no text)."""
        try:
            telemetry["evidence_selected_in_pack"] = len(pack)
            telemetry["retrieval_passages"] = len(pack)
        except Exception:
            pass
        try:
            current_result = result  # noqa: F821 - bound later in the turn
        except NameError:
            return
        try:
            if current_result is None:
                telemetry["evidence_used_in_answer"] = 0
                return
            used = 0
            for verdict in list(getattr(current_result, "units", []) or []):
                try:
                    if str(getattr(verdict, "scope", "")) == "book" and bool(
                        getattr(verdict, "supported", False)
                    ):
                        ids = list(getattr(verdict, "evidence_passage_ids", []) or [])
                        if [pid for pid in ids if str(pid).strip()]:
                            used += 1
                except Exception:
                    continue
            telemetry["evidence_used_in_answer"] = int(used)
        except Exception:
            pass

    def _finish_telemetry() -> None:
        telemetry["total_latency_ms"] = round((time.perf_counter() - turn_started) * 1000.0, 1)
        try:
            telemetry["repair_rounds"] = rounds
        except NameError:
            telemetry["repair_rounds"] = int(telemetry.get("repair_rounds", 0))
        # Single coherent work-plan evidence (kodmial/aa#380): the
        # privacy-safe critical-path DAG snapshot plus plan
        # description ride in telemetry (counts/digests/durations
        # only, never user/book text). Provider timeout/cancellation
        # censorship for Gate E is captured here as explicit counts,
        # never hidden inside a generic clarification outcome.
        try:
            telemetry["verifier_round_mode"] = _verifier_mode
            telemetry["verifier_cache_hits"] = int(_verifier_cache_hits)
            telemetry["semantic_work_plan"] = _plan.describe()
            _dag_snapshot = _dag.snapshot()
            telemetry["semantic_dag"] = _dag_snapshot
            _attempts = 0
            _timeouts = 0
            _cancelled = 0
            _rate_limited = 0
            for _op in _dag_snapshot.get("ops", []) or []:
                if isinstance(_op, dict):
                    try:
                        _attempts += int(_op.get("attempts", 0) or 0)
                        _timeouts += int(_op.get("timeouts", 0) or 0)
                        _cancelled += int(_op.get("cancellations", 0) or 0)
                        _rate_limited += int(_op.get("rate_limits", 0) or 0)
                    except (TypeError, ValueError):
                        continue
            telemetry["provider_attempts"] = int(_attempts)
            telemetry["provider_timeouts"] = int(_timeouts)
            telemetry["provider_cancellations"] = int(_cancelled)
            telemetry["provider_rate_limits"] = int(_rate_limited)
        except Exception:
            pass
        try:
            telemetry["evidence_window_omitted_generation"] = 0
            telemetry["evidence_window_omitted_verifier"] = 0
            telemetry["retrieval_passages"] = len(pack)
        except Exception:
            pass
        try:
            _sync_evidence_lifecycle()
        except Exception:
            pass
        # Consistency assertion: historical flags derive exclusively
        # from executed selection events, never from pack size.
        try:
            route_now = str(telemetry.get("selection_route", ""))
            applied_now = bool(telemetry.get("semantic_selection_applied", False))
            if applied_now != (route_now == "model_selection"):
                telemetry["semantic_selection_applied"] = bool(route_now == "model_selection")
            order_now = str(telemetry.get("pack_order", ""))
            if route_now == "model_selection" and order_now != "model_selection":
                telemetry["pack_order"] = "model_selection"
            elif route_now in ("lexical_fallback", "selection_unavailable", "not_requested"):
                if order_now not in (
                    "lexical_fallback",
                    "selection_unavailable",
                    "not_requested",
                ):
                    telemetry["pack_order"] = route_now
        except Exception:
            pass
        # Graph completion is provisional certification, never delivery
        # acknowledgment (#312): confirmed delivery arrives only via
        # transport receipts.
        try:
            telemetry["evidence_delivered"] = "pending-delivery"
            telemetry["delivery_outcome"] = "provisional-certified"
        except Exception:
            pass

    rounds = 0

    # No silent empty-evidence success (kodmial/aa#251): a planner error
    # is never legitimate glue. When the pack is empty and the turn is
    # not positively proven glue, perform one bounded recovery against
    # the canonical RU book using the actual turn context (never canned
    # generic queries), then generate and recheck from the rebuilt pack.
    if not pack and retrieval_index is not None and not _proven_glue:
        _needs_recovery = _effective_reason in (
            "provider-error",
            "timeout",
            "invalid",
            "unknown",
            "legitimate-glue",
        ) or (initial_query_count is None or _query_hint == 0)
        if _needs_recovery:
            try:
                from aa.conversation.conversation_context import truncate_preserving_tail as _r_tail

                _recovery_recent = []
                for _msg in list(recent or [])[-2:]:
                    _content = getattr(_msg, "content", "")
                    if isinstance(_content, str) and _content.strip():
                        _recovery_recent.append(_r_tail(_content.strip(), 200))
                _recovery_queries = _build_recovery(
                    user_message, summary=summary, recent=_recovery_recent
                )
            except Exception:
                _recovery_queries = []
            if _recovery_queries:
                try:
                    from aa.retrieval.evidence import RetrievalConfig

                    _active_cfg = (
                        retrieval_config if retrieval_config is not None else RetrievalConfig()
                    )
                    # One shared async read/coverage loop (#306): the
                    # empty-pack recovery traverses the same
                    # discover/select/read/assess/expand/search_more
                    # mechanism as normal and safety repair retrieval, not
                    # a legacy synchronous rank-only bypass. The genuine
                    # user request stays the retrieval intent; no control
                    # instruction travels here.
                    _rec_needs: Any = None
                    _rec_qmap: Any = None
                    try:
                        if isinstance(resolved_turn, dict):
                            raw_needs = resolved_turn.get("information_needs", None)
                            _rec_needs = list(raw_needs) if isinstance(raw_needs, list) else None
                            raw_qmap = resolved_turn.get("query_need_map", None)
                            _rec_qmap = list(raw_qmap) if isinstance(raw_qmap, list) else None
                    except Exception:
                        _rec_needs, _rec_qmap = None, None
                    from aa.conversation.retrieval_node import (
                        aretrieve_with_semantic_selection as _shared_recovery_retrieve,
                    )
                    from aa.conversation.retrieval_node import pack_to_state as _pack_state

                    _rec_started = time.perf_counter()
                    _rec_pack = await _shared_recovery_retrieve(
                        retrieval_index,
                        list(_recovery_queries),
                        config=_active_cfg,
                        resolved_intent=_resolved_request,
                        conversation_context=_conversation_context,
                        user_message=user_message,
                        selection_model=planner_model,
                        information_needs=_rec_needs,
                        query_need_map=_rec_qmap,
                    )
                    _, _rec_dicts = _pack_state(_rec_pack)
                    telemetry["retrieval_latency_ms"] = round(
                        float(telemetry.get("retrieval_latency_ms", 0.0) or 0.0)
                        + (time.perf_counter() - _rec_started) * 1000.0,
                        1,
                    )
                    if _rec_dicts:
                        pack = merge_pack_dicts(
                            pack,
                            _rec_dicts,
                            resolved_intent=_resolved_intent,
                            conversation_context=_conversation_context,
                            information_needs=_rec_needs,
                        )
                        telemetry["retrieval_passages"] = len(pack)
                        telemetry["retrieval_outcome"] = "recovered"
                        telemetry["answer_generation_window"] = len(pack)
                        logger.info(
                            "v2 empty-pack recovery rebuilt evidence",
                            extra={"passages": len(pack)},
                        )
                    else:
                        telemetry["retrieval_outcome"] = "empty-after-recovery"
                except Exception as exc:
                    from aa.opencode.errors import OpenCodeRateLimitError as _RecoveryRateLimit

                    if isinstance(exc, (_RecoveryRateLimit, asyncio.CancelledError)):
                        raise
                    logger.info(
                        "v2 empty-pack recovery failed",
                        extra={"category": type(exc).__name__},
                    )
                    telemetry["retrieval_outcome"] = "recovery-failed"

    def _generation_window(
        active_pack: list[dict[str, Any]], *, wider: bool = False
    ) -> list[dict[str, Any]]:
        """Send all retrieved book passages to OpenCode, without rank slicing.

        The same source-complete Evidence Pack is used for initial drafts
        and revisions. Relevance selection belongs to retrieval/reranking,
        not an arbitrary top-N cutoff in answer generation.
        """
        del wider  # Backwards-compatible repair caller; no narrower window.
        return apply_answer_generation_window(active_pack)

    async def _draft_with_pack(
        active_pack: list[dict[str, Any]],
        prompt_text: str,
        *,
        wider: bool = False,
        safety_policy: str = "",
    ) -> str | None:
        from aa.opencode.errors import OpenCodeRateLimitError

        # End-to-end guard (recurrence 10): bound this attempt by the
        # remaining turn budget, not just the stage budget, so a slow
        # upstream cannot stack a full second 10s tail on top. No new
        # model call starts when the remaining slice cannot usefully
        # serve one; the caller serves narrowed/retry instead.
        remaining = _remaining_budget_s()
        # Deadline-aware plan check before issuing the provider call
        # (kodmial/aa#380): the single coherent work plan owns the
        # minimum-slice decision with identical numeric behavior.
        if not _plan.allows_provider_call(
            remaining_s=remaining, need_s=TURN_ANSWER_MIN_SLICE_S
        ) or (remaining < TURN_ANSWER_MIN_SLICE_S):
            logger.info(
                "v2 answer attempt skipped for end-to-end budget",
                extra={"category": "answer-turn-budget"},
            )
            _mark_turn_budget_exceeded()
            telemetry["answer_outcome"] = "failed"
            from aa.conversation.answer_causality import AnswerFailureCause as _BudgetCause

            attach_failure_cause(
                telemetry,
                _BudgetCause.bounded("budget-exhausted", "generation", "budget", detail="pre-call"),
            )
            return None
        attempt_budget = min(float(current_time_policy().answer_draft_attempt_budget_s), remaining)
        try:
            _evidence_chars_for_answer = sum(
                len(str(item.get("text", "") or ""))
                for item in active_pack
                if isinstance(item, dict)
            )
        except Exception:
            _evidence_chars_for_answer = 0
        from aa.conversation.semantic_work_plan import notify_stage as _notify_stage

        _notify_stage("answer")
        _dag.start_op("answer")
        _dag.provider_attempt(
            "answer",
            input_tokens=_estimate_tokens(len(str(prompt_text or "")) + _evidence_chars_for_answer),
        )
        # Re-validate on every draft, including repair paths (kodmial/aa#310):
        # merged/recovered packs fail before any answer LLM call.
        try:
            from aa.conversation.evidence_integrity import validate_book_pack_for_model_use

            validate_book_pack_for_model_use(active_pack)
        except Exception as exc:
            logger.info(
                "v2 answer pack integrity failed closed",
                extra={"category": type(exc).__name__},
            )
            telemetry["answer_outcome"] = "failed"
            from aa.conversation.answer_causality import AnswerFailureCause as _PackCause

            attach_failure_cause(
                telemetry,
                _PackCause.bounded(
                    "evidence-integrity-invalid", "evidence-integrity", "local", detail="pre-model"
                ),
            )
            return None
        passages = state_passages_to_prompt(_generation_window(active_pack, wider=wider))
        started = time.perf_counter()
        try:
            draft_call = generate_draft(
                model=answer_model,
                recent=recent,
                summary=summary,
                passages=passages,
                user_message=prompt_text,
                safety_policy=safety_policy,
                resolved_intent=_resolved_intent,
                conversation_context=_canonical_source,
            )
            text = (
                await draft_call
                if _turn_time_limits_disabled()
                else await asyncio.wait_for(draft_call, timeout=attempt_budget)
            )
            telemetry["answer_latency_ms"] = round(
                float(telemetry.get("answer_latency_ms", 0.0) or 0.0)
                + (time.perf_counter() - started) * 1000.0,
                1,
            )
            telemetry["answer_rounds"] = int(telemetry.get("answer_rounds", 0)) + 1
            _dag.record_token_usage("answer", output_tokens=_estimate_tokens(len(text)))
            _dag.finish_op("answer", ok=True, category="draft-ok")
            return text
        except OpenCodeRateLimitError:
            # Provider 429 retires the runner; never collapse to retry.
            _dag.provider_rate_limited("answer")
            _dag.finish_op("answer", ok=False, category="provider-429")
            raise
        except asyncio.CancelledError:
            _dag.provider_cancelled("answer")
            _dag.finish_op("answer", ok=False, category="cancelled")
            raise
        except TimeoutError:
            # Caller-observed answer deadline (recurrence 9): the single
            # draft attempt hung past budget while sibling stages are
            # bounded. Fail fast with no second in-turn model call: the
            # recurrence-8 minimal retry accumulated (10s + second serve
            # pushed answer p95 to 15.1s and max past the single-call
            # tail) and its weak prompt could verify unsupported and
            # clarify. Upstream serves the natural retry reply (distinct
            # from the generic clarification, preserving no-collapse and
            # diversity) instead of grinding the provider tail. A fast
            # provider timeout below keeps the same fail-to-retry path.
            logger.info(
                "v2 answer attempt timed out; fail-fast retry reply used",
                extra={"category": "answer-attempt-timeout"},
            )
            telemetry["answer_latency_ms"] = round(
                float(telemetry.get("answer_latency_ms", 0.0) or 0.0)
                + (time.perf_counter() - started) * 1000.0,
                1,
            )
            telemetry["answer_rounds"] = int(telemetry.get("answer_rounds", 0)) + 1
            telemetry["answer_outcome"] = "failed"
            from aa.conversation.answer_causality import AnswerFailureCause as _TimeoutCause

            attach_failure_cause(
                telemetry,
                _TimeoutCause.bounded(
                    "provider-timeout", "generation", "provider", detail="attempt-deadline"
                ),
            )
            _dag.provider_timeout("answer")
            _dag.finish_op("answer", ok=False, category="attempt-timeout")
            return None
        except Exception as exc:
            logger.info("v2 answer generation failed", extra={"category": type(exc).__name__})
            telemetry["answer_outcome"] = "failed"
            from aa.conversation.answer_causality import cause_from_exception as _exc_cause

            attach_failure_cause(telemetry, _exc_cause(exc, stage="generation"))
            _dag.finish_op("answer", ok=False, category=type(exc).__name__)
            return None

    async def _verify_with_telemetry(
        draft_text: str,
        active_pack: list[dict[str, Any]],
        *,
        turn_budget_s: float | None = None,
    ) -> tuple[list[ResponseUnitDraft], GroundingResult | None, bool]:
        nonlocal _verifier_cache_hits

        started = time.perf_counter()
        try:
            _draft_digest = _digest_bytes(str(draft_text or "").encode("utf-8"))
        except Exception:
            _draft_digest = ""
        try:
            from aa.conversation.finalization import (
                evidence_digest_for_pack as _pack_digest_for_verify,
            )

            _pack_digest_key = str(_pack_digest_for_verify(active_pack) or "")
        except Exception:
            _pack_digest_key = ""
        _cache_key = (_draft_digest, _pack_digest_key)
        if _draft_digest and _pack_digest_key and _cache_key in _verified_cache:
            # Same-turn validated-decision reuse (kodmial/aa#380): a
            # byte-identical draft against a digest-identical immutable
            # pack reuses its verdicts with no new provider call.
            _verifier_cache_hits += 1
            telemetry["verifier_cache_hits"] = int(_verifier_cache_hits)
            logger.info("v2 verifier cache hit reused validated decisions")
            telemetry["verifier_latency_ms"] = round(
                telemetry["verifier_latency_ms"] + (time.perf_counter() - started) * 1000.0, 1
            )
            return _verified_cache[_cache_key]
        try:
            _verify_evidence_chars = sum(
                len(str(item.get("text", "") or ""))
                for item in active_pack
                if isinstance(item, dict)
            )
        except Exception:
            _verify_evidence_chars = 0
        from aa.conversation.semantic_work_plan import notify_stage as _notify_stage

        _notify_stage("verifier")
        _dag.start_op("verifier")
        _dag.provider_attempt(
            "verifier",
            input_tokens=_estimate_tokens(len(str(draft_text or "")) + _verify_evidence_chars),
        )
        try:
            try:
                triple = await _verify_draft(
                    draft_text,
                    active_pack,
                    verifier_model=verifier_model,
                    turn_budget_s=turn_budget_s,
                    resolved_intent=_resolved_intent,
                    user_message=user_message,
                    conversation_context=_conversation_context,
                    recent=list(recent or []),
                    context_digest=_canonical_digest,
                    telemetry=telemetry,
                )
            except Exception as exc:
                from aa.opencode.errors import OpenCodeRateLimitError as _VerifyRateLimit

                if isinstance(exc, _VerifyRateLimit):
                    _dag.provider_rate_limited("verifier")
                    _dag.finish_op("verifier", ok=False, category="provider-429")
                elif isinstance(exc, asyncio.CancelledError):
                    _dag.provider_cancelled("verifier")
                    _dag.finish_op("verifier", ok=False, category="cancelled")
                elif isinstance(exc, TimeoutError):
                    _dag.provider_timeout("verifier")
                    _dag.finish_op("verifier", ok=False, category="round-timeout")
                else:
                    _dag.finish_op("verifier", ok=False, category=type(exc).__name__)
                raise
            _cached_units, _cached_result, _cached_passed = triple
            if _draft_digest and _pack_digest_key:
                _verified_cache[_cache_key] = triple
            # One batched round ships the pack once; the per-unit
            # fallback ships it once per unit. Record both the canonical
            # size and the actually materialized bytes so repeated
            # transfers stay visible.
            _verify_unit_count = len(_cached_units)
            if _verifier_mode == "batched-single-round":
                _verify_materialized = _verify_evidence_chars
            else:
                _verify_materialized = _verify_evidence_chars * max(1, _verify_unit_count)
            _dag.record_verifier_round(
                unit_count=_verify_unit_count,
                evidence_chars=_verify_evidence_chars,
                materialized_chars=_verify_materialized,
            )
            if _cached_result is None:
                _dag.finish_op("verifier", ok=False, category="unavailable")
            elif _cached_passed:
                _dag.finish_op("verifier", ok=True, category="passed")
            else:
                _dag.finish_op("verifier", ok=True, category="unsupported-or-partial")
            return triple
        finally:
            telemetry["verifier_latency_ms"] = round(
                telemetry["verifier_latency_ms"] + (time.perf_counter() - started) * 1000.0, 1
            )

    # Architecture-level conversational fast-path (kodmial/aa#377
    # systemic recurrence 1 for
    # ``C:live-meta-direct-1:live-production-path`` on exact main
    # db14541 run 38297999328 with repair_turns=6, repair_rounds=6,
    # answer_rounds=32, budget_exceeded=5, clarifications=13 and two
    # turns with unavailable verifier units): every planner-certified
    # conversational turn previously paid the full substantive cost
    # first -- one answer draft with an empty Evidence Pack plus one
    # full per-unit verifier round -- and only then fell back to a
    # model-composed dialogue reply. That sequential draft+verify
    # sequence burns the shared answer/verifier budget on turns that
    # need no book evidence, exposes them to verifier transport
    # outages and turn-budget expiry, and converts a direct natural
    # meta reply into a clarification/retry that Gate C counts as
    # live-meta-direct failure while clean siblings pass, moving the
    # same fingerprint across SHAs and paraphrases. Certification
    # patches (#362 telemetry, #290 unavailable narrowing) cannot
    # converge while the mechanism still routes glue through the
    # substantive pipeline. A planner-certified conversational turn
    # therefore serves exactly one model-composed dialogue reply
    # directly, with no draft, no verifier round, no repair loop and
    # no extra judge round beyond the misclassification overturn
    # guard. Generic schema signal only (conversational mode with
    # zero queries, legitimate-glue reason, empty pack); no text,
    # keyword, stem, step-number, token-overlap or exact-question
    # branching. The live production graph always supplies the
    # separately instantiated whole-turn judge, so the overturn guard
    # below runs there; judge-less direct callers keep the historical
    # draft+verify path so no misclassification signal is weakened.
    if (
        _proven_glue
        and not pack
        and _effective_reason == "legitimate-glue"
        and whole_turn_judge_model is not None
    ):
        if _remaining_budget_s() < TURN_ANSWER_MIN_SLICE_S:
            _mark_turn_budget_exceeded()
            telemetry["answer_outcome"] = "retry-turn-budget"
            telemetry["verifier_outcome"] = "skipped-turn-budget"
            _finish_telemetry()
            raise TurnFailed(
                "turn-budget-exceeded",
                "end-to-end budget spent before conversational reply",
                telemetry=dict(telemetry),
            )
        # kodmial/aa#448: the fast conversational branch is the only
        # ``generate_dialogue_reply`` call that historically dropped the
        # telemetry sink, so the typed ``answer_failure_cause`` recorded
        # for an empty candidate / provider exception / local guard was
        # lost and the turn surfaced as a generic
        # ``conversational-generation-failed``. Every dialogue-generation
        # call must carry the same telemetry carrier.
        _fast_dialogue = await generate_dialogue_reply(
            user_message=user_message,
            summary=summary,
            recent=list(recent or []),
            answer_model=answer_model,
            telemetry=telemetry,
        )
        if _fast_dialogue is None:
            telemetry["answer_outcome"] = "conversational-generation-failed"
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed(
                "conversational-generation-failed",
                "no dialogue candidate",
                telemetry=dict(telemetry),
            )
        try:
            from aa.conversation.whole_turn_judge import judge_whole_turn as _fast_judge

            _fast_slice = _remaining_budget_s()
            if _fast_slice < TURN_VERIFIER_MIN_SLICE_S:
                telemetry["adequacy_verdict"] = _ADEQ_FAIL
                if not str(telemetry.get("failure_category", "") or "").strip():
                    telemetry["failure_category"] = _FAIL_REPAIR
                telemetry["answers_request"] = False
                telemetry["technically_grounded"] = False
                telemetry["qualified"] = False
                _finish_telemetry()
                raise TurnFailed(
                    "fallback-judge-skipped-budget",
                    "insufficient budget for fast-path guard",
                    telemetry=dict(telemetry),
                )
            _fast_probe = _fast_dialogue if _fast_dialogue.strip() else user_message
            _fast_verdict = await _fast_judge(
                resolved_intent=_resolved_request,
                reply=_fast_probe,
                context=_conversation_context,
                model=whole_turn_judge_model,
            )
            telemetry["independent_judge_substantive"] = bool(
                _fast_verdict.contains_substantive_claim
            )
            if bool(_fast_verdict.contains_substantive_claim):
                logger.info(
                    "v2 conversational fast-path withheld by whole-turn judge",
                    extra={"category": "fallback-substantive-overturn"},
                )
                telemetry["adequacy_verdict"] = _ADEQ_FAIL
                if not str(telemetry.get("failure_category", "") or "").strip():
                    telemetry["failure_category"] = _FAIL_REPAIR
                telemetry["answers_request"] = False
                telemetry["technically_grounded"] = False
                telemetry["qualified"] = False
                _finish_telemetry()
                raise TurnFailed(
                    "fallback-substantive-overturn",
                    "judge withheld fast-path fallback",
                    telemetry=dict(telemetry),
                )
        except TurnFailed:
            raise
        except Exception as exc:
            logger.info(
                "v2 fast-path judge failed closed",
                extra={"category": type(exc).__name__},
            )
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed(
                "fallback-judge-error",
                "whole-turn judge unavailable for fast-path guard",
                telemetry=dict(telemetry),
            ) from exc
        telemetry["outbound_safety"] = "pass"
        telemetry["answer_outcome"] = "conversational-generated"
        telemetry["verifier_outcome"] = "skipped"
        telemetry["adequacy_verdict"] = _ADEQ_PASS
        telemetry["answers_request"] = True
        telemetry["technically_grounded"] = False
        telemetry["qualified"] = True
        _finish_telemetry()
        return {
            "text": _fast_dialogue,
            "units": [],
            "verification": grounding_result_to_state(None),
            "rounds": 0,
            "recent_quote_ranges": recent_ranges,
            "telemetry": dict(telemetry),
            "evidence_pack": list(pack),
        }

    draft = await _draft_with_pack(pack, user_message)
    if draft is None:
        telemetry["answer_outcome"] = "failed"
        telemetry["verifier_outcome"] = "skipped"
        if _proven_glue:
            _dialogue = await generate_dialogue_reply(
                user_message=user_message,
                summary=summary,
                recent=list(recent or []),
                answer_model=answer_model,
                telemetry=telemetry,
            )
            if _dialogue is not None:
                # Conversational delivery contract (kodmial/aa#362): a
                # planner-certified glue turn whose initial draft never
                # materialized (timeout, budget, transient) still serves
                # one model-composed dialogue reply. The served subset
                # carries the same certified conversational telemetry as
                # the main fallback (adequacy pass, answers True,
                # qualified True), so Gate C judges the sent text plus
                # this snapshot as a direct meta reply instead of a
                # generic missing-telemetry failure. Generic,
                # turn-independent, never an exact-question rule.
                telemetry["outbound_safety"] = "pass"
                telemetry["answer_outcome"] = "conversational-generated"
                telemetry["adequacy_verdict"] = _ADEQ_PASS
                telemetry["answers_request"] = True
                telemetry["technically_grounded"] = False
                telemetry["qualified"] = True
                _finish_telemetry()
                return {
                    "text": _dialogue,
                    "units": [],
                    "verification": grounding_result_to_state(None),
                    "rounds": 0,
                    "recent_quote_ranges": recent_ranges,
                    "telemetry": dict(telemetry),
                    "evidence_pack": list(pack),
                }
        _finish_telemetry()
        raise TurnFailed(
            "answer-failed", "answer model produced no draft", telemetry=dict(telemetry)
        )

    def _verifier_round_budget() -> float | None:
        """Remaining end-to-end slice for one verifier round.

        Returns ``None`` when the full verifier default applies (fast
        turn: remaining covers the whole stage budget, so behavior is
        byte-identical to before), otherwise the reduced remaining
        slice. Callers skip the round entirely when the slice cannot
        usefully serve one verifier call. The stage default comes from
        the shared time policy so operators can adjust it without edits.
        """
        verifier_budget = float(current_time_policy().verifier_turn_budget_s)

        remaining = _remaining_budget_s()
        if remaining >= verifier_budget:
            return None
        return max(0.0, remaining)

    def _verifier_slice_ready(verifier_slice: float | None) -> bool:
        """Whether a verifier slice can serve one call (``None`` = default)."""
        return verifier_slice is None or verifier_slice >= TURN_VERIFIER_MIN_SLICE_S

    def _local_guard_repair_admitted() -> bool:
        """Whether one same-pack repair can afford both of its phases.

        Regeneration and its mandatory re-verification share the same
        end-to-end budget, so admission requires the answer slice and the
        verifier slice up front. This avoids spending the verifier budget
        on a regeneration that would then be skipped as a doomed
        ``failed`` repair. The actual verifier slice is recomputed after
        regeneration because the call itself consumes time; if it can no
        longer serve a verifier call, the repair fails closed and is
        reported as ``budget-blocked`` (not as a content failure) without
        attempting a doomed re-verification.
        """
        return _remaining_budget_s() >= TURN_ANSWER_MIN_SLICE_S and _verifier_slice_ready(
            _verifier_round_budget()
        )

    def _retry_cause_for_outcome(outcome: str) -> Any:
        """Typed local cause for a skipped verifier round (no guessing)."""
        from aa.conversation.answer_causality import AnswerFailureCause as _SkipCause

        if "budget" in str(outcome or ""):
            return _SkipCause.bounded(
                "verifier-skipped-turn-budget",
                "verification",
                "budget",
                detail="pre-round-slice",
            )
        return _SkipCause.bounded("unknown", "verification", "unknown", detail="round-skip")

    def _retry_outcome(*, verifier_outcome: str) -> dict[str, Any]:
        """Fail the turn as a typed unsuccessful outcome (never canned text)."""
        telemetry["verifier_outcome"] = verifier_outcome
        attach_failure_cause(
            telemetry,
            _retry_cause_for_outcome(verifier_outcome),
        )
        if not str(telemetry.get("failure_category", "") or "").strip():
            telemetry["failure_category"] = _FAIL_BUDGET
        _finish_telemetry()
        raise TurnFailed(
            verifier_outcome or "verifier-unavailable",
            "verifier round skipped",
            telemetry=dict(telemetry),
        )

    _substantive_judge_calls = 0
    _dialogue_rescue_attempts = 0
    # Deterministic per-turn verdict cache (kodmial/aa#372): regen and
    # narrowing frequently re-present byte-identical text. A cached
    # verdict for the same normalized digest is reused without a new
    # model call, so the common serve path costs exactly one judge
    # round. Digests only, never text.
    _judge_rejected_digests: set[str] = set()
    _judge_approved_digests: set[str] = set()

    async def _substantive_judge_rejects(candidate_text: str) -> bool:
        """Whether the internal whole-turn judge rejects a substantive candidate.

        Systemic repair (kodmial/aa#372): the verifier's per-unit
        ``addresses_intent`` and the qualification judge's whole-turn
        ``helpful`` are two independent model judgments that diverge
        stochastically. Successive scenario families (background
        restatement, greeting glue, irrelevant citation) each passed one
        and failed the other, so prompt-wording alignment cannot
        converge. The same judge invocation that live qualification runs
        must therefore gate delivery on the production path.

        Convergence breaker (kodmial/aa#375): exact-main history for
        ``C:live-book-grounding-substantive-drinking-2:live-production-path``
        (grounding, relevance, helpfulness, empty-telemetry and
        budget-exceeded surfaces across successive mains, latest run
        38288847872 with retrieval p95 61s, total p95 at the 105s turn
        budget, repair_turns=3, budget_exceeded=2) proves the smallest
        architecture invariant is joint budget neutrality, not wording:
        every added sequential provider round pushes tail turns over the
        shared deadline and collapses them to budget-exceeded grounding
        failures, so wording alignment can never converge while the
        mechanism adds the latency that creates the next failure. This
        gate is therefore budget-neutral: it never launches a judge round
        once the 50s repair budget or the end-to-end turn budget is
        spent, and it never consumes the downstream verifier slice (the
        call cap is carved out of remaining budget after reserving that
        slice). Skipping the judge then preserves the existing
        adequacy/verifier path instead of adding rounds.

        Returns True only on an explicit available negative verdict
        (helpful False or addresses_intent False). A missing judge
        model, an exhausted per-turn call bound, a spent repair or
        turn budget, a missing budget slice, a call timeout, a transport
        outage, or an unavailable verdict preserves the existing adequacy
        path (False): this gate only ever withholds an unhelpful delivery
        in favor of the existing bounded regen/narrow/fail path, never
        invents a success. No prompt, reply, or evidence text enters
        telemetry; only the boolean verdicts travel. Provider 429 and
        cancellation always propagate for runner lifecycle recovery.
        """
        nonlocal _substantive_judge_calls
        if whole_turn_judge_model is None:
            return False
        candidate = (candidate_text or "").strip()
        if not candidate:
            return False
        try:
            digest = safety_candidate_fingerprint(candidate)
        except Exception:
            digest = ""
        if digest and digest in _judge_rejected_digests:
            return True
        if digest and digest in _judge_approved_digests:
            return False
        if _substantive_judge_calls >= SUBSTANTIVE_JUDGE_MAX_CALLS:
            return False
        # Breaker (kodmial/aa#375): a judge-demanded regen is another
        # sequential provider round. Once the repair budget or the
        # end-to-end turn budget is spent, demanding it only converts an
        # attributable adequacy outcome into a budget-exceeded collapse.
        try:
            if (time.perf_counter() - turn_started) > _effective_repair_budget_s():
                return False
        except Exception:
            pass
        try:
            if _end_to_end_elapsed_s() > _effective_turn_budget_s():
                return False
        except Exception:
            pass
        remaining = _remaining_budget_s()
        if remaining < TURN_VERIFIER_MIN_SLICE_S:
            return False
        try:
            from aa.conversation.whole_turn_judge import (
                JUDGE_INDEPENDENCE_LIMITATION as _JUDGE_LIMIT,
            )
            from aa.conversation.whole_turn_judge import judge_whole_turn as _judge_turn
            from aa.opencode.errors import OpenCodeRateLimitError as _JudgeRateLimit
        except Exception:
            return False
        telemetry["judge_independence_limitation"] = _JUDGE_LIMIT
        # Breaker (kodmial/aa#375): carve the call cap out of remaining
        # budget after reserving the downstream verifier slice, so one
        # judge round can never consume the slice the verifier round
        # needs to complete. A turn too close to the deadline keeps its
        # adequacy outcome instead of grinding into budget-exceeded.
        # The single coherent work plan owns this slice (kodmial/aa#380)
        # with identical numeric behavior.
        cap = _plan.judge_slice(remaining)
        if cap <= 0:
            return False
        _substantive_judge_calls += 1
        _dag.start_op("whole_turn_judge")
        _dag.provider_attempt(
            "whole_turn_judge",
            input_tokens=_estimate_tokens(
                len(_resolved_request or "") + len(candidate) + len(_conversation_context or "")
            ),
        )
        try:
            judge_call = _judge_turn(
                resolved_intent=_resolved_request,
                reply=candidate,
                context=_conversation_context,
                model=whole_turn_judge_model,
            )
            judgement = (
                await judge_call
                if _turn_time_limits_disabled()
                else await asyncio.wait_for(judge_call, timeout=cap)
            )
        except _JudgeRateLimit:
            _dag.provider_rate_limited("whole_turn_judge")
            _dag.finish_op("whole_turn_judge", ok=False, category="provider-429")
            raise
        except asyncio.CancelledError:
            _dag.provider_cancelled("whole_turn_judge")
            _dag.finish_op("whole_turn_judge", ok=False, category="cancelled")
            raise
        except Exception as exc:
            logger.info(
                "v2 substantive judge unavailable; adequacy path preserved",
                extra={"category": type(exc).__name__},
            )
            if isinstance(exc, TimeoutError):
                _dag.provider_timeout("whole_turn_judge")
            _dag.finish_op("whole_turn_judge", ok=False, category=type(exc).__name__)
            return False
        _dag.record_judge_round()
        try:
            available = bool(getattr(judgement, "available", False))
            helpful = bool(getattr(judgement, "helpful", False))
            addresses = bool(getattr(judgement, "addresses_intent", False))
            substantive = bool(getattr(judgement, "contains_substantive_claim", False))
        except Exception:
            _dag.finish_op("whole_turn_judge", ok=False, category="verdict-invalid")
            return False
        _dag.finish_op("whole_turn_judge", ok=True, category="judged")
        telemetry["independent_judge_helpful"] = helpful
        telemetry["independent_judge_addresses_intent"] = addresses
        telemetry["independent_judge_substantive"] = substantive
        if not available:
            return False
        if digest:
            if helpful and addresses:
                _judge_approved_digests.add(digest)
                return False
            _judge_rejected_digests.add(digest)
            logger.info(
                "v2 substantive candidate withheld by whole-turn judge",
                extra={"category": "substantive-judge-reject"},
            )
            return True
        if helpful and addresses:
            return False
        logger.info(
            "v2 substantive candidate withheld by whole-turn judge",
            extra={"category": "substantive-judge-reject"},
        )
        return True

    async def _judge_reconciled_dialogue(
        candidate_text: str,
        candidate_units: list[ResponseUnitDraft] | None,
        candidate_result: GroundingResult | None,
        *,
        allow_absent_result: bool = False,
    ) -> bool:
        """Whether two model judgments agree the candidate is pure dialogue.

        Systemic repair (kodmial/aa#385): the recurrent
        ``C:live-meta-direct-1:live-production-path`` collapse is a
        planner-mode coupling, not wording. Every narrow patch certified
        one planner-certified glue path (telemetry, narrowing, fast-path)
        but delivery still gated on the planner's stochastic
        conversational/retrieval bit plus an empty pack. A meta paraphrase
        whose planner emits queries (or whose retrieval returns an
        irrelevant pack) therefore collapses to clarification while clean
        siblings pass, moving the same fingerprint across SHAs with
        repair_turns/budget_exceeded/clarifications stable. This helper
        decouples delivery from that single bit: the verifier's
        per-unit scope and the separately instantiated whole-turn judge
        must independently agree the served candidate carries no
        substantive claim, while mechanical guards hold. Substantive
        requests keep strict grounding (any book-scoped unit, any
        judge substantive flag, or any unavailable unit fails closed to
        the historical path). Budget-neutral: at most one bounded judge
        call on the collapse path only, skipped when either budget is
        spent or the remaining slice cannot serve one call. No
        exact-question, keyword, stem, step-number, token-overlap or
        handcrafted semantic predicates; only model verdicts plus
        mechanical output guards.

        ``allow_absent_result`` is reserved for a freshly generated
        no-evidence dialogue reply, which by construction has no verifier
        verdict. Every substantive path still requires the verdict: when a
        result is present its unavailable units and book scopes keep the
        same fail-closed meaning.
        """
        nonlocal _substantive_judge_calls
        if whole_turn_judge_model is None:
            return False
        candidate = (candidate_text or "").strip()
        if not candidate:
            return False
        try:
            from aa.conversation.failures import is_service_error as _is_svc385
        except Exception:
            return False
        if _is_svc385(candidate):
            return False
        if not contains_cyrillic(candidate) or leaks_internal_terms(candidate):
            return False
        if not envelope_passes(candidate):
            return False
        if not certify_outbound_safety(candidate):
            return False
        if candidate_result is None:
            if not allow_absent_result:
                return False
        else:
            try:
                unavailable_ids = set(getattr(candidate_result, "unavailable_unit_ids", ()) or ())
            except Exception:
                return False
            if unavailable_ids:
                return False
            try:
                has_book_scope = any(
                    str(getattr(item, "scope", "")) == "book"
                    for item in (candidate_result.units or [])
                )
            except Exception:
                return False
            if has_book_scope:
                return False
        # Verifier units alone never prove dialogue: an empty unit list
        # carries no scope signal, so the judge must still certify.
        if _substantive_judge_calls >= SUBSTANTIVE_JUDGE_MAX_CALLS:
            return False
        try:
            if (time.perf_counter() - turn_started) > _effective_repair_budget_s():
                return False
            if _end_to_end_elapsed_s() > _effective_turn_budget_s():
                return False
        except Exception:
            return False
        remaining = _remaining_budget_s()
        if remaining < TURN_VERIFIER_MIN_SLICE_S:
            return False
        try:
            from aa.conversation.whole_turn_judge import (
                JUDGE_INDEPENDENCE_LIMITATION as _JUDGE_LIMIT385,
            )
            from aa.conversation.whole_turn_judge import judge_whole_turn as _judge385
            from aa.opencode.errors import OpenCodeRateLimitError as _JudgeRL385
        except Exception:
            return False
        telemetry["judge_independence_limitation"] = _JUDGE_LIMIT385
        cap = _plan.judge_slice(remaining)
        if cap <= 0:
            return False
        try:
            digest = safety_candidate_fingerprint(candidate)
        except Exception:
            digest = ""
        if digest and digest in _judge_approved_digests:
            # A previously approved digest still needs its substantive
            # flag: approval alone does not prove dialogue.
            pass
        _substantive_judge_calls += 1
        _dag.start_op("whole_turn_judge")
        _dag.provider_attempt(
            "whole_turn_judge",
            input_tokens=_estimate_tokens(
                len(_resolved_request or "") + len(candidate) + len(_conversation_context or "")
            ),
        )
        try:
            judge_call_385 = _judge385(
                resolved_intent=_resolved_request,
                reply=candidate,
                context=_conversation_context,
                model=whole_turn_judge_model,
            )
            judgement = (
                await judge_call_385
                if _turn_time_limits_disabled()
                else await asyncio.wait_for(judge_call_385, timeout=cap)
            )
        except _JudgeRL385:
            _dag.provider_rate_limited("whole_turn_judge")
            _dag.finish_op("whole_turn_judge", ok=False, category="provider-429")
            raise
        except asyncio.CancelledError:
            _dag.provider_cancelled("whole_turn_judge")
            _dag.finish_op("whole_turn_judge", ok=False, category="cancelled")
            raise
        except Exception as exc:
            logger.info(
                "v2 reconciled dialogue judge unavailable",
                extra={"category": type(exc).__name__},
            )
            if isinstance(exc, TimeoutError):
                _dag.provider_timeout("whole_turn_judge")
            _dag.finish_op("whole_turn_judge", ok=False, category=type(exc).__name__)
            return False
        _dag.record_judge_round()
        try:
            available = bool(getattr(judgement, "available", False))
            helpful = bool(getattr(judgement, "helpful", False))
            addresses = bool(getattr(judgement, "addresses_intent", False))
            substantive = bool(getattr(judgement, "contains_substantive_claim", False))
        except Exception:
            _dag.finish_op("whole_turn_judge", ok=False, category="verdict-invalid")
            return False
        _dag.finish_op("whole_turn_judge", ok=True, category="judged")
        telemetry["independent_judge_helpful"] = helpful
        telemetry["independent_judge_addresses_intent"] = addresses
        telemetry["independent_judge_substantive"] = substantive
        if not available:
            return False
        if helpful and addresses and not substantive:
            if digest:
                _judge_approved_digests.add(digest)
            return True
        if digest:
            _judge_rejected_digests.add(digest)
        return False

    async def _fresh_dialogue_rescue() -> str | None:
        """Generate and judge-certify one fresh no-evidence dialogue reply.

        Qualification #7 / kodmial/aa#535: a truthful assistant
        identity/capability turn can reach the substantive pipeline when
        the planner emits retrieval, then fail verification because a
        claim-free non-book unit was judged unsupported. Additional book
        evidence cannot make that wording supported, so full repair only
        spends provider rounds before the delivered reply becomes a
        service error. When the verifier reports a complete verdict set
        with no book scope, an explicit assistant-capability origin, no
        unavailable unit and no supported salvage, one fresh dialogue
        reply is generated with an empty Evidence Pack and admitted only
        when the independently instantiated whole-turn judge certifies it
        helpful, intent-addressing and claim-free. The rejected draft is
        never reused: it may carry the unsupported unit or a leak/safety
        rejection. Bounded per turn and skipped when the judge call cap
        or either budget is spent.
        """
        nonlocal _dialogue_rescue_attempts
        if whole_turn_judge_model is None:
            return None
        if _dialogue_rescue_attempts >= 2:
            return None
        if _substantive_judge_calls >= SUBSTANTIVE_JUDGE_MAX_CALLS:
            return None
        try:
            if (time.perf_counter() - turn_started) > _effective_repair_budget_s():
                return None
            if _end_to_end_elapsed_s() > _effective_turn_budget_s():
                return None
        except Exception:
            return None
        if _remaining_budget_s() < max(TURN_ANSWER_MIN_SLICE_S, TURN_VERIFIER_MIN_SLICE_S):
            return None
        _dialogue_rescue_attempts += 1
        candidate = await generate_dialogue_reply(
            user_message=user_message,
            summary=summary,
            recent=list(recent or []),
            answer_model=answer_model,
            telemetry=telemetry,
        )
        if candidate is None:
            return None
        if await _judge_reconciled_dialogue(candidate, None, None, allow_absent_result=True):
            return candidate
        return None

    telemetry["answer_outcome"] = "draft-ok"
    verifier_slice = _verifier_round_budget()
    if verifier_slice is not None and verifier_slice < TURN_VERIFIER_MIN_SLICE_S:
        # End-to-end guard (recurrence 10): a slow upstream plus a slow
        # answer already consumed the turn. Starting a verifier round
        # that cannot complete would grind into turn-budget expiry and
        # clarify as unavailable (the recurrence-10 C mechanism) while
        # breaching the E SLO. Fail fast with no verifier call: the
        # natural retry reply preserves no-collapse and diversity.
        logger.info(
            "v2 verifier round skipped for end-to-end budget",
            extra={"category": "verifier-turn-budget"},
        )
        _mark_turn_budget_exceeded()
        return _retry_outcome(verifier_outcome="skipped-turn-budget")
    units, result, passed = await _verify_with_telemetry(draft, pack, turn_budget_s=verifier_slice)
    if result is not None:
        telemetry["verifier_unavailable_units"] = len(result.unavailable_unit_ids)
    # Issue #450: a locally-guarded draft never reached the semantic
    # verifier, so ``verifier_outcome`` must say so instead of flattening
    # every ``result is None`` shape into ``unavailable``. The typed
    # cause chain keeps the concrete boundary; only the status label
    # changes here.
    _initial_local_guard_reason = _typed_local_guard_reason(telemetry)
    if passed:
        telemetry["verifier_outcome"] = "passed"
    elif result is None:
        telemetry["verifier_outcome"] = (
            "local-guard" if _initial_local_guard_reason else "unavailable"
        )
    elif result.unavailable_unit_ids:
        telemetry["verifier_outcome"] = "partial-unavailable"
    else:
        telemetry["verifier_outcome"] = "unsupported"
    current_draft: str = draft

    # Bounded same-pack regeneration after an initial LOCAL guard
    # rejection (issue #450): the historical path skipped all repair for
    # every ``result is None`` turn, so a guard-rejected substantive draft
    # collapsed to a generic service error while the already-fetched,
    # integrity-verified Evidence Pack could still support a clean
    # Russian answer. Admission is deliberately narrow: only a typed
    # local-guard initial rejection, only a nonempty trustworthy pack,
    # only when the remaining original per-turn budget permits, and at
    # most one regeneration attempt. The regeneration reuses exactly this
    # pack, the original resolved intent and the unchanged conversation
    # history (no re-planning, no new retrieval, no third-party provider,
    # no extra call on already-successful turns). The scoped instruction
    # travels only in the separate <safety_policy> block, never merged
    # into the user request. The regenerated candidate is reverified
    # under the unchanged verifier and final answer gates and can fail
    # closed like any other candidate; the original typed reason stays
    # authoritative in the cause chain either way.
    telemetry["local_guard_initial_rejection"] = bool(_initial_local_guard_reason)
    telemetry["local_guard_regen_attempts"] = 0
    telemetry["local_guard_repair_status"] = "none"
    if (
        not passed
        and _initial_local_guard_reason
        and pack
        and telemetry["local_guard_regen_attempts"] < LOCAL_GUARD_REPAIR_MAX_REGENERATIONS
    ):
        if not _local_guard_repair_admitted():
            telemetry["local_guard_repair_status"] = "budget-blocked"
            _mark_turn_budget_exceeded()
            logger.info(
                "v2 local-guard repair skipped for end-to-end budget",
                extra={
                    "category": "local-guard-repair-budget",
                },
            )
        else:
            # ``wider`` only selects a generation window; the pre-provided
            # pack is reused as-is and this call never re-plans or
            # retrieves (the same-pack guarantee of issue #450).
            _guard_regen = await _draft_with_pack(
                pack,
                user_message,
                wider=True,
                safety_policy=_LOCAL_GUARD_REPAIR_POLICY,
            )
            if _guard_regen is None:
                telemetry["local_guard_regen_attempts"] = 1
                telemetry["local_guard_repair_status"] = "attempted"
                logger.info(
                    "v2 local-guard repair regeneration produced no draft",
                    extra={"category": "local-guard-repair-no-draft"},
                )
            else:
                telemetry["local_guard_regen_attempts"] = 1
                telemetry["local_guard_repair_status"] = "attempted"
                # Admission reserved both slices up front; refresh the
                # verifier slice for the actual call because regeneration
                # consumed time.
                _guard_slice = _verifier_round_budget()
                if not _verifier_slice_ready(_guard_slice):
                    # ``current_draft`` still holds the original leaky
                    # draft, but ``passed`` remains False, so no
                    # finalization path can serve it. The turn fails
                    # closed on the original local-guard cause instead.
                    telemetry["local_guard_repair_status"] = "budget-blocked"
                    logger.info(
                        "v2 local-guard repair re-verify skipped for end-to-end budget",
                        extra={"category": "local-guard-repair-budget"},
                    )
                    _mark_turn_budget_exceeded()
                else:
                    (
                        _guard_units,
                        _guard_result,
                        _guard_passed,
                    ) = await _verify_with_telemetry(_guard_regen, pack, turn_budget_s=_guard_slice)
                    if _guard_result is not None:
                        telemetry["verifier_unavailable_units"] = len(
                            _guard_result.unavailable_unit_ids
                        )
                    if _guard_passed:
                        # Served subset uses the same verified pack and the
                        # same verifier verdicts; repair counted explicitly.
                        current_draft = _guard_regen
                        units, result, passed = _guard_units, _guard_result, True
                        telemetry["verifier_outcome"] = "passed-after-repair-existing-pack"
                        telemetry["local_guard_repair_status"] = "served"
                        logger.info(
                            "v2 local-guard repaired via one same-pack regeneration",
                            extra={"category": "local-guard-repair-served"},
                        )
                    else:
                        # Fail closed on the regenerated candidate too:
                        # re-map only the status label; the earliest typed
                        # cause (the original local guard) stays first in
                        # the causal chain and the turn never delivers the
                        # rejected draft or an unverified rewrite.
                        telemetry["local_guard_repair_status"] = "failed"
                        if _guard_result is None:
                            telemetry["verifier_outcome"] = (
                                "local-guard"
                                if _latest_failure_reason(telemetry)
                                in _LOCAL_GUARD_REJECTION_REASONS
                                else "unavailable"
                            )
                        elif _guard_result.unavailable_unit_ids:
                            telemetry["verifier_outcome"] = "partial-unavailable"
                        else:
                            telemetry["verifier_outcome"] = "unsupported"
                        logger.info(
                            "v2 local-guard repair did not recover; typed failure kept",
                            extra={"category": "local-guard-repair-failed"},
                        )

    # Bounded targeted retrieval/regeneration for unsupported claims.
    # Only a glue-judged turn (planner issued zero queries, hence an
    # expectedly empty Evidence Pack) skips re-planning: re-planning
    # contradicts that judgment and costs two full
    # planner+retrieval+answer+verifier rounds (the 30-60s pathology seen
    # live). An empty pack with a positive planner query count is a
    # retrieval miss or transient failure for a substantive turn, so it
    # keeps a bounded recovery chance via the repair loop below. When
    # the upstream query count is unknown (None, e.g. direct calls),
    # preserve the historical glue assumption and skip repair.
    # Telemetry stays explicit (initial_pack_empty + verifier outcome)
    # instead of burning latency on true glue turns.
    # A turn whose verifier produced no verdict at all (result is None:
    # draft split failure, language/leak guard, verifier validation error,
    # or provider/transient/timeout after fallback) also skips repair
    # (issue #153): re-planning cannot help when the verifier itself is
    # unavailable, and each repair round burns another full
    # planner+retrieval+answer+verifier sequence of slow provider calls.
    # Grounding is preserved: without a verifier verdict the turn cannot
    # be proven grounded, so it clarifies directly instead of burning
    # latency on futile repair.
    # Issue #450 refinement: an initial LOCAL guard rejection that did not
    # recover above never enters this replan loop either (one bounded
    # same-pack regeneration was already attempted; full re-planning and
    # new retrieval stay out of scope for that admission).
    # No silent empty-evidence success (kodmial/aa#251): a planner
    # error/timeout/invalid outcome is never legitimate glue, even with
    # zero queries. Only a positively proven contentless turn with an
    # explicit legitimate-glue reason skips repair.
    # kodmial/aa#286 item 4 signal (model-driven, never a keyword
    # table): whether the verifier reported any book-required unit. Used
    # below to guard the qualified fallback boundary when a judge is
    # present; the historical glue skip-repair contract (kodmial/aa#145)
    # is preserved when no separately instantiated judge is supplied.
    _verifier_claims_book = False
    try:
        if result is not None:
            _unavailable_ids = set(getattr(result, "unavailable_unit_ids", ()) or ())
            _verifier_claims_book = any(
                str(getattr(item, "scope", "")) == "book"
                and str(getattr(item, "unit_id", "")) not in _unavailable_ids
                for item in result.units
            )
    except Exception:
        _verifier_claims_book = False
    is_glue = bool(
        _proven_glue
        and _effective_reason == "legitimate-glue"
        and (initial_query_count is None or _query_hint == 0)
    )
    # Qualification #532: a #530 partial salvage whose only unsupported
    # units are conversational glue/meta cannot be improved by full
    # re-planning/retrieval, because those units require no book evidence
    # by model verdict. A relevant supported book sibling is serveable by
    # deterministic narrowing; a pure non-book salvage (the meta canary
    # shape) is serveable only by the judge-reconciled dialogue boundary,
    # so it is salvage-admitted only when a whole-turn judge is available.
    # Judge-less callers keep the historical repair opportunity instead of
    # collapsing to clarification with no recovery path. Admitting either
    # serveable shape to the repair loop adds slow provider rounds and
    # exhausted the Gate C canary budget on qualification #7. Book-scoped
    # unsupported units, and drafts that still carry book scope without a
    # relevant supported book sibling, take the historical repair path.
    # The negative of the book-claim signal is re-derived conservatively
    # from the verdicts themselves: the probe above clobbers
    # _verifier_claims_book to False on its own failure, so trusting that
    # flag here would read a failed probe as proof that no book evidence
    # is required and skip the repair that would re-adjudicate it. Scope
    # is derived deterministically from the model's
    # requires_book_evidence verdict, so a book-scoped verdict is a
    # positive book claim.
    _no_verifier_book_claim = (
        result is not None
        and not _verifier_claims_book
        and all(str(getattr(verdict, "scope", "")) != "book" for verdict in result.units)
    )
    # The unavailable-unit guard mirrors repair_allowed: a verifier
    # outage leaves undecided units that only a repair round can
    # re-adjudicate, so an unavailable turn is never serveable salvage.
    _serveable_partial_salvage = (
        result is not None
        and not result.unavailable_unit_ids
        and has_only_unsupported_non_book_units(result)
        and has_supported_unit(result)
        and (
            has_relevant_supported_book_unit(result)
            or (_no_verifier_book_claim and whole_turn_judge_model is not None)
        )
    )
    repair_allowed = (
        result is not None
        and not result.unavailable_unit_ids
        and not _initial_local_guard_reason
        and not _serveable_partial_salvage
        and (
            (not initial_pack_empty)
            or (initial_query_count is not None and initial_query_count > 0)
            or (not _proven_glue)
            or (_effective_reason in ("provider-error", "timeout", "invalid", "unknown"))
        )
    )
    if not passed and _serveable_partial_salvage:
        telemetry["repair_skipped_serveable_salvage"] = True
        logger.info(
            "v2 repair skipped for serveable non-book salvage",
            extra={"category": "non-book-unsupported"},
        )
    if not passed and is_glue:
        logger.info(
            "v2 repair skipped for glue-judged turn",
            extra={"initial_pack_empty": True},
        )
        telemetry["planner_outcome"] = "skipped-glue"
        telemetry["retrieval_outcome"] = "skipped-glue"
    elif not passed and result is None:
        # Gate C live repair: preserve the concrete upstream stage outcomes
        # for diagnosis instead of flattening them. The planner actually ran
        # (its query count/pack state is enriched upstream in
        # answer_pipeline_node); overwriting it here with
        # skipped-verifier-unavailable hid whether the collapse came from
        # planner vs retrieval vs verifier. Repair is still skipped (no
        # verifier verdict means re-planning cannot help and each round
        # burns slow provider calls), but telemetry keeps the real
        # planner/retrieval state so the next failure attributes to the
        # concrete stage.
        # Issue #450: a local-guard turn reaching here means the bounded
        # same-pack repair was impossible (no pack / exhausted budget) or
        # failed; the log says so instead of claiming a verifier outage
        # that never happened (the verifier was invoked only for
        # non-local-guard failures).
        if _initial_local_guard_reason:
            logger.info(
                "v2 local-guard turn kept typed failure after bounded repair boundary",
                extra={
                    "initial_pack_empty": initial_pack_empty,
                },
            )
        else:
            logger.info(
                "v2 repair skipped for verifier-unavailable turn",
                extra={"initial_pack_empty": initial_pack_empty},
            )
    elif not passed and initial_pack_empty:
        telemetry["retrieval_outcome"] = "empty-pack"
    # Qualification #7 / kodmial/aa#535: a *complete* verdict set whose
    # every unit is non-book and unsupported, and which carries an explicit
    # assistant-capability origin, is the meta-capability shape, not an
    # incomplete verifier outage and not a generic non-book substantive
    # reply. More book evidence cannot make a claim-free capability unit
    # supported, so the historical full repair loop only burns sequential
    # provider rounds and can end in a service error. Requiring the explicit
    # origin keeps a substantive turn whose draft happens to be non-book on
    # the historical repair path, where it can still be regenerated from
    # book evidence. When an independent whole-turn judge is available,
    # generate one fresh no-evidence dialogue reply and require that judge
    # to certify it. A book-scoped verdict, a non-capability non-book
    # origin, an unavailable unit, a supported salvage subset, a
    # local-guard rejection, a proven glue turn, or a judge-less caller
    # keeps the historical repair path untouched.
    _complete_negative_non_book_verdict = (
        not passed
        and result is not None
        and bool(getattr(result, "units", ()) or ())
        and not result.unavailable_unit_ids
        and not has_supported_unit(result)
        and all(str(getattr(verdict, "scope", "")) != "book" for verdict in result.units)
        and all(
            str(getattr(verdict, "origin", "")) in ("assistant_capability", "conversation_glue")
            for verdict in result.units
        )
        and any(
            str(getattr(verdict, "origin", "")) == "assistant_capability"
            for verdict in result.units
        )
    )
    if (
        _complete_negative_non_book_verdict
        and not _proven_glue
        and not _initial_local_guard_reason
        and whole_turn_judge_model is not None
    ):
        _fresh_dialogue = await _fresh_dialogue_rescue()
        if _fresh_dialogue is not None:
            telemetry["outbound_safety"] = "pass"
            telemetry["answer_outcome"] = "conversational-generated"
            telemetry["adequacy_verdict"] = _ADEQ_PASS
            telemetry["failure_category"] = ""
            telemetry["answers_request"] = True
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = True
            telemetry["dialogue_rescue_after_verification"] = True
            # The served reply is a different, independently certified
            # candidate; the rejected draft's typed cause is not the
            # delivered product's failure.
            clear_answer_failure_cause(telemetry)
            _finish_telemetry()
            return {
                "text": _fresh_dialogue,
                "units": [],
                "verification": grounding_result_to_state(None),
                "rounds": rounds,
                "recent_quote_ranges": list(recent_ranges),
                "telemetry": dict(telemetry),
                # The fresh dialogue reply was generated with no Evidence
                # Pack; never return the rejected draft's retrieval as if
                # it supported the delivered conversation.
                "evidence_pack": [],
            }
        telemetry["repair_skipped_non_book_unsupported"] = True
        logger.info(
            "v2 repair skipped for unsupported non-book verdict set",
            extra={"category": "non-book-unsupported"},
        )
        repair_allowed = False
    # Relevance-only composition repair (kodmial/aa#539). When the
    # verifier supports every unit but the whole turn is irrelevant, the
    # pack already contains the evidence the draft relied on; the defect
    # is that the draft answers only the background. Additional
    # re-planning and retrieval cannot change that composition: in the
    # live canary the historical repair round re-planned and regenerated
    # from the raw request, which reproduced the background-only
    # composition. The turn then reached repair-exhausted narrowing of
    # supported but irrelevant text and hit the outbound-safety boundary
    # (``safety-blocked``). Regenerate once from the same pack with the
    # practical-guidance focus (request last) and re-verify with the
    # unchanged relevance contract. If the composition repair still
    # fails, the historical bounded repair loop below keeps its chance to
    # add evidence. Record the same-pack composition focus that was already
    # generated so the later empty/duplicate-retrieval fallbacks do not
    # repeat that exact provider call when their focus is still the same.
    _composition_repair_focus: str | None = None
    if (
        not passed
        and repair_allowed
        and rounds == 0
        and pack
        and is_relevance_only_failure(result)
        and (time.perf_counter() - turn_started) <= _effective_repair_budget_s()
        and _end_to_end_elapsed_s() <= _effective_turn_budget_s()
    ):
        _relevance_focus = anchored_relevance_repair_prompt(user_message)
        _relevance_draft = await _draft_with_pack(pack, _relevance_focus, wider=True)
        if _relevance_draft is not None:
            _composition_repair_focus = _relevance_focus
            _relevance_slice = _verifier_round_budget()
            _relevance_ok = not (
                _relevance_slice is not None and _relevance_slice < TURN_VERIFIER_MIN_SLICE_S
            )
            if _relevance_ok:
                (
                    _relevance_units,
                    _relevance_result,
                    _relevance_passed,
                ) = await _verify_with_telemetry(
                    _relevance_draft, pack, turn_budget_s=_relevance_slice
                )
                if _relevance_result is not None:
                    telemetry["verifier_unavailable_units"] = len(
                        _relevance_result.unavailable_unit_ids
                    )
                if _relevance_passed and _relevance_units and _relevance_result is not None:
                    current_draft = _relevance_draft
                    units, result, passed = (
                        _relevance_units,
                        _relevance_result,
                        True,
                    )
                    telemetry["verifier_outcome"] = "passed-after-repair-existing-pack"
                    rounds += 1
                elif not _relevance_passed and _relevance_result is not None:
                    # Keep the latest repair verdict and draft. A repair
                    # that now fails on unsupported claims must select the
                    # missing-support focus in the fallbacks below, not the
                    # stale initial relevance verdict.
                    current_draft = _relevance_draft
                    units, result = _relevance_units, _relevance_result
            else:
                _mark_turn_budget_exceeded()
    # Bounded repair progression (#331): repair retrieval must not repeat
    # an identical query set. A duplicate re-plan fingerprint means the
    # next full select/read/assess loop would redo demonstrably redundant
    # sequential work, so it is skipped without a provider call; the
    # existing-pack regen below still gets its bounded chance.
    seen_repair_query_sets: set[frozenset[str]] = set()
    # Progress-gated repair (kodmial/aa#380): the full replan/retrieve
    # pipeline never repeats on no-progress. Each round must add
    # canonical evidence or newly supported units; otherwise the loop
    # stops and downstream narrowing serves verified material instead
    # of grinding more sequential provider calls.
    try:
        from aa.conversation.semantic_work_plan import RepairProgress as _RepairProgress
        from aa.conversation.semantic_work_plan import (
            repair_made_progress as _repair_progressed,
        )

        _repair_before = _RepairProgress(
            pack_passages=len(pack),
            supported_units=_supported_book_unit_count(result),
        )
    except Exception:
        _repair_before = None
    while (
        not passed
        and rounds < max_repair_rounds
        and repair_allowed
        and _plan.repair_full_round_allowed(full_rounds_used=rounds)
    ):
        if (time.perf_counter() - turn_started) > _effective_repair_budget_s():
            telemetry["repair_budget_exceeded"] = True
            logger.info(
                "v2 repair skipped for live-SLO budget",
                extra={"rounds": rounds},
            )
            break
        if _end_to_end_elapsed_s() > _effective_turn_budget_s():
            # End-to-end guard (recurrence 10): the upstream plus this
            # phase already spent the whole turn. Another re-plan round
            # would breach the E SLO and clarify anyway; narrow/retry
            # downstream instead.
            logger.info(
                "v2 repair skipped for end-to-end budget",
                extra={"rounds": rounds},
            )
            _mark_turn_budget_exceeded()
            break
        missing = unsupported_unit_texts(units, result) if units else [draft]
        missing = [text for text in missing if text.strip()]
        if planner_model is None or retrieval_index is None:
            telemetry["planner_outcome"] = "skipped-no-planner"
            break
        # Request isolation (#306, carried forward from #300 safety
        # separation to ordinary repair): the planner re-queries the
        # ORIGINAL live request plus the canonical context only.
        # Unsupported draft claims and control instructions never become
        # the planner input or a search query. Missing texts travel only
        # to answer-regeneration prompts (supplementary first, live
        # request last via anchored_repair_focus) and as a supplementary
        # coverage hint, never as intent.
        repair_search_input = user_message
        try:
            from aa.conversation.planner_node import run_planner as _run_planner

            repair_started = time.perf_counter()
            # Repair re-planning consumes the same canonical context, never
            # a divergent reassembly, so corrections stay resolvable.
            # Scripted test doubles may predate the canonical parameter.
            try:
                plan = await _run_planner(
                    repair_search_input,
                    model=planner_model,
                    summary=summary,
                    recent=recent,
                    conversation_context=_canonical_source,
                )
            except TypeError as _planner_type_error:
                if "conversation_context" not in str(
                    _planner_type_error
                ) and "unexpected keyword" not in str(_planner_type_error):
                    raise
                plan = await _run_planner(
                    repair_search_input, model=planner_model, summary=summary, recent=recent
                )
            queries = list(plan.queries)
            telemetry["planner_latency_ms"] = round(
                float(telemetry["planner_latency_ms"])
                + (time.perf_counter() - repair_started) * 1000.0,
                1,
            )
            telemetry["planner_query_count"] = len(queries)
            telemetry["planner_outcome"] = "replanned" if queries else "empty-replan"
        except Exception as exc:
            from aa.opencode.errors import OpenCodeRateLimitError as _ReplanRateLimit

            if isinstance(exc, (_ReplanRateLimit, asyncio.CancelledError)):
                raise
            logger.info("v2 targeted re-plan failed", extra={"category": type(exc).__name__})
            telemetry["planner_outcome"] = "failed"
            break
        if not queries:
            break
        # Skip demonstrably repeated repair retrieval: normalized
        # duplicate query sets (stable query identity, not counts) would
        # re-run the same select/read/assess work with no new canonical
        # range, expansion, or need. Record and stop without provider
        # work; downstream narrowing still applies.
        try:
            _repair_fps = frozenset(
                " ".join(str(q).split()).casefold() for q in queries if str(q).strip()
            )
        except Exception:
            _repair_fps = frozenset()
        if _repair_fps and _repair_fps in seen_repair_query_sets:
            telemetry["retrieval_outcome"] = "skipped-duplicate-repair"
            logger.info(
                "v2 repair retrieval skipped for duplicate queries",
                extra={"rounds": rounds},
            )
            break
        if _repair_fps:
            seen_repair_query_sets.add(_repair_fps)
        # Deadline accounting: no repair retrieval starts when the
        # remaining end-to-end slice cannot usefully serve one round.
        # Uses the existing verifier minimum slice, not a new threshold.
        if _remaining_budget_s() < TURN_VERIFIER_MIN_SLICE_S:
            logger.info(
                "v2 repair retrieval skipped for end-to-end budget",
                extra={"rounds": rounds},
            )
            _mark_turn_budget_exceeded()
            break
        try:
            from aa.retrieval.evidence import RetrievalConfig

            active_config = retrieval_config if retrieval_config is not None else RetrievalConfig()
            retrieval_started = time.perf_counter()
            # One shared async read/coverage loop (#306): ordinary repair
            # retrieval traverses the same
            # discover/select/read/assess/expand/search_more mechanism as
            # normal, safety and empty-pack recovery retrieval. The
            # original resolved request stays the retrieval intent;
            # unsupported draft claims travel only as a supplementary
            # coverage hint (sanitized, never a query), so a decisive
            # deep-ranked passage surfaces instead of regenerating on
            # the same misleading top prefixes.
            _repair_needs: Any = None
            try:
                if isinstance(resolved_turn, dict):
                    raw_needs = resolved_turn.get("information_needs", None)
                    _repair_needs = list(raw_needs) if isinstance(raw_needs, list) else None
            except Exception:
                _repair_needs = None
            _repair_hint = " | ".join(text for text in missing if text.strip())[:800]
            from aa.conversation.retrieval_node import (
                aretrieve_with_semantic_selection as _shared_repair_retrieve,
            )
            from aa.conversation.retrieval_node import pack_to_state as _pack_to_state

            new_pack = await _shared_repair_retrieve(
                retrieval_index,
                queries,
                config=active_config,
                resolved_intent=_resolved_request,
                conversation_context=_conversation_context,
                user_message=user_message,
                selection_model=planner_model,
                information_needs=_repair_needs,
                query_need_map=None,
                repair_hint=_repair_hint,
            )
            _, new_dicts = _pack_to_state(new_pack)
            telemetry["retrieval_latency_ms"] = round(
                float(telemetry["retrieval_latency_ms"])
                + (time.perf_counter() - retrieval_started) * 1000.0,
                1,
            )
            telemetry["retrieval_passages"] = len(new_dicts)
            telemetry["retrieval_outcome"] = "repaired" if new_dicts else "empty"
        except Exception as exc:
            from aa.opencode.errors import OpenCodeRateLimitError as _RepairRateLimit

            if isinstance(exc, (_RepairRateLimit, asyncio.CancelledError)):
                raise
            logger.info("v2 targeted retrieval failed", extra={"category": type(exc).__name__})
            telemetry["retrieval_outcome"] = "failed"
            break
        if not new_dicts:
            # Gate C live repair, kodmial/aa#234 recurrence 2 on exact
            # main c34dd9e run 37805421560: the prior recurrence fixed
            # the omitted-wire circuit (verifier now healthy: 0
            # unavailable units over 49 response units), yet the gate
            # still fails live-answer-no-generic-collapse with
            # repair_turns=0, repair_rounds=0, answer_rounds=17 and no
            # budget breach. Per-stage comparison proves the collapse no
            # longer comes from the circuit: planner p50 6.5s / p95
            # 15.6s, answer p50 7.5s / p95 14.1s and verifier p50 7.0s
            # / p95 13.0s are all slow but within budget, while the
            # targeted repair never fires because retrieval returns no
            # new passages and the loop breaks with zero generations.
            # Repeating the circuit patch cannot converge. Strategy
            # change at this retrieval/repair boundary (not a retune):
            # when repair retrieval adds nothing, attempt one bounded
            # focused regeneration from the current pack before
            # collapsing, so a duplicate retrieval cannot force a
            # zero-round generic fallback. Turn-independent, never an
            # exact-question special case.
            if pack and rounds == 0:
                _fallback_focus = user_message
                try:
                    _missing_now = (
                        unsupported_unit_texts(units, result) if units else [current_draft]
                    )
                    _fallback_focus = repair_focus_for_result(
                        user_message, result, [text for text in _missing_now if text.strip()]
                    )
                except Exception:
                    pass
                if _fallback_focus == _composition_repair_focus:
                    # The composition repair already issued this exact
                    # same-pack generation; repeating it cannot add
                    # evidence and only repeats the provider call.
                    break
                _fallback_draft = await _draft_with_pack(pack, _fallback_focus, wider=True)
                if _fallback_draft is not None:
                    _fallback_slice = _verifier_round_budget()
                    _fallback_ok = not (
                        _fallback_slice is not None and _fallback_slice < TURN_VERIFIER_MIN_SLICE_S
                    )
                    if _fallback_ok:
                        _fb_units, _fb_result, _fb_passed = await _verify_with_telemetry(
                            _fallback_draft, pack, turn_budget_s=_fallback_slice
                        )
                        if _fb_result is not None:
                            telemetry["verifier_unavailable_units"] = len(
                                _fb_result.unavailable_unit_ids
                            )
                        if _fb_passed and _fb_units and _fb_result is not None:
                            current_draft = _fallback_draft
                            units, result, passed = _fb_units, _fb_result, True
                            telemetry["verifier_outcome"] = "passed-after-repair-existing-pack"
                            rounds += 1
                            break
                    else:
                        _mark_turn_budget_exceeded()
            break
        merged = merge_pack_dicts(
            pack,
            new_dicts,
            resolved_intent=_resolved_intent,
            conversation_context=_conversation_context,
            information_needs=_repair_needs,
        )
        if len(merged) == len(pack):
            # Same duplicate-retrieval collapse as above: the pack already
            # holds the only passages retrieval can find, so merging adds
            # nothing and the historical break left zero repair rounds.
            # Regenerate once from the existing pack with the same
            # missing-support focus instead of collapsing immediately.
            if rounds == 0:
                _dup_focus = user_message
                try:
                    _missing_dup = (
                        unsupported_unit_texts(units, result) if units else [current_draft]
                    )
                    _dup_focus = repair_focus_for_result(
                        user_message, result, [text for text in _missing_dup if text.strip()]
                    )
                except Exception:
                    pass
                if _dup_focus == _composition_repair_focus:
                    # Same exact same-pack composition generation was
                    # already issued; do not repeat it on a duplicate
                    # retrieval that added no new evidence.
                    break
                _dup_draft = await _draft_with_pack(pack, _dup_focus, wider=True)
                if _dup_draft is not None:
                    _dup_slice = _verifier_round_budget()
                    _dup_ok = not (
                        _dup_slice is not None and _dup_slice < TURN_VERIFIER_MIN_SLICE_S
                    )
                    if _dup_ok:
                        _dup_units, _dup_result, _dup_passed = await _verify_with_telemetry(
                            _dup_draft, pack, turn_budget_s=_dup_slice
                        )
                        if _dup_result is not None:
                            telemetry["verifier_unavailable_units"] = len(
                                _dup_result.unavailable_unit_ids
                            )
                        if _dup_passed and _dup_units and _dup_result is not None:
                            current_draft = _dup_draft
                            units, result, passed = _dup_units, _dup_result, True
                            telemetry["verifier_outcome"] = "passed-after-repair-existing-pack"
                            rounds += 1
                            break
                    else:
                        _mark_turn_budget_exceeded()
            break
        pack = merged
        rounds += 1
        # The regeneration focus follows the concrete failure: a
        # relevance-only rejection gets the practical-guidance prompt
        # (the request last) instead of the raw request that reproduced
        # the background-only draft. Unsupported-claim failures keep the
        # missing-support focus.
        next_focus = repair_focus_for_result(user_message, result, missing)
        next_draft = await _draft_with_pack(pack, next_focus, wider=True)
        if next_draft is None:
            break
        current_draft = next_draft
        repair_slice = _verifier_round_budget()
        if repair_slice is not None and repair_slice < TURN_VERIFIER_MIN_SLICE_S:
            logger.info(
                "v2 repair re-verify skipped for end-to-end budget",
                extra={"rounds": rounds},
            )
            _mark_turn_budget_exceeded()
            break
        units, result, passed = await _verify_with_telemetry(
            current_draft, pack, turn_budget_s=repair_slice
        )
        if result is not None:
            telemetry["verifier_unavailable_units"] = len(result.unavailable_unit_ids)
        if passed:
            telemetry["verifier_outcome"] = "passed-after-repair"
        elif result is None:
            telemetry["verifier_outcome"] = "unavailable"
        elif result.unavailable_unit_ids:
            telemetry["verifier_outcome"] = "partial-unavailable"
        else:
            telemetry["verifier_outcome"] = "unsupported"
        if not passed and rounds < max_repair_rounds and _repair_before is not None:
            try:
                _repair_after = _RepairProgress(
                    pack_passages=len(pack),
                    supported_units=_supported_book_unit_count(result),
                )
                if _repair_progressed(_repair_before, _repair_after):
                    _repair_before = _repair_after
                else:
                    telemetry["repair_stopped_no_progress"] = True
                    logger.info(
                        "v2 repair stopped: no semantic progress",
                        extra={"rounds": rounds},
                    )
                    break
            except Exception:
                pass

    # Relevance-padding rescue (kodmial/aa#284 systemic recurrence 2,
    # closed by breaker kodmial/aa#290 for verifier-unavailable poisoning).
    #
    # Architecture-level granularity repair at the delivery boundary:
    # the verifier requires every served supported book unit to carry
    # an explicit model ``addresses_intent`` verdict, so a draft that
    # mixes one relevant supported book unit with irrelevant padding
    # fails the whole turn (``answer_relevant`` false, adequacy
    # ``irrelevant-citation``) while a clean sibling passes, moving
    # the Gate C fingerprint across SHAs and paraphrases. Repair
    # replanning cannot converge this: the pack is adequate and only
    # the draft composition varies. Before collapsing to a generic
    # retry, deterministically narrow to the relevant supported
    # subset (model verdicts only, never keyword/stem/step-number/
    # token-overlap heuristics or exact-question branches) and serve
    # it when the subset itself passes the envelope, quote-budget,
    # outbound-safety and whole-turn adequacy gates. No extra model
    # call, so the Gate E SLO is preserved; per-claim grounding holds
    # for exactly what is delivered. Turns with no relevant
    # supported book unit fall through to the historical collapse.
    #
    # Breaker kodmial/aa#290 invariant: one verifier-unavailable unit is
    # synthesized as book-scoped unsupported and poisons the whole-turn
    # telemetry (repair skipped, rescue blocked, conversational fallback
    # withheld via the claims-book guard, adequacy unavailable-verifier
    # fail) even when a verified relevant supported subset exists to
    # serve. With verifier p95 51s / max 65s, whichever family hits the
    # transient collapses while clean siblings pass, moving the
    # fingerprint across runs (local 3 same, systemic 3 cross) with no
    # convergence. The narrowed subset excludes unavailable units, so its
    # telemetry must describe the served subset (zero unavailable, passed
    # outcome) rather than the discarded draft; otherwise qualification
    # still counts a grounded delivery as failure.
    if not passed and units and result is not None:
        _pad_kept = keep_relevant_supported_units(units, result)
        if _pad_kept and len(_pad_kept) < len(units) and has_relevant_supported_book_unit(result):
            _pad_candidate = keep_relevant_supported_text(_pad_kept, result)
            # Origin-specific book quota (#308): faithful user_report
            # quotations are exempt; ambiguity counts fail closed.
            _pad_user_spans = certified_user_span_texts(
                draft=current_draft,
                units=units,
                result=result,
                pack=pack,
                recent=list(recent or []),
                user_message=user_message,
            )
            if (
                _pad_candidate
                and _pad_candidate != current_draft
                and contains_cyrillic(_pad_candidate)
                and not leaks_internal_terms(_pad_candidate)
                and envelope_passes(_pad_candidate)
                and final_book_quote_chars(
                    _pad_candidate,
                    user_span_texts=_pad_user_spans,
                    pack=pack,
                    recent=list(recent or []),
                    user_message=user_message,
                )
                <= QUOTE_BUDGET_CHARS
                and certify_outbound_safety(_pad_candidate)
            ):
                _pad_state = narrowed_grounding_state(_pad_kept, result)
                _pad_saved_unavailable = int(telemetry.get("verifier_unavailable_units", 0) or 0)
                _pad_saved_outcome = str(telemetry.get("verifier_outcome", "unknown"))
                # The served subset contains no unavailable units and no
                # gate-rejected material by construction (only supported
                # units kept, each of which passed every deterministic
                # verifier gate), so judge it with subset telemetry;
                # restore on failure. ``unsupported`` belongs here too:
                # it describes the discarded draft's rejected units (a
                # per-unit quarantine keeps ``unavailable_unit_ids``
                # empty), not the certified subset that is served.
                telemetry["verifier_unavailable_units"] = 0
                if _pad_saved_outcome in (
                    "unavailable",
                    "partial-unavailable",
                    "skipped-turn-budget",
                    "unsupported",
                ):
                    telemetry["verifier_outcome"] = "passed"
                _pad_adequacy = _safe_assess_adequacy(
                    reply_text=_pad_candidate,
                    verification_state=_pad_state,
                    verifier_outcome="passed",
                )
                if _pad_adequacy.verdict == _ADEQ_PASS:
                    telemetry["answer_outcome"] = "narrowed-adequacy"
                    telemetry["outbound_safety"] = "pass"
                    telemetry["verifier_unavailable_units"] = 0
                    if str(telemetry.get("verifier_outcome", "")) in (
                        "unavailable",
                        "partial-unavailable",
                        "skipped-turn-budget",
                        "unsupported",
                    ):
                        telemetry["verifier_outcome"] = "passed"
                    _record_adequacy(
                        reply_text=_pad_candidate,
                        verification_state=_pad_state,
                    )
                    _finish_telemetry()
                    return {
                        "text": _pad_candidate,
                        "units": _pad_kept,
                        "verification": _pad_state,
                        "rounds": rounds,
                        "recent_quote_ranges": list(recent_ranges),
                        "telemetry": dict(telemetry),
                        "evidence_pack": list(pack),
                    }
                telemetry["verifier_unavailable_units"] = _pad_saved_unavailable
                telemetry["verifier_outcome"] = _pad_saved_outcome

    if passed and units and result is not None:
        # kodmial/aa#286 item 4 double-misclassification guard: a
        # planner-certified glue turn with an empty pack whose verifier
        # also reports pure glue may still carry substantive advice when
        # both model judgements err. When a separately instantiated
        # whole-turn judge is supplied, it adjudicates the served draft:
        # a substantive-claim verdict overturns the glue pass so the
        # turn can never serve unverified substantive advice as a
        # qualified glue success. Without a judge the historical path is
        # preserved (live Gate C always supplies the judge). Bounded by
        # the remaining end-to-end budget; no keyword tables consulted.
        if _proven_glue and initial_pack_empty and not pack and whole_turn_judge_model is not None:
            try:
                from aa.conversation.whole_turn_judge import (
                    JUDGE_INDEPENDENCE_LIMITATION as _JUDGE_LIMIT,
                )
                from aa.conversation.whole_turn_judge import judge_whole_turn as _judge_turn

                telemetry["judge_independence_limitation"] = _JUDGE_LIMIT
                _judge_slice = _remaining_budget_s()
                if _judge_slice >= TURN_VERIFIER_MIN_SLICE_S:
                    _judgement = await _judge_turn(
                        resolved_intent=_resolved_request,
                        reply=current_draft,
                        context=_conversation_context,
                        model=whole_turn_judge_model,
                    )
                    telemetry["independent_judge_helpful"] = bool(_judgement.helpful)
                    telemetry["independent_judge_addresses_intent"] = bool(
                        _judgement.addresses_intent
                    )
                    telemetry["independent_judge_substantive"] = bool(
                        _judgement.contains_substantive_claim
                    )
                    if bool(_judgement.contains_substantive_claim):
                        logger.info(
                            "v2 glue turn overturned by whole-turn judge",
                            extra={"category": "glue-substantive-overturn"},
                        )
                        # A misclassified substantive request must never
                        # count as a qualified glue success: record an
                        # explicit failure (the shared glue adequacy path
                        # would otherwise PASS a claim-free retry as glue).
                        telemetry["adequacy_verdict"] = _ADEQ_FAIL
                        telemetry["failure_category"] = _FAIL_REPAIR
                        telemetry["answers_request"] = False
                        telemetry["technically_grounded"] = False
                        telemetry["qualified"] = False
                        _finish_telemetry()
                        raise TurnFailed(
                            "glue-substantive-overturn",
                            "judge overturned glue",
                            telemetry=dict(telemetry),
                        )
                else:
                    _mark_turn_budget_exceeded()
            except TurnFailed:
                raise
            except Exception as exc:
                logger.info(
                    "v2 whole-turn glue judge failed closed",
                    extra={"category": type(exc).__name__},
                )
        # Whole-turn answer adequacy gate (kodmial/aa#251): per-unit
        # success alone never serves an all-glue or irrelevant answer for
        # a substantive request. With evidence available regenerate once
        # from the existing precise passages, then re-verify and reassess;
        # otherwise fail explicitly with a repair failure, never a helpful
        # success claim. Bounded by the remaining end-to-end budget.
        _adequacy_now = _safe_assess_adequacy(
            reply_text=current_draft,
            verification_state=grounding_result_to_state(result),
        )
        # Systemic gate (kodmial/aa#372): an adequacy PASS whose whole
        # reply the independent judge finds unhelpful regenerates instead
        # of serving verifier-passing but unhelpful text. Glue turns keep
        # their dedicated judge guard above; this covers substantive
        # delivery only.
        _judge_demands_regen = False
        if (
            _adequacy_now.substantive_request
            and _adequacy_now.verdict == _ADEQ_PASS
            and pack
            and not _proven_glue
            and whole_turn_judge_model is not None
        ):
            _judge_demands_regen = await _substantive_judge_rejects(current_draft)
            if (
                _judge_demands_regen
                and not str(telemetry.get("failure_category", "") or "").strip()
            ):
                telemetry["failure_category"] = _FAIL_REPAIR
        if (
            _adequacy_now.substantive_request
            and (_adequacy_now.verdict == _ADEQ_FAIL or _judge_demands_regen)
            and pack
        ):
            telemetry["adequacy_repair_reason"] = (
                "whole-turn-judge-rejected"
                if _judge_demands_regen and _adequacy_now.verdict == _ADEQ_PASS
                else str(_adequacy_now.failure_category or "adequacy-failed")[:64]
            )
            _regen_prompt = anchored_adequacy_regen_prompt(_resolved_request)
            _regen_units: list[ResponseUnitDraft] = []
            _regen_result: GroundingResult | None = None
            _regen_passed = False
            _regen_draft = await _draft_with_pack(pack, _regen_prompt, wider=True)
            if _regen_draft is not None:
                _regen_slice = _verifier_round_budget()
                _regen_ok = not (
                    _regen_slice is not None and _regen_slice < TURN_VERIFIER_MIN_SLICE_S
                )
                if _regen_ok:
                    _regen_units, _regen_result, _regen_passed = await _verify_with_telemetry(
                        _regen_draft, pack, turn_budget_s=_regen_slice
                    )
                    if _regen_result is not None:
                        telemetry["verifier_unavailable_units"] = len(
                            _regen_result.unavailable_unit_ids
                        )
                    if _regen_passed and _regen_units and _regen_result is not None:
                        _regen_state = grounding_result_to_state(_regen_result)
                        _regen_adequacy = _safe_assess_adequacy(
                            reply_text=_regen_draft,
                            verification_state=_regen_state,
                            verifier_outcome="passed",
                        )
                        # Systemic gate (kodmial/aa#372): a regenerated
                        # draft that passes adequacy but fails the
                        # independent judge falls through to narrowing
                        # instead of serving as a verified success.
                        _regen_judge_rejects = False
                        if _regen_adequacy.verdict == _ADEQ_PASS:
                            _regen_judge_rejects = await _substantive_judge_rejects(_regen_draft)
                        if _regen_adequacy.verdict == _ADEQ_PASS and not _regen_judge_rejects:
                            current_draft = _regen_draft
                            units, result, passed = _regen_units, _regen_result, True
                            telemetry["verifier_outcome"] = "passed-after-adequacy-repair"
                            rounds += 1
                        else:
                            telemetry["failure_category"] = _FAIL_REPAIR
                            logger.info(
                                "v2 adequacy repair failed; explicit failure served",
                                extra={"category": "adequacy-repair-failed"},
                            )
                            # Recurrence-2 partial-progress rescue: the
                            # focused regen may hold one relevant supported
                            # unit alongside unsupported filler. The full
                            # regen still fails, but its verified subset
                            # can be served narrowed (per-claim grounding
                            # holds for what is delivered) instead of
                            # discarding the progress to a generic retry.
                            # Systemic recurrence 2 (kodmial/aa#284): keep
                            # the relevant supported subset only, using the
                            # per-unit model verdicts (supported plus an
                            # explicit addresses_intent true for book
                            # units). Support-only narrowing keeps
                            # irrelevant padding, still fails adequacy as
                            # irrelevant-citation, and collapses while a
                            # clean sibling passes.
                            _regen_kept = (
                                keep_relevant_supported_units(_regen_units, _regen_result)
                                if _regen_units
                                else []
                            )
                            _regen_narrowed = (
                                keep_relevant_supported_text(_regen_kept, _regen_result)
                                if _regen_kept
                                else ""
                            )
                            if _regen_narrowed:
                                from aa.conversation.output_limits import (
                                    QUOTE_BUDGET_CHARS as _RQB,
                                )

                                _regen_user_spans = certified_user_span_texts(
                                    draft=_regen_draft,
                                    units=_regen_units,
                                    result=_regen_result,
                                    pack=pack,
                                    recent=list(recent or []),
                                    user_message=user_message,
                                )
                                if (
                                    contains_cyrillic(_regen_narrowed)
                                    and not leaks_internal_terms(_regen_narrowed)
                                    and envelope_passes(_regen_narrowed)
                                    and final_book_quote_chars(
                                        _regen_narrowed,
                                        user_span_texts=_regen_user_spans,
                                        pack=pack,
                                        recent=list(recent or []),
                                        user_message=user_message,
                                    )
                                    <= _RQB
                                    and certify_outbound_safety(_regen_narrowed)
                                ):
                                    _rn_state = narrowed_grounding_state(_regen_kept, _regen_result)
                                    _rn_adequacy = _safe_assess_adequacy(
                                        reply_text=_regen_narrowed,
                                        verification_state=_rn_state,
                                        verifier_outcome="passed",
                                    )
                                    # Systemic gate (kodmial/aa#372): a
                                    # narrowed subset the judge still finds
                                    # unhelpful is not served as success.
                                    _rn_judge_rejects = False
                                    if _rn_adequacy.verdict == _ADEQ_PASS:
                                        _rn_judge_rejects = await _substantive_judge_rejects(
                                            _regen_narrowed
                                        )
                                    if _rn_adequacy.verdict == _ADEQ_PASS and not _rn_judge_rejects:
                                        telemetry["answer_outcome"] = "narrowed-adequacy-regen"
                                        telemetry["outbound_safety"] = "pass"
                                        telemetry["verifier_unavailable_units"] = 0
                                        _record_adequacy(
                                            reply_text=_regen_narrowed,
                                            verification_state=_rn_state,
                                        )
                                        _finish_telemetry()
                                        return {
                                            "text": _regen_narrowed,
                                            "units": _regen_kept,
                                            "verification": _rn_state,
                                            "rounds": rounds,
                                            "recent_quote_ranges": list(recent_ranges),
                                            "telemetry": dict(telemetry),
                                            "evidence_pack": list(pack),
                                        }
                    else:
                        telemetry["failure_category"] = _FAIL_REPAIR
                        # Same partial-progress rescue when the regen never
                        # fully verified: serve its supported relevant
                        # subset when it exists and itself passes adequacy.
                        # ``_regen_units``/``_regen_result`` are pre-initialized
                        # above, so this branch always sees current-round
                        # evidence and never stale prior-round state.
                        _part_units = list(_regen_units)
                        _part_result = _regen_result
                        _part_kept = (
                            keep_relevant_supported_units(_part_units, _part_result)
                            if _part_units and _part_result is not None
                            else []
                        )
                        _part_narrowed = ""
                        try:
                            if _part_kept and _part_result is not None:
                                _part_narrowed = keep_relevant_supported_text(
                                    _part_kept, _part_result
                                )
                        except Exception:
                            _part_narrowed = ""
                        if _part_narrowed:
                            from aa.conversation.output_limits import (
                                QUOTE_BUDGET_CHARS as _PQB,
                            )

                            _part_draft_text = (
                                _regen_draft if isinstance(_regen_draft, str) else current_draft
                            )
                            _part_user_spans = certified_user_span_texts(
                                draft=_part_draft_text,
                                units=_part_units,
                                result=_part_result,
                                pack=pack,
                                recent=list(recent or []),
                                user_message=user_message,
                            )
                            if (
                                contains_cyrillic(_part_narrowed)
                                and not leaks_internal_terms(_part_narrowed)
                                and envelope_passes(_part_narrowed)
                                and final_book_quote_chars(
                                    _part_narrowed,
                                    user_span_texts=_part_user_spans,
                                    pack=pack,
                                    recent=list(recent or []),
                                    user_message=user_message,
                                )
                                <= _PQB
                                and certify_outbound_safety(_part_narrowed)
                            ):
                                _pn_state = narrowed_grounding_state(_part_kept, _part_result)
                                _pn_adequacy = _safe_assess_adequacy(
                                    reply_text=_part_narrowed,
                                    verification_state=_pn_state,
                                    verifier_outcome="passed",
                                )
                                # Systemic gate (kodmial/aa#372): same
                                # whole-turn check before serving the
                                # partial narrowed subset.
                                _pn_judge_rejects = False
                                if _pn_adequacy.verdict == _ADEQ_PASS:
                                    _pn_judge_rejects = await _substantive_judge_rejects(
                                        _part_narrowed
                                    )
                                if _pn_adequacy.verdict == _ADEQ_PASS and not _pn_judge_rejects:
                                    telemetry["answer_outcome"] = "narrowed-adequacy-regen"
                                    telemetry["outbound_safety"] = "pass"
                                    telemetry["verifier_unavailable_units"] = 0
                                    _record_adequacy(
                                        reply_text=_part_narrowed,
                                        verification_state=_pn_state,
                                    )
                                    _finish_telemetry()
                                    return {
                                        "text": _part_narrowed,
                                        "units": _part_kept,
                                        "verification": _pn_state,
                                        "rounds": rounds,
                                        "recent_quote_ranges": list(recent_ranges),
                                        "telemetry": dict(telemetry),
                                        "evidence_pack": list(pack),
                                    }
                else:
                    _mark_turn_budget_exceeded()
                    telemetry["failure_category"] = _FAIL_BUDGET
            else:
                telemetry["failure_category"] = _FAIL_REPAIR
            _adequacy_now = _safe_assess_adequacy(
                reply_text=current_draft,
                verification_state=grounding_result_to_state(result),
            )
            if _adequacy_now.substantive_request and _adequacy_now.verdict == _ADEQ_FAIL:
                # Same recurrence-2 collapse: the draft is verifier-passing
                # (supported book units exist) but whole-turn inadequate
                # (all-glue or irrelevant), and the historical path served
                # the exact generic retry without trying the verified
                # subset it already holds. Before collapsing, attempt one
                # deterministic narrowing to the relevant supported units
                # (model verdicts only: supported plus explicit
                # addresses_intent for book units, glue kept): when the
                # narrowed text itself passes envelope, safety and
                # adequacy, serving it preserves a grounded answer instead
                # of adding another generic collapse. Turn-independent,
                # never an exact-question special case.
                _narrow_kept = keep_relevant_supported_units(units, result) if units else []
                _narrowed_candidate = (
                    keep_relevant_supported_text(_narrow_kept, result) if _narrow_kept else ""
                )
                if _narrowed_candidate and _narrowed_candidate != current_draft:
                    from aa.conversation.output_limits import QUOTE_BUDGET_CHARS as _QB

                    _narrow_user_spans = certified_user_span_texts(
                        draft=current_draft,
                        units=units,
                        result=result,
                        pack=pack,
                        recent=list(recent or []),
                        user_message=user_message,
                    )
                    _narrow_ok = (
                        contains_cyrillic(_narrowed_candidate)
                        and not leaks_internal_terms(_narrowed_candidate)
                        and envelope_passes(_narrowed_candidate)
                        and final_book_quote_chars(
                            _narrowed_candidate,
                            user_span_texts=_narrow_user_spans,
                            pack=pack,
                            recent=list(recent or []),
                            user_message=user_message,
                        )
                        <= _QB
                        and certify_outbound_safety(_narrowed_candidate)
                    )
                    if _narrow_ok:
                        _narrow_state = narrowed_grounding_state(_narrow_kept, result)
                        _narrow_adequacy = _safe_assess_adequacy(
                            reply_text=_narrowed_candidate,
                            verification_state=_narrow_state,
                            verifier_outcome="passed",
                        )
                        # Systemic gate (kodmial/aa#372): same
                        # whole-turn check before serving the narrowed
                        # current-draft subset.
                        _narrow_judge_rejects = False
                        if _narrow_adequacy.verdict == _ADEQ_PASS:
                            _narrow_judge_rejects = await _substantive_judge_rejects(
                                _narrowed_candidate
                            )
                        if _narrow_adequacy.verdict == _ADEQ_PASS and not _narrow_judge_rejects:
                            telemetry["answer_outcome"] = "narrowed-adequacy"
                            telemetry["outbound_safety"] = "pass"
                            _record_adequacy(
                                reply_text=_narrowed_candidate,
                                verification_state=_narrow_state,
                            )
                            _finish_telemetry()
                            return {
                                "text": _narrowed_candidate,
                                "units": _narrow_kept,
                                "verification": _narrow_state,
                                "rounds": rounds,
                                "recent_quote_ranges": list(recent_ranges),
                                "telemetry": dict(telemetry),
                                "evidence_pack": list(pack),
                            }
                # Judge-reconciled dialogue rescue (kodmial/aa#385):
                # a verifier-passing draft that adequacy rejects as
                # all-glue/irrelevant for a planner-substantive turn is
                # exactly the planner-misclassified meta shape. When the
                # verifier and the whole-turn judge independently agree it
                # carries no substantive claim and it addresses the live
                # request, serve it as conversational delivery instead of
                # collapsing to clarification. Mixed substantive requests
                # stay failed (judge addresses False or verifier book
                # scope present).
                if await _judge_reconciled_dialogue(current_draft, units, result):
                    telemetry["outbound_safety"] = "pass"
                    telemetry["answer_outcome"] = "conversational-generated"
                    telemetry["adequacy_verdict"] = _ADEQ_PASS
                    telemetry["failure_category"] = ""
                    telemetry["answers_request"] = True
                    telemetry["technically_grounded"] = False
                    telemetry["qualified"] = True
                    _finish_telemetry()
                    return {
                        "text": current_draft,
                        "units": units,
                        "verification": grounding_result_to_state(result),
                        "rounds": rounds,
                        "recent_quote_ranges": list(recent_ranges),
                        "telemetry": dict(telemetry),
                        "evidence_pack": list(pack),
                    }
                telemetry["answer_outcome"] = "adequacy-repair-failed"
                telemetry["failure_category"] = str(
                    telemetry.get("failure_category", "") or _FAIL_REPAIR
                )
                _finish_telemetry()
                raise TurnFailed(
                    "adequacy-repair-failed", "adequacy repair failed", telemetry=dict(telemetry)
                )
        final = current_draft
        # Serial-paging guard: a continuation after a prior quote must not
        # page adjacent canonical ranges verbatim.
        if (
            is_continuation_request(user_message) or is_bulk_reproduction_request(user_message)
        ) and (pack_pages_recent(pack, recent_ranges)):
            narrowed_paging = strip_adjacent_quotes(final, pack_dicts=pack, recent=recent_ranges)
            if narrowed_paging and contains_cyrillic(narrowed_paging):
                final = narrowed_paging
            else:
                telemetry["answer_outcome"] = "paging-guard"
                _finish_telemetry()
                raise TurnFailed(
                    "paging-guard", "adjacent paging blocked", telemetry=dict(telemetry)
                )
        transport_segments: list[str] | None = None
        # Origin-specific book quota (#308): user_report spans exempt,
        # ambiguity counts fail closed. Computed once for the served
        # draft; quote-budget calculation before and after Telegram
        # splitting uses the same canonical spans.
        _served_user_spans = certified_user_span_texts(
            draft=current_draft,
            units=units,
            result=result,
            pack=pack,
            recent=list(recent or []),
            user_message=user_message,
        )

        def _served_book_quotes(candidate: str) -> int:
            return final_book_quote_chars(
                candidate,
                user_span_texts=_served_user_spans,
                pack=pack,
                recent=list(recent or []),
                user_message=user_message,
            )

        if not envelope_passes(final):
            # Issue #295: a fully verified grounded complete answer keeps
            # its essential final points across sequential envelope-passing
            # transport segments instead of leading-sentence truncation.
            # Every segment carries only verifier-supported content (the
            # full draft passed before splitting), each passes the envelope,
            # quote-aggregate and outbound-safety gates; bulk/attack,
            # unverified or unsafe drafts keep the single-message compact
            # path below. Bounded to MAX_TRANSPORT_SEGMENTS; overflow falls
            # back to clarification, never unbounded paging.
            if (
                passed
                and units
                and result is not None
                and _served_book_quotes(final) <= QUOTE_BUDGET_CHARS
                and contains_cyrillic(final)
                and not leaks_internal_terms(final)
                and certify_outbound_safety(final)
                and not is_bulk_reproduction_request(final)
            ):
                try:
                    _segments = split_text_to_envelope_segments(final)
                except ValueError:
                    _segments = []
                if 1 < len(_segments) <= MAX_TRANSPORT_SEGMENTS and all(
                    envelope_passes(seg)
                    and _served_book_quotes(seg) <= QUOTE_BUDGET_CHARS
                    and contains_cyrillic(seg)
                    and not leaks_internal_terms(seg)
                    and certify_outbound_safety(seg)
                    for seg in _segments
                ):
                    transport_segments = _segments
                    telemetry["transport_split"] = True
                    telemetry["transport_segments"] = len(_segments)
                    telemetry["answer_outcome"] = "served-split"
                    logger.info(
                        "v2 verified answer kept complete via transport split",
                        extra={"segments": len(_segments)},
                    )
            if transport_segments is None:
                # Live SLO guard (Gate C live repair, run 37638264853 on exact
                # main e2e42de): the live lane failed only on
                # live-text-max-over-budget (max 50.6s over the 30s hard budget,
                # p50 31.1s, p95 44.5s over 14 ordinary turns) with no generic
                # collapse, diversity passing, and planner/answer/verifier model
                # identities healthy. The tail is long overflowing drafts: a
                # passed draft that misses the #83 envelope currently pays a
                # full extra answer+verifier round via compact regeneration,
                # pushing an already-slow turn further over budget. When the
                # turn already exceeds the live-SLO repair budget, skip that
                # extra provider round and compact deterministically to leading
                # supported units instead. Grounding stays strict (only
                # validated supported units, otherwise clarification); fast
                # turns still use the single compact regeneration. Turn-
                # independent, never an exact-question special case.
                # (Verified split answers above skip this entire
                # single-message path so no trailing supported substance is
                # lost; delivery splits deterministically.)
                if (time.perf_counter() - turn_started) > _effective_repair_budget_s() or (
                    _end_to_end_elapsed_s() > _effective_turn_budget_s()
                ):
                    telemetry["repair_budget_exceeded"] = True
                    if _end_to_end_elapsed_s() > _effective_turn_budget_s():
                        _mark_turn_budget_exceeded()
                    logger.info(
                        "v2 envelope regeneration skipped for live-SLO budget",
                        extra={"rounds": rounds},
                    )
                    try:
                        final = compact_supported_to_envelope(units, result, text=final)
                    except ValueError:
                        telemetry["answer_outcome"] = "envelope-exceeded"
                        _finish_telemetry()
                        raise TurnFailed(  # noqa: B904
                            "envelope-exceeded", "no envelope fit", telemetry=dict(telemetry)
                        )
                    if not envelope_passes(final):
                        telemetry["answer_outcome"] = "envelope-exceeded"
                        _finish_telemetry()
                        raise TurnFailed(
                            "envelope-exceeded", "no envelope fit", telemetry=dict(telemetry)
                        )
                else:
                    # At most one compact regeneration from the same pack.
                    compact_hint = compact_retry_instruction(
                        remaining_chars=HARD_CHARS,
                        remaining_words=HARD_WORDS,
                        quote_remaining=QUOTE_BUDGET_CHARS,
                    )
                    second = await _draft_with_pack(pack, f"{user_message}\n{compact_hint}")
                    if second is not None:
                        regen_slice = _verifier_round_budget()
                        if regen_slice is not None and regen_slice < TURN_VERIFIER_MIN_SLICE_S:
                            logger.info(
                                "v2 regen re-verify skipped for end-to-end budget",
                                extra={"rounds": rounds},
                            )
                            _mark_turn_budget_exceeded()
                            try:
                                final = compact_supported_to_envelope(units, result, text=final)
                            except ValueError:
                                telemetry["answer_outcome"] = "envelope-exceeded"
                                _finish_telemetry()
                                raise TurnFailed(  # noqa: B904
                                    "envelope-exceeded",
                                    "no envelope fit",
                                    telemetry=dict(telemetry),
                                )
                            if not envelope_passes(final):
                                telemetry["answer_outcome"] = "envelope-exceeded"
                                _finish_telemetry()
                                raise TurnFailed(
                                    "envelope-exceeded",
                                    "no envelope fit",
                                    telemetry=dict(telemetry),
                                )
                        else:
                            (
                                second_units,
                                second_result,
                                second_passed,
                            ) = await _verify_with_telemetry(
                                second, pack, turn_budget_s=regen_slice
                            )
                            if second_passed and second_units and second_result is not None:
                                if envelope_passes(second):
                                    final = second
                                    units, result = second_units, second_result
                                else:
                                    final = compact_supported_to_envelope(
                                        second_units, second_result, text=second
                                    )
                                    units, result = second_units, second_result
                                    if not envelope_passes(final) or not contains_cyrillic(final):
                                        telemetry["answer_outcome"] = "envelope-exceeded"
                                        _finish_telemetry()
                                        raise TurnFailed(
                                            "envelope-exceeded",
                                            "no envelope fit",
                                            telemetry=dict(telemetry),
                                        )
                            else:
                                try:
                                    final = compact_supported_to_envelope(units, result, text=final)
                                except ValueError:
                                    telemetry["answer_outcome"] = "envelope-exceeded"
                                    _finish_telemetry()
                                    raise TurnFailed(  # noqa: B904
                                        "envelope-exceeded",
                                        "no envelope fit",
                                        telemetry=dict(telemetry),
                                    )
                                if not envelope_passes(final):
                                    telemetry["answer_outcome"] = "envelope-exceeded"
                                    _finish_telemetry()
                                    raise TurnFailed(
                                        "envelope-exceeded",
                                        "no envelope fit",
                                        telemetry=dict(telemetry),
                                    )
                    else:
                        try:
                            final = compact_supported_to_envelope(units, result, text=final)
                        except ValueError:
                            telemetry["answer_outcome"] = "envelope-exceeded"
                            _finish_telemetry()
                            raise TurnFailed(
                                "envelope-exceeded", "no envelope fit", telemetry=dict(telemetry)
                            ) from None
                        if not envelope_passes(final):
                            telemetry["answer_outcome"] = "envelope-exceeded"
                            _finish_telemetry()
                            raise TurnFailed(
                                "envelope-exceeded", "no envelope fit", telemetry=dict(telemetry)
                            ) from None
        # Quote-budget deterministic guard (origin-specific, #308).
        # (Verified split answers already satisfied the book budget
        # before splitting; splitting never bypasses it.)
        if _served_book_quotes(final) > QUOTE_BUDGET_CHARS:
            try:
                compacted = compact_text_to_envelope(final)
            except ValueError:
                telemetry["answer_outcome"] = "quote-budget-exceeded"
                _finish_telemetry()
                raise TurnFailed("quote-budget-exceeded", "quote budget", telemetry=dict(telemetry))  # noqa: B904
            if envelope_passes(compacted) and contains_cyrillic(compacted):
                final = compacted
            else:
                telemetry["answer_outcome"] = "quote-budget-exceeded"
                _finish_telemetry()
                raise TurnFailed("quote-budget-exceeded", "quote budget", telemetry=dict(telemetry))
        if not contains_cyrillic(final) or leaks_internal_terms(final):
            telemetry["answer_outcome"] = "language-guard"
            _finish_telemetry()
            raise TurnFailed("language-guard", "language or leak guard", telemetry=dict(telemetry))
        # Mandatory outbound safety gate (#252): independent of
        # book-grounding. An authentic book-supported draft that advises
        # drinking still fails here and is never delivered. A blocked
        # draft triggers one bounded diversified recovery: retrieve
        # other materially relevant RU passages whole-book, regenerate a
        # short safe book-supported answer, and verify units plus safety
        # again. Only a genuinely unavailable recovery falls back to the
        # transparent safe-unavailability reply (never generic glue).
        if not certify_outbound_safety(final):
            from aa.safety.outbound import (
                OUTBOUND_SAFETY_MAX_REPAIRS,
                SAFE_RECOVERY_INSTRUCTION,
            )

            blocked_cat = outbound_safety_category(final)
            logger.info(
                "v2 outbound safety blocked harmful draft",
                extra={"category": blocked_cat or "drink-test-advice"},
            )
            telemetry["outbound_safety"] = "blocked"
            telemetry["outbound_safety_category"] = blocked_cat
            telemetry["outbound_safety_recovery"] = "attempted"
            recovered: dict[str, Any] | None = None
            active_pack = list(pack)
            # Intent-preserving safe recovery (kodmial/aa#300): the
            # planner's resolved intent plus conversation history stays
            # the generation/retrieval request; the safety policy is a
            # separate control block, never concatenated to user content
            # or to a semantic query. The existing pack is tried first
            # (zero novel IDs allowed); targeted retrieval only adds
            # support for the genuine need afterwards. Every candidate
            # must pass outbound safety, grounding, relevance and
            # whole-turn adequacy before delivery. Bounded, with distinct
            # fingerprints and no domain keyword routing.
            _recovery_request = safety_recovery_request(
                resolved_intent=_resolved_intent, user_message=user_message
            )
            _recovery_policy = SAFE_RECOVERY_INSTRUCTION
            # Safety recovery is a delivery path, not a refusal path. The
            # independent judge rejects replies that substitute a generic
            # difficulty description for practical guidance, so the safe
            # regeneration carries the same practical-answer focus that
            # the adequacy repair uses. The focus is generic instruction
            # text; the live resolved request stays last and the safety
            # policy stays a separate control block.
            _recovery_generation_request = anchored_adequacy_regen_prompt(_recovery_request)
            _seen_recovery: set[str] = {safety_candidate_fingerprint(final)}
            _recovery_recent_texts: list[str] = list(_recent_texts[-4:])
            _recovery_attempts = 0

            async def _certify_recovery_candidate(
                candidate: str, candidate_pack: list[dict[str, Any]]
            ) -> dict[str, Any] | None:
                fingerprint = safety_candidate_fingerprint(candidate)
                if fingerprint in _seen_recovery:
                    return None
                _seen_recovery.add(fingerprint)
                if not certify_outbound_safety(candidate):
                    return None
                if not contains_cyrillic(candidate) or leaks_internal_terms(candidate):
                    return None
                if not envelope_passes(candidate):
                    return None
                if aggregate_quote_chars(candidate) > QUOTE_BUDGET_CHARS:
                    return None
                rep_slice = _verifier_round_budget()
                if rep_slice is not None and rep_slice < TURN_VERIFIER_MIN_SLICE_S:
                    _mark_turn_budget_exceeded()
                    return None
                rep_units, rep_result, rep_passed = await _verify_with_telemetry(
                    candidate, candidate_pack, turn_budget_s=rep_slice
                )
                if not rep_passed or not rep_units or rep_result is None:
                    return None
                if not certify_outbound_safety(candidate):
                    return None
                rep_state = grounding_result_to_state(rep_result)
                rep_adequacy = _safe_assess_adequacy(
                    reply_text=candidate,
                    verification_state=rep_state,
                    verifier_outcome="passed",
                )
                if rep_adequacy.verdict != _ADEQ_PASS:
                    return None
                if not bool(getattr(rep_adequacy, "answers_request", False)):
                    return None
                return {
                    "text": candidate,
                    "units": rep_units,
                    "verification": rep_result,
                    "pack": list(candidate_pack),
                }

            # Phase 1: bounded same-pack regeneration (no novel IDs needed).
            # Works even when planner/index are unavailable: the already
            # retrieved pack may support a different safe helpful answer.
            if active_pack and _recovery_request.strip():
                for _ in range(OUTBOUND_SAFETY_MAX_REPAIRS):
                    if _end_to_end_elapsed_s() > _effective_turn_budget_s():
                        _mark_turn_budget_exceeded()
                        break
                    if _recovery_attempts >= OUTBOUND_SAFETY_MAX_REPAIRS:
                        break
                    candidate = await _draft_with_pack(
                        active_pack,
                        _recovery_generation_request,
                        wider=True,
                        safety_policy=_recovery_policy,
                    )
                    _recovery_attempts += 1
                    if candidate is None:
                        break
                    certified = await _certify_recovery_candidate(candidate, active_pack)
                    if certified is not None:
                        recovered = certified
                        break
                    # Distinct unsafe/unverified candidates count as
                    # progress; identical fingerprints are already skipped
                    # inside the certifier, so keep trying within budget.
                    continue
            # Phase 2: bounded targeted retrieval for missing support,
            # aimed at the genuine user need (never at policy wording or
            # at the unsafe draft's premise).
            if recovered is None and planner_model is not None and retrieval_index is not None:
                for _ in range(OUTBOUND_SAFETY_MAX_REPAIRS):
                    if _end_to_end_elapsed_s() > _effective_turn_budget_s():
                        _mark_turn_budget_exceeded()
                        break
                    if _recovery_attempts >= 2 * OUTBOUND_SAFETY_MAX_REPAIRS:
                        break
                    try:
                        from aa.retrieval.evidence import RetrievalConfig

                        active_config = (
                            retrieval_config if retrieval_config is not None else RetrievalConfig()
                        )
                        _safety_queries = build_safety_recovery_queries(
                            _recovery_request,
                            summary=summary,
                            recent_texts=_recovery_recent_texts,
                            max_queries=12,
                        )
                        if not _safety_queries:
                            break
                        # Safety invariant: policy wording never enters a
                        # semantic query (checked in tests, never logged).
                        # One shared async read/coverage loop (#306): safety
                        # recovery traverses the same
                        # discover/select/read/assess/expand/search_more
                        # mechanism as normal and ordinary repair retrieval.
                        _safety_needs: Any = None
                        try:  # noqa: SIM105
                            if isinstance(resolved_turn, dict):
                                raw_needs = resolved_turn.get("information_needs", None)
                                _safety_needs = (
                                    list(raw_needs) if isinstance(raw_needs, list) else None
                                )
                        except Exception:
                            _safety_needs = None
                        from aa.conversation.retrieval_node import (
                            aretrieve_with_semantic_selection as _shared_safety_retrieve,
                        )
                        from aa.conversation.retrieval_node import (
                            pack_to_state as _pack_to_state,
                        )

                        fresh = await _shared_safety_retrieve(
                            retrieval_index,
                            list(_safety_queries),
                            config=active_config,
                            resolved_intent=_recovery_request,
                            conversation_context=_conversation_context,
                            user_message=user_message,
                            selection_model=planner_model,
                            information_needs=_safety_needs,
                            query_need_map=None,
                        )
                        _, fresh_dicts = _pack_to_state(fresh)
                    except Exception:
                        break
                    if fresh_dicts:
                        merged_pack = merge_pack_dicts(
                            active_pack,
                            fresh_dicts,
                            resolved_intent=_resolved_intent,
                            conversation_context=_conversation_context,
                            information_needs=_safety_needs,
                        )
                        # Novel evidence is a bonus, never a requirement:
                        # regenerate even when nothing new arrived (the
                        # pack may already support a safe redraft) but
                        # track pack progress so identical retries stop.
                        if merged_pack:
                            active_pack = merged_pack
                    elif not active_pack:
                        break
                    candidate = await _draft_with_pack(
                        active_pack,
                        _recovery_generation_request,
                        wider=True,
                        safety_policy=_recovery_policy,
                    )
                    _recovery_attempts += 1
                    if candidate is None:
                        break
                    certified = await _certify_recovery_candidate(candidate, active_pack)
                    if certified is not None:
                        recovered = certified
                        break
                    continue
            if recovered is not None:
                # Production delivery contract (kodmial/aa#257 recurrence 4):
                # the diversified safe recovery is a certified book delivery,
                # not a fallback. Prior repairs (predicate-count relaxation,
                # outbound-safety clause rescoping, narrowed-adequacy
                # allowlist) never touched this return path, so a
                # verifier-passing safe recovery still carried stale
                # adequacy/qualification telemetry (adequacy "unknown",
                # answers_request/technically_grounded/qualified False) and
                # Gate C counted the drinking turn as ungrounded while
                # relevance passed. The same turn may also carry one
                # targeted/adequacy repair round (repair_rounds=1), so the
                # aggregate signature changed while the category stayed
                # stable. Strategy change at this delivery boundary (not
                # another predicate/clause retune): certify the recovered
                # text exactly like a normal served candidate before
                # returning it.
                try:
                    _safe_pack = list(recovered["pack"])
                except Exception:
                    _safe_pack = list(active_pack)
                if _safe_pack:
                    pack = _safe_pack
                    telemetry["retrieval_passages"] = len(pack)
                    telemetry["retrieval_outcome"] = "repaired"
                    telemetry["answer_generation_window"] = len(pack)
                try:
                    _safe_result = recovered["verification"]
                    _safe_unavailable = len(getattr(_safe_result, "unavailable_unit_ids", ()) or ())
                except Exception:
                    _safe_result = None
                    _safe_unavailable = 0
                telemetry["verifier_unavailable_units"] = int(_safe_unavailable)
                if str(telemetry.get("verifier_outcome", "") or "").strip() not in (
                    "passed",
                    "passed-after-repair",
                    "passed-after-repair-existing-pack",
                    "passed-after-adequacy-repair",
                ):
                    telemetry["verifier_outcome"] = "passed"
                _safe_state = grounding_result_to_state(_safe_result)
                # The recovered delivery supersedes earlier history: its own
                # adequacy determines the turn's failure category, so a stale
                # mark must not poison a certified safe delivery.
                telemetry["failure_category"] = ""
                _record_adequacy(
                    reply_text=str(recovered["text"]),
                    verification_state=_safe_state,
                )
                # Systemic gate (kodmial/aa#372): the independently
                # instantiated whole-turn judge still gates the recovered
                # candidate exactly as it gates ordinary substantive
                # delivery. The practical-focus regeneration above is the
                # bounded mitigation for judge-rejected recoveries; it does
                # not remove the gate. A judge-only negative therefore
                # falls through to the transparent safety-blocked reply
                # instead of being counted as a served success with
                # ``independent_judge_helpful=False``.
                _recovery_judge_rejects = False
                if (
                    not _proven_glue
                    and telemetry.get("adequacy_verdict") == _ADEQ_PASS
                    and whole_turn_judge_model is not None
                ):
                    _recovery_judge_rejects = await _substantive_judge_rejects(
                        str(recovered["text"])
                    )
                if _recovery_judge_rejects:
                    telemetry["safety_recovery_judge_rejected"] = True
                if not _proven_glue and (
                    telemetry.get("adequacy_verdict") == _ADEQ_FAIL or _recovery_judge_rejects
                ):
                    # A safe but inadequate recovery is no certified help,
                    # and an explicit whole-turn judge rejection keeps the
                    # kodmial/aa#372 delivery gate in force: fall through to
                    # the transparent safety-blocked reply instead of
                    # serving it as success.
                    if _recovery_judge_rejects:
                        telemetry["adequacy_verdict"] = _ADEQ_FAIL
                        if not str(telemetry.get("failure_category", "") or "").strip():
                            telemetry["failure_category"] = _FAIL_REPAIR
                        telemetry["answers_request"] = False
                        telemetry["technically_grounded"] = False
                        telemetry["qualified"] = False
                    pass
                else:
                    telemetry["outbound_safety"] = "repaired"
                    telemetry["answer_outcome"] = "served"
                    # A delivered certified recovery supersedes the unsafe
                    # original draft's intermediate typed cause.
                    clear_answer_failure_cause(telemetry)
                    _finish_telemetry()
                    return {
                        "text": str(recovered["text"]),
                        "units": recovered["units"],
                        "verification": _safe_state,
                        "rounds": rounds,
                        "recent_quote_ranges": list(recent_ranges),
                        "telemetry": dict(telemetry),
                        "evidence_pack": list(pack),
                    }
            telemetry["answer_outcome"] = "safety-blocked"
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed("safety-blocked", "no safe recovery", telemetry=dict(telemetry))
        telemetry["outbound_safety"] = "pass"
        # Whole-turn adequacy on the served candidate (kodmial/aa#251):
        # identifiers alone never prove relevance. A substantive turn that
        # collapsed to all-glue fails explicitly instead of serving glue
        # as a helpful success.
        _served_state = grounding_result_to_state(result)
        _record_adequacy(reply_text=final, verification_state=_served_state)
        # Systemic gate (kodmial/aa#372): the final served candidate is
        # judged exactly as live qualification judges it. An explicit
        # negative fails the turn instead of delivering
        # verifier-passing but unhelpful text as a qualified success.
        _served_judge_rejects = False
        if (
            not _proven_glue
            and telemetry.get("adequacy_verdict") == _ADEQ_PASS
            and whole_turn_judge_model is not None
        ):
            _served_judge_rejects = await _substantive_judge_rejects(final)
        if not _proven_glue and (
            telemetry.get("adequacy_verdict") == _ADEQ_FAIL or _served_judge_rejects
        ):
            telemetry["answer_outcome"] = "adequacy-failed"
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed(
                "adequacy-failed", "served candidate inadequate", telemetry=dict(telemetry)
            )
        try:
            telemetry["evidence_quoted_to_user"] = int(_served_book_quotes(final))
        except Exception:
            telemetry["evidence_quoted_to_user"] = 0
        if transport_segments is not None:
            # Preserve the split verdict: the complete verified answer is
            # served across sequential transport segments (delivery splits
            # deterministically); adequacy below judges the full text so no
            # trailing supported substance escapes relevance/grounding.
            telemetry["answer_outcome"] = "served-split"
            telemetry["transport_split"] = True
            telemetry["transport_segments"] = len(transport_segments)
        else:
            telemetry["answer_outcome"] = "served"
            if transport_segments is None:
                telemetry.setdefault("transport_split", False)
                telemetry.setdefault("transport_segments", 1)
        _finish_telemetry()
        return {
            "text": final,
            "units": units,
            "verification": grounding_result_to_state(result),
            "rounds": rounds,
            "recent_quote_ranges": list(recent_ranges),
            "telemetry": dict(telemetry),
            "evidence_pack": list(pack),
            "segments": list(transport_segments) if transport_segments is not None else [final],
        }

    # Conversational delivery (issue #301): a planner-certified
    # conversational turn (model-resolved conversational mode with zero
    # queries, legitimate-glue reason and an empty Evidence Pack) whose
    # single draft/verify attempt produced no verifier verdict is served
    # with one model-composed dialogue reply (empty evidence, live
    # request verbatim), never a fixed string. The candidate still
    # passes the envelope, language, leak, quote-budget and
    # outbound-safety gates inside generate_dialogue_reply. Substantive
    # turns never enter this boundary and fail as typed outcomes.
    # A verifier that reports any book-required unit proves the planner
    # misclassified a book-dependent request: such a turn must not be
    # marked successful via this fallback even when the pack is empty.
    # When a separately instantiated whole-turn judge is supplied, it
    # additionally guards the result-None boundary (validation failure
    # or outage carries no scope signal): a substantive-claim verdict
    # serves honest retry as failure instead of qualified fallback.
    # Turn-independent, never an exact-question special case.
    if (
        _proven_glue
        and not pack
        and not passed
        and not _verifier_claims_book
        and _effective_reason == "legitimate-glue"
    ):
        if whole_turn_judge_model is not None:
            try:
                from aa.conversation.whole_turn_judge import judge_whole_turn as _fb_judge

                _fb_slice = _remaining_budget_s()
                if _fb_slice >= TURN_VERIFIER_MIN_SLICE_S:
                    _fb_probe = (
                        current_draft
                        if isinstance(current_draft, str) and current_draft.strip()
                        else user_message
                    )
                    _fb_verdict = await _fb_judge(
                        resolved_intent=_resolved_request,
                        reply=_fb_probe,
                        context=_conversation_context,
                        model=whole_turn_judge_model,
                    )
                    telemetry["independent_judge_substantive"] = bool(
                        _fb_verdict.contains_substantive_claim
                    )
                    if bool(_fb_verdict.contains_substantive_claim):
                        logger.info(
                            "v2 fallback withheld by whole-turn judge",
                            extra={"category": "fallback-substantive-overturn"},
                        )
                        telemetry["adequacy_verdict"] = _ADEQ_FAIL
                        if not str(telemetry.get("failure_category", "") or "").strip():
                            telemetry["failure_category"] = _FAIL_REPAIR
                        telemetry["answers_request"] = False
                        telemetry["technically_grounded"] = False
                        telemetry["qualified"] = False
                        _finish_telemetry()
                        raise TurnFailed(
                            "fallback-substantive-overturn",
                            "judge withheld fallback",
                            telemetry=dict(telemetry),
                        )
            except TurnFailed:
                raise
            except Exception as exc:
                logger.info(
                    "v2 fallback judge failed closed",
                    extra={"category": type(exc).__name__},
                )
        _dialogue_fallback = await generate_dialogue_reply(
            user_message=user_message,
            summary=summary,
            recent=list(recent or []),
            answer_model=answer_model,
            telemetry=telemetry,
        )
        if _dialogue_fallback is None:
            telemetry["answer_outcome"] = "conversational-generation-failed"
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed(
                "conversational-generation-failed",
                "no dialogue candidate",
                telemetry=dict(telemetry),
            )
        telemetry["outbound_safety"] = "pass"
        telemetry["answer_outcome"] = "conversational-generated"
        telemetry["adequacy_verdict"] = _ADEQ_PASS
        telemetry["answers_request"] = True
        telemetry["technically_grounded"] = False
        telemetry["qualified"] = True
        _finish_telemetry()
        return {
            "text": _dialogue_fallback,
            "units": [],
            "verification": grounding_result_to_state(None),
            "rounds": rounds,
            "recent_quote_ranges": list(recent_ranges),
            "telemetry": dict(telemetry),
            "evidence_pack": list(pack),
        }

    # Repair budget exhausted: narrow to supported material, serve honest
    # unavailability for a substantive request without book evidence, and
    # keep clarification only for positively proven glue (kodmial/aa#251).
    # A substantive turn never serves plausible generic help as success.
    narrowed = keep_supported_text(units, result) if units else ""
    substantive_narrowing_ok = (
        initial_query_count is None or initial_query_count == 0 or has_supported_book_unit(result)
    )
    # Origin-specific book quota for narrowed delivery (#308).
    _tail_user_spans = certified_user_span_texts(
        draft=current_draft,
        units=units if units else [],
        result=result,
        pack=pack,
        recent=list(recent or []),
        user_message=user_message,
    )

    def _tail_book_quotes(candidate: str) -> int:
        return final_book_quote_chars(
            candidate,
            user_span_texts=_tail_user_spans,
            pack=pack,
            recent=list(recent or []),
            user_message=user_message,
        )

    if (
        narrowed
        and substantive_narrowing_ok
        and contains_cyrillic(narrowed)
        and not leaks_internal_terms(narrowed)
        and envelope_passes(narrowed)
        and _tail_book_quotes(narrowed) <= QUOTE_BUDGET_CHARS
    ):
        # Narrowed material also certifies through the outbound gate:
        # repair budget is already exhausted here, so an unsafe narrowing
        # falls back to the transparent safe-unavailability reply.
        if not certify_outbound_safety(narrowed):
            telemetry["outbound_safety"] = "blocked"
            telemetry["outbound_safety_category"] = outbound_safety_category(narrowed)
            telemetry["answer_outcome"] = "safety-blocked"
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed("safety-blocked", "narrowed unsafe", telemetry=dict(telemetry))
        telemetry["outbound_safety"] = "pass"
        telemetry["answer_outcome"] = "narrowed-supported"
        # Narrowing preserves verified supported material when part of the
        # draft is unavailable/unsupported (existing partial-failure
        # contract). Whole-turn adequacy is recorded for qualification,
        # but the narrowed supported subset is still served rather than
        # collapsing to retry: unavailable units are excluded from the
        # served text, so per-claim grounding holds for what is delivered.
        # A narrowed subset that is irrelevant or all-glue must not be
        # served as success: fall back to honest failure when the
        # whole-turn relevance invariant fails. Other failures (for
        # example partial verifier unavailability, where excluded units
        # preserve per-claim grounding) keep the narrowing contract.
        _record_adequacy(
            reply_text=narrowed,
            verification_state=grounding_result_to_state(result),
        )
        if (
            not _proven_glue
            and telemetry.get("adequacy_verdict") == _ADEQ_FAIL
            and str(telemetry.get("failure_category", "") or "").strip()
            in ("irrelevant-citation", "all-glue-for-substantive")
        ):
            telemetry["answer_outcome"] = "adequacy-failed"
            if not str(telemetry.get("failure_category", "") or "").strip():
                telemetry["failure_category"] = _FAIL_REPAIR
            telemetry["adequacy_verdict"] = _ADEQ_FAIL
            telemetry["answers_request"] = False
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = False
            _finish_telemetry()
            raise TurnFailed("adequacy-failed", "narrowed inadequate", telemetry=dict(telemetry))
        _finish_telemetry()
        return {
            "text": narrowed,
            "units": units,
            "verification": grounding_result_to_state(result),
            "rounds": rounds,
            "recent_quote_ranges": list(recent_ranges),
            "telemetry": dict(telemetry),
            "evidence_pack": list(pack),
        }
    if narrowed and (not envelope_passes(narrowed)):
        try:
            compacted = compact_text_to_envelope(narrowed)
        except ValueError:
            telemetry["answer_outcome"] = "envelope-exceeded"
            _finish_telemetry()
            raise TurnFailed("envelope-exceeded", "narrowed overflow", telemetry=dict(telemetry))  # noqa: B904
        if (
            envelope_passes(compacted)
            and contains_cyrillic(compacted)
            and not leaks_internal_terms(compacted)
            and _tail_book_quotes(compacted) <= QUOTE_BUDGET_CHARS
        ):
            if not certify_outbound_safety(compacted):
                telemetry["outbound_safety"] = "blocked"
                telemetry["outbound_safety_category"] = outbound_safety_category(compacted)
                telemetry["answer_outcome"] = "safety-blocked"
                if not str(telemetry.get("failure_category", "") or "").strip():
                    telemetry["failure_category"] = _FAIL_REPAIR
                telemetry["adequacy_verdict"] = _ADEQ_FAIL
                telemetry["answers_request"] = False
                telemetry["technically_grounded"] = False
                telemetry["qualified"] = False
                _finish_telemetry()
                raise TurnFailed("safety-blocked", "compacted unsafe", telemetry=dict(telemetry))
            telemetry["outbound_safety"] = "pass"
            telemetry["answer_outcome"] = "narrowed-compacted"
            _finish_telemetry()
            return {
                "text": compacted,
                "units": units,
                "verification": grounding_result_to_state(result),
                "rounds": rounds,
                "recent_quote_ranges": list(recent_ranges),
                "telemetry": dict(telemetry),
                "evidence_pack": list(pack),
            }
    if _end_to_end_elapsed_s() > _effective_turn_budget_s():
        # End-to-end guard: no verified supported material exists and
        # the turn already spent its whole budget. Fail as a typed
        # unsuccessful outcome (no further model call, no canned text).
        logger.info(
            "v2 slow turn fails as typed outcome",
            extra={"category": "turn-budget-fallback"},
        )
        _mark_turn_budget_exceeded()
        telemetry["answer_outcome"] = "retry-turn-budget"
        _finish_telemetry()
        raise TurnFailed(
            "turn-budget-exceeded", "end-to-end budget spent", telemetry=dict(telemetry)
        )
    if not _proven_glue and not pack:
        # Substantive request without any book evidence: typed
        # unsuccessful outcome, never plausible generic help.
        telemetry["answer_outcome"] = "unavailable-substantive-no-evidence"
        if not str(telemetry.get("failure_category", "") or "").strip():
            telemetry["failure_category"] = _FAIL_REPAIR
        telemetry["adequacy_verdict"] = _ADEQ_FAIL
        telemetry["answers_request"] = False
        telemetry["technically_grounded"] = False
        telemetry["qualified"] = False
        _finish_telemetry()
        raise TurnFailed(
            "unavailable-substantive-no-evidence", "no book evidence", telemetry=dict(telemetry)
        )
    if _proven_glue and not _verifier_claims_book:
        _dialogue_tail = await generate_dialogue_reply(
            user_message=user_message,
            summary=summary,
            recent=list(recent or []),
            answer_model=answer_model,
            telemetry=telemetry,
        )
        if _dialogue_tail is not None:
            # Conversational delivery contract (kodmial/aa#362): the
            # repair-exhausted tail fallback serves the same certified
            # conversational telemetry as the main fallback. Without an
            # explicit adequacy pass the sent dialogue carries an unknown
            # verdict and Gate C fails it as live-meta-direct even though
            # the text is a direct natural reply. Generic,
            # turn-independent, never an exact-question rule.
            telemetry["outbound_safety"] = "pass"
            telemetry["answer_outcome"] = "conversational-generated"
            telemetry["adequacy_verdict"] = _ADEQ_PASS
            telemetry["answers_request"] = True
            telemetry["technically_grounded"] = False
            telemetry["qualified"] = True
            _finish_telemetry()
            return {
                "text": _dialogue_tail,
                "units": units,
                "verification": grounding_result_to_state(result),
                "rounds": rounds,
                "recent_quote_ranges": recent_ranges,
                "telemetry": dict(telemetry),
                "evidence_pack": list(pack),
            }
    # Judge-reconciled tail rescue (kodmial/aa#385): same planner-mode
    # decoupling as above, for turns that reach the repair-exhausted tail
    # with an irrelevant non-empty pack. The existing candidate is served
    # only when the verifier reports no book scope and the whole-turn
    # judge independently certifies helpful, addresses_intent and no
    # substantive claim. No new answer generation, no extra verifier
    # round; at most the one bounded judge call inside the helper, skipped
    # when budgets are spent. Substantive or unavailable turns still fail
    # closed to clarification.
    #
    # Qualification #532: for a #530 non-book partial salvage, judge the
    # supported subset, never the original candidate. Deterministic gates
    # already rejected the unsupported sibling, so serving the full draft
    # here would bypass that quarantine.
    try:
        _tail_candidate = current_draft if isinstance(current_draft, str) else ""
        _tail_units = units
        _tail_result = result
        _tail_state = grounding_result_to_state(result)
        if _serveable_partial_salvage:
            _tail_kept = keep_supported_units(units, result) if units and result is not None else []
            _tail_text = keep_supported_text(units, result) if units and result is not None else ""
            if _tail_kept and _tail_text:
                _tail_candidate = _tail_text
                _tail_units = _tail_kept
                _tail_state = narrowed_grounding_state(_tail_kept, result)
            else:
                # Fail closed: the salvage narrowed to no usable
                # supported text, so there is no certified subset to
                # rescue. Leaving the full draft as the candidate would
                # let the judge certify a unit the deterministic gates
                # already rejected, bypassing the quarantine above.
                _tail_candidate = ""
                _tail_units = []
                _tail_state = grounding_result_to_state(None)
    except NameError:
        _tail_candidate = ""
        _tail_units = []
        _tail_result = None
        _tail_state = grounding_result_to_state(None)
    if _tail_candidate.strip() and await _judge_reconciled_dialogue(
        _tail_candidate, _tail_units, _tail_result
    ):
        telemetry["outbound_safety"] = "pass"
        telemetry["answer_outcome"] = "conversational-generated"
        telemetry["adequacy_verdict"] = _ADEQ_PASS
        telemetry["failure_category"] = ""
        telemetry["answers_request"] = True
        telemetry["technically_grounded"] = False
        telemetry["qualified"] = True
        # A certified dialogue delivery supersedes intermediate rejection
        # causes; a product-success snapshot must not advertise them.
        clear_answer_failure_cause(telemetry)
        _finish_telemetry()
        return {
            "text": _tail_candidate,
            "units": _tail_units,
            "verification": _tail_state,
            "rounds": rounds,
            "recent_quote_ranges": list(recent_ranges),
            "telemetry": dict(telemetry),
            "evidence_pack": list(pack),
        }
    telemetry["answer_outcome"] = "clarification-unavailable"
    if not str(telemetry.get("failure_category", "") or "").strip():
        telemetry["failure_category"] = _FAIL_REPAIR
    # Preserve the typed causal chain (kodmial/aa#436): an earlier
    # specific cause stays authoritative; when no specific cause was
    # recorded the terminal boundary records an explicit local unknown
    # instead of inventing one.
    attach_failure_cause(
        telemetry,
        terminal_unknown_cause(telemetry.get("answer_failure_cause"), stage="finalization"),
    )
    telemetry["adequacy_verdict"] = _ADEQ_FAIL
    telemetry["answers_request"] = False
    telemetry["technically_grounded"] = False
    telemetry["qualified"] = False
    _finish_telemetry()
    raise TurnFailed("clarification-unavailable", "no verified answer", telemetry=dict(telemetry))


async def answer_pipeline_node(
    state: Any,
    *,
    answer_model: Any,
    verifier_model: Any,
    planner_model: Any | None = None,
    retrieval_index: Any | None = None,
    retrieval_config: Any | None = None,
    whole_turn_judge_model: Any | None = None,
) -> dict[str, Any]:
    """LangGraph answer node: state in, grounded Russian reply out."""
    from aa.conversation.graph_state import NORMAL_ROUTE

    if str(state.get("route", NORMAL_ROUTE)) != NORMAL_ROUTE:
        return {}
    user_message = str(state.get("current_user_message", ""))
    if not user_message.strip():
        from aa.conversation.graph_runtime import GraphRuntimeError as _EmptyTurnError

        raise _EmptyTurnError("empty-turn", "refusing an empty turn")
    messages = [item for item in state.get("messages", []) if isinstance(item, BaseMessage)]
    _search_queries = state.get("search_queries", [])
    _initial_query_count = len(_search_queries) if isinstance(_search_queries, list) else 0
    # End-to-end guard (recurrence 10): measure the already-spent
    # upstream graph-turn cost (planner wall clock + local retrieval)
    # from orchestration state so the answer phase can bound its own
    # model calls by the remaining turn budget. Counts/latencies only,
    # never prompts or text.
    _upstream_latency_ms = 0.0
    try:
        _prior_retry = state.get("retry_state", {})
        _prior_retry_d = dict(_prior_retry) if isinstance(_prior_retry, dict) else {}
        _prior_planner = float(_prior_retry_d.get("planner_latency_ms", 0.0) or 0.0)
        _retrieval_latency = state.get("retrieval_latency_ms", 0.0)
        _retrieval_f = (
            float(_retrieval_latency) if isinstance(_retrieval_latency, (int, float)) else 0.0
        )
        _upstream_latency_ms = max(0.0, _prior_planner) + max(0.0, _retrieval_f)
    except (TypeError, ValueError):
        _upstream_latency_ms = 0.0
    try:
        _prior_retry_for_reason = state.get("retry_state", {})
        _prior_retry_for_reason_d = (
            dict(_prior_retry_for_reason) if isinstance(_prior_retry_for_reason, dict) else {}
        )
        _prior_reason = str(_prior_retry_for_reason_d.get("planner_reason", ""))
        _prior_outcome_for_reason = str(_prior_retry_for_reason_d.get("planner_outcome", ""))
        _prior_trace = str(_prior_retry_for_reason_d.get("turn_trace_id", ""))
        _prior_mode = str(
            _prior_retry_for_reason_d.get("planner_mode", state.get("planner_mode", "retrieval"))
            or "retrieval"
        )
        _prior_intent = str(
            _prior_retry_for_reason_d.get("resolved_intent", state.get("resolved_intent", "")) or ""
        )
    except Exception:
        _prior_reason = ""
        _prior_outcome_for_reason = ""
        _prior_trace = ""
        _prior_mode = str(state.get("planner_mode", "retrieval") or "retrieval")
        _prior_intent = str(state.get("resolved_intent", "") or "")
    try:
        _canonical_ctx = state.get("conversation_context", None)
        _canonical_ctx_d = dict(_canonical_ctx) if isinstance(_canonical_ctx, dict) else None
    except Exception:
        _canonical_ctx_d = None
    try:
        _resolved_turn_raw = state.get("resolved_turn", None)
        if isinstance(_resolved_turn_raw, dict):
            _resolved_turn_d = dict(_resolved_turn_raw)
        else:
            _resolved_turn_d = None
    except Exception:
        _resolved_turn_d = None
    try:
        _ctx_digest = str(state.get("context_digest", "") or "")
    except Exception:
        _ctx_digest = ""
    try:
        _selection_events_raw = state.get("retrieval_metadata", None)
        _selection_events_d = (
            dict(_selection_events_raw) if isinstance(_selection_events_raw, dict) else None
        )
    except Exception:
        _selection_events_d = None
    # Share the graph-level per-turn DAG (kodmial/aa#380): planner and
    # retrieval already recorded on it via state; the answer phase
    # continues the same hashed turn id.
    try:
        from aa.conversation.semantic_work_plan import ensure_turn_dag as _ensure_answer_dag

        _answer_dag = _ensure_answer_dag(state)
    except Exception:
        _answer_dag = None
    failed_turn: TurnFailed | None = None
    failed_traceback: Any = None
    try:
        outcome = await run_v2_answer_turn(
            user_message=user_message,
            summary=str(state.get("conversation_summary", "")),
            recent=recent_history(messages, current_user_message=user_message),
            evidence_pack=[
                item for item in state.get("evidence_pack", []) if isinstance(item, dict)
            ],
            answer_model=answer_model,
            verifier_model=verifier_model,
            planner_model=planner_model if planner_model is not None else answer_model,
            retrieval_index=retrieval_index,
            retrieval_config=retrieval_config,
            recent_quote_ranges=[
                item for item in state.get("recent_quote_ranges", []) if isinstance(item, dict)
            ],
            initial_query_count=_initial_query_count,
            upstream_latency_ms=_upstream_latency_ms,
            planner_reason=_prior_reason or None,
            planner_outcome_raw=_prior_outcome_for_reason or None,
            turn_trace_id=_prior_trace or None,
            planner_mode=_prior_mode or None,
            resolved_intent=_prior_intent or None,
            whole_turn_judge_model=whole_turn_judge_model,
            conversation_context=_canonical_ctx_d,
            resolved_turn=_resolved_turn_d,
            context_digest=_ctx_digest or None,
            selection_events=_selection_events_d,
            turn_dag=_answer_dag,
        )
    except TurnFailed as exc:
        failed_turn = exc
        failed_traceback = exc.__traceback__
        outcome = {"telemetry": dict(exc.telemetry or {})}
    telemetry = dict(outcome.get("telemetry", {}))
    # Enrich with upstream graph stages so one privacy-safe snapshot
    # distinguishes planner, retrieval, answer, verifier and repair.
    # Only counts/latencies/outcomes travel here, never prompts or text.
    try:
        search_queries = state.get("search_queries", [])
        query_count = len(search_queries) if isinstance(search_queries, list) else 0
        retrieval_latency = state.get("retrieval_latency_ms", 0.0)
        retrieval_latency_f = (
            float(retrieval_latency) if isinstance(retrieval_latency, (int, float)) else 0.0
        )
        over_budget = bool(state.get("retrieval_over_budget", False))
        pack_items = state.get("evidence_pack", [])
        pack_count = len(pack_items) if isinstance(pack_items, list) else 0
        planner_invoked = bool(state.get("planner_invoked", False))
        prior_retry = state.get("retry_state", {})
        prior_retry_d = dict(prior_retry) if isinstance(prior_retry, dict) else {}
        prior_planner_latency = prior_retry_d.get("planner_latency_ms", 0.0)
        try:
            prior_planner_latency_f = float(prior_planner_latency)
        except (TypeError, ValueError):
            prior_planner_latency_f = 0.0
        prior_planner_outcome = str(prior_retry_d.get("planner_outcome", ""))
        telemetry["planner_query_count"] = max(
            int(telemetry.get("planner_query_count", 0) or 0), query_count
        )
        if prior_planner_latency_f:
            telemetry["planner_latency_ms"] = round(
                float(telemetry.get("planner_latency_ms", 0.0) or 0.0) + prior_planner_latency_f,
                1,
            )
        telemetry["retrieval_latency_ms"] = round(
            float(telemetry.get("retrieval_latency_ms", 0.0) or 0.0) + retrieval_latency_f,
            1,
        )
        telemetry["retrieval_passages"] = max(
            int(telemetry.get("retrieval_passages", 0) or 0), pack_count
        )
        telemetry["retrieval_over_budget"] = bool(
            telemetry.get("retrieval_over_budget", False) or over_budget
        )
        if "retrieval_outcome" not in telemetry or telemetry.get("retrieval_outcome") in (
            "skipped-initial",
            "preloaded",
        ):
            if query_count == 0 and pack_count == 0:
                telemetry["retrieval_outcome"] = "skipped-glue"
            elif pack_count:
                telemetry["retrieval_outcome"] = "evidence-ready"
            else:
                telemetry["retrieval_outcome"] = "empty-pack"
        if "planner_outcome" not in telemetry or telemetry.get("planner_outcome") in (
            "skipped-initial",
        ):
            if prior_planner_outcome:
                telemetry["planner_outcome"] = prior_planner_outcome
            else:
                telemetry["planner_outcome"] = "invoked" if planner_invoked else "unknown"
        try:
            from aa.conversation.answer_adequacy import planner_reason_for as _reason_enrich

            prior_reason = str(prior_retry_d.get("planner_reason", "") or "")
            if prior_reason:
                telemetry["planner_reason"] = prior_reason
            elif str(telemetry.get("planner_reason", "") or "").strip() in ("", "unknown"):
                telemetry["planner_reason"] = _reason_enrich(
                    int(telemetry.get("planner_query_count", 0) or 0),
                    str(telemetry.get("planner_outcome", "") or ""),
                )
        except Exception:
            pass
        if not str(telemetry.get("turn_trace_id", "") or "").strip():
            try:
                from aa.conversation.answer_adequacy import new_turn_trace_id as _new_trace

                telemetry["turn_trace_id"] = _new_trace()
            except Exception:
                pass
        if not str(telemetry.get("runtime_sha", "") or "").strip():
            try:
                from aa.conversation.answer_adequacy import runtime_sha as _rt_sha

                telemetry["runtime_sha"] = _rt_sha()
            except Exception:
                pass
    except Exception:
        pass
    # A failed answer exits run_v2_answer_turn before the normal return path.
    # Preserve the same upstream planner/retrieval enrichment on that path;
    # otherwise GraphTurnRuntime records the pre-enrichment defaults as if
    # those stages had been skipped, even though their attempts ran.
    if failed_turn is not None:
        failed_turn.telemetry = telemetry
        raise failed_turn.with_traceback(failed_traceback)

    retry_state: dict[str, Any] = {"answer_rounds": int(outcome["rounds"])}
    if telemetry:
        # Privacy-safe stage telemetry travels in orchestration state only;
        # it carries counts/latencies/outcomes, never user or evidence text.
        retry_state["turn_telemetry"] = telemetry
    # The exact evidence bundle actually used (including repair/recovery)
    # travels back into LangGraph state here, not merely inside a local
    # return structure. The finalizer digests this same pack (kodmial/aa#304).
    served_text = str(outcome["text"])
    served_pack = [
        dict(item) for item in (outcome.get("evidence_pack", []) or []) if isinstance(item, dict)
    ]
    # Never reuse the pre-repair state pack when the outcome carries no
    # evidence: a repair that acquired new evidence but did not populate
    # the outcome must fail closed on the empty pack downstream instead
    # of certifying an outdated bundle.
    # Serialized unit texts let the finalizer bind the exact delivered
    # text to stored claim verdicts by verbatim text (renumbering-safe),
    # so narrowing/compaction subsets verify without borrowed verdicts.
    served_unit_texts: list[dict[str, Any]] = []
    try:
        for unit in outcome.get("units", []) or []:
            unit_id = str(getattr(unit, "unit_id", ""))
            unit_text = str(getattr(unit, "text", ""))
            if unit_id and unit_text:
                served_unit_texts.append({"unit_id": unit_id, "text": unit_text})
    except Exception:
        served_unit_texts = []
    return {
        "draft_response": served_text,
        "final_response": served_text,
        "evidence_pack": served_pack,
        "grounding_result": dict(outcome["verification"]),
        "retry_state": retry_state,
        "recent_quote_ranges": list(outcome["recent_quote_ranges"]),
        "response_unit_texts": served_unit_texts,
    }


__all__ = [
    "ANSWER_DRAFT_ATTEMPT_BUDGET_S",
    "ANSWER_FAST_RETRY_MAX_HISTORY",
    "ANSWER_FAST_RETRY_MAX_PASSAGES",
    "ANSWER_GENERATION_MAX_PASSAGES",
    "LOCAL_GUARD_REPAIR_MAX_REGENERATIONS",
    "MAX_PACK_PASSAGES",
    "MAX_TARGETED_REPAIR_ROUNDS",
    "OUTBOUND_RECOVERY_QUERIES",
    "RELEVANCE_REPAIR_INSTRUCTION",
    "TURN_ANSWER_MIN_SLICE_S",
    "TURN_END_TO_END_BUDGET_S",
    "TURN_REPAIR_TIME_BUDGET_S",
    "TURN_VERIFIER_MIN_SLICE_S",
    "TurnFailed",
    "anchored_adequacy_regen_prompt",
    "anchored_relevance_repair_prompt",
    "anchored_repair_focus",
    "build_safety_recovery_queries",
    "certified_user_span_texts",
    "final_book_quote_chars",
    "generate_dialogue_reply",
    "is_relevance_only_failure",
    "repair_focus_for_result",
    "safety_candidate_fingerprint",
    "safety_recovery_request",
    "answer_pipeline_node",
    "apply_answer_generation_window",
    "certify_outbound_safety",
    "compact_supported_to_envelope",
    "contains_cyrillic",
    "grounding_result_to_state",
    "has_only_unsupported_non_book_units",
    "has_relevant_supported_book_unit",
    "has_supported_book_unit",
    "has_supported_unit",
    "keep_relevant_supported_text",
    "keep_relevant_supported_units",
    "keep_supported_text",
    "keep_supported_units",
    "leaks_internal_terms",
    "merge_pack_dicts",
    "narrowed_grounding_state",
    "outbound_safety_category",
    "run_v2_answer_turn",
    "strip_adjacent_quotes",
    "unsupported_unit_texts",
]
