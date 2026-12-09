"""P0 #562: restore the semantic meeting invitation on normal dialogue.

The #327 helpers and deterministic FSM were present, but ordinary text
and voice turns never reached them. These regression tests enter the
normal Telegram application ingress, carry a typed planner observation
through a verified certificate, and prove offer/accept/results/exit
paths without any additional model call.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda

from aa.app import Application
from aa.config import Settings
from aa.conversation.finalization import (
    AnswerCandidate,
    certify_candidate,
    context_digest_for_turn,
    normalize_answer_text,
    verify_certificate,
)
from aa.conversation.graph import build_turn_graph, turn_input
from aa.conversation.graph_runtime import GraphTurnRuntime
from aa.conversation.planner_node import run_planner
from aa.conversation.planner_schema import QueryPlan, validate_query_plan
from aa.meeting_directory.loader import reset_cache
from aa.meeting_invitation.fsm import MeetingState
from aa.meeting_invitation.policy import MeetingObservation, PolicyContext, decide_action
from aa.meeting_invitation.rendering import (
    BTN_DECLINE,
    BTN_IN_PERSON,
    BTN_OFFER_ACCEPT,
    BTN_ONLINE,
    ONLINE_CATALOG_URL,
    STALE_TEXT,
)
from aa.meeting_invitation.service import MeetingService
from aa.opencode.runtime import OpenCodeConfig, StubOpenCodeRuntime
from aa.telegram.transport import (
    StubTelegramTransport,
    TelegramIncoming,
    VoiceAttachment,
)
from aa.telegram.tts import TtsPipeline

FRESH_NOW = datetime(2026, 10, 6, 12, 0, tzinfo=UTC)
STALE_NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
ANSWER_TEXT = "Понимаю. Давайте разберёмся спокойно, шаг за шагом."


def _settings() -> Settings:
    return Settings.from_env({})


def _stub_runtime() -> StubOpenCodeRuntime:
    return StubOpenCodeRuntime(
        OpenCodeConfig(base_url="http://127.0.0.1:4096", command="opencode", workdir=".")
    )


def _plan(
    *,
    mode: str = "retrieval",
    relevant: bool = False,
    event: str = "none",
    text: str = "как справиться с тягой",
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "mode": mode,
        "meeting": {
            "relevant": relevant,
            "event": event,
            "related_offer_turn_id": "",
            "meeting_format": "",
            "place_query": "",
        },
    }
    if mode == "conversational":
        base.update({"resolved_intent": "", "queries": []})
    else:
        base.update(
            {
                "resolved_intent": text,
                "queries": [text],
                "information_needs": [{"need_id": "need-1", "text": text}],
            }
        )
    return base


def _script_model(
    replies: list[Any], seen: list[list[BaseMessage]] | None = None
) -> Runnable[list[BaseMessage], Any]:
    queue = list(replies)

    def _reply(messages: list[BaseMessage]) -> Any:
        if seen is not None:
            seen.append(list(messages))
        if not queue:
            raise AssertionError("model called more times than scripted")
        return queue.pop(0)

    return RunnableLambda(_reply)


class _ScriptedGraph:
    """Production-runtime stand-in returning a real certificate and observation."""

    def __init__(self, observation: dict[str, Any], *, text: str = ANSWER_TEXT) -> None:
        self.observation = dict(observation)
        self.text = text
        self.calls = 0
        self.checkpointer = None

    async def ainvoke(self, payload: dict[str, Any], config: Any | None = None) -> dict[str, Any]:
        _ = config
        self.calls += 1
        question = str(payload.get("current_user_message", ""))
        normalized = normalize_answer_text(self.text)
        candidate = AnswerCandidate(
            text=normalized,
            evidence_bundle=[],
            context_digest=context_digest_for_turn(
                question=question,
                resolved_intent=question,
                summary="",
                recent_texts=[],
            ),
            outcome_kind="clarification",
        )
        certificate = certify_candidate(
            candidate=candidate,
            grounding_result=None,
            question=question,
            resolved_intent=question,
            summary="",
            recent_messages=[],
        )
        verify_certificate(candidate=candidate, certificate=certificate)
        return {
            "route": "normal",
            "final_response": normalized,
            "draft_response": normalized,
            "answer_candidate": candidate.model_dump(mode="json"),
            "verification_certificate": certificate.model_dump(mode="json"),
            "evidence_pack": [],
            "meeting_observation": dict(self.observation),
            "retry_state": {},
        }


def _application(
    graph: _ScriptedGraph,
    *,
    meetings: MeetingService | None = None,
    tts_pipeline: TtsPipeline | None = None,
    voice_pipeline: Any | None = None,
) -> tuple[Application, StubTelegramTransport]:
    transport = StubTelegramTransport()
    runtime = GraphTurnRuntime()
    runtime.attach_graph(graph)
    app = Application(
        _settings(),
        transport=transport,
        opencode_runtime=_stub_runtime(),
        graph_runtime=runtime,
        meeting_service=meetings,
        tts_pipeline=tts_pipeline,
        voice_pipeline=voice_pipeline,
    )
    return app, transport


def _text(chat_id: int, update_id: int, text: str) -> TelegramIncoming:
    return TelegramIncoming(
        update_id=update_id,
        chat_id=chat_id,
        message_id=update_id,
        text=text,
        command=None,
    )


def _find_callback_token(transport: StubTelegramTransport, label: str) -> str:
    markups: list[Any] = [reply.reply_markup for reply in reversed(transport.sent)]
    markups.extend(edit.get("markup") for edit in reversed(transport.markup_edits))
    for markup in markups:
        if not isinstance(markup, dict):
            continue
        for row in markup.get("inline_keyboard", []):
            for button in row:
                if button.get("text") == label:
                    return str(button["callback_data"])
    raise AssertionError(f"callback token not found: {label}")


async def _press(
    app: Application,
    transport: StubTelegramTransport,
    *,
    chat_id: int,
    update_id: int,
    label: str,
) -> None:
    flow = app.meetings.flow_for(chat_id)
    bound = int(flow.bound_message_id or 0) if flow is not None else update_id
    token = _find_callback_token(transport, label)
    await app._process_dispatched_update(
        TelegramIncoming(
            update_id=update_id,
            chat_id=chat_id,
            message_id=bound,
            text="",
            is_callback=True,
            callback_id=f"cq-{update_id}",
            callback_data=token,
            sender_id=chat_id,
            callback_message_id=bound,
        )
    )


async def _run(app: Application, incoming: TelegramIncoming) -> None:
    await app._process_dispatched_update(incoming)


def _assert_confirmed_receipt(app: Application, chat_id: int, channel: str) -> None:
    runtime = app._graph_runtime
    assert runtime is not None
    thread = runtime.thread_id(chat_id)
    store = runtime.last_certificate_for_thread(thread)
    certificate_id = store["certificate"]["certificate_id"]
    receipts = runtime.last_receipts_for_thread(thread)
    assert any(
        receipt.get("certificate_id") == certificate_id
        and receipt.get("channel") == channel
        and receipt.get("status") == "confirmed"
        for receipt in receipts
    )


# ---------------------------------------------------------------------------
# Planner: one existing call carries the typed semantic decision.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "Мне тяжело вечером, кажется, я не справляюсь",
        "Не знаю, как начать и с чего вообще",
        "Жена говорит, что я пью слишком много",
    ],
)
async def test_planner_emits_typed_observation_in_same_single_call(utterance: str) -> None:
    seen: list[list[BaseMessage]] = []
    model = _script_model([_plan(relevant=True, text=utterance)], seen)
    plan = await run_planner(utterance, model=model)
    assert len(seen) == 1
    assert plan.meeting.relevant is True
    assert plan.meeting.event == "none"


async def test_graph_state_carries_planner_meeting_observation() -> None:
    seen: list[list[BaseMessage]] = []
    model = _script_model([_plan(relevant=True)], seen)
    graph = build_turn_graph(planner_model=model)
    result = await graph.ainvoke(turn_input("мне плохо и я не знаю, что делать"))
    assert len(seen) == 1
    assert result["meeting_observation"]["relevant"] is True


def test_plan_validation_preserves_valid_and_sanitizes_unknown_event() -> None:
    valid = validate_query_plan(
        QueryPlan(
            mode="conversational",
            resolved_intent="",
            queries=[],
            meeting={"relevant": True, "event": "reports_attendance"},  # type: ignore[arg-type]
        )
    )
    assert valid.meeting.relevant is True
    assert valid.meeting.event == "reports_attendance"
    sanitized = validate_query_plan(
        QueryPlan(
            mode="conversational",
            resolved_intent="",
            queries=[],
            meeting={"relevant": True, "event": "made-up"},  # type: ignore[arg-type]
        )
    )
    assert sanitized.meeting.event == "none"


def test_plan_validation_defaults_missing_meeting_to_inert() -> None:
    plan = validate_query_plan(QueryPlan(mode="conversational", resolved_intent="", queries=[]))
    assert plan.meeting.relevant is False
    assert plan.meeting.event == "none"


def test_only_fully_confirmed_channel_authorizes_an_offer() -> None:
    cert = "cert-1"
    assert Application._delivery_confirmed_for_certificate(
        [{"certificate_id": cert, "channel": "sendMessage", "status": "confirmed"}], cert
    )
    # A partial split delivery never authorizes an offer.
    assert not Application._delivery_confirmed_for_certificate(
        [
            {"certificate_id": cert, "channel": "sendMessage", "status": "confirmed"},
            {"certificate_id": cert, "channel": "sendMessage", "status": "failed"},
        ],
        cert,
    )
    # A voice attempt that fell back to a fully confirmed text delivery
    # remains eligible; the failed channel is a separate attempt.
    assert Application._delivery_confirmed_for_certificate(
        [
            {"certificate_id": cert, "channel": "sendVoice", "status": "failed"},
            {"certificate_id": cert, "channel": "sendMessage", "status": "confirmed"},
        ],
        cert,
    )
    assert not Application._delivery_confirmed_for_certificate(
        [{"certificate_id": "other", "channel": "sendMessage", "status": "confirmed"}], cert
    )


def test_policy_requires_model_relevance_and_code_constraints() -> None:
    ctx = PolicyContext(invitation_state="IDLE", directory_available=True)
    assert decide_action(MeetingObservation(event="none"), ctx) == "none"
    assert decide_action(MeetingObservation(event="none", relevant=True), ctx) == "offer_meeting"
    declined = PolicyContext(
        invitation_state="DECLINED", declined_this_session=True, directory_available=True
    )
    assert decide_action(MeetingObservation(event="none", relevant=True), declined) == "none"
    attending = PolicyContext(
        invitation_state="IDLE", already_attends=True, directory_available=True
    )
    assert decide_action(MeetingObservation(event="none", relevant=True), attending) == "none"


# ---------------------------------------------------------------------------
# Normal text ingress: offer, accept, online results, and exit.
# ---------------------------------------------------------------------------


async def test_text_ingress_offers_after_certified_answer_and_online_results() -> None:
    reset_cache()
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7001, 1, "Мне тяжело вечером и я не справляюсь"))
        # Exactly one turn graph call; the offer itself is zero-model.
        assert graph.calls == 1
        _assert_confirmed_receipt(app, 7001, "sendMessage")
        assert len(transport.sent) == 2
        assert transport.sent[0].text == ANSWER_TEXT
        assert "собрание" in transport.sent[1].text.lower()
        flow = app.meetings.flow_for(7001)
        assert flow is not None and flow.state == MeetingState.OFFERED

        await _press(app, transport, chat_id=7001, update_id=2, label=BTN_OFFER_ACCEPT)
        flow = app.meetings.flow_for(7001)
        assert flow is not None and flow.state == MeetingState.CHOOSE_FORMAT

        await _press(app, transport, chat_id=7001, update_id=3, label=BTN_ONLINE)
        flow = app.meetings.flow_for(7001)
        assert flow is not None and flow.state == MeetingState.SHOW_RESULTS
        assert flow.results.occurrence_keys
        assert graph.calls == 1
        assert any("aarussia.ru" in item.text for item in transport.sent)

        await _press(app, transport, chat_id=7001, update_id=4, label=BTN_DECLINE)
        flow = app.meetings.flow_for(7001)
        assert flow is not None and flow.state == MeetingState.CANCELLED
        assert graph.calls == 1
    finally:
        await app.stop()


async def test_text_ingress_in_person_city_results_and_exit() -> None:
    reset_cache()
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7002, 11, "Не знаю, как начать и с чего вообще"))
        await _press(app, transport, chat_id=7002, update_id=12, label=BTN_OFFER_ACCEPT)
        await _press(app, transport, chat_id=7002, update_id=13, label=BTN_IN_PERSON)
        flow = app.meetings.flow_for(7002)
        assert flow is not None and flow.state == MeetingState.AWAIT_CITY

        # City text enters through the same normal Telegram ingress and is
        # resolved by the offline wizard with no graph/model call.
        await _run(app, _text(7002, 14, "Москва"))
        flow = app.meetings.flow_for(7002)
        assert flow is not None and flow.state == MeetingState.SHOW_RESULTS
        assert flow.results.occurrence_keys
        assert graph.calls == 1
        assert any("aarussia.ru" in item.text for item in transport.sent)

        await _press(app, transport, chat_id=7002, update_id=15, label=BTN_DECLINE)
        flow = app.meetings.flow_for(7002)
        assert flow is not None and flow.state == MeetingState.CANCELLED
        assert graph.calls == 1
    finally:
        await app.stop()


# ---------------------------------------------------------------------------
# Negative, declined, attendance, emergency and stale-directory cases.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("greeting", ["привет", "спасибо", "как называется книга?"])
async def test_greetings_and_unrelated_turns_do_not_offer(greeting: str) -> None:
    graph = _ScriptedGraph({"relevant": False, "event": "none"})
    app, transport = _application(graph)
    await app.start()
    try:
        await _run(app, _text(7003, 21, greeting))
        assert graph.calls == 1
        assert len(transport.sent) == 1
        assert app.meetings.flow_for(7003) is None
    finally:
        await app.stop()


async def test_emergency_turn_never_offers_and_never_calls_graph() -> None:
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    app, transport = _application(graph)
    await app.start()
    try:
        await _run(app, _text(7004, 31, "Я не могу дышать"))
        assert graph.calls == 0
        assert len(transport.sent) == 1
        assert app.meetings.flow_for(7004) is None
    finally:
        await app.stop()


async def test_typed_decline_removes_offer_and_blocks_repeat() -> None:
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7005, 41, "Мне тяжело вечером и я не справляюсь"))
        assert len(transport.sent) == 2
        graph.observation = {"relevant": True, "event": "declines_offer"}
        await _run(app, _text(7005, 42, "Спасибо, но пока не готов"))
        assert graph.calls == 2
        # Only the normal answer is sent; decline produces no new chat text.
        assert len(transport.sent) == 3
        flow = app.meetings.flow_for(7005)
        assert flow is not None
        assert flow.state == MeetingState.DECLINED

        # A later relevant turn must not re-offer after a typed refusal.
        graph.observation = {"relevant": True, "event": "none"}
        await _run(app, _text(7005, 43, "А что ещё помогает?"))
        assert graph.calls == 3
        assert len(transport.sent) == 4
        assert app.meetings.declined_this_session(7005) is True
    finally:
        await app.stop()


async def test_reported_attendance_blocks_proactive_offer_without_new_reason() -> None:
    graph = _ScriptedGraph({"relevant": True, "event": "reports_attendance"})
    app, transport = _application(graph)
    await app.start()
    try:
        await _run(app, _text(7006, 51, "Я уже хожу на собрания по вторникам"))
        assert graph.calls == 1
        assert len(transport.sent) == 1
        assert app.meetings.reported_attendance(7006) is True

        graph.observation = {"relevant": True, "event": "none"}
        await _run(app, _text(7006, 52, "Но всё равно тяжело"))
        assert graph.calls == 2
        assert len(transport.sent) == 2
        assert app.meetings.flow_for(7006) is None
    finally:
        await app.stop()


async def test_stale_directory_uses_verified_link_and_records_limitation() -> None:
    reset_cache()
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: STALE_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7007, 61, "Мне плохо и я не знаю, что делать"))
        await _press(app, transport, chat_id=7007, update_id=62, label=BTN_OFFER_ACCEPT)
        await _press(app, transport, chat_id=7007, update_id=63, label=BTN_ONLINE)
        flow = app.meetings.flow_for(7007)
        assert flow is not None
        assert flow.state == MeetingState.DONE
        assert flow.results.fallback == "schedule_stale"
        assert flow.results.directory_link == ONLINE_CATALOG_URL
        assert any(STALE_TEXT in item.text for item in transport.sent)
        assert any(ONLINE_CATALOG_URL in item.text for item in transport.sent)
        assert graph.calls == 1
    finally:
        await app.stop()


# ---------------------------------------------------------------------------
# Voice ingress: ASR text enters the same turn and offer path.
# ---------------------------------------------------------------------------


async def test_service_error_answer_never_offers() -> None:
    from aa.conversation.failures import SERVICE_ERROR_REPLY

    graph = _ScriptedGraph({"relevant": True, "event": "none"}, text=SERVICE_ERROR_REPLY)
    app, transport = _application(graph)
    await app.start()
    try:
        await _run(app, _text(7009, 81, "Мне тяжело вечером"))
        assert graph.calls == 1
        assert len(transport.sent) == 1
        assert transport.sent[0].text == SERVICE_ERROR_REPLY
        assert app.meetings.flow_for(7009) is None
    finally:
        await app.stop()


class _FailingOfferTransport(StubTelegramTransport):
    """First answer send succeeds; the follow-up offer send fails."""

    def __init__(self) -> None:
        super().__init__()
        self.send_calls = 0

    async def send(self, reply: Any) -> int:
        from aa.telegram.transport import TelegramApiError

        self.send_calls += 1
        if self.send_calls >= 2:
            raise TelegramApiError("injected offer send failure")
        return await super().send(reply)


async def test_offer_delivery_failure_leaves_no_phantom_state() -> None:
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    transport = _FailingOfferTransport()
    runtime = GraphTurnRuntime()
    runtime.attach_graph(graph)
    app = Application(
        _settings(),
        transport=transport,
        opencode_runtime=_stub_runtime(),
        graph_runtime=runtime,
        meeting_service=MeetingService(clock=lambda: FRESH_NOW),
    )
    await app.start()
    try:
        await _run(app, _text(7010, 91, "Мне тяжело вечером"))
        assert graph.calls == 1
        assert len(transport.sent) == 1
        flow = app.meetings.flow_for(7010)
        assert flow is None or flow.state not in {
            MeetingState.OFFERED,
            MeetingState.CHOOSE_FORMAT,
            MeetingState.AWAIT_CITY,
            MeetingState.CLARIFY_CITY,
            MeetingState.SHOW_RESULTS,
        }
    finally:
        await app.stop()


class _FakeRecognizer:
    available = True


class _FakeVoicePipeline:
    recognizer = _FakeRecognizer()

    async def transcribe_voice_with_presentation(
        self,
        *,
        file_id: str,
        file_size_bytes: int | None = None,
        duration_seconds: int | None = None,
    ) -> tuple[str, str]:
        _ = (file_id, file_size_bytes, duration_seconds)
        return ("Мне тяжело вечером, что делать?", "unknown")


class _FakeSynthesizer:
    available = True

    def synthesize(self, text: str, speaker: str) -> list[float]:
        _ = (text, speaker)
        return [0.1] * 8


class _FakeEncoder:
    def encode(self, samples: Any, *, workdir: Any) -> bytes:
        _ = (samples, workdir)
        return b"OggS-fake"


def _tts_pipeline() -> TtsPipeline:
    return TtsPipeline(
        synthesizer=_FakeSynthesizer(),
        encoder=_FakeEncoder(),
        tts_gate=asyncio.Semaphore(1),
    )


async def test_voice_ingress_offers_after_confirmed_voice_delivery() -> None:
    reset_cache()
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(
        graph,
        meetings=meetings,
        tts_pipeline=_tts_pipeline(),
        voice_pipeline=_FakeVoicePipeline(),
    )
    await app.start()
    try:
        incoming = TelegramIncoming(
            update_id=71,
            chat_id=7008,
            message_id=71,
            text="",
            command=None,
            voice=VoiceAttachment(file_id="f1", duration_seconds=5, file_size_bytes=100),
        )
        await _run(app, incoming)
        assert graph.calls == 1
        _assert_confirmed_receipt(app, 7008, "sendVoice")
        assert len(transport.sent_voices) == 1
        assert len(transport.sent) == 1
        assert "собрание" in transport.sent[0].text.lower()
        flow = app.meetings.flow_for(7008)
        assert flow is not None and flow.state == MeetingState.OFFERED
    finally:
        await app.stop()


# ---------------------------------------------------------------------------
# Typed acceptance and explicit re-request through normal text ingress.
# ---------------------------------------------------------------------------


async def test_typed_acceptance_edits_offer_keyboard_without_new_message() -> None:
    reset_cache()
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7011, 101, "Мне тяжело вечером и я не справляюсь"))
        assert graph.calls == 1
        assert len(transport.sent) == 2
        assert len(transport.markup_edits) == 1

        graph.observation = {"relevant": True, "event": "accepts_offer"}
        await _run(app, _text(7011, 102, "Да, давайте попробуем"))
        # The typed acceptance is applied to the already delivered offer
        # keyboard; it never sends a second offer message or planner call.
        assert graph.calls == 2
        assert len(transport.sent) == 3
        assert len(transport.markup_edits) == 2
        latest = transport.markup_edits[-1]["markup"]
        labels = [button["text"] for row in latest["inline_keyboard"] for button in row]
        assert BTN_ONLINE in labels and BTN_IN_PERSON in labels
        flow = app.meetings.flow_for(7011)
        assert flow is not None and flow.state == MeetingState.CHOOSE_FORMAT

        await _press(app, transport, chat_id=7011, update_id=103, label=BTN_ONLINE)
        flow = app.meetings.flow_for(7011)
        assert flow is not None and flow.state == MeetingState.SHOW_RESULTS
        assert graph.calls == 2
    finally:
        await app.stop()


async def test_callback_cancel_at_later_step_blocks_proactive_reoffer() -> None:
    reset_cache()
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7012, 111, "Не знаю, как начать и с чего вообще"))
        await _press(app, transport, chat_id=7012, update_id=112, label=BTN_OFFER_ACCEPT)
        await _press(app, transport, chat_id=7012, update_id=113, label=BTN_IN_PERSON)
        flow = app.meetings.flow_for(7012)
        assert flow is not None and flow.state == MeetingState.AWAIT_CITY

        await _press(app, transport, chat_id=7012, update_id=114, label=BTN_DECLINE)
        flow = app.meetings.flow_for(7012)
        assert flow is not None and flow.state == MeetingState.CANCELLED
        assert app.meetings.declined_this_session(7012) is True
        sent_before = len(transport.sent)
        calls_before = graph.calls

        graph.observation = {"relevant": True, "event": "none"}
        await _run(app, _text(7012, 115, "А что ещё помогает?"))
        assert graph.calls == calls_before + 1
        # Only the normal answer is sent; the earlier cancel is respected.
        assert len(transport.sent) == sent_before + 1
        flow = app.meetings.flow_for(7012)
        assert flow is not None and flow.state == MeetingState.CANCELLED
    finally:
        await app.stop()


async def test_explicit_ask_after_decline_restarts_offer() -> None:
    graph = _ScriptedGraph({"relevant": True, "event": "none"})
    meetings = MeetingService(clock=lambda: FRESH_NOW)
    app, transport = _application(graph, meetings=meetings)
    await app.start()
    try:
        await _run(app, _text(7013, 121, "Мне тяжело вечером и я не справляюсь"))
        graph.observation = {"relevant": True, "event": "declines_offer"}
        await _run(app, _text(7013, 122, "Спасибо, но пока не готов"))
        flow = app.meetings.flow_for(7013)
        assert flow is not None and flow.state == MeetingState.DECLINED
        sent_before = len(transport.sent)

        # An explicit user-initiated request to find a meeting is a new
        # reason and may restart the opt-in path after the earlier decline.
        graph.observation = {"relevant": True, "event": "asks_to_find"}
        await _run(app, _text(7013, 123, "Ладно, подскажите, где найти собрание"))
        assert graph.calls == 3
        assert len(transport.sent) == sent_before + 2
        flow = app.meetings.flow_for(7013)
        assert flow is not None and flow.state == MeetingState.OFFERED
    finally:
        await app.stop()
