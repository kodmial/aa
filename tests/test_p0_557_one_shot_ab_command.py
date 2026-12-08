"""Provider-free contract tests for kodmial/aa#557.

The owner-only issue-comment command is the operational entry point for the
existing bounded one-shot retrieval A/B. These tests pin the Definition of
Done without starting OpenCode, a provider, Telegram, the corpus or a model
call:

- only the exact owner command on issue #553 selects mode one-shot-ab;
- non-owner, PR, wrong-issue and non-exact comments can never start live work;
- the verified current-main SHA is used and a stale SHA is rejected;
- an active real AA campaign blocks before bootstrap with a typed BLOCKED result;
- an unavailable run inventory fails closed, never silently allowing live work;
- a repeated delivery of the same command is deduplicated by run identity;
- same SHA/config terminal A/B evidence prevents another experiment;
- existing push/workflow_dispatch scenario2 + one-shot-ab semantics are intact.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
from typing import Any, cast

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "diagnose_gate_c_scenario2.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "aa-gate-c-scenario2-diagnostic.yml"
SHA = "a" * 40
OTHER_SHA = "b" * 40


@pytest.fixture(scope="module")
def diag() -> Any:
    module_name = "diagnose_gate_c_scenario2_557"
    spec = importlib.util.spec_from_file_location(module_name, str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def workflow_text() -> str:
    return WORKFLOW_PATH.read_text(encoding="utf-8")


def _event_file(
    tmp_path: pathlib.Path,
    *,
    body: str = "/aa-one-shot-ab",
    issue: int = 553,
    pull_request: bool = False,
    actor: str = "kodmial",
    comment_id: int = 777,
) -> pathlib.Path:
    payload = {
        "issue": {
            "number": issue,
            "pull_request": {"url": "https://example.invalid/pr"} if pull_request else None,
        },
        "comment": {"id": comment_id, "body": body},
        "sender": {"login": actor},
    }
    path = tmp_path / "event.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _preflight_args(
    diag: Any, tmp_path: pathlib.Path, event_path: pathlib.Path, sha: str = SHA
) -> argparse.Namespace:
    return cast(
        argparse.Namespace,
        diag.build_parser().parse_args(
            [
                "--mode",
                "one-shot-ab",
                "--ab-preflight-only",
                "--ab-event-path",
                str(event_path),
                "--main-sha",
                sha,
                "--run-id",
                "12345",
                "--owner",
                "kodmial",
                "--repo",
                "aa",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        ),
    )


_UNSET = object()


def _patch_inventory(
    diag: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    main_sha: str = SHA,
    active: Any = _UNSET,
    command: Any = _UNSET,
    comments: Any = _UNSET,
    active_reason: str = "ok",
    command_reason: str = "ok",
    comments_reason: str = "ok",
    current_reason: str = "ok",
) -> None:
    active_value: list[dict[str, Any]] | None = [] if active is _UNSET else active
    command_value: list[dict[str, Any]] | None = [] if command is _UNSET else command
    comments_value: list[dict[str, Any]] | None = [] if comments is _UNSET else comments
    monkeypatch.setattr(
        diag,
        "fetch_current_main_sha",
        lambda owner, repo, token: (main_sha, current_reason),
    )
    monkeypatch.setattr(
        diag,
        "fetch_active_ab_campaign_runs",
        lambda owner, repo, token: (active_value, active_reason),
    )
    monkeypatch.setattr(
        diag,
        "fetch_ab_command_runs",
        lambda owner, repo, token: (command_value, command_reason),
    )
    monkeypatch.setattr(
        diag,
        "fetch_ab_issue_comments",
        lambda owner, repo, issue, token: (comments_value, comments_reason),
    )


# ---------------------------------------------------------------------------
# Workflow entry-point contract
# ---------------------------------------------------------------------------


def test_workflow_adds_only_the_exact_issue_comment_trigger(workflow_text: str) -> None:
    assert "issue_comment:" in workflow_text
    assert "types:\n      - created" in workflow_text
    assert "pull_request_target" not in workflow_text
    assert "workflow_run:" not in workflow_text
    assert "schedule:" not in workflow_text
    # The operational route is explicitly owner/issue/body gated at job level.
    assert "github.event.issue.number == 553" in workflow_text
    assert "github.event.issue.pull_request == null" in workflow_text
    assert "github.actor == github.repository_owner" in workflow_text
    assert "github.event.comment.body == '/aa-one-shot-ab'" in workflow_text
    assert "github.event.comment.body == '/aa-one-shot-ab' && 'one-shot-ab'" in workflow_text
    # No coding-agent, production bot or generic qualification path is invoked.
    assert "continuum-opencode" not in workflow_text
    assert "continuum-issue-scheduler" not in workflow_text
    assert "TELEGRAM_BOT_TOKEN" not in workflow_text
    assert "aa-self-proving-qualification" not in workflow_text


def test_command_selects_existing_ab_mode_and_identity(workflow_text: str) -> None:
    # The command branch sets the existing mode without changing dispatch.
    assert 'if [ "$EVENT_NAME" = "issue_comment" ]; then' in workflow_text
    assert 'mode="one-shot-ab"' in workflow_text
    assert "default: scenario2" in workflow_text
    assert "one-shot-ab" in workflow_text
    # Run identity/artifact identify the command entry point.
    assert "command=${{ github.event.comment.id || 'none' }}" in workflow_text
    assert '"entry":"%s"' in workflow_text
    assert 'entry="issue-command"' in workflow_text
    assert "ab-run-marker.json" in workflow_text
    # The existing bounded A/B experiment is unchanged.
    assert "--mode one-shot-ab" in workflow_text
    assert "--ab-issue 553" in workflow_text
    assert "aa-gate-c-scenario2-diagnostic-${{ github.run_id }}-one-shot-ab" in workflow_text
    assert "steps.mode.outputs.mode == 'scenario2'" in workflow_text
    assert "--issue 418" in workflow_text
    # Preflight runs before OpenCode installation and corpus bootstrap.
    preflight = workflow_text.index("Preflight owner one-shot A/B command")
    assert preflight < workflow_text.index("Install AA pinned OpenCode")
    assert preflight < workflow_text.index("Restore offline canonical corpus")


def test_workflow_preflight_is_read_only_and_reuses_existing_script(
    workflow_text: str,
) -> None:
    assert "actions: read" in workflow_text
    assert "--ab-preflight-only" in workflow_text
    assert '--ab-event-path "$GITHUB_EVENT_PATH"' in workflow_text
    assert "GH_TOKEN" not in workflow_text
    preflight_block = workflow_text.split("Preflight owner one-shot A/B command")[1][:1000]
    assert "workflow_dispatch" not in preflight_block


def test_workflow_preflight_publication_flag_uses_comment_result(
    workflow_text: str,
) -> None:
    block = workflow_text.split("Preflight owner one-shot A/B command")[1][:2000]
    assert "comment_published" in block
    assert "preflight-published=true" in block
    # The old existence-only check must not remain as the publication signal.
    old_check = (
        "if [ -f diagnostic-scenario2-out/preflight.json ]; then\n"
        '            echo "preflight-published=true"'
    )
    assert old_check not in block


def test_comment_body_is_compared_via_env_never_shell_interpolation(
    workflow_text: str,
) -> None:
    # The exact body reaches the mode step only through the env mapping; it is
    # never interpolated into a run script or printed to the log.
    assert workflow_text.count("${{ github.event.comment.body }}") == 1
    assert "COMMENT_BODY: ${{ github.event.comment.body }}" in workflow_text
    assert '"$COMMENT_BODY" != "/aa-one-shot-ab"' in workflow_text
    assert 'echo "$COMMENT_BODY"' not in workflow_text
    assert "printf '%s' \"$COMMENT_BODY\"" not in workflow_text


# ---------------------------------------------------------------------------
# Pure command authorization and preflight decisions
# ---------------------------------------------------------------------------


def _decision(diag: Any, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "event_name": "issue_comment",
        "issue_number": 553,
        "is_pull_request": False,
        "actor": "kodmial",
        "repository_owner": "kodmial",
        "comment_body": "/aa-one-shot-ab",
        "comment_id": 777,
        "main_sha": SHA,
        "current_main_sha": SHA,
        "own_run_id": "12345",
        "runs": [],
        "runs_reason": "ok",
        "comments": [],
        "comments_reason": "ok",
        "config_digest": "abc123",
    }
    values.update(overrides)
    return cast(dict[str, Any], diag.ab_preflight_decision(**values))


def test_only_the_exact_owner_command_is_authorized(diag: Any) -> None:
    assert diag.authorize_one_shot_ab_command(
        event_name="issue_comment",
        issue_number=553,
        is_pull_request=False,
        actor="kodmial",
        repository_owner="kodmial",
        comment_body="/aa-one-shot-ab",
    ) == (True, "authorized")
    for update in (
        {"event_name": "push"},
        {"issue_number": 554},
        {"is_pull_request": True},
        {"actor": "someone-else"},
        {"comment_body": "/aa-one-shot-ab "},
        {"comment_body": "/aa-one-shot-ab\n"},
        {"comment_body": "/aa-one-shot-ab extra"},
    ):
        values = {
            "event_name": "issue_comment",
            "issue_number": 553,
            "is_pull_request": False,
            "actor": "kodmial",
            "repository_owner": "kodmial",
            "comment_body": "/aa-one-shot-ab",
        }
        values.update(update)
        allowed, reason = diag.authorize_one_shot_ab_command(**values)
        assert allowed is False
        assert reason != "authorized"


def test_ready_command_uses_the_verified_current_main_sha(diag: Any) -> None:
    decision = _decision(diag)
    assert decision == {"allowed": True, "stage": "preflight", "reason": "ready"}
    assert _decision(diag, current_main_sha=OTHER_SHA)["reason"] == "stale-sha"
    assert _decision(diag, main_sha="not-a-sha")["reason"] == "sha-unavailable"
    assert _decision(diag, current_main_sha="")["reason"] == "sha-unavailable"


def test_unrelated_and_non_owner_events_are_rejected(diag: Any) -> None:
    assert _decision(diag, issue_number=419)["reason"] == "wrong-command-issue"
    assert _decision(diag, is_pull_request=True)["reason"] == "pull-request-comment"
    assert _decision(diag, actor="outsider")["reason"] == "non-owner-actor"
    assert _decision(diag, comment_body="/aa-one-shot-ab now")["reason"] == "non-exact-command"
    assert _decision(diag, event_name="push")["reason"] == "not-issue-comment-event"


def test_unavailable_run_or_comment_inventory_fails_closed(diag: Any) -> None:
    decision = _decision(diag, runs=None, runs_reason="run-inventory-unavailable")
    assert decision["allowed"] is False
    assert decision["stage"] == "run-inventory"
    assert decision["reason"] == "run-inventory-unavailable"

    decision = _decision(diag, comments=None, comments_reason="github-api-unavailable")
    assert decision["allowed"] is False
    assert decision["stage"] == "comment-inventory"
    assert decision["reason"] == "github-api-unavailable"


def test_active_inventory_paginates_each_status_independently(
    diag: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_payload(path: str, token: str) -> tuple[Any, str]:
        status = path.split("status=")[1].split("&")[0]
        page = int(path.rsplit("page=", 1)[1])
        if status in {"in_progress", "queued"}:
            start = (page - 1) * 100
            batch = [
                {"id": index, "status": status} for index in range(start, min(start + 100, 250))
            ]
            return {"workflow_runs": batch, "total_count": 250}, "ok"
        return {"workflow_runs": [], "total_count": 0}, "ok"

    monkeypatch.setattr(diag, "_github_api_payload", fake_payload)
    runs, reason = diag.fetch_active_ab_campaign_runs("owner", "repo", "token")
    assert reason == "ok"
    assert runs is not None
    assert len(runs) == 500


def test_malformed_run_entry_fails_closed(diag: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_payload(path: str, token: str) -> tuple[Any, str]:
        return {
            "workflow_runs": [{"id": 1, "status": "in_progress"}, "bad"],
            "total_count": 2,
        }, "ok"

    monkeypatch.setattr(diag, "_github_api_payload", fake_payload)
    runs, reason = diag.fetch_active_ab_campaign_runs("owner", "repo", "token")
    assert runs is None
    assert reason == "run-inventory-invalid-entry"
    command_runs, command_reason = diag.fetch_ab_command_runs("owner", "repo", "token")
    assert command_runs is None
    assert command_reason == "run-inventory-invalid-entry"


def test_active_real_campaign_blocks_before_live_work(diag: Any) -> None:
    active = [
        {
            "id": 9,
            "status": "in_progress",
            "path": ".github/workflows/aa-runtime.yml",
        }
    ]
    decision = _decision(diag, runs=active)
    assert decision["allowed"] is False
    assert decision["stage"] == "campaign"
    assert decision["reason"] == "active-campaign:aa-runtime.yml"

    # Own run and a lightweight/non-campaign workflow never block.
    assert (
        _decision(diag, runs=[{"id": 12345, "status": "in_progress", "path": "x"}])["allowed"]
        is True
    )
    assert (
        _decision(
            diag,
            runs=[
                {
                    "id": 10,
                    "status": "in_progress",
                    "path": ".github/workflows/continuum-opencode.yml",
                }
            ],
        )["allowed"]
        is True
    )


def test_missing_or_unknown_run_status_fails_closed(diag: Any) -> None:
    missing = _decision(
        diag,
        runs=[{"id": 9, "path": ".github/workflows/aa-runtime.yml"}],
    )
    assert missing["allowed"] is False
    assert missing["reason"] == "run-inventory-missing-status"
    unknown = _decision(
        diag,
        runs=[
            {
                "id": 9,
                "status": "mystery",
                "path": ".github/workflows/aa-runtime.yml",
            }
        ],
    )
    assert unknown["allowed"] is False
    assert unknown["reason"].startswith("run-inventory-unknown-status:")


def test_repeated_command_identity_is_deduplicated(diag: Any) -> None:
    runs = [
        {
            "id": 88,
            "event": "issue_comment",
            "head_sha": SHA,
            "status": "completed",
            "display_title": "AA scenario2 diagnostic target=... mode=one-shot-ab command=777",
            "path": ".github/workflows/aa-gate-c-scenario2-diagnostic.yml",
        }
    ]
    decision = _decision(diag, runs=runs)
    assert decision["allowed"] is False
    assert decision["reason"] == "repeated-command"
    # A different delivery (different comment id) is not the same event.
    assert _decision(diag, runs=runs, comment_id=778)["allowed"] is True
    # The same immutable comment remains the same delivery even when main
    # advanced between deliveries; a fresh command is required for a new SHA.
    moved_main = [dict(runs[0], head_sha=OTHER_SHA)]
    assert _decision(diag, runs=moved_main)["reason"] == "repeated-command"
    # An identically titled run of another issue_comment workflow is not this
    # command route and must not create a false repeat.
    other_workflow = [dict(runs[0], path=".github/workflows/aa-runtime-control.yml")]
    assert _decision(diag, runs=other_workflow)["allowed"] is True


def test_terminal_ab_evidence_for_same_sha_and_config_blocks_repeat(diag: Any) -> None:
    for status in (
        diag.AB_STATUS_COMPLETE,
        diag.AB_STATUS_INCOMPLETE,
        diag.AB_STATUS_INCONCLUSIVE,
        diag.AB_STATUS_BLOCKED,
    ):
        marker = diag.ab_terminal_marker(SHA, "abc123", status)
        decision = _decision(
            diag,
            comments=[{"body": marker, "user": {"login": "github-actions[bot]"}}],
        )
        assert decision["allowed"] is False
        assert decision["reason"] == "terminal-ab-evidence"
    other_config = diag.ab_terminal_marker(SHA, "different", diag.AB_STATUS_COMPLETE)
    assert _decision(diag, comments=[{"body": other_config}])["allowed"] is True
    other_sha = diag.ab_terminal_marker(OTHER_SHA, "abc123", diag.AB_STATUS_COMPLETE)
    assert _decision(diag, comments=[{"body": other_sha}])["allowed"] is True


def test_untrusted_terminal_ab_evidence_cannot_block_the_command(diag: Any) -> None:
    marker = diag.ab_terminal_marker(SHA, "abc123", diag.AB_STATUS_BLOCKED)
    forged = {"body": marker, "user": {"login": "outside-contributor"}}
    assert _decision(diag, comments=[forged])["allowed"] is True
    trusted_owner = {"body": marker, "user": {"login": "kodmial"}}
    decision = _decision(diag, comments=[trusted_owner])
    assert decision["allowed"] is False
    assert decision["reason"] == "terminal-ab-evidence"


# ---------------------------------------------------------------------------
# Parent preflight: typed BLOCKED evidence and no provider child
# ---------------------------------------------------------------------------


def test_preflight_success_writes_identity_and_starts_no_child(
    diag: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    event = _event_file(tmp_path)
    _patch_inventory(diag, monkeypatch, comments=[])
    monkeypatch.setenv("GITHUB_EVENT_NAME", "issue_comment")
    monkeypatch.setenv("OPENCODE_MODEL", "provider/primary")
    monkeypatch.setenv("OPENCODE_FALLBACK_MODEL", "provider/fallback")

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("preflight must not start a provider child")

    monkeypatch.setattr(diag, "_run_one_probe", forbidden)
    args = _preflight_args(diag, tmp_path, event)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True)
    exit_code = diag._parent_ab_preflight(args, out_dir, 1800.0, "")
    assert exit_code == diag.EXIT_OK
    preflight = json.loads((out_dir / "preflight.json").read_text(encoding="utf-8"))
    assert preflight["allowed"] is True
    assert preflight["reason"] == "ready"
    assert preflight["stage"] == "preflight"
    assert preflight["main_sha"] == SHA
    assert preflight["command"] == "/aa-one-shot-ab"
    assert preflight["entry"] == "issue-command"
    assert preflight["comment_id"] == 777
    assert not (out_dir / "result.json").exists()


def test_command_entry_rechecks_preflight_before_live_work(
    diag: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", "issue_comment")
    calls: list[str] = []

    def fake_preflight(*args: Any, **kwargs: Any) -> int:
        calls.append("preflight")
        return int(diag.EXIT_OK)

    def fake_main(*args: Any, **kwargs: Any) -> int:
        calls.append("main")
        return int(diag.EXIT_OK)

    monkeypatch.setattr(diag, "_parent_ab_preflight", fake_preflight)
    monkeypatch.setattr(diag, "_parent_ab_main", fake_main)
    args = diag.build_parser().parse_args(
        ["--mode", "one-shot-ab", "--out-dir", str(tmp_path / "out")]
    )
    assert diag.parent_main(args) == diag.EXIT_OK
    assert calls == ["preflight", "main"]


def test_command_entry_stops_before_live_work_when_recheck_blocks(
    diag: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", "issue_comment")
    calls: list[str] = []

    def fake_preflight(*args: Any, **kwargs: Any) -> int:
        calls.append("preflight")
        return int(diag.EXIT_BOOTSTRAP_FAILED)

    def fake_main(*args: Any, **kwargs: Any) -> int:
        calls.append("main")
        return int(diag.EXIT_OK)

    monkeypatch.setattr(diag, "_parent_ab_preflight", fake_preflight)
    monkeypatch.setattr(diag, "_parent_ab_main", fake_main)
    args = diag.build_parser().parse_args(
        ["--mode", "one-shot-ab", "--out-dir", str(tmp_path / "out")]
    )
    assert diag.parent_main(args) == diag.EXIT_BOOTSTRAP_FAILED
    assert calls == ["preflight"]


@pytest.mark.parametrize(("published", "expected"), [(True, True), (False, False)])
def test_preflight_publication_flag_reflects_api_result(
    diag: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    published: bool,
    expected: bool,
) -> None:
    event = _event_file(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "issue_comment")
    monkeypatch.setenv("OPENCODE_MODEL", "provider/primary")
    monkeypatch.setenv("OPENCODE_FALLBACK_MODEL", "provider/fallback")
    _patch_inventory(
        diag,
        monkeypatch,
        active=[
            {
                "id": 9,
                "status": "in_progress",
                "path": ".github/workflows/aa-runtime.yml",
            }
        ],
    )

    class FakePublisher:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def publish(self, *args: Any, **kwargs: Any) -> bool:
            return published

    monkeypatch.setattr(diag, "IssueProgressPublisher", FakePublisher)
    args = _preflight_args(diag, tmp_path, event)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True)
    exit_code = diag._parent_ab_preflight(args, out_dir, 1800.0, "token")
    assert exit_code == diag.EXIT_BOOTSTRAP_FAILED
    preflight = json.loads((out_dir / "preflight.json").read_text(encoding="utf-8"))
    assert preflight["comment_published"] is expected
    result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result["preflight"]["comment_published"] is expected


@pytest.mark.parametrize(
    ("setup", "expected_reason"),
    [
        ("stale", "stale-sha"),
        ("active", "active-campaign:aa-runtime.yml"),
        ("repeated", "repeated-command"),
        ("terminal", "terminal-ab-evidence"),
        ("inventory", "run-inventory-unavailable"),
    ],
)
def test_blocked_preflight_publishes_typed_result_without_live_work(
    diag: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    setup: str,
    expected_reason: str,
) -> None:
    event = _event_file(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "issue_comment")
    monkeypatch.setenv("OPENCODE_MODEL", "provider/primary")
    monkeypatch.setenv("OPENCODE_FALLBACK_MODEL", "provider/fallback")
    active: list[dict[str, Any]] | None = []
    command: list[dict[str, Any]] | None = []
    comments: list[dict[str, Any]] | None = []
    main_sha = SHA
    active_reason = "ok"
    if setup == "stale":
        main_sha = OTHER_SHA
    elif setup == "active":
        active = [
            {
                "id": 9,
                "status": "in_progress",
                "path": ".github/workflows/aa-runtime.yml",
            }
        ]
    elif setup == "repeated":
        command = [
            {
                "id": 88,
                "event": "issue_comment",
                "head_sha": SHA,
                "status": "completed",
                "display_title": "AA scenario2 diagnostic mode=one-shot-ab command=777",
                "path": ".github/workflows/aa-gate-c-scenario2-diagnostic.yml",
            }
        ]
    elif setup == "terminal":
        status = diag.AB_STATUS_INCOMPLETE
        digest = diag.ab_config_identity("provider/primary", "provider/fallback")["config_digest"]
        comments = [
            {
                "body": diag.ab_terminal_marker(SHA, digest, status),
                "user": {"login": "github-actions[bot]"},
            }
        ]
    elif setup == "inventory":
        active = None
        active_reason = "run-inventory-unavailable"
    _patch_inventory(
        diag,
        monkeypatch,
        main_sha=main_sha,
        active=active,
        command=command,
        comments=comments,
        active_reason=active_reason,
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a blocked preflight must not start a provider child")

    monkeypatch.setattr(diag, "_run_one_probe", forbidden)
    args = _preflight_args(diag, tmp_path, event)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True)
    exit_code = diag._parent_ab_preflight(args, out_dir, 1800.0, "")
    assert exit_code == diag.EXIT_BOOTSTRAP_FAILED
    preflight = json.loads((out_dir / "preflight.json").read_text(encoding="utf-8"))
    assert preflight["allowed"] is False
    assert preflight["reason"] == expected_reason
    result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == diag.AB_STATUS_BLOCKED
    assert result["outcome"] == "blocked"
    assert result["blocked_reason"] == expected_reason
    assert result["preflight"]["reason"] == expected_reason
    assert result["arms"] == []
    report = (out_dir / "final-report.md").read_text(encoding="utf-8")
    assert expected_reason in report
    assert "/aa-one-shot-ab" not in report
