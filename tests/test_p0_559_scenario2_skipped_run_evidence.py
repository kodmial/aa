"""kodmial/aa#559 DoD tests: skipped-run evidence false positive.

The exact proven occurrence is reconciler fingerprint ``fp=80317ed1a437``
(``EVIDENCE_ARTIFACT_MISSING``) for source run 48033495399 at SHA
``1656a2836fbd67f89f9038f5b290dff6925a16b4``. That Actions run was created
by an ordinary ``issue_comment`` wake-up, the job-level guard skipped all
work, and Actions recorded it as a completed ``skipped`` scenario2-titled
run with no jobs and no artifact. The reconciler selected that newest
completed run ahead of the real push-triggered diagnostic run for the same
SHA and falsely escalated a missing-evidence repair issue.

These tests prove the AA-owned diagnostic evidence path now:

- keeps the exact blocked-code/fingerprint classification truthful for a
  real artifact-missing diagnostic run;
- never selects skipped/cancelled/no-work or non-command ``issue_comment``
  runs as scenario2 evidence, and selects the real completed push run that
  actually attempted the diagnostic instead;
- dispatches a fresh missing-run diagnostic when only no-work runs exist,
  rather than minting the false EVIDENCE_ARTIFACT_MISSING repair issue;
- treats the same fingerprint as already escalated (no duplicate issue),
  and classifies new healthy evidence as DELIVERED without reopening it.

Pure, hermetic, network-free; live ``gh`` access is never exercised.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from aa.control import scenario2_triage as triage

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "reconcile_scenario2_diagnostic.py"
DIAG_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "aa-gate-c-scenario2-diagnostic.yml"

# kodmial/aa#559 reconciler escalation comment on #419.
SOURCE_RUN_ID = 48_033_495_399
SOURCE_SHA = "1656a2836fbd67f89f9038f5b290dff6925a16b4"
EXPECTED_FINGERPRINT = "80317ed1a437"
EXPECTED_TITLE = (
    "P0: aa-scenario2-triage EVIDENCE_ARTIFACT_MISSING — "
    "proven diagnostic instrumentation/evidence gap"
)
EXPECTED_ARTIFACT_NAME = f"aa-gate-c-scenario2-diagnostic-{SOURCE_RUN_ID}-scenario2"

# The real push-triggered diagnostic run for the same exact SHA. It ran all
# 22 diagnostic steps and uploaded an intact artifact, but the skipped run
# above was newer and won selection.
REAL_RUN_ID = 48_033_231_228
REAL_RUN_ID_AFTER_FIX = 48_050_000_001
NEW_SHA = "a" * 40

FP_MARKER = f"<!-- aa-scenario2-triage-fp fp={EXPECTED_FINGERPRINT} -->"


@pytest.fixture(scope="module", name="reconciler")
def reconciler_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "reconcile_scenario2_diagnostic", str(SCRIPT_PATH)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reconcile_scenario2_diagnostic"] = module
    spec.loader.exec_module(module)
    return module


def _run(
    *,
    run_id: int,
    sha: str = SOURCE_SHA,
    event: str = "push",
    status: str = "completed",
    conclusion: str | None = "success",
    created: str = "2026-12-08T09:48:47Z",
    mode: str = triage.SCENARIO2_MODE,
    declared_sha: str = "",
) -> triage.DiagnosticRun:
    return triage.DiagnosticRun(
        run_id=run_id,
        head_sha=sha,
        event=event,
        status=status,
        conclusion=conclusion,
        created_at=created,
        updated_at="2026-12-08T10:05:07Z",
        run_number=41,
        html_url=f"https://github.com/kodmial/aa/actions/runs/{run_id}",
        declared_sha=declared_sha,
        mode=mode,
    )


def source_skipped_run() -> triage.DiagnosticRun:
    """Exact Actions shape of the false EVIDENCE_ARTIFACT_MISSING source run."""
    return _run(
        run_id=SOURCE_RUN_ID,
        event="issue_comment",
        conclusion="skipped",
        created="2026-12-08T09:50:21Z",
    )


def real_push_run(run_id: int = REAL_RUN_ID) -> triage.DiagnosticRun:
    """The real push-triggered diagnostic run that carries healthy evidence."""
    return _run(run_id=run_id, event="push", conclusion="success")


def blocked_outcome() -> triage.TriageOutcome:
    return triage.map_typed_outcome(None, blocked_code=triage.BLOCK_ARTIFACT_MISSING)


def healthy_result(run_id: int, sha: str = SOURCE_SHA) -> dict[str, Any]:
    return {
        "schema": triage.DIAGNOSTIC_SCHEMA_VERSION,
        "run_id": run_id,
        "main_sha": sha,
        "run_url": f"https://github.com/kodmial/aa/actions/runs/{run_id}",
        "target_issue": 418,
        "classification": triage.CLASS_DELIVERED,
        "outcome": "delivered",
        "exit_code": 0,
        "probe_direct_model": {
            "probe": "direct-model",
            "status": "completed",
            "exit_code": 0,
            "delivered": True,
            "delivered_elapsed_ms": None,
            "model_request_total_ms": 17279.0,
        },
        "probe_scenario2": {
            "probe": "scenario2",
            "status": "delivered",
            "exit_code": 0,
            "delivered": True,
            "delivered_elapsed_ms": 174600.0,
        },
    }


def write_healthy_artifact(tmp_path: Path, run_id: int, sha: str = SOURCE_SHA) -> Path:
    path = tmp_path / f"{triage.artifact_name_for_run(run_id)}.zip"
    members: dict[str, bytes] = {
        triage.REQUIRED_RESULT_MEMBER: (json.dumps(healthy_result(run_id, sha)) + "\n").encode(),
        triage.REQUIRED_SUPERVISOR_MEMBER: (
            json.dumps(
                {
                    "ts": "2026-12-08T09:48:55.000000+00:00",
                    "mono": 0.1,
                    "event": "supervisor-start",
                    "sha": sha,
                    "policy": "no-per-answer-cutoff",
                    "effective_campaign_allowance_s": 1800.0,
                }
            )
            + "\n"
        ).encode(),
        triage.REQUIRED_SCENARIO_EVENTS_MEMBER: (
            json.dumps(
                {
                    "ts": "2026-12-08T10:05:00.000000+00:00",
                    "mono": 175.0,
                    "event": "delivery",
                    "elapsed_ms": 174600.0,
                    "reply_len": 388,
                    "typing_sends": 8,
                }
            )
            + "\n"
        ).encode(),
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def issue_559_open_body() -> str:
    return "\n".join(
        (
            EXPECTED_TITLE,
            "<!-- continuum-task:implementation -->",
            FP_MARKER,
        )
    )


def _write_json(path: Path, payload: Any) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def runs_payload(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {"workflow_runs": runs}


def run_payload(run: triage.DiagnosticRun, *, run_id_override: int | None = None) -> dict[str, Any]:
    data = dict(run.__dict__)
    run_id = data.pop("run_id")
    if not isinstance(run_id, int):
        raise TypeError("typed runs always carry an integer run_id")
    data["id"] = run_id if run_id_override is None else run_id_override
    return data


@pytest.fixture(name="hermetic_post")
def hermetic_post_fixture(reconciler: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    posted: list[str] = []

    def fake_post_triage_comment(owner: str, repo: str, issue: int, action: Any, body: str) -> str:
        posted.append(body)
        if action.kind == "update" and action.comment_id is not None:
            return f"updated comment {action.comment_id} in place"
        return f"created comment on #{issue}"

    def fake_post_dispatch_marker(owner: str, repo: str, issue: int, marker_body: str) -> None:
        posted.append(marker_body)

    def forbidden_subprocess(args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"hermetic test attempted a subprocess call: {args}")

    monkeypatch.setattr(reconciler, "post_triage_comment", fake_post_triage_comment)
    monkeypatch.setattr(reconciler, "post_dispatch_marker", fake_post_dispatch_marker)
    monkeypatch.setattr(reconciler.subprocess, "run", forbidden_subprocess)
    return posted


def argparse_stub(
    *,
    runs_file: str,
    comments_file: str,
    open_issues_file: str,
    main_sha: str,
    post: bool = True,
    artifact_file: str = "",
) -> Any:
    return type(
        "_TriageArgs",
        (),
        {
            "owner": "kodmial",
            "repo": "aa",
            "triage_issue": 419,
            "main_sha": main_sha,
            "event_sha": [],
            "now_epoch": 2_000_000.0,
            "runs_file": runs_file,
            "comments_file": comments_file,
            "open_issues_file": open_issues_file,
            "artifact_file": artifact_file,
            "post": post,
        },
    )()


# ---------------------------------------------------------------------------
# 1. Exact fingerprint/blocked-code regression and duplicate guard
# ---------------------------------------------------------------------------


def test_exact_fingerprint_and_blocked_code_match_issue_559() -> None:
    outcome = blocked_outcome()
    assert outcome.outcome == triage.OUTCOME_HARNESS_FAILURE
    assert outcome.blocked_code == triage.BLOCK_ARTIFACT_MISSING
    assert outcome.is_success is False
    assert triage.is_done(outcome.outcome) is False

    key = triage.fingerprint_key_for_triage(outcome, {})
    assert key == "EVIDENCE_ARTIFACT_MISSING"
    fingerprint = triage.repair_fingerprint(outcome.blocked_code or "", key)
    assert fingerprint == EXPECTED_FINGERPRINT

    plan = triage.build_repair_issue_plan(
        triage=outcome,
        run=_run(
            run_id=SOURCE_RUN_ID,
            event="push",
            conclusion="failure",
            created="2026-12-08T09:50:21Z",
        ),
        artifact_name=EXPECTED_ARTIFACT_NAME,
        fingerprint_key=key,
        existing_fingerprints=set(),
    )
    assert plan.should_create is True
    assert plan.fingerprint == EXPECTED_FINGERPRINT
    assert plan.title == EXPECTED_TITLE
    assert FP_MARKER in plan.body
    assert f"Source run: #{SOURCE_RUN_ID}" in plan.body
    assert f"Exact SHA: `{SOURCE_SHA}`" in plan.body
    assert "`EVIDENCE_ARTIFACT_MISSING`" in plan.body
    assert "never patch product semantic logic" in plan.body
    assert "must not re-open this issue for new runs" in plan.body


def test_open_issue_559_same_fingerprint_never_duplicates() -> None:
    plan = triage.build_repair_issue_plan(
        triage=blocked_outcome(),
        run=_run(
            run_id=SOURCE_RUN_ID + 1,
            event="push",
            conclusion="failure",
            created="2026-12-08T10:20:00Z",
        ),
        artifact_name=triage.artifact_name_for_run(SOURCE_RUN_ID + 1),
        fingerprint_key="EVIDENCE_ARTIFACT_MISSING",
        existing_fingerprints=triage.parse_issue_fingerprints([issue_559_open_body()]),
    )
    assert plan.fingerprint == EXPECTED_FINGERPRINT
    assert plan.should_create is False
    assert "already has an open repair issue" in plan.reason
    assert plan.title == "" and plan.body == ""


# ---------------------------------------------------------------------------
# 2. No-work runs can never win scenario2 evidence selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("event", "conclusion"),
    [
        ("issue_comment", "skipped"),
        ("issue_comment", "cancelled"),
        ("push", "skipped"),
        ("push", "cancelled"),
        ("push", "startup_failure"),
        ("push", "stale"),
        ("push", "action_required"),
    ],
)
def test_no_work_completed_runs_cannot_carry_scenario2_evidence(
    event: str, conclusion: str
) -> None:
    run = _run(run_id=1, event=event, conclusion=conclusion)
    assert run.could_carry_scenario2_evidence is False


def test_build_repair_issue_plan_never_mints_for_no_work_run() -> None:
    plan = triage.build_repair_issue_plan(
        triage=blocked_outcome(),
        run=source_skipped_run(),
        artifact_name=EXPECTED_ARTIFACT_NAME,
        fingerprint_key="EVIDENCE_ARTIFACT_MISSING",
        existing_fingerprints=set(),
    )
    assert plan.should_create is False
    assert "never mint an evidence-repair issue" in plan.reason
    assert plan.title == "" and plan.body == ""


@pytest.mark.parametrize("conclusion", ["success", "failure", "timed_out"])
def test_attempted_scenario2_runs_can_carry_evidence(conclusion: str) -> None:
    run = _run(run_id=2, event="push", conclusion=conclusion)
    assert run.could_carry_scenario2_evidence is True


def test_one_shot_ab_run_is_never_scenario2_evidence() -> None:
    run = _run(
        run_id=3,
        event="issue_comment",
        conclusion="success",
        mode=triage.ONE_SHOT_AB_MODE,
    )
    assert run.is_one_shot_ab is True
    assert run.could_carry_scenario2_evidence is False


def test_selection_skips_no_work_newer_runs_and_picks_real_evidence() -> None:
    skipped = source_skipped_run()
    cancelled = _run(
        run_id=SOURCE_RUN_ID - 1,
        event="issue_comment",
        conclusion="cancelled",
        created="2026-12-08T09:50:07Z",
    )
    real = real_push_run()
    selection = triage.select_diagnostic_run([skipped, cancelled, real], allowed_shas=(SOURCE_SHA,))
    assert selection.action == "reconcile"
    assert selection.run is not None
    assert selection.run.run_id == REAL_RUN_ID
    assert "newest completed diagnostic run" in selection.reason


def test_declared_selection_also_ignores_no_work_runs() -> None:
    skipped = _run(
        run_id=SOURCE_RUN_ID,
        event="issue_comment",
        conclusion="skipped",
        declared_sha=SOURCE_SHA,
        created="2026-12-08T09:50:21Z",
    )
    real = _run(
        run_id=REAL_RUN_ID,
        event="push",
        conclusion="success",
        declared_sha=SOURCE_SHA,
        created="2026-12-08T09:48:47Z",
    )
    selection = triage.select_declared_run([skipped, real], allowed_shas=(SOURCE_SHA,))
    assert selection.action == "reconcile"
    assert selection.run is not None
    assert selection.run.run_id == REAL_RUN_ID


def test_missing_run_dispatch_is_not_suppressed_by_no_work_runs() -> None:
    no_work = [
        _run(run_id=10, sha=NEW_SHA, event="issue_comment", conclusion="skipped"),
        _run(run_id=11, sha=NEW_SHA, event="issue_comment", conclusion="cancelled"),
        _run(run_id=12, sha=NEW_SHA, event="push", conclusion="startup_failure"),
    ]
    plan = triage.decide_dispatch(
        no_work,
        target_sha=NEW_SHA,
        markers=[],
        now_epoch=2_000_000.0,
    )
    assert plan.should_dispatch is True
    assert plan.attempt == 1
    assert f"sha={NEW_SHA}" in plan.marker_body


def test_non_command_issue_comment_runs_are_titled_ignored() -> None:
    """The workflow no longer names a guarded no-work comment run scenario2."""
    parsed = yaml.safe_load(DIAG_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    run_name = str(parsed.get("run-name", ""))
    command_branch = (
        "github.event.comment.body == '/aa-one-shot-ab' && 'one-shot-ab')"
        " || (github.event_name == 'issue_comment' && 'ignored')"
    )
    assert command_branch in run_name
    # Runs without a recognized mode stay out of the one-shot-A/B namespace.
    assert (
        triage.mode_from_run_record(
            {"display_title": "AA scenario2 diagnostic target=... mode=ignored"}
        )
        == ""
    )


# ---------------------------------------------------------------------------
# 3. CLI: the false escalation is gone and healthy evidence resolves the gap
# ---------------------------------------------------------------------------


def test_cli_selects_real_run_instead_of_newer_skipped_run(
    reconciler: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hermetic_post: list[str],
) -> None:
    healthy_artifact = write_healthy_artifact(tmp_path, REAL_RUN_ID)
    runs_path = _write_json(
        tmp_path / "runs.json",
        runs_payload(
            [
                run_payload(source_skipped_run()),
                run_payload(
                    _run(
                        run_id=SOURCE_RUN_ID - 1,
                        event="issue_comment",
                        conclusion="cancelled",
                        created="2026-12-08T09:50:07Z",
                    )
                ),
                run_payload(real_push_run()),
            ]
        ),
    )
    monkeypatch.setattr(reconciler, "collect_main_sha", lambda owner, repo: SOURCE_SHA)
    artifact_calls: list[int] = []

    def fake_collect_artifact(owner: str, repo: str, run_id: int) -> tuple[int | None, bool]:
        artifact_calls.append(run_id)
        return (124_400_000_001, False)

    monkeypatch.setattr(reconciler, "collect_artifact", fake_collect_artifact)
    monkeypatch.setattr(
        reconciler, "download_artifact", lambda owner, repo, artifact_id: healthy_artifact
    )
    monkeypatch.setattr(reconciler, "_open_bodies", lambda args: [issue_559_open_body()])
    created_titles: list[str] = []

    def fake_create(owner: str, repo: str, plan: Any) -> int:
        created_titles.append(plan.title)
        return 999

    monkeypatch.setattr(reconciler, "create_repair_issue", fake_create)
    args = argparse_stub(
        runs_file=runs_path,
        comments_file=_write_json(tmp_path / "comments.json", []),
        open_issues_file=_write_json(tmp_path / "issues.json", [issue_559_open_body()]),
        main_sha=SOURCE_SHA,
    )
    exit_code = reconciler.run(args)
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert exit_code == reconciler.EXIT_OK
    assert artifact_calls == [REAL_RUN_ID]
    assert summary["run_id"] == REAL_RUN_ID
    assert summary["outcome"] == triage.OUTCOME_DELIVERED
    assert summary["blocked_code"] is None
    assert summary["repair_issue"]["created"] is None
    assert created_titles == []
    assert len(hermetic_post) == 1
    assert hermetic_post[0].startswith(
        f"<!-- aa-scenario2-triage sha={SOURCE_SHA} run={REAL_RUN_ID} -->"
    )
    assert triage.BLOCK_ARTIFACT_MISSING not in hermetic_post[0]
    assert f"Typed outcome: `{triage.OUTCOME_DELIVERED}`" in hermetic_post[0]


def test_cli_only_no_work_runs_dispatches_fresh_diagnostic_not_false_gap(
    reconciler: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hermetic_post: list[str],
) -> None:
    runs_path = _write_json(
        tmp_path / "runs.json",
        runs_payload(
            [
                run_payload(
                    _run(run_id=30, sha=NEW_SHA, event="issue_comment", conclusion="skipped")
                ),
                run_payload(
                    _run(run_id=31, sha=NEW_SHA, event="issue_comment", conclusion="cancelled")
                ),
                run_payload(
                    _run(run_id=32, sha=NEW_SHA, event="push", conclusion="startup_failure")
                ),
            ]
        ),
    )
    monkeypatch.setattr(reconciler, "collect_main_sha", lambda owner, repo: NEW_SHA)
    dispatched: list[str] = []

    def fake_dispatch(owner: str, repo: str, target_sha: str) -> None:
        dispatched.append(target_sha)

    monkeypatch.setattr(reconciler, "dispatch_diagnostic", fake_dispatch)
    monkeypatch.setattr(reconciler, "_open_bodies", lambda args: [issue_559_open_body()])

    def forbidden_repair(owner: str, repo: str, plan: Any) -> int:
        raise AssertionError("no-work runs must never mint a repair issue")

    monkeypatch.setattr(reconciler, "create_repair_issue", forbidden_repair)
    args = argparse_stub(
        runs_file=runs_path,
        comments_file=_write_json(tmp_path / "comments.json", []),
        open_issues_file=_write_json(tmp_path / "issues.json", [issue_559_open_body()]),
        main_sha=NEW_SHA,
    )
    exit_code = reconciler.run(args)
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert exit_code == reconciler.EXIT_OK
    assert summary["selection"]["action"] == "missing"
    assert summary["dispatch"]["should_dispatch"] is True
    assert summary["phase"] == "dispatched"
    assert dispatched == [NEW_SHA]
    assert len(hermetic_post) == 1
    assert f"sha={NEW_SHA}" in hermetic_post[0]
    assert triage.BLOCK_ARTIFACT_MISSING not in hermetic_post[0]


def test_cli_new_healthy_run_classifies_gap_fixed_without_reopening_issue(
    reconciler: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hermetic_post: list[str],
) -> None:
    healthy_artifact = write_healthy_artifact(tmp_path, REAL_RUN_ID_AFTER_FIX)
    healthy = real_push_run(run_id=REAL_RUN_ID_AFTER_FIX)
    runs_path = _write_json(
        tmp_path / "runs.json",
        runs_payload([run_payload(healthy), run_payload(source_skipped_run())]),
    )
    monkeypatch.setattr(reconciler, "collect_main_sha", lambda owner, repo: SOURCE_SHA)
    monkeypatch.setattr(
        reconciler, "collect_artifact", lambda owner, repo, run_id: (124_400_000_002, False)
    )
    monkeypatch.setattr(
        reconciler, "download_artifact", lambda owner, repo, artifact_id: healthy_artifact
    )
    monkeypatch.setattr(reconciler, "_open_bodies", lambda args: [issue_559_open_body()])
    created_titles: list[str] = []

    def fake_create(owner: str, repo: str, plan: Any) -> int:
        created_titles.append(plan.title)
        return 999

    monkeypatch.setattr(reconciler, "create_repair_issue", fake_create)
    args = argparse_stub(
        runs_file=runs_path,
        comments_file=_write_json(tmp_path / "comments.json", []),
        open_issues_file=_write_json(tmp_path / "issues.json", [issue_559_open_body()]),
        main_sha=SOURCE_SHA,
    )
    exit_code = reconciler.run(args)
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert exit_code == reconciler.EXIT_OK
    assert summary["run_id"] == REAL_RUN_ID_AFTER_FIX
    assert summary["outcome"] == triage.OUTCOME_DELIVERED
    assert summary["blocked_code"] is None
    assert summary["repair_issue"]["created"] is None
    assert created_titles == []
    assert len(hermetic_post) == 1
    assert hermetic_post[0].startswith(
        f"<!-- aa-scenario2-triage sha={SOURCE_SHA} run={REAL_RUN_ID_AFTER_FIX} -->"
    )
    assert f"Typed outcome: `{triage.OUTCOME_DELIVERED}`" in hermetic_post[0]
    assert triage.BLOCK_ARTIFACT_MISSING not in hermetic_post[0]


def test_cli_real_artifact_missing_run_never_duplicates_open_issue_559(
    reconciler: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hermetic_post: list[str],
) -> None:
    missing_run = _run(
        run_id=SOURCE_RUN_ID + 2,
        event="push",
        conclusion="failure",
        created="2026-12-08T10:30:00Z",
    )
    runs_path = _write_json(tmp_path / "runs.json", runs_payload([run_payload(missing_run)]))
    monkeypatch.setattr(reconciler, "collect_main_sha", lambda owner, repo: SOURCE_SHA)
    monkeypatch.setattr(reconciler, "collect_artifact", lambda owner, repo, run_id: (None, False))
    monkeypatch.setattr(reconciler, "_open_bodies", lambda args: [issue_559_open_body()])
    created_titles: list[str] = []

    def fake_create(owner: str, repo: str, plan: Any) -> int:
        created_titles.append(plan.title)
        return 999

    monkeypatch.setattr(reconciler, "create_repair_issue", fake_create)
    args = argparse_stub(
        runs_file=runs_path,
        comments_file=_write_json(tmp_path / "comments.json", []),
        open_issues_file=_write_json(tmp_path / "issues.json", [issue_559_open_body()]),
        main_sha=SOURCE_SHA,
    )
    exit_code = reconciler.run(args)
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert exit_code == reconciler.EXIT_OK
    assert summary["outcome"] == triage.OUTCOME_HARNESS_FAILURE
    assert summary["blocked_code"] == triage.BLOCK_ARTIFACT_MISSING
    assert summary["repair_issue"]["created"] is None
    assert "already has an open repair issue" in summary["repair_issue"]["reason"]
    assert created_titles == []
    assert len(hermetic_post) == 1
    assert f"run={SOURCE_RUN_ID + 2}" in hermetic_post[0]
