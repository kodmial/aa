"""Execute the real recovery controller with a fake GitHub API; no provider calls."""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/aa-self-proving-429-recovery.yml"
SHA = "a" * 40
OLD_SHA = "b" * 40

_HARNESS = r"""
const fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const {runs, jobs, artifacts} = input;
const writes = [];
const failures = [];
let reads = 0;
const core = {
  info() {}, notice() {}, warning() {},
  setFailed(message) { failures.push(message); }
};
const context = {repo: {owner: 'o', repo: 'r'}, payload: {workflow_run: input.event}};
const setTimeout = (fn, _) => fn();
const api = {
  listWorkflowRuns: async () => runs,
  listJobsForWorkflowRun: async ({run_id}) => jobs[run_id] || [],
  listWorkflowRunArtifacts: async ({run_id}) => artifacts[run_id] || [],
  getWorkflowRun: async ({run_id}) => ({data: runs.find(r => r.id === run_id)}),
  reRunWorkflowFailedJobs: async ({run_id}) => {
    writes.push(['rerun', run_id]);
    if (input.ambiguous) {
      const changed = runs.find(r => r.id === run_id);
      changed.run_attempt += 1;
      changed.status = 'in_progress';
      throw Object.assign(new Error('ambiguous 500'), {status: 500});
    }
  },
  createWorkflowDispatch: async ({workflow_id, inputs}) =>
    writes.push(['dispatch', workflow_id, inputs.required_sha])
};
const github = {
  paginate: async (fn, args) => fn(args),
  rest: {
    actions: api,
    repos: {getBranch: async () => ({data: {commit: {sha:
      input.move_main && ++reads > 1 ? input.old_sha : input.sha
    }}})},
    issues: {listComments: async () => [], createComment: async () => {}}
  }
};
(async () => {
  async function recover() {
__RECOVERY__
  }
  await recover();
  process.stdout.write(JSON.stringify({writes, failures}));
})().catch(e => { console.error(e); process.exitCode = 1; });
"""


def _run(
    run_id: int,
    *,
    attempt: int = 1,
    status: str = "completed",
    conclusion: str | None = "failure",
    sha: str = SHA,
) -> dict[str, Any]:
    return {
        "id": run_id,
        "run_attempt": attempt,
        "head_sha": sha,
        "status": status,
        "conclusion": conclusion,
    }


def _artifacts(*names: str) -> list[dict[str, Any]]:
    return [{"name": name, "expired": False} for name in names]


def _full_markers(attempt: int = 1) -> list[dict[str, Any]]:
    return _artifacts(
        f"aa-self-proving-restart-{attempt}",
        "aa-preflight-evidence",
        "aa-self-proving-checkpoints",
    )


def _exercise(
    runs: list[dict[str, Any]],
    full_ids: list[int],
    artifacts: dict[int, list[dict[str, Any]]],
    **options: Any,
) -> list[list[Any]]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to execute the actual recovery controller")
    workflow = WORKFLOW.read_text(encoding="utf-8")
    script = textwrap.dedent(workflow.split("script: |", 1)[1]).strip()
    payload = {
        "sha": SHA,
        "old_sha": OLD_SHA,
        "runs": runs,
        "jobs": {
            r["id"]: [
                {
                    "name": "qualify",
                    "conclusion": "success" if r["id"] in full_ids else "skipped",
                }
            ]
            for r in runs
        },
        "artifacts": artifacts,
        **options,
    }
    proc = subprocess.run(
        [node, "-e", _HARNESS.replace("__RECOVERY__", script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert not result["failures"]
    writes: list[list[Any]] = result["writes"]
    return writes


def test_periodic_wake_recovers_full_after_missed_event_not_newer_focus() -> None:
    writes = _exercise(
        [_run(100), _run(101)],
        [100],
        {100: _full_markers(), 101: _artifacts("aa-self-proving-restart-1")},
    )
    assert writes == [["rerun", 100]]


def test_stale_event_cannot_downgrade_or_duplicate_new_main_full() -> None:
    writes = _exercise(
        [_run(100)],
        [100],
        {100: _full_markers()},
        event=_run(99, sha=OLD_SHA),
    )
    assert writes == [["rerun", 100]]
    writes = _exercise([], [], {}, event=_run(99, sha=OLD_SHA))
    assert writes == [["dispatch", "aa-mandatory-qualification-lifecycle.yml", SHA]]


def test_active_run_blocks_recovery_and_wrong_sha_or_moved_main() -> None:
    writes = _exercise(
        [_run(100), _run(101, status="in_progress", conclusion=None)],
        [100],
        {100: _full_markers()},
    )
    assert writes == []
    assert _exercise([_run(100)], [100], {100: _full_markers()}, move_main=True) == []
    assert _exercise([_run(100, sha=OLD_SHA)], [100], {100: _full_markers()}) == []


def test_no_older_retry_after_newer_full_success_or_cap() -> None:
    writes = _exercise(
        [_run(100), _run(101, conclusion="success")],
        [100, 101],
        {100: _full_markers()},
    )
    assert writes == []
    assert _exercise([_run(100, attempt=3)], [100], {100: _full_markers(3)}) == []


def test_missing_checkpoint_wrong_attempt_and_product_failure_do_not_restart() -> None:
    writes = _exercise(
        [_run(100)],
        [100],
        {100: _artifacts("aa-self-proving-restart-1", "aa-preflight-evidence")},
    )
    assert writes == []
    assert _exercise([_run(100, attempt=2)], [100], {100: _full_markers(1)}) == []
    writes = _exercise(
        [_run(100)], [100], {100: _artifacts("aa-self-proving-evidence-1")}
    )
    assert writes == []


def test_ambiguous_api_success_never_retries_the_same_attempt_twice() -> None:
    writes = _exercise([_run(100)], [100], {100: _full_markers()}, ambiguous=True)
    assert writes == [["rerun", 100]]


def test_focus_is_event_only_and_never_replaces_a_full_generation() -> None:
    markers = {101: _artifacts("aa-self-proving-restart-1")}
    assert _exercise([_run(101)], [], markers) == []
    assert _exercise([_run(101)], [], markers, event=_run(101)) == [["rerun", 101]]
