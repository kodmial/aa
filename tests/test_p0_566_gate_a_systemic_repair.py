"""P0 kodmial/aa#566: Gate A must expose the real root behind pytest.

Convergence scope: ``fingerprint:A:shell-step-failed:a-shell-pytest``.

Recent exact-main qualification failures in this series had two distinct,
non-semantic causes hidden behind the aggregate ``a-shell-pytest`` check:

- A declared runtime package (``langmem==0.0.30``) imports ``orjson`` from
  ``langmem.utils`` at import time without declaring it, so a clean
  verification environment failed while collecting the LangGraph/memory
  tests.
- A tree carried ruff check/format drift; the canonical static contract is
  also asserted inside pytest, so the aggregate test step failed first and
  the dedicated static checks were not the reported root.

The architecture invariant is that Gate A names the precise static or
dependency root before the aggregate unit suite, while the unit suite keeps
its canonical static contract. This is generic failure-class coverage: no
qualification prompt, keyword table, or semantic predicate is involved.
Product Contract #110, Gate semantics, grounding, relevance, safety, and the
Gate E SLO are unchanged.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.run_self_proving_qualification as runner  # noqa: E402
from aa.qualification.gate_a_shell import (  # noqa: E402
    CANONICAL_SHELL_CHECKS,
    SHELL_CHECK_IDS,
    GateAShellResult,
)
from aa.qualification.gate_evidence import SubcheckResult  # noqa: E402
from aa.qualification.self_proving import (  # noqa: E402
    GateEvidence,
    failure_report_for_gate,
    repair_fingerprint,
)

SHA = "a" * 40
PRODUCT = "b" * 64
RUNTIME = "c" * 64
RUN_ID = "run-566"
PYTEST_ROOT = "a-shell-pytest"
STATIC_ROOTS = ("a-shell-ruff-check", "a-shell-ruff-format")


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _passing_evidence() -> GateEvidence:
    return GateEvidence(
        gate="A",
        status="PASS",
        sha=SHA,
        product_fingerprint=PRODUCT,
        runtime_fingerprint=RUNTIME,
        run_id=RUN_ID,
        live_trusted=True,
    )


def _results(*failed: str) -> dict[str, GateAShellResult]:
    results = {check_id: GateAShellResult(check_id, "PASS", 0, 1) for check_id in SHELL_CHECK_IDS}
    for check_id in failed:
        results[check_id] = GateAShellResult(check_id, "FAIL", 1, 5, "exit-code-1")
    return results


def _verdict(failed: tuple[str, ...]) -> tuple[GateEvidence, list[SubcheckResult]]:
    shell_results = _results(*failed)
    subchecks = runner._gate_a_subchecks(
        _passing_evidence(),
        "fail",
        "workflow-gate-a-shell-fail",
        shell_results,
    )
    return runner._combine_ab_verdict(_passing_evidence(), subchecks), subchecks


def test_import_time_dependency_closure_is_declared_and_usable() -> None:
    project = _read("pyproject.toml").split("[project.optional-dependencies]", 1)[0]
    assert '"orjson==3.13.0"' in project
    # The prepared runtime image and its static pin verifier must mirror the
    # project dependency so a fresh runtime cannot hit the same import gap.
    assert '"orjson==3.13.0"' in _read("docker/Dockerfile.aa-runtime")
    assert '"orjson==3.13.0"' in _read("scripts/verify_runtime_image.py")

    # The currently promoted image predates this pin and a rebuilt image is
    # promoted by a separate reviewed PR. Gate A/B and the live lane must
    # therefore bootstrap the declared import-time dependency themselves
    # instead of inheriting the stale image's missing module.
    workflow = _read(".github/workflows/aa-self-proving-qualification.yml")
    assert workflow.count('pip install --no-deps "orjson==3.13.0"') == 2
    assert workflow.count('python -c "import orjson, langmem"') == 2
    # The runtime cold-miss gate covers the same closure, so the bot job
    # cannot skip the full install and fail on langmem's undeclared import.
    runtime_workflow = _read(".github/workflows/aa-runtime.yml")
    assert '("langmem", "langmem")' in runtime_workflow
    assert '("orjson", "orjson")' in runtime_workflow

    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", "import aa.conversation.memory; print('ok')"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def test_static_shell_checks_precede_aggregate_pytest() -> None:
    ids = [check.check_id for check in CANONICAL_SHELL_CHECKS]
    pytest_index = ids.index(PYTEST_ROOT)
    for static_root in STATIC_ROOTS:
        assert ids.index(static_root) < pytest_index, (
            "static checks must be attributed before the aggregate unit suite"
        )
    # The canonical entrypoint executes this same inventory, so its explicit
    # contract must follow the same order.
    verify = _read("scripts/verify.sh")
    assert verify.index('"python3 -m ruff check .",') < verify.index('"python3 -m pytest -q",')
    assert verify.index('"python3 -m ruff format --check .",') < verify.index(
        '"python3 -m pytest -q",'
    )


def test_combined_static_and_pytest_failures_name_the_static_root() -> None:
    verdict, subchecks = _verdict((PYTEST_ROOT, "a-shell-ruff-check"))
    failed_ids = [item.check_id for item in subchecks if item.status == "FAIL"]
    assert PYTEST_ROOT in failed_ids
    assert "a-shell-ruff-check" in failed_ids
    assert verdict.component == "a-shell-ruff-check"

    static_report = failure_report_for_gate(verdict)
    pytest_only, _ = _verdict((PYTEST_ROOT,))
    pytest_report = failure_report_for_gate(pytest_only)
    assert pytest_only.component == PYTEST_ROOT
    assert repair_fingerprint(static_report) != repair_fingerprint(pytest_report)


def test_static_contract_remains_an_executable_pytest_invariant() -> None:
    source = _read("tests/test_p0_403_gate_a_canonical_static_contract.py")
    assert '_ruff("check", ".")' in source
    assert '_ruff("format", "--check", ".")' in source
