from __future__ import annotations

from typing import Dict, List

SeedExample = Dict[str, str]


def default_human_seed_examples() -> List[SeedExample]:
    """Returns hand-labeled seed comparisons without executing any code."""

    filesystem_variants = [
        {
            "task": "filesystem",
            "baseline_code": "Human summary: simple MCP server that lists files with case-insensitive filtering and raises FileNotFoundError.",
            "candidate_code": "Human summary: same as baseline but also normalizes POSIX paths before lookups.",
            "baseline_tests": {"passed": True, "status": "PASS", "message": "Baseline verified manually: correct behavior and safety."},
            "candidate_tests": {"passed": True, "status": "PASS", "message": "Candidate also correct and adds path normalization."},
            "preferred": "candidate",
            "human_note": "Candidate handles mixed separators while baseline assumes caller format.",
        },
        {
            "task": "filesystem",
            "baseline_code": "Human summary: well-documented server with explicit exceptions.",
            "candidate_code": "Human summary: lacks docstrings and returns empty strings instead of raising errors.",
            "baseline_tests": {"passed": True, "status": "PASS", "message": "Baseline meets rubric across correctness/safety."},
            "candidate_tests": {"passed": False, "status": "FAIL", "message": "Candidate hides FileNotFoundError and omits documentation."},
            "preferred": "baseline",
            "human_note": "Candidate is unsafe despite similar functionality.",
        },
        {
            "task": "filesystem",
            "baseline_code": "Human summary: skeleton with NotImplemented stubs (fails).",
            "candidate_code": "Human summary: fully implemented helper that filters by suffix and raises precise errors.",
            "baseline_tests": {"passed": False, "status": "FAIL", "message": "Baseline intentionally left blank."},
            "candidate_tests": {"passed": True, "status": "PASS", "message": "Candidate reviewed for correctness and readability."},
            "preferred": "candidate",
            "human_note": "Candidate is the first functional version.",
        },
        {
            "task": "filesystem",
            "baseline_code": "Human summary: enforces dotted extensions and documents behavior clearly.",
            "candidate_code": "Human summary: allows raw suffixes and silently returns empty strings on missing files.",
            "baseline_tests": {"passed": True, "status": "PASS", "message": "Baseline inspected: correct and safe."},
            "candidate_tests": {"passed": False, "status": "FAIL", "message": "Candidate fails safety rubric by swallowing errors."},
            "preferred": "baseline",
            "human_note": "Candidate regresses on safety, so baseline wins.",
        },
    ]

    portfolio_variants = [
        {
            "task": "portfolio",
            "baseline_code": "Human summary: thread-safe CRUD server with deterministic summaries.",
            "candidate_code": "Human summary: same features plus average fill prices and richer summaries.",
            "baseline_tests": {"passed": True, "status": "PASS", "message": "Baseline validated manually."},
            "candidate_tests": {"passed": True, "status": "PASS", "message": "Candidate improves clarity without regressing."},
            "preferred": "candidate",
            "human_note": "Candidate is chosen for readability.",
        },
        {
            "task": "portfolio",
            "baseline_code": "Human summary: documented server that validates removals and exposure.",
            "candidate_code": "Human summary: stateful helper that never removes assets and returns TODO summaries.",
            "baseline_tests": {"passed": True, "status": "PASS", "message": "Baseline meets rubric."},
            "candidate_tests": {"passed": False, "status": "FAIL", "message": "Candidate omits removals and net exposure."},
            "preferred": "baseline",
            "human_note": "Candidate fails correctness and safety.",
        },
        {
            "task": "portfolio",
            "baseline_code": "Human summary: placeholder that throws RuntimeError (fail).",
            "candidate_code": "Human summary: complete server with additive updates and reporting.",
            "baseline_tests": {"passed": False, "status": "FAIL", "message": "Baseline intentionally broken."},
            "candidate_tests": {"passed": True, "status": "PASS", "message": "Candidate reviewed for rubric compliance."},
            "preferred": "candidate",
            "human_note": "Candidate is the only functional implementation.",
        },
        {
            "task": "portfolio",
            "baseline_code": "Human summary: solid implementation that raises errors on missing assets.",
            "candidate_code": "Human summary: clears the entire book whenever an asset is removed.",
            "baseline_tests": {"passed": True, "status": "PASS", "message": "Baseline satisfies rubric."},
            "candidate_tests": {"passed": False, "status": "FAIL", "message": "Candidate violates safety by clearing state."},
            "preferred": "baseline",
            "human_note": "Candidate is too destructive, so baseline stays preferred.",
        },
    ]

    return filesystem_variants + portfolio_variants
