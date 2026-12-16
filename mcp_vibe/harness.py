import contextlib
import io
import json
import re
import types
from textwrap import dedent
from typing import Any, Dict, List, Optional


from mcp_vibe.tasks import MCPTask


CODE_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)
FIRST_CODE_RE = re.compile(r"^(\s*)(class\s+|def\s+|from\s+|import\s+|@dataclass|@.*?)", re.MULTILINE)


def _strip_leading_prose(text: str) -> str:
    match = FIRST_CODE_RE.search(text)
    if not match:
        return text
    return text[match.start():]


def _clean_json_string(s: str) -> str:
    """
    Safely unescape JSON-encoded Python source code.
    Handles cases where code is stored with escaped newlines, tabs, quotes, etc.
    """
    try:
        if "\\n" in s or "\\t" in s or '\\"' in s:
            s = json.loads(f'"{s}"')
    except Exception:
        pass
    return s


def _normalize_code_snippet(code: str) -> str:
    code = code.lstrip("\ufeff").replace("\r\n", "\n")
    code = _clean_json_string(code)
    match = CODE_FENCE_RE.findall(code)
    if match:
        code = match[-1]
    match2 = re.search(r"(^|\n)\s*(class |def |from |import |@)", code)
    if match2:
        code = code[match2.start():]
    return code


def _execute_candidate(code: str) -> types.ModuleType:
    normalized = _normalize_code_snippet(code)
    if not normalized.strip():
        raise ValueError("Empty code snippet after normalization")
    normalized = dedent(normalized).lstrip()
    module = types.ModuleType("candidate")
    exec_globals = module.__dict__
    try:
        exec(normalized, exec_globals)
    except IndentationError:
        fallback = "\n".join(line.lstrip() for line in normalized.splitlines())
        exec(fallback, exec_globals)
    return module


def _estimate_cyclomatic_complexity(code: str) -> int:
    keywords = ["if", "elif", "for", "while", "case", "except", "and", "or", "try"]
    tokens = re.findall(r"\b([A-Za-z_]+)\b", code)
    base = 1
    return base + sum(1 for token in tokens if token in keywords)


def _max_nesting_depth(lines: List[str]) -> int:
    max_depth = 0
    stack = [0]
    for line in lines:
        stripped = line.rstrip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        depth = indent // 4
        max_depth = max(max_depth, depth)
    return max_depth


def _snake_case_violations(code: str) -> int:
    func_names = re.findall(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)
    return sum(1 for name in func_names if not re.fullmatch(r"[a-z_][a-z0-9_]*", name))


def _long_lines(lines: List[str], limit: int = 100) -> int:
    return sum(1 for line in lines if len(line) > limit)


def style_metrics(code: str) -> Dict[str, Any]:
    lines = [ln for ln in code.splitlines() if ln.strip()]
    comment_lines = [ln for ln in lines if ln.strip().startswith("#")]
    docstring_count = code.count('"""') // 2
    avg_line_length = sum(len(ln) for ln in lines) / max(len(lines), 1)
    snake_case_issues = _snake_case_violations(code)
    complexity = _estimate_cyclomatic_complexity(code)
    nesting = _max_nesting_depth(lines)
    long_lines = _long_lines(lines)
    return {
        "total_lines": len(lines),
        "comment_ratio": len(comment_lines) / max(len(lines), 1),
        "docstrings": docstring_count,
        "avg_line_length": avg_line_length,
        "cyclomatic_complexity": complexity,
        "max_nesting_depth": nesting,
        "lint_long_lines": long_lines,
        "lint_snake_case_violations": snake_case_issues,
        "lint_docstring_density": docstring_count / max(len(re.findall(r"def\s+", code)), 1),
    }


def get_style_metadata(code: str, enabled: bool = False) -> Dict[str, Any]:
    flag = enabled
    if flag:
        return style_metrics(code)
    return {"style_metrics": "disabled"}


def summarize_test_outcome(result: Dict[str, Any]) -> str:
    status = "PASS" if result.get("passed") else "FAIL"
    message = (result.get("message") or "").strip()
    stdout = (result.get("stdout") or "").strip()
    if stdout and not result.get("passed"):
        message = f"{message} | stdout: {stdout}".strip()
    return f"{status}: {message or 'No additional details.'}"


def run_task_tests(task: MCPTask, code: str) -> Dict[str, Any]:
    buffer = io.StringIO()
    try:
        module = _execute_candidate(code)
    except Exception as err:
        return {"stdout": "", "passed": False, "status": "FAIL", "message": f"Compile error: {err}"}
    local_env: Dict[str, Any] = {}
    try:
        exec(dedent(task.test_code), local_env)
    except Exception as err:
        return {"stdout": "", "passed": False, "status": "FAIL", "message": f"Test harness error: {err}"}
    test_fn = local_env["run_tests"]
    try:
        with contextlib.redirect_stdout(buffer):
            result = test_fn(module)
        if isinstance(result, dict):
            result.setdefault("passed", True)
            message = result.get("message", "")
        else:
            message = str(result)
            result = {"passed": True}
        status = "PASS" if result.get("passed") else "FAIL"
        return {
            "stdout": buffer.getvalue(),
            "passed": bool(result.get("passed")),
            "status": status,
            "message": message,
        }
    except AssertionError as err:
        return {"stdout": buffer.getvalue(), "passed": False, "status": "FAIL", "message": f"AssertionError: {err}"}
    except Exception as err:
        return {"stdout": buffer.getvalue(), "passed": False, "status": "FAIL", "message": f"Exception: {err}"}

