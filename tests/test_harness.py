"""CPU-only checks of the shared task harness (no models needed): pytest -q"""

import sys

import pytest

from mcp_vibe.harness import run_task_tests
from mcp_vibe.seed_library import default_human_seed_examples
from mcp_vibe.tasks import TASK_LIBRARY

FILESYSTEM_OK = '''
from __future__ import annotations
from typing import Dict, List

class FileSystemMCPServer:
    def __init__(self, files: Dict[str, str]):
        self._store = dict(files)

    def list_files(self, extension: str | None = None) -> List[str]:
        return sorted(p for p in self._store if extension is None or p.endswith(extension))

    def read_file(self, path: str) -> str:
        if path not in self._store:
            raise FileNotFoundError(path)
        return self._store[path]
'''

PORTFOLIO_OK = '''
from dataclasses import dataclass
from typing import Dict

@dataclass
class Asset:
    symbol: str
    units: float
    price: float

class PortfolioMCPServer:
    def __init__(self) -> None:
        self._assets: Dict[str, Asset] = {}

    def add_asset(self, symbol: str, units: float, price: float) -> None:
        a = self._assets.get(symbol)
        if a:
            a.units += units
            a.price = price
        else:
            self._assets[symbol] = Asset(symbol, units, price)

    def remove_asset(self, symbol: str) -> None:
        del self._assets[symbol]

    def net_exposure(self) -> float:
        return sum(a.units * a.price for a in self._assets.values())

    def summary(self) -> str:
        return ", ".join(f"{a.symbol}: {a.units}" for a in self._assets.values())
'''


def test_filesystem_reference_solution_passes():
    assert run_task_tests(TASK_LIBRARY["filesystem"], FILESYSTEM_OK)["passed"]


def test_portfolio_reference_solution_passes():
    assert run_task_tests(TASK_LIBRARY["portfolio"], PORTFOLIO_OK)["passed"]


def test_starter_code_fails():
    for task in TASK_LIBRARY.values():
        assert not run_task_tests(task, task.starter_code)["passed"]


def test_fenced_code_is_extracted():
    fenced = "Here is my answer:\n```python\n" + FILESYSTEM_OK + "\n```\nDone."
    assert run_task_tests(TASK_LIBRARY["filesystem"], fenced)["passed"]


def test_seed_library_shape():
    seeds = default_human_seed_examples()
    assert len(seeds) == 8
    assert {s["preferred"] for s in seeds} == {"baseline", "candidate"}


@pytest.mark.xfail(
    sys.version_info < (3, 14),
    strict=True,
    reason="Known issue: candidates are exec'd in a module not registered in sys.modules, so "
    "@dataclass + `from __future__ import annotations` (as in the portfolio starter) raises on "
    "Python <= 3.13. This affected the recorded runs (Colab, Python 3.12).",
)
def test_portfolio_with_future_annotations():
    code = "from __future__ import annotations\n" + PORTFOLIO_OK
    assert run_task_tests(TASK_LIBRARY["portfolio"], code)["passed"]
