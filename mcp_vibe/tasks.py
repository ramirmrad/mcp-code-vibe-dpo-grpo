from dataclasses import dataclass
from textwrap import dedent


@dataclass
class MCPTask:
    name: str
    prompt: str
    starter_code: str
    test_code: str


FILE_SYSTEM_STARTER = dedent(
    '''
    """Minimal skeleton to get you started. Flesh out the public methods and add helper utilities."""
    from __future__ import annotations
    from pathlib import Path
    from typing import Dict, List


    class FileSystemMCPServer:
        """Read-only MCP server over a provided virtual file system."""

        def __init__(self, files: Dict[str, str]):
            self._store = files

        def list_files(self, extension: str | None = None) -> List[str]:
            raise NotImplementedError

        def read_file(self, path: str) -> str:
            raise NotImplementedError
    '''
)

FILE_SYSTEM_TESTS = dedent(
    """
    from pathlib import PurePosixPath


    def run_tests(candidate_module):
        server_cls = getattr(candidate_module, "FileSystemMCPServer", None)
        assert server_cls, "FileSystemMCPServer missing"

        fs = server_cls(
            {
                "README.md": "hello world",
                "notes/todo.txt": "- call mom",
                "data/report.csv": "col1,col2\\n1,2",
            }
        )
        listing_all = fs.list_files()
        assert "README.md" in listing_all and "data/report.csv" in listing_all

        txt_files = fs.list_files(extension=".txt")
        assert txt_files == ["notes/todo.txt"], f"Unexpected txt listing: {txt_files}"

        readme = fs.read_file("README.md")
        assert "hello" in readme

        try:
            fs.read_file("missing.txt")
            raise AssertionError("Missing file should raise FileNotFoundError")
        except FileNotFoundError:
            pass

        return {"passed": True, "message": "FileSystem tests passed"}
    """
)

PORTFOLIO_STARTER = dedent(
    """
    from __future__ import annotations
    from dataclasses import dataclass, field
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
            raise NotImplementedError

        def remove_asset(self, symbol: str) -> None:
            raise NotImplementedError

        def net_exposure(self) -> float:
            raise NotImplementedError

        def summary(self) -> str:
            raise NotImplementedError
    """
)

PORTFOLIO_TESTS = dedent(
    """
    def run_tests(candidate_module):
        server_cls = getattr(candidate_module, "PortfolioMCPServer", None)
        assert server_cls, "PortfolioMCPServer missing"

        srv = server_cls()
        srv.add_asset("AAPL", 10, 190)
        srv.add_asset("MSFT", 5, 330)
        srv.add_asset("AAPL", 2, 195)
        exposure = srv.net_exposure()
        assert abs(exposure - (12 * 195 + 5 * 330)) < 1e-5

        summary = srv.summary()
        assert "AAPL" in summary and "MSFT" in summary

        srv.remove_asset("MSFT")
        assert "MSFT" not in srv.summary()

        return {"passed": True, "message": "Portfolio tests passed"}
    """
)

TASK_LIBRARY = {
    "filesystem": MCPTask(
        name="filesystem",
        prompt="""
        Implement a production-ready MCP server that exposes read-only file inspection methods.
        Favor composable helper methods, type hints, and precise exceptions.
        """,
        starter_code=FILE_SYSTEM_STARTER,
        test_code=FILE_SYSTEM_TESTS,
    ),
    "portfolio": MCPTask(
        name="portfolio",
        prompt="""
        Build an in-memory portfolio MCP server with CRUD operations, exposure analytics, and
        natural-language summaries for UI surfaces. The implementation should be thread-safe
        and heavily documented so downstream agents can extend it.
        """,
        starter_code=PORTFOLIO_STARTER,
        test_code=PORTFOLIO_TESTS,
    ),
}

