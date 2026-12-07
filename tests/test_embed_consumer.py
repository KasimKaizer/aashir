"""Install the local wheel and run a consumer outside the checkout."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

_REPO: Final = Path(__file__).resolve().parents[1]
_CONSUMER: Final = _REPO / "tests" / "embed_consumer.py"


def test_consumer_imports_only_public_aashir_facades() -> None:
    # Given: the embedding client copied by the install test.
    tree = ast.parse(_CONSUMER.read_text(encoding="utf-8"))
    modules: set[str] = set()

    # When: its import statements are collected.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and (node.module == "aashir" or node.module.startswith("aashir."))
        ):
            modules.add(node.module)

    # Then: the client depends only on the supported package facades.
    assert modules == {"aashir.agent", "aashir.tools"}


def test_installed_consumer_closes_runs_outside_the_checkout(tmp_path: Path) -> None:
    # Given: a wheel built from this checkout and installed into a fresh environment.
    wheel_dir = tmp_path / "wheels"
    environment = tmp_path / "venv"
    work = tmp_path / "consumer"
    work.mkdir()
    script = work / "advise.py"
    script.write_text(_CONSUMER.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(wheel_dir)],
        cwd=_REPO,
        check=True,
        timeout=120,
    )
    subprocess.run(
        ["uv", "venv", str(environment), "--python", sys.executable],
        check=True,
        timeout=60,
    )
    wheel = next(wheel_dir.glob("*.whl"))
    executable = (
        Path("Scripts", "python.exe")
        if sys.platform == "win32"
        else Path("bin", "python")
    )
    python = environment / executable
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), str(wheel)],
        check=True,
        timeout=120,
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("OPENAI_API_KEY", None)

    # When: the consumer runs from a directory that is not this checkout.
    completed = subprocess.run(
        [str(python), str(script)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    # Then: early exit, cleanup failure, and a second request behave as recorded.
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "advise:" in completed.stdout
    assert (
        "source: handbook-advising; fact: Advisors meet on Tuesdays."
        in completed.stdout
    )
    assert "outcome: completed" in completed.stdout
    assert "break: closed before the queued tool" in completed.stdout
    assert "raise: handler exception kept" in completed.stdout
    assert "cleanup: indeterminate, caller exception kept" in completed.stdout
    assert "close: repeated close stayed completed" in completed.stdout
    assert "consumer failed" not in completed.stderr
