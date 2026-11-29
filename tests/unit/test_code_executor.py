"""Unit tests for the guarded optional code execution sandbox."""

import pytest

from app.config import Settings
from app.services.code_executor import run_tests


def test_code_executor_disabled_by_default() -> None:
    """Code executor refuses execution unless ENABLE_CODE_EXECUTOR=true."""
    cfg = Settings(_env_file=None, enable_code_executor=False)
    with pytest.raises(RuntimeError, match="disabled"):
        run_tests("def f(): return 1", "assert f() == 1", settings=cfg)


def test_code_executor_dev_fallback_passes_and_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """In ENV=dev with Docker absent, local sandbox executes passing and failing asserts."""
    monkeypatch.setattr("app.services.code_executor.is_docker_available", lambda: False)
    cfg = Settings(_env_file=None, env="dev", enable_code_executor=True)

    assert run_tests("def mul(a, b):\n    return a * b\n", "assert mul(3, 4) == 12\n", settings=cfg)
    assert not run_tests(
        "def mul(a, b):\n    return a + b\n", "assert mul(3, 4) == 12\n", settings=cfg
    )


def test_code_executor_refuses_host_fallback_in_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    """In ENV=prod without Docker, host fallback is strictly forbidden."""
    monkeypatch.setattr("app.services.code_executor.is_docker_available", lambda: False)
    cfg = Settings(
        _env_file=None,
        env="prod",
        jwt_secret="x" * 32,
        cors_origins="https://interviewx.app",
        enable_code_executor=True,
    )
    with pytest.raises(RuntimeError, match="Docker is required"):
        run_tests("def f(): return 1", "assert f() == 1", settings=cfg)
