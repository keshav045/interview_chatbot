"""Safe execution sandbox for optional coding round verification.

Docker-only in production; local subprocess fallback allowed only when ENV=dev.
Disabled by default unless ENABLE_CODE_EXECUTOR=true.
"""

import logging
import pathlib
import subprocess
import sys
import tempfile

from app.config import Settings, get_settings

logger = logging.getLogger("app.code_executor")


def is_docker_available() -> bool:
    """Return True if Docker CLI and daemon are responsive."""
    try:
        res = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
        return res.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def run_tests_docker(generated_code: str, test_code: str) -> bool:
    """Execute code inside a hardened Docker container with strict resource caps."""
    with tempfile.TemporaryDirectory() as tmpdir:
        host_dir = pathlib.Path(tmpdir).resolve()
        (host_dir / "solution.py").write_text(generated_code, encoding="utf-8")
        (host_dir / "test_solution.py").write_text(test_code, encoding="utf-8")

        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "256m",
            "--cpus",
            "0.5",
            "--pids-limit",
            "64",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",  # nosec B108 - isolated container tmpfs mount
            "-v",
            f"{host_dir}:/work:ro",
            "-w",
            "/work",
            "python:3.11-slim",
            "timeout",
            "10",
            "python",
            "test_solution.py",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Docker code execution failed: %s", exc)
            return False


def run_tests_fallback(generated_code: str, test_code: str) -> bool:
    """Run tests in a temporary directory subprocess (ENV=dev only)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        host_dir = pathlib.Path(tmpdir).resolve()
        test_path = host_dir / "test_solution.py"
        full_script = (
            "import sys\n"
            "sys.path.insert(0, '.')\n"
            f"{generated_code}\n\n"
            f"{test_code}\n"
        )
        test_path.write_text(full_script, encoding="utf-8")

        try:
            result = subprocess.run(
                [sys.executable, str(test_path)],
                capture_output=True,
                cwd=str(host_dir),
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False


def run_tests(
    generated_code: str,
    test_code: str,
    *,
    settings: Settings | None = None,
    force_docker: bool = False,
) -> bool:
    """Run unit assertions when code execution is enabled and permitted."""
    cfg = settings or get_settings()
    if not cfg.enable_code_executor:
        raise RuntimeError("Code executor is disabled (ENABLE_CODE_EXECUTOR=false)")
    if not generated_code.strip() or not test_code.strip():
        return False

    if is_docker_available():
        return run_tests_docker(generated_code, test_code)
    if force_docker or cfg.is_prod:
        raise RuntimeError("Docker is required when running code execution in prod")
    return run_tests_fallback(generated_code, test_code)
