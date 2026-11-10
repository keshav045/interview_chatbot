"""
Safe execution sandbox for model-generated code adhering to Phase 6 specification.
Tests generated solutions against plain-assert unit test suites inside an isolated Docker container.
"""

import subprocess
import tempfile
import pathlib
import sys
import logging

logger = logging.getLogger("code_executor")

def is_docker_available() -> bool:
    """Check if Docker CLI and daemon are responsive."""
    try:
        res = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
        return res.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False

def run_tests_docker(generated_code: str, test_code: str) -> bool:
    """
    Executes code strictly inside a hardened Docker container:
    - No network access (--network none)
    - Memory capped at 256MB (--memory 256m)
    - CPU capped at 0.5 cores (--cpus 0.5)
    - Max PIDs 64 (--pids-limit 64)
    - Read-only root filesystem (--read-only)
    - Execution timeout of 10s via container timeout
    """
    with tempfile.TemporaryDirectory() as d:
        # Normalize paths for Windows/Docker mounting
        host_dir = pathlib.Path(d).resolve()
        solution_path = host_dir / "solution.py"
        test_path = host_dir / "test_solution.py"

        solution_path.write_text(generated_code, encoding="utf-8")
        test_path.write_text(test_code, encoding="utf-8")

        # Docker run flags matching the exact PDF specification
        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "256m",
            "--cpus", "0.5",
            "--pids-limit", "64",
            "--read-only",
            "--tmpfs", "/tmp",
            "-v", f"{host_dir}:/work:ro",
            "-w", "/work",
            "python:3.11-slim",
            "timeout", "10",
            "python", "test_solution.py"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        except Exception as e:
            logger.warning(f"Docker execution failed: {e}")
            return False

def run_tests_fallback(generated_code: str, test_code: str) -> bool:
    """
    Local fallback sandbox when Docker is inactive.
    Runs in an isolated temporary directory with a strict subprocess timeout.
    """
    with tempfile.TemporaryDirectory() as d:
        host_dir = pathlib.Path(d).resolve()
        solution_path = host_dir / "solution.py"
        test_path = host_dir / "test_solution.py"

        # Prepend import of solution into test code if not present
        full_test_script = (
            "import sys\n"
            "sys.path.insert(0, '.')\n"
            f"{generated_code}\n\n"
            f"{test_code}\n"
        )
        test_path.write_text(full_test_script, encoding="utf-8")

        try:
            result = subprocess.run(
                [sys.executable, str(test_path)],
                capture_output=True,
                cwd=str(host_dir),
                timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, Exception):
            return False

def run_tests(generated_code: str, test_code: str, force_docker: bool = False) -> bool:
    """
    Entrypoint for code execution testing.
    Prioritizes Docker sandbox. Falls back gracefully only if Docker is absent.
    """
    if not generated_code.strip() or not test_code.strip():
        return False

    if is_docker_available():
        return run_tests_docker(generated_code, test_code)
    else:
        if force_docker:
            raise RuntimeError("Docker is not available but force_docker=True was requested.")
        return run_tests_fallback(generated_code, test_code)

if __name__ == "__main__":
    # Self-test
    sample_code = "def add(a, b):\n    return a + b\n"
    sample_tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"
    print("Self-test code executor:")
    passed = run_tests(sample_code, sample_tests)
    print("Test passed:", passed)

