"""Versioned prompt template loader for InterviewX."""

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent


@lru_cache
def load_prompt(name: str) -> tuple[str, str, str]:
    """Load prompt file (name without .md) and return (version, system_text, user_template)."""
    path = PROMPTS_DIR / f"{name}.md"
    raw = path.read_text(encoding="utf-8")

    version = f"{name}-v1"
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            header, body = parts[1], parts[2].strip()
            for line in header.splitlines():
                if line.strip().startswith("version:"):
                    version = line.split(":", 1)[1].strip()

    if "USER:" in body:
        sys_part, user_part = body.split("USER:", 1)
    else:
        sys_part, user_part = body, ""

    system_text = sys_part.replace("SYSTEM:", "", 1).strip()
    user_template = user_part.strip()
    return version, system_text, user_template
