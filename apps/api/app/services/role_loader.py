"""YAML role profile and fallback question bank loader."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from app.core.errors import AppError

ROLES_DIR = Path(__file__).resolve().parents[1] / "data" / "roles"


class CompetencySpec(BaseModel):
    """Weighted interview competency within a role profile."""

    name: str
    weight: float
    topics: list[str]


class RoleProfile(BaseModel):
    """Role profile loaded from data/roles/<role>.yaml."""

    id: str
    title: str
    levels: list[str]
    competencies: list[CompetencySpec]
    required_skills: list[str]
    nice_to_have: list[str] = []


@lru_cache
def load_role_profile(role_id: str) -> RoleProfile:
    """Load and validate role YAML profile by role ID."""
    path = ROLES_DIR / f"{role_id}.yaml"
    if not path.exists():
        raise AppError(404, "ROLE_NOT_FOUND", f"Unsupported interview role: {role_id}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RoleProfile.model_validate(raw)


def list_role_profiles() -> list[RoleProfile]:
    """Return all available role profiles."""
    profiles: list[RoleProfile] = []
    for path in sorted(ROLES_DIR.glob("*.yaml")):
        if path.name == "question_bank.yaml":
            continue
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        profiles.append(RoleProfile.model_validate(raw))
    return profiles


@lru_cache
def load_question_bank() -> dict[str, Any]:
    """Load curated fallback question bank from question_bank.yaml."""
    bank_path = ROLES_DIR / "question_bank.yaml"
    if not bank_path.exists():
        return {}
    data = yaml.safe_load(bank_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}
