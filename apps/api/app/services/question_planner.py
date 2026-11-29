"""Question planning service with LLM schema validation, bank fallback, and anti-repeat."""

import json
import re
from typing import Literal, cast

from app.llm.base import LLMError, LLMProvider, LLMUnavailableError, generate_model
from app.prompts import load_prompt
from app.schemas.interview import QuestionPlanBatch, QuestionPlanItem
from app.schemas.resume import ResumeProfile
from app.services.role_loader import RoleProfile, load_question_bank

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def token_jaccard(a: str, b: str) -> float:
    """Compute token-level Jaccard similarity between two question strings."""
    ta = set(_TOKEN_RE.findall(a.lower()))
    tb = set(_TOKEN_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta.intersection(tb)) / len(ta.union(tb))


def _is_duplicate(candidate: str, existing: list[str], threshold: float = 0.6) -> bool:
    return any(token_jaccard(candidate, prev) >= threshold for prev in existing)


def _compute_type_counts(num_questions: int) -> tuple[int, int, int, int]:
    """Return (resume, technical, behavioral, situational) counts; default 8 -> 3,3,1,1."""
    if num_questions == 8:
        return 3, 3, 1, 1
    n_beh = 1 if num_questions >= 3 else 0
    n_sit = 1 if num_questions >= 4 else 0
    rem = max(num_questions - n_beh - n_sit, 1)
    n_resume = rem // 2 + (rem % 2)
    n_tech = rem - n_resume
    return n_resume, n_tech, n_beh, n_sit


def _level_to_difficulty(level: str) -> Literal["easy", "medium", "hard"]:
    mapping: dict[str, Literal["easy", "medium", "hard"]] = {
        "junior": "easy",
        "mid": "medium",
        "senior": "hard",
    }
    return mapping.get(level, "medium")


def build_fallback_plan(
    profile: ResumeProfile,
    role_profile: RoleProfile,
    level: str,
    num_questions: int,
) -> list[QuestionPlanItem]:
    """Deterministic question plan built from resume items and question_bank.yaml."""
    n_resume, n_tech, n_beh, n_sit = _compute_type_counts(num_questions)
    bank = load_question_bank()
    role_bank = bank.get(role_profile.id, bank.get("genai_engineer", {}))
    diff = _level_to_difficulty(level)
    accepted_texts: list[str] = []
    planned: list[QuestionPlanItem] = []

    # 1. Resume-anchored questions
    refs: list[str] = [p.name for p in profile.projects if p.name]
    refs.extend([f"{e.title} at {e.company}" for e in profile.experience if e.title])
    if not refs and profile.skills:
        refs = [f"{sk} experience" for sk in profile.skills[:3]]
    if not refs:
        refs = ["your recent engineering work"]

    resume_prompts = [
        "In {ref}, what architecture trade-offs did you make and what measurable metric improved?",
        "In {ref}, describe the toughest bottleneck or failure mode you debugged and fixed.",
        "If load on {ref} increased 10x tomorrow, which design choice would break first and why?",
        "How did you test correctness, edge cases, and latency in {ref}?",
    ]
    comp_names = [c.name for c in role_profile.competencies] or ["backend_engineering"]
    for i in range(n_resume):
        ref = refs[i % len(refs)][:120]
        q_text = resume_prompts[i % len(resume_prompts)].format(ref=ref)[:295]
        if not _is_duplicate(q_text, accepted_texts):
            accepted_texts.append(q_text)
            planned.append(
                QuestionPlanItem(
                    type="resume",
                    text=q_text,
                    competency=comp_names[i % len(comp_names)],
                    difficulty="medium",
                    resume_ref=ref,
                )
            )

    # 2. Technical questions at target level (then adjacent levels if more needed)
    level_order = [level, "mid", "junior", "senior"]
    seen_levels: list[str] = []
    for lv in level_order:
        if lv not in seen_levels:
            seen_levels.append(lv)

    tech_added = 0
    for lv in seen_levels:
        for entry in role_bank.get(lv, []):
            if tech_added >= n_tech:
                break
            q_text = str(entry["text"])[:295]
            if not _is_duplicate(q_text, accepted_texts):
                accepted_texts.append(q_text)
                planned.append(
                    QuestionPlanItem(
                        type="technical",
                        text=q_text,
                        competency=str(entry.get("competency", comp_names[0])),
                        difficulty=_level_to_difficulty(lv),
                        resume_ref=None,
                    )
                )
                tech_added += 1

    # 3. Behavioral
    for entry in role_bank.get("behavioral", []):
        if sum(1 for p in planned if p.type == "behavioral") >= n_beh:
            break
        q_text = str(entry["text"])[:295]
        if not _is_duplicate(q_text, accepted_texts):
            accepted_texts.append(q_text)
            planned.append(
                QuestionPlanItem(
                    type="behavioral",
                    text=q_text,
                    competency=str(entry.get("competency", "communication")),
                    difficulty=diff,
                    resume_ref=None,
                )
            )

    # 4. Situational
    for entry in role_bank.get("situational", []):
        if sum(1 for p in planned if p.type == "situational") >= n_sit:
            break
        q_text = str(entry["text"])[:295]
        if not _is_duplicate(q_text, accepted_texts):
            accepted_texts.append(q_text)
            planned.append(
                QuestionPlanItem(
                    type="situational",
                    text=q_text,
                    competency=str(entry.get("competency", comp_names[-1])),
                    difficulty=cast(Literal["easy", "medium", "hard"], diff),
                    resume_ref=None,
                )
            )

    return planned[:num_questions]


def plan_interview_questions(
    profile: ResumeProfile,
    role_profile: RoleProfile,
    level: str,
    num_questions: int,
    provider: LLMProvider,
    *,
    jd_text: str | None = None,
    request_id: str = "-",
) -> list[QuestionPlanItem]:
    """Plan non-repeating questions via LLM with 2-attempt fallback to question_bank.yaml."""
    n_resume, n_tech, _, _ = _compute_type_counts(num_questions)
    version, sys_text, user_tpl = load_prompt("plan_questions")

    role_summary = {
        "id": role_profile.id,
        "title": role_profile.title,
        "competencies": [c.model_dump() for c in role_profile.competencies],
        "required_skills": role_profile.required_skills,
        "jd_excerpt": (jd_text or "")[:800],
    }
    formatted_sys = sys_text.format(n_resume=n_resume, n_tech=n_tech)
    formatted_user = user_tpl.format(
        profile_json=profile.model_dump_json(),
        role_profile=json.dumps(role_summary),
        level=level,
        num_questions=num_questions,
        schema=QuestionPlanBatch.model_json_schema(),
    )
    messages = [
        {"role": "system", "content": formatted_sys},
        {"role": "user", "content": formatted_user},
    ]

    llm_items: list[QuestionPlanItem] = []
    for _ in range(2):
        try:
            batch, _ = generate_model(
                QuestionPlanBatch,
                provider,
                messages,
                temperature=0.2,
                max_tokens=1400,
                prompt_version=version,
                request_id=request_id,
            )
            if batch.questions:
                llm_items = batch.questions
                break
        except LLMUnavailableError:
            raise
        except LLMError:
            continue

    if not llm_items:
        return build_fallback_plan(profile, role_profile, level, num_questions)

    # Anti-repeat Jaccard filter (<0.6) + resume_ref integrity + bank backfill
    accepted: list[QuestionPlanItem] = []
    accepted_texts: list[str] = []
    default_ref = (
        profile.projects[0].name
        if profile.projects
        else (profile.skills[0] if profile.skills else "Candidate Resume")
    )
    for item in llm_items:
        if len(accepted) >= num_questions:
            break
        if _is_duplicate(item.text, accepted_texts, threshold=0.6):
            continue
        if item.type == "resume" and not item.resume_ref:
            item.resume_ref = default_ref
        accepted.append(item)
        accepted_texts.append(item.text)

    if len(accepted) < num_questions:
        fallback_items = build_fallback_plan(profile, role_profile, level, num_questions + 4)
        for fb in fallback_items:
            if len(accepted) >= num_questions:
                break
            if not _is_duplicate(fb.text, accepted_texts, threshold=0.6):
                accepted.append(fb)
                accepted_texts.append(fb.text)

    return accepted[:num_questions]
