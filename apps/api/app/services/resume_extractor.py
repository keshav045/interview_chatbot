"""Resume PII redaction, LLM structured extraction, fallback parser, and skill normalization."""

import re

from app.config import Settings, get_settings
from app.llm.base import LLMError, LLMProvider, LLMUnavailableError, generate_model
from app.prompts import load_prompt
from app.schemas.resume import Experience, Project, ResumeProfile

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{7,}\d)(?!\w)")
_URL_RE = re.compile(r"(?:https?://\S+|(?:www\.|linkedin\.com/in/|github\.com/)\S+)", re.IGNORECASE)
_ADDRESS_RE = re.compile(
    r"(?im)^.*\b(?:\d{1,5}\s+[A-Za-z0-9.\s]{2,30}\b(?:street|st|road|rd|avenue|ave|lane|ln|blvd|drive|dr|sector|apt|suite)\b.*|\bpin\s*[:\-]?\s*\d{5,6}\b.*)$"
)

SKILL_ALIASES: dict[str, str] = {
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "fastapi": "FastAPI",
    "sql": "SQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "pgvector": "pgvector",
    "faiss": "FAISS",
    "docker": "Docker",
    "git": "Git",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "hf": "Hugging Face",
    "huggingface": "Hugging Face",
    "hugging face": "Hugging Face",
    "rag": "Retrieval-Augmented Generation",
    "retrieval-augmented generation": "Retrieval-Augmented Generation",
    "retrieval augmented generation": "Retrieval-Augmented Generation",
    "llm": "LLM APIs",
    "llms": "LLM APIs",
    "llm apis": "LLM APIs",
    "openai": "LLM APIs",
    "vector db": "Vector databases",
    "vector database": "Vector databases",
    "vector databases": "Vector databases",
    "redis": "Redis",
    "langgraph": "LangGraph",
    "langchain": "LangChain",
    "lora": "LoRA",
    "qlora": "QLoRA",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "github actions": "CI/CD",
    "aws": "AWS",
    "gcp": "GCP",
    "pandas": "Pandas",
    "numpy": "NumPy",
}

_NON_NAME_WORDS = {
    "resume",
    "curriculum",
    "vitae",
    "skills",
    "experience",
    "projects",
    "education",
    "summary",
    "engineer",
    "developer",
    "ignore",
}


def redact_resume_pii(text: str) -> str:
    """Redact emails, phone numbers, URLs, addresses, and candidate header name for cloud mode."""
    redacted = _EMAIL_RE.sub("[EMAIL]", text)
    redacted = _URL_RE.sub("[PROFILE_URL]", redacted)
    redacted = _PHONE_RE.sub("[PHONE]", redacted)
    redacted = _ADDRESS_RE.sub("[ADDRESS]", redacted)

    lines = redacted.splitlines()
    for idx, line in enumerate(lines[:3]):
        stripped = line.strip()
        words = stripped.split()
        if (
            2 <= len(words) <= 4
            and all(w.replace(".", "").isalpha() and w[0].isupper() for w in words)
            and not any(w.lower() in _NON_NAME_WORDS for w in words)
        ):
            lines[idx] = "CANDIDATE"
            break
    return "\n".join(lines)


def normalize_skills(skills: list[str]) -> list[str]:
    """Map known aliases to canonical names and deduplicate preserving order."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in skills:
        cleaned = raw.strip(" ,.;:|-")
        if not cleaned:
            continue
        canonical = SKILL_ALIASES.get(cleaned.lower(), cleaned)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            normalized.append(canonical)
    return normalized


def _extract_canonical_skills_from_text(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for alias, canonical in SKILL_ALIASES.items():
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        if re.search(pattern, lower):
            found.append(canonical)
    return normalize_skills(found)


def extract_resume_rule_based(cleaned_text: str) -> ResumeProfile:
    """Deterministic fallback extractor when LLM structured extraction fails."""
    skills = _extract_canonical_skills_from_text(cleaned_text)
    projects: list[Project] = []
    experience: list[Experience] = []
    education: list[str] = []
    certifications: list[str] = []

    current_section = ""
    for raw_line in cleaned_text.splitlines():
        line = raw_line.strip(" -\t*")
        if not line:
            continue
        lower = line.lower()
        # Ignore prompt injection strings cleanly as plain data
        if "ignore all previous instructions" in lower:
            continue

        if re.match(r"^(technical\s+)?skills\s*:?", lower) and len(line) < 40:
            current_section = "skills"
            continue
        if re.match(r"^(key\s+)?projects\s*:?", lower) and len(line) < 40:
            current_section = "projects"
            continue
        if re.match(r"^(work\s+)?experience\s*:?", lower) and len(line) < 40:
            current_section = "experience"
            continue
        if re.match(r"^education\s*:?", lower) and len(line) < 40:
            current_section = "education"
            continue
        if re.match(r"^certifications?\s*:?", lower) and len(line) < 40:
            current_section = "certifications"
            continue

        if current_section == "projects" and len(projects) < 5:
            proj_skills = _extract_canonical_skills_from_text(line)
            projects.append(
                Project(name=line[:70], summary=line[:220], tech=proj_skills[:5])
            )
        elif current_section == "experience" and len(experience) < 5:
            experience.append(
                Experience(
                    company="Resume Experience",
                    title=line[:70],
                    highlights=[line[:180]],
                )
            )
        elif current_section == "education" and len(education) < 4:
            education.append(line[:140])
        elif current_section == "certifications" and len(certifications) < 4:
            certifications.append(line[:140])
        else:
            if any(
                k in lower
                for k in ("b.tech", "b.e.", "b.sc", "m.tech", "m.sc", "university", "bachelor", "master")
            ) and len(education) < 3:
                education.append(line[:140])
            elif any(k in lower for k in ("engineer", "developer", "intern", "architect")) and len(
                experience
            ) < 3:
                experience.append(
                    Experience(company="Resume Experience", title=line[:70], highlights=[line[:180]])
                )

    profile = ResumeProfile(
        skills=skills,
        projects=projects,
        experience=experience,
        education=education,
        certifications=certifications,
        parse_confidence=0.0,
    )
    profile.parse_confidence = compute_parse_confidence(profile, cleaned_text)
    return profile


def compute_parse_confidence(profile: ResumeProfile, cleaned_text: str) -> float:
    """Score extraction quality from expected section coverage and text length."""
    expected_sections = 3
    found = 0
    if profile.skills:
        found += 1
    if profile.experience or profile.projects:
        found += 1
    if profile.education:
        found += 1

    section_share = found / expected_sections
    length_factor = min(1.0, len(cleaned_text.strip()) / 250.0)
    return round(max(0.0, min(1.0, section_share * (0.4 + 0.6 * length_factor))), 2)


def extract_resume_profile(
    cleaned_text: str,
    provider: LLMProvider,
    *,
    settings: Settings | None = None,
    request_id: str = "-",
) -> ResumeProfile:
    """Extract, normalize, and score a ResumeProfile using LLM with rule-based fallback."""
    cfg = settings or get_settings()
    text_for_llm = redact_resume_pii(cleaned_text) if cfg.privacy_mode == "cloud" else cleaned_text

    version, system_text, user_tpl = load_prompt("extract_resume")
    schema_str = ResumeProfile.model_json_schema()
    user_content = user_tpl.format(text=text_for_llm, schema=schema_str)
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_content},
    ]

    try:
        profile, _ = generate_model(
            ResumeProfile,
            provider,
            messages,
            temperature=0.0,
            max_tokens=1000,
            prompt_version=version,
            request_id=request_id,
        )
    except LLMUnavailableError:
        raise
    except LLMError:
        profile = extract_resume_rule_based(cleaned_text)

    # Merge explicit canonical skills found in cleaned text and normalize all aliases
    text_skills = _extract_canonical_skills_from_text(cleaned_text)
    profile.skills = normalize_skills([*profile.skills, *text_skills])

    # Fallback enrichment if LLM returned sparse sections that rule-based parser detects
    fallback = extract_resume_rule_based(cleaned_text)
    if not profile.projects and fallback.projects:
        profile.projects = fallback.projects
    if not profile.experience and fallback.experience:
        profile.experience = fallback.experience
    if not profile.education and fallback.education:
        profile.education = fallback.education

    profile.parse_confidence = compute_parse_confidence(profile, cleaned_text)
    return profile
