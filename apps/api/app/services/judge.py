"""Rubric judge protocol: gate checks, substring verification, and multi-run median."""

import re
import statistics
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.llm.base import LLMError, LLMProvider, LLMUnavailableError, generate_model
from app.prompts import load_prompt
from app.schemas.scoring import JudgeResult


@dataclass
class JudgeEvaluation:
    """Full rubric evaluation output with provider provenance."""

    clarity: int
    depth: int
    relevance: int
    evidence: dict[str, str]
    strengths: list[str]
    weaknesses: list[str]
    judge_provider: str
    judge_model: str
    prompt_version: str
    run_count: int
    flags: list[str]

_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{4,}", re.IGNORECASE)
_COMMON_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "we", "i", "you", "they", "it", "he", "she", "our", "my", "your", "their",
    "this", "that", "these", "those", "in", "on", "at", "by", "for", "with",
    "from", "to", "of", "and", "or", "but", "not", "no", "if", "so", "as",
    "because", "when", "where", "how", "why", "which", "what", "who", "can",
    "could", "would", "should", "will", "do", "does", "did", "have", "has",
    "had", "use", "used", "using", "make", "makes", "made", "more", "less",
    "all", "one", "two", "only", "also", "than", "then", "into", "over", "under",
    "there", "here", "every", "each", "both", "many", "much", "very", "just",
    "about", "between", "through", "during", "before", "after", "while",
    "aur", "hai", "hain", "tha", "ki", "ka", "ke", "ko", "se", "me",
    "mein", "par", "hum", "humne", "kyunki", "isliye", "nahi", "kya",
    "python", "sql", "api", "rag", "llm", "data", "code", "model", "time",
    "memory", "latency", "index", "cache", "test", "system", "query",
}


def _normalize_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_WORD_TOKEN_RE.findall(a.lower()))
    tb = set(_WORD_TOKEN_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta.intersection(tb)) / len(ta.union(tb))


def _is_gibberish(text: str) -> bool:
    tokens = text.split()
    if not tokens:
        return True
    dict_like = 0
    common_hits = 0
    for tok in tokens:
        letters = _ALPHA_TOKEN_RE.findall(tok)
        joined = "".join(letters).lower()
        if joined in _COMMON_WORDS:
            common_hits += 1
        # Reject keyboard mash / 4+ consonant clusters in short tokens / repeated chars
        if (
            1 <= len(joined) <= 20
            and (len(joined) <= 2 or any(v in joined for v in "aeiouy"))
            and (not _CONSONANT_RUN_RE.search(joined) or joined in _COMMON_WORDS or len(joined) >= 9)
            and (len(set(joined)) >= 2 or len(joined) == 1)
        ):
            dict_like += 1
    if (dict_like / len(tokens)) < 0.55:
        return True
    if len(tokens) >= 15 and common_hits == 0:
        return True
    return False


def run_answer_gate_checks(question_text: str, answer_text: str) -> str | None:
    """Return gate failure flag ('too_short'|'gibberish'|'echo') or None to proceed to LLM."""
    tokens = answer_text.strip().split()
    q_norm = _normalize_ws(question_text)
    a_norm = _normalize_ws(answer_text)
    if len(tokens) >= 4 and (
        a_norm == q_norm
        or (
            _token_jaccard(question_text, answer_text) >= 0.85
            and len(tokens) <= len(question_text.split()) + 6
        )
    ):
        return "echo"
    if len(tokens) < 15:
        return "too_short"
    if _is_gibberish(answer_text):
        return "gibberish"
    return None


def _verify_evidence_and_cap(result: JudgeResult, answer_text: str) -> tuple[JudgeResult, bool]:
    """Verify every non-empty evidence quote is an exact substring of the answer."""
    ans_norm = _normalize_ws(answer_text)
    unverified_dims: list[str] = []

    for dim_name in ("clarity", "depth", "relevance"):
        dim = getattr(result, dim_name)
        ev = dim.evidence.strip()
        if ev and _normalize_ws(ev) not in ans_norm:
            unverified_dims.append(dim_name)

    return result, (len(unverified_dims) == 0)


def _apply_evidence_caps(result: JudgeResult, answer_text: str) -> tuple[JudgeResult, bool]:
    """Cap dimensions whose evidence quote still fails substring check at 3."""
    ans_norm = _normalize_ws(answer_text)
    any_unverified = False
    for dim_name in ("clarity", "depth", "relevance"):
        dim = getattr(result, dim_name)
        ev = dim.evidence.strip()
        if ev and _normalize_ws(ev) not in ans_norm:
            any_unverified = True
            dim.score = min(dim.score, 3)
            dim.evidence = ""
    return result, any_unverified


def _judge_once(
    question_text: str,
    answer_text: str,
    expected_topics: list[str],
    resume_excerpt: str,
    provider: LLMProvider,
    temperature: float,
    request_id: str,
    run_idx: int = 0,
) -> tuple[JudgeResult, str, str, str, list[str]]:
    version, sys_text, user_tpl = load_prompt("judge")
    topics_str = ", ".join(expected_topics) if expected_topics else "technical accuracy, trade-offs"
    user_content = user_tpl.format(
        question=question_text,
        topics=topics_str,
        excerpt=resume_excerpt or "N/A",
        answer=answer_text,
        schema=JudgeResult.model_json_schema(),
    )
    if run_idx > 0:
        user_content += f"\n<!-- evaluation_pass:{run_idx} -->"

    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_content},
    ]
    parsed, llm_res = generate_model(
        JudgeResult,
        provider,
        messages,
        temperature=temperature,
        max_tokens=700,
        prompt_version=version,
        request_id=request_id,
    )

    flags: list[str] = []
    _, ok = _verify_evidence_and_cap(parsed, answer_text)
    if not ok:
        repair_msgs = [
            *messages,
            {"role": "assistant", "content": parsed.model_dump_json()},
            {
                "role": "user",
                "content": (
                    "One or more evidence quotes were not exact substrings of <answer>. "
                    "Copy exact verbatim quotes from <answer> (or use \"\" if none) and return ONLY JSON."
                ),
            },
        ]
        try:
            parsed, llm_res = generate_model(
                JudgeResult,
                provider,
                repair_msgs,
                temperature=temperature,
                max_tokens=700,
                prompt_version=version,
                request_id=request_id,
            )
        except LLMUnavailableError:
            raise
        except LLMError:
            pass
        parsed, still_bad = _apply_evidence_caps(parsed, answer_text)
        if still_bad:
            flags.append("evidence_unverified")

    return parsed, llm_res.provider, llm_res.model, version, flags


def judge_answer_single_detailed(
    *,
    question_text: str,
    answer_text: str,
    expected_topics: list[str],
    resume_excerpt: str,
    provider: LLMProvider,
    request_id: str = "-",
) -> JudgeEvaluation:
    """Fast single-pass judge returning structured evaluation with provider provenance."""
    gate_flag = run_answer_gate_checks(question_text, answer_text)
    if gate_flag is not None:
        return JudgeEvaluation(
            clarity=2 if gate_flag != "gibberish" else 1,
            depth=1,
            relevance=1 if gate_flag != "too_short" else 2,
            evidence={"clarity": "", "depth": "", "relevance": ""},
            strengths=[],
            weaknesses=[f"Answer failed gate check ({gate_flag}); needs substantive technical detail."],
            judge_provider="rule-gate",
            judge_model="rule-gate",
            prompt_version="judge-v1",
            run_count=1,
            flags=[gate_flag],
        )

    parsed, provider_name, model_name, version, flags = _judge_once(
        question_text=question_text,
        answer_text=answer_text,
        expected_topics=expected_topics,
        resume_excerpt=resume_excerpt,
        provider=provider,
        temperature=0.0,
        request_id=request_id,
    )
    return JudgeEvaluation(
        clarity=parsed.clarity.score,
        depth=parsed.depth.score,
        relevance=parsed.relevance.score,
        evidence={
            "clarity": parsed.clarity.evidence,
            "depth": parsed.depth.evidence,
            "relevance": parsed.relevance.evidence,
        },
        strengths=parsed.strengths,
        weaknesses=parsed.weaknesses,
        judge_provider=provider_name,
        judge_model=model_name,
        prompt_version=version,
        run_count=1,
        flags=flags,
    )


def judge_answer_single(
    *,
    question_text: str,
    answer_text: str,
    expected_topics: list[str],
    resume_excerpt: str,
    provider: LLMProvider,
    request_id: str = "-",
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, list[str]]:
    """Fast single-pass judge tuple wrapper for backward-compatible callers."""
    res = judge_answer_single_detailed(
        question_text=question_text,
        answer_text=answer_text,
        expected_topics=expected_topics,
        resume_excerpt=resume_excerpt,
        provider=provider,
        request_id=request_id,
    )
    return (
        res.clarity,
        res.depth,
        res.relevance,
        res.evidence,
        res.strengths,
        res.weaknesses,
        res.judge_model,
        res.prompt_version,
        res.flags,
    )


def judge_answer_full_detailed(
    *,
    question_text: str,
    answer_text: str,
    expected_topics: list[str],
    resume_excerpt: str,
    provider: LLMProvider,
    settings: Settings | None = None,
    request_id: str = "-",
) -> JudgeEvaluation:
    """Execute full Section 11.3 judge protocol and capture provider provenance."""
    cfg = settings or get_settings()
    gate_flag = run_answer_gate_checks(question_text, answer_text)
    if gate_flag is not None:
        return JudgeEvaluation(
            clarity=2 if gate_flag != "gibberish" else 1,
            depth=1,
            relevance=1 if gate_flag != "too_short" else 2,
            evidence={"clarity": "", "depth": "", "relevance": ""},
            strengths=[],
            weaknesses=[f"Answer failed gate check ({gate_flag}); needs substantive technical detail."],
            judge_provider="rule-gate",
            judge_model="rule-gate",
            prompt_version="judge-v1",
            run_count=1,
            flags=[gate_flag],
        )

    runs_target = max(1, cfg.judge_runs)
    results: list[JudgeResult] = []
    providers_used: list[str] = []
    all_flags: list[str] = []
    last_model = "unknown"
    last_version = "judge-v1"

    for i in range(runs_target):
        res, prov_name, model_name, version, flags = _judge_once(
            question_text=question_text,
            answer_text=answer_text,
            expected_topics=expected_topics,
            resume_excerpt=resume_excerpt,
            provider=provider,
            temperature=cfg.judge_temperature,
            request_id=request_id,
            run_idx=i,
        )
        results.append(res)
        providers_used.append(prov_name)
        last_model = model_name
        last_version = version
        for f in flags:
            if f not in all_flags:
                all_flags.append(f)

    # Tie-breaker 3rd run if two runs differ by more than 1 point on any dimension
    if len(results) >= 2:
        disagreement = any(
            abs(getattr(results[0], d).score - getattr(results[1], d).score) > 1
            for d in ("clarity", "depth", "relevance")
        )
        if disagreement:
            tie_res, tie_prov, last_model, last_version, tie_flags = _judge_once(
                question_text=question_text,
                answer_text=answer_text,
                expected_topics=expected_topics,
                resume_excerpt=resume_excerpt,
                provider=provider,
                temperature=cfg.judge_temperature,
                request_id=request_id,
                run_idx=len(results),
            )
            results.append(tie_res)
            providers_used.append(tie_prov)
            for f in tie_flags:
                if f not in all_flags:
                    all_flags.append(f)

    clarity = int(round(statistics.median([r.clarity.score for r in results])))
    depth = int(round(statistics.median([r.depth.score for r in results])))
    relevance = int(round(statistics.median([r.relevance.score for r in results])))

    rep = min(results, key=lambda r: abs(r.depth.score - depth))
    evidence_map = {
        "clarity": rep.clarity.evidence,
        "depth": rep.depth.evidence,
        "relevance": rep.relevance.evidence,
    }
    effective_provider = "mock" if "mock" in providers_used else (providers_used[0] if providers_used else "unknown")
    return JudgeEvaluation(
        clarity=clarity,
        depth=depth,
        relevance=relevance,
        evidence=evidence_map,
        strengths=rep.strengths,
        weaknesses=rep.weaknesses,
        judge_provider=effective_provider,
        judge_model=last_model,
        prompt_version=last_version,
        run_count=len(results),
        flags=all_flags,
    )


def judge_answer_full(
    *,
    question_text: str,
    answer_text: str,
    expected_topics: list[str],
    resume_excerpt: str,
    provider: LLMProvider,
    settings: Settings | None = None,
    request_id: str = "-",
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, int, list[str]]:
    """Execute full Section 11.3 protocol and return backward-compatible tuple."""
    res = judge_answer_full_detailed(
        question_text=question_text,
        answer_text=answer_text,
        expected_topics=expected_topics,
        resume_excerpt=resume_excerpt,
        provider=provider,
        settings=settings,
        request_id=request_id,
    )
    return (
        res.clarity,
        res.depth,
        res.relevance,
        res.evidence,
        res.strengths,
        res.weaknesses,
        res.judge_model,
        res.prompt_version,
        res.run_count,
        res.flags,
    )
