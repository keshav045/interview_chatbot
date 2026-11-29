"""Persistent database-backed interview state machine and orchestration."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import Answer, AuditEvent, Interview, Question, Resume, Score, User
from app.llm.base import LLMError, LLMProvider
from app.prompts import load_prompt
from app.schemas.interview import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    InterviewCreateRequest,
    InterviewCreateResponse,
    InterviewProgress,
    InterviewStatusResponse,
    LiveFeedback,
    QuestionOut,
)
from app.schemas.resume import ResumeProfile
from app.services.question_planner import plan_interview_questions, token_jaccard
from app.services.role_loader import load_role_profile

_MAX_INTERVIEW_SECONDS = 45 * 60
_DIFF_UP = {"easy": "medium", "medium": "hard", "hard": "hard"}
_DIFF_DOWN = {"hard": "medium", "medium": "easy", "easy": "easy"}


def _to_question_out(q: Question) -> QuestionOut:
    return QuestionOut(
        id=q.id,
        idx=q.idx,
        type=q.type,
        text=q.text,
        competency=q.competency,
        difficulty=q.difficulty,
        resume_ref=q.resume_ref,
    )


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def create_interview_session(
    db: Session,
    *,
    user_id: str,
    body: InterviewCreateRequest,
    provider: LLMProvider,
    settings: Settings | None = None,
    request_id: str = "-",
) -> InterviewCreateResponse:
    """Validate resume ownership, guest caps, plan questions, and persist active interview state."""
    cfg = settings or get_settings()
    user = db.get(User, user_id)
    if user is not None and user.is_guest:
        cutoff_24h = datetime.now(timezone.utc) - timedelta(hours=24)
        recent_count = int(
            db.scalar(
                select(func.count())
                .select_from(Interview)
                .where(Interview.user_id == user_id, Interview.started_at >= cutoff_24h)
            )
            or 0
        )
        if recent_count >= cfg.guest_daily_interview_cap:
            raise AppError(
                429,
                "GUEST_DAILY_LIMIT",
                f"Guest sessions are limited to {cfg.guest_daily_interview_cap} interviews per 24 hours.",
            )

    resume = db.get(Resume, body.resume_id)
    if resume is None:
        raise AppError(404, "RESUME_NOT_FOUND", "Resume not found.")
    if resume.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this resume.")

    role_profile = load_role_profile(body.role)
    profile = ResumeProfile.model_validate(resume.profile_json)
    planned_items = plan_interview_questions(
        profile=profile,
        role_profile=role_profile,
        level=body.level,
        num_questions=body.num_questions,
        provider=provider,
        jd_text=body.jd_text,
        request_id=request_id,
    )

    interview = Interview(
        user_id=user_id,
        resume_id=resume.id,
        role=body.role,
        level=body.level,
        jd_text=body.jd_text,
        mode=body.mode,
        status="active",
        settings_json={
            "num_questions": len(planned_items),
            "current_idx": 1,
            "total_followups": 0,
        },
    )
    db.add(interview)
    db.flush()

    q_rows: list[Question] = []
    for idx, item in enumerate(planned_items, start=1):
        row = Question(
            interview_id=interview.id,
            idx=idx,
            text=item.text,
            type=item.type,
            resume_ref=item.resume_ref,
            competency=item.competency,
            difficulty=item.difficulty,
            parent_question_id=None,
        )
        db.add(row)
        q_rows.append(row)

    db.flush()
    db.add(
        AuditEvent(
            user_id=user_id,
            event="interview_created",
            meta_json={"interview_id": interview.id, "role": body.role, "level": body.level},
        )
    )
    db.commit()

    first_q = q_rows[0]
    return InterviewCreateResponse(
        interview_id=interview.id,
        status=interview.status,
        progress=InterviewProgress(asked=1, total=len(q_rows)),
        question=_to_question_out(first_q),
    )


def _generate_followup_text(
    question: Question,
    answer_text: str,
    weaknesses: list[str],
    provider: LLMProvider,
) -> str:
    _, sys_text, user_tpl = load_prompt("followup")
    user_content = user_tpl.format(
        question=question.text,
        answer=answer_text[:1000],
        weaknesses="; ".join(weaknesses) or "Needs deeper technical specifics",
    )
    try:
        res = provider.generate(
            [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=100,
        )
        text = " ".join(res.text.strip().split())
        words = text.split()
        if len(words) > 25:
            text = " ".join(words[:25]) + "?"
        if text and token_jaccard(text, question.text) < 0.6:
            return text
    except LLMError:
        pass
    return "Could you walk through a concrete example, trade-off, or failure case for that?"


def _fast_provisional_judge(
    question: Question,
    answer_text: str,
    resume_excerpt: str,
    expected_topics: list[str],
    provider: LLMProvider,
    request_id: str = "-",
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, list[str]]:
    """Run fast single-pass scoring for follow-up decisions (upgraded by full judge in Phase 5)."""
    from app.services.judge import judge_answer_single

    return judge_answer_single(
        question_text=question.text,
        answer_text=answer_text,
        expected_topics=expected_topics,
        resume_excerpt=resume_excerpt,
        provider=provider,
        request_id=request_id,
    )


def _fallback_provisional_score(
    question: Question, answer_text: str, provider: LLMProvider
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, list[str]]:
    """Lightweight pre-Phase-5 fallback if judge service module is not yet present."""
    from app.llm.base import generate_model
    from app.schemas.scoring import JudgeResult

    words = answer_text.split()
    if len(words) < 15:
        return (
            2,
            1,
            2,
            {"clarity": "", "depth": "", "relevance": ""},
            ["Attempted response."],
            ["Answer is too brief (<15 words); needs concrete depth and trade-offs."],
            "rule-gate",
            "judge-v1",
            ["too_short"],
        )
    version, sys_text, user_tpl = load_prompt("judge")
    user_msg = user_tpl.format(
        question=question.text,
        topics=question.competency,
        excerpt=question.resume_ref or "",
        answer=answer_text,
        schema=JudgeResult.model_json_schema(),
    )
    try:
        parsed, llm_res = generate_model(
            JudgeResult,
            provider,
            [{"role": "system", "content": sys_text}, {"role": "user", "content": user_msg}],
            temperature=0.0,
            prompt_version=version,
        )
        return (
            parsed.clarity.score,
            parsed.depth.score,
            parsed.relevance.score,
            {
                "clarity": parsed.clarity.evidence,
                "depth": parsed.depth.evidence,
                "relevance": parsed.relevance.evidence,
            },
            parsed.strengths,
            parsed.weaknesses,
            llm_res.model,
            version,
            [],
        )
    except LLMError:
        return (
            3,
            3,
            3,
            {"clarity": "", "depth": "", "relevance": ""},
            ["Provided response."],
            ["Could expand on trade-offs."],
            "fallback",
            version,
            ["judge_fallback"],
        )


def _score_answer_provisional(
    question: Question,
    answer_text: str,
    resume_excerpt: str,
    expected_topics: list[str],
    provider: LLMProvider,
    request_id: str,
) -> tuple[int, int, int, dict[str, str], list[str], list[str], str, str, list[str]]:
    try:
        return _fast_provisional_judge(
            question, answer_text, resume_excerpt, expected_topics, provider, request_id
        )
    except ImportError:
        return _fallback_provisional_score(question, answer_text, provider)


def _adapt_upcoming_difficulty(questions: list[Question], current_idx: int) -> None:
    """Adjust next technical question difficulty based on last two non-followup depths."""
    scored_depths: list[int] = []
    for q in sorted(questions, key=lambda item: item.idx):
        if q.type == "followup" or not q.answers:
            continue
        ans = q.answers[-1]
        if ans.score is not None:
            scored_depths.append(ans.score.depth)

    if len(scored_depths) < 2:
        return

    last_two = scored_depths[-2:]
    next_tech = next(
        (
            q
            for q in sorted(questions, key=lambda item: item.idx)
            if q.idx > current_idx and q.type == "technical" and not q.answers
        ),
        None,
    )
    if next_tech is None:
        return

    if all(d >= 4 for d in last_two):
        next_tech.difficulty = _DIFF_UP.get(next_tech.difficulty, next_tech.difficulty)
    elif all(d <= 2 for d in last_two):
        next_tech.difficulty = _DIFF_DOWN.get(next_tech.difficulty, next_tech.difficulty)


def submit_answer(
    db: Session,
    *,
    interview_id: str,
    user_id: str,
    body: AnswerSubmitRequest,
    provider: LLMProvider,
    settings: Settings,
    delivery_json: dict[str, object] | None = None,
    confidence_score: int | None = None,
    audio_path: str | None = None,
    request_id: str = "-",
) -> AnswerSubmitResponse:
    """Persist candidate answer, evaluate, manage follow-up/adaptation, and advance state."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    if interview.status != "active":
        raise AppError(
            409,
            "INTERVIEW_NOT_ACTIVE",
            f"Interview cannot accept answers while status is '{interview.status}'.",
        )

    elapsed_s = (datetime.now(timezone.utc) - _ensure_utc(interview.started_at)).total_seconds()
    if elapsed_s > _MAX_INTERVIEW_SECONDS:
        interview.status = "done"
        interview.ended_at = datetime.now(timezone.utc)
        db.commit()
        raise AppError(409, "INTERVIEW_TIMED_OUT", "Maximum 45-minute interview limit reached.")

    questions = sorted(interview.questions, key=lambda q: q.idx)
    state_meta = dict(interview.settings_json or {})
    current_idx = int(state_meta.get("current_idx", 1))
    total_followups = int(state_meta.get("total_followups", 0))

    target_q = next((q for q in questions if q.id == body.question_id), None)
    if target_q is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found in this interview.")
    if target_q.idx != current_idx or target_q.answers:
        raise AppError(
            409,
            "INVALID_QUESTION_STATE",
            "Submitted question does not match the current active question.",
        )

    clean_text = body.text.strip()
    if not clean_text:
        raise AppError(422, "EMPTY_ANSWER", "Answer text cannot be empty.")

    pending_audio_map = dict(state_meta.get("pending_audio") or {})
    pending_audio = pending_audio_map.pop(target_q.id, None)
    if pending_audio and delivery_json is None:
        delivery_json = pending_audio.get("delivery_json")
        if confidence_score is None:
            raw_conf = pending_audio.get("confidence_score")
            confidence_score = int(raw_conf) if raw_conf is not None else None
        if audio_path is None:
            audio_path = pending_audio.get("audio_path")
        effective_duration = float(body.duration_s or pending_audio.get("duration_s") or 0.0)
    else:
        effective_duration = float(body.duration_s or 0.0)
    state_meta["pending_audio"] = pending_audio_map

    answer = Answer(
        question_id=target_q.id,
        text=clean_text,
        audio_path=audio_path,
        duration_s=effective_duration,
        word_count=len(clean_text.split()),
        delivery_json=delivery_json,
    )
    db.add(answer)
    db.flush()

    resume_excerpt = ""
    if interview.resume is not None and target_q.resume_ref:
        resume_excerpt = f"Referenced item: {target_q.resume_ref}"

    expected_topics: list[str] = []
    try:
        role_prof = load_role_profile(interview.role)
        for comp in role_prof.competencies:
            if comp.name == target_q.competency:
                expected_topics = comp.topics
                break
    except AppError:
        expected_topics = [target_q.competency]

    (
        clarity,
        depth,
        relevance,
        evidence_map,
        strengths,
        weaknesses,
        judge_model,
        prompt_version,
        flags,
    ) = _score_answer_provisional(
        target_q, clean_text, resume_excerpt, expected_topics, provider, request_id
    )

    score = Score(
        answer_id=answer.id,
        clarity=clarity,
        depth=depth,
        relevance=relevance,
        confidence=confidence_score,
        evidence_json=evidence_map,
        strengths=strengths,
        weaknesses=weaknesses,
        judge_model=judge_model,
        prompt_version=prompt_version,
        run_count=1,
        flags_json=flags,
    )
    db.add(score)
    db.flush()

    # Follow-up trigger: depth < 3 and followups_used(q) < 1 and total_followups < 3
    followups_for_q = sum(1 for q in questions if q.parent_question_id == target_q.id)
    needs_followup = (
        target_q.type != "followup"
        and depth < 3
        and followups_for_q < 1
        and total_followups < 3
    )

    next_q_obj: Question | None = None
    if needs_followup:
        followup_text = _generate_followup_text(target_q, clean_text, weaknesses, provider)
        # Shift subsequent questions' idx by +1 to keep ordered progression
        for later in sorted(questions, key=lambda q: q.idx, reverse=True):
            if later.idx > current_idx:
                later.idx += 1
        db.flush()

        followup_q = Question(
            interview_id=interview.id,
            idx=current_idx + 1,
            text=followup_text,
            type="followup",
            resume_ref=target_q.resume_ref,
            competency=target_q.competency,
            difficulty=target_q.difficulty,
            parent_question_id=target_q.id,
        )
        db.add(followup_q)
        db.flush()
        total_followups += 1
        next_q_obj = followup_q
        questions.append(followup_q)
    else:
        _adapt_upcoming_difficulty(questions, current_idx)
        next_q_obj = next(
            (q for q in sorted(questions, key=lambda item: item.idx) if q.idx == current_idx + 1),
            None,
        )

    total_questions = len(questions)
    if next_q_obj is not None:
        state_meta["current_idx"] = next_q_obj.idx
        state_meta["total_followups"] = total_followups
        state_meta["num_questions"] = total_questions
        interview.settings_json = state_meta
        done = False
        asked_count = next_q_obj.idx
    else:
        state_meta["current_idx"] = current_idx
        state_meta["total_followups"] = total_followups
        state_meta["num_questions"] = total_questions
        interview.settings_json = state_meta
        interview.status = "scoring"
        interview.ended_at = datetime.now(timezone.utc)
        done = True
        asked_count = total_questions

    db.add(
        AuditEvent(
            user_id=user_id,
            event="answer_submitted",
            meta_json={"interview_id": interview.id, "question_idx": target_q.idx, "done": done},
        )
    )
    db.commit()

    feedback = (
        LiveFeedback(
            clarity=clarity,
            depth=depth,
            relevance=relevance,
            strengths=strengths,
            weaknesses=weaknesses,
        )
        if settings.show_live_feedback
        else None
    )

    return AnswerSubmitResponse(
        done=done,
        next_question=_to_question_out(next_q_obj) if next_q_obj is not None else None,
        progress=InterviewProgress(asked=asked_count, total=total_questions),
        feedback=feedback,
    )


def get_interview_status(
    db: Session, *, interview_id: str, user_id: str
) -> InterviewStatusResponse:
    """Return full persisted status, questions, and progress for an interview."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")

    questions = sorted(interview.questions, key=lambda q: q.idx)
    current_idx = int((interview.settings_json or {}).get("current_idx", 1))
    current_q = next((q for q in questions if q.idx == current_idx and not q.answers), None)
    answered_count = sum(1 for q in questions if q.answers)
    asked = current_q.idx if current_q is not None else answered_count

    return InterviewStatusResponse(
        interview_id=interview.id,
        role=interview.role,
        level=interview.level,
        mode=interview.mode,
        status=interview.status,
        progress=InterviewProgress(asked=asked, total=len(questions)),
        current_question=_to_question_out(current_q) if current_q is not None else None,
        questions=[_to_question_out(q) for q in questions],
        started_at=interview.started_at,
        ended_at=interview.ended_at,
    )


def finish_interview(db: Session, *, interview_id: str, user_id: str) -> Interview:
    """End an interview early and mark it ready for reporting."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != user_id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")

    if interview.status not in ("done", "scoring"):
        interview.status = "scoring"
        interview.ended_at = datetime.now(timezone.utc)
        db.add(
            AuditEvent(
                user_id=user_id,
                event="interview_finished",
                meta_json={"interview_id": interview.id},
            )
        )
        db.commit()
        db.refresh(interview)
    return interview
