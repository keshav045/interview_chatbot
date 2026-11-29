"""Interview creation, answer submission, history, and deletion endpoints."""

import inspect
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.core.rate_limit import get_llm_limit, get_upload_limit, limiter
from app.core.timing import stage_timer
from app.db.models import Answer, AuditEvent, Interview, Report, Score, User
from app.db.session import create_db_engine, create_session_factory
from app.deps import get_app_settings, get_current_user, get_db_session
from app.llm.base import LLMError, PrivacyViolationError
from app.llm.router import build_llm_router
from app.schemas.audio import AudioTranscriptResponse
from app.schemas.interview import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    InterviewCreateRequest,
    InterviewCreateResponse,
    InterviewFinishResponse,
    InterviewHistoryItem,
    InterviewHistoryResponse,
    InterviewStatusResponse,
)
from app.services.interview_engine import (
    create_interview_session,
    finish_interview,
    get_interview_status,
    submit_answer,
)
from app.services.judge import judge_answer_full_detailed
from app.services.report_builder import build_and_store_report
from app.services.role_loader import load_role_profile
from app.services.stt import (
    compute_metrics_from_transcription,
    convert_to_16khz_mono_wav,
    transcribe_with_faster_whisper,
    validate_and_store_audio,
)
from app.services.tts import TTSUnavailableError, synthesize_question_audio

router = APIRouter(prefix="/interviews", tags=["interviews"])


def _run_background_post_answer(
    interview_id: str, settings: Settings, done: bool, question_id: str | None = None
) -> None:
    """Refine provisional scores with multi-run judge median and build report when done."""
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    db = factory()
    try:
        interview = db.get(Interview, interview_id)
        if interview is None:
            return
        provider = build_llm_router(settings, role="judge")
        try:
            role_prof = load_role_profile(interview.role)
            comp_topics = {c.name: c.topics for c in role_prof.competencies}
        except AppError:
            comp_topics = {}

        target_questions = (
            [q for q in interview.questions if q.id == question_id]
            if question_id is not None
            else list(interview.questions)
        )
        for q in target_questions:
            if not q.answers:
                continue
            ans: Answer = q.answers[-1]
            if ans.score is not None and ans.score.run_count >= settings.judge_runs:
                continue
            topics = comp_topics.get(q.competency, [q.competency])
            excerpt = f"Referenced item: {q.resume_ref}" if q.resume_ref else ""
            with stage_timer(
                "judge",
                interview_id=interview_id,
                question_idx=q.idx,
                provider=provider.provider_name,
                model=settings.resolve_role_model("judge"),
            ):
                eval_res = judge_answer_full_detailed(
                    question_text=q.text,
                    answer_text=ans.text,
                    expected_topics=topics,
                    resume_excerpt=excerpt,
                    provider=provider,
                    settings=settings,
                )
            if ans.score is None:
                db.add(
                    Score(
                        answer_id=ans.id,
                        clarity=eval_res.clarity,
                        depth=eval_res.depth,
                        relevance=eval_res.relevance,
                        confidence=None,
                        evidence_json=eval_res.evidence,
                        strengths=eval_res.strengths,
                        weaknesses=eval_res.weaknesses,
                        judge_provider=eval_res.judge_provider,
                        judge_model=eval_res.judge_model,
                        prompt_version=eval_res.prompt_version,
                        run_count=eval_res.run_count,
                        flags_json=eval_res.flags,
                    )
                )
            else:
                ans.score.clarity = eval_res.clarity
                ans.score.depth = eval_res.depth
                ans.score.relevance = eval_res.relevance
                ans.score.evidence_json = eval_res.evidence
                ans.score.strengths = eval_res.strengths
                ans.score.weaknesses = eval_res.weaknesses
                ans.score.judge_provider = eval_res.judge_provider
                ans.score.judge_model = eval_res.judge_model
                ans.score.prompt_version = eval_res.prompt_version
                ans.score.run_count = eval_res.run_count
                ans.score.flags_json = eval_res.flags
        db.commit()

        if done:
            build_and_store_report(
                db,
                interview_id=interview_id,
                settings=settings,
                provider=provider,
            )
    except LLMError:
        db.rollback()
        failed_iv = db.get(Interview, interview_id)
        if failed_iv is not None:
            failed_iv.status = "failed"
            db.commit()
    finally:
        db.close()
        engine.dispose()


@router.post("", response_model=InterviewCreateResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(get_llm_limit)
def create_interview(
    request: Request,
    body: InterviewCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> InterviewCreateResponse:
    """Create an interview session, plan tailored questions, and return the first question."""
    del request
    provider = build_llm_router(settings, role="interviewer")
    return create_interview_session(
        db,
        user_id=current_user.id,
        body=body,
        provider=provider,
        settings=settings,
    )


@router.post("/{interview_id}/answers", response_model=AnswerSubmitResponse)
@limiter.limit(get_llm_limit)
def post_answer(
    request: Request,
    interview_id: str,
    body: AnswerSubmitRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> AnswerSubmitResponse:
    """Submit a candidate answer and receive next question, follow-up, or completion flag."""
    del request
    provider = build_llm_router(settings, role="judge")
    interviewer_provider = build_llm_router(settings, role="interviewer")
    resp = submit_answer(
        db,
        interview_id=interview_id,
        user_id=current_user.id,
        body=body,
        provider=provider,
        settings=settings,
        interviewer_provider=interviewer_provider,
    )
    background_tasks.add_task(
        _run_background_post_answer, interview_id, settings, resp.done, body.question_id
    )
    return resp


@router.post("/{interview_id}/audio", response_model=AudioTranscriptResponse)
@limiter.limit(get_upload_limit)
async def upload_audio_answer(
    request: Request,
    interview_id: str,
    question_id: str = Form(...),
    keep_audio: bool = Form(default=False),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> AudioTranscriptResponse:
    """Transcribe spoken answer, compute delivery metrics, and store pending metadata."""
    del request
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    if interview.status != "active":
        raise AppError(409, "INTERVIEW_NOT_ACTIVE", "Interview is not active.")

    target_q = next((q for q in interview.questions if q.id == question_id), None)
    if target_q is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found in this interview.")

    with stage_timer("upload", interview_id=interview_id, question_idx=target_q.idx):
        raw_bytes = await file.read()
        stored_path = validate_and_store_audio(
            file.filename or "answer.webm",
            raw_bytes,
            keep_audio=keep_audio,
            settings=settings,
        )
    wav_path = stored_path.with_suffix(".16k.wav")
    retained_path: str | None = str(stored_path) if keep_audio else None

    try:
        with stage_timer("convert", interview_id=interview_id, question_idx=target_q.idx):
            duration_s = convert_to_16khz_mono_wav(stored_path, wav_path)
        with stage_timer(
            "stt",
            interview_id=interview_id,
            question_idx=target_q.idx,
            model=settings.stt_model,
        ):
            resume_skills: list[str] = []
            if interview.resume is not None and isinstance(interview.resume.profile_json, dict):
                raw_skills = interview.resume.profile_json.get("skills", [])
                if isinstance(raw_skills, list):
                    resume_skills = [str(s) for s in raw_skills]
            role_topics: list[str] = []
            try:
                rp = load_role_profile(interview.role)
                role_topics = [topic for comp in rp.competencies for topic in comp.topics]
            except AppError:
                role_topics = []

            if "resume_skills" in inspect.signature(transcribe_with_faster_whisper).parameters:
                tx = transcribe_with_faster_whisper(
                    wav_path,
                    duration_s,
                    settings=settings,
                    resume_skills=resume_skills,
                    role_topics=role_topics,
                )
            else:
                tx = transcribe_with_faster_whisper(wav_path, duration_s, settings=settings)
            metrics = compute_metrics_from_transcription(tx)
    except AppError:
        stored_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        raise
    except Exception:
        stored_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        return AudioTranscriptResponse(
            question_id=question_id,
            transcript="",
            delivery_metrics=None,
            stt_engine="unavailable",
            audio_retained=False,
            fallback_to_text=True,
            message="Local speech-to-text is unavailable; please type your answer instead.",
        )
    finally:
        wav_path.unlink(missing_ok=True)
        if not keep_audio:
            stored_path.unlink(missing_ok=True)

    meta = dict(interview.settings_json or {})
    pending = dict(meta.get("pending_audio") or {})
    pending[question_id] = {
        "delivery_json": metrics.model_dump(),
        "confidence_score": metrics.confidence_score,
        "audio_path": retained_path,
        "duration_s": metrics.duration_s,
    }
    meta["pending_audio"] = pending
    interview.settings_json = meta
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="audio_transcribed",
            meta_json={
                "interview_id": interview_id,
                "question_id": question_id,
                "audio_retained": keep_audio,
            },
        )
    )
    db.commit()

    return AudioTranscriptResponse(
        question_id=question_id,
        transcript=tx.text,
        delivery_metrics=metrics,
        stt_engine=tx.engine,
        language=tx.language,
        real_time_factor=tx.real_time_factor,
        audio_retained=keep_audio,
        fallback_to_text=False,
    )


@router.get(
    "/{interview_id}/questions/{question_id}/audio",
    responses={200: {"content": {"audio/wav": {}}}},
)
def get_question_audio(
    interview_id: str,
    question_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    """Synthesize and disk-cache question WAV audio via local Piper or report 503 fallback."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")
    target_q = next((q for q in interview.questions if q.id == question_id), None)
    if target_q is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found in this interview.")

    try:
        wav_path, cache_hit = synthesize_question_audio(target_q.text, settings=settings)
    except (TTSUnavailableError, PrivacyViolationError) as exc:
        raise AppError(503, "TTS_UNAVAILABLE", str(exc)) from exc

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=f"question_{target_q.idx}.wav",
        headers={
            "X-TTS-Cache": "hit" if cache_hit else "miss",
            "X-TTS-Engine": settings.tts_engine,
        },
    )


@router.post("/{interview_id}/finish", response_model=InterviewFinishResponse)
def finish_early(
    interview_id: str,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> InterviewFinishResponse:
    """End an interview early and mark it finished."""
    interview = finish_interview(db, interview_id=interview_id, user_id=current_user.id)
    background_tasks.add_task(_run_background_post_answer, interview_id, settings, True)
    return InterviewFinishResponse(interview_id=interview.id, status=interview.status)


@router.get("/{interview_id}", response_model=InterviewStatusResponse)
def get_interview(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> InterviewStatusResponse:
    """Fetch persisted interview status, questions, and progress."""
    return get_interview_status(db, interview_id=interview_id, user_id=current_user.id)


@router.get("", response_model=InterviewHistoryResponse)
def list_interviews(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> InterviewHistoryResponse:
    """List paginated interview history for the authenticated user."""
    total = int(
        db.scalar(
            select(func.count()).select_from(Interview).where(Interview.user_id == current_user.id)
        )
        or 0
    )
    rows = list(
        db.scalars(
            select(Interview)
            .where(Interview.user_id == current_user.id)
            .order_by(Interview.started_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    )
    items: list[InterviewHistoryItem] = []
    for iv in rows:
        report = db.scalar(select(Report).where(Report.interview_id == iv.id))
        items.append(
            InterviewHistoryItem(
                interview_id=iv.id,
                role=iv.role,
                level=iv.level,
                mode=iv.mode,
                status=iv.status,
                overall_score=report.overall_score if report is not None else None,
                started_at=iv.started_at,
                ended_at=iv.ended_at,
            )
        )
    return InterviewHistoryResponse(items=items, total=total, page=page, page_size=page_size)


@router.delete("/{interview_id}")
def delete_interview(
    interview_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> dict[str, object]:
    """Delete an interview and cascade-remove its questions, answers, scores, and report."""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise AppError(404, "INTERVIEW_NOT_FOUND", "Interview not found.")
    if interview.user_id != current_user.id:
        raise AppError(403, "FORBIDDEN", "You do not have access to this interview.")

    for q in interview.questions:
        for ans in q.answers:
            if ans.audio_path:
                Path(ans.audio_path).unlink(missing_ok=True)
    if interview.report and interview.report.pdf_path:
        Path(interview.report.pdf_path).unlink(missing_ok=True)

    db.delete(interview)
    db.add(
        AuditEvent(
            user_id=current_user.id,
            event="interview_deleted",
            meta_json={"interview_id": interview_id},
        )
    )
    db.commit()
    return {"deleted": True, "interview_id": interview_id}
