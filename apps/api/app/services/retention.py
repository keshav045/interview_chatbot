"""Daily retention purge job removing expired resumes, recordings, reports, and guest sessions."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.models import AuditEvent, Interview, Resume, User
from app.db.session import create_db_engine, create_session_factory

_logger = get_logger("app.retention")


def _unlink_file(path_str: str | None) -> int:
    if not path_str:
        return 0
    path = Path(path_str)
    if path.exists():
        path.unlink(missing_ok=True)
        return 1
    return 0


def purge_expired_data(
    db: Session,
    *,
    retention_days: int,
    now: datetime | None = None,
) -> dict[str, int]:
    """Delete expired resumes, old guest interviews/reports, and associated artifacts."""
    current = now or datetime.now(timezone.utc)
    cutoff = current - timedelta(days=retention_days)

    deleted_resumes = 0
    deleted_interviews = 0
    deleted_files = 0
    deleted_guests = 0

    expired_resumes = list(
        db.scalars(select(Resume).where(Resume.delete_after <= current))
    )
    expired_resume_ids = {r.id for r in expired_resumes}

    # First delete expired interviews (older than retention window or tied to expired resumes)
    old_interviews = list(
        db.scalars(select(Interview).where(Interview.started_at <= cutoff))
    )
    seen_iv_ids: set[str] = set()
    candidates = list(old_interviews)
    if expired_resume_ids:
        linked_ivs = list(
            db.scalars(select(Interview).where(Interview.resume_id.in_(expired_resume_ids)))
        )
        candidates.extend(linked_ivs)

    for iv in candidates:
        if iv.id in seen_iv_ids:
            continue
        seen_iv_ids.add(iv.id)
        for q in iv.questions:
            for ans in q.answers:
                deleted_files += _unlink_file(ans.audio_path)
        if iv.report and iv.report.pdf_path:
            deleted_files += _unlink_file(iv.report.pdf_path)
        db.delete(iv)
        deleted_interviews += 1

    for res in expired_resumes:
        deleted_files += _unlink_file(res.file_path)
        db.delete(res)
        deleted_resumes += 1

    db.flush()

    expired_guests = list(
        db.scalars(
            select(User).where(User.is_guest.is_(True), User.created_at <= cutoff)
        )
    )
    for guest in expired_guests:
        if not guest.resumes and not guest.interviews:
            db.delete(guest)
            deleted_guests += 1

    summary = {
        "deleted_resumes": deleted_resumes,
        "deleted_interviews": deleted_interviews,
        "deleted_files": deleted_files,
        "deleted_guests": deleted_guests,
    }
    if any(v > 0 for v in summary.values()):
        _logger.info("retention_purge_completed", **summary)
    db.commit()
    return summary


def run_retention_job(settings: Settings | None = None) -> dict[str, int]:
    """Execute the retention purge against the configured database."""
    cfg = settings or get_settings()
    engine = create_db_engine(cfg)
    factory = create_session_factory(engine)
    db = factory()
    try:
        return purge_expired_data(db, retention_days=cfg.retention_days)
    finally:
        db.close()
        engine.dispose()


def record_retention_audit(db: Session, user_id: str, meta: dict[str, int]) -> None:
    """Record a metadata-only retention audit entry when invoked interactively."""
    db.add(AuditEvent(user_id=user_id, event="retention_purge", meta_json=meta))
    db.commit()


if __name__ == "__main__":
    result = run_retention_job()
    print(json.dumps(result))
