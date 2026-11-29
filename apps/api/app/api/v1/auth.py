"""Authentication endpoints: register, login, and short-lived guest mode."""

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.core.rate_limit import get_auth_limit, limiter
from app.db.models import AuditEvent, User
from app.deps import get_app_settings, get_current_user, get_db_session
from app.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthCredentialsRequest(BaseModel):
    """Registration / login credentials payload."""

    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)


class TokenResponse(BaseModel):
    """JWT access token returned by all auth endpoints."""

    access_token: str
    token_type: str = "bearer"
    user_id: str
    is_guest: bool


class DeleteAccountResponse(BaseModel):
    """Confirmation payload after full candidate account & artifact deletion."""

    deleted: bool
    user_id: str
    deleted_files: int


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(get_auth_limit)
def register(
    request: Request,
    body: AuthCredentialsRequest,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Create a password-protected candidate account and return a JWT."""
    del request
    email_norm = body.email.strip().lower()
    if "@" not in email_norm:
        raise AppError(422, "INVALID_EMAIL", "A valid email address is required.")
    existing = db.scalar(select(User).where(User.email == email_norm))
    if existing is not None:
        raise AppError(409, "EMAIL_EXISTS", "An account with this email already exists.")

    user = User(
        email=email_norm,
        password_hash=hash_password(body.password),
        is_guest=False,
    )
    db.add(user)
    db.flush()
    db.add(AuditEvent(user_id=user.id, event="auth_register", meta_json={"is_guest": False}))
    db.commit()

    token = create_access_token(user.id, is_guest=False, settings=settings)
    return TokenResponse(access_token=token, user_id=user.id, is_guest=False)


@router.post("/login", response_model=TokenResponse)
@limiter.limit(get_auth_limit)
def login(
    request: Request,
    body: AuthCredentialsRequest,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Verify credentials and return a JWT access token."""
    del request
    email_norm = body.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email_norm))
    if user is None or user.is_guest or not verify_password(body.password, user.password_hash):
        raise AppError(401, "INVALID_CREDENTIALS", "Invalid email or password.")

    db.add(AuditEvent(user_id=user.id, event="auth_login", meta_json={}))
    db.commit()
    token = create_access_token(user.id, is_guest=False, settings=settings)
    return TokenResponse(access_token=token, user_id=user.id, is_guest=False)


@router.post("/guest", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(get_auth_limit)
def create_guest_session(
    request: Request,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Issue a short-lived guest account and JWT for demo mode."""
    del request
    guest_id = uuid.uuid4().hex
    user = User(
        email=f"guest-{guest_id}@guest.local",
        password_hash=hash_password(uuid.uuid4().hex),
        is_guest=True,
    )
    db.add(user)
    db.flush()
    db.add(AuditEvent(user_id=user.id, event="auth_guest", meta_json={"is_guest": True}))
    db.commit()

    token = create_access_token(user.id, is_guest=True, settings=settings)
    return TokenResponse(access_token=token, user_id=user.id, is_guest=True)


@router.delete("/account", response_model=DeleteAccountResponse)
def delete_account(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
) -> DeleteAccountResponse:
    """Delete the current user, uploaded resumes, audio recordings, reports, and history."""
    deleted_files = 0
    for resume in current_user.resumes:
        if resume.file_path:
            p = Path(resume.file_path)
            if p.exists():
                p.unlink(missing_ok=True)
                deleted_files += 1
    for interview in current_user.interviews:
        for question in interview.questions:
            for answer in question.answers:
                if answer.audio_path:
                    p = Path(answer.audio_path)
                    if p.exists():
                        p.unlink(missing_ok=True)
                        deleted_files += 1
        if interview.report and interview.report.pdf_path:
            p = Path(interview.report.pdf_path)
            if p.exists():
                p.unlink(missing_ok=True)
                deleted_files += 1

    uid = current_user.id
    db.delete(current_user)
    db.commit()
    return DeleteAccountResponse(deleted=True, user_id=uid, deleted_files=deleted_files)
