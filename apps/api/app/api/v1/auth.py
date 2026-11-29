"""Authentication endpoints: register, login, and short-lived guest mode."""

import uuid

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.db.models import AuditEvent, User
from app.deps import get_app_settings, get_db_session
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


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(
    body: AuthCredentialsRequest,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Create a password-protected candidate account and return a JWT."""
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
def login(
    body: AuthCredentialsRequest,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Verify credentials and return a JWT access token."""
    email_norm = body.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email_norm))
    if user is None or user.is_guest or not verify_password(body.password, user.password_hash):
        raise AppError(401, "INVALID_CREDENTIALS", "Invalid email or password.")

    db.add(AuditEvent(user_id=user.id, event="auth_login", meta_json={}))
    db.commit()
    token = create_access_token(user.id, is_guest=False, settings=settings)
    return TokenResponse(access_token=token, user_id=user.id, is_guest=False)


@router.post("/guest", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def create_guest_session(
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Issue a short-lived guest account and JWT for demo mode."""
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
