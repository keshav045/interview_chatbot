"""Password hashing (Argon2) and JWT token issuance/verification helpers."""

from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from app.config import Settings, get_settings
from app.core.errors import AppError

_password_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2."""
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _password_hasher.verify(password_hash, password)
    except VerifyMismatchError:
        return False


def create_access_token(
    user_id: str,
    *,
    is_guest: bool = False,
    settings: Settings | None = None,
) -> str:
    """Issue a signed JWT with short expiration for authenticated or guest users."""
    cfg = settings or get_settings()
    secret = cfg.resolve_jwt_secret()
    now = datetime.now(timezone.utc)
    ttl = timedelta(minutes=min(cfg.jwt_expire_minutes, 180) if is_guest else cfg.jwt_expire_minutes)
    payload = {
        "sub": user_id,
        "is_guest": is_guest,
        "iat": int(now.timestamp()),
        "exp": int((now + ttl).timestamp()),
    }
    return str(jwt.encode(payload, secret, algorithm=cfg.jwt_algorithm))


def decode_access_token(token: str, *, settings: Settings | None = None) -> dict[str, object]:
    """Decode and validate a Bearer JWT; raise AppError(401) if invalid or expired."""
    cfg = settings or get_settings()
    secret = cfg.resolve_jwt_secret()
    try:
        decoded = jwt.decode(token, secret, algorithms=[cfg.jwt_algorithm])
        if not isinstance(decoded, dict) or not decoded.get("sub"):
            raise AppError(401, "UNAUTHORIZED", "Invalid authentication token.")
        return decoded
    except jwt.PyJWTError as exc:
        raise AppError(401, "UNAUTHORIZED", "Invalid or expired authentication token.") from exc
