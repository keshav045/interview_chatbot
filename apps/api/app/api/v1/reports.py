"""Report JSON and PDF download router (implemented in Phase 7)."""

from fastapi import APIRouter

router = APIRouter(prefix="/interviews", tags=["reports"])
