"""Pydantic schemas for resume extraction and upload responses (Appendix A)."""

from typing import Optional

from pydantic import BaseModel, Field


class Project(BaseModel):
    """Structured project entry extracted from a candidate resume."""

    name: str
    summary: str = ""
    tech: list[str] = []
    impact: Optional[str] = None


class Experience(BaseModel):
    """Structured work experience entry extracted from a candidate resume."""

    company: str
    title: str
    start: Optional[str] = None
    end: Optional[str] = None
    highlights: list[str] = []


class ResumeProfile(BaseModel):
    """Canonical structured candidate profile (Appendix A)."""

    full_name: Optional[str] = None
    headline: Optional[str] = None
    years_experience: Optional[float] = None
    skills: list[str] = []
    projects: list[Project] = []
    experience: list[Experience] = []
    education: list[str] = []
    certifications: list[str] = []
    parse_confidence: float = Field(0.0, ge=0, le=1)


class ResumeDetailResponse(BaseModel):
    """API response returned after uploading or fetching a parsed resume."""

    resume_id: str
    filename: str
    profile: ResumeProfile
    parse_confidence: float = Field(0.0, ge=0, le=1)
    low_confidence_warning: Optional[str] = None
