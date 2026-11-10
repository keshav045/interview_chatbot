"""
Pydantic Request & Response Schemas for CodeMentor AI Backend
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class ChatReq(BaseModel):
    model: str = Field("lora", pattern="^(base|lora|qlora|full)$", description="Model variant to query")
    question: Optional[str] = Field(None, min_length=1, max_length=4000, description="Technical interview question")
    messages: Optional[List[Dict[str, str]]] = Field(None, description="Multi-turn conversation history")
    max_new_tokens: int = Field(350, ge=16, le=800, description="Max generated tokens")
    temperature: float = Field(0.2, ge=0.0, le=1.0, description="Sampling temperature")

class ChatRes(BaseModel):
    model: str
    answer: str
    latency_ms: int

class CompareReq(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    models: List[str] = Field(default=["base", "lora", "qlora"], description="List of models to compare")
    max_new_tokens: int = Field(300, ge=16, le=600)
    temperature: float = Field(0.2, ge=0.0, le=1.0)

class CompareItem(BaseModel):
    model: str
    answer: str
    latency_ms: int

class CompareRes(BaseModel):
    question: str
    results: List[CompareItem]

class HealthRes(BaseModel):
    status: str
    device: str
    available_models: List[str]

class InterviewTurnReq(BaseModel):
    category: str = Field("Python", description="Interview topic category")
    difficulty: str = Field("Intermediate", description="Beginner, Intermediate, or Advanced")
    question: Optional[str] = Field(None, description="Previous question or empty to request a new one")
    user_response: Optional[str] = Field(None, description="User's verbal or written answer")

class InterviewTurnRes(BaseModel):
    category: str
    difficulty: str
    question: str
    feedback: Optional[str] = None
    sample_answer: Optional[str] = None
    next_question: Optional[str] = None

class MetricRow(BaseModel):
    model: str
    method: str
    seed: Optional[int] = None
    lr: Optional[float] = None
    train_time_sec: Optional[float] = None
    peak_gpu_gb: Optional[float] = None
    val_loss: Optional[float] = None
    code_pass_rate: Optional[float] = None
    human_score: Optional[float] = None
    forgetting_delta: Optional[float] = None
    latency_ms_unmerged: Optional[float] = None
    latency_ms_merged: Optional[float] = None
    artifact_mb: Optional[float] = None

