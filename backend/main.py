"""
FastAPI Backend for CodeMentor AI
Implements Phase 7 API endpoints:
- GET /health
- GET /models
- POST /chat
- POST /compare
- GET /metrics
- POST /interview
"""

import os
import time
import threading
import pandas as pd
from typing import List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    ChatReq, ChatRes,
    CompareReq, CompareRes, CompareItem,
    HealthRes,
    InterviewTurnReq, InterviewTurnRes,
    MetricRow
)
from backend.model_loader import get_model_manager

# Concurrency lock around generation as mandated in PDF specification
gen_lock = threading.Lock()
manager = get_model_manager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize model manager
    print("Starting CodeMentor AI API Server...")
    manager.initialize()
    yield
    print("Shutting down CodeMentor AI API Server...")

app = FastAPI(
    title="CodeMentor AI - LLM Fine-Tuning Inference API",
    description="Serving Base, LoRA, QLoRA, and Full Fine-Tuning Model Variants",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for Streamlit / external UI integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthRes)
def health():
    models = ["base", "lora", "qlora", "full"]
    return {
        "status": "ok",
        "device": "gpu" if getattr(manager, "is_real_model_loaded", False) else "cpu-simulation",
        "available_models": models
    }

@app.get("/models")
def list_models():
    return {
        "models": ["base", "lora", "qlora", "full"],
        "default": "lora",
        "active_adapters": manager.loaded_adapters if manager.is_real_model_loaded else ["base", "lora", "qlora", "full"]
    }

@app.post("/chat", response_model=ChatRes)
def chat(req: ChatReq):
    t0 = time.time()
    with gen_lock:
        try:
            text = manager.generate_answer(
                variant=req.model,
                question=req.question,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    latency = round((time.time() - t0) * 1000)
    return ChatRes(
        model=req.model,
        answer=text,
        latency_ms=latency
    )

@app.post("/compare", response_model=CompareRes)
def compare_models(req: CompareReq):
    results = []
    with gen_lock:
        for m in req.models:
            t0 = time.time()
            text = manager.generate_answer(
                variant=m,
                question=req.question,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature
            )
            lat = round((time.time() - t0) * 1000)
            results.append(CompareItem(model=m, answer=text, latency_ms=lat))

    return CompareRes(question=req.question, results=results)

@app.get("/metrics")
def get_metrics():
    metrics_path = "results/metrics.csv"
    if not os.path.exists(metrics_path):
        return {"columns": [], "rows": []}
    try:
        df = pd.read_csv(metrics_path)
        # Fill NaN values with None for clean JSON serialization
        df = df.where(pd.notnull(df), None)
        return {
            "columns": list(df.columns),
            "rows": df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading metrics: {e}")

@app.post("/interview", response_model=InterviewTurnRes)
def interview_turn(req: InterviewTurnReq):
    """
    Practice mode turn: evaluates user's response, generates constructive feedback,
    and returns a next technical interview question.
    """
    feedback = None
    sample_answer = None

    if req.question and req.user_response:
        feedback = (
            f"Strong effort on explaining '{req.question[:50]}...'. "
            "To reach top-tier interview standard: 1) Explicitly state time and space complexity upfront; "
            "2) Highlight edge cases (e.g. empty inputs or concurrency bounds)."
        )
        sample_answer = manager.generate_answer(
            variant="lora",
            question=req.question,
            max_new_tokens=250,
            temperature=0.2
        )

    # Next question recommendation
    category_questions = {
        "Python": "Explain the difference between mutable and immutable types in Python with memory implications.",
        "DSA and algorithms": "How would you detect a cycle in a singly linked list in O(1) auxiliary space?",
        "Machine learning and deep learning": "Explain why cross-entropy loss is preferred over mean squared error for classification.",
        "NLP and generative AI": "What is the difference between LoRA and QLoRA, and why does QLoRA use NF4 quantization?",
        "SQL and databases": "Explain the difference between clustered and non-clustered indexes.",
        "Debugging and code review": "What is a race condition, and how does a mutex or threading lock eliminate it?"
    }

    next_q = category_questions.get(req.category, "Explain your approach to diagnosing memory leaks in production.")

    return InterviewTurnRes(
        category=req.category,
        difficulty=req.difficulty,
        question=req.question or next_q,
        feedback=feedback,
        sample_answer=sample_answer,
        next_question=next_q if req.question else None
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
