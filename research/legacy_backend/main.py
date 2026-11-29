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
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.model_loader import get_model_manager
from backend.schemas import (
    ChatReq,
    ChatRes,
    CompareItem,
    CompareReq,
    CompareRes,
    HealthRes,
    InterviewTurnReq,
    InterviewTurnRes,
)
from backend.settings import get_settings

try:
    from livekit.api import AccessToken, VideoGrants
    LIVEKIT_AVAILABLE = True
except ImportError:
    LIVEKIT_AVAILABLE = False

# Concurrency lock around generation as mandated in PDF specification
gen_lock = threading.Lock()
settings = get_settings()
manager = get_model_manager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Validate runtime config and initialize model manager
    get_settings().validate_runtime()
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

# Enable CORS from configured allow-list (defaults to Vite dev origin in dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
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

@app.get("/livekit/token")
def get_livekit_token(room: str = "interview-room", identity: str = "candidate_1"):
    """
    Issues a signed LiveKit WebRTC Access Token for 1:1 voice room connection.
    """
    if not LIVEKIT_AVAILABLE:
        raise HTTPException(status_code=500, detail="livekit-api package not installed")
    try:
        api_key, api_secret, livekit_url = get_settings().resolve_livekit_credentials()
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err)) from err

    token = AccessToken(api_key, api_secret)
    token.with_grants(VideoGrants(room_join=True, room=room))
    token.with_identity(identity)
    jwt_token = token.to_jwt()

    return {
        "token": jwt_token,
        "room": room,
        "identity": identity,
        "server_url": livekit_url
    }

@app.post("/v1/chat/completions")
def openai_chat_completions(req: dict[str, Any]):
    """
    OpenAI-compatible chat completions endpoint.
    Allows LiveKit Agents and standard LLM clients to query the fine-tuned LoRA model directly.
    """
    model_name = req.get("model", "lora").lower()
    variant = "lora" if "lora" in model_name else "qlora" if "qlora" in model_name else "base" if "base" in model_name else "lora"

    messages = req.get("messages", [])
    max_tokens = int(req.get("max_tokens", req.get("max_new_tokens", 250)))
    temperature = float(req.get("temperature", 0.2))

    with gen_lock:
        answer = manager.generate_answer(
            variant=variant,
            messages=messages,
            max_new_tokens=max_tokens,
            temperature=temperature
        )

    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": variant,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": answer
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": len(answer.split()),
            "total_tokens": 50 + len(answer.split())
        }
    }

@app.post("/chat", response_model=ChatRes)
def chat(req: ChatReq):
    t0 = time.time()
    with gen_lock:
        try:
            text = manager.generate_answer(
                variant=req.model,
                question=req.question,
                messages=req.messages,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}") from e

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
        raise HTTPException(status_code=500, detail=f"Error reading metrics: {e}") from e

# Preloaded interview question bank from dataset
QUESTION_BANK = {}
def load_question_bank():
    global QUESTION_BANK
    candidates = ["dataset/processed/test.jsonl", "dataset/processed/train.jsonl"]
    for path in candidates:
        if os.path.exists(path):
            try:
                df = pd.read_json(path, lines=True)
                for cat, group in df.groupby("category"):
                    if cat not in QUESTION_BANK:
                        QUESTION_BANK[cat] = []
                    QUESTION_BANK[cat].extend(group["instruction"].dropna().tolist())
            except Exception:
                pass

load_question_bank()

@app.post("/interview", response_model=InterviewTurnRes)
def interview_turn(req: InterviewTurnReq):
    """
    Practice mode turn: evaluates user's response, generates constructive feedback,
    and returns a next technical interview question.
    """
    import random

    # Default fallback questions if dataset bank is empty
    default_cat_questions = {
        "Python": [
            "Explain Python decorators and show a working example with @functools.wraps.",
            "Explain the difference between mutable and immutable types in Python with memory implications.",
            "How does Python's GIL impact multithreading and how do you achieve true CPU parallelism?",
            "Explain how generator functions work and why they optimize memory usage."
        ],
        "DSA and algorithms": [
            "How would you detect a cycle in a singly linked list in O(1) auxiliary space?",
            "Explain the Two Sum problem and compare the O(N^2) brute-force with the O(N) hash map approach.",
            "How does quicksort partition work and what is its worst-case time complexity?",
            "Explain the difference between Breadth-First Search (BFS) and Depth-First Search (DFS) in graph traversal."
        ],
        "Machine learning and deep learning": [
            "Explain why cross-entropy loss is preferred over mean squared error for classification.",
            "What is the vanishing gradient problem and how do ReLU and residual connections mitigate it?",
            "Explain the difference between L1 (Lasso) and L2 (Ridge) regularization."
        ],
        "NLP and generative AI": [
            "What is the architectural difference between LoRA and QLoRA, and why does QLoRA use NF4 quantization?",
            "Explain the Self-Attention mechanism in the Transformer architecture.",
            "What is catastrophic forgetting during LLM fine-tuning and how do parameter-efficient methods prevent it?"
        ],
        "SQL and databases": [
            "Explain the difference between clustered and non-clustered indexes in relational databases.",
            "What are ACID properties in database transactions and how is isolation implemented?",
            "When would you use an INNER JOIN vs a LEFT JOIN, and how do they impact query execution?"
        ],
        "Debugging and code review": [
            "What is a race condition, and how does a mutex or threading lock eliminate it?",
            "How do you profile and diagnose memory leaks in a Python service in production?",
            "What is the difference between a process and a thread from an OS memory perspective?"
        ]
    }

    pool = QUESTION_BANK.get(req.category, default_cat_questions.get(req.category, default_cat_questions["Python"]))
    if not pool:
        pool = default_cat_questions["Python"]

    feedback = None
    sample_answer = None

    if req.question and req.user_response:
        resp_lower = req.user_response.lower()
        has_complexity = any(term in resp_lower for term in ["o(", "complexity", "time:", "space:", "big o", "o(n", "o(1)"])
        has_edge_cases = any(term in resp_lower for term in ["edge case", "empty", "null", "none", "boundary", "zero", "overflow"])
        has_code = "```" in req.user_response or "def " in req.user_response or "return" in req.user_response or "for " in req.user_response

        strengths = []
        improvements = []

        if len(req.user_response.strip().split()) > 25:
            strengths.append("Thorough conceptual explanation")
        if has_complexity:
            strengths.append("Clear Big-O complexity consideration")
        else:
            improvements.append("Explicitly state runtime (time) and memory (space) Big-O complexities upfront")

        if has_edge_cases:
            strengths.append("Proactively highlighted edge cases and boundary conditions")
        else:
            improvements.append("Mention potential edge cases (e.g. empty inputs, null values, or large datasets)")

        if not has_code and ("code" in req.question.lower() or "implement" in req.question.lower()):
            improvements.append("Include a concise, working code snippet to demonstrate implementation mastery")

        score = 5
        if not has_complexity:
            score -= 1
        if not has_edge_cases:
            score -= 1
        if len(req.user_response.strip().split()) < 20:
            score -= 1
        score = max(score, 2)

        verdict = "Strong Hire (Exemplary)" if score >= 4 else "Lean Hire (Good Foundation)" if score == 3 else "Needs Improvement"

        feedback_parts = [
            f"### Interview Evaluation: {score}/5 — **{verdict}**",
            f"**Candidate Strengths:** {', '.join(strengths) if strengths else 'Addresses the core topic directly.'}",
        ]
        if improvements:
            feedback_parts.append(
                "**Areas to Elevate to Senior Standard:**\n"
                + "\n".join(f"- {imp}" for imp in improvements)
            )
        else:
            feedback_parts.append("**Areas to Elevate:** Excellent senior-level response covering both theoretical depth and practical constraints.")

        feedback = "\n\n".join(feedback_parts)

        # Generate reference answer from fine-tuned LoRA model
        with gen_lock:
            sample_answer = manager.generate_answer(
                variant="lora",
                question=req.question,
                max_new_tokens=300,
                temperature=0.2
            )

    # Pick a fresh next question distinct from current
    available_next = [q for q in pool if q != req.question]
    next_q = random.choice(available_next) if available_next else pool[0]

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
    cfg = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=not cfg.is_prod,
    )

