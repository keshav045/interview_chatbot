"""
Automated unit tests for CodeMentor AI Backend and Evaluation components.
"""

import pytest
from fastapi.testclient import TestClient
from backend.main import app
from evaluation.code_executor import run_tests

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "available_models" in data

def test_models_list():
    res = client.get("/models")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data
    assert "lora" in data["models"]
    assert "base" in data["models"]

def test_chat():
    payload = {
        "model": "lora",
        "question": "Explain Python decorators with an example.",
        "max_new_tokens": 150,
        "temperature": 0.2
    }
    res = client.post("/chat", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["model"] == "lora"
    assert len(data["answer"]) > 10
    assert "latency_ms" in data

def test_compare():
    payload = {
        "question": "What is the time complexity of binary search?",
        "models": ["base", "lora"],
        "max_new_tokens": 100,
        "temperature": 0.1
    }
    res = client.post("/compare", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert len(data["results"]) == 2

def test_metrics():
    res = client.get("/metrics")
    assert res.status_code == 200
    data = res.json()
    assert "columns" in data
    assert "rows" in data
    assert len(data["rows"]) > 0

def test_interview_turn():
    payload = {
        "category": "Python",
        "difficulty": "Intermediate",
        "question": "What is GIL?",
        "user_response": "The GIL is a mutex in CPython that prevents true multi-threaded CPU concurrency."
    }
    res = client.post("/interview", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["feedback"] is not None
    assert data["sample_answer"] is not None

def test_livekit_token():
    res = client.get("/livekit/token?room=unit-test-room&identity=candidate_test")
    assert res.status_code == 200
    data = res.json()
    assert "token" in data
    assert data["room"] == "unit-test-room"
    assert data["identity"] == "candidate_test"
    assert len(data["token"]) > 20

def test_v1_chat_completions():
    payload = {
        "model": "lora",
        "messages": [{"role": "user", "content": "Explain what a binary search tree is in one sentence."}],
        "max_tokens": 100
    }
    res = client.post("/v1/chat/completions", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) > 0
    assert "content" in data["choices"][0]["message"]

def test_code_executor_passing():
    code = "def solution(a, b):\n    return a * b\n"
    test_asserts = "assert solution(3, 4) == 12\nassert solution(-1, 5) == -5\n"
    assert run_tests(code, test_asserts) is True

def test_code_executor_failing():
    code = "def solution(a, b):\n    return a + b\n" # bug: addition instead of multiplication
    test_asserts = "assert solution(3, 4) == 12\n"
    assert run_tests(code, test_asserts) is False

