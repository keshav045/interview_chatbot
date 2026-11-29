"""Unit and integration tests for Addendum Phase 12 (Packages C & D: STT & Piper TTS)."""

import io
import socket
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.config import Settings
from app.llm.base import PrivacyViolationError
from app.main import create_app
from app.services.stt import (
    WordTiming,
    build_stt_domain_prompt,
    transcribe_with_faster_whisper,
)
from app.services.tts import get_tts_cache_path, get_tts_mode, synthesize_with_edge_tts


def _make_wav_bytes(duration_s: float = 0.6) -> bytes:
    buf = io.BytesIO()
    sr = 16000
    n_frames = int(duration_s * sr)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()


def _make_resume_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for idx, line in enumerate(
        [
            "Rohan Mehta",
            "Email: rohan.secret@example.com | Phone: +91-9876543210",
            "Skills: FastAPI, pgvector, LoRA, QLoRA, Kubernetes, Docker",
            "Projects: Scaled RAG retrieval with pgvector.",
            "Education: B.Tech CS",
        ]
    ):
        c.drawString(50, 750 - idx * 20, line)
    c.showPage()
    c.save()
    return buf.getvalue()


def test_stt_domain_vocab_built_from_skills_under_token_cap_without_pii() -> None:
    """initial_prompt and hotwords preserve resume skills + role topics and exclude all PII."""
    skills = [
        "FastAPI",
        "pgvector",
        "LoRA",
        "QLoRA",
        "Kubernetes",
        "rohan@example.com",
        "+91-9876543210",
        "https://private.example.org/cv",
        "Candidate Address 42 Street",
    ]
    topics = ["HNSW indexing", "FastAPI", "latency trade-offs"]
    prompt, hotwords = build_stt_domain_prompt(
        skills,
        topics,
        custom_prompt="Contact me at test@example.com or 9876543210 during interview.",
    )

    assert "FastAPI" in prompt
    assert "pgvector" in prompt
    assert "QLoRA" in prompt
    assert "HNSW indexing" in hotwords
    assert prompt.count("FastAPI") == 1  # case-insensitive dedup
    assert len(prompt.split()) < 200
    for leaked in ("rohan@example.com", "test@example.com", "9876543210", "private.example.org", "Address"):
        assert leaked not in prompt
        assert leaked not in hotwords


def test_stt_settings_defaults_and_transcribe_passes_domain_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """STT defaults to multilingual base/cpu/int8 and forwards initial_prompt + hotwords."""
    cfg = Settings(_env_file=None)
    assert cfg.stt_model == "base"
    assert cfg.stt_model != "base.en"
    assert cfg.stt_language == ""
    assert cfg.stt_device == "cpu"
    assert cfg.stt_compute == "int8"
    assert cfg.stt_beam_size == 5

    captured: dict[str, object] = {}

    class _FakeSeg:
        text = "We used FastAPI with pgvector and QLoRA."
        start = 0.2
        end = 1.5
        words = [WordTiming("FastAPI", 0.3, 0.7)]

    class _FakeModel:
        def transcribe(
            self,
            audio,
            *,
            language=None,
            beam_size=5,
            initial_prompt=None,
            hotwords=None,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=None,
        ):
            captured.update(
                {
                    "language": language,
                    "beam_size": beam_size,
                    "initial_prompt": initial_prompt,
                    "hotwords": hotwords,
                }
            )
            return [_FakeSeg()], type("_Info", (), {"language": "en"})()

    monkeypatch.setattr("app.services.stt._get_whisper_model", lambda *_args: _FakeModel())
    wav_path = tmp_path / "test_16k.wav"
    wav_path.write_bytes(_make_wav_bytes(0.5))

    custom_cfg = Settings(_env_file=None, stt_model="base", stt_language="", stt_beam_size=4)
    tx = transcribe_with_faster_whisper(
        wav_path,
        0.5,
        settings=custom_cfg,
        resume_skills=["FastAPI", "QLoRA"],
        role_topics=["pgvector"],
    )
    assert "FastAPI" in tx.text
    assert captured["language"] is None
    assert captured["beam_size"] == 4
    assert "FastAPI" in str(captured["initial_prompt"])
    assert "pgvector" in str(captured["hotwords"])


def test_local_privacy_mode_forbids_edge_tts_and_never_touches_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRIVACY_MODE=local blocks edge-tts at validation & runtime with zero socket calls."""
    with pytest.raises(ValueError, match="edge-tts"):
        Settings(_env_file=None, privacy_mode="local", tts_engine="edge-tts").validate_runtime()

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Network access attempted during local TTS call!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    cfg = Settings(_env_file=None, privacy_mode="local", storage_dir=str(tmp_path / "store"))
    with pytest.raises(PrivacyViolationError):
        synthesize_with_edge_tts("Describe your RAG architecture.", settings=cfg)

    piper_missing = Settings(
        _env_file=None,
        privacy_mode="local",
        tts_engine="piper",
        piper_bin="nonexistent-piper-binary-xyz",
        piper_model="",
        storage_dir=str(tmp_path / "store"),
    )
    status_info = get_tts_mode(piper_missing)
    assert status_info["engine"] == "browser"
    assert status_info["available"] == "false"
    assert "not installed" in status_info["message"].lower()


def test_question_audio_endpoint_caches_piper_wav_and_returns_503_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /questions/{id}/audio synthesizes with Piper, caches by text hash, and handles 503."""
    model_file = tmp_path / "en_US-lessac-medium.onnx"
    model_file.write_bytes(b"fake-onnx")
    piper_exe = tmp_path / "piper.exe"
    piper_exe.write_bytes(b"fake-bin")

    spawn_calls: list[list[str]] = []

    def _fake_subprocess_run(cmd, *, input, text, capture_output, timeout, check):
        spawn_calls.append(list(cmd))
        out_idx = cmd.index("--output_file") + 1
        Path(cmd[out_idx]).write_bytes(_make_wav_bytes(0.4))
        return type("_Proc", (), {"returncode": 0})()

    storage = tmp_path / "storage"
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'tts.db'}",
        storage_dir=str(storage),
        llm_provider="mock",
        tts_engine="piper",
        piper_bin=str(piper_exe),
        piper_model=str(model_file),
    )

    with TestClient(create_app(cfg)) as client:
        priv = client.get("/api/v1/meta/privacy").json()
        assert priv["tts_engine"] == "piper"
        assert priv["piper_available"] is True

        token = client.post("/api/v1/auth/guest").json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        res_id = client.post(
            "/api/v1/resumes",
            headers=headers,
            files={"file": ("cv.pdf", _make_resume_pdf(), "application/pdf")},
        ).json()["resume_id"]
        iv = client.post(
            "/api/v1/interviews",
            headers=headers,
            json={"resume_id": res_id, "role": "genai_engineer", "level": "junior", "mode": "voice", "num_questions": 3},
        ).json()
        iv_id = iv["interview_id"]
        q = iv["question"]

        monkeypatch.setattr("app.services.tts.subprocess.run", _fake_subprocess_run)
        r1 = client.get(f"/api/v1/interviews/{iv_id}/questions/{q['id']}/audio", headers=headers)
        assert r1.status_code == 200
        assert r1.headers["content-type"].startswith("audio/wav")
        assert r1.headers["x-tts-cache"] == "miss"
        assert len(spawn_calls) == 1
        assert get_tts_cache_path(q["text"], cfg).exists()

        # Second request hits disk cache without re-invoking Piper subprocess
        r2 = client.get(f"/api/v1/interviews/{iv_id}/questions/{q['id']}/audio", headers=headers)
        assert r2.status_code == 200
        assert r2.headers["x-tts-cache"] == "hit"
        assert len(spawn_calls) == 1

    # Missing Piper model (uncached) returns clean 503 TTS_UNAVAILABLE instead of 500
    missing_cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'tts.db'}",
        storage_dir=str(tmp_path / "storage_missing"),
        llm_provider="mock",
        tts_engine="piper",
        piper_bin="nonexistent-piper-binary-xyz",
        piper_model="",
    )
    with TestClient(create_app(missing_cfg)) as missing_client:
        priv2 = missing_client.get("/api/v1/meta/privacy").json()
        assert priv2["piper_available"] is False
        r3 = missing_client.get(f"/api/v1/interviews/{iv_id}/questions/{q['id']}/audio", headers=headers)
        assert r3.status_code == 503
        assert r3.json()["error"]["code"] == "TTS_UNAVAILABLE"
