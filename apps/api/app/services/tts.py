"""Text-to-speech configuration helper (browser SpeechSynthesis default, optional Piper)."""

import shutil
import subprocess
import uuid
from pathlib import Path

from app.config import Settings, get_settings


def get_tts_mode(settings: Settings | None = None) -> dict[str, str]:
    """Return active TTS engine mode and availability for the frontend."""
    cfg = settings or get_settings()
    if cfg.tts_engine == "piper" and shutil.which("piper"):
        return {"engine": "piper", "available": "true"}
    return {"engine": "browser", "available": "true"}


def synthesize_with_piper(text: str, settings: Settings | None = None) -> Path | None:
    """Synthesize speech with local Piper CLI when TTS_ENGINE=piper and installed."""
    cfg = settings or get_settings()
    piper_bin = shutil.which("piper")
    if cfg.tts_engine != "piper" or not piper_bin or not text.strip():
        return None

    out_dir = Path(cfg.storage_dir).resolve() / "tts_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"{uuid.uuid4().hex}.wav"
    try:
        subprocess.run(
            [piper_bin, "--output_file", str(out_wav)],
            input=text,
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        return out_wav if out_wav.exists() else None
    except (subprocess.SubprocessError, OSError):
        return None
