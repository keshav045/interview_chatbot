"""Generate 5 real spoken WAV recordings (via Windows SpeechSynthesizer) and benchmark faster-whisper."""

import json
import subprocess
from pathlib import Path

from app.config import Settings
from app.services.stt import (
    compute_metrics_from_transcription,
    convert_to_16khz_mono_wav,
    transcribe_with_faster_whisper,
)

VOICE_DIR = Path(__file__).resolve().parent / "samples"

PROMPTS = [
    "We chose pgvector over FAISS because we needed relational tenant filtering inside SQL queries and measured p95 latency under forty milliseconds.",
    "Um actually I think we used Redis caching to reduce Postgres load during traffic spikes, though cache invalidation required careful TTL tuning.",
    "Our circuit breaker opens after five consecutive upstream timeouts and probes recovery after sixty seconds while serving fallback responses.",
    "QLoRA quantizes frozen base weights to four bit normal float, reducing peak GPU memory by roughly eighty five percent compared to full fine tuning.",
    "Before any remote cloud model call, we redact emails, phone numbers, and street addresses, wrapping resume text inside explicit delimiter tags.",
]


def generate_samples() -> list[Path]:
    """Use Windows built-in System.Speech to synthesize 5 realistic WAV files."""
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    ps_cmds: list[str] = [
        "Add-Type -AssemblyName System.Speech",
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$synth.Rate = 0",
    ]
    for idx, text in enumerate(PROMPTS, start=1):
        out_path = VOICE_DIR / f"voice_{idx:02d}.wav"
        paths.append(out_path)
        escaped = text.replace("'", "''")
        ps_cmds.append(f"$synth.SetOutputToWaveFile('{out_path}')")
        ps_cmds.append(f"$synth.Speak('{escaped}')")
        ps_cmds.append("$synth.SetOutputToDefaultAudioDevice()")

    subprocess.run(["powershell", "-NoProfile", "-Command", "; ".join(ps_cmds)], check=True)
    return paths


def run_voice_benchmark() -> dict[str, object]:
    """Convert and transcribe all 5 recordings via faster-whisper base int8 and report RTF."""
    paths = generate_samples()
    cfg = Settings(_env_file=None, stt_model="base", stt_compute="int8")
    items: list[dict[str, object]] = []
    rtfs: list[float] = []

    for src in paths:
        wav_16k = src.with_suffix(".16k.wav")
        try:
            dur = convert_to_16khz_mono_wav(src, wav_16k)
            tx = transcribe_with_faster_whisper(wav_16k, dur, settings=cfg)
            metrics = compute_metrics_from_transcription(tx)
            rtfs.append(tx.real_time_factor)
            items.append(
                {
                    "file": src.name,
                    "duration_s": dur,
                    "rtf": tx.real_time_factor,
                    "language": tx.language,
                    "transcript": tx.text,
                    "wpm": metrics.words_per_minute,
                    "confidence_score": metrics.confidence_score,
                }
            )
        finally:
            wav_16k.unlink(missing_ok=True)

    avg_rtf = round(sum(rtfs) / max(len(rtfs), 1), 4)
    return {"count": len(items), "avg_real_time_factor": avg_rtf, "samples": items}


if __name__ == "__main__":
    print(json.dumps(run_voice_benchmark(), indent=2))
