"""Benchmark faster-whisper tiny, base, and small for WER, domain-term accuracy, RTF, P50, and P95."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.config import Settings  # noqa: E402
from app.services.stt import convert_to_16khz_mono_wav, transcribe_with_faster_whisper  # noqa: E402

SAMPLE_GROUND_TRUTH: list[dict[str, Any]] = [
    {
        "file": "voice_01.wav",
        "category": "technical",
        "transcript": (
            "We chose pgvector over FAISS because we needed relational tenant filtering inside "
            "SQL queries and measured p95 latency under forty milliseconds."
        ),
        "terms": ["pgvector", "FAISS", "SQL", "p95"],
    },
    {
        "file": "voice_02.wav",
        "category": "english",
        "transcript": (
            "Um actually I think we used Redis caching to reduce Postgres load during traffic spikes, "
            "though cache invalidation required careful TTL tuning."
        ),
        "terms": ["Redis", "Postgres", "TTL"],
    },
    {
        "file": "voice_03.wav",
        "category": "english",
        "transcript": (
            "Our circuit breaker opens after five consecutive upstream timeouts and probes recovery "
            "after sixty seconds while serving fallback responses."
        ),
        "terms": ["circuit breaker"],
    },
    {
        "file": "voice_04.wav",
        "category": "technical",
        "transcript": (
            "QLoRA quantizes frozen base weights to four bit normal float, reducing peak GPU memory "
            "by roughly eighty five percent compared to full fine tuning."
        ),
        "terms": ["QLoRA", "GPU"],
    },
    {
        "file": "voice_05.wav",
        "category": "english",
        "transcript": (
            "Before any remote cloud model call, we redact emails, phone numbers, and street addresses, "
            "wrapping resume text inside explicit delimiter tags."
        ),
        "terms": ["emails", "resume"],
    },
]

_WORD_RE = re.compile(r"[a-z0-9]+")
_AUDIO_EXTS = {".wav", ".webm", ".ogg", ".opus", ".mp3", ".m4a", ".flac"}


@dataclass
class ClipSpec:
    """Single audio evaluation clip with reference transcript and expected domain terms."""

    path: Path
    category: str
    reference_text: str
    expected_terms: list[str]


def normalize_words(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenization for WER calculation."""
    return _WORD_RE.findall(text.lower())


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Levenshtein Word Error Rate cleanly."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    dp = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_tok in enumerate(hyp, start=1):
            cur = dp[j]
            cost = 0 if r_tok == h_tok else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[len(hyp)] / len(ref), 4)


def compute_domain_term_accuracy(expected_terms: list[str], hypothesis: str) -> float:
    """Return fraction of expected technical terms matched case-insensitively in hypothesis."""
    if not expected_terms:
        return 1.0
    norm_hyp = " ".join(normalize_words(hypothesis))
    matched = 0
    for term in expected_terms:
        norm_term = " ".join(normalize_words(term))
        if norm_term and norm_term in norm_hyp:
            matched += 1
    return round(matched / len(expected_terms), 4)


def percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile on a list of numbers."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


def load_real_clips(clips_dir: Path) -> list[ClipSpec]:
    """Load developer-recorded clips + paired .txt/.terms.txt or manifest.json."""
    if not clips_dir.exists():
        return []
    manifest_path = clips_dir / "manifest.json"
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    clips: list[ClipSpec] = []
    for path in sorted(clips_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _AUDIO_EXTS or path.name.endswith(".16k.wav"):
            continue
        meta = manifest.get(path.name, {})
        ref = str(meta.get("transcript", "")).strip()
        txt_path = path.with_suffix(".txt")
        if not ref and txt_path.exists():
            ref = txt_path.read_text(encoding="utf-8").strip()
        if not ref:
            continue
        terms = list(meta.get("terms", []))
        terms_path = path.with_suffix(".terms.txt")
        if not terms and terms_path.exists():
            terms = [t.strip() for t in re.split(r"[,\n]+", terms_path.read_text(encoding="utf-8")) if t.strip()]
        category = str(meta.get("category", "mic"))
        clips.append(ClipSpec(path=path, category=category, reference_text=ref, expected_terms=terms))
    return clips


def load_sample_clips(samples_dir: Path) -> list[ClipSpec]:
    """Load Phase 6 synthesized SpeechSynthesizer WAVs for smoke benchmarking."""
    clips: list[ClipSpec] = []
    for item in SAMPLE_GROUND_TRUTH:
        p = samples_dir / item["file"]
        if p.exists():
            clips.append(
                ClipSpec(
                    path=p,
                    category=str(item["category"]),
                    reference_text=str(item["transcript"]),
                    expected_terms=list(item["terms"]),
                )
            )
    return clips


def benchmark_models(
    clips: list[ClipSpec],
    models: list[str],
    *,
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    language: str = "",
    use_domain_vocab: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate candidate faster-whisper models across the given audio clips."""
    all_terms = [term for c in clips for term in c.expected_terms]
    rows: list[dict[str, Any]] = []

    for model_name in models:
        cfg = Settings(
            _env_file=None,
            stt_model=model_name,
            stt_device=device,
            stt_compute=compute_type,
            stt_beam_size=beam_size,
            stt_language=language,
        )
        wers: list[float] = []
        term_accs: list[float] = []
        rtfs: list[float] = []
        latencies_s: list[float] = []

        for clip in clips:
            wav_16k = clip.path.with_suffix(".16k.wav")
            try:
                dur = convert_to_16khz_mono_wav(clip.path, wav_16k)
                t0 = time.perf_counter()
                tx = transcribe_with_faster_whisper(
                    wav_16k,
                    dur,
                    settings=cfg,
                    resume_skills=all_terms if use_domain_vocab else (),
                    role_topics=(),
                )
                elapsed_s = round(time.perf_counter() - t0, 4)
                wers.append(compute_wer(clip.reference_text, tx.text))
                term_accs.append(compute_domain_term_accuracy(clip.expected_terms, tx.text))
                rtfs.append(tx.real_time_factor)
                latencies_s.append(elapsed_s)
            finally:
                wav_16k.unlink(missing_ok=True)

        mean_wer = round(sum(wers) / max(len(wers), 1), 4)
        mean_term_acc = round(sum(term_accs) / max(len(term_accs), 1), 4)
        mean_rtf = round(sum(rtfs) / max(len(rtfs), 1), 4)
        est_2min_s = round(120.0 * mean_rtf, 2)
        rows.append(
            {
                "model": model_name,
                "device": device,
                "compute": compute_type,
                "clips": len(clips),
                "mean_wer": mean_wer,
                "domain_term_accuracy": mean_term_acc,
                "mean_rtf": mean_rtf,
                "est_2min_s": est_2min_s,
                "fits_2min_under_60s": est_2min_s < 60.0,
                "p50_s": percentile(latencies_s, 50.0),
                "p95_s": percentile(latencies_s, 95.0),
            }
        )
    return rows


def render_report_markdown(
    rows: list[dict[str, Any]],
    *,
    source_label: str,
    note: str,
) -> str:
    """Format benchmark table as reproducible Markdown report."""
    lines = [
        "# Speech-to-Text Benchmark Report (`faster-whisper`)",
        "",
        f"- **Dataset source:** {source_label}",
        f"- **Status / Scope:** {note}",
        "- **Selected default settings:** `STT_MODEL=base`, `STT_LANGUAGE=` (auto-detect for English/Hinglish), `STT_BEAM_SIZE=5`, `STT_DEVICE=cpu`, `STT_COMPUTE=int8`, `STT_INITIAL_PROMPT` injected dynamically from non-PII `ResumeProfile.skills` + role competency topics (`<200` tokens).",
        "",
        "| Model | Device / Compute | Clips | Mean WER | Domain Term Accuracy | Mean RTF | Est. 2-min Latency (s) | P50 (s) | P95 (s) | <60s Budget |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model']}` | `{r['device']} / {r['compute']}` | {r['clips']} | "
            f"{r['mean_wer']:.4f} | {r['domain_term_accuracy']:.4f} | {r['mean_rtf']:.4f} | "
            f"{r['est_2min_s']:.2f} | {r['p50_s']:.4f} | {r['p95_s']:.4f} | "
            f"{'yes' if r['fits_2min_under_60s'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Next Action for Full Real-Mic Validation",
            "- Save >= 8 developer-recorded microphone clips (4 plain English, 2 Hinglish, 2 technical-term-heavy) with exact `.txt` transcripts in `evals/voice_eval/clips/`.",
            "- Re-run `python evals/voice_eval/bench_stt.py --clips-dir evals/voice_eval/clips --write-report evals/voice_eval/report.md`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark faster-whisper tiny, base, small models.")
    parser.add_argument("--clips-dir", type=Path, default=ROOT / "evals" / "voice_eval" / "clips")
    parser.add_argument("--source", choices=["auto", "clips", "samples"], default="auto")
    parser.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute", default="int8")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-domain-vocab", action="store_true")
    parser.add_argument("--write-report", type=Path, default=None)
    args = parser.parse_args()

    real_clips = load_real_clips(args.clips_dir) if args.source in {"auto", "clips"} else []
    if real_clips:
        clips = real_clips
        source_label = f"real microphone clips in `{args.clips_dir.name}/` ({len(clips)} clips)"
        note = "Measured on real microphone audio recordings."
    elif args.source == "clips":
        print(
            f"ERROR: No valid clip+.txt pairs found in {args.clips_dir}. "
            "See evals/voice_eval/clips/README.md.",
            file=sys.stderr,
        )
        return 1
    else:
        clips = load_sample_clips(ROOT / "evals" / "voice_eval" / "samples")
        if not clips:
            print("ERROR: No audio clips found in samples/ or clips/.", file=sys.stderr)
            return 1
        source_label = (
            "5 Windows SpeechSynthesizer WAVs in `evals/voice_eval/samples/` "
            "(synthetic pipeline smoke test)"
        )
        note = (
            "Measured on synthesized TTS samples because 8 developer microphone clips are not yet "
            "present in `evals/voice_eval/clips/`. Treat as pipeline smoke test only."
        )

    rows = benchmark_models(
        clips,
        args.models,
        device=args.device,
        compute_type=args.compute,
        beam_size=args.beam_size,
        use_domain_vocab=not args.no_domain_vocab,
    )
    md = render_report_markdown(rows, source_label=source_label, note=note)
    print(json.dumps({"source": source_label, "results": rows}, indent=2))
    if args.write_report is not None:
        args.write_report.write_text(md, encoding="utf-8")
        print(f"Wrote report to {args.write_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
