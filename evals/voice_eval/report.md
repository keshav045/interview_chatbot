# Speech-to-Text Benchmark Report (`faster-whisper`)

- **Dataset source:** 5 Windows SpeechSynthesizer WAVs in `evals/voice_eval/samples/` (synthetic pipeline smoke test)
- **Status / Scope:** Measured on synthesized TTS samples because 8 developer microphone clips are not yet present in `evals/voice_eval/clips/`. Treat as pipeline smoke test only.
- **Selected default settings:** `STT_MODEL=base`, `STT_LANGUAGE=` (auto-detect for English/Hinglish), `STT_BEAM_SIZE=5`, `STT_DEVICE=cpu`, `STT_COMPUTE=int8`, `STT_INITIAL_PROMPT` injected dynamically from non-PII `ResumeProfile.skills` + role competency topics (`<200` tokens).

| Model | Device / Compute | Clips | Mean WER | Domain Term Accuracy | Mean RTF | Est. 2-min Latency (s) | P50 (s) | P95 (s) | <60s Budget |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tiny` | `cpu / int8` | 5 | 0.1098 | 0.9500 | 0.2030 | 24.36 | 1.7959 | 3.1370 | yes |
| `base` | `cpu / int8` | 5 | 0.0993 | 1.0000 | 0.4175 | 50.10 | 3.7823 | 6.0843 | yes |
| `small` | `cpu / int8` | 5 | 0.0639 | 1.0000 | 0.9140 | 109.68 | 8.1822 | 11.8210 | no |

## Next Action for Full Real-Mic Validation
- Save >= 8 developer-recorded microphone clips (4 plain English, 2 Hinglish, 2 technical-term-heavy) with exact `.txt` transcripts in `evals/voice_eval/clips/`.
- Re-run `python evals/voice_eval/bench_stt.py --clips-dir evals/voice_eval/clips --write-report evals/voice_eval/report.md`.
