# Real Microphone Voice Evaluation Clips

Place at least 8 developer-recorded microphone clips (20 to 60 seconds each) in this directory before running the final human-voice STT benchmark (`evals/voice_eval/bench_stt.py`):

- **4 plain English clips** (`eng_01.wav` .. `eng_04.wav`)
- **2 Hinglish clips** (`hinglish_01.wav` .. `hinglish_02.wav`)
- **2 technical-term-heavy clips** (`tech_01.wav` .. `tech_02.wav`)

For each `<clip>.wav` (or `.webm` / `.ogg` / `.mp3` / `.m4a`), create:
1. `<clip>.txt` containing the exact words spoken (human ground-truth transcript).
2. `<clip>.terms.txt` (optional) containing comma-separated expected technical domain terms, or provide a `manifest.json` mapping filename -> `{"transcript": "...", "terms": ["..."]}`.

Then run:
```powershell
.\venv\Scripts\python.exe evals\voice_eval\bench_stt.py --clips-dir evals\voice_eval\clips --write-report evals\voice_eval\report.md
```
