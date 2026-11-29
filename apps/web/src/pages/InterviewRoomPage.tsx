import { FormEvent, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { api, type AnswerSubmitResponse, type QuestionOut } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";

export function InterviewRoomPage() {
  const { interviewId = "" } = useParams();
  const navigate = useNavigate();

  const statusQuery = useQuery({
    queryKey: ["interview", interviewId],
    queryFn: () => api.getInterview(interviewId),
    enabled: Boolean(interviewId),
  });
  const privacyQuery = useQuery({
    queryKey: ["privacy-info"],
    queryFn: () => api.getPrivacyInfo(),
    staleTime: 60_000,
  });

  const [currentQuestion, setCurrentQuestion] = useState<QuestionOut | null>(null);
  const [askedCount, setAskedCount] = useState<number>(1);
  const [totalCount, setTotalCount] = useState<number>(3);
  const [answerText, setAnswerText] = useState("");
  const [questionElapsedS, setQuestionElapsedS] = useState<number>(0);
  const [submitting, setSubmitting] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [liveFeedback, setLiveFeedback] = useState<AnswerSubmitResponse["feedback"]>(null);

  // Voice capture and TTS state
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [keepAudio, setKeepAudio] = useState(false);
  const [voiceMessage, setVoiceMessage] = useState("");
  const [ttsNotice, setTtsNotice] = useState("");
  const [captionsText, setCaptionsText] = useState("");
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);

  useEffect(() => {
    const iv = statusQuery.data;
    if (!iv) return;
    if (iv.status === "scoring" || iv.status === "done") {
      navigate(`/processing/${iv.interview_id}`, { replace: true });
      return;
    }
    setCurrentQuestion(iv.current_question || null);
    setAskedCount(iv.progress.asked);
    setTotalCount(iv.progress.total);
  }, [statusQuery.data, navigate]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setQuestionElapsedS((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [currentQuestion?.id]);

  useEffect(() => {
    const info = privacyQuery.data;
    if (info && info.tts_engine === "piper" && !info.piper_available) {
      setTtsNotice(info.tts_notice);
    }
  }, [privacyQuery.data]);

  useEffect(() => {
    return () => {
      if (audioElRef.current) {
        audioElRef.current.pause();
        audioElRef.current = null;
      }
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
    };
  }, []);

  function speakViaBrowser(text: string) {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.0;
      window.speechSynthesis.speak(utter);
    }
  }

  async function handleSpeakQuestion() {
    if (!currentQuestion) return;
    setCaptionsText(currentQuestion.text);
    if (audioElRef.current) {
      audioElRef.current.pause();
      audioElRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }

    if (privacyQuery.data?.tts_engine === "piper") {
      try {
        const res = await api.fetchQuestionAudio(interviewId, currentQuestion.id);
        if (res.ok) {
          const url = URL.createObjectURL(res.blob);
          audioUrlRef.current = url;
          const audio = new Audio(url);
          audioElRef.current = audio;
          setTtsNotice("Playing question audio via local Piper TTS.");
          audio.onended = () => {
            if (audioUrlRef.current === url) {
              URL.revokeObjectURL(url);
              audioUrlRef.current = null;
            }
          };
          await audio.play();
          return;
        }
        setTtsNotice(res.message);
      } catch {
        setTtsNotice("Piper local TTS is not installed or unavailable; using browser SpeechSynthesis fallback.");
      }
    }
    speakViaBrowser(currentQuestion.text);
  }

  async function handleStartRecording() {
    if (!currentQuestion) return;
    setError(null);
    setVoiceMessage("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) chunksRef.current.push(evt.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        setTranscribing(true);
        try {
          const tx = await api.uploadAudio(interviewId, currentQuestion.id, blob, keepAudio);
          if (tx.fallback_to_text) {
            setVoiceMessage(tx.message || "Local STT unavailable; please type your answer instead.");
          } else {
            setAnswerText(tx.transcript);
            const wpm = tx.delivery_metrics ? Math.round(tx.delivery_metrics.words_per_minute) : 0;
            setVoiceMessage(
              `Transcript ready (${wpm} WPM). Review or correct the text below before submitting.`
            );
          }
        } catch (err) {
          setError(err);
        } finally {
          setTranscribing(false);
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      setVoiceMessage("Microphone permission unavailable; type your answer directly below.");
    }
  }

  function handleStopRecording() {
    if (mediaRecorderRef.current && recording) {
      mediaRecorderRef.current.stop();
      setRecording(false);
    }
  }

  async function handleSubmitAnswer(evt: FormEvent) {
    evt.preventDefault();
    if (!currentQuestion || !answerText.trim()) return;
    setSubmitting(true);
    setError(null);
    setLiveFeedback(null);
    try {
      const res = await api.submitAnswer(interviewId, {
        question_id: currentQuestion.id,
        text: answerText.trim(),
        duration_s: Math.min(300, Math.max(1, questionElapsedS)),
      });
      setAskedCount(res.progress.asked);
      setTotalCount(res.progress.total);
      if (res.feedback) {
        setLiveFeedback(res.feedback);
      }
      if (res.done || !res.next_question) {
        navigate(`/processing/${interviewId}`);
        return;
      }
      setCurrentQuestion(res.next_question);
      setAnswerText("");
      setQuestionElapsedS(0);
      setVoiceMessage("");
      setCaptionsText("");
    } catch (err) {
      setError(err);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleFinishEarly() {
    setFinishing(true);
    setError(null);
    try {
      await api.finishInterview(interviewId);
      navigate(`/processing/${interviewId}`);
    } catch (err) {
      setError(err);
    } finally {
      setFinishing(false);
    }
  }

  const progressPct = totalCount > 0 ? Math.min(100, Math.round((askedCount / totalCount) * 100)) : 0;
  const mins = String(Math.floor(questionElapsedS / 60)).padStart(2, "0");
  const secs = String(questionElapsedS % 60).padStart(2, "0");
  const wordCount = answerText.trim() ? answerText.trim().split(/\s+/).length : 0;

  return (
    <div>
      <div className="row-between" style={{ marginBottom: "0.75rem" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: "1.45rem" }}>Interview Session</h1>
          {statusQuery.data ? (
            <p className="muted" style={{ margin: "0.2rem 0 0" }}>
              Role: {statusQuery.data.role} ({statusQuery.data.level}) | Mode: {statusQuery.data.mode}
            </p>
          ) : null}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <span className="badge badge-info" aria-live="off">
            Timer: {mins}:{secs}
          </span>
          <button
            type="button"
            className="btn btn-danger btn-sm"
            onClick={handleFinishEarly}
            disabled={finishing || submitting}
          >
            {finishing ? "Finishing..." : "End Interview"}
          </button>
        </div>
      </div>

      <div className="card" style={{ padding: "0.9rem 1.1rem" }}>
        <div className="row-between" style={{ marginBottom: "0.4rem" }}>
          <strong>
            Question {askedCount} of {totalCount}
          </strong>
          <span className="muted">{progressPct}%</span>
        </div>
        <div className="progress-track" role="progressbar" aria-valuenow={progressPct} aria-valuemin={0} aria-valuemax={100}>
          <div className="progress-fill" style={{ width: `${progressPct}%` }} />
        </div>
      </div>

      <ErrorBanner error={error || statusQuery.error} />

      {statusQuery.isLoading ? (
        <div className="card" role="status">
          Loading interview session...
        </div>
      ) : null}

      {liveFeedback ? (
        <div className="banner banner-info" role="status">
          <strong>Live Feedback: </strong>
          Clarity {liveFeedback.clarity}/5 | Depth {liveFeedback.depth}/5 | Relevance{" "}
          {liveFeedback.relevance}/5
        </div>
      ) : null}

      {currentQuestion ? (
        <section className="card" aria-labelledby="active-question-title">
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
            <span className="badge badge-info">{currentQuestion.type}</span>
            <span className="badge badge-success">{currentQuestion.competency}</span>
            <span className="badge badge-warning">{currentQuestion.difficulty}</span>
            {currentQuestion.resume_ref ? (
              <span className="badge badge-info">Ref: {currentQuestion.resume_ref}</span>
            ) : null}
          </div>

          <h2 id="active-question-title" style={{ marginTop: 0, fontSize: "1.25rem" }}>
            {currentQuestion.text}
          </h2>

          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
            <button type="button" className="btn btn-secondary btn-sm" onClick={handleSpeakQuestion}>
              Read Question Aloud
            </button>
            {!recording ? (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleStartRecording}
                disabled={transcribing || submitting}
              >
                {transcribing ? "Transcribing..." : "Record Voice Answer"}
              </button>
            ) : (
              <button type="button" className="btn btn-danger btn-sm" onClick={handleStopRecording}>
                Stop Recording
              </button>
            )}
          </div>

          {captionsText ? (
            <div className="captions-box" role="region" aria-label="Audio captions" aria-live="polite">
              <strong>Audio Caption: </strong>
              {captionsText}
            </div>
          ) : null}

          {ttsNotice ? (
            <div className="banner banner-info" style={{ marginTop: "0.5rem" }} role="status">
              {ttsNotice}
            </div>
          ) : null}

          {statusQuery.data?.mode === "voice" || recording || voiceMessage ? (
            <div style={{ margin: "0.65rem 0" }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", fontSize: "0.88rem" }}>
                <input
                  type="checkbox"
                  checked={keepAudio}
                  onChange={(e) => setKeepAudio(e.target.checked)}
                />
                <span>Opt in to retain raw audio recording (deleted immediately by default)</span>
              </label>
              {voiceMessage ? (
                <div className="banner banner-info" style={{ marginTop: "0.5rem" }} role="status">
                  {voiceMessage}
                </div>
              ) : null}
            </div>
          ) : null}

          <form onSubmit={handleSubmitAnswer} style={{ marginTop: "1rem" }}>
            <div className="field">
              <label htmlFor="answer-textarea">
                Your Answer ({wordCount} words - aim for concrete trade-offs and metrics)
              </label>
              <textarea
                id="answer-textarea"
                className="textarea"
                style={{ minHeight: "155px" }}
                value={answerText}
                onChange={(e) => setAnswerText(e.target.value)}
                maxLength={2000}
                placeholder="Write or confirm your spoken transcript here..."
                required
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting || transcribing || !answerText.trim()}
            >
              {submitting ? "Evaluating and Advancing..." : "Submit Answer"}
            </button>
          </form>
        </section>
      ) : null}
    </div>
  );
}
