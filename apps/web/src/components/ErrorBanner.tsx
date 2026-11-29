import { ApiRequestError } from "../api/client";

interface ErrorBannerProps {
  error: unknown;
  onRetry?: () => void;
}

export function ErrorBanner({ error, onRetry }: ErrorBannerProps) {
  if (!error) return null;

  let title = "Something went wrong";
  let detail = "Please check your connection and try again.";

  if (error instanceof ApiRequestError) {
    if (error.status === 401) {
      title = "Session expired or unauthorized";
      detail = "Please sign in again or start a guest session.";
    } else if (error.status === 429) {
      title = "Too many requests (Rate Limited)";
      detail = error.message || "Please wait a moment before sending another request.";
    } else if (error.status >= 500) {
      title = "Server error";
      detail = `${error.message} (Request ID: ${error.requestId || "n/a"})`;
    } else {
      title = `Request error (${error.code})`;
      detail = error.message;
    }
  } else if (error instanceof Error) {
    detail = error.message;
  }

  return (
    <div className="banner banner-error" role="alert">
      <strong>{title}: </strong>
      <span>{detail}</span>
      {onRetry ? (
        <div style={{ marginTop: "0.5rem" }}>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>
            Retry
          </button>
        </div>
      ) : null}
    </div>
  );
}
