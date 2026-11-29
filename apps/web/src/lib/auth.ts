export interface AuthSession {
  token: string;
  userId: string;
  isGuest: boolean;
}

const STORAGE_KEY = "interviewx_session";

export function loadSession(): AuthSession | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<AuthSession>;
    if (typeof parsed.token === "string" && parsed.token.length > 0 && typeof parsed.userId === "string") {
      return {
        token: parsed.token,
        userId: parsed.userId,
        isGuest: Boolean(parsed.isGuest),
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function saveSession(session: AuthSession): void {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
}

export function clearSession(): void {
  window.localStorage.removeItem(STORAGE_KEY);
}
