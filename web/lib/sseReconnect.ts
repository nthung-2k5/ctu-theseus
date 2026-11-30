/**
 * The decisions behind re-opening a run's event stream (hooks/useRunEvents.ts), kept apart so they can be tested
 * without a browser.
 *
 * `EventSource` reconnects by itself after a dropped connection, but not after an HTTP error: a reconnect that gets
 * 401 because the 15-minute access token has expired closes it for good. The hook then refreshes the session and
 * opens a new one, which cannot send `Last-Event-ID`, so the last id goes in the query string.
 */

export const FIRST_RECONNECT_DELAY_MS = 1000
export const MAX_RECONNECT_DELAY_MS = 30_000

/** The pause before reconnect attempt `attempt` (0 is the first): doubling, then capped. */
export function reconnectDelay(attempt: number): number {
  return Math.min(FIRST_RECONNECT_DELAY_MS * 2 ** attempt, MAX_RECONNECT_DELAY_MS)
}

/** The stream's address, resuming after `lastEventId` when there is one. */
export function runEventsUrl(runId: string, lastEventId: string): string {
  const base = `/api/runs/${runId}/events`
  return lastEventId ? `${base}?lastEventId=${encodeURIComponent(lastEventId)}` : base
}

/**
 * Whether a failed session refresh means the user has to sign in again, so there is no point retrying. Anything else
 * (the network, a restarting server) is worth another try.
 */
export function isSessionOver(error: unknown): boolean {
  const status = (error as { response?: { status?: number } } | null | undefined)?.response?.status
  return status === 401 || status === 403
}
