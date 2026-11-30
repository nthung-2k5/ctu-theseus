/**
 * Live training console — subscribes to GET /api/runs/:runId/events (SSE)
 * and reduces the event stream into status and chart-ready metric series.
 *
 * Every event's id is its sequence number, and the server replays from the
 * one it is given, so nothing is lost across a reconnect and a page refresh
 * mid-run replays the history. After a dropped connection the browser's
 * EventSource reconnects by itself and sends `Last-Event-ID`. After an HTTP
 * error, such as the 401 of an expired access token, it gives up: the hook
 * then refreshes the session and opens a new stream from the last id it saw
 * (lib/sseReconnect.ts).
 */

import { refreshAuthSession } from '@public/lib/api/client'
import { isSessionOver, reconnectDelay, runEventsUrl } from '@public/lib/sseReconnect'
import type { TrainingStatus } from '@public/store/types'
import { useEffect, useRef, useState } from 'react'

type RunEvent =
  | { kind: 'status'; runId: string; ts: string; status: TrainingStatus; message?: string }
  | {
      kind: 'metric'
      runId: string
      ts: string
      epoch: number
      split: 'train' | 'validation' | 'test'
      metrics: Record<string, number>
    }

export interface MetricPoint {
  epoch: number
  [seriesKey: string]: number
}

export interface RunEventsState {
  status: TrainingStatus | null
  failedMessage: string | null
  /** One point per epoch, columns named `${split}.${metricName}` for @mantine/charts. */
  metricPoints: MetricPoint[]
  isConnected: boolean
}

const TERMINAL_STATUSES = new Set<TrainingStatus>(['succeeded', 'failed', 'canceled'])

/**
 * Stream a run's live status/metric events. Pass `active` so a
 * finished run doesn't open a connection at all.
 */
export function useRunEvents(runId: string | undefined, active: boolean, onTerminal?: () => void) {
  const [state, setState] = useState<RunEventsState>({
    status: null,
    failedMessage: null,
    metricPoints: [],
    isConnected: false,
  })
  const onTerminalRef = useRef(onTerminal)
  onTerminalRef.current = onTerminal

  useEffect(() => {
    if (!runId || !active) return

    setState({ status: null, failedMessage: null, metricPoints: [], isConnected: false })

    let source: EventSource
    let lastEventId = ''
    let attempt = 0
    let timer: ReturnType<typeof setTimeout> | undefined
    let disposed = false

    // Renew the session, then open a new stream; keep trying unless the user has to sign in again.
    const reconnectLater = () => {
      timer = setTimeout(async () => {
        try {
          await refreshAuthSession()
        } catch (error) {
          if (!disposed && !isSessionOver(error)) reconnectLater()
          return
        }
        if (!disposed) connect()
      }, reconnectDelay(attempt++))
    }

    const connect = () => {
      source = new EventSource(runEventsUrl(runId, lastEventId), { withCredentials: true })
      source.onopen = () => {
        attempt = 0
        setState((s) => ({ ...s, isConnected: true }))
      }
      source.onerror = () => {
        setState((s) => ({ ...s, isConnected: false }))
        // CONNECTING means the browser is retrying on its own; CLOSED means it never will.
        if (source.readyState === EventSource.CLOSED) reconnectLater()
      }
      source.addEventListener('status', handleEvent)
      source.addEventListener('metric', handleEvent)
    }

    const handleEvent = (raw: MessageEvent<string>) => {
      if (raw.lastEventId) lastEventId = raw.lastEventId
      // A truncated or non-JSON frame would otherwise throw inside the
      // EventSource listener, taking the event (and any state it carried)
      // with it as an uncaught error.
      let event: RunEvent
      try {
        event = JSON.parse(raw.data) as RunEvent
      } catch {
        console.warn('[useRunEvents] Dropping malformed SSE frame')
        return
      }

      setState((s) => {
        switch (event.kind) {
          case 'status': {
            return { ...s, status: event.status, failedMessage: event.message ?? s.failedMessage }
          }
          case 'metric': {
            const points = [...s.metricPoints]
            let point = points.find((p) => p.epoch === event.epoch)
            if (!point) {
              point = { epoch: event.epoch }
              points.push(point)
              points.sort((a, b) => a.epoch - b.epoch)
            }
            for (const [name, value] of Object.entries(event.metrics)) {
              point[`${event.split}.${name}`] = value
            }
            return { ...s, metricPoints: points }
          }
        }
      })
    }

    connect()

    return () => {
      disposed = true
      clearTimeout(timer)
      source.close()
    }
  }, [runId, active])

  // Side effects belong outside the state updater: React runs updaters twice
  // in StrictMode, so calling onTerminal from inside one fired the caller's
  // invalidations twice per terminal event.
  useEffect(() => {
    if (state.status && TERMINAL_STATUSES.has(state.status)) onTerminalRef.current?.()
  }, [state.status])

  return state
}
