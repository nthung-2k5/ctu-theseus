import { describe, expect, test } from 'bun:test'
import { isSessionOver, reconnectDelay, runEventsUrl } from './sseReconnect'

describe('reconnectDelay', () => {
  test('doubles from one second and stops at thirty', () => {
    expect([0, 1, 2, 3, 4, 5, 20].map(reconnectDelay)).toEqual([1000, 2000, 4000, 8000, 16000, 30000, 30000])
  })
})

describe('runEventsUrl', () => {
  test('opens from the start when nothing has been received', () => {
    expect(runEventsUrl('abc', '')).toBe('/api/runs/abc/events')
  })

  test('resumes after the last event received', () => {
    expect(runEventsUrl('abc', '42')).toBe('/api/runs/abc/events?lastEventId=42')
  })
})

describe('isSessionOver', () => {
  test('only a refused refresh ends the retries', () => {
    expect(isSessionOver({ response: { status: 401 } })).toBe(true)
    expect(isSessionOver({ response: { status: 403 } })).toBe(true)
    expect(isSessionOver({ response: { status: 502 } })).toBe(false)
    expect(isSessionOver(new Error('Network Error'))).toBe(false)
    expect(isSessionOver(undefined)).toBe(false)
  })
})
