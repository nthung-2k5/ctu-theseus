import { expect, test } from 'bun:test'
import type { TrainingRunSummary } from '@public/store/types'
import { bestRun, isHeldOutScore } from './runScore'

const run = (id: string, value: number, split: string | null): TrainingRunSummary =>
  ({
    id,
    evaluation: {
      status: 'success',
      accuracy: value,
      macroF1: null,
      score: { metric: 'accuracy', label: 'Accuracy', value, higherIsBetter: true, split },
    },
  }) as unknown as TrainingRunSummary

test('a score on the training rows is never the best run', () => {
  const runs = [run('memorised', 1.0, 'full'), run('honest', 0.8, 'test')]
  expect(bestRun(runs)?.id).toBe('honest')
})

test('a score with no recorded split (an older report) still ranks', () => {
  expect(bestRun([run('old', 0.7, null), run('new', 0.6, 'validation')])?.id).toBe('old')
})

test('only held-out splits count as held out', () => {
  expect(isHeldOutScore(run('a', 1, 'full').evaluation?.score ?? null)).toBe(false)
  expect(isHeldOutScore(run('b', 1, 'test').evaluation?.score ?? null)).toBe(true)
  expect(isHeldOutScore(null)).toBe(false)
})
