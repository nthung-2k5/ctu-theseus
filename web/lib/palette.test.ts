import { describe, expect, test } from 'bun:test'
import {
  contrastRatio,
  HEATMAP_RAMPS,
  heatmapColor,
  heatmapRgb,
  heatmapTextColor,
  luminance,
  readableText,
} from './palette'

const rgb = (hex: string) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16)) as [number, number, number]

describe('contrastRatio', () => {
  test('black on white is 21:1 and a colour on itself is 1:1', () => {
    expect(contrastRatio([0, 0, 0], [255, 255, 255])).toBeCloseTo(21, 5)
    expect(contrastRatio([12, 90, 200], [12, 90, 200])).toBeCloseTo(1, 5)
  })

  test('is the same either way round', () => {
    expect(contrastRatio([10, 20, 30], [200, 210, 220])).toBeCloseTo(contrastRatio([200, 210, 220], [10, 20, 30]), 10)
  })

  test('luminance of white is 1 and of black 0', () => {
    expect(luminance([255, 255, 255])).toBeCloseTo(1, 5)
    expect(luminance([0, 0, 0])).toBe(0)
  })
})

describe('heatmap', () => {
  test('both ramps start and end on their own end colours', () => {
    for (const scheme of ['dark', 'light'] as const) {
      const ramp = HEATMAP_RAMPS[scheme]
      expect(heatmapRgb(0, scheme)).toEqual(rgb(ramp[0]))
      expect(heatmapRgb(1, scheme)).toEqual(rgb(ramp[ramp.length - 1]))
    }
  })

  test('an out-of-range intensity is clamped', () => {
    expect(heatmapColor(-3, 'light')).toBe(heatmapColor(0, 'light'))
    expect(heatmapColor(7, 'dark')).toBe(heatmapColor(1, 'dark'))
  })

  test('an empty cell is dark on the dark page and pale on the light one', () => {
    expect(luminance(heatmapRgb(0, 'dark'))).toBeLessThan(0.05)
    expect(luminance(heatmapRgb(0, 'light'))).toBeGreaterThan(0.5)
  })

  test('the count in every cell reads at 4.5:1 or better, at any intensity, in both schemes', () => {
    for (const scheme of ['dark', 'light'] as const) {
      for (let step = 0; step <= 100; step++) {
        const t = step / 100
        const ink = rgb(heatmapTextColor(t, scheme))
        expect(contrastRatio(heatmapRgb(t, scheme), ink)).toBeGreaterThanOrEqual(4.5)
      }
    }
  })
})

describe('readableText', () => {
  test('darkens in the light scheme and keeps the colour in the dark one', () => {
    expect(readableText('#00afef')).toBe('light-dark(color-mix(in srgb, #00afef, black 45%), #00afef)')
  })

  test('the darkened colour is readable on the light card for every chart colour', () => {
    const card = [238, 242, 247]
    for (const colour of ['#00afef', '#f59e0b', '#34d399', '#a78bfa', '#f472b6']) {
      const [r, g, b] = rgb(colour).map((v) => Math.round(v * 0.55))
      expect(contrastRatio([r, g, b], card)).toBeGreaterThanOrEqual(4.5)
    }
  })
})
