/**
 * Semantic colours shared by charts, badges and bars. Values are plain CSS colours
 * (Mantine's `color` props accept them), chosen to stay legible on the slate `dark`
 * surface ramp defined in theme.ts.
 */

/** Series colours for metric charts. Validation is additionally dashed (colour is never the only channel). */
export const SERIES_COLORS = {
  train: '#00afef',
  validation: '#f59e0b',
  f1: '#34d399',
  learningRate: '#a78bfa',
} as const

/** Dash pattern for validation series (recharts `strokeDasharray`). */
export const VALIDATION_DASH = '5 4'

/**
 * Dataset partition colours. Three distinct hues (blue / orange / violet; train and validation
 * used to be two near-identical blues) at roughly equal lightness, each >=3:1 against both the
 * light and dark bar surfaces. Neighbouring segments are separated by a gap, not by contrast.
 */
export const PARTITION_COLORS = {
  train: '#2f6fd0',
  validation: '#c86a04',
  test: '#8b5cf6',
} as const

/** Accent for augmented items/charts. */
export const AUGMENTED_COLOR = '#a78bfa'

/** Accent for preprocessed items/charts (matches the "cyan" badge color used elsewhere for it). */
export const PREPROCESSED_COLOR = '#00afef'

/** Ordered categorical palette for multi-series charts. */
export const CHART_COLORS = ['#00afef', '#f59e0b', '#34d399', '#f472b6', '#a78bfa', '#4a89d1']

/**
 * Confusion-matrix / heatmap ramps, low to high. On a dark page "nothing" is the darkest colour and the most
 * counts glow; on a light page it is the other way round (an empty cell is pale, the most counts are deep blue),
 * or the empty cells would be black blocks on a light card.
 */
export const HEATMAP_RAMPS = {
  dark: ['#0f172a', '#1f5ca9', '#00afef', '#e0f7ff'],
  light: ['#e2e8f0', '#a1c3e8', '#4a89d1', '#12396d'],
} as const

export type Scheme = keyof typeof HEATMAP_RAMPS

/** Kept for callers that only know the dark ramp. */
export const HEATMAP_RAMP = HEATMAP_RAMPS.dark

const hex = (c: string) => [1, 3, 5].map((i) => Number.parseInt(c.slice(i, i + 2), 16))

/** Colour at position `t` (0-1) along the scheme's ramp, linearly interpolated in RGB, as `[r, g, b]`. */
export function heatmapRgb(t: number, scheme: Scheme = 'dark'): [number, number, number] {
  const ramp = HEATMAP_RAMPS[scheme]
  const x = Math.min(1, Math.max(0, t)) * (ramp.length - 1)
  const i = Math.min(ramp.length - 2, Math.floor(x))
  const a = hex(ramp[i])
  const b = hex(ramp[i + 1])
  const f = x - i
  return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f)) as [number, number, number]
}

export function heatmapColor(t: number, scheme: Scheme = 'dark'): string {
  return `rgb(${heatmapRgb(t, scheme).join(',')})`
}

/** WCAG relative luminance of an sRGB colour given as `[r, g, b]` (0-255). */
export function luminance([r, g, b]: readonly number[]): number {
  const channel = (v: number) => {
    const s = v / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
}

/** WCAG contrast ratio between two colours given as `[r, g, b]`. */
export function contrastRatio(a: readonly number[], b: readonly number[]): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return (hi + 0.05) / (lo + 0.05)
}

// Pure black and white, not the theme's near-black and near-white: with those, the cells where the two cross over
// (a mid-blue) fall to 4.3:1, and with these the worst case is 4.58:1.
const INK = '#000000'
const PAPER = '#ffffff'

/** The text colour (near-black or near-white) that reads better on a heatmap cell of this intensity. */
export function heatmapTextColor(t: number, scheme: Scheme = 'dark'): string {
  const cell = heatmapRgb(t, scheme)
  return contrastRatio(cell, hex(INK)) >= contrastRatio(cell, hex(PAPER)) ? INK : PAPER
}

/**
 * A chart or accent colour made safe to use as small TEXT. The bright series colours (cyan, amber, green...) are
 * chosen to stand out on the dark surface, and on a light one they are 1.7-2.5:1. In the light scheme this darkens
 * the colour (CSS `light-dark()`); the dark scheme keeps it as it is.
 */
export function readableText(color: string): string {
  return `light-dark(color-mix(in srgb, ${color}, black 45%), ${color})`
}
