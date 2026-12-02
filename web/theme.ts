import {
  type CSSVariablesResolver,
  createTheme,
  DEFAULT_THEME,
  type MantineColorsTuple,
  type MantineThemeOverride,
  rem,
} from '@mantine/core'

/**
 * Custom Mantine theme (dark-first, dense, desktop-first).
 *
 * Primary:   #1f5ca9 (deep academic blue, shade 7 in light / 5 in dark)
 * Secondary: #00afef (vibrant cyan, used for text/lines that must stand out on dark)
 * Font:      Readex Pro (UI), JetBrains Mono (code, logs, numbers)
 *
 * The palette names `primary` and `secondary` are kept so existing `color="primary"`
 * props and the Tailwind `@theme` aliases in global.css keep working.
 */

const PRIMARY_SHADES: MantineColorsTuple = [
  '#e8f1fb',
  '#cfe0f4',
  '#a1c3e8',
  '#6fa3dc',
  '#4a89d1',
  '#2f74c6',
  '#256bbb',
  '#1f5ca9',
  '#1a4f92',
  '#12396d',
]

const SECONDARY_SHADES: MantineColorsTuple = [
  '#e0f7ff',
  '#b8ebff',
  '#8adeff',
  '#52cfff',
  '#22c1fb',
  '#00afef',
  '#0099d1',
  '#007fae',
  '#00668b',
  '#004a66',
]

/** Slate surface ramp: dark[0] = text, dark[9] = deepest background. */
const DARK_SHADES: MantineColorsTuple = [
  '#e2e8f0',
  '#cbd5e1',
  '#94a3b8',
  '#7c8aa0',
  '#475569',
  '#334155',
  '#1e293b',
  '#172033',
  '#0f172a',
  '#0a0f1c',
]

export const MONO_STACK = "'JetBrains Mono', 'Fira Code', ui-monospace, monospace"

export const theme: MantineThemeOverride = createTheme({
  primaryColor: 'primary',
  primaryShade: { light: 7, dark: 5 },
  colors: {
    primary: PRIMARY_SHADES,
    secondary: SECONDARY_SHADES,
    cyan: SECONDARY_SHADES,
    dark: DARK_SHADES,
  },
  fontFamily: "'Readex Pro', sans-serif",
  fontFamilyMonospace: MONO_STACK,
  // Page titles (h3 size, used by PageHeader) are a clear step above the 14px body and the sidebar; they were the
  // same size and nearly the same weight.
  headings: {
    fontFamily: "'Readex Pro', sans-serif",
    fontWeight: '500',
    sizes: {
      h3: { fontSize: rem(22), lineHeight: '1.3', fontWeight: '600' },
    },
  },
  defaultRadius: 'sm',
  cursorType: 'pointer',
  black: '#0a0f1c',
  white: '#f8fafc',
  fontSizes: { xs: rem(11), sm: rem(12.5), md: rem(14), lg: rem(16), xl: rem(18) },
  spacing: { xs: rem(6), sm: rem(10), md: rem(14), lg: rem(20), xl: rem(28) },
  other: {
    primaryHex: '#1f5ca9',
    secondaryHex: '#00afef',
    chartPalette: ['#00afef', '#4a89d1', '#f59e0b', '#34d399', '#f472b6', '#a78bfa'],
  },
  components: {
    Button: { defaultProps: { size: 'compact-md' } },
    Badge: {
      defaultProps: { radius: 'sm', variant: 'light' },
      // Mantine's xs and sm badges are 9px and 10px, below what is comfortably readable (and where the dark
      // scheme's contrast failures were). Keep the sizes' order but lift both to 11px.
      styles: (_theme: unknown, props: { size?: unknown }) =>
        props.size === 'xs'
          ? { root: { fontSize: rem(11), height: rem(18) } }
          : props.size === 'sm'
            ? { root: { fontSize: rem(11), height: rem(20) } }
            : {},
    },
    Paper: { defaultProps: { withBorder: true, radius: 'md' } },
    Tabs: { defaultProps: { variant: 'default' } },
    SegmentedControl: { defaultProps: { size: 'xs' } },
    Tooltip: { defaultProps: { withArrow: true, openDelay: 250 } },
    Code: { styles: { root: { fontFamily: MONO_STACK } } },
  },
})

/**
 * WCAG AA fixes for Mantine's light scheme. Its defaults miss 4.5:1 on small text: `dimmed` is
 * gray-6 (3.2:1 on the page background) and a light-variant badge's text is the plain shade 9
 * (2.7-4.5:1 on its tint), and `error` is red-6 (3.1:1). Dark scheme defaults already pass, so only light is overridden.
 */
const LIGHT_VARIANT_COLORS = [...Object.keys(DEFAULT_THEME.colors), 'primary', 'secondary']

export const cssVariablesResolver: CSSVariablesResolver = () => ({
  variables: {},
  dark: {
    // Small dimmed text on the raised surfaces (selected rows, hover tints) measured 4.0:1 with the stock value.
    '--mantine-color-dimmed': '#a8b5c8',
  },
  light: {
    // Cards and tables get their own slate tint (see the surface rules in global.css): Mantine's light cards are
    // the same near-white as the page, which left them indistinguishable. The page itself is unchanged.
    '--ot-surface': '#eef2f7',
    '--ot-surface-strong': '#e2e8f0',
    '--ot-surface-shadow': '0 1px 2px rgb(15 23 42 / 0.06)',
    // Hover and selected tints must stay visible on those surfaces (Mantine's gray-0 is lighter than them).
    '--mantine-color-default-hover': '#e2e8f0',
    '--mantine-color-dimmed': '#5c636a',
    '--mantine-color-error': '#c92a2a',
    ...Object.fromEntries(
      LIGHT_VARIANT_COLORS.map((name) => [
        `--mantine-color-${name}-light-color`,
        `color-mix(in srgb, var(--mantine-color-${name}-9), black 30%)`,
      ]),
    ),
  },
})
