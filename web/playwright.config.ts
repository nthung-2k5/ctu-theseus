import { defineConfig, devices } from '@playwright/test'

/**
 * End-to-end tests of the built web app against a running API (and its Postgres and S3). They serve `dist/` with
 * `vite preview`, so run `bun run build` first, and set OMNITRAIN_API_PROXY to the API's address, e.g.
 * `OMNITRAIN_API_PROXY=http://127.0.0.1:8000 bun run e2e`. CI's `e2e` job shows the whole setup.
 */
export default defineConfig({
  testDir: './e2e',
  // The exported PWA's own check has a config of its own (playwright.pwa.config.ts).
  testIgnore: 'pwa-bundle.spec.ts',
  // Training and bundling run for real, so a step may take a while.
  timeout: 300_000,
  expect: { timeout: 30_000 },
  // One API process, one training lane: the tests would only queue behind each other.
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: 'http://localhost:4173',
    // A wrong selector fails in a minute instead of using up the test's whole time. Long waits use `expect` or the API.
    actionTimeout: 60_000,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    command: 'bunx vite preview --port 4173 --strictPort',
    url: 'http://localhost:4173',
    reuseExistingServer: !process.env.CI,
  },
})
