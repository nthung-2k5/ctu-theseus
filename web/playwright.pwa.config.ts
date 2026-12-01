import { defineConfig, devices } from '@playwright/test'

/**
 * The exported PWA bundles' own self-check in a real browser. No web app and no API: the spec serves the bundles
 * `tests/test_client_bundles.py` wrote to PWA_BUNDLE_DIR. The bundles load onnxruntime-web from a CDN.
 */
export default defineConfig({
  testDir: './e2e',
  testMatch: 'pwa-bundle.spec.ts',
  timeout: 180_000,
  forbidOnly: !!process.env.CI,
  reporter: 'list',
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
