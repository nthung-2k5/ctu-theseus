/** Opens each exported PWA bundle and runs the app's built-in self-check against the platform's own prediction. */

import { readFile } from 'node:fs/promises'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import path from 'node:path'
import { expect, test } from '@playwright/test'

const ROOT = process.env.PWA_BUNDLE_DIR
// The bundles test_client_bundles.py writes: an image classifier, a detector, the scikit-learn table models and a
// TF-IDF text model.
const PWA_BUNDLES = [
  'pwa-image',
  'pwa-detector',
  'pwa-classifier',
  'pwa-ridge',
  'pwa-kmeans',
  'pwa-isolation_forest',
  'pwa-text_columns',
  'pwa-sklearn_text',
]

const TYPES: Record<string, string> = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.webmanifest': 'application/manifest+json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.txt': 'text/plain; charset=utf-8',
  '.onnx': 'application/octet-stream',
}

/** A static server for one bundle folder, as the README tells a user to run one. */
async function serve(folder: string): Promise<Server> {
  const server = createServer(async (request, response) => {
    const relative = decodeURIComponent(new URL(request.url ?? '/', 'http://localhost').pathname).slice(1)
    const file = path.join(folder, relative || 'index.html')
    if (!file.startsWith(folder)) {
      response.writeHead(404).end()
      return
    }
    try {
      const body = await readFile(file)
      response.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'text/plain' }).end(body)
    } catch {
      response.writeHead(404).end()
    }
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  return server
}

test.describe('exported PWA bundles', () => {
  test.skip(!ROOT, 'set PWA_BUNDLE_DIR to the bundles written by server/tests/test_client_bundles.py')

  for (const name of PWA_BUNDLES) {
    test(`${name} passes its own self-check`, async ({ page }) => {
      const server = await serve(path.resolve(ROOT ?? '', name))
      try {
        await page.goto(`http://127.0.0.1:${(server.address() as AddressInfo).port}/`)
        await page.getByRole('button', { name: 'Run built-in self-check' }).click()
        await expect(page.locator('#verify-result')).not.toHaveText('Running…', { timeout: 150_000 })
        await expect(page.locator('#verify-result')).toHaveText(/^OK/)
      } finally {
        server.close()
      }
    })
  }
})
