/**
 * Share as an app, as a user who will not set anything up meets it: the owner shares a trained model, the app opens
 * from the link (served by the API, on another origin than the web app), passes its own self-check, and stops
 * working when the owner stops sharing.
 */

import { fileURLToPath } from 'node:url'
import { expect, test } from '@playwright/test'
import { addCsvRows, autoSplit, buildSnapshot, createProject, register, trainWithDefaults } from './support'

const CSV = fileURLToPath(new URL('./fixtures/tabular.csv', import.meta.url))
const ROWS = 60

test('share a trained model as an app, open it from its link, then stop sharing', async ({ page, context }) => {
  await register(page)
  const projectId = await createProject(page, 'E2E hosted app', 'Tabular', /^Tabular Classification/)

  await page.goto(`/project/${projectId}/data?tab=classes`)
  const newClass = page.getByRole('textbox', { name: 'New class name' })
  for (const name of ['small', 'large']) {
    await newClass.fill(name)
    await newClass.press('Enter')
  }
  await page.getByRole('button', { name: 'Save classes' }).click()
  await expect(page.getByText('Classes saved')).toBeVisible()
  await addCsvRows(page, projectId, CSV, ROWS, 'size')
  await autoSplit(page, projectId)
  await buildSnapshot(page, projectId, 'v1')
  const runId = await trainWithDefaults(page, projectId)

  await page.goto(`/project/${projectId}/training/${runId}/export`)
  const share = page.getByTestId('share-app')
  await share.getByRole('button', { name: 'Share as an app' }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Share as an app' }).click()
  await expect(share.getByText('Live')).toBeVisible({ timeout: 180_000 })
  // The bundle it serves is the Progressive Web App export, which the download list now shows as built.
  await expect(page.getByTestId('export-format-pwa_app').getByRole('link', { name: 'Download' })).toBeVisible()

  const link = await share.getByRole('link', { name: 'Open the app' }).getAttribute('href')
  expect(link).toMatch(/\/apps\/[A-Za-z0-9_-]{22}\/$/)
  expect(new URL(link as string).origin).not.toBe(new URL(page.url()).origin)

  const app = await context.newPage()
  await app.goto(link as string)
  await app.getByRole('button', { name: 'Run built-in self-check' }).click()
  await expect(app.locator('#verify-result')).not.toHaveText('Running…', { timeout: 150_000 })
  await expect(app.locator('#verify-result')).toHaveText(/^OK/)

  await share.getByRole('button', { name: 'Stop sharing' }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Stop sharing' }).click()
  await expect(share.getByRole('button', { name: 'Share as an app' })).toBeVisible()
  const gone = await page.request.get(link as string)
  expect(gone.status()).toBe(404)
})
