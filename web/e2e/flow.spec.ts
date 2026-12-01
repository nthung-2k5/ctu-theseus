/**
 * The main path through the product, as a user takes it: sign up, make a tabular project, add labelled rows, freeze
 * a snapshot, train a model on it for real, try a prediction, and download the Python devkit; then download the
 * snapshot itself as a dataset.
 */

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, type Locator, type Page, test } from '@playwright/test'
import { unzipSync } from 'fflate'
import {
  addCsvRows,
  autoSplit,
  buildSnapshot,
  createProject,
  predictRecord,
  register,
  trainWithDefaults,
} from './support'

const CSV = fileURLToPath(new URL('./fixtures/tabular.csv', import.meta.url))
const ROWS = 60
const text = (bytes: Uint8Array | undefined) => new TextDecoder().decode(bytes)

/** Clicks a download link and returns the zip's entries. */
async function download(page: Page, link: Locator) {
  await expect(link).toBeVisible({ timeout: 180_000 })
  const downloading = page.waitForEvent('download')
  await link.click()
  return unzipSync(readFileSync(await (await downloading).path()))
}

test('train a tabular classifier, download its Python client, and export the snapshot', async ({ page }) => {
  await register(page)
  const projectId = await createProject(page, 'E2E tabular', 'Tabular', /^Tabular Classification/)

  // The two classes the CSV's `size` column names.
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
  const versionId = await buildSnapshot(page, projectId, 'v1')

  const runId = await trainWithDefaults(page, projectId)
  const detail = await (await page.request.get(`/api/runs/${runId}`)).json()
  expect(detail.run.backend).toBe('sklearn')

  const output = await predictRecord(page, projectId, runId, { length: 8.1, width: 7.9, height: 8.2, weight: 7.8 })
  expect(output.classes[0].label).toBe('large')
  await expect(page.getByText('large').first()).toBeVisible()

  await page.goto(`/project/${projectId}/training/${runId}/export`)
  const devkit = page.getByTestId('export-format-python_devkit')
  await devkit.getByRole('button', { name: 'Build' }).click()
  const bundle = await download(page, devkit.getByRole('link', { name: 'Download' }))
  expect(Object.keys(bundle)).toEqual(
    expect.arrayContaining(['model.onnx', 'preprocessing.json', 'omnitrain_client.py', 'verify.py', 'expected.json']),
  )
  expect(text(bundle['labels.txt']).split('\n').sort()).toEqual(['large', 'small'])

  // The snapshot as a table (the default format), then raw.
  await page.goto(`/project/${projectId}/snapshots/${versionId}`)
  await page.getByRole('button', { name: 'Export', exact: true }).click()
  const table = await download(page, page.getByTestId('dataset-export-table').getByRole('link', { name: /^Download/ }))
  expect(Object.keys(table)).toEqual(expect.arrayContaining(['train.csv', 'train.jsonl', 'README.md']))
  // The label first, then the features, in the snapshot's order (Postgres's order of the stored JSON keys).
  const header = text(table['train.csv']).split('\n')[0].split(',')
  expect(header[0]).toBe('class')
  expect(header.slice(1).sort()).toEqual(['height', 'length', 'weight', 'width'])

  await page.getByRole('combobox', { name: 'Format' }).click()
  await page.getByRole('option', { name: 'Raw snapshot' }).click()
  await page.getByRole('button', { name: 'Export', exact: true }).click()
  const raw = await download(page, page.getByTestId('dataset-export-raw').getByRole('link', { name: /^Download/ }))
  const manifest = JSON.parse(text(raw['manifest.json']))
  expect(manifest.itemCount).toBe(ROWS)
  expect(Object.keys(raw)).toContain('dataset.parquet')
})
