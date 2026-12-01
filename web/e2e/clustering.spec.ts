/** Unsupervised, end to end: rows with no labels, k-means trained for real, a cluster on the Try tab and the report. */

import { fileURLToPath } from 'node:url'
import { expect, test } from '@playwright/test'
import {
  addCsvRows,
  autoSplit,
  buildSnapshot,
  createProject,
  predictRecord,
  register,
  trainWithDefaults,
} from './support'

const CSV = fileURLToPath(new URL('./fixtures/clusters.csv', import.meta.url))
const ROWS = 90

test('cluster rows that have no labels', async ({ page }) => {
  await register(page)
  const projectId = await createProject(page, 'E2E clustering', 'Tabular', /^Tabular Clustering/)

  // Nothing to label: no Classes tab.
  await page.goto(`/project/${projectId}/data`)
  await expect(page.getByRole('tab', { name: 'Browse' })).toBeVisible()
  await expect(page.getByRole('tab', { name: 'Classes' })).toHaveCount(0)

  await addCsvRows(page, projectId, CSV, ROWS, null)
  await autoSplit(page, projectId)
  await buildSnapshot(page, projectId, 'v1')
  const runId = await trainWithDefaults(page, projectId)

  const output = await predictRecord(page, projectId, runId, { x: 10.1, y: 9.8 })
  expect(output.kind).toBe('cluster')
  expect(output.scores).toHaveLength(3)
  await expect(page.getByTestId('cluster-result')).toHaveText(output.cluster)

  await page.goto(`/project/${projectId}/training/${runId}/evaluation`)
  await expect(page.getByText('Silhouette').first()).toBeVisible()
  await expect(page.getByTestId('cluster-sizes')).toBeVisible()
})
