/**
 * The main path through the product, as a user takes it: sign up, make a tabular project, add labelled rows, freeze
 * a snapshot, train a model on it for real, try a prediction, and download the Python devkit.
 */

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from '@playwright/test'
import { unzipSync } from 'fflate'
import { createProject, pollApi, register } from './support'

const CSV = fileURLToPath(new URL('./fixtures/tabular.csv', import.meta.url))
const ROWS = 60

interface ProjectDetail {
  project: { dataset: { draft: { itemCount: number } | null; versions: { id: string; status: string }[] } }
}

test('train a tabular classifier and download it as a Python client', async ({ page }) => {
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

  await page.goto(`/project/${projectId}/data?add=true`)
  const drawer = page.getByRole('dialog', { name: 'Add data' })
  await drawer.locator('input[type="file"][accept*="csv"]').setInputFiles(CSV)
  await drawer.getByRole('combobox', { name: 'Target column' }).click()
  await page.getByRole('option', { name: 'size' }).click()
  await drawer.getByRole('button', { name: `Add ${ROWS} row(s)` }).click()
  await drawer.getByRole('button', { name: new RegExp(`^Upload ${ROWS} `) }).click()
  await pollApi(page, `/api/projects/${projectId}`, (body) =>
    (body as ProjectDetail).project.dataset.draft?.itemCount === ROWS ? true : undefined,
  )

  // A fresh split of the whole draft, so every split has rows of both classes.
  await page.goto(`/project/${projectId}/data`)
  await page.getByRole('button', { name: 'Auto-split' }).click()
  await page.getByRole('button', { name: 'Apply split' }).click()
  await expect(page.getByText('Auto-split complete')).toBeVisible()

  await page.goto(`/project/${projectId}/snapshots/new`)
  await page.getByLabel('Snapshot tag').fill('v1')
  await page.getByRole('button', { name: 'Create snapshot' }).click()
  await pollApi(page, `/api/projects/${projectId}`, (body) => {
    const version = (body as ProjectDetail).project.dataset.versions[0]
    expect(version?.status).not.toBe('failed')
    return version?.status === 'ready' ? version.id : undefined
  })

  // The defaults: scikit-learn, the first model, the only snapshot.
  await page.goto(`/project/${projectId}/training/new`)
  await page.getByRole('textbox', { name: /^Run name/ }).fill('baseline')
  const launched = page.waitForResponse((r) => r.url().endsWith('/train') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Launch run' }).click()
  const response = await launched
  expect(response.ok(), await response.text()).toBe(true)
  const run = (await response.json()).run as { id: string }
  const detail = await (await page.request.get(`/api/runs/${run.id}`)).json()
  expect(detail.run.backend).toBe('sklearn')
  await pollApi(page, `/api/runs/${run.id}/status`, (body) => {
    const { status } = body as { status: string }
    expect(['failed', 'canceled']).not.toContain(status)
    return status === 'succeeded' ? status : undefined
  })

  await page.goto(`/project/${projectId}/training/${run.id}/try`)
  await page
    .getByPlaceholder('{"age": 34, "income": 52000}')
    .fill(JSON.stringify({ length: 8.1, width: 7.9, height: 8.2, weight: 7.8 }))
  const predicted = page.waitForResponse(
    (r) => r.url().endsWith(`/api/inference/${run.id}`) && r.request().method() === 'POST',
  )
  await page.getByRole('button', { name: 'Run Inference' }).click()
  const prediction = await (await predicted).json()
  expect(prediction.output.classes[0].label).toBe('large')
  await expect(page.getByText('large').first()).toBeVisible()

  await page.goto(`/project/${projectId}/training/${run.id}/export`)
  const devkit = page.getByTestId('export-format-python_devkit')
  await devkit.getByRole('button', { name: 'Build' }).click()
  const downloadLink = devkit.getByRole('link', { name: 'Download' })
  await expect(downloadLink).toBeVisible({ timeout: 180_000 })
  const downloading = page.waitForEvent('download')
  await downloadLink.click()
  const files = unzipSync(readFileSync(await (await downloading).path()))
  expect(Object.keys(files)).toEqual(
    expect.arrayContaining(['model.onnx', 'preprocessing.json', 'omnitrain_client.py', 'verify.py', 'expected.json']),
  )
  const labels = new TextDecoder().decode(files['labels.txt'])
  expect(labels.split('\n').sort()).toEqual(['large', 'small'])
})
