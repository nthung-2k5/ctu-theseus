/** Helpers shared by the end-to-end tests. */

import { expect, type Page } from '@playwright/test'

export interface ProjectDetail {
  project: { dataset: { draft: { itemCount: number } | null; versions: { id: string; status: string }[] } }
}

/** A new account per test, so a test can run again against the same database. */
export async function register(page: Page): Promise<void> {
  const email = `e2e-${Date.now()}-${Math.floor(Math.random() * 1e6)}@example.test`
  await page.goto('/login?mode=register')
  await page.getByLabel('Full name').fill('E2E User')
  await page.getByPlaceholder('you@example.com').fill(email)
  // A test password for a throwaway account on a local stack.
  await page.getByLabel('Password', { exact: true }).fill('e2e-password-123')
  await page.getByLabel('Confirm password').fill('e2e-password-123')
  await page.locator('button[type="submit"]').click()
  await page.waitForURL('**/projects')
}

/** Creates a project through the dialog and returns its id. */
export async function createProject(page: Page, name: string, modality: string, task: RegExp): Promise<string> {
  await page.goto('/projects')
  await page.getByRole('button', { name: 'New project' }).first().click()
  await page.getByLabel('Project name').fill(name)
  await page.getByRole('radio', { name: modality, exact: true }).click()
  await page.getByRole('radio', { name: task }).click()
  const created = page.waitForResponse((r) => r.url().endsWith('/api/projects') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Create Project' }).click()
  const response = await created
  expect(response.ok()).toBe(true)
  return (await response.json()).project.id
}

/** Polls an API route, with the page's session, until `read` returns a value. */
export async function pollApi<T>(page: Page, url: string, read: (body: unknown) => T | undefined, timeout = 180_000) {
  let value: T | undefined
  await expect
    .poll(
      async () => {
        const response = await page.request.get(url)
        value = response.ok() ? read(await response.json()) : undefined
        return value !== undefined
      },
      { timeout, intervals: [1000, 2000, 3000] },
    )
    .toBe(true)
  return value as T
}

/**
 * Adds a CSV's rows through the Add data panel and waits until the draft holds them. `target` is the column that
 * holds each row's class; null for a task with nothing to label.
 */
export async function addCsvRows(page: Page, projectId: string, csv: string, rows: number, target: string | null) {
  await page.goto(`/project/${projectId}/data?add=true`)
  const drawer = page.getByRole('dialog', { name: 'Add data' })
  await drawer.locator('input[type="file"][accept*="csv"]').setInputFiles(csv)
  if (target) {
    await drawer.getByRole('combobox', { name: 'Target column' }).click()
    await page.getByRole('option', { name: target }).click()
  } else {
    await expect(drawer.getByText('Every column is a feature')).toBeVisible()
  }
  await drawer.getByRole('button', { name: `Add ${rows} row(s)` }).click()
  await drawer.getByRole('button', { name: new RegExp(`^Upload ${rows} `) }).click()
  await pollApi(page, `/api/projects/${projectId}`, (body) =>
    (body as ProjectDetail).project.dataset.draft?.itemCount === rows ? true : undefined,
  )
}

/** A fresh split of the whole draft, so every split has rows. */
export async function autoSplit(page: Page, projectId: string) {
  await page.goto(`/project/${projectId}/data`)
  await page.getByRole('button', { name: 'Auto-split' }).click()
  await page.getByRole('button', { name: 'Apply split' }).click()
  await expect(page.getByText('Auto-split complete')).toBeVisible()
}

/** Freezes the draft as a snapshot and returns its id once it is built. */
export async function buildSnapshot(page: Page, projectId: string, tag: string): Promise<string> {
  await page.goto(`/project/${projectId}/snapshots/new`)
  await page.getByLabel('Snapshot tag').fill(tag)
  await page.getByRole('button', { name: 'Create snapshot' }).click()
  return pollApi(page, `/api/projects/${projectId}`, (body) => {
    const version = (body as ProjectDetail).project.dataset.versions[0]
    expect(version?.status).not.toBe('failed')
    return version?.status === 'ready' ? version.id : undefined
  })
}

/** Trains with the defaults (the first backend and model, the only snapshot) and returns the finished run's id. */
export async function trainWithDefaults(page: Page, projectId: string): Promise<string> {
  await page.goto(`/project/${projectId}/training/new`)
  await page.getByRole('textbox', { name: /^Run name/ }).fill('baseline')
  const launched = page.waitForResponse((r) => r.url().endsWith('/train') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Launch run' }).click()
  const response = await launched
  expect(response.ok(), await response.text()).toBe(true)
  const { id } = (await response.json()).run as { id: string }
  await pollApi(page, `/api/runs/${id}/status`, (body) => {
    const { status } = body as { status: string }
    expect(['failed', 'canceled']).not.toContain(status)
    return status === 'succeeded' ? status : undefined
  })
  return id
}

/** Fills the Try tab's record input, runs it, and returns the prediction the server answered. */
export async function predictRecord(page: Page, projectId: string, runId: string, record: Record<string, number>) {
  await page.goto(`/project/${projectId}/training/${runId}/try`)
  await page.getByPlaceholder('{"age": 34, "income": 52000}').fill(JSON.stringify(record))
  const predicted = page.waitForResponse(
    (r) => r.url().endsWith(`/api/inference/${runId}`) && r.request().method() === 'POST',
  )
  await page.getByRole('button', { name: 'Run Inference' }).click()
  const response = await predicted
  expect(response.ok(), await response.text()).toBe(true)
  return (await response.json()).output
}
