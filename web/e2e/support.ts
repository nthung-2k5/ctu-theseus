/** Helpers shared by the end-to-end tests. */

import { expect, type Page } from '@playwright/test'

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
