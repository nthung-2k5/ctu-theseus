import { type Page } from '../../../../web/node_modules/@playwright/test'
import { WORK, api, login, newPage, USER_A, sleep } from './harness'

export const FIX = `${WORK}/fixtures`

/** A page signed in as user A (the account FR-01_01 created). */
export async function asA() {
  const p = await newPage()
  await login(p.page, USER_A.email, USER_A.password)
  await p.page.waitForURL('**/projects')
  return p
}
export async function createProjectApi(page: Page, name: string, task: string) {
  // idempotent: a project left by an earlier run of the same case is removed first
  const old = (await api(page, 'get', '/api/projects')).body.projects.filter((p: any) => p.name === name)
  for (const p of old) await api(page, 'delete', `/api/projects/${p.id}`)
  const r = await api(page, 'post', '/api/projects', { name, description: '', task })
  if (r.status !== 200) throw new Error(`create project ${name}: ${r.status} ${r.text.slice(0, 100)}`)
  return r.body.project.id as string
}
export async function projectInfo(page: Page, id: string) {
  const r = await api(page, 'get', `/api/projects/${id}`)
  return r.body.project
}
export async function classIds(page: Page, id: string) {
  const r = await api(page, 'get', `/api/projects/${id}/classes`)
  return Object.fromEntries(r.body.classes.map((c: any) => [c.name, c.classId])) as Record<string, string>
}
export async function items(page: Page, id: string, params = '') {
  const r = await api(page, 'get', `/api/projects/${id}/items?perPage=200${params}`)
  return (r.body.items ?? []) as any[]
}
export async function findProject(page: Page, name: string) {
  const r = await api(page, 'get', '/api/projects')
  return r.body.projects.find((p: any) => p.name === name)?.id as string | undefined
}
export const openAdd = async (page: Page, pid: string) => {
  await page.goto(`/project/${pid}/data?add=true`)
  const dlg = page.getByRole('dialog', { name: 'Add data' })
  await dlg.waitFor()
  return dlg
}
export const flat = async (loc: { innerText: () => Promise<string> }) => (await loc.innerText()).replace(/\s+/g, ' ')
export { sleep }

/** Items per split of a snapshot, from GET /api/versions/{id}. */
export async function versionSplits(page: Page, versionId: string) {
  const v = (await api(page, 'get', `/api/versions/${versionId}`)).body.version
  return { itemCount: v.itemCount as number, ...Object.fromEntries(v.splits.map((s: any) => [s.splitType, s.itemCount])) } as { itemCount: number; train: number; validation: number; test: number }
}
