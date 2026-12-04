/**
 * Runs the manual test cases of chapter 4 (functional.typ) against a running stack, in a real browser, and records
 * what was observed. One case = one `record(id, fn)`: `fn` drives the UI/API and returns the observed result in
 * words (it goes into the thesis table); it fails the case by throwing. Results are merged into
 * ../results/functional_cases.json, which functional.typ reads when the thesis is compiled.
 *
 *   cd web && bun run ../docs/thesis/experiments/functional/run.ts <group> ...
 */
import { chromium, type Browser, type BrowserContext, type Page } from '../../../../web/node_modules/@playwright/test'
import { execSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'

export const BASE = process.env.BASE ?? 'http://localhost:4173'
export const API = process.env.API ?? 'http://127.0.0.1:8010'
export const WORK = process.env.FUNC_WORK ?? 'C:/Users/ASUS/AppData/Local/Temp/claude/56d7dff9a4d482a2/9a54a705-089d-4c45-90e3-b2adffff99f6/scratchpad/func'
export const RESULTS = path.resolve(import.meta.dir, '../results/functional_cases.json')
export const ADMIN = { email: 'admin@omnitrain.local', password: 'admin12345' }
export const USER_A = { name: 'Nguyễn Văn A', email: 'a@example.com', password: 'Matkhau123' }

export type Verdict = 'dat' | 'khong-dat' | 'mot-phan'
interface Entry { actual: string; verdict: Verdict; ranAt: string; seconds: number }
interface File { source: { commit: string; workingTreeClean: boolean | null; browser: string }; cases: Record<string, Entry> }

function load(): File {
  if (existsSync(RESULTS)) return JSON.parse(readFileSync(RESULTS, 'utf8'))
  let commit = 'unknown'
  try { commit = execSync('git rev-parse --short HEAD', { cwd: path.resolve(import.meta.dir, '../../../..') }).toString().trim() } catch {}
  let workingTreeClean: boolean | null = null
  try { workingTreeClean = execSync('git status --porcelain -- server web schema', { cwd: path.resolve(import.meta.dir, '../../../..') }).toString().trim() === '' } catch {}
  return { source: { commit, workingTreeClean, browser: 'Chromium (Playwright)' }, cases: {} }
}

let current = load()
function save() { mkdirSync(path.dirname(RESULTS), { recursive: true }); writeFileSync(RESULTS, JSON.stringify(current, null, 2) + '\n') }

/** Thrown by a case that ran but did not see what was expected; `partial` marks "some of it happened". */
export class Failed extends Error { constructor(msg: string, public partial = false) { super(msg) } }
export function check(cond: unknown, message: string): asserts cond { if (!cond) throw new Failed(message) }

const only = new Set(process.argv.slice(3))
export async function record(id: string, fn: () => Promise<string | { text: string; partial: true }>) {
  if (only.size && !only.has(id)) return
  const t0 = Date.now()
  let entry: Entry
  try {
    const out = await fn()
    const partial = typeof out !== 'string'
    entry = { actual: partial ? out.text : out, verdict: partial ? 'mot-phan' : 'dat', ranAt: new Date().toISOString(), seconds: (Date.now() - t0) / 1000 }
  } catch (e) {
    const f = e instanceof Failed ? e : null
    for (const p of [...opened].reverse()) { if (!p.isClosed()) { await p.screenshot({ path: `${WORK}/fail-${id}.png` }).catch(() => {}); break } }
    entry = { actual: (e as Error).message.split('\n')[0].slice(0, 400), verdict: f?.partial ? 'mot-phan' : 'khong-dat', ranAt: new Date().toISOString(), seconds: (Date.now() - t0) / 1000 }
  }
  current = load(); current.cases[id] = entry; save()
  console.log(`${entry.verdict === 'dat' ? 'PASS' : entry.verdict === 'mot-phan' ? 'PART' : 'FAIL'} ${id} (${entry.seconds.toFixed(0)}s) ${entry.actual.slice(0, 160)}`)
}

let browser: Browser | null = null
const opened: Page[] = []
export async function newPage(width = 1280, height = 900): Promise<{ page: Page; context: BrowserContext }> {
  browser ??= await chromium.launch()
  const context = await browser.newContext({ viewport: { width, height }, baseURL: BASE, locale: 'en-US', acceptDownloads: true })
  const page = await context.newPage()
  page.setDefaultTimeout(30_000)
  opened.push(page)
  return { page, context }
}
export async function closeAll() { await browser?.close(); browser = null }

export async function login(page: Page, email: string, password: string) {
  await page.goto('/login')
  await page.getByPlaceholder('you@example.com').fill(email)
  await page.getByLabel('Password', { exact: true }).fill(password)
  await page.locator('button[type="submit"]').click()
}

/** An authenticated API session (cookie jar of the page's context) for set-up and for reading results. */
export async function api(page: Page, method: 'get' | 'post' | 'put' | 'patch' | 'delete', url: string, data?: unknown) {
  const r = await page.request[method](url, data === undefined ? undefined : { data })
  const text = await r.text()
  let body: any = null
  try { body = JSON.parse(text) } catch {}
  return { status: r.status(), body, text }
}

export async function poll<T>(fn: () => Promise<T | undefined>, timeoutMs = 120_000, everyMs = 1500): Promise<T> {
  const end = Date.now() + timeoutMs
  for (;;) {
    const v = await fn()
    if (v !== undefined) return v
    if (Date.now() > end) throw new Failed(`Hết thời gian chờ (${Math.round(timeoutMs / 1000)} giây)`)
    await new Promise((r) => setTimeout(r, everyMs))
  }
}
export const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
export function shot(page: Page, name: string) { return page.screenshot({ path: `${WORK}/${name}.png`, fullPage: false }) }

/** Cookie header of a page's session, for requests that Playwright's own request client cannot send under Bun. */
export async function cookieHeader(page: Page) {
  return (await page.context().cookies()).map((c) => `${c.name}=${c.value}`).join('; ')
}
/** POST /api/projects/{id}/upload with real files (multipart). */
export async function uploadFiles(page: Page, projectId: string, split: string, files: { name: string; path: string }[], extra: Record<string, string> = {}) {
  const form = new FormData()
  form.append('split', split)
  for (const [k, v] of Object.entries(extra)) form.append(k, v)
  for (const f of files) form.append('files', new Blob([readFileSync(f.path)], { type: 'image/jpeg' }), f.name)
  const r = await fetch(`${API}/api/projects/${projectId}/upload`, { method: 'POST', headers: { Cookie: await cookieHeader(page) }, body: form })
  return { status: r.status, body: await r.json().catch(() => null) }
}
