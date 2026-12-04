/**
 * Case studies (Chương 4, @sec:test-cases): three public datasets taken from raw files to a trained, evaluated and
 * exported model through the web interface alone, in a real browser, with every setting left at its default.
 *
 *   cd web && bun run ../docs/thesis/experiments/cases/run.ts <bank|beans|vsfc> [...]
 *
 * Every user action (a click, a typed value, a picked file or option) goes through `act`, which counts it and logs
 * what it was; reading results back for the record uses the API and is not counted. The stack must be running (API
 * at $API, built web at $BASE) and the data prepared by prepare.py in $CASES/data. Results are merged into
 * ../results/case_studies.json; the platform's own predictions for the test split are saved next to the data for
 * clients.py and baseline.py.
 */
import { chromium, type Locator, type Page } from '../../../../web/node_modules/@playwright/test'
import { execSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'

const BASE = process.env.BASE ?? 'http://localhost:4173'
const API = process.env.API ?? 'http://127.0.0.1:8010'
const CASES = process.env.CASES ?? 'E:/omnitrain-cases'
const DATA = `${CASES}/data`
const OUT = `${CASES}/out`
const SUMMARY = JSON.parse(readFileSync(`${DATA}/summary.json`, 'utf8'))
/** Items in the draft once splits up to and including `s` are uploaded. */
const upTo = (id: 'bank' | 'vsfc', s: string) => csvSplits.slice(0, csvSplits.indexOf(s as any) + 1).reduce((n, x) => n + SUMMARY[id].splits[x].rows, 0)
const RESULTS = path.resolve(import.meta.dir, '../results/case_studies.json')
// a test account of this local stack, created by the script if missing (not a real person's credentials)
const USER = { name: 'Người dùng thử', email: 'case@example.com', password: 'Casestudy123' }

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
async function poll<T>(fn: () => Promise<T | undefined>, timeoutMs: number, everyMs = 2000): Promise<T> {
  const end = Date.now() + timeoutMs
  for (;;) {
    const v = await fn()
    if (v !== undefined) return v
    if (Date.now() > end) throw new Error(`timed out after ${Math.round(timeoutMs / 1000)} s`)
    await sleep(everyMs)
  }
}

function source() {
  const root = path.resolve(import.meta.dir, '../../../..')
  const commit = execSync('git rev-parse --short HEAD', { cwd: root }).toString().trim()
  const clean = execSync('git status --porcelain -- server web schema', { cwd: root }).toString().trim() === ''
  return { commit, workingTreeClean: clean, browser: 'Chromium (Playwright), 1280x900' }
}
function saveCase(id: string, entry: unknown) {
  const all = existsSync(RESULTS) ? JSON.parse(readFileSync(RESULTS, 'utf8')) : { cases: {} }
  all.source = source()
  all.cases[id] = entry
  writeFileSync(RESULTS, JSON.stringify(all, null, 2) + '\n')
}

/** One user action: counted, labelled, and given a short pause so the UI settles as it would for a person. */
class Actions {
  log: { step: string; action: string }[] = []
  step = ''
  async act(action: string, fn: () => Promise<unknown>) {
    this.log.push({ step: this.step, action })
    await fn()
    await sleep(400)
  }
  byStep() {
    const out: Record<string, number> = {}
    for (const a of this.log) out[a.step] = (out[a.step] ?? 0) + 1
    return out
  }
}

async function api(page: Page, method: 'get' | 'post' | 'put' | 'delete', url: string, data?: unknown) {
  const r = await page.request[method](url, data === undefined ? undefined : { data })
  const text = await r.text()
  let body: any = null
  try { body = JSON.parse(text) } catch {}
  if (!r.ok()) throw new Error(`${method.toUpperCase()} ${url}: ${r.status()} ${text.slice(0, 200)}`)
  return body
}

interface Spec {
  id: 'bank' | 'beans' | 'vsfc'
  name: string
  modality: string
  task: RegExp
  taskId: string
  /** Puts the three splits into the project, through the Add data dialog. */
  addData: (page: Page, a: Actions, pid: string) => Promise<void>
  itemCount: number
  /** Runs the trained model on the test split the way a user of the platform would; returns rows {label, prediction}. */
  predictTest: (page: Page, a: Actions, pid: string, rid: string) => Promise<{ how: string; rows: { label: string; prediction: string }[]; seconds: number; refusedFirst?: string | null }>
  /** One prediction on the Try tab, typed or picked by hand. */
  tryOne: (page: Page, a: Actions) => Promise<string>
  exportFormat: string
}

const csvSplits = ['train', 'validation', 'test'] as const
const splitLabel = { train: 'Train', validation: 'Validation', test: 'Test' } as const

async function pickOption(page: Page, a: Actions, box: Locator, option: string, what: string) {
  await a.act(`open ${what}`, () => box.click())
  await a.act(`choose ${what} "${option}"`, () => page.getByRole('option', { name: option, exact: true }).locator('visible=true').first().click())
}

async function openAddData(page: Page, a: Actions, pid: string) {
  await page.goto(`/project/${pid}/data`)
  await sleep(1500)
  await a.act('open Add data', () => page.getByRole('button', { name: 'Add data' }).first().click())
  const dlg = page.getByRole('dialog', { name: 'Add data' })
  await dlg.waitFor()
  return dlg
}

async function draftCount(page: Page, pid: string) {
  return ((await api(page, 'get', `/api/projects/${pid}`)).project.dataset.draft?.itemCount ?? 0) as number
}

/**
 * Waits for an upload to land: the draft holds at least `expected` items less the duplicates the platform drops (it
 * keeps one copy of identical items), and the count has not moved for 30 seconds.
 */
async function settled(page: Page, pid: string, expected: number, timeoutMs = 2_400_000) {
  let last = -1, since = Date.now()
  return poll(async () => {
    const n = await draftCount(page, pid)
    if (n !== last) { last = n; since = Date.now(); return undefined }
    return n >= expected * 0.995 && Date.now() - since > 30_000 ? n : undefined
  }, timeoutMs, 3000)
}

async function createClasses(page: Page, a: Actions, pid: string, names: string[]) {
  await page.goto(`/project/${pid}/data`)
  await sleep(1200)
  await a.act('open Classes tab', () => page.getByRole('tab', { name: 'Classes' }).click())
  const input = page.getByRole('textbox', { name: 'New class name' })
  for (const n of names) {
    await a.act(`type class "${n}"`, () => input.fill(n))
    await a.act('press Enter', () => input.press('Enter'))
  }
  await a.act('Save classes', () => page.getByRole('button', { name: 'Save classes' }).click())
  await poll(async () => ((await api(page, 'get', `/api/projects/${pid}/classes`)).classes.length === names.length ? true : undefined), 20_000, 500)
}

/** Reads a CSV the platform returned (batch predictions); quoted fields allowed. */
function parseCsv(text: string): Record<string, string>[] {
  const rows: string[][] = []
  let row: string[] = [], cell = '', q = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++ } else q = false } else cell += c; continue }
    if (c === '"') q = true
    else if (c === ',') { row.push(cell); cell = '' }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cell); rows.push(row); row = []; cell = '' }
    else cell += c
  }
  if (cell || row.length) { row.push(cell); rows.push(row) }
  const [head, ...rest] = rows.filter((r) => r.length > 1 || r[0] !== '')
  return rest.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ''])))
}

/** Try tab, Batch: upload the test CSV as it is and download the scored file. */
async function batchOnTest(page: Page, a: Actions, pid: string, rid: string, file: string, labelColumn: string) {
  await page.goto(`/project/${pid}/training/${rid}/try`)
  await sleep(1500)
  await a.act('switch Try to Batch', () => page.getByText('Batch', { exact: true }).first().click())
  await a.act('pick test.csv', () => page.locator('input[type="file"][accept*="csv"]').setInputFiles(file))
  let t0 = Date.now()
  await a.act('Run Batch', () => page.getByRole('button', { name: 'Run Batch' }).click())
  const scoredText = page.getByText(/row\(s\) scored/).first()
  const refused = page.getByText(/needs a column named/).first()
  await scoredText.or(refused).waitFor({ timeout: 300_000 })
  let renamedFrom: string | null = null
  let message: string | null = null
  if (await refused.isVisible()) {
    // What a user does with that message: open the file in a spreadsheet, rename the header, upload it again.
    message = (await refused.innerText()).trim()
    const wanted = message.match(/needs a column named "([^"]+)"/)?.[1]
    const lines = readFileSync(file, 'utf8').split(/\r?\n/)
    const header = lines[0].split(',')
    renamedFrom = header.find((h) => h !== labelColumn) ?? header[0]
    lines[0] = header.map((h) => (h === renamedFrom ? wanted : h)).join(',')
    const renamed = file.replace(/\.csv$/, `_${wanted}.csv`)
    writeFileSync(renamed, lines.join('\n'))
    a.log.push({ step: a.step, action: `rename column "${renamedFrom}" to "${wanted}" in a spreadsheet (outside the platform)` })
    await a.act('clear the file', () => page.getByRole('button', { name: 'Clear' }).click())
    await a.act(`pick ${path.basename(renamed)}`, () => page.locator('input[type="file"][accept*="csv"]').setInputFiles(renamed))
    t0 = Date.now()
    await a.act('Run Batch', () => page.getByRole('button', { name: 'Run Batch' }).click())
    await scoredText.waitFor({ timeout: 300_000 })
  }
  const seconds = (Date.now() - t0) / 1000
  const downloading = page.waitForEvent('download', { timeout: 60_000 })
  await a.act('Download Results', () => page.getByText('Download Results').click())
  const scored = parseCsv(readFileSync(await (await downloading).path(), 'utf8'))
  const predCol = Object.keys(scored[0]).find((k) => /_predictions$/.test(k))
  if (!predCol) throw new Error(`no prediction column in ${Object.keys(scored[0]).join(',')}`)
  return { how: `Try > Batch, column ${predCol}`, rows: scored.map((r) => ({ label: r[labelColumn], prediction: r[predCol] })), seconds, refusedFirst: message }
}

const SPECS: Record<string, Spec> = {
  bank: {
    id: 'bank', name: 'Bank Marketing', modality: 'Tabular', task: /Tabular Classification/, taskId: 'tabular_classification',
    itemCount: 45_211,
    async addData(page, a, pid) {
      await createClasses(page, a, pid, ['no', 'yes'])
      for (const s of csvSplits) {
        const dlg = await openAddData(page, a, pid)
        await a.act(`pick ${s}.csv`, () => dlg.locator('input[type="file"][accept*="csv"]').setInputFiles(`${DATA}/bank/${s}.csv`))
        await pickOption(page, a, dlg.getByRole('combobox', { name: 'Target column' }), 'y', 'target column')
        await pickOption(page, a, dlg.getByRole('textbox', { name: 'Split' }).or(dlg.getByRole('combobox', { name: 'Split' })).first(), splitLabel[s], 'split')
        await a.act('Add rows', () => dlg.getByRole('button', { name: /^Add \d+ row/ }).click())
        await a.act('Upload', () => dlg.getByRole('button', { name: /^Upload/ }).click({ timeout: 120_000 }))
        await settled(page, pid, upTo('bank', s))
      }
    },
    predictTest: (page, a, pid, rid) => batchOnTest(page, a, pid, rid, `${DATA}/bank/test.csv`, 'y'),
    async tryOne(page, a) {
      // A table row is typed as one JSON object (the Try tab has no per-column form): the first row of test.csv.
      const [head, first] = readFileSync(`${DATA}/bank/test.csv`, 'utf8').split(/\r?\n/)
      const keys = head.split(','), cells = first.split(',')
      const record = Object.fromEntries(keys.map((k, i) => [k, cells[i]]).filter(([k]) => k !== 'y').map(([k, v]) => [k, Number.isNaN(Number(v)) ? v : Number(v)]))
      await a.act('type the row as JSON', () => page.getByPlaceholder('{"age": 34, "income": 52000}').fill(JSON.stringify(record)))
      await a.act('Run Inference', () => page.getByRole('button', { name: /Run Inference|Predict/ }).first().click())
      await sleep(2500)
      return (await page.locator('main').innerText()).replace(/\s+/g, ' ').match(/PREDICTION[^A-Za-z]*(?:CLASS )?(\w+)/i)?.[1] ?? ''
    },
    exportFormat: 'python_devkit',
  },
  vsfc: {
    id: 'vsfc', name: 'UIT-VSFC', modality: 'Text', task: /Text Classification/, taskId: 'text_classification',
    itemCount: 16_175,
    async addData(page, a, pid) {
      for (const s of csvSplits) {
        const dlg = await openAddData(page, a, pid)
        await pickOption(page, a, dlg.getByRole('textbox', { name: 'Split' }).or(dlg.getByRole('combobox', { name: 'Split' })).first(), splitLabel[s], 'split')
        await a.act('open Import files', () => dlg.getByRole('tab', { name: 'Import files' }).click())
        await a.act(`pick ${s}.csv`, () => dlg.locator('input[type="file"]').first().setInputFiles(`${DATA}/vsfc/${s}.csv`))
        await sleep(1500)
        await pickOption(page, a, dlg.getByRole('combobox', { name: 'Text column' }).or(dlg.getByRole('textbox', { name: 'Text column' })).first(), 'sentence', 'text column')
        await pickOption(page, a, dlg.getByRole('combobox', { name: 'Class column' }).or(dlg.getByRole('textbox', { name: 'Class column' })).first(), 'sentiment', 'class column')
        const create = dlg.getByRole('checkbox', { name: /missing class/ })
        if (await create.count()) await a.act('tick "create missing classes"', () => create.check({ force: true }))
        await a.act('Add rows', () => dlg.getByRole('button', { name: /^Add \d+ row/ }).click())
        await a.act('Upload', () => dlg.getByRole('button', { name: /^Upload/ }).click({ timeout: 120_000 }))
        const confirm = page.getByRole('button', { name: 'Create and upload' })
        if (await confirm.waitFor({ timeout: 8000 }).then(() => true, () => false)) await a.act('Create and upload', () => confirm.click())
        await settled(page, pid, upTo('vsfc', s))
      }
    },
    predictTest: (page, a, pid, rid) => batchOnTest(page, a, pid, rid, `${DATA}/vsfc/test.csv`, 'sentiment'),
    async tryOne(page, a) {
      const box = page.getByRole('textbox').last()
      await a.act('type a sentence', () => box.fill('thầy giảng bài rất dễ hiểu và nhiệt tình'))
      await a.act('Run Inference', () => page.getByRole('button', { name: /Run Inference|Predict/ }).first().click())
      await sleep(2500)
      return (await page.locator('main').innerText()).replace(/\s+/g, ' ').match(/PREDICTION[^A-Za-z]*(?:CLASS )?(\w+)/i)?.[1] ?? ''
    },
    exportFormat: 'python_devkit',
  },
  beans: {
    id: 'beans', name: 'Beans', modality: 'Vision', task: /Image Classification/, taskId: 'image_classification',
    itemCount: 1_295,
    async addData(page, a, pid) {
      // one drop of the folder: split/class/file; the classes are created from the folder names
      const dlg = await openAddData(page, a, pid)
      await a.act('drop the beans folder', () => dlg.locator('input[type="file"][webkitdirectory]').setInputFiles(`${DATA}/beans`))
      await sleep(8000)
      await a.act('Upload', () => dlg.getByRole('button', { name: /^Upload/ }).click({ timeout: 120_000 }))
      const confirm = page.getByRole('button', { name: 'Create and upload' })
      if (await confirm.waitFor({ timeout: 20_000 }).then(() => true, () => false)) await a.act('Create and upload', () => confirm.click())
      await settled(page, pid, 1_295)
    },
    async predictTest(page, _a, _pid, rid) {
      // an application calling the prediction API with a key, one image per request (not counted as UI actions)
      const key = await api(page, 'post', '/api/keys', { name: 'case-beans' })
      const token = key.key
      if (!token) throw new Error(`no key in ${JSON.stringify(key).slice(0, 200)}`)
      const rows: { file: string; label: string; prediction: string; ms: number }[] = []
      const t0 = Date.now()
      for (const cls of readdirSync(`${DATA}/beans/test`)) {
        for (const f of readdirSync(`${DATA}/beans/test/${cls}`)) {
          const form = new FormData()
          form.append('file', new Blob([readFileSync(`${DATA}/beans/test/${cls}/${f}`)], { type: 'image/jpeg' }), f)
          const s = performance.now()
          for (let attempt = 0; ; attempt++) {
            const r = await fetch(`${API}/api/v1/predict/${rid}`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: form })
            if ((r.status === 429 || r.status === 503) && attempt < 20) { await sleep(Number(r.headers.get('retry-after') ?? 5) * 1000); continue }
            const body: any = await r.json()
            if (!r.ok) throw new Error(`predict ${r.status} ${JSON.stringify(body).slice(0, 200)}`)
            rows.push({ file: f, label: cls, prediction: body.output?.classes?.[0]?.label ?? JSON.stringify(body).slice(0, 80), ms: performance.now() - s })
            break
          }
        }
      }
      return { how: 'POST /api/v1/predict/{runId} with an API key, one image per request', rows, seconds: (Date.now() - t0) / 1000 }
    },
    async tryOne(page, a) {
      await a.act('pick an image', () => page.locator('input[type="file"]').first().setInputFiles(`${DATA}/beans/test/bean_rust/${readdirSync(`${DATA}/beans/test/bean_rust`)[0]}`))
      await a.act('Run Inference', () => page.getByRole('button', { name: 'Run Inference' }).click())
      await sleep(4000)
      return (await page.locator('main').innerText()).replace(/\s+/g, ' ').match(/PREDICTION · CLASS (\w+)/)?.[1] ?? ''
    },
    exportFormat: 'python_devkit',
  },
}

async function runCase(spec: Spec) {
  const browser = await chromium.launch()
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, baseURL: BASE, locale: 'en-US', acceptDownloads: true })
  const page = await context.newPage()
  page.setDefaultTimeout(60_000)
  const a = new Actions()
  const timing: Record<string, number> = {}
  const t = async <T,>(name: string, fn: () => Promise<T>) => { const s = Date.now(); const v = await fn(); timing[name] = (Date.now() - s) / 1000; return v }
  mkdirSync(`${OUT}/${spec.id}`, { recursive: true })
  try {
    // sign in (the account is made once, through the API, before the first case; signing in is not counted)
    await page.goto('/login')
    const probe = await page.request.post('/api/auth/login', { data: { email: USER.email, password: USER.password } })
    if (!probe.ok()) {
      const reg = await page.request.post('/api/auth/register', { data: USER })
      if (reg.status() !== 201) throw new Error(`register ${reg.status()}`)
    }
    await page.context().clearCookies()
    await page.getByPlaceholder('you@example.com').fill(USER.email)
    await page.getByLabel('Password', { exact: true }).fill(USER.password)
    await page.locator('button[type="submit"]').click()
    await page.waitForURL('**/projects')
    for (const p of (await api(page, 'get', '/api/projects')).projects.filter((q: any) => q.name === spec.name || q.name.startsWith('probe'))) await api(page, 'delete', `/api/projects/${p.id}`)
    const started = Date.now()

    a.step = 'project'
    await page.goto('/projects'); await sleep(1200)
    await a.act('New project', () => page.getByRole('button', { name: 'New project' }).first().click())
    await a.act('type project name', () => page.getByLabel('Project name').fill(spec.name))
    await a.act(`pick modality ${spec.modality}`, () => page.getByRole('radio', { name: spec.modality, exact: true }).locator('visible=true').first().click())
    await a.act('pick task', () => page.getByRole('radio', { name: spec.task }).locator('visible=true').first().click())
    const created = page.waitForResponse((r) => r.url().endsWith('/api/projects') && r.request().method() === 'POST')
    await a.act('Create Project', () => page.getByRole('button', { name: 'Create Project' }).click())
    const pid = (await (await created).json()).project.id as string
    await sleep(1500)

    a.step = 'data'
    await t('data', () => spec.addData(page, a, pid))
    const draft = (await api(page, 'get', `/api/projects/${pid}`)).project.dataset.draft

    a.step = 'snapshot'
    await page.goto(`/project/${pid}/snapshots/new`); await sleep(1500)
    await a.act('type snapshot tag', () => page.getByLabel('Snapshot tag').fill('v1'))
    await a.act('Create snapshot', () => page.getByRole('button', { name: 'Create snapshot' }).click())
    const version = await t('snapshot', () => poll(async () => {
      const v = ((await api(page, 'get', `/api/projects/${pid}`)).project.dataset.versions as any[]).find((x) => x.versionTag === 'v1')
      if (v?.status === 'failed') throw new Error(`snapshot failed: ${v.failedMessage}`)
      return v?.status === 'ready' ? v : undefined
    }, 1_800_000, 3000))

    a.step = 'train'
    await page.goto(`/project/${pid}/training/new`); await sleep(2000)
    await a.act('type run name', () => page.getByRole('textbox', { name: /^Run name/ }).fill('run-1'))
    await a.act('pick snapshot v1', () => page.getByRole('radio', { name: /^v1/ }).click())
    const launched = page.waitForResponse((r) => r.url().endsWith('/train') && r.request().method() === 'POST')
    await a.act('Launch run', () => page.getByRole('button', { name: 'Launch run' }).click())
    const lr = await launched
    if (!lr.ok()) throw new Error(`launch ${lr.status()} ${(await lr.text()).slice(0, 200)}`)
    const rid = (await lr.json()).run.id as string
    const run = await t('train', () => poll(async () => {
      const r = (await api(page, 'get', `/api/runs/${rid}`)).run
      if (['failed', 'canceled'].includes(r.status)) throw new Error(`run ${r.status}: ${r.errorMessage ?? r.failedMessage ?? ''}`)
      return r.status === 'succeeded' ? r : undefined
    }, 4 * 3600_000, 5000))

    a.step = 'evaluate'
    await page.goto(`/project/${pid}/training/${rid}`); await sleep(1500)
    await a.act('open Evaluation tab', () => page.getByRole('tab', { name: /Evaluation/ }).first().click())
    await sleep(2500)
    await page.screenshot({ path: `${OUT}/${spec.id}/evaluation.png`, fullPage: true })
    const evaluation = (await api(page, 'get', `/api/runs/${rid}/evaluation`)).evaluation

    a.step = 'try'
    await page.goto(`/project/${pid}/training/${rid}/try`); await sleep(2000)
    const tried = await spec.tryOne(page, a)
    await page.screenshot({ path: `${OUT}/${spec.id}/try.png`, fullPage: true })

    a.step = 'use'
    const used = await t('predictTest', () => spec.predictTest(page, a, pid, rid))
    writeFileSync(`${OUT}/${spec.id}/platform_test_predictions.json`, JSON.stringify(used.rows))

    a.step = 'export'
    await page.goto(`/project/${pid}/training/${rid}/export`); await sleep(2000)
    const card = page.getByTestId(`export-format-${spec.exportFormat}`)
    if (await card.getByRole('button', { name: 'Build' }).count()) await a.act('Build export', () => card.getByRole('button', { name: 'Build' }).click())
    const link = card.getByRole('link', { name: 'Download' })
    await t('export', () => link.waitFor({ timeout: 900_000 }))
    const downloading = page.waitForEvent('download')
    await a.act('Download', () => link.click())
    const bundle = `${OUT}/${spec.id}/${spec.exportFormat}.zip`
    writeFileSync(bundle, readFileSync(await (await downloading).path()))
    const total = (Date.now() - started) / 1000

    const correct = used.rows.filter((r) => r.label === r.prediction).length
    saveCase(spec.id, {
      dataset: spec.name,
      task: spec.taskId,
      project: pid,
      run: rid,
      backend: run.backend,
      modelId: run.hyperparameters?.modelId ?? null,
      hyperparameters: run.hyperparameters,
      items: { draft: draft.itemCount, splits: draft.splitCounts, snapshot: version.itemCount },
      actions: { total: a.log.length, byStep: a.byStep(), log: a.log },
      seconds: { ...timing, total },
      evaluation: { split: evaluation?.split, score: run.evaluation?.score ?? null, overall: evaluation?.report?.overall ?? null, perClass: evaluation?.report?.perClass ?? null },
      tryPrediction: tried,
      platformOnTest: { how: used.how, rows: used.rows.length, correct, accuracy: correct / used.rows.length, seconds: used.seconds, refusedFirst: used.refusedFirst ?? null },
      bundle: path.basename(bundle),
    })
    console.log(`${spec.id}: ${a.log.length} actions, ${total.toFixed(0)} s, test accuracy via ${used.how}: ${(correct / used.rows.length).toFixed(4)}`)
  } catch (e) {
    await page.screenshot({ path: `${OUT}/${spec.id}/fail.png`, fullPage: true }).catch(() => {})
    console.log(`FAILED ${spec.id} at step "${a.step}" after ${a.log.length} actions: ${(e as Error).message}`)
    console.log(a.log.slice(-5))
    process.exitCode = 1
  } finally {
    await browser.close()
  }
}

for (const id of process.argv.slice(2)) {
  if (!SPECS[id]) throw new Error(`unknown case ${id}; cases: ${Object.keys(SPECS).join(' ')}`)
  await runCase(SPECS[id])
}
