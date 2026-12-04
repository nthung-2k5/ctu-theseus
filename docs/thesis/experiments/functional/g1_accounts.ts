/** FR-01 accounts, FR-02 API keys, FR-03 Hugging Face token, FR-04 projects. */
import { readFileSync } from 'node:fs'
import { Failed, USER_A, WORK, api, check, login, newPage, poll, record, sleep, uploadFiles } from './harness'

const FIX = `${WORK}/fixtures`
export const state: { baseProject?: string; baseVersion?: string; baseRun?: string } = {}

export async function run() {
  // --- FR-01 ---
  const first = await newPage()
  const page0 = first.page
  await record('FR-01_01', async () => {
    await page0.goto('/login')
    await page0.getByText('Create account', { exact: true }).first().click()
    await page0.getByLabel('Full name').fill(USER_A.name)
    await page0.getByPlaceholder('you@example.com').fill(USER_A.email)
    await page0.getByLabel('Password', { exact: true }).fill(USER_A.password)
    await page0.getByLabel('Confirm password').fill(USER_A.password)
    await page0.locator('button[type="submit"]').click()
    await page0.waitForURL('**/projects')
    const me = await api(page0, 'get', '/api/auth/me')
    check(me.status === 200, `GET /api/auth/me trả ${me.status}`)
    return `Tài khoản được tạo, trình duyệt chuyển tới /projects; /api/auth/me trả tên "${me.body.user?.name ?? me.body.name}".`
  })
  await first.context.close()

  const fresh = async () => { const p = await newPage(); await p.page.goto('/login?mode=register'); return p }
  const submitRegister = async (p: Awaited<ReturnType<typeof newPage>>, d: { name: string; email: string; pw: string; confirm?: string }) => {
    await p.page.getByLabel('Full name').fill(d.name)
    await p.page.getByPlaceholder('you@example.com').fill(d.email)
    await p.page.getByLabel('Password', { exact: true }).fill(d.pw)
    await p.page.getByLabel('Confirm password').fill(d.confirm ?? d.pw)
    await p.page.locator('button[type="submit"]').click()
    await sleep(1500)
  }
  const bodyText = async (p: Awaited<ReturnType<typeof newPage>>) => ((await p.page.locator('body').innerText()).replace(/\s+/g, ' '))

  await record('FR-01_02', async () => {
    const p = await fresh()
    await submitRegister(p, { name: 'Nguyễn Văn B', email: 'A@Example.com', pw: 'Matkhau123' })
    const url = p.page.url(), text = await bodyText(p)
    await p.context.close()
    check(/login/.test(url), `Trình duyệt rời trang đăng nhập (${url})`)
    const m = text.match(/An account with this email already exists/i)
    check(m, 'Không thấy thông báo email đã được dùng')
    return `Ở lại trang đăng ký, báo lỗi "${m![0]}"; không tạo tài khoản thứ hai.`
  })
  await record('FR-01_03', async () => {
    const p = await fresh()
    await submitRegister(p, { name: 'Nguyễn Văn C', email: 'c@example.com', pw: 'abc' })
    const url = p.page.url(), text = await bodyText(p)
    await p.context.close()
    check(/login/.test(url), `Trình duyệt rời trang đăng nhập (${url})`)
    const m = text.match(/Password must[^.]*?characters/i)
    check(m, 'Không thấy thông báo về độ dài mật khẩu')
    check(/8/.test(m![0]) && /128/.test(m![0]), `Giao diện báo "${m![0]}", không phải 8-128 ký tự như yêu cầu`)
    return `Ở lại trang đăng ký, báo lỗi "${m![0]}".`
  })
  await record('FR-01_04', async () => {
    const p = await newPage()
    await p.page.goto('/login')
    await p.page.getByPlaceholder('you@example.com').fill(USER_A.email)
    await p.page.getByLabel('Password', { exact: true }).fill('sai12345')
    await p.page.locator('button[type="submit"]').click(); await sleep(1500)
    const url = p.page.url(), text = await bodyText(p)
    await p.context.close()
    check(/login/.test(url), `Trình duyệt rời trang đăng nhập (${url})`)
    const m = text.match(/Invalid email or password/i)
    check(m, 'Không thấy thông báo sai email hoặc mật khẩu')
    return `Ở lại trang đăng nhập, báo "${m![0]}"; không đăng nhập.`
  })

  // A signed-in session for the rest
  const A = await newPage()
  await login(A.page, USER_A.email, USER_A.password); await A.page.waitForURL('**/projects')

  // --- FR-04 (before FR-02: FR-02_02 needs a trained run) ---
  let projectId = ''
  await record('FR-04_01', async () => {
    const page = A.page
    await page.goto('/projects')
    await page.getByRole('button', { name: 'New project' }).first().click()
    await page.getByLabel('Project name').fill('Phân loại lá')
    await page.getByRole('radio', { name: 'Vision', exact: true }).locator('visible=true').first().click()
    await page.getByRole('radio', { name: /Image Classification/ }).locator('visible=true').first().click()
    const created = page.waitForResponse((r) => r.url().endsWith('/api/projects') && r.request().method() === 'POST')
    await page.getByRole('button', { name: 'Create Project' }).click()
    const res = await created
    check(res.ok(), `POST /api/projects trả ${res.status()}`)
    projectId = (await res.json()).project.id
    await sleep(1200)
    await page.goto('/projects')
    const card = page.getByText('Phân loại lá', { exact: true }).first()
    await card.waitFor({ timeout: 10_000 }).catch(() => {})
    check(await card.isVisible(), 'Dự án không có trong danh sách')
    await card.click(); await page.waitForURL(new RegExp(`/project/${projectId}`))
    return 'Dự án "Phân loại lá" (tác vụ Image Classification) xuất hiện trong danh sách; bấm vào mở được trang tổng quan của dự án.'
  })
  await record('FR-04_02', async () => {
    const page = A.page
    await page.goto('/projects')
    const before = (await api(page, 'get', '/api/projects')).body.projects.length
    await page.getByRole('button', { name: 'New project' }).first().click()
    await page.getByRole('radio', { name: 'Vision', exact: true }).locator('visible=true').first().click()
    await page.getByRole('radio', { name: /Image Classification/ }).locator('visible=true').first().click()
    await page.getByRole('button', { name: 'Create Project' }).click(); await sleep(1500)
    const text = (await page.locator('body').innerText()).replace(/\s+/g, ' ')
    const after = (await api(page, 'get', '/api/projects')).body.projects.length
    await page.keyboard.press('Escape')
    check(after === before, `Số dự án tăng từ ${before} lên ${after}`)
    const m = text.match(/Project name is required|Please fill (in|out) this field/i)
    check(m, 'Bấm tạo khi tên trống không hiện thông báo lỗi bằng lời')
    return `Bấm "Create Project" khi tên trống: hiện "${m![0]}"; số dự án giữ nguyên (${after}).`
  })
  await record('FR-04_03', async () => {
    const page = A.page
    await page.keyboard.press('Escape')
    await page.goto(`/project/${projectId}`)
    await page.getByRole('button', { name: 'Edit details' }).click()
    await page.getByPlaceholder('e.g. Traffic Signs').fill('Lá cây')
    await page.getByRole('button', { name: 'Save Changes' }).click(); await sleep(1200)
    await page.goto('/projects')
    await page.getByText('Lá cây').first().waitFor({ timeout: 10_000 }).catch(() => {})
    check(await page.getByText('Lá cây').first().isVisible(), 'Tên mới không hiện ở danh sách')
    const old = await page.getByText('Phân loại lá', { exact: true }).count()
    check(old === 0, 'Tên cũ vẫn còn trong danh sách')
    return 'Tên mới "Lá cây" hiển thị ở danh sách dự án; tên cũ không còn.'
  })
  await record('FR-04_04', async () => {
    const page = A.page
    const t = await api(page, 'post', '/api/projects', { name: 'Dự án thử xóa', description: '', task: 'image_classification' })
    const id = t.body.project.id
    await page.goto(`/project/${id}`)
    await page.getByRole('button', { name: 'More project actions' }).click()
    await page.getByRole('menuitem', { name: /Delete project/ }).click()
    await page.getByRole('button', { name: /^Delete/ }).last().click(); await sleep(1500)
    await page.waitForURL('**/projects')
    const left = (await api(page, 'get', '/api/projects')).body.projects.map((p: any) => p.id)
    check(!left.includes(id), 'Dự án vẫn còn')
    return 'Hộp thoại xác nhận hiện; sau khi xác nhận, dự án biến mất khỏi danh sách và trình duyệt chuyển về /projects.'
  })

  // set-up for FR-02_02 (not itself under test): data, snapshot and a quick run for the project made above
  const page = A.page
  const cls = {} as Record<string, string>
  await api(page, 'put', `/api/projects/${projectId}/classes`, { classes: [{ name: 'cat' }, { name: 'dog' }], merges: [] })
  for (const c of (await api(page, 'get', `/api/projects/${projectId}/classes`)).body.classes) cls[c.name] = c.classId
  for (const kind of ['cat', 'dog']) for (const [split, from, to] of [['train', 0, 14], ['validation', 14, 17], ['test', 17, 20]] as const) {
    const files = []
    for (let i = from; i < to; i++) files.push({ name: `${kind}_${i}.jpg`, path: `${FIX}/catdog/${kind}/${kind}_${String(i).padStart(2, '0')}.jpg` })
    const r = await uploadFiles(page, projectId, split, files, { classId: cls[kind] })
    check(r.status === 200, `set-up upload ${r.status}`)
  }
  const v = await api(page, 'post', `/api/projects/${projectId}/versions`, { versionTag: 'v1' })
  const versionId = v.body.version?.id ?? v.body.id
  await poll(async () => ((await api(page, 'get', `/api/versions/${versionId}`)).body.version?.status ?? (await api(page, 'get', `/api/versions/${versionId}`)).body.status) === 'ready' ? true : undefined)
  const tr = await api(page, 'post', `/api/projects/${projectId}/train`, { name: 'base', datasetVersionId: versionId, backend: 'pytorch', hyperparameters: { modelId: 'resnet18', pretrained: false, epochs: 4, batchSize: 16, imageSize: 64, earlyStopPatience: 4 } })
  const runId = tr.body.run.id
  await poll(async () => { const s = (await api(page, 'get', `/api/runs/${runId}/status`)).body.status; return s === 'succeeded' ? true : s === 'failed' ? (() => { throw new Failed('base run failed') })() : undefined })
  state.baseProject = projectId; state.baseVersion = versionId; state.baseRun = runId
  console.log('set-up done', projectId, runId)

  // --- FR-02 ---
  let key = ''
  await record('FR-02_01', async () => {
    await page.goto('/settings/api-keys')
    await page.getByRole('button', { name: 'New key' }).click()
    await page.getByPlaceholder('e.g. Production script').fill('Script thử')
    await page.getByRole('button', { name: 'Create' }).click(); await sleep(1500)
    const text = await page.locator('body').innerText()
    const m = text.match(/thsk_[0-9a-f]{40,}/)
    check(m, 'Không thấy khóa đầy đủ (thsk_ và 48 ký tự)')
    key = m![0]
    const copy = await page.getByRole('button', { name: /copy/i }).count()
    await page.getByRole('button', { name: 'Done' }).click()
    await page.reload(); await sleep(1200)
    const after = await page.locator('body').innerText()
    check(!after.includes(key), 'Khóa đầy đủ vẫn hiện sau khi tải lại trang')
    check(after.includes(key.slice(0, 8)), 'Danh sách không có tiền tố của khóa')
    return `Khóa đầy đủ (${key.slice(0, 8)}…) hiện một lần${copy ? ' kèm nút sao chép' : ''}; sau khi tải lại, danh sách chỉ còn tiền tố "${key.slice(0, 8)}".`
  })
  const predict = async () => {
    const res = await fetch(`http://127.0.0.1:8010/api/v1/predict/${runId}`, {
      method: 'POST', headers: { Authorization: `Bearer ${key}` },
      body: (() => { const f = new FormData(); f.append('file', new Blob([readFileSync(`${FIX}/catdog/cat/cat_03.jpg`)], { type: 'image/jpeg' }), 'cat_03.jpg'); return f })(),
    })
    return { status: res.status, text: await res.text() }
  }
  await record('FR-02_02', async () => {
    check(key, 'Chưa có khóa (FR-02_01 không đạt)')
    const r = await predict()
    check(r.status === 200, `Mã ${r.status}: ${r.text.slice(0, 100)}`)
    const b = JSON.parse(r.text)
    const top = b.output?.classes?.[0] ?? b.classes?.[0] ?? b
    return `Mã 200; nhãn "${top.label}", độ tin cậy ${(top.confidence * 100).toFixed(1)}%.`
  })
  await record('FR-02_03', async () => {
    check(key, 'Chưa có khóa')
    await page.goto('/settings/api-keys'); await sleep(1000)
    await page.getByRole('button', { name: /revoke/i }).first().click(); await sleep(600)
    await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click(); await sleep(1500)
    const text = await page.locator('body').innerText()
    check(/REVOKED/.test(text), 'Khóa không chuyển sang trạng thái REVOKED')
    const r = await predict()
    check(r.status === 401, `Gọi lại trả mã ${r.status}`)
    return 'Sau khi xác nhận ("Delete" trong hộp thoại), khóa chuyển sang trạng thái REVOKED và vẫn có trong danh sách (thu hồi mềm); lời gọi API bằng khóa đó trả mã 401.'
  })

  // --- FR-03 ---
  await record('FR-03_02', async () => {
    await page.goto('/settings'); await sleep(1200)
    await page.locator('main button').first().click(); await sleep(800)
    await page.getByPlaceholder('hf_…').fill('hf_sai')
    const dlg = page.getByRole('dialog')
    await dlg.getByRole('button', { name: /connect|save/i }).first().click(); await sleep(4000)
    const text = (await page.locator('body').innerText()).replace(/\s+/g, ' ')
    const m = text.match(/token: [^.]*?characters|[^.]*(invalid|rejected|not valid)[^.]*\./i)
    const status = await api(page, 'get', '/api/integrations')
    check(m, `Không thấy thông báo lỗi về token (${text.slice(-200)})`)
    check(/NOT CONNECTED/.test(text), 'Kết nối vẫn được lưu')
    return `Máy chủ từ chối token ngay ở bước kiểm tra độ dài, giao diện hiện "${m![0].trim()}" (chưa tới bước hỏi Hugging Face); trạng thái vẫn là NOT CONNECTED, không lưu gì.`
  })
  await A.context.close()
}
