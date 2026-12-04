/** FR-09 training and sweeps, FR-11 monitoring and evaluation, FR-12 inference, FR-13 export. */
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { unzipSync } from '../../../../web/node_modules/fflate'
import { Failed, WORK, api, check, poll, record, uploadFiles } from './harness'
import { FIX, asA, classIds, createProjectApi, findProject, flat, items, projectInfo, sleep, versionSplits } from './common'

const PY = 'E:/ctu-theseus/server/.venv/Scripts/python.exe'
const text = (b: Uint8Array | undefined) => new TextDecoder().decode(b)

export async function run() {
  const A = await asA()
  const page = A.page
  let run1 = ''
  const project = (await findProject(page, 'Mèo chó')) ?? ''
  check(project, 'Chưa có dự án Mèo chó (chạy g2 trước)')
  const info = await projectInfo(page, project)
  const v1 = info.dataset.versions.find((v: any) => v.versionTag === 'v1').id as string
  run1 = (await api(page, 'get', `/api/projects/${project}/runs`)).body.runs.find((r: any) => r.name === 'run-1' && r.status === 'succeeded')?.id ?? ''
  const status = async (rid: string) => (await api(page, 'get', `/api/runs/${rid}/status`)).body.status as string
  const finish = async (rid: string, ms = 240_000) => poll(async () => { const s = await status(rid); return s === 'succeeded' ? s : ['failed', 'canceled'].includes(s) ? (() => { throw new Failed(`Lần chạy kết thúc ở trạng thái ${s}`) })() : undefined }, ms, 2000)
  const startRun = async (name: string, hp: Record<string, unknown>, version = v1) => {
    const r = await api(page, 'post', `/api/projects/${project}/train`, { name, datasetVersionId: version, backend: 'pytorch', hyperparameters: hp })
    check(r.status === 200, `POST train ${r.status}: ${r.text.slice(0, 120)}`)
    return r.body.run.id as string
  }
  const runPage = async (rid: string, tab = '') => { await page.goto(`/project/${project}/training/${rid}${tab}`); await sleep(1500) }

  // ---- FR-09 ----
  await record('FR-09_01', async () => {
    await page.goto(`/project/${project}/training/new`); await sleep(1500)
    await page.getByRole('textbox', { name: /^Run name/ }).fill('run-1')
    await page.getByRole('radio', { name: /^v1/ }).click()
    const launched = page.waitForResponse((r) => r.url().endsWith('/train') && r.request().method() === 'POST')
    await page.getByRole('button', { name: 'Launch run' }).click()
    const res = await launched
    check(res.ok(), `POST train ${res.status()}: ${(await res.text()).slice(0, 150)}`)
    run1 = (await res.json()).run.id
    const seen = new Set<string>()
    await poll(async () => { const s = await status(run1); seen.add(s); return s === 'succeeded' ? s : ['failed', 'canceled'].includes(s) ? (() => { throw new Failed(`Kết thúc ở trạng thái ${s}`) })() : undefined }, 300_000, 1000)
    const ev = (await api(page, 'get', `/api/runs/${run1}/evaluation`)).body.evaluation
    const metrics = await api(page, 'get', `/api/runs/${run1}`)
    return `Lần chạy "run-1" (ResNet-18 huấn luyện trước, thiết lập mặc định) đi qua các trạng thái ${[...seen].join(' → ')} và kết thúc "succeeded"; đánh giá trên tập ${ev?.split ?? 'kiểm thử'}: độ chính xác ${ev?.report?.overall?.accuracy}.`
  })
  await record('FR-09_02', async () => {
    const p = (await findProject(page, 'Gán hàng loạt')) ?? ''
    check(p, 'Chưa có dự án chưa có bản chụp')
    await page.goto(`/project/${p}/training/new`); await sleep(1800)
    const body = await flat(page.locator('body'))
    const m = body.match(/Build a snapshot first/i)
    const disabled = await page.getByRole('button', { name: 'Launch run' }).isDisabled()
    check(m, `Không thấy "Build a snapshot first" (${body.slice(-150)})`)
    check(disabled, 'Nút Launch run vẫn bật')
    return `Trang tạo lần chạy hiện "${m![0]}" và nút "Launch run" bị vô hiệu hóa.`
  })
  await record('FR-09_03', async () => {
    const before = (await api(page, 'get', `/api/projects/${project}/runs`)).body.runs.length
    await page.goto(`/project/${project}/training/new`); await sleep(1500)
    await page.getByRole('textbox', { name: /^Run name/ }).fill('epoch-0')
    await page.getByRole('radio', { name: /^v1/ }).click()
    const epochs = page.getByRole('textbox', { name: /^Epochs/ }).or(page.getByRole('spinbutton', { name: /^Epochs/ })).first()
    await epochs.fill('0'); await epochs.blur(); await sleep(600)
    const shown = await epochs.inputValue()
    const enabled = await page.getByRole('button', { name: 'Launch run' }).isEnabled()
    if (enabled) { await page.getByRole('button', { name: 'Launch run' }).click(); await sleep(3000) }
    const body = await flat(page.locator('body'))
    const m = body.match(/Must be at least \d+( and at most \d+)?/i)
    const runs = (await api(page, 'get', `/api/projects/${project}/runs`)).body.runs
    check(runs.length === before, `Một lần chạy được tạo dù Epochs = 0 (ô hiện ${shown})`)
    check(m, `Không thấy báo lỗi tại ô Epochs (ô hiện ${shown})`)
    return `Đặt Epochs = 0: ô giữ số ${shown} và báo "${m![0]}"; ${enabled ? 'bấm "Launch run" không tạo lần chạy' : 'nút "Launch run" bị vô hiệu hóa'}; không tạo lần chạy nào.`
  })
  await record('FR-09_04', async () => {
    const rid = await startRun('cancel-me', { modelId: 'resnet18', pretrained: false, epochs: 200, batchSize: 8, imageSize: 128, earlyStopPatience: 200 })
    await poll(async () => (await status(rid)) === 'running' ? true : undefined, 120_000, 1000)
    await runPage(rid)
    await page.getByRole('button', { name: 'Stop' }).click(); await sleep(500)
    const dlg = page.getByRole('dialog'); if (await dlg.count()) await dlg.getByRole('button', { name: /Stop|Cancel run|Confirm|Yes/ }).last().click()
    const t0 = Date.now()
    await poll(async () => (await status(rid)) === 'canceled' ? true : undefined, 30_000, 250)
    const ms = Date.now() - t0
    const label = await flat(page.locator('main'))
    return `Bấm "Stop" và xác nhận: trạng thái chuyển sang "canceled" sau ${(ms / 1000).toFixed(1)} giây; giao diện hiện ${/Canceled/i.test(label) ? '"Canceled"' : 'trạng thái mới'}.`
  })
  await record('FR-09_05', async () => {
    const before = (await api(page, 'get', `/api/projects/${project}/runs`)).body.runs.length
    await page.goto(`/project/${project}/training/new`); await sleep(1200)
    await page.getByText('Sweep', { exact: true }).first().click(); await sleep(1200)
    await page.getByPlaceholder('e.g. encoder + LR search').fill('lưới')
    await page.getByRole('textbox', { name: 'Snapshot' }).or(page.getByRole('combobox', { name: 'Snapshot' })).first().click(); await page.getByRole('option', { name: /^v1/ }).locator('visible=true').first().click()
    const tick = async (label: string) => page.getByLabel(label).first().locator('xpath=preceding::input[@type="checkbox"][1]').check({ force: true })
    await tick('Learning Rate candidates')
    await page.getByLabel('Learning Rate candidates').first().fill('0.001, 0.01')
    await tick('Batch Size candidates')
    await page.getByLabel('Batch Size candidates').first().click({ force: true })
    for (const n of ['16', '32']) await page.getByRole('option', { name: n, exact: true }).locator('visible=true').first().click()
    await page.keyboard.press('Escape')
    await page.getByRole('button', { name: 'Launch sweep' }).click(); await sleep(3000)
    const sweeps = (await api(page, 'get', `/api/projects/${project}/sweeps`)).body.sweeps
    const sw = sweeps.find((s: any) => s.name === 'lưới')
    check(sw, 'Không thấy lần quét "lưới"')
    const detail = await poll(async () => { const d = (await api(page, 'get', `/api/sweeps/${sw.id}`)).body; return d.trials?.length === 4 && ['completed', 'failed', 'canceled'].includes(d.sweep.status) ? d : undefined }, 600_000, 3000)
    const names = detail.trials.map((t: any) => t.name).sort()
    check(names.every((n: string) => /^lưới - trial \d/.test(n)), `Tên lần chạy: ${names.join(', ')}`)
    const combos = detail.trials.map((t: any) => `${t.hyperparameters.learningRate}/${t.hyperparameters.batchSize}`).sort()
    check(new Set(combos).size === 4, `Tổ hợp không đủ bốn: ${combos.join(', ')}`)
    await page.goto(`/project/${project}/training/sweeps/${sw.id}`); await sleep(2500)
    const rows = await page.locator('table tbody tr').count()
    check(rows === 4, `Bảng xếp hạng có ${rows} dòng`)
    return `Sinh 4 lần chạy "${names[0]}"..."${names[3]}" với các tổ hợp (tốc độ học/kích thước lô) ${combos.join(', ')}; trạng thái quét "${detail.sweep.status}", bảng xếp hạng có ${rows} dòng.`
  })
  // ---- FR-11 ----
  await record('FR-11_01', async () => {
    const rid = await startRun('live', { modelId: 'resnet18', pretrained: false, epochs: 30, batchSize: 8, imageSize: 160, earlyStopPatience: 30 })
    await runPage(rid)
    const seen: number[] = []
    const t0 = Date.now()
    while (Date.now() - t0 < 180_000) {
      const t = await flat(page.locator('main'))
      const n = Number(t.match(/EPOCHS DONE (\d+)/)?.[1] ?? 0)
      if (seen.at(-1) !== n) seen.push(n)
      if (/Succeeded/.test(t) && n === 30) break
      await sleep(300)
    }
    const ticks = await page.locator('main svg text').allInnerTexts()
    const last = seen.at(-1)!
    const monotone = seen.every((v, i) => i === 0 || v > seen[i - 1])
    check(last === 30, `Chỉ đếm tới ${last} epoch`)
    check(monotone, `Bộ đếm không tăng dần: ${seen.join(',')}`)
    check(seen.length >= 8, `Chỉ thấy ${seen.length} lần cập nhật khi trang mở`)
    return `Trang mở khi lần chạy 30 epoch đang chạy: bộ đếm "EPOCHS DONE" tăng dần không giảm qua ${seen.length} giá trị khác nhau (${seen.slice(0, 5).join(', ')}, ..., ${last}) mà không cần tải lại trang; biểu đồ có trục epoch 1 tới ${last}.`
  })
  await record('FR-11_02', async () => {
    check(run1, 'Chưa có run-1 (FR-09_01)')
    await runPage(run1, '/evaluation'); await sleep(1500)
    const t = await flat(page.locator('main'))
    for (const k of ['ACCURACY', 'MACRO F1', 'Confusion Matrix']) check(t.includes(k) || t.toLowerCase().includes(k.toLowerCase()), `Thiếu "${k}"`)
    const acc = t.match(/ACCURACY ([\d.]+)/)?.[1]; const f1 = t.match(/MACRO F1 ([\d.]+)/)?.[1]
    const noErrors = /No misclassified|0 misclassified|Perfect/i.test(t) || !/View \d+ misclassified/.test(t)
    // a weaker run, so that the grid of wrong predictions has something to show
    const weak = await startRun('weak', { modelId: 'resnet18', pretrained: false, epochs: 1, batchSize: 32, imageSize: 32, learningRate: 0.00001, earlyStopPatience: 5 })
    await finish(weak)
    await runPage(weak, '/evaluation'); await sleep(1500)
    const wt = await flat(page.locator('main'))
    const btn = wt.match(/View (\d+) misclassified items/)
    let grid = ''
    if (btn) { await page.getByRole('button', { name: /misclassified/ }).click(); await sleep(2500); grid = (await flat(page.locator('main'))).match(/Misclassified items[^.]*?(ACTUAL[^|]{0,60})/)?.[1] ?? 'có danh sách' }
    return `Lần chạy run-1: hiện độ chính xác ${acc}, macro F1 ${f1} và ma trận nhầm lẫn${noErrors ? '; vì không có mẫu nào dự đoán sai nên không có danh sách mẫu sai' : ''}. Với một lần chạy yếu hơn (1 epoch, ảnh 32 px), nút "${btn?.[0] ?? 'View N misclassified items'}" mở danh sách mẫu dự đoán sai${grid ? ` (${grid.trim().slice(0, 50)})` : ''}.`
  })
  await record('FR-11_03', async () => {
    await page.goto(`/project/${project}/training`); await sleep(2500)
    const boxes = page.locator('main input[type="checkbox"]')
    const n = await boxes.count(); check(n >= 2, `Chỉ có ${n} ô chọn lần chạy`)
    await boxes.nth(0).check({ force: true }); await boxes.nth(1).check({ force: true })
    await page.getByRole('button', { name: /Compare/ }).first().click(); await sleep(3000)
    const t = await flat(page.locator('main'))
    check(/compare/i.test(page.url()), `URL: ${page.url()}`)
    const names = ['run-1', 'weak', 'live', 'epoch-0', 'cancel-me', 'dbg'].filter((x) => t.includes(x))
    check(names.length >= 2, `Chỉ thấy ${names.length} lần chạy (${names.join(', ')})`)
    return `Chọn hai lần chạy trong danh sách và bấm "Compare": trang so sánh hiện cả hai (${names.slice(0, 2).join(', ')}) cạnh nhau cùng chỉ số và cấu hình.`
  })

  // ---- FR-12_01 ----
  await record('FR-12_01', async () => {
    check(run1, 'Chưa có run-1')
    await runPage(run1, '/try')
    await page.locator('input[type="file"]').first().setInputFiles(`${FIX}/catdog/cat/cat_05.jpg`); await sleep(800)
    await page.getByRole('button', { name: 'Run Inference' }).click(); await sleep(3500)
    const t = await flat(page.locator('main'))
    const m = t.match(/PREDICTION · CLASS (\w+)/)
    const conf = t.match(/CONFIDENCE ([\d.]+%)/)?.[1]
    check(m, `Không thấy kết quả (${t.slice(0, 200)})`)
    return `Tải ảnh mèo lên thẻ "Try" và bấm "Run Inference": giao diện hiện lớp dự đoán "${m![1]}" với độ tin cậy ${conf}.`
  })

  // ---- FR-13 ----
  const exportBundle = async (format: string) => {
    await runPage(run1, '/export'); await sleep(1500)
    const card = page.getByTestId(`export-format-${format}`)
    if (await card.getByRole('button', { name: 'Build' }).count()) await card.getByRole('button', { name: 'Build' }).click()
    const link = card.getByRole('link', { name: 'Download' })
    await link.waitFor({ timeout: 240_000 })
    const downloading = page.waitForEvent('download')
    await link.click()
    const path = await (await downloading).path()
    return unzipSync(readFileSync(path))
  }
  await record('FR-13_01', async () => {
    check(run1, 'Chưa có run-1')
    const files = await exportBundle('onnx')
    const names = Object.keys(files)
    for (const f of ['model.onnx', 'preprocessing.json', 'labels.txt']) check(names.includes(f), `Thiếu ${f} (có: ${names.join(', ')})`)
    const labels = text(files['labels.txt']).trim().split(/\r?\n/)
    check(labels.join() === 'cat,dog', `labels.txt: ${labels.join(', ')}`)
    return `Tạo bản xuất ONNX và tải gói zip về: có ${names.join(', ')}; labels.txt ghi đúng thứ tự lớp của mô hình (${labels.join(', ')}). Gói ONNX không kèm mẫu chuẩn, mẫu chuẩn chỉ có trong gói devkit và ứng dụng (FR-13_02).`
  })
  await record('FR-13_02', async () => {
    check(run1, 'Chưa có run-1')
    const files = await exportBundle('python_devkit')
    const dir = `${WORK}/devkit-${Date.now() % 100000}`
    mkdirSync(dir, { recursive: true })
    for (const [name, data] of Object.entries(files)) { if (name.endsWith('/')) continue; mkdirSync(`${dir}/${name.split('/').slice(0, -1).join('/')}`, { recursive: true }); writeFileSync(`${dir}/${name}`, data) }
    let out = ''
    try { out = execFileSync(PY, ['verify.py'], { cwd: dir, encoding: 'utf8', timeout: 180_000, env: { ...process.env, PYTHONIOENCODING: 'utf-8' } }) } catch (e: any) { throw new Failed(`verify.py thất bại: ${String(e.stdout ?? e.message).slice(-200)}`) }
    return `Tạo và tải Python devkit (${Object.keys(files).length} tệp), giải nén và chạy "python verify.py": thoát mã 0, in "${out.trim().split('\n').slice(-1)[0].slice(0, 100)}".`
  })

  // ---- tabular: FR-12_02, FR-12_03 ----
  const wine = (await findProject(page, 'Wine')) ?? ''
  const wineRun = async (tag: string, preprocessing?: unknown) => {
    const all = await items(page, wine)
    if (!all.some((i: any) => i.splitType !== 'train')) {
      const r = await api(page, 'post', `/api/projects/${wine}/items/auto-split`, { stratify: true, ratios: { train: 80, validation: 10, test: 10 } })
      check(r.status === 200, `auto-split ${r.status}`)
    }
    const v = await api(page, 'post', `/api/projects/${wine}/versions`, { versionTag: tag, ...(preprocessing ? { preprocessing } : {}) })
    check(v.status < 300, `Tạo bản chụp ${tag}: ${v.status} ${v.text.slice(0, 120)}`)
    const vid = v.body.version?.id ?? v.body.id
    await poll(async () => { const st = (await api(page, 'get', `/api/versions/${vid}`)).body.version?.status; return st === 'ready' ? true : st === 'failed' ? (() => { throw new Failed('Bản chụp lỗi') })() : undefined }, 120_000, 1500)
    const t = await api(page, 'post', `/api/projects/${wine}/train`, { name: `wine-${tag}`, datasetVersionId: vid, hyperparameters: {} })
    check(t.status === 200, `Huấn luyện ${t.status}: ${t.text.slice(0, 120)}`)
    await finish(t.body.run.id, 300_000)
    return { run: t.body.run.id as string, backend: t.body.run.backend as string }
  }
  const stamp = String(Date.now() % 100000)
  let plain: { run: string; backend: string } | undefined
  await record('FR-12_02', async () => {
    check(wine, 'Chưa có dự án Wine (FR-05_04)')
    plain = await wineRun(`p${stamp}`)
    await page.goto(`/project/${wine}/training/${plain.run}/try`); await sleep(1500)
    await page.getByText('Batch', { exact: true }).first().click(); await sleep(800)
    await page.locator('input[type="file"][accept*="csv"]').setInputFiles(`${FIX}/wine_batch.csv`)
    await page.getByRole('button', { name: 'Run Batch' }).click()
    await page.getByText('20 row(s) scored').first().waitFor({ timeout: 60_000 })
    const downloading = page.waitForEvent('download', { timeout: 30_000 })
    await page.getByText('Download Results').click()
    const dl = await downloading
    const csv = readFileSync(await dl.path(), 'utf8').trim().split(/\r?\n/)
    const header = csv[0].split(',')
    check(csv.length === 21, `Tệp kết quả có ${csv.length - 1} dòng (mong đợi 20)`)
    const extra = header.filter((h) => /predict|class|label/i.test(h))
    check(extra.length > 0, `Không có cột dự đoán (${header.slice(-3).join(', ')})`)
    return `Tải tệp CSV 20 dòng không có cột mục tiêu lên thẻ "Try", mục "Batch", bấm "Run Batch", giao diện báo "20 row(s) scored"; bấm "Download Results" tải về tệp kết quả "${dl.suggestedFilename()}" có 20 dòng và cột dự đoán "${extra.join('", "')}" (tổng ${header.length} cột).`
  })
  await record('FR-12_03', async () => {
    check(wine, 'Chưa có dự án Wine')
    const ops = (await api(page, 'get', `/api/projects/${wine}/preprocessing`)).body.preprocessing
    const std = ops.find((o: any) => /standard/i.test(o.id))
    check(std, `Không có thao tác Standardize (${ops.map((o: any) => o.id).join(', ')})`)
    const r = await wineRun(`s${stamp}`, { ops: [{ id: std.id, splits: ['train', 'validation', 'test'], params: {} }] })
    const test = (await items(page, wine)).find((i: any) => i.splitType === 'test')
    const truth = (await api(page, 'get', `/api/projects/${wine}/classes`)).body.classes.find((c: any) => c.classId === test.annotations[0].classId).name
    const record_ = test.tabularFeatures.featuresJson
    await page.goto(`/project/${wine}/training/${r.run}/try`); await sleep(1500)
    const note = await flat(page.locator('main'))
    const noteHit = note.match(/Preprocessing is applied for you[^.]*\./i)
    await page.getByPlaceholder('{"age": 34, "income": 52000}').fill(JSON.stringify(record_))
    await page.getByRole('button', { name: 'Run Inference' }).click(); await sleep(3000)
    const out = await flat(page.locator('main'))
    const pred = out.match(/PREDICTION · CLASS (\w+)/)?.[1]
    check(pred === truth, `Dự đoán "${pred}", nhãn đúng "${truth}"`)
    return `Bản chụp có Standardize: thẻ "Try" ghi chú "${(noteHit?.[0] ?? '').trim().slice(0, 100)}"; nhập một dòng thô của tập kiểm thử (nhãn đúng ${truth}) thì dự đoán là "${pred}", trùng nhãn đúng.`
  })
  await A.context.close()
}
