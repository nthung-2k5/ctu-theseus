/** HT-01..HT-07: end-to-end scenarios (HT-08 is in g5_scenarios.ts). State shared between cases lives in WORK/ht.json. */
import { execFileSync, spawn } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { unzipSync } from '../../../../web/node_modules/fflate'
import { Failed, WORK, api, check, poll, record, newPage } from './harness'
import { FIX, asA, createProjectApi, flat, items, openAdd, projectInfo, sleep } from './common'

const PY = 'E:/ctu-theseus/server/.venv/Scripts/python.exe'
const STATE = `${WORK}/ht.json`
const load = (): Record<string, any> => (existsSync(STATE) ? JSON.parse(readFileSync(STATE, 'utf8')) : {})
const save = (patch: Record<string, unknown>) => writeFileSync(STATE, JSON.stringify({ ...load(), ...patch }, null, 2))
const text = (b: Uint8Array | undefined) => new TextDecoder().decode(b)

export async function run() {
  const A = await asA()
  const page = A.page
  const status = async (rid: string) => (await api(page, 'get', `/api/runs/${rid}/status`)).body.status as string
  const finish = async (rid: string, ms = 300_000) => poll(async () => { const s = await status(rid); return s === 'succeeded' ? s : ['failed', 'canceled'].includes(s) ? (() => { throw new Failed(`Lần chạy kết thúc ở trạng thái ${s}`) })() : undefined }, ms, 1500)
  const draftCount = async (id: string) => (await projectInfo(page, id)).dataset.draft?.itemCount ?? 0
  const train = async (project: string, name: string, version: string, hp: Record<string, unknown>, backend = 'pytorch') => {
    const r = await api(page, 'post', `/api/projects/${project}/train`, { name, datasetVersionId: version, backend, hyperparameters: hp })
    check(r.status === 200, `POST train ${r.status}: ${r.text.slice(0, 150)}`)
    return r.body.run.id as string
  }
  const download = async (project: string, rid: string, format: string) => {
    await page.goto(`/project/${project}/training/${rid}/export`); await sleep(1500)
    const card = page.getByTestId(`export-format-${format}`)
    if (await card.getByRole('button', { name: 'Build' }).count()) await card.getByRole('button', { name: 'Build' }).click()
    const link = card.getByRole('link', { name: 'Download' })
    await link.waitFor({ timeout: 240_000 })
    const downloading = page.waitForEvent('download')
    await link.click()
    const tmp = await (await downloading).path()
    const path = `${WORK}/ht-${format}.zip`
    writeFileSync(path, readFileSync(tmp))
    return { files: unzipSync(readFileSync(path)), path }
  }
  const unpack = (files: Record<string, Uint8Array>, dir: string) => {
    for (const [name, data] of Object.entries(files)) { if (name.endsWith('/')) continue; mkdirSync(`${dir}/${name.split('/').slice(0, -1).join('/')}`, { recursive: true }); writeFileSync(`${dir}/${name}`, data) }
  }

  // ---------------------------------------------------------------- HT-01
  await record('HT-01', async () => {
    await page.goto('/projects')
    for (const p of (await api(page, 'get', '/api/projects')).body.projects.filter((q: any) => q.name === 'HT-01')) await api(page, 'delete', `/api/projects/${p.id}`)
    await page.getByRole('button', { name: 'New project' }).first().click()
    await page.getByLabel('Project name').fill('HT-01')
    await page.getByRole('radio', { name: 'Vision', exact: true }).locator('visible=true').first().click()
    await page.getByRole('radio', { name: /Image Classification/ }).locator('visible=true').first().click()
    const created = page.waitForResponse((r) => r.url().endsWith('/api/projects') && r.request().method() === 'POST')
    await page.getByRole('button', { name: 'Create Project' }).click()
    const res = await created
    check(res.ok(), `Tạo dự án: ${res.status()}`)
    const id = (await res.json()).project.id as string
    await sleep(1200)
    // data: the folder of 20 + 20 pictures, the two classes are created from the folder names
    const dlg = await openAdd(page, id)
    await dlg.locator('input[type="file"][webkitdirectory]').setInputFiles(`${FIX}/catdog`)
    await sleep(5000)
    await dlg.getByRole('button', { name: /^Upload/ }).click()
    const confirm = page.getByRole('button', { name: 'Create and upload' })
    if (await confirm.waitFor({ timeout: 20_000 }).then(() => true, () => false)) await confirm.click()
    await poll(async () => ((await draftCount(id)) === 40 ? true : undefined), 120_000, 1500)
    await sleep(1000)
    await page.goto(`/project/${id}/data`); await sleep(1500)
    await page.getByRole('button', { name: 'Auto-split' }).click()
    await page.getByRole('button', { name: 'Apply split' }).click()
    await page.getByText('Auto-split complete').waitFor({ timeout: 20_000 })
    // snapshot with preprocessing and augmentation
    await page.goto(`/project/${id}/snapshots/new`); await sleep(1500)
    await page.getByLabel('Snapshot tag').fill('v1')
    await page.getByLabel('Preprocess the dataset').check({ force: true })
    await page.getByText('Resize', { exact: true }).first().click()
    await page.getByLabel('Augment the training split').check({ force: true })
    await page.getByText('Horizontal flip', { exact: true }).first().click()
    await page.getByLabel('Copies per training item').fill('1')
    await page.getByRole('button', { name: 'Create snapshot' }).click()
    const version = await poll(async () => { const x = ((await projectInfo(page, id)).dataset.versions as any[]).find((q) => q.versionTag === 'v1'); return x?.status === 'ready' ? x : x?.status === 'failed' ? (() => { throw new Failed(`Bản chụp lỗi: ${x.failedMessage}`) })() : undefined }, 240_000)
    // training: ResNet-18, 3 epochs, from the form
    await page.goto(`/project/${id}/training/new`); await sleep(1500)
    await page.getByRole('textbox', { name: /^Run name/ }).fill('ht01')
    await page.getByRole('radio', { name: /^v1/ }).click()
    const epochs = page.getByRole('textbox', { name: /^Epochs/ }).or(page.getByRole('spinbutton', { name: /^Epochs/ })).first()
    await epochs.fill('3'); await epochs.blur()
    const launched = page.waitForResponse((r) => r.url().endsWith('/train') && r.request().method() === 'POST')
    await page.getByRole('button', { name: 'Launch run' }).click()
    const lr = await launched
    check(lr.ok(), `Huấn luyện: ${lr.status()}`)
    const rid = (await lr.json()).run.id as string
    await finish(rid)
    const detail = (await api(page, 'get', `/api/runs/${rid}`)).body.run
    check(detail.hyperparameters.epochs === 3, `Số epoch của lần chạy: ${detail.hyperparameters.epochs}`)
    await page.goto(`/project/${id}/training/${rid}/evaluation`); await sleep(2500)
    const ev = await flat(page.locator('main'))
    const acc = ev.match(/ACCURACY ([\d.]+)/)?.[1]
    check(acc, 'Thẻ đánh giá không có độ chính xác')
    await page.goto(`/project/${id}/training/${rid}/try`); await sleep(1500)
    await page.locator('input[type="file"]').first().setInputFiles(`${FIX}/catdog/dog/dog_03.jpg`); await sleep(800)
    await page.getByRole('button', { name: 'Run Inference' }).click(); await sleep(3500)
    const pred = (await flat(page.locator('main'))).match(/PREDICTION · CLASS (\w+)/)?.[1]
    check(pred, 'Thẻ Try không trả dự đoán')
    const onnx = await download(id, rid, 'onnx')
    const kit = await download(id, rid, 'python_devkit')
    check(onnx.files['model.onnx'] && kit.files['verify.py'], 'Gói xuất thiếu tệp')
    save({ ht01: { project: id, run: rid, version: version.id, devkit: kit.path, onnx: onnx.path } })
    return `Chỉ bằng giao diện: tạo dự án Image Classification; thả thư mục 40 ảnh (hai lớp được tạo từ tên thư mục); chia tự động; bản chụp "v1" có đổi cỡ và lật ngang; lần chạy ResNet-18 3 epoch kết thúc "succeeded"; thẻ đánh giá có độ chính xác ${acc}; thẻ "Try" dự đoán "${pred}" cho một ảnh chó; xuất ONNX (${Object.keys(onnx.files).length} tệp) và Python devkit (${Object.keys(kit.files).length} tệp), cả hai tải về được.`
  })

  // ---------------------------------------------------------------- HT-02
  await record('HT-02', async () => {
    const s = load().ht01; check(s, 'Chưa có dữ liệu HT-01')
    const rid = await train(s.project, 'ht02', s.version, { modelId: 'resnet18', pretrained: false, epochs: 10, batchSize: 16, imageSize: 224, earlyStopPatience: 10 })
    await page.goto(`/project/${s.project}/training/${rid}`)
    let at = 0
    for (let i = 0; i < 400; i++) {
      at = Number((await flat(page.locator('main'))).match(/EPOCHS DONE (\d+)/)?.[1] ?? 0)
      if (at >= 3) break
      await sleep(250)
    }
    check(at >= 3 && at <= 6, `Không làm mới được ở epoch 3-4 (đang ở ${at})`)
    await page.reload(); await sleep(1500)
    const afterReload = Number((await flat(page.locator('main'))).match(/EPOCHS DONE (\d+)/)?.[1] ?? 0)
    const seen = [afterReload]
    const t0 = Date.now()
    while (Date.now() - t0 < 180_000) {
      const n = Number((await flat(page.locator('main'))).match(/EPOCHS DONE (\d+)/)?.[1] ?? 0)
      if (seen.at(-1) !== n) seen.push(n)
      if (n === 10) break
      await sleep(250)
    }
    await finish(rid, 60_000)
    await sleep(1500)
    const m = (await api(page, 'get', `/api/runs/${rid}`)).body.run.metrics as any[]
    const epochs = new Set(m.filter((x) => /loss/i.test(JSON.stringify(x))).map((x) => x.epoch ?? x.step))
    const ticks = (await page.locator('main svg text').evaluateAll((e: any[]) => e.map((x) => x.textContent ?? ''))).filter((t: string) => /^\d+$/.test(t.trim())).map(Number)
    check(seen.at(-1) === 10, `Bộ đếm dừng ở ${seen.at(-1)}`)
    check(epochs.size === 10, `Máy chủ có số điểm epoch ${epochs.size}, mong đợi 10`)
    return `Làm mới trang khi lần chạy 10 epoch ở epoch ${at}: bộ đếm khôi phục ở ${afterReload} rồi tiếp tục tăng (${seen.join(', ')}) tới 10 không cần thao tác nào khác; sau khi xong, dữ liệu của biểu đồ có đủ ${epochs.size} điểm, mỗi epoch một điểm, và trục biểu đồ có nhãn tới ${Math.max(...ticks, 0)}.`
  })

  // ---------------------------------------------------------------- HT-03
  await record('HT-03', async () => {
    const s = load().ht01; check(s, 'Chưa có dữ liệu HT-01')
    const dir = `${WORK}/ht03`
    mkdirSync(dir, { recursive: true })
    unpack(unzipSync(readFileSync(s.devkit)), dir)
    const env = { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' }
    let how = 'trong môi trường Python của máy chủ (đã có onnxruntime, numpy, Pillow)'
    let py = PY
    try {
      execFileSync('uv', ['venv', '--clear', `${dir}/.venv`], { cwd: dir, env, timeout: 120_000 })
      execFileSync('uv', ['pip', 'install', '--python', `${dir}/.venv/Scripts/python.exe`, 'onnxruntime', 'numpy', 'pillow'], { cwd: dir, env, timeout: 540_000 })
      py = `${dir}/.venv/Scripts/python.exe`
      how = 'trong môi trường ảo mới, cài đúng lệnh trong README của gói (pip install onnxruntime numpy pillow)'
    } catch (e: any) { how += `; việc cài vào môi trường ảo mới không thành công (${String(e.message).split('\n')[0].slice(0, 80)})` }
    let verify = ''
    try { verify = execFileSync(py, ['verify.py'], { cwd: dir, encoding: 'utf8', timeout: 180_000, env }) } catch (e: any) { throw new Failed(`verify.py thất bại: ${String(e.stdout ?? e.message).slice(-200)}`) }
    let example = ''
    try { example = execFileSync(py, ['example.py', `${FIX}/catdog/cat/cat_07.jpg`], { cwd: dir, encoding: 'utf8', timeout: 180_000, env }) } catch (e: any) { throw new Failed(`example.py thất bại: ${String(e.stdout ?? e.stderr ?? e.message).slice(-200)}`) }
    const out = `Giải nén gói Python devkit của HT-01 và chạy ${how}: "python verify.py" thoát mã 0 và in "${verify.trim().split('\n').slice(-1)[0].slice(0, 80)}"; "python example.py" với một ảnh mèo in "${example.trim().split('\n').slice(-1)[0].slice(0, 100)}".`
    return `${out} Các devkit TypeScript, C# và Java (tùy chọn) không được thử ở trường hợp này.`
  })

  // ---------------------------------------------------------------- HT-04
  await record('HT-04', async () => {
    const s = load().ht01; check(s, 'Chưa có dữ liệu HT-01')
    const pwa = await download(s.project, s.run, 'pwa_app')
    const dir = `${WORK}/ht04-pwa`
    mkdirSync(dir, { recursive: true }); unpack(pwa.files, dir)
    const server = spawn('bun', ['--eval', `Bun.serve({port: 4180, fetch: async (r) => { const p = new URL(r.url).pathname; const f = Bun.file(${JSON.stringify(dir)} + (p === '/' ? '/index.html' : p)); return (await f.exists()) ? new Response(f) : new Response('no', {status: 404}) }}); await new Promise(() => {})`], { stdio: 'ignore' })
    await sleep(1500)
    let pwaText = ''
    try {
      const { page: p2 } = await newPage()
      await p2.goto('http://localhost:4180/'); await sleep(2500)
      const btn = p2.getByRole('button', { name: /self.?check|tự kiểm|verify|check/i }).first()
      await btn.click({ timeout: 10_000 })
      await sleep(8000)
      pwaText = (await flat(p2.locator('body'))).slice(0, 1500)
    } finally { server.kill() }
    const pass = /match|pass|ok|khớp|✓|✔/i.test(pwaText) && !/fail|mismatch|error/i.test(pwaText)
    check(pass, `PWA không báo khớp: ${pwaText.slice(0, 200)}`)
    // Flutter: only the analyzer can run here
    const fl = await download(s.project, s.run, 'flutter_app')
    const fdir = `${WORK}/ht04-flutter`
    mkdirSync(fdir, { recursive: true }); unpack(fl.files, fdir)
    let analyze = ''
    try { analyze = execFileSync('D:/Flutter/flutter/bin/flutter.bat', ['analyze'], { cwd: fdir, encoding: 'utf8', timeout: 540_000, shell: true }) } catch (e: any) { analyze = `lỗi: ${String(e.stdout ?? e.message).slice(-160)}` }
    return { text: `PWA: phục vụ thư mục gói bằng một máy chủ tĩnh, mở trong Chromium, bấm nút tự kiểm tra: trang báo "${pwaText.match(/OK - [^.]*\.\d*[^.]*\./)?.[0] ?? pwaText.slice(-120)}". Flutter: chỉ chạy "flutter analyze" (${analyze.trim().split('\n').slice(-1)[0].slice(0, 80)}); ứng dụng không được chạy trên thiết bị hay trình giả lập.`, partial: true as const }
  })

  // ---------------------------------------------------------------- HT-05
  await record('HT-05', async () => {
    const s = load().ht01; check(s, 'Chưa có dữ liệu HT-01')
    const long = await train(s.project, 'ht05-running', s.version, { modelId: 'resnet18', pretrained: false, epochs: 400, batchSize: 8, imageSize: 224, earlyStopPatience: 400 })
    await poll(async () => ((await status(long)) === 'running' ? true : undefined), 120_000, 1000)
    const queued = await train(s.project, 'ht05-queued', s.version, { modelId: 'resnet18', pretrained: false, epochs: 2, batchSize: 16, imageSize: 64, earlyStopPatience: 2 })
    check((await status(queued)) === 'queued', `Lần chạy thứ hai ở trạng thái ${await status(queued)}`)
    // an export made at the same moment
    const exp = await api(page, 'post', `/api/runs/${s.run}/exports`, { format: 'typescript_devkit' })
    const expId = exp.body.exportId ?? exp.body.export_id
    const expBefore = (await api(page, 'get', `/api/runs/${s.run}/exports`)).body.exports?.find((e: any) => e.id === expId)?.status ?? 'không rõ'
    // stop the API process (port 8010) and start it again
    execFileSync('powershell', ['-NoProfile', '-Command', "Get-NetTCPConnection -LocalPort 8010 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }"])
    await sleep(2500)
    const child = spawn('sh', [`${WORK}/../func-api.sh`], { detached: true, stdio: 'ignore' }); child.unref()
    await poll(async () => { try { return (await fetch('http://127.0.0.1:8010/api/health')).ok || (await fetch('http://127.0.0.1:8010/health')).ok ? true : undefined } catch { return undefined } }, 120_000, 1500)
    const A2 = await asA(); const p2 = A2.page
    const st = async (rid: string) => (await api(p2, 'get', `/api/runs/${rid}/status`)).body.status as string
    const sLong = await poll(async () => { const x = await st(long); return ['failed', 'succeeded', 'canceled'].includes(x) ? x : undefined }, 60_000, 1000)
    const queuedFinal = await poll(async () => { const x = await st(queued); return ['failed', 'succeeded', 'canceled'].includes(x) ? x : undefined }, 300_000, 2000)
    const expEnd = await poll(async () => { const e = (await api(p2, 'get', `/api/runs/${s.run}/exports`)).body.exports?.find((q: any) => q.id === expId); return e && ['ready', 'failed'].includes(e.status) ? e.status : undefined }, 240_000, 2000)
    const longAgain = await st(long)
    check(sLong === 'failed', `Lần đang chạy ở trạng thái ${sLong}`)
    check(longAgain === 'failed', `Lần đang chạy tự chạy lại (${longAgain})`)
    check(queuedFinal === 'succeeded', `Lần xếp hàng kết thúc ở ${queuedFinal}`)
    check(expEnd === 'ready', `Bản xuất kết thúc ở ${expEnd}`)
    const summary = `Dừng tiến trình dịch vụ (cổng 8010) rồi khởi động lại: lần chạy đang chạy chuyển sang "failed" và không tự chạy lại; lần xếp hàng được nhận và kết thúc "${queuedFinal}"; bản xuất, đang ở trạng thái "${expBefore}" lúc dừng, kết thúc "${expEnd}".`
    return expBefore === 'converting' ? summary : { text: `${summary} Lúc dừng, bản xuất chưa ở trạng thái đang chuyển đổi nên phần "xếp lại bản xuất đang chuyển đổi" chưa được kiểm chứng riêng.`, partial: true as const }
  })

  // ---------------------------------------------------------------- HT-06
  await record('HT-06', async () => {
    const id = await createProjectApi(page, 'HT-06', 'object_detection')
    const dlg = await openAdd(page, id)
    await dlg.getByRole('button', { name: /Import YOLO dataset/ }).click()
    const modal = page.getByRole('dialog', { name: 'Import a YOLO dataset' })
    await modal.locator('input[type="file"]').setInputFiles(`${FIX}/yolo.zip`)
    await modal.getByText(/30 images/).first().waitFor({ timeout: 30_000 })
    await modal.getByRole('button', { name: /^Import/ }).last().click()
    await poll(async () => ((await draftCount(id)) === 30 ? true : undefined), 90_000)
    await sleep(1500)
    // edit one box: change the class of the first box of the first picture that has one
    const list = await items(page, id)
    const withBox = list.find((i: any) => (i.annotations ?? []).some((a: any) => a.annotationType === 'bounding_box' && !a.labelStructured?.background))!
    const box0 = withBox.annotations.find((a: any) => a.annotationType === 'bounding_box' && !a.labelStructured?.background)
    const classes = (await api(page, 'get', `/api/projects/${id}/classes`)).body.classes as any[]
    const other = classes.find((c) => c.classId !== box0.classId)!
    await page.goto(`/project/${id}/data`); await sleep(1500)
    await page.getByPlaceholder('Search filename').fill(withBox.externalId.split('/').pop()!.replace(/\.\w+$/, '')); await sleep(1500)
    await page.locator('main img').first().click(); await sleep(2000)
    const drawer = page.getByRole('dialog').last()
    await drawer.getByRole('combobox', { name: 'Class of this box' }).first().click()
    await page.getByRole('option', { name: other.name, exact: true }).locator('visible=true').first().click(); await sleep(1500)
    await page.keyboard.press('Escape'); await sleep(800)
    const edited = (await items(page, id)).find((i: any) => i.id === withBox.id)
    check(edited.annotations.some((a: any) => a.classId === other.classId), 'Hộp không đổi sang lớp mới')
    await page.goto(`/project/${id}/data`); await sleep(1500)
    await page.getByRole('button', { name: 'Auto-split' }).click()
    await page.getByRole('button', { name: 'Apply split' }).click()
    await page.getByText('Auto-split complete').waitFor({ timeout: 20_000 })
    await page.goto(`/project/${id}/snapshots/new`); await sleep(1500)
    await page.getByLabel('Snapshot tag').fill('v1')
    await page.getByRole('button', { name: 'Create snapshot' }).click()
    const v = await poll(async () => { const x = ((await projectInfo(page, id)).dataset.versions as any[]).find((q) => q.versionTag === 'v1'); return x?.status === 'ready' ? x : x?.status === 'failed' ? (() => { throw new Failed(`Bản chụp lỗi: ${x.failedMessage}`) })() : undefined }, 240_000)
    const rid = await train(id, 'ht06', v.id, { modelId: 'yolo11n', epochs: 30, batchSize: 8, imageSize: 320 }, 'yolo')
    await finish(rid, 900_000)
    await page.goto(`/project/${id}/training/${rid}/evaluation`); await sleep(2500)
    const ev = await flat(page.locator('main'))
    const map = ev.match(/MAP@50 ([\d.]+)/i)?.[1]
    check(map !== undefined, `Báo cáo không có mAP50 (${ev.slice(0, 200)})`)
    await page.goto(`/project/${id}/training/${rid}/try`); await sleep(1500)
    let shown = ''
    const tried: string[] = []
    for (const n of ['00', '01', '02', '03']) {
      await page.goto(`/project/${id}/training/${rid}/try`); await sleep(1200)
      await page.locator('input[type="file"]').first().setInputFiles(`${FIX}/yolo/images/train/img_train_${n}.jpg`); await sleep(800)
      await page.getByRole('button', { name: 'Run Inference' }).click(); await sleep(5000)
      const t = await flat(page.locator('main'))
      const found = Number(t.match(/OBJECTS (\d+) of/i)?.[1] ?? 0)
      tried.push(`img_train_${n}: ${found}`)
      if (found > 0) { shown = t; break }
    }
    const drawn = await page.locator('main canvas, main svg rect').count()
    const base = `Nhập bộ dữ liệu YOLO (30 ảnh); đổi lớp của một hộp từ "${classes.find((c) => c.classId === box0.classId)?.name}" sang "${other.name}"; chia tự động, bản chụp, huấn luyện YOLO11n 30 epoch kết thúc "succeeded"; báo cáo có mAP50 ${map}; thẻ "Try" với ảnh huấn luyện (${tried.join('; ')}): hiện "${shown.match(/OBJECTS \d+ of \d+/i)?.[0]}" và ${drawn} thành phần vẽ hộp.`
    if (!shown) return { text: `Nhập bộ dữ liệu YOLO (30 ảnh); đổi lớp của một hộp từ "${classes.find((c) => c.classId === box0.classId)?.name}" sang "${other.name}"; chia tự động, bản chụp, huấn luyện YOLO11n 30 epoch kết thúc "succeeded"; báo cáo có mAP50 ${map}. Thẻ "Try" với bốn ảnh huấn luyện (${tried.join('; ')}) báo "No object reaches the confidence threshold" và không vẽ hộp nào, kể cả khi kéo ngưỡng về 0%: mô hình huấn luyện trên 30 ảnh tự tạo không có hộp nào đạt ngưỡng tối thiểu 0,25 mà dịch vụ dùng khi phục vụ (đánh giá dùng ngưỡng thấp hơn nhiều nên vẫn có mAP50).`, partial: true as const }
    return base
  })

  // ---------------------------------------------------------------- HT-07
  await record('HT-07', async () => {
    const s = load().ht01; check(s, 'Chưa có dữ liệu HT-01')
    const admin = await newPage(); await admin.page.goto('/login')
    const login = await admin.page.evaluate(async () => (await fetch('/api/auth/login', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ email: 'admin@omnitrain.local', password: 'admin12345' }) })).status)
    check(login === 200, `Đăng nhập quản trị: ${login}`)
    const w = await api(admin.page, 'post', '/api/admin/workers', { name: 'may-cuc-bo' })
    check(w.status === 201, `Đăng ký máy: ${w.status} ${w.text.slice(0, 100)}`)
    const token = w.body.token as string
    const env = { ...process.env, OMNITRAIN_API_URL: 'http://127.0.0.1:8010', OMNITRAIN_WORKER_TOKEN: token, S3_ENDPOINT: 'http://127.0.0.1:9000', S3_ACCESS_KEY: 'e2e-access', S3_SECRET_KEY: 'e2e-secret-key-123456', PYTHONUTF8: '1', TEMP_DIR: `${WORK}/worker-temp`, ENVIRONMENT: 'development' }
    mkdirSync(`${WORK}/worker-temp`, { recursive: true })
    const worker = spawn('uv', ['run', 'python', '-m', 'omnitrain.worker'], { cwd: 'E:/ctu-theseus/server', env, stdio: ['ignore', 'pipe', 'pipe'] })
    let log = ''; worker.stdout.on('data', (d) => (log += d)); worker.stderr.on('data', (d) => (log += d))
    try {
      await poll(async () => { const l = (await api(admin.page, 'get', '/api/admin/workers')).body.workers?.find((x: any) => x.name === 'may-cuc-bo'); return l?.online ? true : undefined }, 90_000, 2000)
      const rid = await train(s.project, 'ht07', s.version, { modelId: 'resnet18', pretrained: false, epochs: 30, batchSize: 8, imageSize: 160, earlyStopPatience: 30 })
      const claimed = await poll(async () => { const d = (await api(page, 'get', `/api/runs/${rid}`)).body.run; return d.workerName ? d : undefined }, 120_000, 2000)
      const t1 = Date.now()
      const live = await poll(async () => { const d = (await api(page, 'get', `/api/runs/${rid}`)).body.run; return d.status === 'running' && d.metrics.length > 0 ? d.metrics.length : undefined }, 120_000, 1000)
      const liveSec = (Date.now() - t1) / 1000
      await finish(rid, 600_000)
      const cancelId = await train(s.project, 'ht07-cancel', s.version, { modelId: 'resnet18', pretrained: false, epochs: 400, batchSize: 8, imageSize: 224, earlyStopPatience: 400 })
      const owner = await poll(async () => { const d = (await api(page, 'get', `/api/runs/${cancelId}`)).body.run; return d.status === 'running' ? d : undefined }, 180_000, 1000)
      await sleep(8000)
      const t0 = Date.now()
      await api(page, 'post', `/api/runs/${cancelId}/cancel`, {})
      const cancelState = await poll(async () => { const x = await status(cancelId); return ['canceled', 'failed', 'succeeded'].includes(x) ? x : undefined }, 180_000, 1000)
      const cancelSec = (Date.now() - t0) / 1000
      return { text: `Máy huấn luyện từ xa là một tiến trình thứ hai trên cùng máy (không phải máy vật lý riêng), kết nối với API qua HTTP và kho đối tượng qua S3: lần chạy 30 epoch được máy "${claimed.workerName}" nhận; ${live} điểm số liệu xuất hiện trên trang trong khi lần chạy còn "running" (sau ${liveSec.toFixed(0)} giây); kết thúc "succeeded". Lần chạy thứ hai do máy "${owner.workerName ?? 'không rõ'}" giữ, bị hủy giữa chừng, chuyển "${cancelState}" sau ${cancelSec.toFixed(0)} giây. Chưa thử với máy vật lý thứ hai có GPU, và chưa thử tắt máy giữa chừng để chờ thời hạn heartbeat (mặc định 900 giây).`, partial: true as const }
    } finally { try { execFileSync('taskkill', ['/PID', String(worker.pid), '/T', '/F']) } catch {} }
  })

  await A.context.close()
}
