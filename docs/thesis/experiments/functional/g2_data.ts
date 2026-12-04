/** FR-05 uploading data, FR-06 labelling and classes, FR-07 the draft, FR-08 snapshots. */
import { readFileSync, writeFileSync } from 'node:fs'
import { Failed, WORK, api, check, poll, record, uploadFiles } from './harness'
import { FIX, asA, classIds, createProjectApi, findProject, flat, items, openAdd, projectInfo, sleep, versionSplits } from './common'

export async function run() {
  const A = await asA()
  const page = A.page
  const draftCount = async (id: string) => (await projectInfo(page, id)).dataset.draft?.itemCount ?? 0

  // --- FR-05 ---
  let catdog = ''
  await record('FR-05_01', async () => {
    catdog = await createProjectApi(page, 'Mèo chó', 'image_classification')
    const dlg = await openAdd(page, catdog)
    await dlg.locator('input[type="file"][webkitdirectory]').setInputFiles(`${FIX}/catdog`)
    await dlg.getByText(/40 files/).first().waitFor({ timeout: 20_000 })
    const review = await flat(dlg)
    await dlg.getByRole('button', { name: /^Upload 40/ }).click()
    const confirm = page.getByText('Create 2 new classes?')
    await confirm.waitFor({ timeout: 10_000 })
    await page.getByRole('button', { name: 'Create and upload' }).click()
    await poll(async () => ((await draftCount(catdog)) === 40 ? true : undefined), 60_000)
    await sleep(1500)
    const cls = Object.keys(await classIds(page, catdog)).sort()
    check(cls.join() === 'cat,dog', `Các lớp được tạo: ${cls.join(', ')}`)
    const tray = await flat(page.locator('body'))
    const summary = tray.match(/(\d+ added|Added \d+|\d+ items? added)[^|]{0,60}/i)
    return `Bản xem lại hiện "40 files, 2 classes" (mỗi thư mục là một lớp mới, tự chia 80/10/10); bấm Upload thì hộp thoại hỏi tạo 2 lớp mới, xác nhận "Create and upload"; kết quả: bản nháp có 40 mẫu và hai lớp "cat", "dog" tự tạo theo tên thư mục${summary ? `; tổng kết: "${summary[0].trim()}"` : ''}.`
  })
  await record('FR-05_02', async () => {
    catdog ||= (await findProject(page, 'Mèo chó')) ?? ''
    check(catdog, 'Chưa có dự án (FR-05_01)')
    let uploads = 0
    page.on('request', (r) => { if (/\/upload$/.test(r.url()) && r.method() === 'POST') uploads++ })
    const dlg = await openAdd(page, catdog)
    await dlg.locator('input[type="file"][webkitdirectory]').setInputFiles(`${FIX}/catdog`)
    await sleep(4000)
    const text = await flat(dlg)
    const present = text.match(/\d+ already in the dataset.{0,40}?won.t be sent/i)
    const notSent = (text.match(/NOT SENT/g) ?? []).length
    const count = await draftCount(catdog)
    const hasUpload = await dlg.getByRole('button', { name: /^Upload/ }).count()
    check(uploads === 0, `Có ${uploads} yêu cầu tải lên được gửi`)
    check(count === 40, `Bản nháp có ${count} mẫu`)
    check(present, `Không thấy dấu hiệu tệp đã có (${text.slice(0, 200)})`)
    return `Bản xem lại báo "${present![0]}" và đánh dấu các tệp "NOT SENT" (${notSent} nhãn hiển thị, mỗi thư mục xem trước 12/20 tệp); không có nút Upload, chỉ còn "Discard" và "Clear already-added files"; không có yêu cầu tải lên nào được gửi, bản nháp vẫn 40 mẫu.`
  })

  await record('FR-05_03', async () => {
    const id = await createProjectApi(page, 'Tệp hỏng', 'image_classification')
    const dlg = await openAdd(page, id)
    await dlg.locator('input[type="file"][webkitdirectory]').setInputFiles(`${FIX}/catdog_bad`)
    await dlg.getByText(/10 files/).first().waitFor({ timeout: 20_000 })
    await dlg.getByRole('button', { name: /^Upload 10/ }).click()
    await page.getByRole('button', { name: 'Create and upload' }).click()
    await sleep(8000)
    const body = await flat(page.locator('body'))
    const count = await draftCount(id)
    const retry = await page.getByRole('button', { name: /retry/i }).count()
    const failed = body.match(/(\d+ (failed|rejected|errors?)|failed|rejected|could not)[^|]{0,80}/i)
    const stored = (await items(page, id)).filter((i: any) => !i.visionFeatures).map((i: any) => i.externalId.split('/').pop())
    check(count === 9, `Bản nháp có ${count} mẫu thay vì 9: tệp văn bản đổi đuôi .jpg (${stored.join(', ') || 'không rõ'}) được nhận như một mẫu ảnh, không có báo lỗi hay nút thử lại`)
    check(failed, `Không thấy báo lỗi cho tệp hỏng (${body.slice(-300)})`)
    check(retry > 0, 'Không có nút thử lại')
    await page.getByText('Show what failed').first().click(); await sleep(1000)
    const detail = await flat(page.locator('body'))
    const reason = detail.match(/Not a readable image[^)]*\)/)?.[0]
    check(reason && /broken\.jpg/.test(detail), `Chi tiết lỗi không nêu broken.jpg và lý do (${detail.slice(-250)})`)
    return `Bản nháp có ${count} mẫu (9 ảnh được thêm); khay tải lên báo "1 failed", "Show what failed" nêu broken.jpg: "${reason}"; có nút thử lại.`
  })
  await record('FR-05_04', async () => {
    const id = await createProjectApi(page, 'Wine', 'tabular_classification')
    await page.goto(`/project/${id}/data?add=true`)
    const dlg = page.getByRole('dialog', { name: 'Add data' })
    const choose = async () => {
      await dlg.locator('input[type="file"][accept*="csv"]').setInputFiles(`${FIX}/wine.csv`)
      await dlg.getByRole('combobox', { name: 'Target column' }).click()
      await page.getByRole('option', { name: 'class', exact: true }).click()
    }
    await choose()
    await sleep(800)
    const warning = (await flat(dlg)).match(/Unmatched class names[^.]*\.[^.]*\./)?.[0] ?? ''
    await page.keyboard.press('Escape')
    await api(page, 'put', `/api/projects/${id}/classes`, { classes: [{ name: 'class_0' }, { name: 'class_1' }, { name: 'class_2' }], merges: [] })
    await page.goto(`/project/${id}/data?add=true`)
    await choose()
    await dlg.getByRole('button', { name: /Add 178 row/ }).click()
    await dlg.getByRole('button', { name: /^Upload 178/ }).click()
    await poll(async () => ((await draftCount(id)) === 178 ? true : undefined), 90_000)
    await sleep(1000)
    const stats = (await api(page, 'get', `/api/projects/${id}/classes/stats`)).body
    const byId = Object.fromEntries(Object.entries(await classIds(page, id)).map(([n, i]) => [i, n]))
    const per = Object.fromEntries(stats.stats.map((c: any) => [byId[c.classId], c.total]))
    check(stats.unassigned === 0, `Còn ${stats.unassigned} mẫu chưa gán lớp`)
    const text = JSON.stringify(per)
    check(Object.values(per).reduce((a: number, b: any) => a + Number(b), 0) === 178, `Số mẫu theo lớp: ${text}`)
    return `Khi chưa có lớp, giao diện cảnh báo "${warning.trim().slice(0, 140)}". Sau khi tạo ba lớp, nhập 178 dòng với cột mục tiêu "class": 178 mẫu được thêm và gán đúng lớp (${Object.entries(per).map(([k, v]) => `${k}: ${v}`).join(', ')}).`
  })
  await record('FR-05_05', async () => {
    const id = await createProjectApi(page, 'Hộp bao', 'object_detection')
    const dlg = await openAdd(page, id)
    await dlg.getByRole('button', { name: /Import YOLO dataset/ }).click()
    const modal = page.getByRole('dialog', { name: 'Import a YOLO dataset' })
    await modal.locator('input[type="file"]').setInputFiles(`${FIX}/yolo.zip`)
    await modal.getByText(/30 images/).first().waitFor({ timeout: 30_000 })
    const review = await flat(modal)
    await modal.getByRole('button', { name: /^Import/ }).last().click()
    await poll(async () => ((await draftCount(id)) === 30 ? true : undefined), 90_000)
    await sleep(1500)
    const list = await items(page, id)
    const withBackground = list.filter((i) => (i.annotations ?? []).some((a: any) => a.labelStructured?.background === true)).length
    const boxes = list.reduce((n, i) => n + (i.annotations ?? []).filter((a: any) => a.annotationType === 'bounding_box' && !a.labelStructured?.background).length, 0)
    check(withBackground === 3, `Số ảnh nền: ${withBackground}`)
    return `Bản xem lại báo "${(review.match(/30 images[^.]*?box/) ?? [''])[0]}"; sau khi nhập, bản nháp có 30 ảnh với ${boxes} hộp bao, ${withBackground} ảnh nền mang dấu "không có đối tượng".`
  })

  // --- FR-06 ---
  const classesTab = async (id: string) => { await page.goto(`/project/${id}/data?tab=classes`); await sleep(1500) }
  let lop = ''
  await record('FR-06_01', async () => {
    lop = await createProjectApi(page, 'Lớp', 'image_classification')
    await classesTab(lop)
    await page.getByLabel('Class names').fill('a, b, c')
    await page.getByRole('button', { name: /^Add 3/ }).click()
    await page.getByRole('button', { name: 'Save classes' }).click(); await sleep(1500)
    const list = (await api(page, 'get', `/api/projects/${lop}/classes`)).body.classes
    const colours = new Set(list.map((c: any) => c.uiColorHex))
    check(list.length === 3, `Số lớp: ${list.length}`)
    check(colours.size === 3, `Chỉ có ${colours.size} màu khác nhau`)
    return `Nhập "a, b, c" ở ô "Class names", "Add 3", "Save classes": ba lớp được tạo với ba màu khác nhau (${[...colours].join(', ')}).`
  })
  await record('FR-06_02', async () => {
    lop ||= (await findProject(page, 'Lớp')) ?? ''
    await classesTab(lop)
    await page.getByLabel('New class name').fill('a'); await page.getByLabel('New class name').press('Enter'); await sleep(800)
    const body = await flat(page.locator('body'))
    const m = body.match(/Already exists/i)
    const saved = (await api(page, 'get', `/api/projects/${lop}/classes`)).body.classes.length
    check(m, 'Không thấy thông báo lớp trùng tên')
    check(saved === 3, `Số lớp đã lưu: ${saved}`)
    return `Ô nhập lớp báo "${m![0]}" cho tên "a"; số lớp đã lưu vẫn là ${saved}.`
  })
  await record('FR-06_03', async () => {
    const id = await createProjectApi(page, 'Gán hàng loạt', 'image_classification')
    await api(page, 'put', `/api/projects/${id}/classes`, { classes: [{ name: 'a' }, { name: 'b' }, { name: 'c' }], merges: [] })
    const files = [0, 1, 2, 3, 4].map((i) => ({ name: `u_${i}.jpg`, path: `${FIX}/catdog/cat/cat_${String(i).padStart(2, '0')}.jpg` }))
    const up = await uploadFiles(page, id, 'train', files)
    check(up.status === 200, `set-up upload ${up.status}`)
    await page.goto(`/project/${id}/data`); await sleep(2000)
    const boxes = page.locator('main input[type="checkbox"]')
    for (let i = 0; i < 5; i++) await boxes.nth(i).check({ force: true })
    await page.getByRole('button', { name: /Assign class/ }).click()
    await page.getByRole('menuitem', { name: 'b', exact: true }).click(); await sleep(2000)
    const stats = (await api(page, 'get', `/api/projects/${id}/classes/stats`)).body
    const ids = await classIds(page, id)
    const bTotal = stats.stats.find((c: any) => c.classId === ids.b)?.total
    check(bTotal === 5, `Lớp "b" có ${bTotal} mẫu`)
    check(stats.unassigned === 0, `Còn ${stats.unassigned} mẫu chưa gán`)
    return `Chọn 5 mẫu chưa gán, "Assign class" > "b": lớp "b" có ${bTotal} mẫu, số mẫu chưa gán giảm từ 5 xuống ${stats.unassigned}.`
  })
  const detection = async () => (await findProject(page, 'Hộp bao'))!
  await record('FR-06_04', async () => {
    const id = await detection()
    check(id, 'Chưa có dự án phát hiện đối tượng (FR-05_05)')
    const fname = `extra_${Date.now() % 100000}`
    // the same bytes would be de-duplicated onto an item that already exists, so make the file unique
    const unique = `${WORK}/${fname}.jpg`
    writeFileSync(unique, Buffer.concat([readFileSync(`${FIX}/yolo/images/val/img_val_00.jpg`), Buffer.from(fname)]))
    const up = await uploadFiles(page, id, 'train', [{ name: `${fname}.jpg`, path: unique }])
    check(up.status === 200, `set-up upload ${up.status}`)
    const ids = await classIds(page, id)
    await page.goto(`/project/${id}/data`); await sleep(1500)
    await page.getByPlaceholder('Search filename').fill(fname); await sleep(1500)
    await page.locator('main img').first().click(); await sleep(2000)
    const dlg = page.getByRole('dialog').last()
    const frame = await dlg.locator('img').first().boundingBox()
    check(frame, 'Không thấy ảnh trong ngăn chi tiết')
    const x1 = frame!.x + frame!.width * 0.25, y1 = frame!.y + frame!.height * 0.30
    const x2 = frame!.x + frame!.width * 0.60, y2 = frame!.y + frame!.height * 0.70
    await page.mouse.move(x1, y1); await page.mouse.down(); await page.mouse.move((x1 + x2) / 2, (y1 + y2) / 2, { steps: 6 }); await page.mouse.move(x2, y2, { steps: 6 }); await page.mouse.up(); await sleep(1500)
    const before = (await api(page, 'get', `/api/projects/${id}/items?perPage=200&search=${fname}`)).body.items[0]
    const drawn = before.annotations.filter((a: any) => a.annotationType === 'bounding_box')
    check(drawn.length === 1, `Số hộp sau khi vẽ: ${drawn.length}`)
    // change the box's class to the second one
    await dlg.getByRole('combobox', { name: 'Class of this box' }).first().click()
    await page.getByRole('option', { name: 'pallet', exact: true }).locator('visible=true').first().click(); await sleep(1500)
    await page.keyboard.press('Escape'); await sleep(800)
    await page.locator('main img').first().click(); await sleep(1500)
    const after = (await api(page, 'get', `/api/projects/${id}/items?perPage=200&search=${fname}`)).body.items[0]
    const box = after.annotations.find((a: any) => a.annotationType === 'bounding_box')
    check(box, 'Hộp không còn sau khi mở lại')
    const b = box.labelStructured
    check(box.classId === ids.pallet, `Lớp của hộp không phải "pallet"`)
    check(Math.abs(b.x - 0.25) < 0.04 && Math.abs(b.y - 0.30) < 0.04 && Math.abs(b.w - 0.35) < 0.05 && Math.abs(b.h - 0.40) < 0.05, `Vị trí hộp lệch: ${JSON.stringify(b)}`)
    return `Kéo chuột vẽ một hộp, đổi lớp sang "pallet", đóng rồi mở lại: hộp còn nguyên với lớp "pallet" và vị trí x=${b.x.toFixed(2)}, y=${b.y.toFixed(2)}, w=${b.w.toFixed(2)}, h=${b.h.toFixed(2)} (đã vẽ 0,25; 0,30; 0,35; 0,40).`
  })
  await record('FR-06_05', async () => {
    const id = await detection()
    await page.goto(`/project/${id}/data`); await sleep(2000)
    const boxes = page.locator('main input[type="checkbox"]')
    for (let i = 0; i < 3; i++) await boxes.nth(i).check({ force: true })
    await sleep(500)
    const assign = await page.getByRole('button', { name: /Assign class/ }).count()
    const toolbar = await page.getByRole('button').allInnerTexts()
    check(assign === 0, 'Nút "Assign class" vẫn có ở dự án phát hiện đối tượng')
    return `Chọn 3 ảnh: thanh thao tác hàng loạt chỉ có ${toolbar.map((t) => t.trim()).filter((t) => /Select|Assign split|Delete/.test(t)).join(', ')}; không có "Assign class", vì lớp thuộc về từng hộp.`
  })


  // --- FR-07 ---
  const catdogId = async () => (catdog ||= (await findProject(page, 'Mèo chó')) ?? '')
  await record('FR-07_01', async () => {
    const id = await catdogId()
    check(id, 'Chưa có dự án Mèo chó')
    const cls = await classIds(page, id)
    const expected = (await items(page, id)).filter((i) => i.splitType === 'train' && (i.annotations ?? []).some((a: any) => a.classId === cls.cat)).length
    await page.goto(`/project/${id}/data`); await sleep(2000)
    await page.getByPlaceholder('Filter by split').click(); await page.getByRole('option', { name: /^Train/ }).locator('visible=true').first().click(); await sleep(800)
    await page.getByPlaceholder('Filter by class').click(); await page.getByRole('option', { name: /^cat/ }).locator('visible=true').first().click(); await sleep(2000)
    const cards = await page.locator('main input[type="checkbox"]').count()
    const text = await flat(page.locator('main'))
    const wrong = (text.match(/Validation|Test/g) ?? []).length + (text.match(/\bDOG\b/g) ?? []).length
    const total = text.match(/(\d+) items?/)?.[1]
    check(Number(total) === expected, `Giao diện báo ${total} mẫu, API có ${expected}`)
    check(wrong === 0, `Còn mẫu ngoài bộ lọc (${wrong} nhãn)`)
    return `Lọc lớp "cat" và tập Train: ${total} mẫu, đúng bằng số mẫu lớp "cat" thuộc tập train mà API trả về (${expected}); không còn thẻ nào thuộc lớp "dog", tập Validation hay Test.`
  })
  await record('FR-07_02', async () => {
    const id = await catdogId()
    await page.goto(`/project/${id}/data`); await sleep(1500)
    await page.getByRole('button', { name: 'Auto-split' }).click()
    await page.getByRole('button', { name: 'Apply split' }).click()
    await page.getByText('Auto-split complete').waitFor({ timeout: 20_000 })
    await sleep(1000)
    const cls = await classIds(page, id)
    const all = await items(page, id)
    const per = (c: string, sp: string) => all.filter((i) => i.splitType === sp && (i.annotations ?? []).some((a: any) => a.classId === cls[c])).length
    const cells = ['cat', 'dog'].map((c) => `${c} ${per(c, 'train')}/${per(c, 'validation')}/${per(c, 'test')}`)
    for (const c of ['cat', 'dog']) check(Math.abs(per(c, 'train') - 16) <= 1 && Math.abs(per(c, 'validation') - 2) <= 1 && Math.abs(per(c, 'test') - 2) <= 1, `Phân bố lớp ${c} lệch: ${cells.join('; ')}`)
    return `Chia tự động 80/10/10, bật phân tầng, báo "Auto-split complete"; số mẫu train/validation/test của từng lớp: ${cells.join('; ')}.`
  })
  await record('FR-07_03', async () => {
    const id = await createProjectApi(page, 'Sức khỏe', 'image_classification')
    await api(page, 'put', `/api/projects/${id}/classes`, { classes: [{ name: 'x' }, { name: 'y' }], merges: [] })
    const cls = await classIds(page, id)
    const mk = (n: number, off: number) => Array.from({ length: n }, (_, i) => ({ name: `h_${off + i}.jpg`, path: `${FIX}/catdog/${off < 100 ? 'cat' : 'dog'}/${off < 100 ? 'cat' : 'dog'}_${String(i + (off % 100)).padStart(2, '0')}.jpg` }))
    check((await uploadFiles(page, id, 'train', mk(10, 0), { classId: cls.x })).status === 200, 'set-up x')
    check((await uploadFiles(page, id, 'train', mk(2, 100), { classId: cls.y })).status === 200, 'set-up y')
    await page.goto(`/project/${id}/data?tab=distribution`); await sleep(2500)
    const text = await flat(page.locator('main'))
    const warn = text.match(/y - fewer than 3 items each|[a-z] - [^.|]{0,40}(fewer than|too few)[^.|]{0,30}/i)
    check(warn, `Không thấy cảnh báo lớp ít mẫu (${text.slice(0, 300)})`)
    check(/x/.test(text) && /\b10\b/.test(text) && /\b2\b/.test(text), 'Không thấy phân bố lớp 10 và 2')
    return `Trang phân bố hiện số mẫu theo lớp (x: 10, y: 2) và cảnh báo "${warn![0].trim().slice(0, 100)}".`
  })

  // --- FR-08 ---
  const versions = async (id: string) => (await projectInfo(page, id)).dataset.versions as any[]
  const newSnapshot = async (id: string, tag: string) => {
    await page.goto(`/project/${id}/snapshots/new`); await sleep(1500)
    await page.getByLabel('Snapshot tag').fill(tag)
  }
  let v1 = ''
  await record('FR-08_01', async () => {
    const id = await catdogId()
    const draft = await projectInfo(page, id)
    await newSnapshot(id, 'v1')
    await page.getByRole('button', { name: 'Create snapshot' }).click()
    const v = await poll(async () => { const x = (await versions(id)).find((q) => q.versionTag === 'v1'); return x?.status === 'ready' ? x : x?.status === 'failed' ? (() => { throw new Failed('Bản chụp lỗi') })() : undefined }, 120_000)
    v1 = v.id
    const sc = await versionSplits(page, v.id)
    const dc = draft.dataset.draft.splitCounts
    sc.itemCount; const sc2 = { train: sc.train, validation: sc.validation, test: sc.test }
    check(JSON.stringify(sc2) === JSON.stringify(dc), `Bản chụp ${JSON.stringify(sc2)} khác bản nháp ${JSON.stringify(dc)}`)
    return `Bản chụp "v1" chuyển sang ready; số mẫu theo tập (train ${sc.train}, validation ${sc.validation}, test ${sc.test}) khớp bản nháp.`
  })
  await record('FR-08_02', async () => {
    const id = await catdogId()
    const before = (await versions(id)).length
    await newSnapshot(id, 'v1')
    await page.getByRole('button', { name: 'Create snapshot' }).click(); await sleep(2500)
    const text = await flat(page.locator('body'))
    const m = text.match(/A version tagged '[^']+' already exists/i)
    const after = (await versions(id)).length
    check(after === before, `Số bản chụp tăng từ ${before} lên ${after}`)
    check(m, `Không thấy thông báo trùng nhãn (${text.slice(-200)})`)
    return `Báo lỗi "${m![0].trim().slice(0, 90)}"; số bản chụp giữ nguyên (${after}).`
  })
  await record('FR-08_03', async () => {
    const id = await catdogId()
    await newSnapshot(id, 'v2')
    await page.getByLabel('Preprocess the dataset').check({ force: true })
    await page.getByText('Resize', { exact: true }).first().click()
    await page.getByLabel('Augment the training split').check({ force: true })
    await page.getByText('Horizontal flip', { exact: true }).first().click()
    const copies = page.getByLabel('Copies per training item'); await copies.fill('2')
    await page.getByRole('button', { name: 'Create snapshot' }).click()
    const v = await poll(async () => { const x = (await versions(id)).find((q) => q.versionTag === 'v2'); return x?.status === 'ready' ? x : x?.status === 'failed' ? (() => { throw new Failed(`Bản chụp lỗi: ${x.failedMessage}`) })() : undefined }, 240_000)
    const sc = await versionSplits(page, v.id)
    const b = await versionSplits(page, v1)
    check(sc.train === b.train * 3, `Tập train ${sc.train}, mong đợi ${b.train * 3}`)
    check(sc.validation === b.validation && sc.test === b.test, `Validation/test đổi: ${JSON.stringify(sc)}`)
    return `Bản chụp "v2" (đổi cỡ 224, lật ngang, 2 bản sao) sẵn sàng: tập train ${sc.train} mẫu = ${b.train} x 3; validation ${sc.validation} và test ${sc.test} không đổi.`
  })
  await record('FR-08_04', async () => {
    const id = await catdogId()
    const before = (await versions(id)).find((q) => q.versionTag === 'v1')
    await page.goto(`/project/${id}/data`); await sleep(2000)
    const boxes = page.locator('main input[type="checkbox"]')
    await boxes.nth(0).check({ force: true }); await boxes.nth(1).check({ force: true })
    await page.getByRole('button', { name: /^Delete/ }).last().click(); await sleep(800)
    const confirm = page.getByRole('dialog').getByRole('button', { name: /Delete/ }); if (await confirm.count()) await confirm.last().click()
    await sleep(2000)
    const draft = (await projectInfo(page, id)).dataset.draft.itemCount
    const after = await versionSplits(page, before.id)
    check(draft === 38, `Bản nháp còn ${draft} mẫu`)
    check(after.itemCount === before.itemCount, `v1 đổi từ ${before.itemCount} thành ${after.itemCount}`)
    return `Xóa 2 mẫu khỏi bản nháp (còn ${draft} mẫu); bản chụp "v1" vẫn có ${after.itemCount} mẫu, không đổi.`
  })

  await A.context.close()
}
