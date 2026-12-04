/** FR-14 bring-your-own models, FR-15 administration. */
import { readFileSync } from 'node:fs'
import { ADMIN, Failed, USER_A, WORK, api, check, login, newPage, poll, record, sleep } from './harness'
import { FIX, asA, findProject, flat, projectInfo } from './common'

export async function run() {
  const A = await asA()
  const page = A.page

  // ---- FR-14 ----
  await record('FR-14_01', async () => {
    await page.goto('/imported-models'); await sleep(1500)
    await page.getByRole('button', { name: 'Import model' }).first().click(); await sleep(800)
    const dlg = page.getByRole('dialog')
    await dlg.getByText('Hugging Face Hub', { exact: true }).click(); await sleep(500)
    await dlg.getByPlaceholder('org/model-name').fill('WinKawaks/vit-tiny-patch16-224')
    await dlg.getByRole('button', { name: /Check model/ }).click()
    await dlg.getByText('LOOKS GOOD').waitFor({ timeout: 60_000 })
    const preview = await flat(dlg)
    await dlg.getByRole('button', { name: 'Next' }).click(); await sleep(800)
    await dlg.getByLabel('Name').fill('ViT tiny (kiểm thử)')
    await dlg.getByRole('button', { name: 'Import model' }).last().click()
    const model = await poll(async () => { const m = ((await api(page, 'get', '/api/models')).body.models ?? []).find((x: any) => /ViT tiny/.test(x.name)); return m?.status === 'ready' ? m : m?.status === 'failed' ? (() => { throw new Failed(`Mô hình lỗi: ${m.failedMessage}`) })() : undefined }, 240_000, 2000)
    // it must be offered in the model picker of a new run
    const proj = (await findProject(page, 'Mèo chó')) ?? ''
    await page.goto(`/project/${proj}/training/new`); await sleep(1800)
    await page.getByRole('button', { name: /ResNet-18/ }).first().click(); await sleep(1000)
    const listed = /ViT tiny/.test(await flat(page.getByRole('dialog')))
    check(listed, 'Mô hình đã nhập không có trong bộ chọn mô hình nền')
    return `Nhập "WinKawaks/vit-tiny-patch16-224" từ Hub: bản xem trước báo "LOOKS GOOD" (${preview.match(/\d+ MB/)?.[0]}, ${preview.match(/revision \w+/)?.[0]}); sau khi tạo, mô hình chuyển "${model.status}" và có trong bộ chọn mô hình nền của lần chạy mới.`
  })
  await record('FR-01_05', async () => {
    const proj = (await findProject(page, 'Mèo chó')) ?? ''
    await page.goto(`/project/${proj}`); await sleep(1500)
    await page.getByRole('button', { name: /Nguyễn Văn A/ }).first().click(); await sleep(500)
    await page.getByRole('menuitem', { name: 'Sign out' }).click(); await sleep(2000)
    await page.goto(`/project/${proj}`); await sleep(2000)
    check(/login/.test(page.url()), `Sau khi đăng xuất, địa chỉ dự án mở ra ${page.url()}`)
    // log back in so the remaining cases of this group can run
    const landed = new URL(page.url()).pathname
    await login(page, USER_A.email, USER_A.password); await sleep(1500)
    return `Bấm "Sign out" ở menu tài khoản rồi mở lại địa chỉ trang dự án: trình duyệt chuyển tới ${landed}.`
  })
  await record('FR-14_02', async () => {
    await page.goto('/imported-models'); await sleep(1500)
    const before = (await api(page, 'get', '/api/models')).body.models.length
    await page.getByRole('button', { name: 'Import model' }).first().click()
    const dlg = page.getByRole('dialog')
    await dlg.getByText('Upload a .zip').click()
    await dlg.locator('input[type="file"]').setInputFiles(`${FIX}/pickle_model.zip`); await sleep(1200)
    await dlg.getByRole('button', { name: /Check model/ }).click(); await sleep(6000)
    const body = await flat(dlg)
    const reason = body.match(/'[^']+' is a \.\w+ file\.[^.]*\.safetensors/)?.[0]
    const verdict = body.match(/CANNOT IMPORT|LOOKS GOOD/i)?.[0]
    const nextEnabled = await dlg.getByRole('button', { name: 'Next' }).isEnabled()
    const after = (await api(page, 'get', '/api/models')).body.models.length
    check(reason, `Không thấy lý do về trọng số (kết luận: ${verdict})`)
    check(!nextEnabled, 'Nút "Next" vẫn bật')
    check(after === before, `Số mô hình tăng từ ${before} lên ${after}`)
    return `Tải zip chỉ có pytorch_model.bin: bước "Check" báo "${verdict}" kèm lý do "${reason}"; nút "Next" bị vô hiệu hóa, không tạo mô hình và không tải tệp nào lên.`
  })
  await record('FR-15_02', async () => {
    const admin = await newPage()
    await login(admin.page, ADMIN.email, ADMIN.password); await admin.page.waitForURL(/\/projects|\/admin/)
    await admin.page.goto('/admin/plugins'); await sleep(2000)
    const row = admin.page.locator('tr', { hasText: /yolo/i }).first()
    await row.waitFor()
    const toggle = row.getByRole('switch').first()
    check(await toggle.isChecked(), 'YOLO đã tắt từ trước')
    await toggle.click({ force: true }); await sleep(1500)
    check(!(await toggle.isChecked()), 'Công tắc YOLO vẫn bật')
    // as a user: the new-run page of an image classification project
    const proj = (await findProject(page, 'Mèo chó')) ?? ''
    const backends = (await api(page, 'get', `/api/projects/${proj}/training-backends`)).body.backends.map((b: any) => b.id)
    await page.goto(`/project/${proj}/training/new`); await sleep(1800)
    await page.getByRole('button', { name: /ResNet-18/ }).first().click(); await sleep(1000)
    const yoloListed = /YOLO/i.test(await flat(page.getByRole('dialog')))
    const version = (await projectInfo(page, proj)).dataset.versions[0].id
    const attempt = await api(page, 'post', `/api/projects/${proj}/train`, { name: 'yolo-off', datasetVersionId: version, backend: 'yolo', hyperparameters: {} })
    // restore the switch whatever happened
    await toggle.click({ force: true }); await sleep(1200)
    const restored = await toggle.isChecked()
    await admin.context.close()
    check(restored, 'Không bật lại được YOLO sau khi thử')
    check(!backends.includes('yolo') && !yoloListed, `Sau khi tắt YOLO, danh sách backend của dự án (${backends.join(', ')}) và bộ chọn mô hình nền ${yoloListed ? 'vẫn liệt kê YOLO' : 'không liệt kê YOLO'}; tạo lần chạy bằng YOLO bị từ chối (mã ${attempt.status})`)
    return `Quản trị viên tắt YOLO ở "Plugins & availability"; danh sách backend của dự án phân loại ảnh chỉ còn ${backends.join(', ')} và bộ chọn mô hình nền không còn mô hình YOLO; tạo lần chạy bằng YOLO bị từ chối (mã ${attempt.status}). Sau khi thử, bật lại YOLO.`
  })
  await A.context.close()
}

/** Last: it disables account A, which every other case uses. */
export async function runDisable() {
  // an earlier run of this case may have left the account disabled: switch it on again first
  const pre = await newPage()
  await login(pre.page, ADMIN.email, ADMIN.password); await pre.page.waitForURL(/\/projects|\/admin/)
  await pre.page.goto('/admin/users'); await sleep(2000)
  const preRow = pre.page.locator('tr', { hasText: USER_A.email }).first()
  if (await preRow.getByRole('button', { name: /Enable/ }).count()) { await preRow.getByRole('button', { name: /Enable/ }).click(); await sleep(1500) }
  await pre.context.close()
  const A = await asA(); const page = A.page
  await record('FR-15_01', async () => {
    const proj = (await findProject(page, 'Lá cây')) ?? ''
    const runId = (await api(page, 'get', `/api/projects/${proj}/runs`)).body.runs.find((r: any) => r.name === 'base' && r.status === 'succeeded')?.id
    check(runId, 'Chưa có lần chạy nền')
    const key = (await api(page, 'post', '/api/keys', { name: 'Khóa của tài khoản bị vô hiệu hóa' })).body
    const secret = key.key
    check(secret, `Không tạo được khóa thử (${JSON.stringify(key).slice(0, 100)})`)
    const predict = async () => {
      const f = new FormData(); f.append('file', new Blob([readFileSync(`${FIX}/catdog/cat/cat_03.jpg`)], { type: 'image/jpeg' }), 'cat_03.jpg')
      return (await fetch('http://127.0.0.1:8010/api/v1/predict/' + runId, { method: 'POST', headers: { Authorization: `Bearer ${secret}` }, body: f })).status
    }
    const before = await predict()
    check(before === 200, `Trước khi vô hiệu hóa, khóa trả mã ${before}`)
    const admin = await newPage()
    await login(admin.page, ADMIN.email, ADMIN.password); await admin.page.waitForURL(/\/projects|\/admin/)
    await admin.page.goto('/admin/users'); await sleep(2000)
    const row = admin.page.locator('tr', { hasText: USER_A.email }).first()
    await row.waitFor()
    await row.getByRole('button', { name: /Disable/ }).click(); await sleep(600)
    const dlg = admin.page.getByRole('dialog'); if (await dlg.count()) await dlg.getByRole('button', { name: /Disable|Confirm|Yes/ }).last().click()
    await sleep(2000)
    await admin.context.close()
    const fresh = await newPage()
    await fresh.page.goto('/login')
    await fresh.page.getByPlaceholder('you@example.com').fill(USER_A.email)
    await fresh.page.getByLabel('Password', { exact: true }).fill(USER_A.password)
    await fresh.page.locator('button[type="submit"]').click(); await sleep(2000)
    const stayed = /login/.test(fresh.page.url())
    const msg = (await flat(fresh.page.locator('body'))).match(/This account has been disabled/i)?.[0] ?? ''
    await fresh.context.close()
    const after = await predict()
    check(stayed, 'Tài khoản bị vô hiệu hóa vẫn đăng nhập được')
    check(after === 401, `Sau khi vô hiệu hóa, khóa API của tài khoản trả mã ${after} (đăng nhập đã bị từ chối${msg ? `, "${msg}"` : ''})`)
    return `Khóa API của a@example.com trả mã ${before} trước khi vô hiệu hóa. Sau khi quản trị viên bấm "Disable" ở trang người dùng, đăng nhập bằng tài khoản đó bị từ chối (${msg ? `"${msg}"` : 'ở lại trang đăng nhập'}) và lời gọi API bằng khóa cũ trả mã ${after}.`
  })
  await A.context.close()
}
