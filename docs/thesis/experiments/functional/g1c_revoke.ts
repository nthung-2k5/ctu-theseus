/** FR-02_03 on its own (g1 sets up a whole project first, so it cannot be repeated on a used database). */
import { readFileSync } from 'node:fs'
import { api, check, record } from './harness'
import { FIX, asA, findProject, sleep } from './common'

export async function run() {
  const A = await asA(); const page = A.page
  await record('FR-02_03', async () => {
    const proj = (await findProject(page, 'Lá cây')) ?? ''
    check(proj, 'Chưa có dự án nền của FR-02_02')
    const runId = (await api(page, 'get', `/api/projects/${proj}/runs`)).body.runs.find((r: any) => r.name === 'base' && r.status === 'succeeded')?.id
    check(runId, 'Chưa có lần chạy nền')
    await page.goto('/settings/api-keys')
    await page.getByRole('button', { name: 'New key' }).click()
    await page.getByPlaceholder('e.g. Production script').fill('Khóa sẽ thu hồi')
    await page.getByRole('button', { name: 'Create' }).click(); await sleep(1500)
    const key = (await page.locator('body').innerText()).match(/thsk_[0-9a-f]{40,}/)![0]
    await page.getByRole('button', { name: 'Done' }).click(); await sleep(500)
    const predict = async () => {
      const f = new FormData(); f.append('file', new Blob([readFileSync(`${FIX}/catdog/cat/cat_03.jpg`)], { type: 'image/jpeg' }), 'cat_03.jpg')
      return (await fetch(`http://127.0.0.1:8010/api/v1/predict/${runId}`, { method: 'POST', headers: { Authorization: `Bearer ${key}` }, body: f })).status
    }
    const before = await predict()
    check(before === 200, `Trước khi thu hồi, lời gọi trả mã ${before}`)
    await page.getByRole('button', { name: /revoke/i }).first().click(); await sleep(600)
    await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click(); await sleep(1500)
    const text = await page.locator('body').innerText()
    check(/REVOKED/.test(text), 'Khóa không chuyển sang trạng thái REVOKED')
    const after = await predict()
    check(after === 401, `Gọi lại trả mã ${after}`)
    return `Trước khi thu hồi, lời gọi API bằng khóa trả mã ${before}. Sau khi xác nhận ("Delete" trong hộp thoại), khóa chuyển sang trạng thái REVOKED và vẫn có trong danh sách (thu hồi mềm); lời gọi API bằng khóa đó trả mã ${after}.`
  })
  await A.context.close()
}
