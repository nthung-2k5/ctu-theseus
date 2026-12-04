/** HT-01..HT-08: end-to-end scenarios. */
import { Failed, WORK, api, check, poll, record, newPage, shot } from './harness'
import { FIX, asA, classIds, createProjectApi, findProject, flat, items, openAdd, projectInfo, sleep } from './common'

export async function run() {
  const A = await asA()
  const page = A.page
  const draftCount = async (id: string) => (await projectInfo(page, id)).dataset.draft?.itemCount ?? 0

  await record('HT-08', async () => {
    const id = await createProjectApi(page, 'HT-08', 'image_classification')
    const dlg = await openAdd(page, id)
    await dlg.locator('input[type="file"][webkitdirectory]').setInputFiles(`${FIX}/ht08`)
    await dlg.getByText(/files/).first().waitFor({ timeout: 30_000 })
    await sleep(6000)
    const review = await flat(dlg)
    const dupNote = review.match(/\d+ already in the dataset \(or repeated\) won.t be sent/i)?.[0]
    // the misplaced picture: move it to the right class in the table view
    await dlg.getByText('Table', { exact: true }).first().click(); await sleep(1500)
    const target = dlg.getByText('misplaced_cat.jpg')
    for (let i = 0; i < 80 && !(await target.isVisible().catch(() => false)); i++) { await page.mouse.move(640, 560); await page.mouse.wheel(0, 700); await sleep(250) }
    check(await target.isVisible(), 'Không cuộn tới được tệp misplaced_cat.jpg trong bảng')
    const ty = (await target.boundingBox())!.y
    const combos = dlg.getByRole('combobox')
    let pick = -1, best = 1e9
    for (let i = 0; i < await combos.count(); i++) { const bb = await combos.nth(i).boundingBox(); if (bb && Math.abs(bb.y - ty) < best) { best = Math.abs(bb.y - ty); pick = i } }
    const classBox = combos.nth(pick)
    const before = await classBox.inputValue()
    await classBox.click()
    await page.keyboard.press('ArrowUp'); await page.keyboard.press('Enter'); await sleep(800)
    const after = await classBox.inputValue()
    check(before !== after, `Lớp của tệp không đổi (${before})`)
    const upload = dlg.getByRole('button', { name: /^Upload/ })
    const label = (await upload.innerText()).replace(/\s+/g, ' ')
    await upload.click()
    const confirm = page.getByRole('button', { name: 'Create and upload' })
    if (await confirm.isVisible({ timeout: 5000 }).catch(() => false)) await confirm.click()
    // leave straight away: close the drawer and go to another page while the job runs
    await sleep(400)
    await page.keyboard.press('Escape'); await sleep(300)
    await page.getByRole('link', { name: /Projects/i }).first().click()
    await page.waitForURL(/\/projects/)
    const stillRunning = await draftCount(id)
    await poll(async () => ((await draftCount(id)) >= 197 ? true : undefined), 180_000, 2000)
    // the job is over once the tray says what it could not add
    await page.getByText('Show what failed').first().waitFor({ timeout: 60_000 })
    const tray = (await flat(page.locator('body'))).match(/\d+ failed/i)?.[0]
    await page.getByText('Show what failed').first().click(); await sleep(1000)
    const detail = await flat(page.locator('body'))
    const reason = detail.match(/Not a readable image[^)]*\)/)?.[0]
    const named = /corrupt\.jpg/.test(detail)
    const list = await items(page, id)
    const cls = await classIds(page, id)
    const moved = list.find((i: any) => /misplaced_cat/.test(i.externalId))
    check(moved?.annotations?.some((a: any) => a.classId === cls.cat), 'Ảnh nhầm lớp không được đưa về "cat"')
    const total = await draftCount(id)
    check(total === 197, `Bản nháp có ${total} mẫu, mong đợi 197 (201 tệp trừ 3 ảnh trùng và 1 tệp hỏng)`)
    check(tray && named && reason, `Khay tải lên không nêu tệp hỏng (${detail.slice(-250)})`)
    // drop the same data again: only the file that was refused is not in the dataset yet
    const dlg2 = await openAdd(page, id)
    await dlg2.locator('input[type="file"][webkitdirectory]').setInputFiles(`${FIX}/ht08`)
    await sleep(8000)
    const again = await flat(dlg2)
    const notSent = again.match(/(\d+) already in the dataset \(or repeated\) won.t be sent/i)
    const button = (await dlg2.getByRole('button', { name: /^Upload/ }).innerText()).replace(/\s+/g, ' ')
    check(notSent && Number(notSent[1]) === 200 && /Upload 1 file/.test(button), `Lần thả thứ hai: ${notSent?.[0]}; nút "${button}"`)
    return `Bản xem lại báo ${dupNote ? `"${dupNote}" (ảnh trùng)` : 'số tệp'} và chưa nêu tệp hỏng; đưa ảnh nhầm lớp về "cat" trong bảng; bấm Upload (${label}), chuyển sang /projects ngay khi việc nền chạy: bản nháp có ${total} mẫu khi xong, khay tải lên báo "${tray}" và nêu corrupt.jpg: "${reason}". Thả lại cùng thư mục: "${notSent![0]}", nút còn "${button}" (chỉ tệp hỏng, chưa từng được thêm).`
  })
  await A.context.close()
}
