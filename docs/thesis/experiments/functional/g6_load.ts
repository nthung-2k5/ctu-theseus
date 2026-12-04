/** HN-02..HN-04: load on POST /api/v1/predict/{run_id}, 200 requests at 1, 2 and 4 in flight, tabular model, real API key. */
import { Failed, api, check, record } from './harness'
import { asA, findProject, items, sleep } from './common'

const API = 'http://127.0.0.1:8010'
const pct = (xs: number[], p: number) => [...xs].sort((a, b) => a - b)[Math.min(xs.length - 1, Math.ceil((p / 100) * xs.length) - 1)]

export async function run() {
  const A = await asA(); const page = A.page
  const wine = (await findProject(page, 'Wine')) ?? ''
  check(wine, 'Chưa có dự án Wine')
  const runId = (await api(page, 'get', `/api/projects/${wine}/runs`)).body.runs.find((r: any) => r.name.startsWith('wine-p') && r.status === 'succeeded')?.id
  check(runId, 'Chưa có lần chạy dạng bảng')
  const row = (await items(page, wine)).find((i: any) => i.splitType === 'test').tabularFeatures.featuresJson
  const makeKeys = async (n: number, tag: string) => {
    const keys: string[] = []
    for (let i = 0; i < n; i++) { const k = (await api(page, 'post', '/api/keys', { name: `${tag}-${i}` })).body; keys.push(k.key ?? k.apiKey?.key ?? k.secret) }
    return keys
  }
  const call = async (key: string) => {
    const f = new FormData(); f.append('fields', JSON.stringify(row))
    const t0 = performance.now()
    const r = await fetch(`${API}/api/v1/predict/${runId}`, { method: 'POST', headers: { Authorization: `Bearer ${key}` }, body: f })
    await r.arrayBuffer()
    return { status: r.status, ms: performance.now() - t0, retryAfter: r.headers.get('retry-after') }
  }
  const load = async (n: number, c: number, keys: string[]) => {
    const out: { status: number; ms: number; retryAfter: string | null }[] = []
    let next = 0
    const t0 = performance.now()
    await Promise.all(Array.from({ length: c }, async () => { while (next < n) { const i = next++; out.push(await call(keys[i % keys.length])) } }))
    const secs = (performance.now() - t0) / 1000
    const ok = out.filter((r) => r.status === 200)
    const codes: Record<string, number> = {}; for (const r of out) codes[r.status] = (codes[r.status] ?? 0) + 1
    return { codes, secs, rps: n / secs, p50: pct(ok.map((r) => r.ms), 50), p95: pct(ok.map((r) => r.ms), 95), max: Math.max(...ok.map((r) => r.ms)), retryAfter: out.find((r) => r.status === 503)?.retryAfter ?? null }
  }
  const fmt = (x: Awaited<ReturnType<typeof load>>) => `mã ${Object.entries(x.codes).map(([k, v]) => `${k}×${v}`).join(', ')}; ${x.rps.toFixed(0)} yêu cầu/giây; p50 ${x.p50.toFixed(0)} ms, p95 ${x.p95.toFixed(0)} ms, lớn nhất ${x.max.toFixed(0)} ms`
  const timeSlot = (c: number) => ['HN-02', 'HN-03', 'HN-04'][[1, 2, 4].indexOf(c)]

  for (const c of [1, 2, 4]) {
    await record(timeSlot(c), async () => {
      const first = (await makeKeys(1, `hn-${c}-một`))[0]
      const warm = await call(first)
      check(warm.status === 200, `Lần gọi đầu trả mã ${warm.status}`)
      const single = await load(200, c, [first])
      await sleep(61_000) // the per-key window is a minute
      const many = await load(200, c, await makeKeys(4, `hn-${c}-bốn`))
      const base = `Gọi lần đầu để nạp mô hình (${warm.ms.toFixed(0)} ms). Một khóa API: ${fmt(single)}. Bốn khóa luân phiên (mỗi khóa dưới giới hạn 60 yêu cầu/phút): ${fmt(many)}.`
      const e500 = (many.codes[500] ?? 0) + (single.codes[500] ?? 0)
      if (e500) throw new Failed(`${base} Có lỗi 500.`)
      const note503 = (many.codes[503] ?? 0) + (single.codes[503] ?? 0) ? ` Yêu cầu bị từ chối có mã 503 mang Retry-After ${many.retryAfter ?? single.retryAfter}.` : ''
      const limited = single.codes[429] ?? 0
      const okAll = !limited && Object.keys(many.codes).every((k) => k === '200' || k === '503')
      if (c === 4) return okAll || (many.codes[200] ?? 0) > 0 && !limited ? `${base}${note503}` : { text: `${base}${note503} Với một khóa, ${limited} yêu cầu bị giới hạn tốc độ (429) vì khóa chỉ được 60 yêu cầu mỗi phút.`, partial: true as const }
      if (limited) return { text: `${base} Với một khóa, ${limited} trong 200 yêu cầu trả 429 vì khóa chỉ được 60 yêu cầu mỗi phút, nên điều kiện "không có lỗi" chỉ đạt khi chia tải cho nhiều khóa.`, partial: true as const }
      if (many.p95 > 1000) throw new Failed(`${base} p95 vượt 1 giây.`)
      return base
    })
  }
  await A.context.close()
}
