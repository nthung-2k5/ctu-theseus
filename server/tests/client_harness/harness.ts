// Runs dataset_ops on one JSON case per line of stdin and prints one JSON answer per line.
// Driven by tests/test_export_dataset_ops_clients.py.
import { datasetOps, replayAudio, replayImage, replayRecord, replayText } from './dataset_ops'

const decode = (text: string) => new Uint8Array(Buffer.from(text, 'base64'))
const encode = (data: Uint8Array) => Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString('base64')

for await (const line of console) {
  if (!line.trim()) continue
  const request = JSON.parse(line)
  let answer: unknown
  if (request.kind === 'parse') {
    try {
      answer = { ops: datasetOps(request.manifest).length }
    } catch (error) {
      answer = { error: String(error) }
    }
  } else if (request.kind === 'image') {
    const image = replayImage({ width: request.width, height: request.height, data: decode(request.data) }, request.ops)
    answer = { width: image.width, height: image.height, data: encode(image.data) }
  } else if (request.kind === 'audio') {
    const channels = request.channels.map((c: string) => new Float32Array(decode(c).slice().buffer))
    const out = replayAudio({ channels, rate: request.rate }, request.ops)
    answer = { rate: out.rate, channels: out.channels.map((c) => encode(new Uint8Array(c.buffer, c.byteOffset, c.byteLength))) }
  } else if (request.kind === 'text') {
    const text = new TextDecoder('utf-8', { ignoreBOM: true }).decode(decode(request.data))
    answer = { data: encode(new TextEncoder().encode(replayText(text, request.ops))) }
  } else {
    answer = { record: replayRecord(request.record, request.ops) }
  }
  console.log(JSON.stringify(answer))
}
