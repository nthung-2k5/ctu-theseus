import { Unzip, UnzipInflate, UnzipPassThrough } from 'fflate'

/** How much of the zip is read looking for config.json before giving up (it normally sits at the start). */
const MAX_SCAN_BYTES = 256 * 1024 * 1024
const MAX_CONFIG_BYTES = 2 * 1024 * 1024

/** `config.json` at the top of the zip, or inside the single folder that holds the model (`my-model/config.json`). */
const isConfigPath = (name: string) => /^([^/]+\/)?config\.json$/.test(name) && !name.startsWith('__MACOSX/')

/**
 * Read the model's `config.json` out of a zip without uploading it, so the form can say what the model is
 * before anything is sent. The zip is streamed entry by entry and reading stops as soon as the config is
 * found, so a multi-gigabyte zip costs only what precedes `config.json`.
 *
 * Returns null when there is no readable config.json in the part of the zip that was scanned (or the file is
 * not a zip at all): that is not an error here, the server checks the real thing after the upload.
 */
export async function readZipConfig(file: Blob): Promise<Record<string, unknown> | null> {
  let result: Record<string, unknown> | null = null
  let done = false

  const unzip = new Unzip()
  unzip.register(UnzipInflate)
  unzip.register(UnzipPassThrough)
  unzip.onfile = (entry) => {
    if (done || !isConfigPath(entry.name)) return // never started, so fflate skips the entry's bytes
    if (entry.originalSize !== undefined && entry.originalSize > MAX_CONFIG_BYTES) return
    const chunks: Uint8Array[] = []
    let size = 0
    entry.ondata = (error, chunk, final) => {
      if (done) return
      if (error) {
        done = true
        return
      }
      size += chunk.length
      if (size > MAX_CONFIG_BYTES) {
        done = true
        entry.terminate()
        return
      }
      chunks.push(chunk)
      if (!final) return
      done = true
      try {
        const parsed: unknown = JSON.parse(new TextDecoder().decode(concat(chunks, size)))
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) result = parsed as Record<string, unknown>
      } catch {
        // not JSON: reported as "no config.json" like a missing one
      }
    }
    entry.start()
  }

  try {
    const reader = file.stream().getReader()
    let scanned = 0
    while (!done && scanned < MAX_SCAN_BYTES) {
      const { value, done: finished } = await reader.read()
      if (finished) {
        unzip.push(new Uint8Array(0), true)
        break
      }
      scanned += value.length
      unzip.push(value, false)
    }
    await reader.cancel()
  } catch {
    // a corrupt or non-zip file: nothing readable
  }
  return result
}

function concat(chunks: Uint8Array[], size: number): Uint8Array {
  const out = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.length
  }
  return out
}

/** The names of the files in a zip, read from its central directory at the end, so no weights are read. */
export async function readZipNames(file: Blob): Promise<string[] | null> {
  try {
    const tailSize = Math.min(file.size, 70 * 1024)
    const tail = new Uint8Array(await file.slice(file.size - tailSize).arrayBuffer())
    let eocd = -1
    for (let i = tail.length - 22; i >= 0; i--) {
      if (tail[i] === 0x50 && tail[i + 1] === 0x4b && tail[i + 2] === 0x05 && tail[i + 3] === 0x06) {
        eocd = i
        break
      }
    }
    if (eocd < 0) return null
    const end = new DataView(tail.buffer, tail.byteOffset + eocd)
    const count = end.getUint16(10, true)
    const size = end.getUint32(12, true)
    const offset = end.getUint32(16, true)
    // ZIP64 (a field at its maximum) or a directory too big to read here: say nothing rather than guess.
    if (count === 0xffff || size === 0xffffffff || offset === 0xffffffff || size > 8 * 1024 * 1024) return null
    const directory = new Uint8Array(await file.slice(offset, offset + size).arrayBuffer())
    const view = new DataView(directory.buffer, directory.byteOffset)
    const names: string[] = []
    let at = 0
    while (at + 46 <= directory.length && view.getUint32(at, true) === 0x02014b50) {
      const nameLength = view.getUint16(at + 28, true)
      const extraLength = view.getUint16(at + 30, true)
      const commentLength = view.getUint16(at + 32, true)
      names.push(new TextDecoder().decode(directory.subarray(at + 46, at + 46 + nameLength)))
      at += 46 + nameLength + extraLength + commentLength
    }
    return names
  } catch {
    return null
  }
}

/** The extensions the server refuses in a model (`FORBIDDEN_EXTENSIONS` in `custom_models.py`): pickle-based weights and code. */
const FORBIDDEN_EXTENSIONS = [
  '.bin', '.pt', '.pth', '.ckpt', '.pkl', '.pickle', '.joblib', '.npy', '.npz', '.h5', '.hdf5', '.msgpack',
  '.py', '.pyc', '.pyd', '.so', '.dll', '.dylib', '.exe', '.sh', '.bat', '.cmd', '.ps1', '.jar',
] // biome-ignore format: one list

/** The first file in `names` the server would refuse, as a message the form can show; null when none. */
export function forbiddenFileMessage(names: string[]): string | null {
  for (const name of names) {
    if (name.startsWith('__MACOSX/') || name.endsWith('/')) continue
    const base = name.split('/').pop() ?? name
    const dot = base.lastIndexOf('.')
    const extension = dot >= 0 ? base.slice(dot).toLowerCase() : ''
    if (FORBIDDEN_EXTENSIONS.includes(extension)) {
      return `'${base}' is a ${extension} file. Pickle-based weights and code are not accepted; convert the weights to .safetensors`
    }
  }
  return null
}
