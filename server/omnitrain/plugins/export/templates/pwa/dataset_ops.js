// The training snapshot's preprocessing (`datasetPreprocessing` in preprocessing.json, recipe "dataset_ops_v1").
//
// The model learned from its output, so every raw input goes through these steps before the model's own recipe.
// Each one repeats what the platform did in Python, to the byte for pixels and text. No library is needed.

const SUPPORTED = new Set([
  'image_resize', 'image_grayscale', 'text_lowercase', 'text_normalize_whitespace', 'audio_resample', 'audio_to_mono',
  'tabular_standardize', 'tabular_min_max',
])

/**
 * The manifest's ops in order, or none. Refuses a recipe or an op this app does not implement: skipping a step
 * would give confident, wrong predictions.
 */
export function datasetOps(manifest) {
  const recipe = manifest.datasetPreprocessing
  if (!recipe) return []
  if (recipe.recipe !== 'dataset_ops_v1') {
    throw new Error(`Unknown dataset preprocessing recipe '${recipe.recipe}'. Adapt this app.`)
  }
  const unknown = recipe.ops.filter((op) => !SUPPORTED.has(op.id)).map((op) => op.id)
  if (unknown.length > 0) {
    throw new Error(`This app does not implement the preprocessing op(s) ${unknown.join(', ')}`)
  }
  return recipe.ops
}

/** Rounds .5 to the nearest even integer, as Python's round() does. */
function halfEven(x) {
  const floor = Math.floor(x)
  const diff = x - floor
  if (diff < 0.5) return floor
  if (diff > 0.5) return floor + 1
  return floor % 2 === 0 ? floor : floor + 1
}

// -- Images ------------------------------------------------------------------------------------------------------
// An image is {width, height, data}: interleaved 8-bit RGB. The resize is Pillow's bicubic (ImagingResample), in
// its 8-bit fixed-point arithmetic.

const PRECISION = 1 << 22

function bicubic(x) {
  const a = -0.5
  const v = Math.abs(x)
  if (v < 1) return ((a + 2) * v - (a + 3)) * v * v + 1
  if (v < 2) return (((v - 5) * v + 8) * v - 4) * a
  return 0
}

/** For each output position: where its input window starts, and the fixed-point weights across it. */
function coefficients(inSize, outSize) {
  const scale = inSize / outSize
  const filterScale = Math.max(scale, 1)
  const support = 2 * filterScale
  return Array.from({ length: outSize }, (_, i) => {
    const center = (i + 0.5) * scale
    const start = Math.max(Math.trunc(center - support + 0.5), 0)
    const end = Math.min(Math.trunc(center + support + 0.5), inSize)
    const raw = []
    let total = 0
    for (let x = start; x < end; x++) {
      const w = bicubic((x - center + 0.5) / filterScale)
      raw.push(w)
      total += w
    }
    const weights = raw.map((w) => {
      const k = total === 0 ? w : w / total
      return Math.trunc((k < 0 ? -0.5 : 0.5) + k * PRECISION)
    })
    return { start, weights }
  })
}

const clip8 = (v) => Math.min(Math.max(Math.floor(v / PRECISION), 0), 255)

/** One pass along x (`horizontal`) or y. */
function resamplePass(image, size, horizontal) {
  const width = horizontal ? size : image.width
  const height = horizontal ? image.height : size
  const table = coefficients(horizontal ? image.width : image.height, size)
  const data = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const { start, weights } = table[horizontal ? x : y]
      for (let c = 0; c < 3; c++) {
        let sum = PRECISION / 2
        for (let k = 0; k < weights.length; k++) {
          const sx = horizontal ? start + k : x
          const sy = horizontal ? y : start + k
          sum += image.data[(sy * image.width + sx) * 3 + c] * weights[k]
        }
        data[(y * width + x) * 3 + c] = clip8(sum)
      }
    }
  }
  return { width, height, data }
}

/** `PIL.Image.resize((width, height), BICUBIC)`: horizontally, then vertically, skipping a side that already fits. */
function resizeBicubic(image, width, height) {
  let out = image
  if (out.width !== width) out = resamplePass(out, width, true)
  if (out.height !== height) out = resamplePass(out, height, false)
  return out
}

/** PIL's `convert("L")`, kept as three equal channels (which is what the model reads). */
function grayscale(image) {
  const data = new Uint8Array(image.data.length)
  for (let i = 0; i < data.length; i += 3) {
    const l = (image.data[i] * 19595 + image.data[i + 1] * 38470 + image.data[i + 2] * 7471 + 0x8000) >> 16
    data[i] = data[i + 1] = data[i + 2] = l
  }
  return { width: image.width, height: image.height, data }
}

/** Resize to fit inside width x height keeping the aspect ratio, centred on black. */
function resizeToFit(image, width, height) {
  const scale = Math.min(width / image.width, height / image.height)
  const newWidth = Math.max(1, halfEven(image.width * scale))
  const newHeight = Math.max(1, halfEven(image.height * scale))
  const resized = resizeBicubic(image, newWidth, newHeight)
  const data = new Uint8Array(width * height * 3)
  const left = Math.floor((width - newWidth) / 2)
  const top = Math.floor((height - newHeight) / 2)
  for (let y = 0; y < newHeight; y++) {
    data.set(resized.data.subarray(y * newWidth * 3, (y + 1) * newWidth * 3), ((y + top) * width + left) * 3)
  }
  return { width, height, data }
}

export function replayImage(image, ops) {
  let out = image
  for (const op of ops) {
    if (op.id === 'image_grayscale') {
      out = grayscale(out)
    } else if (op.id === 'image_resize') {
      const { width, height, mode } = op.params
      out = mode === 'fit' ? resizeToFit(out, width, height) : resizeBicubic(out, width, height)
    }
  }
  return out
}

// -- Text ----------------------------------------------------------------------------------------------------------

/** What Python's `\s` (and `str.isspace`) match. Every one is a single UTF-16 code unit. */
const WHITESPACE = [
  [9, 13], [28, 32], [133, 133], [160, 160], [5760, 5760], [8192, 8202], [8232, 8233], [8239, 8239], [8287, 8287],
  [12288, 12288],
]
const isWhitespace = (unit) => WHITESPACE.some(([lo, hi]) => unit >= lo && unit <= hi)

export function replayText(text, ops) {
  let out = text
  for (const op of ops) {
    if (op.id === 'text_lowercase') {
      out = out.toLowerCase()
    } else if (op.id === 'text_normalize_whitespace') {
      let collapsed = ''
      let gap = false
      for (let i = 0; i < out.length; i++) {
        if (isWhitespace(out.charCodeAt(i))) {
          gap = true
        } else {
          if (gap && collapsed !== '') collapsed += ' '
          gap = false
          collapsed += out[i]
        }
      }
      out = collapsed
    }
  }
  return out
}

// -- Audio ---------------------------------------------------------------------------------------------------------
// A recording is {channels: Float32Array[], rate}.

/** Linear interpolation onto `numpy.linspace(0, frames - 1, newFrames)`. */
function interpolate(samples, newFrames) {
  const out = new Float32Array(newFrames)
  const last = samples.length - 1
  const step = newFrames > 1 ? last / (newFrames - 1) : 0
  for (let i = 0; i < newFrames; i++) {
    const position = i === newFrames - 1 && newFrames > 1 ? last : i * step
    const low = Math.min(Math.floor(position), last)
    const high = Math.min(low + 1, last)
    out[i] = samples[low] + (samples[high] - samples[low]) * (position - low)
  }
  return out
}

/** The ops, then the round trip through the 16-bit WAV the platform stored. */
export function replayAudio(audio, ops) {
  let { channels, rate } = audio
  for (const op of ops) {
    if (op.id === 'audio_to_mono' && channels.length > 1) {
      const mono = new Float32Array(channels[0].length)
      for (let i = 0; i < mono.length; i++) {
        let sum = 0
        for (const channel of channels) sum = Math.fround(sum + channel[i])
        mono[i] = sum / channels.length
      }
      channels = [mono]
    } else if (op.id === 'audio_resample' && rate !== op.params.sampleRateHz) {
      const target = op.params.sampleRateHz
      const newFrames = Math.max(1, halfEven((channels[0].length * target) / rate))
      channels = channels.map((channel) => interpolate(channel, newFrames))
      rate = target
    }
  }
  const stored = channels.map((channel) =>
    channel.map((v) => Math.trunc(Math.fround(Math.min(Math.max(v, -1), 1) * 32767)) / 32767),
  )
  return { channels: stored, rate }
}

// -- Tables --------------------------------------------------------------------------------------------------------

const DECIMAL = /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/

/**
 * One row after the ops. A number given as text is read as a number for the columns an op was fitted on, so it
 * cannot reach the model unscaled.
 */
export function replayRecord(record, ops) {
  const out = { ...record }
  const fitted = new Set(ops.flatMap((op) => Object.keys(op.state ?? {})))
  for (const [key, value] of Object.entries(out)) {
    if (fitted.has(key) && typeof value === 'string' && DECIMAL.test(value.trim())) out[key] = Number(value.trim())
  }
  for (const op of ops) {
    for (const [key, value] of Object.entries(out)) {
      const fit = op.state?.[key]
      if (typeof value !== 'number' || !Number.isFinite(value) || !fit) continue
      const [first, second] = fit
      if (op.id === 'tabular_standardize') {
        if (second > 0) out[key] = (value - first) / second
      } else if (op.id === 'tabular_min_max') {
        if (second > first) out[key] = (value - first) / (second - first)
      }
    }
  }
  return out
}
