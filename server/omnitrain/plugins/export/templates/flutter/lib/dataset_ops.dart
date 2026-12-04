// The training snapshot's preprocessing (`datasetPreprocessing` in preprocessing.json, recipe "dataset_ops_v1").
//
// The model learned from its output, so every raw input goes through these steps before the model's own recipe.
// Each one repeats what the platform did in Python, to the byte for pixels. Only the Dart SDK is used.

import 'dart:math' as math;
import 'dart:typed_data';

const _supported = {
  'image_resize',
  'image_grayscale',
  'text_lowercase',
  'text_normalize_whitespace',
  'audio_resample',
  'audio_to_mono',
  'tabular_standardize',
  'tabular_min_max',
};

/// One step: its id, its parameters and, for a table op, what it was fitted to per column.
class DatasetOp {
  DatasetOp(this.id, this.params, [this.state = const {}]);
  final String id;
  final Map<String, dynamic> params;
  final Map<String, List<double>> state;
  int number(String key) => (params[key] as num).toInt();
}

/// The manifest's ops in order, or none. Refuses a recipe or an op this app does not implement: skipping a step
/// would give confident, wrong predictions.
List<DatasetOp> datasetOps(Map<String, dynamic> manifest) {
  final recipe = manifest['datasetPreprocessing'] as Map<String, dynamic>?;
  if (recipe == null) return const [];
  if (recipe['recipe'] != 'dataset_ops_v1') {
    throw UnsupportedError("Unknown dataset preprocessing recipe '${recipe['recipe']}'. Adapt this app.");
  }
  return [
    for (final entry in recipe['ops'] as List)
      if (_supported.contains(entry['id']))
        DatasetOp(entry['id'] as String, Map<String, dynamic>.from(entry['params'] as Map), {
          for (final column in ((entry['state'] as Map?) ?? const {}).entries)
            column.key as String: [for (final v in column.value as List) (v as num).toDouble()],
        })
      else
        throw UnsupportedError("This app does not implement the preprocessing op '${entry['id']}'"),
  ];
}

/// Rounds .5 to the nearest even integer, as Python's round() does (Dart's round() goes away from zero).
int _halfEven(double x) {
  final floor = x.floorToDouble();
  final diff = x - floor;
  if (diff < 0.5) return floor.toInt();
  if (diff > 0.5) return floor.toInt() + 1;
  return floor.toInt().isEven ? floor.toInt() : floor.toInt() + 1;
}

// -- Images ------------------------------------------------------------------------------------------------------
// Pillow's bicubic resize (ImagingResample), in its 8-bit fixed-point arithmetic.

/// Interleaved 8-bit RGB.
class RgbImage {
  RgbImage(this.width, this.height, this.data);
  final int width;
  final int height;
  final Uint8List data;
}

const _precision = 1 << 22;

double _bicubic(double x) {
  const a = -0.5;
  final v = x.abs();
  if (v < 1) return ((a + 2) * v - (a + 3)) * v * v + 1;
  if (v < 2) return (((v - 5) * v + 8) * v - 4) * a;
  return 0;
}

class _Window {
  _Window(this.start, this.weights);
  final int start;
  final List<int> weights;
}

List<_Window> _coefficients(int inSize, int outSize) {
  final scale = inSize / outSize;
  final filterScale = math.max(scale, 1.0);
  final support = 2 * filterScale;
  return List.generate(outSize, (i) {
    final center = (i + 0.5) * scale;
    final start = math.max((center - support + 0.5).truncate(), 0);
    final end = math.min((center + support + 0.5).truncate(), inSize);
    final raw = <double>[];
    var total = 0.0;
    for (var x = start; x < end; x++) {
      final w = _bicubic((x - center + 0.5) / filterScale);
      raw.add(w);
      total += w;
    }
    final weights = [
      for (final w in raw)
        () {
          final k = total == 0 ? w : w / total;
          return ((k < 0 ? -0.5 : 0.5) + k * _precision).truncate();
        }(),
    ];
    return _Window(start, weights);
  });
}

/// One pass along x ([horizontal]) or y.
RgbImage _pass(RgbImage image, int size, bool horizontal) {
  final width = horizontal ? size : image.width;
  final height = horizontal ? image.height : size;
  final table = _coefficients(horizontal ? image.width : image.height, size);
  final data = Uint8List(width * height * 3);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final window = table[horizontal ? x : y];
      for (var c = 0; c < 3; c++) {
        var sum = _precision ~/ 2;
        for (var k = 0; k < window.weights.length; k++) {
          final sx = horizontal ? window.start + k : x;
          final sy = horizontal ? y : window.start + k;
          sum += image.data[(sy * image.width + sx) * 3 + c] * window.weights[k];
        }
        data[(y * width + x) * 3 + c] = (sum >> 22).clamp(0, 255);
      }
    }
  }
  return RgbImage(width, height, data);
}

/// `PIL.Image.resize((width, height), BICUBIC)`: horizontally, then vertically, skipping a side that already fits.
RgbImage _resize(RgbImage image, int width, int height) {
  var out = image;
  if (out.width != width) out = _pass(out, width, true);
  if (out.height != height) out = _pass(out, height, false);
  return out;
}

/// PIL's `convert("L")`, kept as three equal channels (which is what the model reads).
RgbImage _grayscale(RgbImage image) {
  final data = Uint8List(image.data.length);
  for (var i = 0; i < data.length; i += 3) {
    final l = (image.data[i] * 19595 + image.data[i + 1] * 38470 + image.data[i + 2] * 7471 + 0x8000) >> 16;
    data[i] = data[i + 1] = data[i + 2] = l;
  }
  return RgbImage(image.width, image.height, data);
}

/// Resize to fit inside width x height keeping the aspect ratio, centred on black.
RgbImage _resizeToFit(RgbImage image, int width, int height) {
  final scale = math.min(width / image.width, height / image.height);
  final newWidth = math.max(1, _halfEven(image.width * scale));
  final newHeight = math.max(1, _halfEven(image.height * scale));
  final resized = _resize(image, newWidth, newHeight);
  final data = Uint8List(width * height * 3);
  final left = (width - newWidth) ~/ 2;
  final top = (height - newHeight) ~/ 2;
  for (var y = 0; y < newHeight; y++) {
    data.setRange(((y + top) * width + left) * 3, ((y + top) * width + left + newWidth) * 3, resized.data,
        y * newWidth * 3);
  }
  return RgbImage(width, height, data);
}

RgbImage replayImage(RgbImage image, List<DatasetOp> ops) {
  var out = image;
  for (final op in ops) {
    if (op.id == 'image_grayscale') {
      out = _grayscale(out);
    } else if (op.id == 'image_resize') {
      out = op.params['mode'] == 'fit'
          ? _resizeToFit(out, op.number('width'), op.number('height'))
          : _resize(out, op.number('width'), op.number('height'));
    }
  }
  return out;
}

// -- Text ----------------------------------------------------------------------------------------------------------

/// What Python's `\s` (and `str.isspace`) match.
const _whitespace = [
  [9, 13], [28, 32], [133, 133], [160, 160], [5760, 5760], [8192, 8202], [8232, 8233], [8239, 8239], [8287, 8287],
  [12288, 12288],
];

bool _isWhitespace(int unit) => _whitespace.any((r) => unit >= r[0] && unit <= r[1]);

bool _isCased(int rune) {
  final c = String.fromCharCode(rune);
  return c.toUpperCase() != c || c.toLowerCase() != c;
}

/// The characters Unicode's final-sigma rule looks past. Dart has no table of character categories, so this lists
/// the combining marks, modifier letters and mid-word punctuation that occur in practice.
bool _isCaseIgnorable(int rune) =>
    const {0x27, 0x2E, 0x3A, 0x5E, 0x60, 0xA8, 0xAD, 0xAF, 0xB4, 0xB7, 0xB8, 0x2018, 0x2019, 0x2024, 0x2027}
        .contains(rune) ||
    (rune >= 0x2B0 && rune <= 0x36F) ||
    (rune >= 0x483 && rune <= 0x489) ||
    (rune >= 0x1DC0 && rune <= 0x1DFF) ||
    (rune >= 0x200B && rune <= 0x200F) ||
    (rune >= 0x20D0 && rune <= 0x20F0) ||
    (rune >= 0xFE20 && rune <= 0xFE2F);

bool _casedNext(List<int> runes, int from, int step) {
  for (var i = from; i >= 0 && i < runes.length; i += step) {
    if (!_isCaseIgnorable(runes[i])) return _isCased(runes[i]);
  }
  return false;
}

/// Python's `str.lower()`: Dart's lower-casing of each character, plus the two full mappings done by hand.
String _lower(String text) {
  final runes = text.runes.toList();
  final out = StringBuffer();
  for (var i = 0; i < runes.length; i++) {
    if (runes[i] == 0x130) {
      out.write('i̇'); // capital I with a dot
    } else if (runes[i] == 0x3A3) {
      // Sigma: its final form at the end of a word.
      out.writeCharCode(_casedNext(runes, i - 1, -1) && !_casedNext(runes, i + 1, 1) ? 0x3C2 : 0x3C3);
    } else if (runes[i] == 0x1E9E) {
      out.writeCharCode(0xDF); // capital sharp s
    } else {
      out.write(String.fromCharCode(runes[i]).toLowerCase());
    }
  }
  return out.toString();
}

String _collapseWhitespace(String text) {
  final out = StringBuffer();
  var gap = false;
  for (final unit in text.codeUnits) {
    if (_isWhitespace(unit)) {
      gap = true;
    } else {
      if (gap && out.isNotEmpty) out.write(' ');
      gap = false;
      out.writeCharCode(unit);
    }
  }
  return out.toString();
}

String replayText(String text, List<DatasetOp> ops) {
  var out = text;
  for (final op in ops) {
    if (op.id == 'text_lowercase') {
      out = _lower(out);
    } else if (op.id == 'text_normalize_whitespace') {
      out = _collapseWhitespace(out);
    }
  }
  return out;
}

// -- Audio ---------------------------------------------------------------------------------------------------------

/// A recording: one list of samples per channel, and its sample rate.
class Waveform {
  Waveform(this.channels, this.rate);
  final List<Float32List> channels;
  final int rate;
}

/// Linear interpolation onto `numpy.linspace(0, frames - 1, newFrames)`.
Float32List _interpolate(Float32List samples, int newFrames) {
  final out = Float32List(newFrames);
  final last = samples.length - 1;
  final step = newFrames > 1 ? last / (newFrames - 1) : 0.0;
  for (var i = 0; i < newFrames; i++) {
    final position = i == newFrames - 1 && newFrames > 1 ? last.toDouble() : i * step;
    final low = math.min(position.floor(), last);
    final high = math.min(low + 1, last);
    out[i] = samples[low] + (samples[high] - samples[low]) * (position - low);
  }
  return out;
}

/// The ops, then the round trip through the 16-bit WAV the platform stored.
Waveform replayAudio(List<Float32List> input, int inputRate, List<DatasetOp> ops) {
  var channels = input;
  var rate = inputRate;
  final single = Float32List(1);
  double float32(double v) => (single..[0] = v)[0];
  for (final op in ops) {
    if (op.id == 'audio_to_mono' && channels.length > 1) {
      final mono = Float32List(channels[0].length);
      for (var i = 0; i < mono.length; i++) {
        var sum = 0.0;
        for (final channel in channels) {
          sum = float32(sum + channel[i]);
        }
        mono[i] = sum / channels.length;
      }
      channels = [mono];
    } else if (op.id == 'audio_resample' && rate != op.number('sampleRateHz')) {
      final target = op.number('sampleRateHz');
      final newFrames = math.max(1, _halfEven(channels[0].length * target / rate));
      channels = [for (final channel in channels) _interpolate(channel, newFrames)];
      rate = target;
    }
  }
  final stored = [
    for (final channel in channels)
      Float32List.fromList([for (final v in channel) float32(v.clamp(-1.0, 1.0) * 32767).truncate() / 32767]),
  ];
  return Waveform(stored, rate);
}

// -- Tables ------------------------------------------------------------------------------------------------------

final _decimal = RegExp(r'^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$');

/// One row after the ops. A number given as text is read as a number for the columns an op was fitted on, so it
/// cannot reach the model unscaled. Values are numbers, strings, bools or null.
Map<String, Object?> replayRecord(Map<String, Object?> record, List<DatasetOp> ops) {
  final out = Map<String, Object?>.of(record);
  final fitted = {for (final op in ops) ...op.state.keys};
  for (final entry in record.entries) {
    final value = entry.value;
    if (fitted.contains(entry.key) && value is String && _decimal.hasMatch(value.trim())) {
      out[entry.key] = double.parse(value.trim());
    }
  }
  for (final op in ops) {
    for (final key in out.keys.toList()) {
      final value = out[key];
      final fit = op.state[key];
      if (fit == null || value is! num || !value.isFinite) continue;
      final (first, second) = (fit[0], fit[1]);
      if (op.id == 'tabular_standardize') {
        if (second > 0) out[key] = (value - first) / second;
      } else if (op.id == 'tabular_min_max') {
        if (second > first) out[key] = (value - first) / (second - first);
      }
    }
  }
  return out;
}
