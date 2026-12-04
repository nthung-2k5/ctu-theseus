// The training snapshot's preprocessing (`datasetPreprocessing` in preprocessing.json, recipe "dataset_ops_v1").
//
// The model learned from its output, so every raw input goes through these steps before the model's own recipe.
// Each one repeats what the platform did in Python, to the byte for pixels and text. Only the .NET base library is
// used.

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace OmniTrainExport;

/// <summary>Interleaved 8-bit RGB.</summary>
public sealed record RgbImage(int Width, int Height, byte[] Data);

/// <summary>One step: its id, the parameters that step uses and, for a table op, what it was fitted to per column.</summary>
public sealed record DatasetOp(
    string Id, int Width = 0, int Height = 0, bool Fit = false, int SampleRate = 0,
    IReadOnlyDictionary<string, double[]>? State = null);

public static class DatasetOps
{
    private static readonly HashSet<string> Supported = new(StringComparer.Ordinal)
    {
        "image_resize", "image_grayscale", "text_lowercase", "text_normalize_whitespace", "audio_resample",
        "audio_to_mono", "tabular_standardize", "tabular_min_max",
    };

    /// <summary>
    /// The ops of `datasetPreprocessing` in order, or none. Refuses a recipe or an op this client does not implement:
    /// skipping a step would give confident, wrong predictions.
    /// </summary>
    public static List<DatasetOp> Parse(JsonElement? recipe)
    {
        var ops = new List<DatasetOp>();
        if (recipe is not { ValueKind: JsonValueKind.Object } block) return ops;
        var name = block.GetProperty("recipe").GetString();
        if (name != "dataset_ops_v1")
            throw new NotSupportedException($"Unknown dataset preprocessing recipe '{name}'. Adapt this client.");
        foreach (var entry in block.GetProperty("ops").EnumerateArray())
        {
            var id = entry.GetProperty("id").GetString() ?? "";
            if (!Supported.Contains(id))
                throw new NotSupportedException($"This client does not implement the preprocessing op '{id}'");
            var parameters = entry.GetProperty("params");
            int Number(string key) => parameters.TryGetProperty(key, out var v) ? v.GetInt32() : 0;
            var fit = parameters.TryGetProperty("mode", out var mode) && mode.GetString() == "fit";
            Dictionary<string, double[]>? state = null;
            if (entry.TryGetProperty("state", out var fitted) && fitted.ValueKind == JsonValueKind.Object)
            {
                state = new Dictionary<string, double[]>(StringComparer.Ordinal);
                foreach (var column in fitted.EnumerateObject())
                    state[column.Name] = column.Value.EnumerateArray().Select(v => v.GetDouble()).ToArray();
            }
            ops.Add(new DatasetOp(id, Number("width"), Number("height"), fit, Number("sampleRateHz"), state));
        }
        return ops;
    }

    // -- Images ----------------------------------------------------------------------------------------------------
    // Pillow's bicubic resize (ImagingResample), in its 8-bit fixed-point arithmetic.

    private const int Precision = 1 << 22;

    private static double Bicubic(double x)
    {
        const double a = -0.5;
        var v = Math.Abs(x);
        if (v < 1) return ((a + 2) * v - (a + 3)) * v * v + 1;
        if (v < 2) return (((v - 5) * v + 8) * v - 4) * a;
        return 0;
    }

    private static (int Start, int[] Weights)[] Coefficients(int inSize, int outSize)
    {
        var scale = (double)inSize / outSize;
        var filterScale = Math.Max(scale, 1);
        var support = 2 * filterScale;
        var table = new (int, int[])[outSize];
        for (var i = 0; i < outSize; i++)
        {
            var center = (i + 0.5) * scale;
            var start = Math.Max((int)(center - support + 0.5), 0);
            var end = Math.Min((int)(center + support + 0.5), inSize);
            var raw = new double[end - start];
            var total = 0.0;
            for (var x = start; x < end; x++)
            {
                raw[x - start] = Bicubic((x - center + 0.5) / filterScale);
                total += raw[x - start];
            }
            var weights = new int[raw.Length];
            for (var k = 0; k < raw.Length; k++)
            {
                var w = total == 0 ? raw[k] : raw[k] / total;
                weights[k] = (int)((w < 0 ? -0.5 : 0.5) + w * Precision);
            }
            table[i] = (start, weights);
        }
        return table;
    }

    /// <summary>One pass along x (`horizontal`) or y.</summary>
    private static RgbImage Pass(RgbImage image, int size, bool horizontal)
    {
        var width = horizontal ? size : image.Width;
        var height = horizontal ? image.Height : size;
        var table = Coefficients(horizontal ? image.Width : image.Height, size);
        var data = new byte[width * height * 3];
        for (var y = 0; y < height; y++)
        for (var x = 0; x < width; x++)
        {
            var (start, weights) = table[horizontal ? x : y];
            for (var c = 0; c < 3; c++)
            {
                var sum = Precision / 2;
                for (var k = 0; k < weights.Length; k++)
                {
                    var sx = horizontal ? start + k : x;
                    var sy = horizontal ? y : start + k;
                    sum += image.Data[(sy * image.Width + sx) * 3 + c] * weights[k];
                }
                data[(y * width + x) * 3 + c] = (byte)Math.Clamp(sum >> 22, 0, 255);
            }
        }
        return new RgbImage(width, height, data);
    }

    /// <summary>`PIL.Image.resize((width, height), BICUBIC)`: horizontally, then vertically, skipping a side that fits.</summary>
    private static RgbImage Resize(RgbImage image, int width, int height)
    {
        if (image.Width != width) image = Pass(image, width, true);
        if (image.Height != height) image = Pass(image, height, false);
        return image;
    }

    /// <summary>PIL's `convert("L")`, kept as three equal channels (which is what the model reads).</summary>
    private static RgbImage Grayscale(RgbImage image)
    {
        var data = new byte[image.Data.Length];
        for (var i = 0; i < data.Length; i += 3)
        {
            var l = (byte)((image.Data[i] * 19595 + image.Data[i + 1] * 38470 + image.Data[i + 2] * 7471 + 0x8000) >> 16);
            data[i] = data[i + 1] = data[i + 2] = l;
        }
        return image with { Data = data };
    }

    /// <summary>Resize to fit inside width x height keeping the aspect ratio, centred on black.</summary>
    private static RgbImage ResizeToFit(RgbImage image, int width, int height)
    {
        var scale = Math.Min((double)width / image.Width, (double)height / image.Height);
        var newWidth = Math.Max(1, (int)Math.Round(image.Width * scale, MidpointRounding.ToEven));
        var newHeight = Math.Max(1, (int)Math.Round(image.Height * scale, MidpointRounding.ToEven));
        var resized = Resize(image, newWidth, newHeight);
        var data = new byte[width * height * 3];
        int left = (width - newWidth) / 2, top = (height - newHeight) / 2;
        for (var y = 0; y < newHeight; y++)
            Array.Copy(resized.Data, y * newWidth * 3, data, ((y + top) * width + left) * 3, newWidth * 3);
        return new RgbImage(width, height, data);
    }

    public static RgbImage ReplayImage(RgbImage image, IEnumerable<DatasetOp> ops)
    {
        foreach (var op in ops)
        {
            if (op.Id == "image_grayscale") image = Grayscale(image);
            else if (op.Id == "image_resize")
                image = op.Fit ? ResizeToFit(image, op.Width, op.Height) : Resize(image, op.Width, op.Height);
        }
        return image;
    }

    // -- Text --------------------------------------------------------------------------------------------------------

    /// <summary>What Python's `\s` (and `str.isspace`) match. Every one is a single UTF-16 code unit.</summary>
    private static readonly (int Low, int High)[] Whitespace =
    {
        (9, 13), (28, 32), (133, 133), (160, 160), (5760, 5760), (8192, 8202), (8232, 8233), (8239, 8239),
        (8287, 8287), (12288, 12288),
    };

    private static bool IsWhitespace(char unit) => Whitespace.Any(r => unit >= r.Low && unit <= r.High);

    private static bool IsCased(Rune rune) =>
        Rune.GetUnicodeCategory(rune) is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter
            or UnicodeCategory.TitlecaseLetter;

    /// <summary>The characters Unicode's final-sigma rule looks past.</summary>
    private static bool IsCaseIgnorable(Rune rune) =>
        rune.Value is 0x27 or 0x2E or 0x3A or 0xB7 or 0x387 or 0x5F4 or 0x2018 or 0x2019 or 0x2024 or 0x2027
            or 0xFE13 or 0xFE52 or 0xFE55 or 0xFF07 or 0xFF0E or 0xFF1A
        || Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark
            or UnicodeCategory.Format or UnicodeCategory.ModifierLetter or UnicodeCategory.ModifierSymbol;

    private static bool CasedNext(Rune[] runes, int from, int step)
    {
        for (var i = from; i >= 0 && i < runes.Length; i += step)
            if (!IsCaseIgnorable(runes[i]))
                return IsCased(runes[i]);
        return false;
    }

    /// <summary>Python's `str.lower()`: .NET's invariant lower-casing, plus the two full mappings it leaves out.</summary>
    private static string Lower(string text)
    {
        var runes = text.EnumerateRunes().ToArray();
        var result = new StringBuilder(text.Length);
        for (var i = 0; i < runes.Length; i++)
        {
            if (runes[i].Value == 0x130) result.Append("i̇"); // capital I with a dot
            else if (runes[i].Value == 0x3A3) // sigma: its final form at the end of a word
                result.Append(CasedNext(runes, i - 1, -1) && !CasedNext(runes, i + 1, 1) ? 'ς' : 'σ');
            else result.Append(Rune.ToLowerInvariant(runes[i]).ToString());
        }
        return result.ToString();
    }

    private static string CollapseWhitespace(string text)
    {
        var result = new StringBuilder(text.Length);
        var gap = false;
        foreach (var unit in text)
        {
            if (IsWhitespace(unit)) gap = true;
            else
            {
                if (gap && result.Length > 0) result.Append(' ');
                gap = false;
                result.Append(unit);
            }
        }
        return result.ToString();
    }

    public static string ReplayText(string text, IEnumerable<DatasetOp> ops)
    {
        foreach (var op in ops)
        {
            if (op.Id == "text_lowercase") text = Lower(text);
            else if (op.Id == "text_normalize_whitespace") text = CollapseWhitespace(text);
        }
        return text;
    }

    // -- Audio -------------------------------------------------------------------------------------------------------

    /// <summary>Linear interpolation onto `numpy.linspace(0, frames - 1, newFrames)`.</summary>
    private static float[] Interpolate(float[] samples, int newFrames)
    {
        var result = new float[newFrames];
        var last = samples.Length - 1;
        var step = newFrames > 1 ? (double)last / (newFrames - 1) : 0;
        for (var i = 0; i < newFrames; i++)
        {
            var position = i == newFrames - 1 && newFrames > 1 ? last : i * step;
            var low = Math.Min((int)Math.Floor(position), last);
            var high = Math.Min(low + 1, last);
            result[i] = (float)(samples[low] + ((double)samples[high] - samples[low]) * (position - low));
        }
        return result;
    }

    /// <summary>The ops, then the round trip through the 16-bit WAV the platform stored.</summary>
    public static (float[][] Channels, int Rate) ReplayAudio(float[][] channels, int rate, IEnumerable<DatasetOp> ops)
    {
        foreach (var op in ops)
        {
            if (op.Id == "audio_to_mono" && channels.Length > 1)
            {
                var mono = new float[channels[0].Length];
                for (var i = 0; i < mono.Length; i++)
                {
                    var sum = 0f;
                    foreach (var channel in channels) sum += channel[i];
                    mono[i] = sum / channels.Length;
                }
                channels = new[] { mono };
            }
            else if (op.Id == "audio_resample" && rate != op.SampleRate)
            {
                var frames = (double)channels[0].Length * op.SampleRate / rate;
                var newFrames = Math.Max(1, (int)Math.Round(frames, MidpointRounding.ToEven));
                channels = channels.Select(c => Interpolate(c, newFrames)).ToArray();
                rate = op.SampleRate;
            }
        }
        var stored = channels
            .Select(c => c.Select(v => (short)(Math.Clamp(v, -1f, 1f) * 32767f) / 32767f).ToArray())
            .ToArray();
        return (stored, rate);
    }

    // -- Tables ------------------------------------------------------------------------------------------------------

    private static readonly System.Text.RegularExpressions.Regex DecimalPattern =
        new(@"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    /// <summary>A number of any .NET numeric type as a double; null for anything else (a bool is not a number).</summary>
    public static double? AsNumber(object? value) => value switch
    {
        double d => d,
        float f => f,
        int i => i,
        long l => l,
        decimal m => (double)m,
        short s => s,
        byte b => b,
        _ => null,
    };

    /// <summary>
    /// One row after the ops. A number given as text is read as a number for the columns an op was fitted on, so it
    /// cannot reach the model unscaled. Values are numbers, strings, bools or null.
    /// </summary>
    public static Dictionary<string, object?> ReplayRecord(IReadOnlyDictionary<string, object?> record, IEnumerable<DatasetOp> ops)
    {
        var steps = ops.ToList();
        var output = new Dictionary<string, object?>(record, StringComparer.Ordinal);
        var fitted = steps.Where(op => op.State is not null).SelectMany(op => op.State!.Keys).ToHashSet(StringComparer.Ordinal);
        foreach (var (key, value) in record)
        {
            if (fitted.Contains(key) && value is string text && DecimalPattern.IsMatch(text.Trim()))
                output[key] = double.Parse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture);
        }
        foreach (var op in steps)
        {
            if (op.State is null) continue;
            foreach (var key in output.Keys.ToList())
            {
                if (AsNumber(output[key]) is not { } value || !double.IsFinite(value) || !op.State.TryGetValue(key, out var fit)) continue;
                double first = fit[0], second = fit[1];
                if (op.Id == "tabular_standardize")
                {
                    if (second > 0) output[key] = (value - first) / second;
                }
                else if (op.Id == "tabular_min_max")
                {
                    if (second > first) output[key] = (value - first) / (second - first);
                }
            }
        }
        return output;
    }
}
