// The training snapshot's preprocessing (`datasetPreprocessing` in preprocessing.json, recipe "dataset_ops_v1").
//
// The model learned from its output, so every raw input goes through these steps before the model's own recipe.
// Each one repeats what the platform did in Python, to the byte for pixels and text. Only the JDK is used.

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;

public final class DatasetOps {
    private DatasetOps() {}

    private static final Set<String> SUPPORTED = Set.of(
            "image_resize", "image_grayscale", "text_lowercase", "text_normalize_whitespace", "audio_resample",
            "audio_to_mono");

    /** Interleaved 8-bit RGB. */
    public record RgbImage(int width, int height, byte[] data) {}

    /** One step: its id and the parameters that step uses. */
    public record Op(String id, int width, int height, boolean fit, int sampleRate) {}

    /** A recording: one array per channel, and its sample rate. */
    public record Waveform(float[][] channels, int rate) {}

    /** Refuses a recipe this client does not know: skipping a step would give confident, wrong predictions. */
    public static void checkRecipe(String recipe) {
        if (!"dataset_ops_v1".equals(recipe)) {
            throw new UnsupportedOperationException(
                    "Unknown dataset preprocessing recipe '" + recipe + "'. Adapt this client.");
        }
    }

    /** An op, refusing one this client does not implement. */
    public static Op op(String id, int width, int height, boolean fit, int sampleRate) {
        if (!SUPPORTED.contains(id)) {
            throw new UnsupportedOperationException("This client does not implement the preprocessing op '" + id + "'");
        }
        return new Op(id, width, height, fit, sampleRate);
    }

    // -- Images ----------------------------------------------------------------------------------------------------
    // Pillow's bicubic resize (ImagingResample), in its 8-bit fixed-point arithmetic.

    private static final int PRECISION = 1 << 22;

    private static double bicubic(double x) {
        double a = -0.5;
        double v = Math.abs(x);
        if (v < 1) return ((a + 2) * v - (a + 3)) * v * v + 1;
        if (v < 2) return (((v - 5) * v + 8) * v - 4) * a;
        return 0;
    }

    /** For each output position: where its input window starts, and the fixed-point weights across it. */
    private record Window(int start, int[] weights) {}

    private static Window[] coefficients(int inSize, int outSize) {
        double scale = (double) inSize / outSize;
        double filterScale = Math.max(scale, 1);
        double support = 2 * filterScale;
        Window[] table = new Window[outSize];
        for (int i = 0; i < outSize; i++) {
            double center = (i + 0.5) * scale;
            int start = Math.max((int) (center - support + 0.5), 0);
            int end = Math.min((int) (center + support + 0.5), inSize);
            double[] raw = new double[end - start];
            double total = 0;
            for (int x = start; x < end; x++) {
                raw[x - start] = bicubic((x - center + 0.5) / filterScale);
                total += raw[x - start];
            }
            int[] weights = new int[raw.length];
            for (int k = 0; k < raw.length; k++) {
                double w = total == 0 ? raw[k] : raw[k] / total;
                weights[k] = (int) ((w < 0 ? -0.5 : 0.5) + w * PRECISION);
            }
            table[i] = new Window(start, weights);
        }
        return table;
    }

    /** One pass along x ({@code horizontal}) or y. */
    private static RgbImage pass(RgbImage image, int size, boolean horizontal) {
        int width = horizontal ? size : image.width();
        int height = horizontal ? image.height() : size;
        Window[] table = coefficients(horizontal ? image.width() : image.height(), size);
        byte[] data = new byte[width * height * 3];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                Window window = table[horizontal ? x : y];
                for (int c = 0; c < 3; c++) {
                    int sum = PRECISION / 2;
                    for (int k = 0; k < window.weights().length; k++) {
                        int sx = horizontal ? window.start() + k : x;
                        int sy = horizontal ? y : window.start() + k;
                        sum += (image.data()[(sy * image.width() + sx) * 3 + c] & 0xFF) * window.weights()[k];
                    }
                    data[(y * width + x) * 3 + c] = (byte) Math.max(0, Math.min(255, sum >> 22));
                }
            }
        }
        return new RgbImage(width, height, data);
    }

    /** {@code PIL.Image.resize((width, height), BICUBIC)}: horizontally, then vertically, skipping a side that fits. */
    private static RgbImage resize(RgbImage image, int width, int height) {
        if (image.width() != width) image = pass(image, width, true);
        if (image.height() != height) image = pass(image, height, false);
        return image;
    }

    /** PIL's {@code convert("L")}, kept as three equal channels (which is what the model reads). */
    private static RgbImage grayscale(RgbImage image) {
        byte[] data = new byte[image.data().length];
        for (int i = 0; i < data.length; i += 3) {
            int l = ((image.data()[i] & 0xFF) * 19595 + (image.data()[i + 1] & 0xFF) * 38470
                    + (image.data()[i + 2] & 0xFF) * 7471 + 0x8000) >> 16;
            data[i] = data[i + 1] = data[i + 2] = (byte) l;
        }
        return new RgbImage(image.width(), image.height(), data);
    }

    /** Resize to fit inside width x height keeping the aspect ratio, centred on black. */
    private static RgbImage resizeToFit(RgbImage image, int width, int height) {
        double scale = Math.min((double) width / image.width(), (double) height / image.height());
        // Math.rint rounds .5 to the nearest even integer, as Python's round() does.
        int newWidth = Math.max(1, (int) Math.rint(image.width() * scale));
        int newHeight = Math.max(1, (int) Math.rint(image.height() * scale));
        RgbImage resized = resize(image, newWidth, newHeight);
        byte[] data = new byte[width * height * 3];
        int left = (width - newWidth) / 2;
        int top = (height - newHeight) / 2;
        for (int y = 0; y < newHeight; y++) {
            System.arraycopy(resized.data(), y * newWidth * 3, data, ((y + top) * width + left) * 3, newWidth * 3);
        }
        return new RgbImage(width, height, data);
    }

    public static RgbImage replayImage(RgbImage image, List<Op> ops) {
        for (Op op : ops) {
            if (op.id().equals("image_grayscale")) {
                image = grayscale(image);
            } else if (op.id().equals("image_resize")) {
                image = op.fit() ? resizeToFit(image, op.width(), op.height()) : resize(image, op.width(), op.height());
            }
        }
        return image;
    }

    // -- Text --------------------------------------------------------------------------------------------------------

    /** What Python's {@code \s} (and {@code str.isspace}) match. Every one is a single UTF-16 code unit. */
    private static final int[][] WHITESPACE = {
        {9, 13}, {28, 32}, {133, 133}, {160, 160}, {5760, 5760}, {8192, 8202}, {8232, 8233}, {8239, 8239},
        {8287, 8287}, {12288, 12288},
    };

    private static boolean isWhitespace(char unit) {
        for (int[] range : WHITESPACE) {
            if (unit >= range[0] && unit <= range[1]) return true;
        }
        return false;
    }

    private static String collapseWhitespace(String text) {
        StringBuilder out = new StringBuilder(text.length());
        boolean gap = false;
        for (int i = 0; i < text.length(); i++) {
            char unit = text.charAt(i);
            if (isWhitespace(unit)) {
                gap = true;
            } else {
                if (gap && !out.isEmpty()) out.append(' ');
                gap = false;
                out.append(unit);
            }
        }
        return out.toString();
    }

    public static String replayText(String text, List<Op> ops) {
        for (Op op : ops) {
            // Locale.ROOT lower-casing applies the same full mappings as Python's str.lower().
            if (op.id().equals("text_lowercase")) text = text.toLowerCase(Locale.ROOT);
            else if (op.id().equals("text_normalize_whitespace")) text = collapseWhitespace(text);
        }
        return text;
    }

    // -- Audio -------------------------------------------------------------------------------------------------------

    /** Linear interpolation onto {@code numpy.linspace(0, frames - 1, newFrames)}. */
    private static float[] interpolate(float[] samples, int newFrames) {
        float[] out = new float[newFrames];
        int last = samples.length - 1;
        double step = newFrames > 1 ? (double) last / (newFrames - 1) : 0;
        for (int i = 0; i < newFrames; i++) {
            double position = i == newFrames - 1 && newFrames > 1 ? last : i * step;
            int low = Math.min((int) Math.floor(position), last);
            int high = Math.min(low + 1, last);
            out[i] = (float) (samples[low] + ((double) samples[high] - samples[low]) * (position - low));
        }
        return out;
    }

    /** The ops, then the round trip through the 16-bit WAV the platform stored. */
    public static Waveform replayAudio(float[][] channels, int rate, List<Op> ops) {
        for (Op op : ops) {
            if (op.id().equals("audio_to_mono") && channels.length > 1) {
                float[] mono = new float[channels[0].length];
                for (int i = 0; i < mono.length; i++) {
                    float sum = 0;
                    for (float[] channel : channels) sum += channel[i];
                    mono[i] = sum / channels.length;
                }
                channels = new float[][] {mono};
            } else if (op.id().equals("audio_resample") && rate != op.sampleRate()) {
                int newFrames = Math.max(1, (int) Math.rint((double) channels[0].length * op.sampleRate() / rate));
                List<float[]> resampled = new ArrayList<>();
                for (float[] channel : channels) resampled.add(interpolate(channel, newFrames));
                channels = resampled.toArray(new float[0][]);
                rate = op.sampleRate();
            }
        }
        float[][] stored = new float[channels.length][];
        for (int c = 0; c < channels.length; c++) {
            stored[c] = new float[channels[c].length];
            for (int i = 0; i < stored[c].length; i++) {
                float clipped = Math.max(-1f, Math.min(1f, channels[c][i]));
                stored[c][i] = (short) (clipped * 32767f) / 32767f;
            }
        }
        return new Waveform(stored, rate);
    }
}
