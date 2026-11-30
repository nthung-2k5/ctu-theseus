// Runs DatasetOps on one tab-separated case per line of stdin and prints one answer per line (the JDK has no JSON).
// Driven by tests/test_export_dataset_ops_clients.py.
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;

public final class Harness {
    private static List<DatasetOps.Op> ops(String spec) {
        List<DatasetOps.Op> out = new ArrayList<>();
        for (String entry : spec.split(";")) {
            String[] p = entry.split(",");
            out.add(DatasetOps.op(p[0], Integer.parseInt(p[1]), Integer.parseInt(p[2]), Boolean.parseBoolean(p[3]),
                    Integer.parseInt(p[4])));
        }
        return out;
    }

    public static void main(String[] args) throws IOException {
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        PrintStream out = new PrintStream(System.out, true, StandardCharsets.UTF_8);
        Base64.Decoder decoder = Base64.getDecoder();
        Base64.Encoder encoder = Base64.getEncoder();
        String line;
        while ((line = in.readLine()) != null) {
            if (line.isBlank()) continue;
            String[] f = line.split("\t", -1);
            if (f[0].equals("image")) {
                DatasetOps.RgbImage done = DatasetOps.replayImage(
                        new DatasetOps.RgbImage(Integer.parseInt(f[2]), Integer.parseInt(f[3]), decoder.decode(f[4])),
                        ops(f[1]));
                out.println("image\t" + done.width() + "\t" + done.height() + "\t" + encoder.encodeToString(done.data()));
            } else if (f[0].equals("audio")) {
                float[][] channels = new float[f.length - 3][];
                for (int c = 0; c < channels.length; c++) {
                    ByteBuffer bytes = ByteBuffer.wrap(decoder.decode(f[3 + c])).order(ByteOrder.LITTLE_ENDIAN);
                    channels[c] = new float[bytes.remaining() / 4];
                    for (int i = 0; i < channels[c].length; i++) channels[c][i] = bytes.getFloat();
                }
                DatasetOps.Waveform done = DatasetOps.replayAudio(channels, Integer.parseInt(f[2]), ops(f[1]));
                StringBuilder answer = new StringBuilder("audio\t" + done.rate());
                for (float[] channel : done.channels()) {
                    ByteBuffer bytes = ByteBuffer.allocate(channel.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                    for (float v : channel) bytes.putFloat(v);
                    answer.append('\t').append(encoder.encodeToString(bytes.array()));
                }
                out.println(answer);
            } else {
                String text = new String(decoder.decode(f[2]), StandardCharsets.UTF_8);
                String done = DatasetOps.replayText(text, ops(f[1]));
                out.println("text\t" + encoder.encodeToString(done.getBytes(StandardCharsets.UTF_8)));
            }
        }
    }
}
