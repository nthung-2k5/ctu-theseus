// Runs DatasetOps on one JSON case per line of stdin and prints one JSON answer per line.
// Driven by tests/test_export_dataset_ops_clients.py.
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using OmniTrainExport;

Console.InputEncoding = new UTF8Encoding(false);
Console.OutputEncoding = new UTF8Encoding(false);

while (Console.ReadLine() is { } line)
{
    if (line.Trim().Length == 0) continue;
    using var request = JsonDocument.Parse(line);
    var root = request.RootElement;
    var kind = root.GetProperty("kind").GetString();
    object answer;
    if (kind == "parse")
    {
        try
        {
            answer = new { ops = DatasetOps.Parse(root.GetProperty("manifest").GetProperty("datasetPreprocessing")).Count };
        }
        catch (NotSupportedException error)
        {
            answer = new { error = error.Message };
        }
    }
    else
    {
        // The ops arrive as the manifest's list: wrap it back into the recipe block the client parses.
        using var block = JsonDocument.Parse(
            $"{{\"recipe\":\"dataset_ops_v1\",\"ops\":{root.GetProperty("ops").GetRawText()}}}");
        var ops = DatasetOps.Parse(block.RootElement);
        if (kind == "image")
        {
            var image = new RgbImage(root.GetProperty("width").GetInt32(), root.GetProperty("height").GetInt32(),
                root.GetProperty("data").GetBytesFromBase64());
            var done = DatasetOps.ReplayImage(image, ops);
            answer = new { width = done.Width, height = done.Height, data = Convert.ToBase64String(done.Data) };
        }
        else if (kind == "audio")
        {
            var channels = root.GetProperty("channels").EnumerateArray()
                .Select(c => MemoryMarshal.Cast<byte, float>(c.GetBytesFromBase64()).ToArray()).ToArray();
            var (done, rate) = DatasetOps.ReplayAudio(channels, root.GetProperty("rate").GetInt32(), ops);
            answer = new
            {
                rate,
                channels = done.Select(c => Convert.ToBase64String(MemoryMarshal.AsBytes<float>(c))).ToArray(),
            };
        }
        else if (kind == "record")
        {
            var record = new Dictionary<string, object?>();
            foreach (var field in root.GetProperty("record").EnumerateObject())
            {
                record[field.Name] = field.Value.ValueKind switch
                {
                    JsonValueKind.Number => field.Value.GetDouble(),
                    JsonValueKind.String => field.Value.GetString(),
                    JsonValueKind.True => true,
                    JsonValueKind.False => false,
                    _ => null,
                };
            }
            answer = new { record = DatasetOps.ReplayRecord(record, ops) };
        }
        else
        {
            var text = Encoding.UTF8.GetString(root.GetProperty("data").GetBytesFromBase64());
            answer = new { data = Convert.ToBase64String(Encoding.UTF8.GetBytes(DatasetOps.ReplayText(text, ops))) };
        }
    }
    Console.WriteLine(JsonSerializer.Serialize(answer));
}
