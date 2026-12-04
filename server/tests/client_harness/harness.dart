// Runs dataset_ops on one JSON case per line of stdin and prints one JSON answer per line.
// Driven by tests/test_export_dataset_ops_clients.py.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'dataset_ops.dart';

void main() async {
  await for (final line in stdin.transform(utf8.decoder).transform(const LineSplitter())) {
    if (line.trim().isEmpty) continue;
    final request = jsonDecode(line) as Map<String, dynamic>;
    final kind = request['kind'] as String;
    Object answer;
    if (kind == 'parse') {
      try {
        answer = {'ops': datasetOps(Map<String, dynamic>.from(request['manifest'] as Map)).length};
      } on UnsupportedError catch (error) {
        answer = {'error': error.message ?? '$error'};
      }
    } else {
      final ops = datasetOps({
        'datasetPreprocessing': {'recipe': 'dataset_ops_v1', 'ops': request['ops']},
      });
      if (kind == 'image') {
        final done = replayImage(
          RgbImage(request['width'] as int, request['height'] as int, base64Decode(request['data'] as String)),
          ops,
        );
        answer = {'width': done.width, 'height': done.height, 'data': base64Encode(done.data)};
      } else if (kind == 'record') {
        answer = {'record': replayRecord(Map<String, Object?>.from(request['record'] as Map), ops)};
      } else if (kind == 'audio') {
        final channels = [
          for (final c in request['channels'] as List)
            Float32List.fromList(base64Decode(c as String).buffer.asFloat32List()),
        ];
        final done = replayAudio(channels, request['rate'] as int, ops);
        answer = {
          'rate': done.rate,
          'channels': [for (final c in done.channels) base64Encode(c.buffer.asUint8List())],
        };
      } else {
        // Decoded without dropping a byte order mark, which is part of the text.
        final bytes = base64Decode(request['data'] as String);
        final marked = bytes.length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF;
        final text = (marked ? '﻿' : '') + utf8.decode(bytes);
        answer = {'data': base64Encode(utf8.encode(replayText(text, ops)))};
      }
    }
    stdout.writeln(jsonEncode(answer));
  }
}
