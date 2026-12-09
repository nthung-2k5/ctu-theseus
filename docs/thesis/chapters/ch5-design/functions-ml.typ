#import "../../template/lib.typ": *

=== Huấn luyện và quét siêu tham số <sec:fn-train>

*Mục đích:* Huấn luyện một mô hình trên một bản chụp, hoặc nhiều mô hình theo một không gian siêu tham số (`REQ-TRAIN-01..15`, `REQ-WORK-01..07`).

*Giao diện:*

#screenshot(
  "training-new",
  [Trang tạo lần huấn luyện gồm hai cột: tên, mô hình nền và bản chụp ở bên trái; cấu hình ở bên phải.],
  height: 7.5cm,
) <fig:screen-training-new>

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang tạo lần huấn luyện và quét siêu tham số],
  (
    [Nút chọn chế độ "Run" / "Sweep"],
    [Run],
    [Chuyển giữa một lần chạy và quét; tham số `from` điền sẵn biểu mẫu từ một lần chạy cũ ("New run from this setup").],
    [Ô tên lần chạy],
    [Gợi ý theo bản chụp],
    [1-255 ký tự.],
    [Ô chọn bản chụp ("Dataset snapshot")],
    [Bản chụp mới nhất sẵn sàng],
    [Chỉ liệt kê bản chụp ở trạng thái sẵn sàng.],
    [Bộ chọn mô hình nền ("Base model")],
    [Mô hình mặc định của backend mặc định],
    [Một hộp thoại liệt kê mô hình của mọi backend cùng lúc, chia thành ba nhóm "Base models", "My imported models", "Shared imported models" và có ô "Search base models". Mô hình được chọn quyết định backend nên tên backend không hiển thị; ví dụ với phân loại ảnh, chọn một mô hình YOLO đồng nghĩa với chọn backend YOLO.],
    [Nhóm tham số "Model details"],
    [Theo backend],
    [Các tham số của mô hình mà backend khai báo: dùng trọng số huấn luyện trước (ảnh, âm thanh, video), đóng băng phần thân (ảnh, âm thanh, văn bản, video; YOLO: số tầng đóng băng), "Dropout" (mạng dạng bảng và văn bản của PyTorch), số cây, độ sâu, tốc độ học và hệ số điều chuẩn (scikit-learn), hạng, alpha và dropout của LoRA cùng lượng tử hóa (mô hình ngôn ngữ). Cỡ ảnh được đưa lên phần cài đặt cơ bản với nhãn "Square size (px)".],
    [Nhóm "Training"],
    [Theo backend và tác vụ],
    [Epoch, kích thước lô, tốc độ học, bộ tối ưu, trọng số lớp, hạt giống ngẫu nhiên (cài đặt nhanh); tham số kiểu số không khai báo giá trị mặc định có nút bật/tắt cạnh ô nhập, khi tắt thì backend tự quyết định giá trị; mô tả ngắn hiển thị khi di chuột.],
    [Nhóm "Stopping"],
    [Số epoch chờ trước khi dừng sớm theo backend và loại dữ liệu: 5 (ảnh, văn bản, gán nhãn theo từ, video), 6 (âm thanh), 10 (dạng bảng bằng PyTorch, YOLO), 2 (mô hình ngôn ngữ)],
    [Dừng khi kết quả trên tập kiểm định không cải thiện sau từng ấy epoch liên tiếp; scikit-learn không có nhóm này vì chỉ fit một lần.],
    [Nút "Show advanced settings (n)"],
    [Đóng],
    [Các tham số nâng cao ẩn mặc định.],
    [Thanh khởi chạy ("Launch run")],
    [-],
    [Liệt kê các vấn đề ngăn khởi chạy; nút bị vô hiệu hóa khi còn vấn đề.],
    [Chế độ quét: ô chọn đưa tham số vào quét, ô nhập danh sách giá trị cách nhau dấu phẩy],
    [Không tham số nào],
    [Mỗi tham số được đưa vào có danh sách giá trị ứng viên.],
    [Chế độ quét: "Strategy", "Max trials"],
    [Chiến lược đầu tiên (lưới); số lần thử mặc định],
    [Bộ chọn được tạo từ `GET /api/sweep-strategies`, mỗi chiến lược kèm mô tả ngắn khi di chuột; số lần thử 1-50; "Launch sweep".],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng huấn luyện],
  (
    ([`training_runs`], "TSQ"),
    ([`sweeps`], "TSQ"),
    ([`dataset_versions`], "Q"),
    ([`custom_models`, `plugin_settings`], "Q"),
    ([`training_workers` (chọn nơi huấn luyện)], "SQ"),
    ([Kho đối tượng: `theseus-training/{runId}/config.yaml`, kết quả], "TQ"),
  ),
)

*Cách xử lý:* Danh sách backend và mô hình được tải từ `GET /api/projects/{id}/training-backends`; giao diện tạo biểu mẫu từ danh sách `ParamSpec` (tên, nhóm, kiểu, khoảng, mặc định, mô tả) mà backend khai báo, nên thêm backend hay tham số không cần sửa giao diện. Khi người dùng khởi chạy, `queue_training` lần lượt thực hiện: kiểm tra bản chụp đã sẵn sàng; chọn backend và kiểm tra backend còn được bật cho tác vụ; kiểm tra siêu tham số bằng mô hình Pydantic của backend (khóa lạ bị từ chối); phân giải mô hình nền (mô hình riêng qua danh mục mô hình, mô hình có sẵn qua nút bật/tắt); biên dịch cấu hình từ mô tả tác vụ, ngữ cảnh bản chụp (đọc `manifest.json`) và siêu tham số; tải cấu hình YAML lên S3; chèn dòng `queued`; ghi sự kiện `queued` và đánh thức kênh huấn luyện. Cấu hình được kiểm tra bằng mô hình Pydantic *trước* khi chèn dòng nên lỗi cấu hình được trả về dưới dạng phản hồi 400 chứ không trở thành sự cố của bộ điều phối.

Việc huấn luyện có hai phần. Phần làm việc với cơ sở dữ liệu (`jobs/train.py`) đăng ký cờ hủy, đọc lại cờ hủy trong cơ sở dữ liệu, bảo đảm tệp mô hình riêng có mặt, và sau cùng lưu đánh giá rồi ghi trạng thái cuối bằng `status_committed`: phương thức này chờ giao dịch được commit, thử lại tối đa 5 lần với độ trễ tăng dần, và nếu vẫn không ghi được thì để cơ chế phát hiện lần chạy treo xử lý chứ không đổi sang một kết quả khác. Kết quả do máy huấn luyện từ xa báo về cũng được xử lý theo cách này. Phần lõi (`jobs/run_core.execute`) xóa các tệp kết quả cũ trên S3 (để chỉ còn một bộ kết quả cho việc xuất và suy luận), gọi `backend.train(ctx)`, rồi `backend.evaluate`; nó chỉ dùng kho đối tượng và ba hàm gọi lại của `TrainContext` (báo chỉ số, heartbeat, kiểm tra hủy), nên một backend không phải import `omnitrain.events` hay `omnitrain.jobs.abort`, và cùng hàm đó chạy được trên máy huấn luyện từ xa.

*Năm backend, một hợp đồng:* PyTorch, scikit-learn, YOLO, video và mô hình ngôn ngữ đều đọc tệp Parquet của bản chụp, tải từng tệp mẫu về thư mục làm việc của lần chạy (YOLO phân loại xếp ảnh theo thư mục `tập/chỉ-số-lớp`; YOLO phát hiện ghi mỗi ảnh một tệp nhãn và một `data.yaml`; video lấy mẫu các đoạn khung hình bằng OpenCV; PyTorch giải mã ảnh hoặc âm thanh một lần rồi lưu đệm), huấn luyện ở đó, rồi tải thư mục kết quả lên cùng một tệp `names.json` ghi thứ tự lớp lấy từ mô hình đã huấn luyện. Sau mỗi epoch, backend ghi nhận giá trị hàm mất mát trên tập kiểm định. Với scikit-learn, hệ thống ghi nhận lần gọi fit duy nhất là epoch thứ nhất; với hai tác vụ không giám sát, scikit-learn dùng mọi dòng mà không đọc nhãn và ghi quán tính trên mỗi dòng, âm log hợp lý trung bình hoặc điểm bất thường trung bình làm giá trị mất mát. Với mọi tác vụ, bộ ghi sự kiện chọn epoch có giá trị hàm mất mát trên tập kiểm định thấp nhất.

*Nơi huấn luyện:* Câu lệnh nhận việc của máy chủ có thêm một điều kiện: bỏ qua lần chạy đang được giữ cho máy huấn luyện từ xa (đoạn mã ở @ch:implementation). Máy huấn luyện từ xa nhận việc qua `POST /api/worker/claim` bằng cùng câu lệnh có điều kiện, kèm việc ghi `worker_id`. Từ đó, hai cách huấn luyện chỉ khác nhau ở chỗ sự kiện được gửi qua HTTP trước khi tới bộ ghi (@fig:seq-remote).

Quét siêu tham số không có cơ chế thực thi riêng: `expand_sweep` tra chiến lược theo mã trong bảng đăng ký các lớp `SweepStrategy` và nhận lại danh sách lựa chọn (lưới: tích Descartes theo thứ tự ổn định; ngẫu nhiên: mỗi tham số lấy ngẫu nhiên, có thể lặp; ngẫu nhiên không lặp: lấy mẫu không hoàn lại từ lưới, nên khi ngân sách phủ cả lưới thì chạy hết theo thứ tự ngẫu nhiên; cân bằng: mỗi giá trị của mỗi tham số được dùng gần bằng nhau; từng tham số một: một cấu hình gốc rồi đổi lần lượt từng tham số), cắt ở số lần thử tối đa, rồi mỗi lựa chọn được đưa qua `queue_training` như một lần chạy thường. Kênh huấn luyện chạy lần lượt theo thứ tự tạo, nên chính kênh này tuần tự hóa các lần thử trên một GPU. Hệ thống không dùng bộ tối ưu siêu tham số riêng của một framework, vì bộ tối ưu đó sẽ tranh giành GPU, không gửi tiến độ qua cơ chế sự kiện và không dùng lại được cơ chế hủy và phục hồi.

*Hàm / sự kiện:*

```python
def expand_sweep(search_space, strategy, max_trials, rng=None):        # services/sweep.py
    cls = get_strategy(strategy)                         # KeyError nếu chưa cài
    return cls.trials(search_space, max_trials, rng or Random())[:max_trials]

async def claim_one(kind, worker_id, lease_seconds):                   # jobs/queue.py
    nxt = SELECT id FROM <bảng> WHERE status = <queued> AND available_at <= now()
          ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
    return UPDATE <bảng> SET status = <running>, attempt = attempt + 1,
                  claimed_by = :worker, lease_expires_at = now() + :lease
           WHERE id = (nxt) RETURNING id        # commit ngay, không giữ khóa hàng
```

*Các ràng buộc:* Tại mỗi thời điểm, máy chủ và mỗi máy huấn luyện từ xa chỉ chạy một lần huấn luyện; không thử lại tự động; việc hủy được kiểm tra sau mỗi lô dữ liệu (scikit-learn: trước và sau lần fit); số lần thử của quét tối đa 50; siêu tham số phải nằm trong khoảng của backend.

=== Theo dõi chỉ số trực tiếp và đánh giá <sec:fn-eval>

*Mục đích:* Hiển thị tiến độ huấn luyện theo thời gian thực, đánh giá mô hình và so sánh các lần chạy (`REQ-EVAL-01..08`).

*Giao diện:*

#screenshot(
  "run-metrics",
  [Trang của một lần chạy, thẻ "Metrics": trạng thái, thanh epoch và các biểu đồ chỉ số theo thời gian thực.],
  height: 7.5cm,
)
#screenshot("run-evaluation", [Thẻ đánh giá: chỉ số, ma trận nhầm lẫn và bảng từng lớp; nút bên dưới mở danh sách mẫu dự đoán sai.], height: 7.5cm)

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang lần chạy],
  (
    [Các thẻ "Metrics", "Evaluation", "Try", "Use & share", "Config"],
    [Metrics],
    [Mỗi thẻ là một đường dẫn con của lần chạy; "Try" và "Use & share" chỉ dùng được khi lần chạy đã thành công. Phần đầu trang hiện điểm đánh giá của tác vụ và nơi lần chạy huấn luyện (máy chủ hay tên máy huấn luyện từ xa).],
    [Huy hiệu trạng thái],
    [Theo `status`],
    [Màu theo trạng thái: queued, running, succeeded, failed, canceled.],
    [Thanh tiến độ epoch],
    [0%],
    [Epoch hiện tại trên tổng số epoch đã cấu hình; 100% khi thành công.],
    [Biểu đồ đường (tối đa 4 chỉ số)],
    [Ưu tiên `loss`, `accuracy`],
    [Mỗi tập một đường (train, validation, test); đường validation nét đứt.],
    [Hộp thông báo lỗi],
    [Ẩn],
    [Hiện thông điệp lỗi của lần chạy thất bại.],
    [Nút hủy lần chạy],
    [-],
    [Hiện khi lần chạy đang chờ hoặc đang chạy.],
    [Thẻ đánh giá: các ô chỉ số, ma trận nhầm lẫn, bảng từng lớp],
    [-],
    [Hiện "No evaluation report" nếu chưa có hoặc lỗi.],
    [Thẻ đánh giá của phân cụm và phát hiện bất thường],
    [-],
    [Các ô chỉ số; phân cụm có thêm bảng kích thước cụm; không có ma trận nhầm lẫn và lưới mẫu sai.],
    [Lưới "ErrorAnalysisGrid"],
    [Trang 1],
    [Các mẫu dự đoán sai (tối đa 500), sắp theo độ tin cậy giảm dần, có xem trước mẫu.],
    [Trang "Compare" (từ danh sách lần chạy)],
    [-],
    [Biểu đồ một chỉ số của các lần chạy được chọn trên cùng hệ trục, và bảng so sánh theo điểm đánh giá.],
    [Tab "Config"],
    [-],
    [Siêu tham số và cấu hình đã biên dịch; nút tạo lần chạy mới từ cấu hình này.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng theo dõi và đánh giá],
  (
    ([`run_events`], "TQ"),
    ([`training_metrics`], "TSQ"),
    ([`training_runs` (trạng thái, `best_epoch`, heartbeat)], "SQ"),
    ([`run_evaluations`], "TSQ"),
    ([Kho đối tượng: báo cáo và dự đoán của lần chạy], "TQ"),
  ),
)

*Cách xử lý:* Hook `useRunEvents` mở một `EventSource` tới `GET /api/runs/{id}/events` và gộp luồng sự kiện thành trạng thái và chuỗi điểm cho biểu đồ. Khi mất kết nối, trình duyệt tự gửi lại `Last-Event-ID` nên không mất sự kiện (thứ tự đăng ký - đọc tồn đọng - phát trực tiếp được giải thích ở @sec:arch-decomp). Tuy nhiên, nếu lần kết nối lại nhận một lỗi HTTP (chẳng hạn 401 vì token truy cập 15 phút đã hết hạn), `EventSource` đóng hẳn; khi đó hook làm mới phiên rồi mở luồng mới từ mã sự kiện cuối đã nhận, gửi trong tham số `lastEventId`, với độ trễ tăng dần tới 30 giây, và chỉ dừng khi việc làm mới phiên bị từ chối (`lib/sseReconnect.ts`). Ở phía máy chủ, `EventWriter` nhận sự kiện từ luồng huấn luyện qua một hàng đợi an toàn với luồng, gộp các sự kiện trong 50 ms vào một giao dịch (tối đa 200 sự kiện), và với mỗi sự kiện trong cùng giao dịch: chèn `run_events`, sao chép chỉ số sang `training_metrics` (bỏ NaN và vô cực, vốn không hợp lệ trong JSON và vô nghĩa trên biểu đồ), cập nhật `best_epoch` theo mất mát kiểm định thấp nhất, và áp dụng thay đổi trạng thái bằng `UPDATE ... WHERE status NOT IN (kết thúc)`. Sự kiện chỉ được đưa lên bus sau khi commit. Nếu một lô không ghi được, các sự kiện được thử lại từng cái; sự kiện chỉ số vẫn lỗi thì bị bỏ, còn bên đang chờ một trạng thái cuối được báo lỗi để gửi lại.

Sau khi huấn luyện xong, `_evaluate` ưu tiên tập kiểm thử để đánh giá mô hình, tiếp đến là tập kiểm định, cuối cùng mới dùng toàn bộ dữ liệu; chạy `backend.evaluate` để tạo báo cáo (độ chính xác, macro-F1, F1 và số mẫu từng lớp, ma trận nhầm lẫn bị bỏ khi số lớp quá lớn, MAE/RMSE/R² cho hồi quy; silhouette, Davies-Bouldin, Calinski-Harabasz và kích thước cụm cho phân cụm; tỉ lệ bị đánh dấu và, khi có nhãn, ROC AUC cho phát hiện bất thường, tính bằng numpy và được đối chiếu với `sklearn.metrics` trong kiểm thử) và các dự đoán Parquet; lưu vào S3 và `run_evaluations` (kèm hai chỉ số phi chuẩn hóa để sắp xếp). Toàn bộ bước này được bao bằng `try/except`: lỗi chỉ ghi `status = failed` vào `run_evaluations` chứ *không* khiến lần huấn luyện đã chạy tốt bị đánh dấu lỗi.

*Hàm / sự kiện:* Thứ tự của luồng SSE (`events/stream.py`):

```python
async def stream_run_events(bus, run_id, after_seq):
    sub = bus.subscribe(run_id)                    # 1. đăng ký TRƯỚC
    last = after_seq
    while page := SELECT ... WHERE seq > last ORDER BY seq LIMIT 500:   # 2. đọc tồn đọng
        for row in page: last = row.seq; yield row                       # 3. phát tồn đọng
    while True:                                     # 4. rồi phát trực tiếp
        item = await wait(sub.queue.get(), timeout=15s) or KEEPALIVE
        if item.seq > last: last = item.seq; yield item
```

*Các ràng buộc:* Nếu máy khách chậm hơn luồng phát quá 1.000 sự kiện, hệ thống ngắt kết nối. Khi kết nối lại, máy khách nhận bù các sự kiện còn lưu trong cơ sở dữ liệu. Hệ thống xóa sự kiện đã quá bảy ngày. Nếu bước đánh giá gặp lỗi, lần huấn luyện vẫn giữ trạng thái đã hoàn tất.

=== Suy luận <sec:fn-infer>

*Mục đích:* Dự đoán bằng mô hình đã huấn luyện từ giao diện hoặc từ chương trình (`REQ-INFER-01..08`).

*Giao diện:*

#screenshot(
  "playground",
  [Thẻ "Try" của lần chạy: đưa đầu vào và xem dự đoán kèm thanh độ tin cậy (hoặc hộp bao vẽ trên ảnh).],
  height: 7.5cm,
) <fig:screen-playground>

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của giao diện thử mô hình],
  (
    [Ô chọn lần chạy ("Choose a trained run")],
    [Lần chạy được chọn từ đường dẫn],
    [Chỉ liệt kê lần chạy đã thành công; "Nothing to test yet" nếu chưa có.],
    [Vùng thả tệp (ảnh, âm thanh)],
    [Trống],
    [Chỉ nhận đúng loại nội dung của tác vụ; tệp không đúng bị báo "File not accepted".],
    [Các ô văn bản (một hoặc nhiều trường)],
    [Rỗng],
    [Nhãn trường chỉ hiện khi tác vụ có nhiều trường (ví dụ ngữ cảnh và câu hỏi).],
    [Các ô nhập bản ghi (dạng bảng)],
    [Rỗng],
    [Giá trị chuỗi hoặc số.],
    [Nút chạy, nút "Clear"],
    [-],
    [Xóa đầu vào và kết quả.],
    [Kết quả: thanh độ tin cậy, thống kê],
    [-],
    [Phân loại hiện các lớp theo xác suất; hồi quy hiện một giá trị; văn bản hiện chuỗi sinh ra; phân cụm hiện cụm được gán và mức gần với từng cụm; phát hiện bất thường hiện kết luận, điểm và ngưỡng.],
    [Dự đoán hàng loạt (CSV)],
    [-],
    [Nhận CSV, tải về CSV đã chấm điểm; thông báo "Batch complete" kèm số dòng.],
    [Hộp lỗi "Inference failed"],
    [Ẩn],
    [Hiện thông điệp chung từ máy chủ; với mã 503, thông báo đề nghị thử lại sau.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng suy luận],
  (
    ([`training_runs`], "Q"),
    ([`projects` (lấy tác vụ)], "Q"),
    ([`api_keys` (các lời gọi `/api/v1`)], "SQ"),
    ([`dataset_versions` (công thức tiền xử lý của bản chụp)], "Q"),
    ([Kho đối tượng: thư mục mô hình của lần chạy (tải về thư mục tạm)], "Q"),
  ),
)

*Cách xử lý:* Cả API dùng phiên đăng nhập và API dùng khóa gọi cùng `services/inference.py`, để hai lối gọi không lệch nhau. Mỗi yêu cầu được xử lý như sau: kiểm tra lần chạy đã thành công (nếu chưa thì trả về mã 409); kiểm tra đầu vào theo `get_inference_input_spec(task)` (file: loại nội dung và dung lượng; text: các trường bắt buộc không rỗng; record: giá trị chuỗi hoặc số); chờ tối đa 1 giây để có một trong `inference_concurrency` lượt trống (nếu không có thì trả về mã 503 kèm `Retry-After: 5`, thay vì giữ kết nối chờ nạp một mô hình chưa có trong bộ nhớ đệm); chạy công việc dưới `asyncio.shield` với thời hạn 600 giây (quá hạn thì trả về mã 504; vì không thể ngắt một luồng đang chạy, lượt chỉ được giải phóng khi luồng thật sự kết thúc); với lỗi nội bộ, máy khách chỉ nhận thông báo chung. Mô hình được `ModelCache` nạp: một khóa riêng cho từng lần chạy (nhiều yêu cầu cùng lúc chờ chung một lần nạp), một semaphore giới hạn hai lần nạp đồng thời, LRU tối đa 2 mô hình; mô hình bị loại thì được đóng và thư mục tải về của nó được dọn. Endpoint `warm` nạp sẵn mô hình. Trước khi dự đoán, công thức tiền xử lý của bản chụp được đọc theo lần chạy và áp dụng lên đầu vào (`plugins/preprocessing/replay.py`): tệp được giải mã, biến đổi và mã hóa lại như khi tạo bản chụp, văn bản được biến đổi theo từng trường, còn bản ghi dạng bảng được biến đổi theo từng dòng (số gửi dưới dạng chuỗi ở cột có giá trị đã học được đọc thành số để không bị bỏ sót). Với dự đoán hàng loạt, mô hình nhận các dòng đã biến đổi, còn tệp kết quả giữ nguyên các dòng đã tải lên.

Hai phương thức dự đoán của `LoadedModel` phục vụ hai mục đích khác nhau nên được cố ý tách riêng: `to_output` tạo phản hồi suy luận (một kiểu hợp có trường phân biệt theo loại đầu ra: phân loại, hồi quy, văn bản, token, hộp bao, phân cụm, bất thường), còn `golden_prediction` là một từ điển dạng số (`{lớp: độ tin cậy}`, `{cột: giá trị}`, mức gần của từng cụm hay `{anomalyScore: điểm}`) chỉ dùng cho `expected.json`, tệp mà mọi devkit và ứng dụng dùng để tự kiểm tra. Nếu thay đổi cấu trúc dữ liệu của kết quả dự đoán chuẩn, các gói đã xuất sẽ không còn thực hiện được bước đối chiếu này.

*Các ràng buộc:* Tối đa 25 MB mỗi đầu vào; tối đa 10.000 dòng mỗi tệp hàng loạt; 2 lượt đồng thời; 60 yêu cầu/phút mỗi khóa API; không lưu gì về lần dự đoán.

=== Xuất mô hình <sec:fn-export>

*Mục đích:* Đưa mô hình ra ngoài dưới dạng tệp, mã nguồn hoặc ứng dụng, hoặc chia sẻ mô hình dưới dạng ứng dụng qua một đường dẫn công khai (`REQ-EXP-01..11`).

*Giao diện:*

#screenshot(
  "export",
  [Thẻ "Use & share" của lần chạy: phía trên là ứng dụng đang được chia sẻ (đường dẫn, mã QR, hướng dẫn cài đặt), tiếp theo là các gói ứng dụng để tự triển khai; phần dành cho lập trình viên nằm ở cuối trang.],
  height: 9.5cm,
) <fig:screen-export>

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang xuất],
  (
    [Khung "Share as an app"],
    [Theo `GET /api/runs/{id}/app`],
    [Khi chưa chia sẻ: nút chia sẻ (kèm hộp xác nhận, cảnh báo rằng bất kỳ ai có đường dẫn cũng tải được mô hình), hoặc lý do lần chạy không chia sẻ được. Khi đã chia sẻ: trạng thái Preparing, Live hoặc Failed; đường dẫn kèm nút sao chép, mã QR, các bước cài đặt trên Android, iPhone và máy tính; hai nút "New link" và "Stop sharing", mỗi nút đều có hộp xác nhận.],
    [Hai nhóm định dạng: "Download an app to host yourself" và "For developers"],
    [Theo `GET /api/export-formats?runId=`],
    [Chỉ định dạng phù hợp tác vụ, backend và đang bật; định dạng thuộc nhóm `App` hiển thị ở nhóm thứ nhất, các định dạng còn lại ở nhóm thứ hai; lưu ý của định dạng hiện bên cạnh.],
    [Huy hiệu trạng thái từng định dạng],
    [Not built],
    [Not built, Building (kèm trạng thái chi tiết như converting hoặc assembling), Ready, Failed.],
    [Nút tạo bản xuất],
    [-],
    [Thông báo "Export started"; nút bị vô hiệu hóa khi bản xuất đang được tạo.],
    [Nút tải],
    [-],
    [Chỉ hiện khi Ready; tải về qua chuyển hướng 302 tới URL có chữ ký tạm thời.],
    [Hộp mã mẫu gọi API (có nút sao chép)],
    [-],
    [Đoạn mã soạn sẵn gọi `/api/v1/predict`, tùy theo tác vụ.],
    [Trạng thái rỗng "Nothing to export yet"],
    [-],
    [Khi chưa có lần chạy thành công.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng xuất mô hình],
  (
    ([`exports`], "TSQ"),
    ([`published_apps`], "TXSQ"),
    ([`training_runs`, `projects`], "Q"),
    ([`plugin_settings`], "Q"),
    ([`dataset_versions`, `dataset_items` (công thức tiền xử lý và mẫu gốc của mẫu chuẩn)], "SQ"),
    ([Kho đối tượng: mô hình đã chuyển đổi, mẫu chuẩn, gói zip], "TQ"),
  ),
)

*Cách xử lý:* Xem @fig:seq-export. Yêu cầu xuất kiểm tra lần chạy đã thành công, định dạng tồn tại, hỗ trợ tác vụ, đang bật và backend của lần chạy tạo được loại tệp mô hình mà định dạng cần, rồi chèn một dòng `pending` và trả về mã 202. Kênh xuất (hai luồng) nhận việc, và `run_export` xử lý toàn bộ vòng đời của dòng đó:

+ Nếu tệp mô hình đã chuyển đổi chưa có trên S3 (một bản xuất định dạng khác của cùng lần chạy có thể đã tạo nó) thì `_convert` (tuần tự hóa bằng một khóa, vì nạp mô hình đặt nó lên GPU): tải thư mục mô hình, nạp qua `backend.load`, gọi `backend.convert`, tải tệp lên, và cho mô hình dự đoán *một dòng thật của tập kiểm thử* để lưu `expected.json` (đầu vào và dự đoán). Khi bản chụp có tiền xử lý, đầu vào là mẫu gốc trước tiền xử lý, được đưa qua cùng cơ chế áp dụng lại như khi phục vụ, và mẫu chuẩn được đánh dấu bằng tên công thức; một tệp mô hình đã chuyển đổi mà mẫu chuẩn chưa mang dấu này được chuyển đổi lại.
+ Chuyển trạng thái có điều kiện từ `converting` sang `assembling`; nếu không cập nhật được dòng nào thì dừng (thủ tục phục hồi đã xử lý dòng này).
+ `build_bundle` kiểm tra dung lượng đĩa, tải tệp mô hình về đĩa, lấy đúng các tham số tiền xử lý đã dùng khi huấn luyện qua `backend.preprocessing_manifest`, thêm công thức của bản chụp vào khóa `datasetPreprocessing`, gọi `assemble` của lớp định dạng, ghi dần tệp zip tái lập được xuống đĩa, tính SHA-256, tải lên theo từng phần, rồi chuyển trạng thái có điều kiện từ `assembling` sang `ready`; nếu không cập nhật được dòng nào và bản xuất đã bị xóa hoặc lỗi hẳn thì xóa tệp vừa tải lên.

*Chia sẻ dưới dạng ứng dụng* không phải một định dạng xuất mà dùng lại bản xuất `pwa_app`. `PUT /api/runs/{id}/app` kiểm tra lần chạy có đủ điều kiện chia sẻ hay không (máy chủ đã cấu hình origin cho ứng dụng, định dạng PWA hỗ trợ tác vụ và backend của lần chạy và đang được bật), tìm bản xuất PWA đã sẵn sàng hoặc đang được tạo của lần chạy, nếu không có thì đưa một bản xuất mới vào hàng đợi, rồi thêm vào bảng `published_apps` một dòng mang token ngẫu nhiên. Gọi lại khi lần chạy đang được chia sẻ thì không tạo thêm gì; nếu bản xuất trước đó bị lỗi thì bản xuất được đưa vào hàng đợi lần nữa nhưng đường dẫn giữ nguyên. Trạng thái của ứng dụng được suy ra từ trạng thái của bản xuất (đang tạo, sẵn sàng, lỗi). `POST .../app/new-link` cấp token mới, `DELETE .../app` xóa dòng chia sẻ; cả hai đều xóa ngay thư mục đã giải nén của token cũ.

Ở lần truy cập đầu tiên, `GET /apps/{token}/...` tìm token, tải gói zip của bản xuất từ kho đối tượng và giải nén vào thư mục riêng của token (giải nén vào một thư mục tạm rồi đổi tên một lần, và từ chối mọi tệp có đường dẫn trỏ ra ngoài thư mục); từ đó các tệp được đọc trực tiếp từ đĩa. Thư mục này chỉ là bản sao tạm của gói trên kho đối tượng: một tác vụ dọn dẹp định kỳ xóa các thư mục ứng với token không còn được chia sẻ (kể cả khi lần chạy hoặc dự án đã bị xóa), và nếu một thư mục bị mất thì lần truy cập kế tiếp chỉ cần giải nén lại.

Để bổ sung định dạng xuất, lập trình viên tạo một lớp con của `ExportFormat`, khai báo `id`, `label`, `group`, `artifact`, cài đặt `assemble` rồi khởi động lại dịch vụ. Devkit dùng chung lớp cơ sở `DevkitFormat`: đặt mô hình, đặt mẫu chuẩn, thêm các tệp mẫu mã (`client_files`) và, nếu có mẫu chuẩn, tập lệnh `verify`; lớp `AppFormat` tương tự cho PWA và Flutter. Mã nguồn mẫu nằm trong `omnitrain/plugins/export/templates/` dưới dạng dữ liệu gói.

*Hàm / sự kiện:*

```python
def write_zip(members, target):                       # core/zipstream.py (rút gọn)
    with zipfile.ZipFile(target, "w") as archive:
        for m in members:                             # sinh lần lượt: lấy một tệp, nén, rồi xóa
            info = zipfile.ZipInfo(m.path, date_time=(2020, 1, 1, 0, 0, 0))   # cố định dấu thời gian
            info.compress_type = ZIP_DEFLATED if m.compress else ZIP_STORED  # mô hình lưu không nén
            with open_source(m.data) as (stream, size):  # byte, tệp trên đĩa hoặc mục của zip khác
                info.file_size = size                 # để zipfile tự chọn ZIP64 khi cần
                with archive.open(info, "w") as out:
                    shutil.copyfileobj(stream, out, 1 << 20)   # cùng đầu vào cho cùng byte
```

*Các ràng buộc:* Danh sách lớp phải lấy từ `names.json` do chính backend ghi cạnh mô hình, tuyệt đối không lấy từ `label_classes`; devkit và ứng dụng chỉ nhận ONNX; devkit chỉ chứa mã nguồn, không có tệp dự án; máy khách cài đặt tiền xử lý của ảnh, âm thanh, văn bản, dạng bảng, gán nhãn theo từ và hậu xử lý của phát hiện đối tượng, còn kiểu nào máy khách không cài đặt (video ngoài devkit Python, bộ tách từ Hugging Face ngoài devkit Python) thì báo lỗi rõ ràng; thử lại 3 lần cách nhau 30 giây.

=== Mô hình riêng <sec:fn-byom>

*Mục đích:* Huấn luyện trên mô hình do người dùng hoặc quản trị viên đưa vào, một cách an toàn (`REQ-BYOM-01..09`).

*Giao diện:*

#screenshot("imported-models", [Trang "Imported models" và biểu mẫu thêm mô hình.], height: 7.5cm)

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của trang mô hình nhập],
  (
    [Ô "Name"],
    [Rỗng (gợi ý "e.g. Legal-BERT")],
    [Bắt buộc; tối đa 120 ký tự.],
    [Ô "Description"],
    [Rỗng ("Optional")],
    [Tối đa 2.000 ký tự.],
    [Ô chọn "Kind of model"],
    [Loại đầu tiên khả dụng],
    [Danh sách từ `GET /api/models/kinds`; loại chưa dùng được kèm lý do (ví dụ thiếu thư viện).],
    [Nút chọn nguồn "Hugging Face Hub" / "Upload files"],
    [Hugging Face Hub],
    [Hub: ô "Model id" (gợi ý `org/model-name`); tải lên: vùng thả một tệp `.zip` chứa thư mục mô hình.],
    [Khối xem trước (sau khi nhập mã kho Hub hoặc chọn tệp zip)],
    [-],
    [Commit sẽ được cố định, dung lượng, có `.safetensors` không, loại mô hình gợi ý từ `config.json`; báo sớm nếu kho riêng tư mà chưa kết nối Hugging Face.],
    [Bảng mô hình: trạng thái, lỗi, số lần chạy đã dùng, nút bật/tắt, thử lại, xóa],
    [-],
    [Mô hình đã được một lần chạy sử dụng thì khi xóa sẽ chuyển sang lưu trữ.],
    [Thông báo "Model imported, upload failed"],
    [-],
    [Nếu tạo được bản ghi nhưng tải lên lỗi, có thể thử tải lại.],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng mô hình riêng],
  (
    ([`custom_models`], "TSXQ"),
    ([`training_runs` (đếm lần chạy dùng mô hình)], "Q"),
    ([Kho đối tượng: `custom/{modelId}/...`], "TXQ"),
    ([Thư mục tạm: `custom_models/{id}/{revision hoặc sha256}`], "TXQ"),
  ),
)

*Cách xử lý:* Với nguồn tải lên, giao diện yêu cầu URL có chữ ký tạm thời (`POST /api/models/{id}/upload-url`, kiểm tra loại tệp và giới hạn dung lượng), tải tệp trực tiếp lên kho bằng một lệnh PUT, rồi gọi `finalize` để máy chủ kiểm tra tệp đã có và đưa mô hình vào hàng đợi kiểm tra. Kênh kiểm tra (một luồng) cố định mô hình Hub ở một commit (hoặc tính mã băm của bản tải lên), đặt tệp xuống đĩa qua `ensure_local`, chạy các kiểm tra tệp chung (từ chối phần mở rộng nguy hiểm, liên kết tượng trưng, đường dẫn thoát thư mục, kích thước sau giải nén; đúng một tệp `.pth` trong zip được đọc ở chế độ chỉ-trọng-số và đổi thành `model.safetensors`) rồi `validate_custom_model` của backend (backend PyTorch tạo chính mạng sẽ dùng khi huấn luyện rồi chạy thử mạng với một đầu vào kiểm tra để xác nhận mạng xử lý được đầu vào đó; backend mô hình ngôn ngữ tạo mạng trên thiết bị `meta` và đọc bộ tách từ mà không đọc trọng số). Mô hình không đạt yêu cầu bị đánh dấu lỗi ngay, kèm thông báo cụ thể; chỉ lỗi bất ngờ mới được thử lại.

Đường dẫn cục bộ của tệp là *xác định* (mã mô hình kèm commit hoặc băm), và nó được ghi vào cấu hình đã biên dịch; vì vậy `ensure_run_custom_model` có thể tạo lại tệp trước khi huấn luyện, nạp để suy luận hay chuyển đổi để xuất, kể cả sau khi khởi động lại làm mất thư mục tạm. Mô hình Hub được tải lại ở đúng commit đã cố định (cần mạng tới Hub), với token của *chủ mô hình* nếu kho riêng tư; mọi lời gọi tới Hub đều qua một hàm chuyển "không có token" thành giá trị `False` tường minh, để thư viện không tự dùng token có sẵn trên máy chủ.

Quyền xem và dùng một mô hình chỉ do một nơi quyết định (`model_catalog`): mô hình phải thuộc backend đang xét, ở trạng thái sẵn sàng, đang bật, chưa lưu trữ, có loại còn được backend hỗ trợ cho tác vụ và dùng được, và dùng chung hoặc của chính người dùng. Khi người dùng yêu cầu truy cập mô hình riêng của tài khoản khác, API trả về cùng loại phản hồi như khi mô hình không tồn tại. Mọi `custom:{uuid}` trong yêu cầu đều được `resolve` lại; không bao giờ tin id từ yêu cầu.

*Các ràng buộc:* Trọng số chỉ ở dạng `.safetensors` (một `.pth` tải lên được chuyển đổi an toàn); không chứa mã; không liên kết tượng trưng; không `trust_remote_code`; kho Hub riêng tư chỉ dùng được với token của chính chủ mô hình và không bao giờ dùng cho mô hình dùng chung; tối đa 5 GiB; thuộc tính xác định mô hình bất biến sau khi tạo.

=== Quản trị hệ thống <sec:fn-admin>

*Mục đích:* Quản lý người dùng, plugin, tác vụ, mô hình dùng chung và hàng đợi (`REQ-ADMIN-01..08`).

*Giao diện:*

#screenshot("admin-plugins", [Khu vực quản trị, trang "Plugins & availability".], height: 7.5cm)

*Các thành phần trong giao diện:*

#ui-table(
  [Thành phần của khu vực quản trị],
  (
    [Trang "Overview"],
    [-],
    [Thẻ số liệu: Users, Projects, Training runs, Exports, Imported models, Backends.],
    [Trang "Users": ô "Search name or email", lọc "All roles"],
    [Rỗng; tất cả vai trò],
    [Bảng người dùng kèm số dự án, lần chạy, khóa API.],
    [Trang "Users": hành động của từng hàng],
    [-],
    [Đổi vai trò, "Disable" (hỏi xác nhận), bật lại, thu hồi phiên ("Signed out"); các nút bị vô hiệu hóa ở dòng của chính quản trị viên đang đăng nhập.],
    [Trang "Plugins & availability": tab "Trainer backends", "Base models", "Export formats", "Dataset exports", "Preprocessing", "Augmentation", "Tasks"],
    [Tất cả bật],
    [Nút bật/tắt cho mọi tác vụ hoặc riêng từng tác vụ.],
    [Trang "Jobs": tab "Training runs", "Exports"],
    [-],
    [Lọc "Any status" và "Owner email"; hủy lần chạy ("Cancel training run"), đưa bản xuất trở lại hàng đợi ("Requeued").],
    [Trang "Models"],
    [-],
    [Quản lý mô hình dùng chung.],
    [Trang "Workers"],
    [-],
    [Đăng ký máy (token hiện một lần kèm lệnh chạy mẫu); bảng máy với tình trạng trực tuyến, tên máy, GPU, phiên bản, backend và lần chạy đang đảm nhận; nút bật/tắt; thu hồi (hỏi xác nhận).],
  ),
)

*Dữ liệu được sử dụng:*

#data-used(
  [Dữ liệu của chức năng quản trị],
  (
    ([`users`], "SQ"),
    ([`refresh_tokens`, `api_keys`], "SQ"),
    ([`plugin_settings`], "TSQ"),
    ([`training_runs`, `exports`], "SQ"),
    ([`custom_models`], "TSXQ"),
  ),
)

*Cách xử lý:* Dependency `require_admin` đọc vai trò từ cơ sở dữ liệu ở *mỗi* yêu cầu (không từ JWT), nên nâng quyền, hạ quyền hay vô hiệu hóa có hiệu lực ngay; nó cũng từ chối tài khoản đã bị vô hiệu hóa. API ngăn quản trị viên hạ quyền hoặc vô hiệu hóa chính tài khoản của mình. API cũng ngăn hai thao tác này đối với quản trị viên cuối cùng còn hoạt động. Khi một tài khoản bị vô hiệu hóa, hệ thống thu hồi token làm mới và khóa API của tài khoản đó. Thiết lập bật/tắt plugin được lưu trong `plugin_settings` và nạp vào một bản sao trong bộ nhớ lúc khởi động và được làm mới sau mỗi lần quản trị viên thay đổi (cách này đúng vì dịch vụ chỉ có một tiến trình); `is_enabled(kind, id, task)` ưu tiên dòng riêng của tác vụ hơn dòng chung và coi không có dòng là bật.

*Hàm / sự kiện:* Quy tắc quan trọng nhất là *thiết lập bật/tắt chỉ là bộ lọc*: được áp dụng khi liệt kê và khi kiểm tra công việc *mới* (tạo dự án, tạo lần chạy, tạo bản xuất mô hình hoặc bộ dữ liệu, tạo bản chụp), tuyệt đối không áp dụng ở những chỗ thực thi công việc đã có (`find_export_format`, `get_backend`), nên tắt một thành phần chỉ chặn việc sử dụng mới chứ không làm hỏng dự án, lần chạy hay bản xuất đã tồn tại.

*Các ràng buộc:* Vai trò quản trị được đọc từ cơ sở dữ liệu ở mỗi yêu cầu; không có giao diện tạo quản trị viên đầu tiên (dùng `OMNITRAIN_ADMIN_EMAILS`); quản trị viên không tự hạ quyền hay vô hiệu hóa chính mình.
