#import "../../template/lib.typ": *
#import "../../meta.typ": meta
#import "results-data.typ": by-file, failures, suite-seconds, total
#let e4b = json("../../experiments/results/e4b_plugin_registration.json")

// Test files grouped by the part of the system they exercise. Every file of the suite must appear exactly once:
// the assertion below fails the build when a new test file is not assigned to a group.
#let groups = (
  ([Xác thực, tài khoản, cấu hình nền], ("test_auth.py", "test_routes_auth_limits.py", "test_bootstrap_admin.py", "test_foundation.py", "test_lifespan.py", "test_cleanup.py", "test_routes_health.py")),
  ([Dự án, lớp, bảng đăng ký tác vụ], ("test_routes_projects.py", "test_routes_classes.py", "test_task_registry.py", "test_schema_artifacts.py")),
  ([Dữ liệu và gán nhãn (kể cả hộp bao và nhãn theo từ)], ("test_routes_datasets.py", "test_routes_dataset_ops.py", "test_boxes.py", "test_routes_boxes.py", "test_image_size.py", "test_token_tags.py")),
  ([Bản chụp, tiền xử lý, tăng cường], ("test_snapshot.py", "test_snapshot_preprocessing.py", "test_preprocessing_replay.py", "test_snapshot_augmentation.py", "test_preprocessing.py", "test_augmentation.py", "test_routes_preprocessing.py", "test_routes_augmentation.py")),
  ([Xuất bộ dữ liệu], ("test_dataset_export_formats.py", "test_jobs_dataset_export.py", "test_routes_dataset_export.py")),
  ([Backend PyTorch (ảnh, âm thanh, văn bản, dạng bảng, gán nhãn theo từ)], ("test_pytorch_backend.py", "test_pytorch_tagging.py", "test_pytorch_custom.py", "test_pytorch_custom_text.py", "test_pytorch_custom_token.py", "test_pytorch_smoke.py")),
  ([Backend scikit-learn], ("test_sklearn_backend.py", "test_sklearn_unsupervised.py")),
  ([Backend mô hình ngôn ngữ (LoRA)], ("test_llm_backend.py",)),
  ([Backend YOLO], ("test_yolo_artifacts.py", "test_yolo_compile.py", "test_yolo_data.py", "test_yolo_detection.py", "test_yolo_evaluate.py", "test_yolo_manifest.py", "test_yolo_model.py", "test_yolo_train.py", "test_yolo_weights.py", "test_yolo_smoke.py")),
  ([Video (tải lên, thao tác, backend)], ("test_video.py", "test_video_ops.py", "test_video_backend.py", "test_video_hf.py", "test_video_smoke.py")),
  ([Huấn luyện, sự kiện, hàng đợi, quét], ("test_backends.py", "test_routes_training.py", "test_routes_sse.py", "test_events.py", "test_jobs_train.py", "test_jobs_queue.py", "test_jobs_lifecycle.py", "test_sweep.py", "test_sweep_strategies.py", "test_evaluate.py", "test_evaluation_score.py")),
  ([Máy huấn luyện từ xa], ("test_jobs_remote.py", "test_routes_worker.py", "test_routes_admin_workers.py", "test_worker_loop.py", "test_worker_custom.py", "test_worker_settings.py")),
  ([Suy luận và phục vụ mô hình], ("test_inference.py", "test_predict.py", "test_routes_serving.py", "test_model_cache.py")),
  ([Xuất mô hình và máy khách sinh sẵn], ("test_export.py", "test_export_bundle.py", "test_export_image_resize.py", "test_jobs_export.py", "test_export_clients.py", "test_export_audio_clients.py", "test_export_text_clients.py", "test_export_tag_clients.py", "test_export_dataset_ops.py", "test_export_dataset_ops_clients.py", "test_export_unsupervised.py", "test_zipstream.py")),
  ([Mô hình riêng và kết nối Hugging Face], ("test_custom_models.py", "test_custom_model_files.py", "test_model_sources.py", "test_huggingface_integration.py")),
  ([Phân tầng mã nguồn], ("test_layering.py",)),
  ([Quản trị và thiết lập bật/tắt plugin], ("test_routes_admin.py", "test_routes_admin_jobs.py", "test_plugin_settings.py")),
)
#let grouped = groups.map(g => g.at(1)).flatten()
#assert(grouped.len() == by-file.len(), message: "verification.typ: a test file is missing from, or duplicated in, the groups")
#for f in grouped { assert(f in by-file, message: "verification.typ: unknown test file " + f) }
#let sum(files, key) = files.map(f => by-file.at(f).at(key)).sum()

== Kết quả kiểm thử tự động <sec:verification>

=== Cách tiếp cận

Phần kiểm thử tự động gồm bốn lớp, chạy trên môi trường ở @sec:test-env:

+ *Kiểm thử tự động phía máy chủ* (pytest): kiểm thử đơn vị cho các dịch vụ và plugin, và kiểm thử tích hợp gọi API thật trên một cơ sở dữ liệu PostgreSQL thật, với kho lưu trữ đối tượng được thay thế bằng thành phần giả lập trong bộ nhớ (in-memory fake). Các framework huấn luyện được thay bằng đối tượng giả lập (mock) ở những vị trí chỉ cần kiểm tra khâu điều phối; phần biên dịch cấu hình, đọc tệp kết quả và chuyển đổi mô hình dùng thư viện thật.
+ *Kiểm thử tự động phía giao diện* (`bun test`) cho các hàm thuần, gồm phân tích tệp tải lên, hình học hộp bao, định dạng điểm đánh giá, gom nhóm lần chạy; quy trình CI chạy bước này cùng với bộ kiểm thử phía máy chủ.
+ *Kiểm tra tĩnh:* kiểm tra kiểu TypeScript, biên dịch bản phát hành (production build), Biome, Ruff, và kiểm tra các tệp lược đồ được sinh ra có khớp với mã hay không.
+ *Đầu cuối tự động và máy khách sinh sẵn:* Playwright trên hệ thống đang chạy, và lượt kiểm thử riêng biên dịch, chạy các máy khách xuất (@sec:test-e2e).

Kiểm thử trên giao diện của hệ thống đang chạy được trình bày riêng ở @sec:test-functional.

=== Kết quả kiểm thử phía máy chủ

Bộ kiểm thử gồm #total.files tệp với #(total.passed + total.failed + total.skipped) trường hợp, chạy liên tục một lần trong #num(suite-seconds, digits: 0) giây: *#total.passed đạt, #total.failed không đạt, #total.skipped bỏ qua*. @tab:results-by-group chia kết quả theo phần của hệ thống. Bốn tệp kiểm thử được viết cùng các chức năng thêm sau lượt chạy này (`test_onnx_version.py`, `test_published_apps.py`, `test_sklearn_text_columns.py`, `test_table_columns.py`) được chạy riêng ngày 09/12/2026 trên cùng máy và cơ sở dữ liệu kiểm thử: 39 trường hợp, đều đạt.

#tbl(
  [Kết quả kiểm thử phía máy chủ theo nhóm],
  (1fr, 1.4cm, 1.5cm, 2cm, 1.7cm),
  ([Nhóm], [Số tệp], [Đạt], [Không đạt], [Bỏ qua]),
  (
    ..groups
      .map(g => (
        g.at(0),
        align(center, str(g.at(1).len())),
        align(center, str(sum(g.at(1), "passed"))),
        align(center, str(sum(g.at(1), "failed"))),
        align(center, str(sum(g.at(1), "skipped"))),
      ))
      .flatten(),
    strong[Tổng],
    align(center, strong(str(total.files))),
    align(center, strong(str(total.passed))),
    align(center, strong(str(total.failed))),
    align(center, strong(str(total.skipped))),
  ),
) <tab:results-by-group>

Trong số đó, `test_layering.py` kiểm tra quy tắc phân tầng import (@tab:layers), trong đó plugin không được truy cập cơ sở dữ liệu hay tầng HTTP, trên toàn bộ mã máy chủ: #e4b.layering.violations vi phạm trên #e4b.layering.importSites câu lệnh import giữa các tầng (#e4b.layering.strictLayers tầng giới hạn chặt, #e4b.layering.looseLayers tầng chỉ cấm import ngược).

*Trường hợp thất bại:* Lượt chạy được báo cáo không ghi nhận trường hợp kiểm thử nào thất bại. Tuy nhiên, cần lưu ý một hạn chế liên quan đến độ ổn định của bộ kiểm thử: kịch bản kiểm tra phản hồi 503 kèm header `Retry-After` khi toàn bộ khe xử lý suy luận đang bận (trong `test_inference.py`) cấp cho yêu cầu thứ nhất khoảng đệm 0,1 giây để chiếm khe xử lý trước khi phát yêu cầu thứ hai. Khi máy chủ chịu tải từ tiến trình khác chạy đồng thời, khoảng đệm này có thể không đủ và làm ca kiểm thử thất bại, dù ca này đạt khi máy không chịu tải nào khác. Khi tải cao, thứ tự xử lý hai yêu cầu có thể thay đổi, khiến kết quả kiểm thử thiếu ổn định.

*Các trường hợp bỏ qua:* #total.skipped trường hợp bị bỏ qua, gồm một kiểm thử nạp thử bộ dữ liệu đã xuất bằng thư viện `datasets` của Hugging Face (máy kiểm thử không cài thư viện này) và 32 trường hợp smoke test (29 trong `test_pytorch_smoke.py`, 1 trong `test_video_smoke.py`, 2 trong `test_yolo_smoke.py`) huấn luyện thật một mô hình cỡ nhỏ qua toàn bộ quy trình của backend (riêng video và YOLO còn tải trọng số tiền huấn luyện từ Internet). Nhóm kiểm thử này chỉ được kích hoạt khi thiết lập tường minh các biến môi trường `PYTORCH_SMOKE`, `VIDEO_SMOKE` hoặc `YOLO_SMOKE`, nên được bỏ qua trong lượt chạy tiêu chuẩn này. Các kiểm thử chạy mã tiền xử lý của máy khách bằng công cụ của từng ngôn ngữ (bun, dotnet, javac, dart) cũng tự bỏ qua khi máy thiếu công cụ; trên máy kiểm thử chúng đều được chạy.

=== Kết quả phía giao diện và kiểm tra tĩnh

#tbl(
  [Kết quả kiểm thử giao diện và các kiểm tra tĩnh],
  (5cm, 1fr),
  ([Kiểm tra], [Kết quả]),
  (
    [`bun test` (giao diện)], [187 đạt, 0 không đạt, 608 phép kiểm chứng (assertion), 26 tệp],
    [`tsc --noEmit`], [Không lỗi kiểu],
    [`bun run build`], [Biên dịch thành công (11,54 giây)],
    [`export_schema.py --check`], [`openapi.json` và `task_registry.json` khớp với mã],
    [`biome check .`], [255 tệp; 4 lỗi, 33 cảnh báo. Ba lỗi là định dạng của tệp cấu hình (`.vscode/launch.json`, `aspire.config.json`, `tsconfig.apphost.json`); một lỗi `noSvgWithoutTitle` ở biểu tượng `huggingface.svg`],
    [`ruff check`], [Không có lỗi],
    [`ruff format --check`], [394 tệp đã được định dạng; không có tệp nào cần định dạng lại],
  ),
) <tab:static-checks>

Các phát hiện của Biome đều thuộc loại trình bày và không ảnh hưởng đến hành vi; chúng được liệt kê vì phản ánh đúng trạng thái của kho mã ở commit được đánh giá.

=== Kiểm thử đầu cuối tự động và máy khách sinh sẵn <sec:test-e2e>

*Đầu cuối trên trình duyệt.* Ba kịch bản Playwright (`web/e2e/`) thao tác trên giao diện như người dùng, với dịch vụ, PostgreSQL và RustFS thật; mô hình được huấn luyện thật bằng scikit-learn trên CPU. E2E-01 và E2E-02 được chạy ngày #meta.repo-checked trên cùng mã sản phẩm với commit được đánh giá, ở hai môi trường: hệ thống chạy trực tiếp (dịch vụ, cơ sở dữ liệu, kho đối tượng và bản build giao diện) và bản triển khai Docker Compose trên Docker Desktop. E2E-03 được chạy ngày 09/12/2026 trên hệ thống chạy trực tiếp, trong đó ứng dụng được phục vụ ở một cổng riêng trên `localhost`, nên khác origin với giao diện.

#tbl(
  [Kết quả kiểm thử đầu cuối tự động],
  (1.8cm, 1fr, 2.7cm, 1.5cm),
  ([Mã], [Các bước được kiểm tra], [Môi trường], [Kết quả]),
  (
    [E2E-01],
    [Phân loại dạng bảng: đăng ký; tạo dự án và hai lớp; nhập CSV 60 dòng; chia tập tự động; tạo bản chụp; huấn luyện bằng scikit-learn; dự đoán một dòng ở thẻ "Try"; tải Python devkit; xuất bản chụp (CSV/JSON Lines và bản gốc), tải về và kiểm tra nội dung],
    [Trực tiếp; Docker Compose],
    [Đạt],
    [E2E-02],
    [Phân cụm: nhập CSV 90 dòng không nhãn (không có thẻ lớp); chia tập; tạo bản chụp; huấn luyện k-means; xem cụm ở thẻ "Try"; xem silhouette và kích thước cụm ở thẻ đánh giá],
    [Trực tiếp; Docker Compose],
    [Đạt],
    [E2E-03],
    [Chia sẻ dưới dạng ứng dụng: huấn luyện như E2E-01; chia sẻ ở thẻ "Use & share" và xác nhận; chờ trạng thái Live; kiểm tra đường dẫn khác origin với giao diện; mở đường dẫn trong một thẻ mới và chạy chức năng tự kiểm tra của ứng dụng (kết quả OK); ngừng chia sẻ; đường dẫn cũ trả về mã 404],
    [Trực tiếp],
    [Đạt],
  ),
) <tab:test-e2e>

Trên bản triển khai Docker Compose (tên miền `*.localhost`, chứng chỉ tự ký của Caddy), các dịch vụ đều báo sẵn sàng ngay ở lần khởi động đầu và tập lệnh smoke test đạt. Cấu hình Caddy cho tên miền ứng dụng được thử riêng trên image `web` với một thư mục ứng dụng mẫu: Caddy phục vụ trực tiếp các tệp của ứng dụng đã giải nén, ẩn thư mục đang giải nén dở (trả về mã 404), chuyển tiếp cho dịch vụ những yêu cầu chưa có thư mục, còn tên miền của giao diện không bao giờ trả về ứng dụng. Phép thử khôi phục sao lưu toàn hệ thống, xóa một tệp trong kho đối tượng và một dự án trong cơ sở dữ liệu rồi chạy tập lệnh khôi phục: cả hai được khôi phục và smoke test vẫn đạt.

*Máy khách sinh sẵn.* Một lượt kiểm thử riêng (dấu `clients` của pytest, `test_client_bundles.py`) tạo gói xuất từ các mô hình nhỏ tạo ngay trong kiểm thử, rồi biên dịch và chạy từng máy khách bằng công cụ của ngôn ngữ đó; kết quả mong đợi do tiền xử lý của nền tảng cùng ONNX Runtime hoặc scikit-learn tính. Lượt này không nằm trong lượt pytest mặc định ở trên. Máy khách Python được chạy trong lượt mặc định.

#tbl(
  [Kết quả biên dịch và chạy máy khách sinh sẵn],
  (2.4cm, 1fr, 3.8cm, 1.8cm),
  ([Máy khách], [Gói được thử], [Cách kiểm tra], [Kết quả]),
  (
    [TypeScript], [Phân loại ảnh, phát hiện đối tượng, năm mô hình dạng bảng của scikit-learn (phân loại, hồi quy, k-means, isolation forest, bảng có cột chữ), một mô hình văn bản TF-IDF], [Chạy `verify` bằng Bun], [8 / 8 đạt],
    [C\#], [Như TypeScript], [Biên dịch và chạy bằng `dotnet`], [8 / 8 đạt],
    [Java], [Như TypeScript], [`javac` rồi chạy], [8 / 8 đạt],
    [Flutter], [Phân loại ảnh, phát hiện đối tượng], [`flutter analyze`], [2 / 2 đạt],
    [PWA], [Như TypeScript], [Tạo gói, rồi tự kiểm tra trong Chromium (Playwright)], [8 / 8 đạt],
  ),
) <tab:test-clients>

Ngoài lượt này, ứng dụng Flutter được biên dịch và chạy trên Windows với ba gói xuất từ mô hình huấn luyện trên nền tảng: bảng (Bank Marketing, scikit-learn), văn bản (IMDb, `text_bag`) và ảnh (một bộ ảnh tôm hai lớp, ResNet-18). Một kiểm thử tích hợp của Flutter (`flutter test integration_test -d windows`) mở ứng dụng, chờ mô hình nạp xong rồi nhấn nút tự kiểm tra. Gói bảng và gói văn bản đạt. Gói ảnh cho đúng lớp nhưng xác suất lệch 0,04: bản chụp của nó thay đổi kích thước ảnh rồi lưu lại thành JPEG, và chỉ máy khách Python lặp lại bước nén lại này (@sec:p3). Ứng dụng chưa được chạy trên Android và iOS.

Kho mã cấu hình quy trình CI chạy hai nhóm kiểm thử này, build ba image Docker, và hằng tuần khởi chạy bản Compose để smoke test. Các kết quả nêu ở đây là kết quả chạy trên máy kiểm thử, không phải trên máy chủ CI.

=== Mức độ đáp ứng yêu cầu

@tab:coverage-by-requirement đối chiếu các nhóm yêu cầu chức năng ở @ch:requirements với nhóm kiểm thử tự động kiểm chứng các yêu cầu đó. Bảng truy vết đầy đủ từ yêu cầu tới mã nguồn và kiểm thử nằm ở @sec:traceability.

#tbl(
  [Nhóm yêu cầu và kiểm thử tự động tương ứng],
  (4.6cm, 1fr, 2.4cm),
  ([Nhóm yêu cầu], [Kiểm chứng bởi], [Tình trạng]),
  (
    [Xác thực và khóa API], [`test_auth`, `test_routes_auth_limits`, `test_bootstrap_admin`, `test_routes_serving`], [Đạt],
    [Dự án và lớp], [`test_routes_projects`, `test_routes_classes`], [Đạt],
    [Dữ liệu, gán nhãn, hộp bao], [`test_routes_datasets`, `test_routes_dataset_ops`, `test_boxes`, `test_routes_boxes`], [Đạt],
    [Bản chụp, tiền xử lý, tăng cường], [`test_snapshot*`, `test_preprocessing*`, `test_augmentation`, `test_routes_*`], [Đạt],
    [Huấn luyện và theo dõi], [`test_routes_training`, `test_events`, `test_jobs_*`, `test_routes_sse`], [Đạt],
    [Máy huấn luyện từ xa], [`test_jobs_remote`, `test_routes_worker`, `test_worker_*`], [Đạt],
    [Đánh giá và suy luận], [`test_evaluate`, `test_evaluation_score`, `test_inference`, `test_predict`], [Đạt],
    [Xuất mô hình, chia sẻ dưới dạng ứng dụng], [`test_export*`, `test_jobs_export`, `test_published_apps`, `test_zipstream`], [Đạt],
    [Xuất bộ dữ liệu], [`test_dataset_export_formats`, `test_jobs_dataset_export`, `test_routes_dataset_export`], [Đạt],
    [Tác vụ không giám sát], [`test_sklearn_unsupervised`, `test_export_unsupervised`], [Đạt],
    [Mô hình riêng, Hugging Face], [`test_custom_models`, `test_custom_model_files`, `test_huggingface_integration`], [Đạt],
    [Quản trị], [`test_routes_admin*`, `test_plugin_settings`], [Đạt],
    [Plugin và phân tầng mã], [`test_task_registry`, `test_evaluation_score`, `test_sweep_strategies`, `test_model_sources`, `test_layering`], [Đạt],
    [Giao diện người dùng], [`bun test` cho hàm thuần; kiểm tra kiểu và biên dịch; Playwright (@sec:test-e2e)], [Đầu cuối tự động mới bao phủ ba luồng],
  ),
) <tab:coverage-by-requirement>

=== Phạm vi kiểm thử tự động chưa bao phủ <sec:not-verified>

- *Hệ thống đang chạy:* bộ pytest không khởi động trình duyệt, kho đối tượng thật hay GPU. Kiểm thử đầu cuối tự động của CI chỉ đi qua phân loại và phân cụm dữ liệu dạng bảng và việc chia sẻ một mô hình dạng bảng dưới dạng ứng dụng; phần còn lại do tập lệnh kiểm thử chức năng ở @sec:test-functional đảm nhận, chạy trên CPU và chưa dùng GPU.
- *Huấn luyện thật có quy mô nhỏ:* các kiểm thử backend huấn luyện thật những mô hình cỡ nhỏ trên dữ liệu tổng hợp; huấn luyện YOLO và video nằm trong các smoke test bị bỏ qua. Chuỗi trọn vẹn (huấn luyện, xuất ONNX, tạo `preprocessing.json`, chạy ONNX, gán tên lớp) chỉ được chạy cho hai bộ dữ liệu bảng và hai backend (MH-02).
- *Máy huấn luyện từ xa:* giao thức và vòng lặp được kiểm thử trong cùng một tiến trình, chưa trên hai máy vật lý; image Docker của máy huấn luyện từ xa mới được build thử, chưa chạy để nhận việc.
- *Triển khai:* chưa thử với tên miền công khai và chứng chỉ do tổ chức chứng thực cấp, GPU trong container, khôi phục trên một máy khác; ứng dụng Flutter mới chạy trên Windows, chưa chạy trên Android và iOS; bộ dữ liệu theo bố cục Hugging Face chưa được tải thử bằng thư viện `datasets`.
- *Độ bao phủ mã* chưa được đo.
