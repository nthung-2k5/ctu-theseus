#import "../../template/lib.typ": *
#import "../../meta.typ": meta


== Giới thiệu <sec:test-intro>

*Mục tiêu kiểm thử:* Xác định cách kiểm chứng rằng #meta.product đáp ứng các yêu cầu ở @ch:requirements, đặc biệt là các yêu cầu mà khi bị vi phạm, hệ thống vẫn có thể cho kết quả có vẻ hợp lệ: tính tái lập, chống rò rỉ dữ liệu, đúng nhãn khi xuất mô hình, bảo đảm trạng thái công việc vẫn nhất quán khi có nhiều yêu cầu cập nhật đồng thời và an toàn của mô hình do người dùng đưa vào.

*Phạm vi kiểm thử:* Toàn bộ dịch vụ phía sau (đơn vị, tích hợp qua HTTP với cơ sở dữ liệu thật; các framework huấn luyện được thay bằng thành phần giả lập (fake) ở tầng điều phối, và dùng thật ở phần biên dịch cấu hình, đọc kết quả và chuyển đổi), hợp đồng API, và giao diện ở mức kiểm tra kiểu, biên dịch và kiểm thử đơn vị. Ba luồng được kiểm thử đầu cuối tự động trên trình duyệt với hệ thống đang chạy; các kịch bản đầu cuối còn lại cần khởi chạy toàn bộ hệ thống và được thực hiện riêng bằng tay.

== Chi tiết kế hoạch kiểm thử <sec:test-plan>

=== Các chức năng được kiểm thử

#tbl(
  [Các tính năng được kiểm thử, mức kiểm thử và phương pháp],
  (2.9cm, 3.2cm, 2.3cm, 1fr),
  ([Tính năng], [Yêu cầu], [Mức], [Phương pháp]),
  (
    [Tài khoản và phiên], [`REQ-AUTH-*`, `REQ-KEY-*`], [Tích hợp, đơn vị], [`test_auth.py`, `test_routes_auth_limits`; thay mới token, CSRF, giới hạn tốc độ.],
    [Dự án, lớp, dữ liệu], [`REQ-PROJ-*`, `REQ-DATA-*`, `REQ-LBL-*`, `REQ-DRAFT-*`], [Tích hợp], [`test_routes_projects/classes/datasets/dataset_ops.py` với PostgreSQL thật.],
    [Tiền xử lý, tăng cường, bản chụp], [`REQ-SNAP-*`], [Đơn vị, tích hợp], [`test_preprocessing`, `test_preprocessing_replay`, `test_augmentation`, `test_snapshot*`, `test_routes_*preprocessing/augmentation`.],
    [Huấn luyện, quét], [`REQ-TRAIN-*`], [Đơn vị, tích hợp], [`test_backends`, `test_pytorch_backend`, `test_sklearn_backend`, `test_llm_backend`, `test_yolo_*`, `test_routes_training`, `test_sweep`, `test_jobs_train`.],
    [Tác vụ không giám sát], [`REQ-TRAIN-15`, `REQ-EVAL-04`], [Đơn vị (huấn luyện thật mô hình nhỏ)], [`test_sklearn_unsupervised` (đối chiếu độ đo với `sklearn.metrics`), `test_export_unsupervised` (ONNX khớp scikit-learn, chạy máy khách Python).],
    [Xuất bộ dữ liệu], [`REQ-SNAP-10,11`], [Đơn vị, tích hợp], [`test_dataset_export_formats`, `test_jobs_dataset_export`, `test_routes_dataset_export`.],
    [Hàng đợi, vòng đời, phục hồi], [`REQ-TRAIN-07,10`, `REQ-EXP-10`, an toàn], [Tích hợp], [`test_jobs_queue/lifecycle/export`, `test_lifespan`.],
    [Trạng thái sẵn sàng của dịch vụ], [Giám sát], [Tích hợp], [`test_routes_health`.],
    [Sự kiện và SSE], [`REQ-EVAL-01..03`], [Tích hợp], [`test_events`, `test_routes_sse`.],
    [Phần riêng của backend], [`REQ-EVAL-04,05`], [Đơn vị (huấn luyện thật mô hình nhỏ)], [`test_pytorch_backend`, `test_pytorch_tagging`, `test_sklearn_backend`, `test_llm_backend`, `test_evaluate`, `test_evaluation_score`.],
    [Hộp bao, phát hiện đối tượng], [`REQ-LBL-07,08`, `REQ-DATA-08`, `REQ-SNAP-08`], [Đơn vị, tích hợp], [`test_boxes`, `test_routes_boxes`, `test_yolo_*`.],
    [Video], [`REQ-DATA-07`, `REQ-TRAIN-05`], [Đơn vị, tích hợp], [`test_video`, `test_video_ops`, `test_video_backend`, `test_video_hf`.],
    [Máy huấn luyện từ xa], [`REQ-WORK-*`], [Tích hợp (cùng tiến trình)], [`test_jobs_remote`, `test_routes_worker`, `test_worker_*`, `test_routes_admin_workers`.],
    [Kết nối Hugging Face], [`REQ-INTG-*`, `REQ-BYOM-06`], [Tích hợp (Hub giả)], [`test_huggingface_integration`.],
    [Suy luận], [`REQ-INFER-*`], [Tích hợp], [`test_inference`, `test_model_cache`, `test_predict`, `test_routes_serving`.],
    [Xuất mô hình], [`REQ-EXP-*`], [Đơn vị, tích hợp], [`test_export`, `test_export_bundle`, `test_export_image_resize`, `test_jobs_export`, `test_export_clients`, `test_export_audio_clients`, `test_export_text_clients`, `test_export_tag_clients`, `test_export_dataset_ops`, `test_export_dataset_ops_clients`, `test_zipstream`; `test_client_bundles` (dấu `clients`, chạy riêng).],
    [Mô hình riêng], [`REQ-BYOM-*`, `REQ-SEC-09`], [Đơn vị, tích hợp], [`test_custom_model_files`, `test_custom_models`, `test_pytorch_custom`, `test_pytorch_custom_text`, `test_pytorch_custom_token`.],
    [Quản trị, thiết lập bật/tắt plugin], [`REQ-ADMIN-*`], [Tích hợp], [`test_routes_admin*`, `test_plugin_settings`.],
    [Plugin và phân tầng], [`REQ-PROJ-01`, `REQ-TRAIN-08`, `REQ-EVAL-07`, `REQ-BYOM-01`, phân tầng], [Đơn vị, tĩnh], [`test_task_registry`, `test_evaluation_score`, `test_sweep_strategies`, `test_model_sources`, `test_layering`.],
    [Hợp đồng API], [Khả năng bảo trì], [Tích hợp], [`test_schema_artifacts`, `export_schema.py --check` trong CI.],
    [Giao diện], [Giao diện người dùng], [Kiểm tra kiểu, biên dịch, đơn vị, đầu cuối], [`tsc --noEmit`, `bun run build`, `bun test`, Biome; Playwright cho ba luồng.],
  ),
)

=== Các tính năng sẽ không được kiểm thử (tự động) và lý do

- *Kiểm thử đầu cuối trong CI cho mọi chức năng:* các kịch bản Playwright của CI (`web/e2e/`) chỉ bao phủ ba luồng trên dữ liệu dạng bảng (@sec:test-e2e); các chức năng còn lại được kiểm tra bằng một tập lệnh Playwright riêng (@sec:test-functional), chạy một lần trên máy kiểm thử và chưa nằm trong CI.
- *Chất lượng mô hình* (độ chính xác đạt được trên dữ liệu thật): phụ thuộc dữ liệu và framework, không thuộc phạm vi kiểm thử phần mềm của nền tảng.
- *Huấn luyện thật trong lượt chạy mặc định:* 32 smoke test (kiểm thử nhanh) huấn luyện thật một mô hình nhỏ và đi qua toàn bộ backend: 29 kiểm thử của PyTorch (chạy trên CPU, không cần mạng, nhưng nạp PyTorch và xuất đồ thị ONNX thật nên chậm) và 3 kiểm thử của YOLO phân loại, YOLO phát hiện và video (tải trọng số từ Internet). Chúng chỉ chạy khi đặt `PYTORCH_SMOKE`, `YOLO_SMOKE` hoặc `VIDEO_SMOKE`.
- *Máy huấn luyện từ xa trên hai máy thật*, GPU trong container và triển khai trên máy chủ có tên miền công khai.
- *Chạy ứng dụng Flutter đã xuất trên điện thoại:* các devkit TypeScript, C\#, Java và ứng dụng PWA được biên dịch và chạy với mô hình nhỏ trong một lượt kiểm thử riêng (@sec:test-e2e); ứng dụng Flutter được phân tích tĩnh trong lượt đó và được chạy trên Windows, nhưng chưa được chạy trên Android hay iOS, vốn dùng thư viện ONNX Runtime gốc khác.
- *Hiệu năng dưới tải, tính co giãn, kiểm thử xâm nhập:* ngoài phạm vi của đề tài (hệ thống thiết kế cho một máy chủ, một nhóm nhỏ).
- *Hệ điều hành khác Windows 11:* bộ kiểm thử chỉ chạy trên Windows 11; Linux mới được dùng qua các container của bản triển khai Docker Compose.
- *Trực quan giao diện* (bố cục, màu): xem xét thủ công khi chụp ảnh màn hình.

=== Cách tiếp cận

Kế hoạch áp dụng mô hình kim tự tháp kiểm thử. Ở tầng đáy, các ca kiểm thử đơn vị được ưu tiên vì chạy nhanh và tốn ít tài nguyên.

+ *Đơn vị trên các hàm thuần:* Tách logic không phụ thuộc cơ sở dữ liệu hay S3 (tạo cột bản chụp, mở rộng quét, chuẩn hóa, bộ giới hạn tốc độ, biên dịch cấu hình của backend) để kiểm thử nhanh với nhiều tổ hợp đầu vào, kể cả đầu vào không hợp lệ.
+ *Tích hợp qua HTTP:* Gọi API bằng máy khách bất đồng bộ vào ứng dụng thật, với PostgreSQL 18 thật (cơ sở dữ liệu kiểm thử được xóa và tạo lại ở mỗi phiên) và kho S3 giả trong bộ nhớ (`fake_s3`). Cho các thao tác chạy đồng thời để kiểm tra việc cập nhật trạng thái trong ba tình huống gồm nhiều tác nhân cùng nhận việc, kết quả đến muộn và yêu cầu hủy giữa chừng.
+ *Sử dụng trực tiếp framework cho những bước ít tốn tài nguyên:* Biên dịch và kiểm tra cấu hình, đọc tệp kết quả, khởi tạo thử mạng backbone thị giác, so tiền xử lý ảnh với Ultralytics từng điểm ảnh, và một lượt tinh chỉnh - nạp - dự đoán - xuất một mô hình video rất nhỏ bằng thư viện thật; vòng huấn luyện dài được thay bằng thành phần giả lập gọi đúng các hàm gọi lại thật.
+ *Kiểm tra tĩnh và hợp đồng:* Kiểm tra kiểu và biên dịch giao diện, Biome và ruff, kiểm tra hợp đồng API không lệch.
+ *Đầu cuối tự động và máy khách sinh sẵn:* Playwright đi qua ba luồng trên hệ thống đang chạy với PostgreSQL và RustFS thật; một lượt kiểm thử riêng (dấu `clients` của pytest) biên dịch và chạy các máy khách xuất bằng công cụ của từng ngôn ngữ, với kết quả mong đợi do chính nền tảng tính.
+ *Kiểm thử chức năng và đầu-cuối trên giao diện:* các trường hợp kiểm thử theo từng chức năng (@sec:test-functional) và năm kịch bản đầu-cuối (HT-01 đến HT-05, @sec:test-system), do một tập lệnh điều khiển trình duyệt thực hiện trên hệ thống đang chạy.
+ *Đánh giá mức độ không cần mã:* kịch bản đầu-cuối HT-01 chỉ dùng giao diện, cùng các tập lệnh đo số quyết định nền tảng làm thay và lượng mã của một chương trình viết tay làm cùng việc (@sec:test-nocode).
+ *Đánh giá khả năng mở rộng:* thêm một plugin thử vào từng nhóm trong chín nhóm ngay trong tập lệnh rồi gọi các hàm mà API của nền tảng dùng; đếm từ lịch sử kho mã số dòng phải thêm khi thêm các backend hiện có; chạy quy tắc phân tầng (@sec:test-extension).
+ *Kiểm thử tính đúng đắn của mô hình và kiểm thử phi chức năng:* các tập lệnh trong `docs/thesis/experiments/` gọi trực tiếp mã của nền tảng (@sec:test-model, @sec:test-nonfunctional).

Các kiểm thử được viết theo hành vi (tên kiểm thử là một câu mô tả điều bảo đảm, ví dụ `test_a_terminal_run_is_never_resurrected_and_stale_events_are_not_recorded`), nên danh sách tên kiểm thử đọc được như một bản đặc tả thứ hai.

=== Tiêu chí kiểm thử thành công / thất bại

- Ca kiểm thử *đạt* khi tất cả điều kiện kiểm tra (assertion) đều thỏa mãn. Ca kiểm thử *thất bại* nếu có điều kiện không thỏa mãn hoặc phát sinh ngoại lệ ngoài dự kiến.
- Một lượt kiểm thử *đạt* khi mọi kiểm thử tự động của dịch vụ phía sau thành công, `tsc` và `vite build` thành công và không có kiểm thử đơn vị giao diện nào thất bại, hợp đồng API khớp mã; Biome và ruff không báo lỗi.
- Một kiểm thử thất bại không bị che bằng việc bỏ qua hay sửa kỳ vọng cho khớp kết quả: nó được ghi lại cùng nguyên nhân và quyết định sửa mã hay sửa kiểm thử được đưa ra riêng (xem kết quả ở @sec:verification).

=== Tiêu chí đình chỉ và yêu cầu bắt đầu lại

- Đình chỉ một lượt kiểm thử khi một kiểm thử không có tiến triển quá 7 phút (treo): tiến trình bị dừng, nhật ký được giữ lại và các tệp kiểm thử còn lại chạy riêng từng tệp trong phiên và cơ sở dữ liệu độc lập.
- Không bao giờ chạy hai phiên pytest trên cùng một tên cơ sở dữ liệu: mỗi phiên xóa và tạo lại cơ sở dữ liệu đó và ngắt các kết nối khác tới nó, nên phiên thứ hai gây ra lỗi "connection was closed" và lỗi khóa ngoại trông giống lỗi thật. Phiên thứ hai phải dùng tên cơ sở dữ liệu khác.
- Khi tiếp tục sau khi tạm dừng, chạy lại tất cả các ca kiểm thử trong tệp có ca bị treo.

=== Sản phẩm bàn giao của kiểm thử

Kế hoạch này; các trường hợp kiểm thử (@sec:test-functional đến @sec:test-nonfunctional); mã kiểm thử trong `server/tests/` (94 tệp) và `web/**/*.test.ts`; nhật ký chạy từng lượt; bảng kết quả (@sec:verification); và danh sách các bất thường ghi nhận trong quá trình kiểm thử (kiểm thử thất bại, treo, cảnh báo của công cụ kiểm tra).

=== Môi trường kiểm thử <sec:test-env>

#tbl(
  [Môi trường kiểm thử],
  (4.2cm, 1fr),
  ([Thành phần], [Cấu hình]),
  (
    [Bộ xử lý], [Intel Core i5-10300H, 2,5 GHz],
    [Bộ nhớ], [15,8 GB],
    [Đồ họa], [NVIDIA GeForce GTX 1650 (4 GB VRAM), trình điều khiển 621.24; PyTorch báo CUDA khả dụng],
    [Hệ điều hành], [Windows 11 Home Single Language 10.0.26300],
    [Python], [3.12.13; PyTorch 2.13.0 (CUDA 13.0); scikit-learn 1.9.0],
    [Bun / uv / Docker], [1.4.2 / 0.11.21 / 29.9.3],
    [Đầu cuối tự động], [Playwright 1.65.1, Chromium; hệ thống chạy trực tiếp (API, PostgreSQL, RustFS, bản build giao diện) và bản Docker Compose trên Docker Desktop],
    [PostgreSQL kiểm thử], [Container `postgres:18` (`theseus-test-pg`), cổng 55432],
    [Kho đối tượng], [Giả lập trong bộ nhớ (`fake_s3`) cho kiểm thử tích hợp bằng pytest; RustFS thật cho kiểm thử đầu cuối tự động],
    [Mạng], [Không cần (Hub được thay bằng thành phần giả lập; các smoke test cần mạng thì bị bỏ qua)],
    [Mã nguồn], [Nhánh `feature/fastapi-migration`, commit #raw(meta.repo-commit), không có thay đổi chưa commit; kiểm thử tự động chạy ngày #meta.repo-checked],
    [Kiểm thử trên giao diện], [Hệ thống chạy trực tiếp, không qua Aspire: dịch vụ bằng `uv run python main.py`, PostgreSQL 18 và RustFS trong container, giao diện đã build sẵn phục vụ bằng `vite preview`; trình duyệt Chromium của Playwright; huấn luyện trên CPU],
  ),
) <tab:test-environment>

Máy kiểm thử cũng là máy phát triển, nên các số đo thời gian chỉ mang tính tham khảo.

=== Tài nguyên dành cho kiểm thử

Một máy tính (@sec:test-env); Chromium của Playwright cho kiểm thử trên giao diện và kiểm thử đầu cuối tự động; một tập lệnh Bun cho kiểm thử tải (công cụ `hey` không có trên máy). Toàn bộ bộ kiểm thử phía máy chủ chạy trong khoảng 21 phút trên máy này.

=== Các rủi ro

#tbl(
  [Các rủi ro của hoạt động kiểm thử và cách giảm thiểu],
  (1cm, 3.6cm, 2cm, 1fr),
  ([STT], [Rủi ro], [Mức độ], [Chiến lược giảm thiểu / hướng xử lý]),
  (
    [1], [Hai phiên pytest dùng chung một cơ sở dữ liệu gây hàng loạt lỗi giả], [Cao], [Mỗi phiên một tên cơ sở dữ liệu; kiểm tra tiến trình sót trước khi chạy lại.],
    [2], [Một kiểm thử treo làm treo cả lượt], [Trung bình], [Tiêu chí đình chỉ 7 phút; chạy riêng từng tệp; ghi nhận như một bất thường chứ không lặng lẽ bỏ qua.],
    [3], [Thành phần giả lập của framework che lỗi tích hợp thật], [Cao], [Smoke test bật bằng biến môi trường; kịch bản đầu-cuối HT-01 huấn luyện thật.],
    [4], [Kho S3 giả không phản ánh hết hành vi của RustFS thật], [Trung bình], [Kịch bản đầu-cuối HT-01 dùng RustFS thật.],
    [5], [Người viết mã cũng viết kiểm thử], [Trung bình], [Kiểm thử theo hành vi; CI độc lập; giảng viên xem xét.],
    [6], [Thay đổi ở các thư viện PyTorch, Transformers hoặc scikit-learn có thể khiến ca kiểm thử thất bại.], [Trung bình], [Ghim phiên bản bằng `uv.lock` và `bun.lock`; kiểm thử nạp nghiêm ngặt mô hình Hugging Face và kiểm thử khớp từng họ mô hình (`test_pytorch_custom*`).],
    [7], [Kiểm thử lạc hậu so với mã], [Thấp], [Báo cáo nguyên trạng; sửa kiểm thử trong một thay đổi riêng.],
  ),
)
