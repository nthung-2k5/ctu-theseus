#import "../template/lib.typ": *
#import "../meta.typ": meta

== Cài đặt <ch:implementation>

Chương này trình bày quá trình cài đặt hệ thống theo thiết kế ở @ch:design, từ lựa chọn công nghệ và phiên bản đến tổ chức mã nguồn và triển khai. Cuối chương, bảng truy vết chỉ ra phần mã nguồn tương ứng với từng yêu cầu. Mọi số liệu về mã lấy từ kho ở commit #raw(meta.repo-commit) (#meta.repo-checked).

=== Môi trường và công nghệ

@tab:versions liệt kê phiên bản của các công cụ và thư viện chính, lấy từ môi trường đã cài và từ các tệp khóa phụ thuộc (`server/uv.lock`, `web/package.json`).

#tbl(
  [Phiên bản các công cụ và thư viện chính (lấy từ môi trường đã cài và các tệp khóa)],
  (4cm, 3.4cm, 1fr),
  ([Thành phần], [Phiên bản], [Vai trò]),
  (
    [Python],
    [3.12],
    [Dịch vụ backend; quản lý môi trường và khóa phụ thuộc bằng `uv` @uv.],
    [FastAPI / Pydantic],
    [0.141 / 2.13],
    [API và hợp đồng dữ liệu @fastapi.],
    [SQLAlchemy / Alembic],
    [2.0 / 1.20],
    [Truy cập cơ sở dữ liệu bất đồng bộ; migration lược đồ.],
    [PostgreSQL],
    [18],
    [Dữ liệu, hàng đợi, nhật ký sự kiện @postgresql; cần cho `uuidv7()`.],
    [PyTorch / torchvision],
    [2.13 / 0.28 (CUDA 13.0)],
    [Nền của backend PyTorch, backend video và backend mô hình ngôn ngữ.],
    [scikit-learn / skops / skl2onnx],
    [1.9 / 0.16 / 1.20],
    [Backend scikit-learn; lưu mô hình không dùng pickle; chuyển mô hình sang ONNX.],
    [Ultralytics],
    [8.4],
    [Backend YOLO @ultralytics (AGPL-3.0).],
    [OpenCV],
    [5.0],
    [Giải mã và mã hóa video.],
    [Transformers / huggingface_hub / PEFT],
    [5.14 / 1.26 / 0.21],
    [Mô hình riêng từ Hugging Face; bộ thích nghi LoRA.],
    [ONNX / ONNX Runtime],
    [1.23 / 1.30],
    [Xuất mô hình và kiểm tra bản xuất @onnx.],
    [React / Vite / TypeScript],
    [19.2 / 8.2 / 7.0],
    [Giao diện.],
    [Mantine / Tailwind CSS],
    [9.5 / 4.3],
    [Thư viện thành phần giao diện (UI components); framework CSS theo hướng lớp tiện ích (utility-first CSS).],
    [TanStack Router / Query],
    [1.x / 5.x],
    [Định tuyến; quản lý dữ liệu máy chủ.],
    [Orval],
    [8.35],
    [Sinh máy khách từ `schema/openapi.json` @orval.],
    [Bun],
    [1.4],
    [Quản lý gói và chạy kiểm thử giao diện.],
    [.NET Aspire],
    [AppHost bằng TypeScript],
    [Điều phối môi trường phát triển @aspire.],
    [Docker Compose / Caddy],
    [Caddy 2.10],
    [Triển khai sản xuất trên một máy chủ: TLS, phục vụ giao diện, chuyển tiếp API và kho đối tượng.],
    [Playwright],
    [1.65],
    [Kiểm thử đầu-cuối trên trình duyệt.],
    [Công cụ chất lượng],
    [ruff, Biome, pytest 9.1],
    [Kiểm tra tĩnh và kiểm thử.],
  ),
) <tab:versions>

Backend YOLO dùng Ultralytics, phát hành theo giấy phép AGPL-3.0, nên một bản phân phối của sản phẩm có kèm backend này phải tuân theo các ràng buộc của giấy phép đó. Hệ thống được phát triển trên Windows 11. Có một điểm chỉ xảy ra trên Windows: bộ xuất ONNX của PyTorch in ra ký tự nằm ngoài bảng mã mặc định của hệ điều hành, nên cần đặt `PYTHONUTF8=1`; AppHost đã đặt sẵn biến này.

=== Cấu trúc mã nguồn

@tab:source-tree trình bày các thư mục chính của kho mã nguồn; thụt lề cho biết thư mục con.

#{
  // A path indented by its depth in the tree.
  let d(level, path) = [#h(level * 1em)#raw(path)]
  tbl(
    [Cấu trúc thư mục mã nguồn],
    (6.1cm, 1fr),
    ([Đường dẫn], [Vai trò]),
    (
      d(0, "apphost.mts"), [Aspire AppHost (TypeScript): Postgres, RustFS, API, web, proxy.],
      d(0, "schema/"), [`constants.json` (dùng chung); `openapi.json`, `task_registry.json` (sinh ra).],
      d(0, "server/"), [Dịch vụ backend (Python, uv).],
      d(1, "main.py"), [Chạy migration Alembic rồi khởi động uvicorn (một tiến trình).],
      d(1, "Dockerfile"), [Image sản xuất, hai đích: `api` và `worker` (máy huấn luyện từ xa).],
      d(1, "migrations/"), [Alembic: `0001_baseline` ... `0020_dataset_exports`.],
      d(1, "scripts/export_schema.py"), [Ghi hoặc kiểm tra (`--check`) các tệp trong `schema/`.],
      d(1, "omnitrain/"), [Gói mã nguồn của dịch vụ.],
      d(2, "core/"), [Hằng, `Registry` của plugin, nhóm luồng, đo lường, `zipstream` (không import gì khác của gói).],
      d(2, "domain/"), [Logic thuần: `task_registry`, `boxes`, `video`, `evaluate`, `predict`, ...],
      d(2, "tasks/"), [Plugin tác vụ: một lớp cho mỗi tác vụ.],
      d(2, "scoring/"), [Plugin điểm đánh giá đại diện của lần chạy.],
      d(2, "sweep_strategies/"), [Plugin chiến lược quét siêu tham số.],
      d(2, "plugins/"), [`backends/` (`pytorch`, `sklearn`, `yolo`, `video`, `llm`), `export/`, `dataset_export/`, `preprocessing/`, `augmentation/`, `model_sources/`.],
      d(2, "api/"), [`app.py`, `lifespan.py`, `deps.py`, `errors.py`, `routers/` (kể cả `/api/worker`).],
      d(2, "schemas/"), [Hợp đồng dữ liệu của API.],
      d(2, "services/"), [Điều phối cơ sở dữ liệu và S3.],
      d(2, "jobs/"), [Hàng đợi, dispatcher, `run_core` (lõi huấn luyện), xuất mô hình và bộ dữ liệu, phục hồi.],
      d(2, "events/"), [Bộ ghi sự kiện duy nhất, bus, SSE.],
      d(2, "worker/"), [Tiến trình máy huấn luyện từ xa: client, runner, sink, custom.],
      d(2, "auth/"), [Xác thực.],
      d(2, "db/"), [Mô hình dữ liệu.],
      d(1, "tests/"), [pytest; `tests/test_layering.py` kiểm tra phân tầng.],
      d(0, "web/"), [Giao diện React (Bun độc lập, không phải workspace).],
      d(1, "routes/ pages/"), [Định tuyến và các trang.],
      d(1, "components/ hooks/"), [Thành phần và hook của giao diện.],
      d(1, "lib/"), [Logic không phụ thuộc giao diện.],
      d(2, "upload/"), [Logic thuần của quy trình thêm dữ liệu (chuẩn bị, rà soát, công việc nền).],
      d(2, "api/generated/"), [Máy khách do Orval sinh (không đưa vào Git).],
      d(1, "e2e/"), [Kiểm thử đầu-cuối bằng Playwright.],
      d(1, "Dockerfile"), [Image giao diện: bản build tĩnh phục vụ bằng Caddy.],
      d(0, "deploy/"), [Docker Compose sản xuất, Caddyfile, tập lệnh sao lưu, khôi phục, kiểm tra khói.]
    ),
  )
} <tab:source-tree>

@tab:size tóm tắt quy mô mã nguồn tại commit dùng để đánh giá hệ thống.

#tbl(
  [Quy mô mã nguồn],
  (1fr, 3cm),
  ([Phần], [Số dòng]),
  (
    [Dịch vụ backend (`server/omnitrain/`, Python)],
    align(right)[33.721],
    [Kiểm thử phía máy chủ / Kiểm thử backend (`server/tests/`, Python)],
    align(right)[26.713],
    [Giao diện (`web/`, TypeScript, không kể mã sinh)],
    align(right)[30.559],
    [Bảng dữ liệu / bản migration],
    align(right)[26 / 20],
    [Thao tác API trong hợp đồng],
    align(right)[105],
  ),
) <tab:size>

*Về tên gọi:* Sản phẩm mang tên #meta.product (giao diện hiển thị "CTU #meta.product"); gói Python là `omnitrain` và các biến môi trường có tiền tố `OMNITRAIN_`. Một số định danh *cố ý* mang tên `theseus` vì chúng định danh dữ liệu đã lưu: ba bucket `theseus-datasets`, `theseus-training`, `theseus-models` (tệp Parquet của bản chụp chứa URI tuyệt đối tới các bucket này), cột `_theseus_item_id` trong bản chụp, tên ổ đĩa Docker và cơ sở dữ liệu `ctu-theseus-*`, và chuỗi nhãn dùng khi dẫn xuất khóa mã hóa (đổi chuỗi này sẽ làm mọi token đã lưu không giải mã được). Việc đổi các tên này đòi hỏi một bước migration dữ liệu chứ không chỉ sửa mã.

=== Các kỹ thuật cài đặt chính

*Import trễ các thư viện học máy:* Thao tác liệt kê danh sách backend (kể cả khi khởi tạo ứng dụng chỉ nhằm trích xuất đặc tả OpenAPI) không được phụ thuộc vào việc môi trường có nạp sẵn PyTorch, scikit-learn hay Ultralytics hay không. Do đó, mô-đun gốc (top-level) của mỗi backend chỉ nạp phần đặc tả dữ liệu thuần túy (danh mục mô hình và bộ biên dịch cấu hình), còn các thư viện huấn luyện, nạp trọng số, đánh giá và chuyển đổi chỉ được import cục bộ bên trong thân các phương thức tương ứng. Ca kiểm thử liệt kê các backend trong một tiến trình riêng rồi kiểm tra xem thao tác này có nạp `sklearn` hay không.

*Hợp đồng sinh từ mã:* `create_app()` không phát sinh hiệu ứng phụ (side effect - không khởi tạo kết nối cơ sở dữ liệu, S3 hay mạng), nên `scripts/export_schema.py` import được hàm này để ghi `schema/openapi.json` và `schema/task_registry.json`. Orval đặt tên mỗi hook theo tên hàm xử lý, do đó tên hàm xử lý phải duy nhất giữa các router. Một kiểm thử và lệnh `--check` cùng báo lỗi nếu hai tệp không khớp với mã.

*Cơ chế `Registry` thống nhất cho chín nhóm plugin:* Lớp `Registry` tại `core/plugins.py` quản lý các lớp plugin theo mã định danh `id`, áp dụng cơ chế nạp trễ (lazy loading) toàn bộ mô-đun trong gói tại lần tra cứu đầu tiên, từ chối các mã `id` trùng lặp và không hỗ trợ hủy đăng ký tại thời điểm thực thi (runtime - phương thức `unregister` chỉ phục vụ mục đích kiểm thử). Mỗi nhóm chỉ cần viết một lớp cơ sở có `__init_subclass__` để tự đăng ký; một lớp trung gian không có `id` riêng chỉ chứa phần mã dùng chung. Cơ sở dữ liệu lưu mã plugin dưới dạng văn bản tự do. Vì vậy, tầng API kiểm tra xem mã này có trong danh sách plugin đã cài đặt hay không.

*Biểu mẫu cấu hình độc lập với backend:* Mã của biểu mẫu tạo lần huấn luyện (`web/components/training/CreateRunPanel.tsx`) không viết cứng tên siêu tham số. Thay vào đó, giao diện truy vấn endpoint `GET /projects/{id}/training-backends` để tiếp nhận danh sách mô hình cùng đặc tả siêu tham số (`ParamSpec`: tên, nhãn, mô tả, kiểu dữ liệu, giá trị mặc định, biên giá trị và phân nhóm) của các backend hỗ trợ tác vụ; mặc định chỉ hiển thị ba thiết lập thiết yếu kèm tham số tầng đầu ra (prediction head) nếu có, còn toàn bộ tùy chọn chuyên sâu được thu gọn sau nút “Show advanced settings”. Chọn mô hình đồng nghĩa với chọn backend tương ứng. Nhờ thiết kế này, việc mở rộng backend hoặc siêu tham số không đòi hỏi chỉnh sửa giao diện, đồng thời mô hình kiểm định phía máy chủ (`extra="forbid"`) từ chối mọi tên tham số không được khai báo (KD-03).

*Các cơ chế kiểm soát và cảnh báo tự động:* Trường `EvaluationScore.split` cho biết hệ thống dùng tập dữ liệu nào để tính điểm đại diện cho mỗi lần chạy. Khi xếp hạng, cả `best_score` ở máy chủ lẫn `bestRun` ở giao diện (`web/lib/runScore.ts`) đều bỏ qua điểm tính trên toàn bộ dữ liệu. Bảng kết quả vẫn hiển thị điểm này cùng nhãn “(train)”. Thành phần `PreprocessingReplayNote` đọc cấu hình tiền xử lý của bản chụp mà lần chạy đã dùng và cho biết ở thẻ "Try" và "Use & share" rằng các thao tác được áp dụng tự động. Phía máy chủ, hàm đưa lần chạy vào hàng đợi (`services/training.queue_training`) kiểm tra lựa chọn bằng mô hình dữ liệu của backend, kiểm tra mô hình được chọn, rồi biên dịch thử cấu hình; chỉ khi cả ba bước đạt, lần chạy mới được tạo ở trạng thái chờ.

*Phân tầng được kiểm thử:* Ca kiểm thử trong `tests/test_layering.py` dùng `ast` để duyệt mọi tệp và đối chiếu từng lệnh import với danh sách mô-đun mà tầng tương ứng ở @tab:layers được phép nạp. Phép kiểm tra bao gồm cả lệnh import trong thân hàm. Đây là nơi các ngoại lệ có chủ đích được ghi lại thay vì bị bỏ sót (ví dụ một plugin xuất vẫn đọc mô hình dữ liệu để tạo gói). Khi logic thuần được tách khỏi dịch vụ sang `domain/`, kiểm thử này đảm bảo logic nghiệp vụ thuần không phụ thuộc ngược trở lại vào tầng dịch vụ.

*Lõi huấn luyện và hai lớp bao bọc (wrapper):* Mô-đun `jobs/run_core.py` không nạp mô-đun cơ sở dữ liệu, bộ ghi sự kiện hay bộ đăng ký hủy. Hàm huấn luyện trong mô-đun này nhận thông tin mô tả lần chạy và một đối tượng ngữ cảnh gồm ba hàm gọi lại. `jobs/train.py` (kênh cục bộ) và `worker/runner.py` (máy huấn luyện từ xa) là hai lớp bao quanh cùng một hàm đó. Các kiểm thử của kênh cục bộ và của vòng lặp máy huấn luyện từ xa gọi cùng hàm này với hai bộ hàm gọi lại khác nhau.

*Cô lập truy cập tệp cục bộ trong backend:* Mọi backend đều đọc tệp Parquet của bản chụp và tải đa luồng các tệp mẫu về thư mục làm việc tạm thời, kèm bước kiểm tra tệp đọc được ngay khi tải nhằm đảm bảo một tệp lỗi chỉ khiến hệ thống bỏ qua mẫu tương ứng thay vì làm gián đoạn toàn bộ phiên huấn luyện. Sau khi huấn luyện hoàn tất trên đĩa cục bộ, toàn bộ thư mục đầu ra được đồng bộ lên kho đối tượng thông qua `storage.upload_dir`. Nhờ vậy `train` chỉ cần S3 và các hàm gọi lại, đúng điều kiện để chạy trên máy huấn luyện từ xa. Với YOLO phân loại, thư mục lớp được đặt tên theo *chỉ số* có đệm số 0, không theo tên lớp, để `model.names` ánh xạ ngược lại được chính xác (nguyên lý N3).

*Một đặc tả đầu vào duy nhất cho mỗi loại dữ liệu:* Cấu trúc đầu vào mà mô hình PyTorch yêu cầu được định nghĩa bằng một đặc tả duy nhất (`ImageSpec`, `TabularSpec`, `AudioSpec` và các đặc tả của văn bản, gán thẻ) được lưu trong `names.json` cùng thứ tự lớp. Các thành phần huấn luyện, đánh giá và suy luận đều đọc cùng một đặc tả đầu vào. Thành phần xuất mô hình cũng dùng đặc tả này để tạo tệp `preprocessing.json`. Các thống kê mà đặc tả giữ (trung bình, độ lệch chuẩn và giá trị điền khuyết (imputation) của cột số, từ vựng của văn bản, trung bình và độ lệch chuẩn của phổ âm thanh) chỉ được tính trên tập huấn luyện. Với dữ liệu dạng bảng, các thống kê này được áp dụng *bên trong* mạng (`TabularNet`), nên đồ thị ONNX nhận số thô và `preprocessing.json` không yêu cầu máy khách chuẩn hóa thêm một lần nữa.

*Chuẩn hóa và cài đặt lại quy trình tiền xử lý đa ngôn ngữ:* Đối với dữ liệu ảnh, âm thanh và văn bản, phép chuyển đổi đầu vào sang tensor được định danh tường minh theo tên và phiên bản trong tệp `preprocessing.json` (như `log_mel_v1` cho âm thanh, `word_ids_v1` cho văn bản, `tag_word_ids_v1` cho phân loại token). Cả sáu máy khách sinh sẵn đều cài đặt thủ công các bước xử lý tương ứng (giải mã WAV, lấy mẫu lại, biến đổi FFT, bộ lọc mel, tách từ) và chủ động báo lỗi đối với mọi phiên bản công thức chưa được hỗ trợ thay vì tự suy đoán mặc định. Kết quả kiểm thử đối chiếu giữa backend và máy khách Python cho thấy kết quả trùng khớp từng bit ở dữ liệu ảnh, và sai số xác suất chỉ ở mức khoảng $5 times 10^(-5)$ đối với âm thanh và văn bản.

*Áp dụng lại tiền xử lý của bản chụp ở sáu máy khách:* Máy khách Python chứa các thao tác trong `omnitrain_client.py`; TypeScript, C\#, Java, Dart và PWA mỗi bên có một tệp `dataset_ops` không phụ thuộc thư viện ngoài. Phần khó nhất là phép đổi kích thước ảnh: thuật toán nội suy bicubic của Pillow được cài đặt lại bằng đúng số học dấu phẩy cố định của nó; ngoài ra còn phải tái hiện phép chuyển ảnh xám, `str.lower()` và tập ký tự trắng của Python, phép lấy mẫu lại âm thanh và việc lượng tử hóa 16 bit. Mỗi tệp được chạy bằng chính công cụ của ngôn ngữ đó trên cùng một bộ ca (`test_export_dataset_ops_clients.py`, với bun cho TypeScript và PWA, dotnet, javac và dart; ngôn ngữ không có công cụ trên máy chạy kiểm thử được bỏ qua), và kết quả phải trùng với nền tảng ở từng điểm ảnh, mẫu âm thanh (sai số không quá $10^(-6)$) và ký tự; máy khách Python được đối chiếu tương tự (`test_export_dataset_ops.py`). Ngoài các kiểm thử đó, một gói hoàn chỉnh đã được chạy thủ công kèm đối chứng bỏ công thức: TypeScript (ảnh và bảng), C\#, Java và PWA trên trình duyệt (ảnh). Ứng dụng Flutter được chạy trên Windows với một gói ảnh có bước thay đổi kích thước trong bản chụp: ứng dụng áp dụng lại bước đó và cho đúng lớp, nhưng xác suất lệch khoảng 0,04 so với nền tảng vì không lặp lại bước nén lại ảnh JPEG (giới hạn đã nêu ở @sec:p3).

*Nạp mô hình không chạy mã tùy ý:* Trọng số PyTorch lưu dưới dạng `state_dict` bằng `torch.save` (một tệp dựa trên pickle) và chỉ được nạp với `weights_only=True`, chế độ chỉ khôi phục tensor và các kiểu dữ liệu cơ bản mà không thực thi mã; mô hình Hugging Face lưu bằng `safetensors`; mô hình scikit-learn lưu bằng skops (không dùng pickle), chỉ nạp được các kiểu nằm trong danh sách `TRUSTED` đã duyệt (bảng nút của cây quyết định và `numpy.dtype`), vì tệp do một máy huấn luyện từ xa tạo ra được nạp trên máy chủ. Cùng lý do đó, checkpoint `.pt` của Ultralytics (cũng là pickle) chỉ được chính tiến trình vừa huấn luyện nó đọc: kết quả tải lên chỉ gồm trọng số `model.safetensors` và mã kiến trúc trong `names.json`. Hàm nạp chỉ nhận mã kiến trúc thuộc danh mục, tạo mạng từ tệp định nghĩa đi kèm thư viện Ultralytics (không bao giờ từ tệp YAML trong kết quả của lần chạy, vì bộ phân tích của Ultralytics tra tên mô-đun trong không gian tên toàn cục) và nạp trọng số ở chế độ nghiêm ngặt.

*Ghi dần gói zip:* Cả gói xuất mô hình lẫn bộ dữ liệu xuất được ghi bằng `core/zipstream.py`: mỗi mục là một chuỗi byte, một tệp trên đĩa hoặc một mục của một tệp zip khác, được chép theo từng khối 1 MiB, nên mô hình hay bộ dữ liệu không phải nằm trọn trong bộ nhớ. Dấu thời gian và quyền tệp cố định làm gói tái lập được, và định dạng ZIP64 được dùng khi một tệp quá lớn. Định dạng xuất bộ dữ liệu chỉ quyết định bố cục: nó nhận bảng các dòng và một hàm lấy tệp; hàm này tải trước vài tệp bằng nhiều luồng, và mỗi tệp bị xóa ngay sau khi đã nén vào gói; phần cơ sở dữ liệu và S3 do công việc nền đảm nhiệm, và kiểm thử phân tầng không cho định dạng đọc cơ sở dữ liệu.

*Chuyển mô hình không giám sát sang ONNX:* Hai tác vụ không giám sát không có lớp để áp dụng softmax, nên đồ thị ONNX được chỉnh để trả về đúng đại lượng mà nền tảng trả về: k-means trả về khoảng cách tới từng tâm mang dấu âm, Gaussian mixture trả về xác suất của từng thành phần, hai bộ phát hiện bất thường trả về điểm bằng giá trị đối của `decision_function` (lớn hơn 0 là bất thường). Kiểm thử đối chiếu đầu ra ONNX với scikit-learn cho cả bốn mô hình.

*Hợp nhất mô-đun thích ứng (adapter) trong backend mô hình ngôn ngữ:* Sau khi hoàn tất huấn luyện, các ma trận LoRA được hợp nhất trực tiếp vào trọng số gốc (`merge_and_unload`) và đóng gói thành thư mục Hugging Face độc lập, cho phép phục vụ suy luận và xuất mô hình mà không phụ thuộc vào thư viện PEFT hay tệp mô hình nền ban đầu. Trường hợp trọng số gốc được lượng tử hóa 4-bit hoặc 8-bit (không thể hợp nhất trực tiếp), hệ thống lưu mô-đun thích ứng xuống đĩa rồi hợp nhất vào bản mô hình gốc được nạp lại ở độ chính xác đầy đủ (full precision), đảm bảo thư mục đầu ra không chứa tensor lượng tử hóa. Cả giai đoạn huấn luyện và suy luận đều tuân thủ cùng một khuôn mẫu gợi ý (prompt template) và giới hạn cắt ngắn đầu vào đồng nhất (`max_length - max_new_tokens`) vì lúc suy luận chưa biết trước độ dài câu trả lời.

*Một định nghĩa lấy mẫu cho video:* Số khung hình, bước nhảy, kích thước khung và phép chuẩn hóa nằm trong một cấu trúc dùng chung cho huấn luyện, đánh giá, phục vụ và gói xuất, và được ghi vào `names.json` cùng thứ tự lớp. Với mô hình Hugging Face, các giá trị này do chính mô hình quy định và được đọc từ tệp cấu hình của mô hình khi bắt đầu huấn luyện. Phần thân mô hình (backbone) được nạp ở chế độ đối khớp nghiêm ngặt (`strict=True`) và chỉ thay thế tầng đầu ra phân loại (classification head), vì tùy chọn bỏ qua sai lệch kích thước sẽ khởi tạo ngẫu nhiên mọi tensor không khớp mà không báo lỗi.

*Kiểm tra hộp bao ở một nơi duy nhất:* Mọi quy tắc về hộp (nằm trong ảnh, kích thước dương, không trộn với dấu không có đối tượng, đổi sang định dạng của bản chụp) nằm trong `domain/boxes.py` và được nối vào mô hình dữ liệu của yêu cầu, nên router, thao tác nhập hàng loạt và bước xây dựng bản chụp không phải tự cài đặt lại các quy tắc này.

*Truyền token qua một hàm duy nhất:* Mọi yêu cầu tới Hugging Face Hub đều qua một hàm trung gian chuyển đổi trạng thái không có token sang giá trị boolean `False` tường minh (biểu thị truy cập ẩn danh). Nhờ cơ chế này, khi giá trị token là `None`, thư viện không tự lấy thông tin xác thực từ biến môi trường hoặc phiên đăng nhập trên máy chủ. Yêu cầu của người dùng vì thế không sử dụng nhầm quyền truy cập của máy chủ.

*Cấu trúc phản hồi lỗi thống nhất:* Toàn bộ lỗi phát sinh (lỗi HTTP, lỗi kiểm định dữ liệu đầu vào và các ngoại lệ chưa được xử lý) đều được chuẩn hóa về cùng một cấu trúc JSON, giúp phía giao diện chỉ cần một bộ xử lý lỗi tập trung.

*Quản lý vòng đời tác vụ nền và truyền ngữ cảnh giám sát:* Do vòng lặp sự kiện bất đồng bộ chỉ duy trì tham chiếu yếu (weak reference), hệ thống lưu giữ mọi tác vụ nền trong một tập tham chiếu mạnh (strong reference) để tránh bị bộ thu gom rác thu hồi sớm. Đồng thời, hàm `run_in_executor` tùy chỉnh tự động sao chép `contextvars` nhằm bảo toàn và truyền trọn vẹn ngữ cảnh dấu vết (trace context) của OpenTelemetry sang luồng huấn luyện.

*Thứ tự khởi động:* `main.py` chạy migration Alembic *trước* uvicorn. Vòng đời ứng dụng thực hiện theo thứ tự: kiểm tra dịch vụ chỉ chạy một tiến trình; nạp cấu hình (ngoài môi trường phát triển, thiếu giá trị bắt buộc hoặc dùng bí mật phát triển công khai thì dừng ngay); khởi tạo OpenTelemetry; tạo ba bucket; khởi động bộ ghi sự kiện; nạp thiết lập bật/tắt plugin; bảo đảm có tài khoản quản trị; thực thi thủ tục phục hồi *trước* khi bất kỳ kênh nào nhận việc; khởi động dispatcher và các reaper.

*Đoạn mã tiêu biểu: điều kiện giữ lại một lần chạy cho máy huấn luyện từ xa* (`jobs/queue.py`, đã rút gọn). Toàn bộ quy tắc định tuyến là một biểu thức SQL nằm trong câu lệnh nhận việc của máy chủ; hệ thống không có bộ lập lịch riêng.

```python
def _not_deferred_to_worker():
    idle_worker = exists(select(TrainingWorker.id).where(
        TrainingWorker.enabled,
        TrainingWorker.revoked_at.is_(None),
        TrainingWorker.last_seen_at > now() - seconds(worker_online_seconds),      # 30 s
        TrainingWorker.info["backends"].has_key(run.backend),
        ~exists().where(other.worker_id == TrainingWorker.id, other.status == "running"),
    ))
    waiting_for_worker = and_(
        _worker_can_take_model(remote_custom_backends()),   # không cần bí mật nào
        run.created_at > now() - seconds(remote_claim_grace_seconds),               # 20 s
        idle_worker,
    )
    return ~waiting_for_worker
```

=== Triển khai và vận hành

*Môi trường phát triển:* Hệ thống được khởi chạy bằng một lệnh (`aspire run`): AppHost khai báo PostgreSQL 18 (có ổ đĩa dữ liệu), RustFS với ba bucket, dịch vụ Python (chạy trực tiếp trên máy để dùng GPU, `/health` làm endpoint kiểm tra trạng thái hoạt động (health check)), ứng dụng Vite và proxy YARP đặt cả hai dưới cùng một origin. AppHost từ chối khởi động nếu thiếu `JWT_SECRET` và đặt `ENVIRONMENT=development` cho dịch vụ, vì đây là môi trường phát triển cục bộ.

*Triển khai sản xuất:* Thư mục `deploy/` triển khai hệ thống trên một máy chủ bằng Docker Compose với bốn dịch vụ: PostgreSQL 18, RustFS, dịch vụ backend (đúng một bản) và máy chủ web Caddy; chỉ Caddy mở cổng ra ngoài. Caddy tự xin chứng chỉ TLS, phục vụ giao diện đã build, chuyển tiếp `/api` (không đệm, để luồng SSE đến ngay) và đưa kho đối tượng ra một tên miền con riêng, vì trình duyệt tải tệp, xem ảnh thu nhỏ và tải mô hình lên trực tiếp qua URL có chữ ký tạm thời; do RustFS không gửi tiêu đề CORS, Caddy thêm các tiêu đề này cho đúng origin của ứng dụng. Tên miền thứ ba phục vụ các ứng dụng được chia sẻ: Caddy đọc trực tiếp các thư mục ứng dụng đã giải nén trong volume `published-apps` (gắn chung với dịch vụ, ở chế độ chỉ đọc) và chỉ chuyển tiếp cho dịch vụ những yêu cầu chưa có thư mục tương ứng, tức lần mở đầu tiên hoặc đường dẫn không còn được chia sẻ. `server/Dockerfile` tạo hai image từ cùng một nền, `api` và `worker`, đều chạy dưới một tài khoản không có quyền quản trị; image `api` dùng `/ready` làm kiểm tra trạng thái và chỉ khi nó đạt thì Caddy mới khởi động. Khi có GPU NVIDIA, tệp ghi đè `docker-compose.gpu.yml` cấp GPU cho dịch vụ. Tập lệnh sao lưu ghi bản `pg_dump` trước rồi mới sao chép ba bucket (đối tượng thêm vào sau bản dump chỉ là tệp thừa, không bao giờ thành tham chiếu thiếu); tập lệnh khôi phục và kiểm tra khói đi kèm. Mức độ đã kiểm chứng được nêu ở @sec:verification.

*Triển khai máy huấn luyện từ xa:* Trên máy có GPU, người vận hành khởi chạy tiến trình `python -m omnitrain.worker` (hoặc container từ image Docker tạo bằng `docker build -f server/Dockerfile --target worker .`) kèm địa chỉ API, token xác thực và khóa truy cập vào cùng kho lưu trữ đối tượng với máy chủ. Do tệp bản chụp lưu trữ URI tuyệt đối, hai phía bắt buộc *dùng chung* các bucket lưu trữ; khi triển khai RustFS cục bộ, quản trị viên cần cấp quyền truy cập mạng cho máy huấn luyện từ xa thông qua đường hầm mạng (tunnel) hoặc VPN. Phần mềm của máy chủ và máy huấn luyện từ xa cần được đóng gói từ cùng một commit. Nếu phiên bản giao thức không khớp, máy chủ từ chối yêu cầu nhận việc của máy huấn luyện từ xa. Hướng dẫn từng bước nằm ở @app:install.

#tbl(
  [Các biến môi trường chính],
  (6.6cm, 1fr),
  ([Biến], [Ý nghĩa]),
  (
    [`CTU_OMNITRAIN_DB_URI`],
    [Chuỗi kết nối PostgreSQL.],
    [`S3_ENDPOINT`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`],
    [Kho đối tượng (máy chủ và máy huấn luyện từ xa).],
    [`S3_PUBLIC_ENDPOINT`],
    [Địa chỉ mà *trình duyệt* truy cập kho, dùng khi ký URL.],
    [`JWT_SECRET`],
    [Khóa ký token truy cập; bắt buộc.],
    [`OMNITRAIN_SECRETS_KEY`],
    [Khóa mã hóa token dịch vụ ngoài; nếu thiếu thì dẫn xuất từ `JWT_SECRET`.],
    [`OMNITRAIN_ADMIN_EMAIL`, `OMNITRAIN_ADMIN_PASSWORD`],
    [Tài khoản quản trị tạo sẵn lúc khởi động đầu tiên.],
    [`OMNITRAIN_ADMIN_EMAILS`],
    [Email được nâng thành quản trị viên khi đăng ký hoặc đăng nhập.],
    [`ALLOWED_ORIGINS`, `COOKIE_SECURE`],
    [Các origin bổ sung được phép gọi API (CORS); ghi đè cờ `Secure` của cookie.],
    [`ENVIRONMENT`],
    [Chỉ giá trị `development` cho phép dùng các giá trị mặc định cho phát triển. Khi không đặt hoặc mang giá trị khác, phải khai báo tường minh cơ sở dữ liệu, S3 và `JWT_SECRET` (ít nhất 32 byte, không phải bí mật phát triển công khai), và cookie mang cờ `Secure`.],
    [`FORWARDED_ALLOW_IPS`],
    [Địa chỉ của proxy tin cậy khi đọc `X-Forwarded-For` (mặc định `127.0.0.1`). Giới hạn đăng nhập tính theo địa chỉ máy khách, nên một proxy không được liệt kê khiến mọi người dùng chung một hạn mức.],
    [`INFERENCE_MODEL_CACHE_SIZE`, `INFERENCE_TIMEOUT_SECONDS`, `MAX_CUSTOM_MODEL_BYTES`],
    [Bộ nhớ đệm mô hình, thời hạn suy luận, giới hạn mô hình riêng.],
    [`OMNITRAIN_ROLE`],
    [`server` (mặc định) hoặc `worker`; ở vai trò `worker` cấu hình cơ sở dữ liệu và khóa ký không bắt buộc.],
    [`OMNITRAIN_API_URL`, `OMNITRAIN_WORKER_TOKEN`],
    [Chỉ ở máy huấn luyện từ xa: địa chỉ API và token `thwk_...`.],
    [`OMNITRAIN_WORKER_POLL_SECONDS`, `OMNITRAIN_WORKER_FLUSH_SECONDS`],
    [Chỉ ở máy huấn luyện từ xa: chu kỳ gửi yêu cầu nhận việc (3 giây) và gửi chỉ số (5 giây).],
    [`TEMP_DIR`, `PORT`],
    [Thư mục tạm, cổng.],
  ),
) <tab:env>

#landscape[
=== Truy vết từ yêu cầu tới mã nguồn <sec:traceability>

@tab:trace chỉ ra thành phần nào đáp ứng nhóm yêu cầu nào của @ch:requirements. Cột "Kiểm thử" liệt kê tệp kiểm thử chính (lược bỏ tiền tố `test_`); kết quả kiểm thử chi tiết được trình bày tại @ch:evaluation.

#[
  #show raw: set text(size: 10pt)
  #tbl(
    [Truy vết từ yêu cầu tới mã nguồn, giao diện và kiểm thử],
    (2.8cm, 1fr, 5.6cm, 5.4cm, 2.3cm),
    ([Yêu cầu], [Mã (`server/omnitrain/`)], [Giao diện (`web/`)], [Kiểm thử], [Thiết kế]),
    (
      [`AUTH-01..08`],
      [`api/routers/auth.py`, `auth/`, `api/deps.py`, `services/bootstrap_admin.py`],
      [`pages/AuthPage`, `lib/auth`],
      [`auth`, `bootstrap_admin`],
      [@sec:fn-auth],
      [`KEY-01..04`],
      [`api/routers/api_keys.py`, `auth/api_keys.py`, `auth/rate_limit.py`],
      [`pages/ApiKeysPage`],
      [`auth`, `routes_serving`],
      [@sec:fn-auth],
      [`INTG-01..03`],
      [`api/routers/integrations.py`, `services/integrations.py`, `services/secrets.py`],
      [`pages/SettingsPage`, `components/settings/`],
      [`huggingface_integration`],
      [@sec:fn-byom],
      [`PROJ-01..04`],
      [`api/routers/projects.py`, `services/cleanup.py`, `tasks/`, `domain/task_registry.py`],
      [`pages/DashboardPage`, `pages/ProjectPage`, `CreateProjectModal`],
      [`routes_projects`, `cleanup`, `task_registry`],
      [@sec:fn-project],
      [`DATA-01..09`],
      [`api/routers/datasets/`, `services/storage.py`, `services/datasets.py`, `services/thumbnails.py`, `domain/video.py`],
      [`pages/DataPage`, `components/dataset/AddDataPanel`, `FileImport`, `ReviewTable`, `CommitBar`, `UploadTray`, `YoloImporter`; `lib/upload/`],
      [`routes_datasets`, `video`, `routes_boxes`],
      [@sec:fn-upload],
      [`LBL-01..08`],
      [`api/routers/classes.py`, `api/routers/datasets/`, `domain/boxes.py`, `services/datasets.py`, `services/item_filter.py`],
      [`components/classes/`, `components/dataset/items/BoxCanvas`, `components/dataset/items/BoxLabelling`, `components/dataset/items/GroundTruthEditor`],
      [`routes_classes`, `boxes`, `routes_boxes`, `routes_dataset_ops`],
      [@sec:fn-classes],
      [`DRAFT-01..05`],
      [`api/routers/datasets/`, `services/item_filter.py`, `services/dataset_views.py`],
      [`components/dataset/ItemsFilterBar`, `components/dataset/AutoSplitForm`, `components/dataset/DatasetHealthPanel`],
      [`routes_dataset_ops`],
      [@sec:fn-draft],
      [`SNAP-01..11`],
      [`services/snapshot.py`, `services/preprocessing.py`, `services/augmentation.py`, `services/derived_items.py`, `plugins/preprocessing/`, `plugins/augmentation/`, `api/routers/dataset_export.py`, `jobs/dataset_export.py`, `plugins/dataset_export/`],
      [`pages/Snapshot*Page`, `components/dataset/*ConfigForm`, `components/dataset/SnapshotExportPanel`],
      [`snapshot*`, `preprocessing`, `augmentation`, `video_ops`, `dataset_export_formats`, `jobs_dataset_export`, `routes_dataset_export`],
      [@sec:fn-snapshot],
      [`TRAIN-01..15`],
      [`api/routers/training.py`, `api/routers/sweeps.py`, `services/training.py`, `services/sweep.py`, `sweep_strategies/`, `plugins/backends/`, `jobs/queue.py`, `jobs/dispatcher.py`, `jobs/run_core.py`, `jobs/train.py`, `jobs/recovery.py`, `jobs/reapers.py`],
      [`pages/training/NewTrainingPage`, `components/training/CreateRunPanel`, `components/training/CreateSweepPanel`, `components/training/ModelPicker`],
      [`routes_training`, `jobs_*`, `sweep`, `sweep_strategies`, `pytorch_*`, `sklearn_backend`, `sklearn_unsupervised`, `llm_backend`, `yolo_*`, `video_backend`],
      [@sec:fn-train],
      [`WORK-01..07`],
      [`api/routers/worker.py`, `api/routers/admin/workers.py`, `jobs/queue.py`, `worker/`, `schemas/worker.py`],
      [`pages/admin/WorkersPage`],
      [`jobs_remote`, `routes_worker`, `worker_*`, `routes_admin_workers`],
      [@sec:architecture],
      [`EVAL-01..08`],
      [`events/`, `domain/evaluate.py`, `services/evaluation_score.py`, `scoring/`, `plugins/backends/*/evaluate.py`],
      [`hooks/useRunEvents`, `lib/runScore`, `pages/training/RunLivePage`, `pages/training/RunEvaluationPage`, `pages/training/RunComparePage`, `lib/runScore`],
      [`events`, `routes_sse`, `evaluate`, `evaluation_score`],
      [@sec:fn-eval],
      [`INFER-01..08`],
      [`api/routers/inference.py`, `api/routers/api_v1.py`, `services/inference.py`, `domain/predict.py`, `services/model_cache.py`, `plugins/preprocessing/replay.py`],
      [`pages/training/RunTryPage`, `components/training/PreprocessingReplayNote`, `components/training/RunInferencePanel`],
      [`inference`, `predict`, `model_cache`, `routes_serving`, `preprocessing_replay`],
      [@sec:fn-infer],
      [`EXP-01..11`],
      [`api/routers/export.py`, `api/routers/hosted_apps.py`, `services/published_apps.py`, `plugins/export/`, `jobs/export.py`, `plugins/backends/*/artifacts.py`, `plugins/backends/*/manifest.py`],
      [`pages/training/RunExportPage`, `components/training/RunExportPanel`, `components/training/RunShareAppPanel`],
      [`export*`, `jobs_export`, `published_apps`, `yolo_manifest`, `export_*_clients`, `export_unsupervised`, `zipstream`, `client_bundles`],
      [@sec:fn-export],
      [`BYOM-01..09`],
      [`api/routers/models.py`, `services/model_catalog.py`, `services/custom_models.py`, `services/custom_model_ops.py`, `services/run_models.py`, `jobs/validate_model.py`, `plugins/model_sources/`],
      [`pages/ImportedModelsPage`, `components/models/`],
      [`custom_models`, `custom_model_files`, `model_sources`, `video_hf`, `pytorch_custom*`],
      [@sec:fn-byom],
      [`ADMIN-01..08`],
      [`api/routers/admin/`, `services/plugin_settings.py`, `api/deps.py`],
      [`pages/admin/`, `components/admin/PluginTable`],
      [`routes_admin*`, `plugin_settings`],
      [@sec:fn-admin],
      [`PERF-*`],
      [`jobs/dispatcher.py`, `core/executors.py`, `services/inference.py`, `services/model_cache.py`, `events/`],
      [-],
      [`jobs_lifecycle`, `inference`],
      [@sec:arch-rationale],
      [`SEC-*`],
      [`auth/`, `api/deps.py`, `services/custom_models.py`, `services/secrets.py`, `api/errors.py`],
      [`lib/safeRedirect`],
      [`auth`, `custom_model_files`, `huggingface_integration`],
      [@sec:arch-rationale],
    ),
  ) <tab:trace>
]

Truy vết từ *nguyên lý* tới các trường hợp kiểm thử nằm ở @tab:principles và @tab:test-model.
]
