#import "../../template/lib.typ": *
#import "../../assets/figures/ch2.typ": *

== Kiến trúc hệ thống <sec:architecture>

=== Thiết kế kiến trúc

Cấu trúc triển khai đã được trình bày ở @fig:deploy; @fig:components cho thấy cấu trúc bên trong của dịch vụ phía sau. @tab:subsystems liệt kê các hệ thống con và trách nhiệm của từng hệ thống con.

#fig-components() <fig:components>

#tbl(
  [Các hệ thống con của dịch vụ phía sau và trách nhiệm],
  (3.4cm, 4cm, 1fr),
  ([Hệ thống con], [Gói mã], [Trách nhiệm]),
  (
    [Routers],
    [`omnitrain/api/routers/`, `schemas/`],
    [Nhận yêu cầu HTTP, kiểm tra dữ liệu vào/ra bằng mô hình Pydantic (các mô hình này đồng thời là hợp đồng OpenAPI), xác thực và kiểm tra quyền sở hữu thông qua cơ chế tiêm phụ thuộc (dependency injection) của FastAPI. Gồm cả `/api/worker` cho máy huấn luyện từ xa.],
    [Xác thực],
    [`omnitrain/auth/`, `deps.py`],
    [Băm mật khẩu, JWT, token làm mới được thay mới sau mỗi lần dùng, khóa API, token máy huấn luyện từ xa, giới hạn tốc độ, kiểm tra quyền quản trị và CSRF.],
    [Miền thuần],
    [`omnitrain/domain/`],
    [Logic không truy cập cơ sở dữ liệu hay HTTP: tra cứu bảng đăng ký tác vụ, luật hộp bao, nhãn theo từ, giải mã và kiểm tra video, báo cáo đánh giá (phân loại, hồi quy, gán nhãn theo từ, phân cụm, phát hiện bất thường), định dạng dự đoán, thống kê dạng bảng, đọc kích thước ảnh, tên tệp và thư mục an toàn khi xuất bộ dữ liệu. Cho phép kiểm thử đơn vị độc lập mà không cần hạ tầng phụ trợ.],
    [Dịch vụ],
    [`omnitrain/services/`],
    [Điều phối cơ sở dữ liệu và S3: xây dựng bản chụp, tiền xử lý, tăng cường, đưa lần huấn luyện và lượt quét vào hàng đợi, điểm đánh giá, suy luận, danh mục mô hình, mô hình riêng, kết nối dịch vụ ngoài và mã hóa bí mật, thiết lập bật/tắt plugin, lưu trữ.],
    [Lõi],
    [`omnitrain/core/`],
    [Chỉ phụ thuộc thư viện chuẩn: hằng dùng chung, lớp bảng đăng ký plugin (`Registry`), các nhóm luồng, telemetry (chỉ số và dấu vết thực thi), ghi dần tệp zip (`zipstream`).],
    [Công việc nền],
    [`omnitrain/jobs/`],
    [Hàng đợi trên các bảng nghiệp vụ, dispatcher với bốn kênh xử lý (huấn luyện, xuất mô hình, xuất bộ dữ liệu, kiểm tra mô hình), lõi huấn luyện không phụ thuộc cơ sở dữ liệu (`run_core`), hủy huấn luyện, phục hồi khi khởi động, các tác vụ định kỳ thu dọn công việc treo (reaper).],
    [Máy huấn luyện từ xa],
    [`omnitrain/worker/`],
    [Tiến trình riêng chạy trên máy khác: máy khách HTTP, vòng lặp nhận việc, bộ nhận chỉ số (metric sink), lấy mô hình riêng; gọi cùng `run_core` với kênh huấn luyện.],
    [Sự kiện],
    [`omnitrain/events/`],
    [Bộ ghi duy nhất của `run_events`, bus trong tiến trình, luồng SSE có phát lại.],
    [Plugin],
    [`tasks/`, `scoring/`, `sweep_strategies/`, `plugins/{backends, export, dataset_export, preprocessing, augmentation, model_sources}/`],
    [Chín nhóm plugin tự đăng ký; năm backend (`pytorch`, `sklearn`, `yolo`, `video`, `llm`) bọc các framework huấn luyện.],
    [Lưu trữ],
    [`services/storage.py`],
    [Khóa S3, tải lên/xuống, URL có chữ ký tạm thời, loại trùng theo mã băm, tải mô hình về thư mục tạm.],
    [Dữ liệu],
    [`omnitrain/db/`, `migrations/`],
    [Mô hình SQLAlchemy (26 bảng), kiểu liệt kê, 20 bản migration Alembic.],
  ),
) <tab:subsystems>

*Cách các hệ thống con phối hợp:* Lấy việc huấn luyện làm ví dụ (xem thêm @fig:seq-train): router nhận yêu cầu; dịch vụ huấn luyện gọi plugin backend để kiểm tra siêu tham số và biên dịch cấu hình, tải cấu hình lên S3, chèn một dòng `queued` vào `training_runs` rồi đánh thức kênh huấn luyện. Dispatcher (hoặc một máy huấn luyện từ xa, @fig:seq-remote) nhận dòng đó bằng một cập nhật có điều kiện và giao cho luồng huấn luyện. Luồng huấn luyện báo chỉ số cho bộ ghi sự kiện; bộ ghi này ghi sự kiện và cập nhật bảng tổng hợp chỉ số (metric projection) vào cơ sở dữ liệu trong cùng một giao dịch rồi mới đẩy sự kiện lên bus, và luồng SSE đang mở chuyển sự kiện đó đến trình duyệt. Khi kết nối lại, trình duyệt gửi mã sự kiện cuối cùng đã nhận. Máy chủ đọc các sự kiện tiếp theo từ cơ sở dữ liệu và gửi lại cho trình duyệt.

*Các kiến trúc khác đã xem xét:* Phương án tách thành hai dịch vụ (cổng giao tiếp Bun/Elysia và tiến trình Python nối bằng NATS JetStream) bị loại vì quy mô một máy chủ không cần khả năng mở rộng ngang mà phương án này mang lại, trong khi chi phí của nó là có thật: hai bản lược đồ, trạng thái bị chia giữa hàng đợi và cơ sở dữ liệu, và các tình huống mất đồng bộ trạng thái. Phương án dùng hệ thống hàng đợi bên ngoài như Celery hay RabbitMQ bị loại vì làm tăng một thành phần hạ tầng và tạo ra một nguồn dữ liệu gốc thứ hai. Phương án chạy mỗi công việc trong một container riêng cũng bị loại vì làm phức tạp việc dùng GPU của máy và không cần thiết ở quy mô một máy chủ. Lý do chi tiết được trình bày ở @tab:decisions.

=== Cấu trúc và hoạt động của các thành phần hệ thống <sec:arch-decomp>

==== Phân rã theo mô-đun

Dịch vụ phía sau được tổ chức theo chiều dọc quanh các khái niệm nghiệp vụ, mỗi khái niệm có router, mô hình dữ liệu và dịch vụ riêng, và theo chiều ngang thành các tầng (@sec:layers). Router nằm trong `api/routers/`; router dữ liệu là một gói gồm các mô-đun tải lên, liệt kê, nhãn, thao tác hàng loạt, chất lượng dữ liệu và phiên bản:

#tbl(
  [Các khái niệm nghiệp vụ và mô-đun phụ trách],
  (3.4cm, 3.6cm, 1fr),
  ([Khái niệm], [Router], [Dịch vụ chính]),
  (
    [Tài khoản, phiên],
    [`auth`, `api_keys`, `integrations`],
    [`auth/` (jwt, refresh, password, api_keys, rate_limit), `bootstrap_admin`, `integrations`, `secrets`],
    [Dự án, lớp],
    [`projects`, `classes`],
    [`datasets` (lớp, loại trùng), `cleanup`],
    [Dữ liệu, bản chụp],
    [`datasets/` (tải lên, liệt kê, nhãn, hàng loạt, chất lượng dữ liệu, phiên bản)],
    [`snapshot`, `preprocessing`, `augmentation`, `derived_items`, `item_filter`, `thumbnails`, `storage`; thuần: `domain/boxes`, `domain/video`],
    [Huấn luyện],
    [`training`, `sweeps`],
    [`training`, `sweep` (với `sweep_strategies/`), `evaluation_score` (với `scoring/`), `jobs/run_core`, `jobs/train`, `events/`; thuần: `domain/evaluate`],
    [Máy huấn luyện từ xa],
    [`worker`, `admin/workers`],
    [`jobs/queue` (quy tắc nhận việc), `run_evaluation_store`, `worker/` (tiến trình máy huấn luyện từ xa)],
    [Xuất bộ dữ liệu],
    [`dataset_export`],
    [`jobs/dataset_export`, `plugins/dataset_export/` (formats); thuần: `domain/dataset_export`, `core/zipstream`],
    [Suy luận],
    [`inference`, `api_v1`],
    [`inference`, `model_cache`; thuần: `domain/predict`],
    [Xuất mô hình],
    [`export`],
    [`export/` (bundle, formats), `jobs/export`],
    [Mô hình riêng],
    [`models`, `admin/models`],
    [`model_catalog`, `custom_models`, `custom_model_ops`, `run_models`, `jobs/validate_model`, `plugins/model_sources/` (hub, upload)],
    [Quản trị],
    [`admin/*`],
    [`plugin_settings`, `jobs/queue`, `reapers`],
  ),
)

Các thành phần mở rộng được của nền tảng (tác vụ, backend huấn luyện, định dạng xuất, thao tác tiền xử lý và tăng cường, ...) là plugin; cơ chế plugin, cách plugin xuất hiện trên giao diện và quy tắc phân tầng giữ cho plugin độc lập được trình bày riêng ở @sec:plugin-arch.

==== Các tương tác chính

Các sơ đồ tuần tự dưới đây mô tả năm tương tác quan trọng nhất của hệ thống, cả năm đều thuộc chuỗi từ dữ liệu đến mô hình được phục vụ. Đăng nhập và làm mới phiên, một tương tác chung của mọi ứng dụng web, được trình bày ở @sec:fn-summary.

*Tạo bản chụp* (@fig:seq-snapshot): Yêu cầu chỉ kiểm tra, sao chép phép chia tập rồi trả về mã 202; việc xây dựng chạy trong một tác vụ nền (asyncio task) được giữ bằng tham chiếu mạnh (vòng lặp sự kiện chỉ giữ tham chiếu yếu tới tác vụ). Khi khởi động, thủ tục phục hồi chuyển các bản chụp đang xây dựng dở sang trạng thái lỗi.

#fig-seq-snapshot() <fig:seq-snapshot>

*Huấn luyện* (@fig:seq-train): Điểm đáng chú ý là thứ tự: luồng SSE bắt đầu theo dõi bus *trước*, rồi đọc phần tồn đọng từ cơ sở dữ liệu, rồi mới phát trực tiếp và bỏ qua sự kiện đã gửi; làm ngược lại sẽ mất các sự kiện được commit giữa hai bước. Do event bus chỉ tiếp nhận sự kiện *sau khi* giao dịch đã xác nhận (commit), các bên theo dõi (subscriber) sẽ không bao giờ nhận được những sự kiện chưa tồn tại trong cơ chế phát lại (replay).

#fig-seq-train() <fig:seq-train>

*Huấn luyện trên máy huấn luyện từ xa* (@fig:seq-remote): Huấn luyện từ xa và huấn luyện cục bộ dùng chung lõi huấn luyện. Hai cách chỉ khác nhau ở thành phần gọi lõi và đường truyền sự kiện. Máy huấn luyện từ xa nhận việc bằng cùng câu lệnh cập nhật có điều kiện, đọc bản chụp và ghi kết quả trực tiếp trên kho lưu trữ đối tượng, đồng thời định kỳ gửi các lô chỉ số về API để API chuyển cho bộ ghi sự kiện tập trung. Phản hồi từ mỗi lượt báo cáo mang kèm trạng thái hiện tại (đã hủy hoặc đã kết thúc), giúp máy huấn luyện từ xa nhận tín hiệu dừng ở chu kỳ báo cáo kế tiếp mà không cần thiết lập kênh điều khiển chiều ngược lại.

#fig-seq-remote() <fig:seq-remote>

*Xuất mô hình* (@fig:seq-export): Toàn bộ vòng đời của một bản xuất được quản lý trên duy nhất một bản ghi: chuyển đổi mô hình sang định dạng trung gian nếu chưa tồn tại, sau đó tiến hành đóng gói. Mỗi công đoạn ghi kết quả vào khóa S3 đã xác định cho đầu ra tương ứng. Thao tác ghi có tính lũy đẳng (idempotent), nên hệ thống có thể đưa công việc trở lại hàng đợi khi khởi động lại hoặc thử lại sau lỗi mà vẫn thu được cùng trạng thái cuối.

#fig-seq-export() <fig:seq-export>

*Suy luận* (@fig:seq-infer): Suy luận được thực hiện trực tiếp, không qua hàng đợi nền: mỗi yêu cầu chiếm dụng một trong hai khe xử lý đồng thời (concurrency slot), nạp mô hình từ bộ nhớ đệm (hoặc tải từ S3 nếu chưa có), thực thi dự đoán trên một luồng riêng và trả về kết quả. Vì không thể cưỡng chế ngắt một luồng Python đang thực thi, khe xử lý chỉ được giải phóng khi luồng hoàn tất, ngay cả khi yêu cầu HTTP phía máy khách đã bị ngắt do quá thời hạn (timeout).

#fig-seq-infer() <fig:seq-infer>

==== Máy trạng thái của các thực thể có vòng đời

Các thực thể có vòng đời được quản lý bằng cập nhật có điều kiện trên cột trạng thái. Bốn sơ đồ trạng thái chính ở @fig:st-run, @fig:st-export, @fig:st-model và @fig:st-version; bản xuất bộ dữ liệu có vòng đời gọn hơn (`pending`, `assembling`, rồi `ready` hoặc `failed`) theo cùng nguyên tắc.

#fig-states-run() <fig:st-run>
#fig-states-export() <fig:st-export>
#fig-states-model() <fig:st-model>
#fig-states-version() <fig:st-version>

Chính sách phục hồi khác nhau theo loại công việc và là một quyết định thiết kế có chủ ý (@tab:recovery).

#tbl(
  [Chính sách xử lý lỗi và khởi động lại theo loại công việc],
  (3cm, 3.3cm, 3.8cm, 1fr),
  ([Công việc], [Khi khởi động lại], [Thử lại tự động], [Lý do]),
  (
    [Huấn luyện trên máy chủ],
    [`running` thành `failed`; `queued` giữ nguyên],
    [Không bao giờ],
    [Tự động chạy lại sẽ tốn thêm hàng giờ GPU; người dùng chủ động tạo lần chạy mới.],
    [Huấn luyện trên máy huấn luyện từ xa],
    [Không can thiệp],
    [Không bao giờ],
    [Máy huấn luyện từ xa vẫn hoạt động khi máy chủ khởi động lại; nếu máy ngừng hoạt động, reaper kiểm tra heartbeat (900 giây) sẽ đánh dấu lần chạy lỗi; khi máy bị thu hồi, lần chạy bị đánh dấu lỗi ngay.],
    [Xuất],
    [Trở về `pending` (hoặc `failed` nếu hết lượt)],
    [3 lần, cách nhau 30 giây],
    [Chuyển đổi và đóng gói ghi vào cùng khóa S3 nên chạy lại nhiều lần vẫn cho cùng kết quả.],
    [Xuất bộ dữ liệu],
    [`assembling` thành `pending` (hoặc `failed` nếu hết lượt)],
    [3 lần, cách nhau 30 giây; không thử lại khi thiếu đĩa hoặc không có dòng],
    [Gói được tạo lại từ bản chụp bất biến và ghi vào cùng khóa S3.],
    [Kiểm tra mô hình riêng],
    [`validating` thành `uploaded` (hoặc `failed`)],
    [3 lần, chỉ với lỗi bất ngờ],
    [Mỗi lần kiểm tra đều tải lại và kiểm tra từ đầu; mô hình không đạt yêu cầu thì không thử lại.],
    [Xây dựng bản chụp],
    [`building` thành `failed`],
    [Không],
    [Việc xây dựng chạy trong tiến trình dịch vụ và không thể tiếp tục sau khi bị ngắt.],
  ),
) <tab:recovery>

==== Bố cục lưu trữ đối tượng

Hệ thống dùng ba bucket S3, đánh địa chỉ theo nội dung ở những chỗ cần thiết (@tab:s3). Tên bucket mang tiền tố `theseus-` và được giữ cố định vì tệp Parquet của các bản chụp chứa URI tuyệt đối tới chúng:

#tbl(
  [Bố cục khóa trong kho đối tượng],
  (3.2cm, 6cm, 1fr),
  ([Bucket], [Khóa], [Nội dung]),
  (
    [`theseus-datasets`],
    [`pool/{projectId}/{hash[0:2]}/{hash}{ext}`],
    [Kho dữ liệu loại trùng theo SHA-256.],
    [],
    [`snapshots/{versionId}/dataset.parquet`, `manifest.json`],
    [Bản chụp bất biến và mô tả cột/lớp.],
    [],
    [`snapshots/{versionId}/preprocessed/...`, `augmented/...`],
    [Mẫu tiền xử lý và tăng cường của bản chụp (không thuộc kho chung).],
    [],
    [`snapshots/{versionId}/exports/{exportId}.zip`],
    [Bộ dữ liệu đã đóng gói để tải về; bị xóa cùng bản chụp.],
    [],
    [`thumbnails/{size}/{khóa gốc}.jpg`],
    [Ảnh thu nhỏ, tạo ở lần yêu cầu đầu tiên.],
    [`theseus-training`],
    [`{runId}/config.yaml`],
    [Cấu hình huấn luyện đã biên dịch của backend.],
    [],
    [`{runId}/results/...`],
    [Đầu ra của backend. PyTorch: trọng số và `names.json` (thứ tự lớp cùng thông số đầu vào của mô hình); scikit-learn: `model.skops` và `names.json`; YOLO: `model.safetensors`, `names.json` (kèm mã kiến trúc), `results.csv`; video: trọng số và `names.json` kèm định nghĩa lấy mẫu. Các tệp `names.json` là nguồn của danh sách lớp.],
    [],
    [`{runId}/evaluation/...`],
    [Báo cáo đánh giá và tệp dự đoán.],
    [`theseus-models`],
    [`{runId}/model.onnx`, `model.zip`],
    [Tệp mô hình đã chuyển đổi, dùng chung cho các định dạng.],
    [],
    [`{runId}/bundles/{exportId}.zip`],
    [Gói xuất đã đóng gói.],
    [],
    [`{runId}/expected.json`],
    [Mẫu chuẩn.],
    [],
    [`custom/{modelId}/bundle.zip`],
    [Mô hình riêng tải lên.],
  ),
) <tab:s3>

=== Cơ sở thiết kế <sec:arch-rationale>

Đối với người dùng, huấn luyện và xuất mô hình chỉ là một nút bấm và một thanh tiến độ; mục này trình bày phần hạ tầng bảo đảm trải nghiệm đó luôn đúng, ngay cả khi có tranh chấp hay khi tiến trình bị ngắt. Toàn bộ phần này dựa trên một quy tắc: mọi thay đổi trạng thái của một công việc là một phép cập nhật có điều kiện trên cột trạng thái của chính dòng mô tả công việc đó (lần huấn luyện, bản xuất mô hình hay bộ dữ liệu), và chỉ có một thành phần ghi sự kiện cho mọi lần huấn luyện. Từ quy tắc này có các hệ quả sau:

- *Trạng thái kết thúc là điểm dừng:* sự kiện đến sau khi lần chạy đã kết thúc bị bỏ qua.
- *Trạng thái kết thúc được ghi bền:* bên kết thúc một lần chạy chờ giao dịch được commit và thử lại khi cơ sở dữ liệu lỗi tạm thời, để một lần huấn luyện thành công không bị ghi thành lỗi chỉ vì mất một sự kiện; máy huấn luyện từ xa chỉ nhận phản hồi thành công sau khi trạng thái đã được ghi.
- *Phục hồi khi khởi động:* lần huấn luyện đang chạy trên máy chủ bị đánh dấu lỗi và không tự chạy lại (tránh tốn thêm hàng giờ GPU); bản xuất (mô hình, bộ dữ liệu) và kiểm tra mô hình được đưa trở lại hàng đợi vì làm lại không đổi kết quả; bản chụp đang xây dựng bị đánh dấu lỗi.
- *Máy huấn luyện từ xa chỉ báo cáo:* máy huấn luyện từ xa không kết nối cơ sở dữ liệu; tiến trình chính vẫn là nơi duy nhất đổi trạng thái.

Các trường hợp kiểm thử độ tin cậy TL-01 đến TL-04 (@sec:test-nonfunctional) kiểm tra các hệ quả này. Lý do của từng lựa chọn được trình bày dưới đây.

*Lý do chọn cột trạng thái làm khóa:* Hệ thống có nhiều bên cùng muốn đổi trạng thái của một dòng, gồm dispatcher, người dùng (khi hủy), reaper, thủ tục phục hồi khi khởi động và chính công việc đang chạy. Nếu mỗi bên đọc rồi ghi thì sẽ xảy ra tranh chấp (race condition); nếu dùng khóa advisory hay khóa phân tán thì phải thêm một cơ chế mới. Cập nhật có điều kiện (`UPDATE ... WHERE status = ... RETURNING`) giải quyết cả hai vấn đề bằng một phép toán mà PostgreSQL đã bảo đảm tính nguyên tử, và kết quả "không có dòng nào được cập nhật" là một kết quả có ý nghĩa chứ không phải lỗi. Đổi lại, mọi bộ xử lý phải an toàn khi chạy lại (idempotent), vì thủ tục phục hồi có thể đưa một việc đã làm dở trở lại hàng đợi.

*Lý do dùng chính các bảng nghiệp vụ làm hàng đợi:* Một bảng công việc riêng buộc phải ghi hai lần cho mỗi lần chuyển trạng thái và dẫn đến một kiểu lỗi có thật: dòng công việc đã báo lỗi trong khi dòng lần chạy vẫn báo "đang chạy". Với thiết kế hiện tại chỉ có một dòng. Việc nhận việc dùng `FOR UPDATE SKIP LOCKED` trong một câu lệnh `UPDATE ... RETURNING` và commit ngay, nên khóa dòng không bị giữ suốt vòng đời công việc (một giao dịch kéo dài nhiều giờ sẽ cản trở tiến trình thu dọn `VACUUM` của PostgreSQL và vượt ngưỡng thời gian thực thi câu lệnh (`statement_timeout`)); thay vào đó, cột `lease_expires_at` lưu thời hạn giữ việc.

*Lý do chỉ dùng một bộ ghi sự kiện:* Cột thứ tự tự tăng không đơn điệu theo thứ tự commit khi nhiều giao dịch ghi đồng thời (số 6 có thể được commit trước số 5). Nếu máy khách vừa nhận sự kiện có `id: 6` rồi mất kết nối, khi kết nối lại từ mốc 6, nó sẽ bỏ qua sự kiện số 5 dù sự kiện này được ghi nhận sau đó. Một bộ ghi duy nhất, nhận sự kiện từ mọi nguồn qua một hàng đợi, bảo đảm thứ tự commit trùng với thứ tự `seq`. Bộ ghi này cũng là nơi áp dụng mọi thay đổi trạng thái của lần huấn luyện với điều kiện "chưa ở trạng thái cuối", nên một sự kiện epoch đến muộn không thể đưa một lần chạy đã bị hủy trở lại trạng thái đang chạy.

*Lý do chọn một tiến trình, bốn kênh xử lý và các nhóm luồng riêng:* Một GPU chỉ phục vụ một lần huấn luyện tại một thời điểm, và việc nạp mô hình, bộ nhớ đệm mô hình, bộ giới hạn tốc độ và bus sự kiện đều giữ trạng thái trong bộ nhớ. Việc tách thành nhiều tiến trình sẽ buộc phải xây dựng lại cả bốn thành phần này bằng một cơ chế bên ngoài, trong khi quy mô mục tiêu (một máy chủ, một nhóm nhỏ) không cần điều đó. Ngoài ra, việc fork sau khi đã có ngữ cảnh CUDA không an toàn. Công việc nặng chạy trên các nhóm luồng riêng (huấn luyện: 1; xuất mô hình và xuất bộ dữ liệu dùng chung 2; kiểm tra mô hình: 1), vì một luồng huấn luyện kéo dài nhiều giờ không được chiếm nhóm luồng mặc định vốn phục vụ mọi lời gọi S3, đọc Parquet và băm mật khẩu của tiến trình. Việc *giành trước một khe xử lý của kênh rồi mới nhận việc* giúp tránh tình trạng bản ghi ở trạng thái `running` nhưng chưa từng được thực thi.

*Lý do tách lõi huấn luyện khỏi cơ sở dữ liệu và để máy huấn luyện từ xa tự lấy việc:* Hàm `run_core.execute` đảm nhiệm đúng phần "huấn luyện rồi đánh giá" và chỉ cần kho đối tượng cùng ba hàm gọi lại (báo chỉ số, heartbeat, kiểm tra hủy). Kênh huấn luyện cục bộ bao quanh hàm này bằng phần xử lý cơ sở dữ liệu, còn tiến trình máy huấn luyện từ xa bao quanh nó bằng các lời gọi HTTP. Hệ quả là một backend tuân thủ hợp đồng (chỉ dùng S3 và các hàm gọi lại) chạy được ở cả hai nơi mà không cần biết mình đang ở đâu. Máy huấn luyện từ xa *tự lấy* việc (pull) thay vì được máy chủ giao việc (push) vì ba lý do: máy chỉ cần kết nối ra ngoài (một máy thuê hoặc máy phòng thí nghiệm nằm sau NAT dùng được ngay); máy chủ không phải biết địa chỉ hay tình trạng của máy huấn luyện từ xa; và máy chủ không bao giờ phải gửi thông tin bí mật về lưu trữ. Đổi lại, cách làm này làm tăng độ trễ nhận việc (vài giây) và tạo ra khoảng chờ 20 giây khi có một máy huấn luyện từ xa đang rảnh nhưng chưa đến nhận việc.

*Lý do không gửi token tới máy huấn luyện từ xa:* Một mô hình riêng tư trên Hub cần token của chủ sở hữu. Việc gửi token đó sang một máy khác sẽ mở rộng phạm vi tin cậy ra ngoài máy chủ, nên các lần chạy như vậy luôn được huấn luyện tại máy chủ. Tương tự, một backend chỉ được giao lần chạy dùng mô hình riêng cho máy huấn luyện từ xa nếu mô hình *sau huấn luyện* có tính độc lập hoàn toàn (self-contained - không đọc lại tệp của mô hình nền theo đường dẫn), vì đường dẫn trên máy huấn luyện từ xa khác với đường dẫn trên máy chủ; backend video, PyTorch và mô hình ngôn ngữ đáp ứng điều kiện này vì mô hình tinh chỉnh của chúng được lưu thành thư mục Hugging Face tự chứa; YOLO và scikit-learn không nhận mô hình riêng.

*Lý do suy luận không phải là công việc nền:* Một lần dự đoán diễn ra nhanh, kết quả được trả về trực tiếp trong phản hồi của yêu cầu, và không có dữ liệu nào cần lưu hay thăm dò. Việc biến suy luận thành công việc nền sẽ thêm một vòng đời, một bảng và một vòng thăm dò mà không đem lại lợi ích. Đổi lại, nếu hệ thống khởi động lại giữa chừng thì yêu cầu đó bị mất (máy khách phải thử lại) và không có cơ chế thử lại tự động; bù lại, hợp đồng rất đơn giản: `200`, `503` hoặc `504`.

*Lý do dùng một ngoại lệ riêng để hủy:* `KeyboardInterrupt` là một `BaseException` mà uvicorn coi là tín hiệu tắt máy chủ, nên việc phát sinh nó trong tiến trình API có thể làm dừng cả máy chủ chỉ vì một lần chạy bị hủy. Các vòng huấn luyện của backend không bọc `except Exception` quanh lời gọi kiểm tra hủy, nên một ngoại lệ thông thường (`TrainingAborted`) thoát ra khỏi vòng lặp mà không để lại trạng thái không nhất quán. Ý định hủy được ghi bền vào cơ sở dữ liệu *trước*, rồi mới đặt cờ trong bộ nhớ; còn công việc đang chạy thì đăng ký cờ *trước* rồi mới đọc cờ trong cơ sở dữ liệu. Dù hai chuỗi thao tác này đan xen theo thứ tự nào, công việc vẫn nhận được lệnh hủy. Việc hủy được kiểm tra sau mỗi lô dữ liệu trong vòng huấn luyện của PyTorch, YOLO và video; scikit-learn chỉ kiểm tra trước và sau lần fit duy nhất vì thư viện không cho ngắt một lần fit đang chạy.

*Các đánh đổi và giới hạn thiết kế đã chấp nhận:* Kiến trúc hiện tại chấp nhận năm đánh đổi kỹ thuật có chủ đích. Thứ nhất, hệ thống không lưu trữ nhật ký stdout/stderr của quá trình huấn luyện nhằm giảm độ phức tạp vận hành và ngăn ngừa rủi ro rò rỉ dữ liệu nhạy cảm, đổi lại việc gỡ lỗi trực tiếp từ giao diện web bị hạn chế. Thứ hai, do thư viện scikit-learn không hỗ trợ ngắt giữa chừng quá trình huấn luyện (`fit`), yêu cầu hủy chỉ có hiệu lực sau khi lượt huấn luyện hoàn tất. Thứ ba, một lần huấn luyện bị treo hoàn toàn sẽ tiếp tục chiếm dụng kênh huấn luyện vì không thể cưỡng chế kết thúc một luồng Python đang thực thi. Thứ tư, việc lưu giữ trạng thái vận hành trên bộ nhớ (in-memory) khiến dịch vụ không thể nhân bản thành nhiều thực thể song song (năng lực tính toán chỉ mở rộng ở khâu huấn luyện thông qua máy huấn luyện từ xa). Cuối cùng, máy huấn luyện từ xa bắt buộc phải truy cập cùng kho lưu trữ đối tượng với máy chủ và dùng đúng cùng phiên bản giao thức.
