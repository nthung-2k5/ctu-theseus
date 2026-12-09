#import "../template/lib.typ": *
#import "../meta.typ": meta

= Hướng dẫn cài đặt và sử dụng <app:install>

== Yêu cầu hệ thống

- Máy tính có GPU NVIDIA để huấn luyện với tốc độ chấp nhận được (CPU vẫn chạy được nhưng chậm), hoặc một máy huấn luyện từ xa có GPU.
- Phần mềm khi phát triển: Docker; Bun (https://bun.sh); `uv` (https://docs.astral.sh/uv/); Aspire CLI (https://aspire.dev); Python 3.12 (do `uv` quản lý). Triển khai chính thức chỉ cần Docker Engine cùng Docker Compose.
- Cần kết nối đến Hugging Face Hub khi nhập mô hình từ Hub hoặc khi backend tải trọng số có sẵn lần đầu.

== Cài đặt máy chủ

```bash
cp .env.example .env       # rồi đặt JWT_SECRET (AppHost từ chối khởi động nếu thiếu)
bun install                # gốc và web/ là hai bản cài đặt Bun riêng; server/ dùng uv
cd web && bun install && cd ..
aspire run
```

Khóa ký token tạo bằng `openssl rand -base64 32` và không bao giờ được đưa vào Git. Các biến khác trong `.env.example` có giá trị mặc định cho phát triển; các mặc định này chỉ có hiệu lực khi `ENVIRONMENT=development` (AppHost đặt sẵn; khi chạy riêng dịch vụ phải tự đặt). Với mọi giá trị khác, kể cả khi không đặt, dịch vụ yêu cầu khai báo tường minh và từ chối các bí mật phát triển công khai (@tab:env).

Lệnh `aspire run` khởi động PostgreSQL 18, RustFS, dịch vụ Python, máy chủ Vite và proxy YARP, và mở bảng điều khiển Aspire; địa chỉ của ứng dụng xem trong bảng điều khiển. Cơ sở dữ liệu cần PostgreSQL 18.

*Tài khoản quản trị:* Ở lần khởi động đầu tiên, nếu chưa có quản trị viên nào, hệ thống tạo sẵn một tài khoản. Ở môi trường phát triển: email `admin@omnitrain.local`, mật khẩu `admin12345` (đổi ngay nếu máy không chỉ dùng cục bộ). Ở mọi môi trường khác phải đặt `OMNITRAIN_ADMIN_EMAIL` và `OMNITRAIN_ADMIN_PASSWORD`; nếu thiếu mật khẩu thì không có tài khoản nào được tạo. Khi người dùng đăng ký hoặc đăng nhập, hệ thống cấp quyền quản trị cho tài khoản có địa chỉ email trong `OMNITRAIN_ADMIN_EMAILS`.

Khởi chạy riêng dịch vụ phía máy chủ (cần PostgreSQL 18 và kho tương thích S3):

```bash
cd server
uv sync
uv run python main.py      # chạy migration Alembic rồi phục vụ ở $PORT (mặc định 8000)
```

Không chạy với `--reload`, gunicorn hay nhiều worker: dịch vụ từ chối khởi động.

== Triển khai chính thức bằng Docker Compose

Cần một máy Linux có Docker Engine 26 trở lên cùng Docker Compose v2, hai tên miền cùng trỏ về máy đó (một cho ứng dụng, một cho kho đối tượng) và cổng 80, 443 mở ra Internet để Caddy xin chứng chỉ. Image của dịch vụ nặng vài gigabyte (PyTorch cùng thư viện CUDA).

```bash
cd deploy
cp .env.example .env       # tên miền, mật khẩu, khóa
docker compose -f docker-compose.prod.yml up -d --build
# có GPU NVIDIA: thêm -f docker-compose.gpu.yml
docker compose -f docker-compose.prod.yml ps   # chờ api "healthy"
./scripts/smoke.sh                             # smoke test
./scripts/backup.sh /srv/backups               # sao lưu
./scripts/restore.sh /srv/backups/<thời điểm>  # thay cơ sở dữ liệu
```

Ba quy tắc không được phá: chỉ một bản dịch vụ `api` (không nhân bản, không đặt `WEB_CONCURRENCY`); giữ nguyên tên ba bucket `theseus-*` vì bản chụp lưu địa chỉ đầy đủ tới chúng; giữ `JWT_SECRET` và `OMNITRAIN_SECRETS_KEY` ở nơi an toàn ngoài máy chủ (chúng không nằm trong bản sao lưu). Muốn thử trên một máy không có tên miền công khai, đặt hai tên miền `*.localhost` và `OMNITRAIN_TLS=tls internal` trong `.env`; trình duyệt sẽ cảnh báo chứng chỉ tự ký, cần chấp nhận cho *cả hai* tên miền. Hướng dẫn đầy đủ ở `deploy/README.md`. Cách triển khai này được viết và chạy thử trong khuôn khổ luận văn bằng Docker Desktop với tên miền `*.localhost` (@sec:verification); chưa được triển khai trên máy chủ thật.

== Cài đặt máy huấn luyện từ xa (tùy chọn)

+ Trên giao diện, vào *Admin > Workers*, đăng ký một máy và sao chép token `thwk_...` (chỉ hiển thị một lần).
+ Trên máy có GPU, lấy cùng commit của kho mã với máy chủ, rồi:

```bash
cd server && uv sync
export OMNITRAIN_API_URL=https://dia-chi-may-chu     # địa chỉ của proxy
export OMNITRAIN_WORKER_TOKEN=thwk_...
export S3_ENDPOINT=... S3_ACCESS_KEY=... S3_SECRET_KEY=...   # CÙNG kho với máy chủ
uv run python -m omnitrain.worker
```

Một cách khác là tạo Docker image bằng `docker build -f server/Dockerfile --target worker -t omnitrain-worker .` (chạy ở thư mục gốc của kho) rồi truyền các biến môi trường nêu trên. Máy huấn luyện từ xa chỉ mở kết nối đi ra. Kho đối tượng phải là cùng các bucket mà máy chủ dùng; với RustFS cục bộ, mở cổng của nó cho máy huấn luyện từ xa qua VPN hoặc đường hầm. Khi máy huấn luyện từ xa đang kết nối và chưa bận, máy chủ dành tác vụ mới cho máy đó trong tối đa 20 giây. Nếu hết thời hạn mà máy từ xa chưa nhận, máy chủ thực hiện tác vụ huấn luyện.

Lưu ý: phần này được viết theo mã và tài liệu của kho; trong khuôn khổ luận văn, image của máy huấn luyện từ xa đã được build thử nhưng máy huấn luyện từ xa chưa được chạy trên một máy vật lý thứ hai (@sec:not-verified).

== Hướng dẫn sử dụng

+ *Đăng nhập* (hoặc đăng ký) ở trang đầu.
+ *Tạo dự án:* "New project", chọn loại dữ liệu rồi tác vụ (ví dụ Image, Image Classification), nhập tên.
+ *Đưa dữ liệu vào* ở trang *Data*, nút "Add data". Với ảnh, âm thanh và video: thả tệp, thư mục có cấu trúc `lớp/train`, `lớp/validation`, `lớp/test`, hoặc tệp nén. Với văn bản: gõ hoặc nhập từ `.txt`, `.md`, `.csv`, `.tsv`, `.jsonl`. Với dữ liệu dạng bảng: nhập CSV và chọn cột mục tiêu (phân cụm không có cột mục tiêu; phát hiện bất thường thì cột này là tùy chọn). Với phát hiện đối tượng: "Import a YOLO dataset" để nhập ảnh kèm hộp bao. Xem lại bản xem trước rồi tải lên.
+ *Gán nhãn và kiểm tra* cũng ở trang *Data*: thẻ duyệt để lọc, gán lớp hàng loạt hoặc mở một mẫu để sửa nhãn (với phát hiện đối tượng: vẽ hộp trên ảnh, hoặc đánh dấu ảnh không có đối tượng); thẻ lớp để tạo và gộp lớp. Trong thẻ phân bố, người dùng có thể chia dữ liệu tự động và xem báo cáo tình trạng bộ dữ liệu. Khi chia tập, nên bật tùy chọn phân tầng theo lớp.
+ *Tạo bản chụp* ở trang *Snapshots*: đặt nhãn phiên bản; tùy chọn bật tiền xử lý và tăng cường; chờ trạng thái sẵn sàng. Muốn tải dữ liệu ra ngoài: mở bản chụp, chọn định dạng ở khung "Export dataset", bấm "Export" rồi tải gói về.
+ *Huấn luyện* ở trang *Training*: chọn bản chụp, mô hình nền (mô hình được chọn quyết định backend, nên không có bước chọn backend riêng) và siêu tham số rồi chạy; hoặc tạo một lượt quét. Mở lần chạy để xem chỉ số trực tiếp (thẻ *Metrics*) và báo cáo (thẻ *Evaluation*).
+ *Thử mô hình* ở thẻ *Try* của lần chạy đã thành công; hoặc gọi API bằng khóa (tạo ở *Settings > API access*):

```bash
curl -X POST "$HOST/api/v1/predict/$RUN_ID" \
     -H "Authorization: Bearer thsk_..." \
     -F 'fields={"text": "xin chào"}'          # tác vụ văn bản; tác vụ tệp dùng -F file=@anh.jpg
```

+ *Xuất hoặc chia sẻ mô hình* ở thẻ *Use & share* của lần chạy: chọn định dạng, tạo, tải gói về khi sẵn sàng; hoặc chia sẻ mô hình dưới dạng ứng dụng để có một đường dẫn công khai. Đọc `README.md` trong gói; chạy `verify` (với devkit và ứng dụng) để xác nhận kết quả khớp mẫu chuẩn.
+ *Mô hình riêng* ở trang *Imported models*: nhập từ Hugging Face Hub hoặc tải một tệp `.zip` chứa thư mục mô hình. Để dùng kho riêng tư, trước hết lưu token ở *Settings > Integrations*.
+ *Quản trị* (chỉ quản trị viên) ở `/admin`: người dùng, plugin và tác vụ, mô hình dùng chung, hàng đợi, máy huấn luyện.

== Các lệnh kiểm tra

```bash
cd web    && bun run generate                    # sinh máy khách Orval (cần trước tsc ở bản sao mới)
cd web    && bunx tsc --noEmit -p tsconfig.app.json
cd web    && bun run build                       # tsc -b và vite build
cd web    && bun run test                        # kiểm thử đơn vị giao diện
cd web    && OMNITRAIN_API_PROXY=http://127.0.0.1:8000 bun run e2e   # đầu-cuối (Playwright); cần bản build và một API đang chạy
cd server && uv run pytest                       # cần PostgreSQL 18 (TEST_DATABASE_URI)
cd server && uv run pytest -m clients tests/test_client_bundles.py   # biên dịch và chạy các máy khách xuất
cd server && uv run ruff check . && uv run ruff format --check .
bunx biome check .                               # từ thư mục gốc
cd server && uv run python scripts/export_schema.py --check   # hợp đồng API không lệch
```

Không chạy hai phiên `pytest` cùng lúc trên một cơ sở dữ liệu: mỗi phiên xóa và tạo lại cơ sở dữ liệu và ngắt các kết nối khác tới nó.

== Chạy lại các tập lệnh kiểm thử <sec:rerun-experiments>

Các tập lệnh của @sec:test-nocode, @sec:test-extension, @sec:test-model và @sec:test-nonfunctional nằm trong kho mã ở `docs/thesis/experiments/`. Mỗi tập lệnh gọi trực tiếp mã của nền tảng và ghi một tệp JSON vào `experiments/results/`, kèm mã commit của nền tảng và mã băm của tập lệnh. Biên dịch lại luận văn thì các bảng kết quả cập nhật theo các tệp mới. Tên tệp giữ ký hiệu cũ (`e1`, `e2a`, ...); bảng dưới cho biết tệp nào ứng với trường hợp kiểm thử nào.

```bash
cd docs/thesis/experiments
export PYTHONUTF8=1                       # bộ xuất ONNX của PyTorch in ký tự ngoài bảng mã mặc định của Windows
PY=../../../server/.venv/Scripts/python.exe   # Linux/macOS: ../../../server/.venv/bin/python
$PY e1_config_effort.py        # KD-02
$PY e1b_invalid_config.py      # KD-03
$PY baseline/e7_code_baseline.py  # KD-04, phần chương trình viết tay (vài phút, cần trọng số ResNet-50 của torchvision)
$PY e2a_reproducibility.py     # MH-01
$PY e5_end_to_end.py           # MH-02 và MH-03 (vài phút)
$PY e4b_plugin_registration.py # MR-01 (ba nhóm) và phép đếm phân tầng import
$PY extension/e4c_plugin_families.py  # MR-01 (sáu nhóm còn lại), MR-02
$PY e4_extension_footprint.py  # MR-03 (đọc lịch sử Git của kho mã)
# TL-01 đến TL-04 cần PostgreSQL 18. Cơ sở dữ liệu được đặt tên ở đây bị XÓA và tạo lại: không trỏ nó vào dữ liệu thật,
# và không dùng chung với một phiên pytest đang chạy.
export EXPERIMENT_DATABASE_URI=postgres://USER:PASS@127.0.0.1:55432/omnitrain_experiments
$PY e3a_claim_race.py && $PY e3b_event_order.py && $PY e3c_recovery.py && $PY e3d_process_kill.py
```

KD-04 (@sec:test-cases) chạy trên hệ thống thật nên cần một dịch vụ đang chạy (PostgreSQL, kho S3, `uv run python main.py`) và giao diện đã build phục vụ bằng `vite preview` với `OMNITRAIN_API_PROXY` trỏ tới dịch vụ. Dữ liệu gốc được tải về một thư mục riêng: `bank+marketing.zip` từ UCI, ba tệp parquet của `AI-Lab-Makerere/beans` và ba tệp parquet của `uitnlp/vietnamese_students_feedback` từ Hugging Face. Huấn luyện ResNet-18 và ResNet-50 mất vài phút đến hơn mười phút tùy máy.

```bash
cd docs/thesis/experiments/cases
export CASES=<thư mục làm việc>  BASE=http://localhost:4173  API=http://127.0.0.1:8000
# chia tập Bank, ghi các tệp CSV và thư mục ảnh vào $CASES/data
python -I prepare.py <thư mục dữ liệu gốc> $CASES/data
for c in bank vsfc beans; do
  $PY baseline.py $c $CASES/data $CASES/out/baseline/$c.json
done
# thao tác trên giao diện, ghi results/case_studies.json
(cd ../../../../web && bun run ../docs/thesis/experiments/cases/run.ts bank vsfc beans)
# chạy gói xuất ngoài nền tảng và so sánh
$PY compare.py $CASES bank beans vsfc
```

Tập lệnh `run.ts` đăng ký một tài khoản thử trên hệ thống cục bộ; giới hạn năm lần đăng ký mỗi giờ của dịch vụ nằm trong tiến trình, nên khởi động lại dịch vụ nếu chạy nhiều lần. Số thao tác lặp lại như cũ; thời gian và độ chính xác thay đổi nhẹ giữa các lần chạy vì thiết lập mặc định không đặt hạt giống ngẫu nhiên.

Kết quả của KD-02, KD-03 và MH-01 đến MH-03 lặp lại đúng như cũ trên cùng hệ điều hành và cùng phiên bản thư viện. Thời gian đo ở TL-01, cùng số sự kiện mất ở TL-04, thay đổi giữa các lần chạy; kết luận đạt hay không đạt không phụ thuộc vào các số cụ thể đó.

== Mở rộng hệ thống

- *Thêm tác vụ:* thêm một lớp con của `Task` vào `server/omnitrain/tasks/builtin/` (`id`, `label`, `modality`, `item_spec`, `annotation`, và `columns`, `output` nếu không phải tác vụ kế hoạch), khởi động lại, rồi sinh lại hợp đồng bằng `export_schema.py`. Không cần migration (`projects.task` là văn bản) hay sửa giao diện (bộ chọn có biểu tượng mặc định cho tác vụ lạ). Một *loại dữ liệu* hay *kiểu nhãn* mới thì còn cần một migration thêm giá trị vào kiểu liệt kê và các nơi dựa vào giá trị đó.
- *Thêm chỉ số đánh giá đại diện:* một lớp con của `HeadlineScore` trong `server/omnitrain/scoring/` (`id` là khóa trong khối `overall` của báo cáo, `label`, `higher_is_better`, `order`).
- *Thêm chiến lược quét:* một lớp con của `SweepStrategy` trong `server/omnitrain/sweep_strategies/` (`id`, `label`, `description`, `trials`); bộ chọn của giao diện đọc danh sách từ máy chủ.
- *Thêm nguồn mô hình riêng:* một lớp con của `ModelSource` trong `server/omnitrain/plugins/model_sources/`. Biểu mẫu nhập mô hình hiện chỉ hỗ trợ nhập mã kho trên Hub hoặc chọn tệp. Để người dùng chọn nguồn khác, người phát triển cần bổ sung biểu mẫu tương ứng.
- *Thêm định dạng xuất:* một mô-đun trong `server/omnitrain/plugins/export/formats/` với lớp con của `ExportFormat`; khởi động lại. Không cần migration hay sửa giao diện.
- *Thêm định dạng xuất bộ dữ liệu:* một lớp con của `DatasetExportFormat` trong `server/omnitrain/plugins/dataset_export/formats/` (`id`, `label`, `build`; `supports` nếu chỉ hợp với một số tác vụ); lớp chỉ quyết định bố cục và không đọc cơ sở dữ liệu.
- *Thêm thao tác tiền xử lý hoặc tăng cường:* một lớp con trong `plugins/preprocessing/ops/` hoặc `plugins/augmentation/ops/` (`id`, `label`, `modality`, mô hình `Params`, `apply`); hộp thoại tạo bản chụp tự tạo biểu mẫu. Một thao tác *tiền xử lý* có giá trị cần học mà không phải JSON thuần phải khai báo `state_to_json` và `state_from_json`, và thao tác phải được cài đặt thêm trong các máy khách sinh sẵn (`omnitrain_client.py` và các tệp `dataset_ops` của những ngôn ngữ phục vụ loại dữ liệu đó), nếu không máy khách sẽ từ chối gói; sau đó chạy `tests/test_export_dataset_ops.py` và `tests/test_export_dataset_ops_clients.py`.
- *Thêm backend huấn luyện:* một gói trong `server/omnitrain/plugins/backends/` với lớp con của `TrainerBackend`. Mô-đun cấp trên cùng không được import thư viện học máy nặng. `train` và `evaluate` chỉ được dùng kho đối tượng và các hàm gọi lại của ngữ cảnh, để chạy được trên máy huấn luyện từ xa. Danh sách lớp của mô hình đã nạp phải đọc từ tệp của chính mô hình.
