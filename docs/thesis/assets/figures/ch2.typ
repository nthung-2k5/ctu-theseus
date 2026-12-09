// Diagrams of Chapter 5 (design). One function per figure.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../../template/helpers.typ": *

#let _fig(body, caption) = figure(
  {
    set par(justify: false, first-line-indent: 0pt)
    // Code in a diagram matches its text (7.5 to 9pt); the body text's 10.5pt would outgrow the boxes.
    show raw: set text(size: 8pt)
    body
  },
  caption: caption,
  kind: image,
  supplement: "Hình",
)

#let _c(pos, body, name: none, fill: luma(246), w: auto, stroke: 0.7pt) = node(
  pos,
  align(center, text(size: 9pt, body)),
  name: name,
  fill: fill,
  stroke: stroke,
  shape: fletcher.shapes.rect,
  corner-radius: 4pt,
  inset: 6pt,
  width: w,
)

// -- Architecture ---------------------------------------------------------------------------------

/// The internal structure of the single backend process.
#let fig-components() = _fig(
  diagram(
    spacing: (1.1cm, 1.0cm),
    edge-stroke: 0.7pt,
    mark-scale: 85%,
    _c(
      (0, 0),
      [*Routers* \ `/api`, `/api/v1`, \ `/api/admin`, `/api/worker` \ (kiểm tra vào/ra bằng Pydantic)],
      name: <routers>,
      fill: rgb("#e6eefb"),
      w: 3.9cm,
    ),
    _c(
      (-1, 1),
      [*Xác thực* \ JWT, token làm mới, \ khóa API, token máy huấn luyện từ xa, \ giới hạn tốc độ],
      name: <auth>,
      fill: rgb("#fde8d8"),
      w: 3.6cm,
    ),
    _c(
      (0, 1),
      [*Dịch vụ* (dùng `domain/` thuần) \ snapshot, training, sweep, \ inference, model_catalog, \ custom_models],
      name: <services>,
      fill: rgb("#e4f4e4"),
      w: 3.9cm,
    ),
    _c(
      (1, 1),
      [*Sự kiện* \ bộ ghi duy nhất, \ bus trong tiến trình, \ luồng SSE],
      name: <events>,
      fill: rgb("#fff4d6"),
      w: 3.4cm,
    ),
    _c(
      (-1, 2),
      [*Đăng ký plugin (9 họ)* \ tác vụ, backend, \ xuất mô hình, \ xuất dữ liệu, \ tiền xử lý, tăng cường, \ nguồn mô hình, \ điểm tiêu đề, \ chiến lược quét],
      name: <plugins>,
      fill: rgb("#f0e6f8"),
      w: 3.6cm,
    ),
    _c(
      (0, 2),
      [*Công việc nền* \ dispatcher, bốn kênh: \ train, export, \ dataset_export, validate; \ lõi huấn luyện `run_core`; \ reapers, recovery],
      name: <jobs>,
      fill: rgb("#e4f4e4"),
      w: 3.9cm,
    ),
    _c((1, 2), [*Lưu trữ* \ boto3, s3fs \ (ba bucket)], name: <storage>, fill: luma(240), w: 3.4cm),
    _c(
      (-1, 3),
      [*PyTorch / scikit-learn / Ultralytics \ torchvision / ONNX* (nạp trễ - lazy loading)],
      name: <ml>,
      fill: luma(232),
      w: 3.6cm,
    ),
    _c((0, 3), [*PostgreSQL 18* \ SQLAlchemy bất đồng bộ], name: <pg>, fill: rgb("#f0e6f8"), w: 3.9cm),
    _c((1, 3), [*RustFS (S3)*], name: <s3>, fill: rgb("#f0e6f8"), w: 3.4cm),
    edge(<routers>, <auth>, "->"),
    edge(<routers>, <services>, "->"),
    edge(<routers>, <events>, "->"),
    edge(<services>, <plugins>, "->"),
    edge(<services>, <jobs>, "->", label: text(size: 8pt)[xếp việc], label-side: right),
    edge(<services>, <storage>, "->"),
    edge(<jobs>, <plugins>, "->"),
    edge(<jobs>, <events>, "->", label: text(size: 8pt)[trạng thái, \ chỉ số], label-side: right, label-pos: 80%, label-sep: -1pt),
    edge(<jobs>, <storage>, "->"),
    edge(<plugins>, <ml>, "->"),
    edge(<jobs>, <pg>, "<->"),
    // Dịch vụ and Sự kiện reach PostgreSQL along the gaps between the columns, never under another box.
    edge(<services>, (-0.5, 1), (-0.5, 3), <pg>, "<->"),
    edge(<events>, (0.5, 1), (0.5, 3), <pg>, "->"),
    edge(<storage>, <s3>, "<->"),
  ),
  [Kiến trúc bên trong của dịch vụ phía sau (một tiến trình).],
)

/// How plugins are declared and discovered (the same shape for all nine kinds).
#let fig-plugins() = _fig(
  diagram(
    spacing: (0.8cm, 0.9cm),
    edge-stroke: 0.7pt,
    mark-scale: 85%,
    _c(
      (0, 0),
      [*Registry\<T\>* \ `register(cls)` · `get(id)` \ `find(id)` · `all()`],
      name: <reg>,
      fill: rgb("#fff4d6"),
      w: 4.2cm,
    ),
    _c(
      (0, 1),
      [Lớp cơ sở có `__init_subclass__` \ (`Task`, `TrainerBackend`, `ExportFormat`, \ `Preprocessing`, `Augmentation`, `ModelSource`, \ `HeadlineScore`, `SweepStrategy`, \ `DatasetExportFormat`)],
      name: <base>,
      fill: rgb("#e6eefb"),
      w: 5cm,
    ),
    _c(
      (-1, 2),
      [`PytorchBackend`, `SklearnBackend`, \ `YoloBackend`, `VideoBackend`, \ `LlmBackend` \ `id = "pytorch"`, ...],
      name: <lw>,
      fill: rgb("#e4f4e4"),
      w: 3.9cm,
    ),
    _c((0, 2), [`PythonDevkit`, `PwaApp`, ... \ `id = "python_devkit"`], name: <ex>, fill: rgb("#e4f4e4"), w: 3.8cm),
    _c(
      (1, 2),
      [`Resize`, `Standardize`, \ `Rotate`, ... \ `id = "image_resize"`],
      name: <ops>,
      fill: rgb("#e4f4e4"),
      w: 3.6cm,
    ),
    _c(
      (0, -1),
      [Gói plugin \ `tasks/`, `scoring/`, \ `sweep_strategies/`, \ `plugins/`: \ `backends/`, `export/`, \ `preprocessing/`, \ `augmentation/`, \ `model_sources/`, \ `dataset_export/`],
      name: <pkg>,
      fill: luma(240),
      w: 4cm,
    ),
    edge(<base>, <reg>, "->", label: text(size: 8pt)[đăng ký khi khai báo lớp], label-side: right),
    edge(<lw>, <base>, "-|>"),
    edge(<ex>, <base>, "-|>"),
    edge(<ops>, <base>, "-|>"),
    edge(<pkg>, <reg>, "->", label: text(size: 8pt)[nạp mọi mô-đun lúc khởi động], label-side: right),
  ),
  [Cơ chế plugin: lớp con tự đăng ký vào `Registry` khi được định nghĩa.],
)

/// How a plugin's own declarations become what the user sees and what the server checks.
#let fig-plugin-flow() = _fig(
  diagram(
    spacing: (1.1cm, 0.75cm),
    edge-stroke: 0.7pt,
    mark-scale: 85%,
    _c((0, 0), [*Lớp plugin* \ `id`, `label`, `supports(task)` \ `Params` / `Hyperparameters` \ (kiểu, mặc định, khoảng, mô tả)], name: <cls>, fill: rgb("#e4f4e4"), w: 4.6cm),
    _c((0, 1), [*Registry* \ tự đăng ký khi khai báo lớp], name: <reg>, fill: rgb("#fff4d6"), w: 4.6cm),
    _c((0, 2), [*API liệt kê* \ lọc theo `supports(task)` \ và thiết lập bật/tắt của quản trị viên], name: <api>, fill: rgb("#e6eefb"), w: 4.6cm),
    _c((0, 3), [*Giao diện* \ bộ chọn và biểu mẫu dựng \ từ danh sách nhận được], name: <ui>, fill: rgb("#e6eefb"), w: 4.6cm),
    _c((2, 3), [*Người dùng* \ chọn plugin, chỉnh \ hoặc giữ mặc định], name: <user>, fill: luma(240), w: 3.6cm),
    _c((2, 2), [*Kiểm tra phía máy chủ* \ cùng `Params` / `Hyperparameters` \ và cùng bộ lọc], name: <check>, fill: rgb("#fff4d6"), w: 3.6cm),
    _c((2, 1), [*Công việc* \ gọi phương thức \ của chính plugin], name: <job>, fill: rgb("#e4f4e4"), w: 3.6cm),
    edge(<cls>, <reg>, "->"),
    edge(<reg>, <api>, "->"),
    edge(<api>, <ui>, "->", label: text(size: 8pt)[JSON], label-side: left),
    edge(<ui>, <user>, "->"),
    edge(<user>, <check>, "->", label: text(size: 8pt)[yêu cầu], label-side: right),
    edge(<check>, <job>, "->", label: text(size: 8pt)[hợp lệ], label-side: right),
    edge(<check>, <reg>, "->", stroke: (dash: "dashed", thickness: 0.6pt), label: text(size: 8pt)[tra theo `id`], label-side: right, label-sep: 1pt),
  ),
  [Từ lớp plugin đến giao diện: một khai báo dùng chung cho bộ chọn, biểu mẫu và bước kiểm tra phía máy chủ.],
)

// -- Entity-relationship diagrams ---------------------------------------------------------------------

#let _t(pos, name, cols, nm) = node(
  pos,
  er-table(name, cols),
  name: nm,
  fill: luma(250),
  stroke: 0.7pt,
  shape: fletcher.shapes.rect,
  corner-radius: 3pt,
  // A full-width line ("token_hint, account_name") still keeps clear of the border.
  inset: 8pt,
)

/// A relationship in crow's foot notation: `from` and `to` are the marks at `a` and `b`: "1!" exactly one,
/// "1?" zero or one, "n?" zero or more.
#let _rel(a, b, from, to, ..args) = edge(a, b, marks: (from, to), mark-scale: 120%, ..args)

#let fig-er-data() = _fig(
  diagram(
    spacing: (1.1cm, 0.9cm),
    edge-stroke: 0.7pt,
    _t((1, 0), "projects", ("PK id", "user_id → users", "name, task"), <projects>),
    _t((1, 1), "datasets", ("PK project_id → projects", "modality"), <datasets>),
    _t((0, 2), "label_classes", ("PK class_id", "dataset_id → datasets", "name, is_active"), <classes>),
    _t(
      (1, 2),
      "dataset_items",
      (
        "PK id",
        "dataset_id → datasets",
        "content_hash",
        "source_item_id → self",
        "preprocessing, augmentation",
        "deleted_at",
      ),
      <items>,
    ),
    _t(
      (2, 2),
      "dataset_versions",
      (
        "PK id",
        "dataset_id → datasets",
        "version_tag (NULL = nháp)",
        "status, parquet_key",
        "preprocessing_config",
        "preprocessing_replay",
        "augmentation_config",
      ),
      <versions>,
    ),
    _t(
      (0, 3),
      "annotations",
      ("PK id", "item_id → items", "class_id → classes", "annotation_type", "label_structured"),
      <ann>,
    ),
    _t(
      (2, 1),
      "dataset_exports",
      ("PK id", "version_id → versions", "user_id → users", "format, status,", "bundle_key", "(cột công việc)"),
      <dsexports>,
    ),
    _t((1, 3), "*_features (5 bảng)", ("PK item_id → items", "text / vision / audio /", "video / tabular"), <feat>),
    _t((2, 3), "dataset_version_items", ("PK version_id → versions", "PK item_id → items", "split_type"), <vitems>),
    _rel(<projects>, <datasets>, "1!", "1!"),
    _rel(<datasets>, <classes>, "1!", "n?"),
    _rel(<datasets>, <items>, "1!", "n?"),
    _rel(<datasets>, <versions>, "1!", "n?"),
    _rel(<items>, <ann>, "1!", "n?"),
    _rel(<classes>, <ann>, "1?", "n?"),
    _rel(<items>, <feat>, "1!", "1?"),
    _rel(<versions>, <vitems>, "1!", "n?"),
    _rel(<versions>, <dsexports>, "1!", "n?"),
    _rel(<items>, <vitems>, "1!", "n?"),
  ),
  [Sơ đồ thực thể - quan hệ của phần dữ liệu (rút gọn các cột).],
)

#let fig-er-training() = _fig(
  // training_runs sits between rows 1 and 2, so all nine tables around it touch it and no line crosses a box.
  diagram(
    spacing: (1.0cm, 0.9cm),
    edge-stroke: 0.7pt,
    _t((0, 0), "dataset_versions", ("PK id", "status, parquet_key"), <versions>),
    _t((1, 0), "projects", ("PK id", "user_id → users", "task"), <projects>),
    _t(
      (2, 0),
      "custom_models",
      ("PK id", "owner_user_id → users", "backend, kind, status", "(cột công việc)"),
      <cmodels>,
    ),
    _t((0, 1), "sweeps", ("PK id", "project_id, version_id", "search_space, strategy"), <sweeps>),
    _t(
      (2, 1),
      "training_workers",
      ("PK id", "name, token_hash", "enabled, last_seen_at", "info, revoked_at"),
      <workers>,
    ),
    _t(
      (1, 1.5),
      "training_runs",
      (
        "PK id",
        "project_id, version_id",
        "sweep_id → sweeps",
        "custom_model_id → models",
        "worker_id → workers",
        "status, backend",
        "hyperparameters, config",
        "(cột công việc)",
      ),
      <runs>,
    ),
    _t((0, 2), "training_metrics", ("PK (run, epoch, split, name)", "metric_value"), <metrics>),
    _t(
      (2, 2),
      "exports",
      ("PK id", "run_id → runs", "user_id → users", "format, status, bundle_key", "(cột công việc)"),
      <exports>,
    ),
    _t((0.25, 3), "run_events", ("PK seq", "run_id → runs", "kind, payload"), <events>),
    _t((1.25, 3), "run_evaluations", ("PK run_id → runs", "status, report", "accuracy, macro_f1"), <evals>),
    _t(
      (2.25, 3),
      "published_apps",
      ("PK id", "run_id → runs (duy nhất)", "export_id → exports", "token (duy nhất)"),
      <papps>,
    ),
    _rel(<projects>, <runs>, "1!", "n?"),
    _rel(<versions>, <runs>, "1!", "n?"),
    _rel(<cmodels>, <runs>, "1?", "n?"),
    _rel(<sweeps>, <runs>, "1?", "n?"),
    _rel(<runs>, <workers>, "n?", "1?"),
    _rel(<runs>, <metrics>, "1!", "n?"),
    _rel(<runs>, <exports>, "1!", "n?"),
    _rel(<exports>, <papps>, "1!", "n?"),
    _rel(<runs>, <events>, "1!", "n?"),
    _rel(<runs>, <evals>, "1!", "1?"),
  ),
  [Sơ đồ thực thể - quan hệ của phần huấn luyện, xuất và mô hình riêng.],
)

#let fig-er-account() = _fig(
  diagram(
    // The row gap is wide enough that the line from the tall users box down to training_workers keeps its length.
    spacing: (1.2cm, 1.6cm),
    edge-stroke: 0.7pt,
    _t((1, 1), "users", ("PK id", "email (duy nhất)", "password_hash, role", "disabled_at"), <users>),
    _t(
      (0, 0),
      "refresh_tokens",
      ("PK id", "user_id → users", "family_id, token_hash", "revoked_at, replaced_by"),
      <rt>,
    ),
    _t((1, 0), "api_keys", ("PK id", "user_id → users", "key_hash, key_prefix", "revoked_at"), <keys>),
    _t((2, 0), "user_integrations", ("PK (user_id, provider)", "token_encrypted", "token_hint, account_name"), <ui>),
    _t((0, 1), "projects", ("PK id", "user_id → users", "name, task"), <proj>),
    _t((2, 1), "custom_models", ("PK id", "owner_user_id → users", "created_by → users"), <cm>),
    _t((0, 2), "plugin_settings", ("PK id", "kind, plugin_id, task", "enabled", "updated_by → users"), <ps>),
    _t((1, 2), "training_workers", ("PK id", "created_by → users", "token_hash, enabled", "revoked_at"), <tw>),
    _rel(<users>, <rt>, "1!", "n?"),
    _rel(<users>, <keys>, "1!", "n?"),
    _rel(<users>, <ui>, "1!", "n?"),
    _rel(<users>, <proj>, "1!", "n?"),
    _rel(<users>, <cm>, "1?", "n?"),
    _rel(<users>, <ps>, "1?", "n?"),
    _rel(<users>, <tw>, "1?", "n?"),
  ),
  [Sơ đồ thực thể - quan hệ của phần tài khoản và quản trị.],
)

// -- State machines -----------------------------------------------------------------------------------

#let fig-states-run() = _fig(
  states(
    (
      ("q", "queued", (0, 0), "start"),
      ("r", "running", (1, 0)),
      ("s", "succeeded", (2, 0), "final"),
      ("f", "failed", (1, 1), "fail"),
      ("c", "canceled", (2, 1), "fail"),
    ),
    (
      ("q", "r", [máy chủ hoặc máy huấn \ luyện từ xa nhận việc]),
      ("r", "s", "hoàn tất"),
      ("r", "f", "lỗi"),
      ("q", "c", "hủy", -50deg, left, 0.3),
      ("r", "c", "hủy"),
    ),
    spacing: (3.0cm, 2.2cm),
  ),
  [Vòng đời của một lần huấn luyện (`training_runs.status`). Trạng thái cuối không bao giờ bị ghi đè.],
)

#let fig-states-export() = _fig(
  states(
    (
      ("p", "pending", (0, 0), "start"),
      ("c", "converting", (1, 0)),
      ("a", "assembling", (2, 0)),
      ("r", "ready", (3, 0), "final"),
      ("f", "failed", (2, 1), "fail"),
    ),
    (
      ("p", "c", "nhận việc", none, right),
      ("c", "a", "chuyển đổi xong"),
      ("a", "r", "đã tải gói lên"),
      ("a", "f", "lỗi"),
      ("c", "p", [lỗi: thử lại \ (≤ 3 lần)], -60deg, right),
    ),
    spacing: (2.4cm, 2.0cm),
  ),
  [Vòng đời của một bản xuất (`exports.status`).],
)

#let fig-states-model() = _fig(
  states(
    (
      ("pu", "pending_upload", (0, 0), "start"),
      ("u", "uploaded", (1, 0)),
      ("v", "validating", (2, 0)),
      ("r", "ready", (3, 0), "final"),
      ("f", "failed", (2, 1), "fail"),
    ),
    (
      ("pu", "u", "hoàn tất tải lên"),
      ("u", "v", "nhận việc"),
      ("v", "r", "hợp lệ"),
      ("v", "f", "không chấp nhận được"),
      ("f", "u", "thử lại", 30deg),
    ),
    spacing: (2.3cm, 2.0cm),
  ),
  [Vòng đời của một mô hình riêng (`custom_models.status`); mô hình từ Hub bắt đầu ở `uploaded`.],
)

#let fig-states-version() = _fig(
  states(
    (
      ("d", "draft (bản nháp)", (0, 0), "start"),
      ("b", "building", (1, 0)),
      ("r", "ready", (2, 0), "final"),
      ("f", "failed", (1, 1), "fail"),
    ),
    (
      ("d", "b", "tạo bản chụp"),
      ("b", "r", "đã tải Parquet"),
      ("b", "f", "lỗi"),
    ),
    spacing: (3.4cm, 2.0cm),
  ),
  [Vòng đời của một bản chụp (`dataset_versions.status`). Bản nháp là hàng riêng có `version_tag` rỗng.],
)

// -- Sequence diagrams --------------------------------------------------------------------------------

#let fig-seq-auth() = _fig(
  sequence(
    ("Trình duyệt", "API (auth)", "PostgreSQL"),
    (
      (0, 1, "POST /api/auth/login {email, mật khẩu}"),
      (1, 2, "SELECT user WHERE email"),
      (2, 1, "dòng user (hoặc rỗng)", "return"),
      (1, 1, "verify argon2id (băm giả nếu không có user)"),
      (1, 2, "INSERT refresh_token (băm, họ mới)"),
      (1, 0, "Set-Cookie: access (15 phút), refresh (30 ngày)", "return"),
      (0, 1, "POST /api/auth/refresh (cookie refresh)"),
      (1, 2, "UPDATE ... SET revoked_at WHERE chưa thu hồi RETURNING"),
      (1, 2, "INSERT token mới cùng họ; UPDATE replaced_by"),
      (1, 0, "Set-Cookie: cặp token mới", "return"),
      (0, 2, "Nếu token đã dùng bị trình lại: thu hồi cả họ, trả 401", "note"),
    ),
    step: 5.0,
  ),
  [Đăng nhập và làm mới phiên (có xoay vòng token).],
)

#let fig-seq-snapshot() = _fig(
  sequence(
    ("Trình duyệt", "API", "PostgreSQL", "build_snapshot", "S3"),
    (
      (0, 1, "POST /versions {nhãn, tiền xử lý, tăng cường}"),
      (1, 2, "đếm mẫu; INSERT version (building)"),
      (1, 2, "sao chép phép chia tập sang bản chụp"),
      (1, 0, "202 + bản chụp (building)", "return"),
      (1, 3, "tạo tác vụ nền"),
      (3, 2, "tiền xử lý: thay mẫu trong tập đã chọn"),
      (3, 4, "tải lên tệp mẫu mới"),
      (3, 2, "tăng cường: thêm bản sao (tập huấn luyện)"),
      (3, 2, "tải thành viên, nhãn, lớp"),
      (3, 4, "tải lên dataset.parquet, manifest.json"),
      (3, 2, "UPDATE ... WHERE status = building (ready)"),
      (0, 1, "GET /versions/{id} (hỏi trạng thái)"),
    ),
  ),
  [Tạo bản chụp: yêu cầu trả về ngay, việc dựng chạy nền.],
)

#let fig-seq-train() = _fig(
  sequence(
    ("Trình duyệt", "API", "PostgreSQL", "Dispatcher", "Luồng huấn luyện", "Bộ ghi sự kiện"),
    (
      (0, 1, "POST /train {bản chụp, siêu tham số}"),
      (1, 1, "kiểm tra, biên dịch cấu hình"),
      (1, 2, "INSERT run (queued); config lên S3"),
      (1, 0, "201 + lần chạy", "return"),
      (0, 1, "GET /runs/{id}/events (SSE)"),
      (3, 2, "UPDATE ... SKIP LOCKED: nhận việc (running)"),
      (3, 4, "backend.train(ctx)"),
      (4, 5, "report(epoch, tập, chỉ số)"),
      (5, 2, "INSERT run_events + chiếu chỉ số (một giao dịch)"),
      (5, 0, "đẩy sự kiện qua SSE (sau khi commit)", "return"),
      (4, 3, "mô hình đã huấn luyện", "return"),
      (3, 5, "đánh giá; trạng thái succeeded"),
    ),
  ),
  [Huấn luyện một mô hình, từ yêu cầu tới luồng sự kiện.],
)

#let fig-seq-export() = _fig(
  sequence(
    ("Trình duyệt", "API", "PostgreSQL", "Kênh xuất", "Backend", "S3"),
    (
      (0, 1, "POST /runs/{id}/exports {định dạng}"),
      (1, 2, "INSERT export (pending)"),
      (1, 0, "202 + exportId", "return"),
      (3, 2, "nhận việc: pending thành converting"),
      (3, 5, "đã có tệp ONNX chưa?"),
      (3, 4, "convert(mô hình, artifact)"),
      (3, 4, "mẫu chuẩn: mẫu gốc qua áp dụng lại tiền xử lý"),
      (3, 5, "tải lên model.onnx, expected.json"),
      (3, 2, "converting thành assembling (CAS)"),
      (3, 5, "đóng gói zip (tái lập được), tải lên"),
      (3, 2, "assembling thành ready (CAS), checksum"),
      (0, 1, "GET /exports/{id}/download"),
      (1, 0, "302 tới URL có chữ ký tạm thời của S3", "return"),
    ),
  ),
  [Xuất mô hình: chuyển đổi một lần, đóng gói cho từng định dạng.],
)

#let fig-seq-infer() = _fig(
  sequence(
    ("Máy khách", "API", "Bộ nhớ đệm mô hình", "Luồng suy luận"),
    (
      (0, 1, "POST /api/v1/predict/{run} (Bearer thsk_...)"),
      (1, 1, "xác thực khóa; giới hạn 60 yêu cầu/phút"),
      (1, 1, "kiểm tra đầu vào theo tác vụ"),
      (1, 1, "xin một trong 2 chỗ (503 nếu quá 1 giây)"),
      (1, 2, "lấy mô hình của lần chạy"),
      (2, 2, "chưa có: tải từ S3, nạp (LRU, tối đa 2)"),
      (1, 3, "áp dụng lại tiền xử lý của bản chụp (nếu có)"),
      (2, 3, "model.predict(khung dữ liệu)"),
      (3, 1, "kết quả dự đoán", "return"),
      (1, 0, "200 {output} (504 nếu quá 600 giây)", "return"),
    ),
    step: 3.7,
  ),
  [Suy luận một mẫu: chạy ngay trong yêu cầu, không xếp hàng.],
)

#let fig-seq-remote() = _fig(
  sequence(
    ("Máy từ xa", "API (/api/worker)", "PostgreSQL", "Bộ ghi sự kiện", "S3"),
    (
      (0, 1, "POST /claim {backend, giao thức} (Bearer thwk_...)"),
      (1, 2, "UPDATE ... SKIP LOCKED: running, worker_id"),
      (1, 0, "200 mô tả lần chạy (204 nếu không có việc)", "return"),
      (0, 4, "đọc bản chụp, cấu hình"),
      (0, 0, "run_core.execute: huấn luyện, đánh giá"),
      (0, 1, "POST /runs/{id}/events {chỉ số, heartbeat}"),
      (1, 3, "gửi sự kiện"),
      (3, 2, "INSERT run_events + chiếu (bỏ nếu đã kết thúc)"),
      (1, 0, "{cancel, terminal}", "return"),
      (0, 4, "ghi kết quả huấn luyện"),
      (0, 1, "POST /runs/{id}/complete {trạng thái, đánh giá}"),
      (1, 3, "lưu đánh giá; trạng thái cuối (CAS)"),
    ),
  ),
  [Huấn luyện trên máy từ xa: máy huấn luyện từ xa kéo việc và báo cáo; máy chủ vẫn là nơi duy nhất ghi trạng thái.],
)

// -- Class diagrams (UML notation) -------------------------------------------------------------------
// A class box: name (with an optional stereotype), then attributes, then operations. Class-level attributes of the
// Python plugins (ClassVar) are listed like ordinary attributes; the caption says so.

#let _uml(pos, title, attrs, ops, name: none, w: 3.3cm, fill: luma(250), stereo: none) = node(
  pos,
  context {
    set text(size: 7.5pt)
    set par(first-line-indent: 0pt, leading: 0.3em, justify: false)
    // `w` is the least width: a box grows to its longest line, which may be a name that cannot break.
    let widest = (
      text(size: 8.5pt, strong(title)),
      ..attrs,
      ..ops,
    ).map(l => measure(text(size: 7.5pt, l)).width)
    block(width: calc.max(w, calc.max(..widest) + 4pt), {
      align(center, {
        if stereo != none {
          text(size: 7pt)[«#stereo»]
          linebreak()
        }
        if stereo == "abstract" { strong(emph(text(size: 8.5pt, title))) } else { strong(text(size: 8.5pt, title)) }
      })
      v(-0.25em)
      line(length: 100%, stroke: 0.5pt)
      v(-0.35em)
      if attrs.len() > 0 { attrs.join(linebreak()) } else { h(1pt) }
      v(-0.25em)
      line(length: 100%, stroke: 0.5pt)
      v(-0.35em)
      if ops.len() > 0 { ops.join(linebreak()) } else { h(1pt) }
    })
  },
  name: name,
  fill: fill,
  stroke: 0.7pt,
  shape: fletcher.shapes.rect,
  inset: 4pt,
)

#let _registers(a, b) = edge(a, b, "->", stroke: (dash: "dashed", thickness: 0.6pt))
#let _uses(a, b, kind, ..args) = edge(
  a,
  b,
  "->",
  stroke: (dash: "dashed", thickness: 0.6pt),
  label: text(size: 7pt)[«#kind»],
  label-fill: white,
  ..args,
)

/// The eight plugin base classes around the generic registry.
#let fig-class-plugins() = _fig(
  diagram(
    spacing: (0.3cm, 1.1cm),
    edge-stroke: 0.6pt,
    mark-scale: 80%,
    _uml(
      (1.5, 1),
      [Registry\<T\>],
      ([kind: str], [package: str], [\_items: dict\[str, type\[T\]\]]),
      (
        [register(cls)],
        [ensure_loaded()],
        [get(id): type\[T\]],
        [find(id): type\[T\] | None],
        [all(): list\[type\[T\]\]],
      ),
      name: <reg>,
      w: 4.2cm,
      fill: rgb("#fff4d6"),
    ),
    _uml(
      (0, 0),
      [Task],
      ([id, label: str], [modality, status], [item_spec, annotation], [columns, output, order]),
      ([descriptor(): TaskDescriptor],),
      name: <task>,
    ),
    _uml(
      (1, 0),
      [TrainerBackend],
      ([id, label: str], [default_for: frozenset], [remote_custom_models: bool], [artifacts: dict]),
      (
        [supports(task), models(task)],
        [compile(task, ctx, hp, custom)],
        [train(run), load(dir)],
        [evaluate(...), convert(...)],
      ),
      name: <backend>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
    ),
    _uml(
      (2, 0),
      [ExportFormat],
      ([id, label, group: str], [artifact: str], [needs_golden: bool]),
      ([supports(task)], [assemble(ctx: BundleContext)], [readme(ctx): str]),
      name: <export>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
    ),
    _uml(
      (3, 0),
      [ModelSource],
      ([id, label: str], [needs_ref: bool], [needs_upload: bool]),
      ([normalize_ref(ref)], [validate(row, token, limit)], [fetch(row, dest, token)], [worker_fetchable(model)]),
      name: <source>,
    ),
    _uml(
      (0, 2),
      [Preprocessing],
      ([id, label: str], [modality], [order: int]),
      ([supports(task)], [fit(samples)], [apply(sample, params, state)]),
      name: <prep>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
    ),
    _uml(
      (1, 2),
      [Augmentation],
      ([id, label: str], [modality], [order: int]),
      ([supports(task)], [prepare(samples)], [apply(sample, params, rng, state)]),
      name: <aug>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
    ),
    _uml(
      (2, 2),
      [HeadlineScore],
      ([id, label: str], [higher_is_better: bool], [order: int]),
      ([value(overall): float | None],),
      name: <score>,
    ),
    _uml(
      (3, 2),
      [SweepStrategy],
      ([id, label: str], [description: str], [order: int]),
      ([trials(space, max_trials, rng)],),
      name: <sweep>,
    ),
    _uml(
      (3, 1),
      [DatasetExportFormat],
      ([id, label: str], [description: str], [order: int]),
      ([supports(task)], [build(ctx): ZipMember...]),
      name: <dsexport>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
    ),
    _registers(<task>, <reg>),
    _registers(<backend>, <reg>),
    _registers(<export>, <reg>),
    _registers(<source>, <reg>),
    _registers(<prep>, <reg>),
    _registers(<aug>, <reg>),
    _registers(<score>, <reg>),
    _registers(<sweep>, <reg>),
    _registers(<dsexport>, <reg>),
  ),
  [Sơ đồ lớp của chín lớp cơ sở plugin. Mũi tên nét đứt: mỗi lớp cơ sở giữ một thể hiện `Registry[T]` riêng và tự đăng ký mọi lớp con khai báo `id` qua `__init_subclass__`; tên in nghiêng là lớp trừu tượng; các thuộc tính là thuộc tính cấp lớp (`ClassVar`).],
)

/// The trainer-backend contract and its five implementations.
#let _impl(title, id) = box(
  width: 2.4cm,
  inset: 3pt,
  stroke: 0.6pt,
  fill: rgb("#e4f4e4"),
  align(center, text(size: 7.5pt)[#strong(text(size: 8pt, title)) \ #raw("id = \"" + id + "\"")]),
)

#let fig-class-backend() = _fig(
  diagram(
    spacing: (0.4cm, 1.0cm),
    edge-stroke: 0.6pt,
    mark-scale: 80%,
    _uml(
      (0, 0),
      [HyperparamsBase],
      (
        [model_id: str],
        [epochs, batch_size],
        [learning_rate: float],
        [early_stop_patience: int],
        [seed, weight_decay],
        [lr_schedule],
        [warmup_epochs],
      ),
      (),
      name: <hp>,
      w: 2.8cm,
    ),
    _uml(
      (0, 1),
      [Artifact],
      ([id: str], [filename: str]),
      (),
      name: <artifact>,
      w: 2.8cm,
    ),
    _uml(
      (1, 0),
      [TrainContext],
      ([run_id: str], [config: dict], [dataset_uri, output_uri: str], [workdir: str]),
      ([heartbeat()], [check_abort()], [report(epoch, split, metrics)]),
      name: <ctx>,
      w: 3.4cm,
    ),
    _uml(
      (1, 1),
      [TrainerBackend],
      ([id, label: str], [default_for: frozenset], [remote_custom_models: bool], [artifacts: dict\[str, Artifact\]]),
      (
        [supports(task): bool],
        [models(task): list\[ModelChoice\]],
        [compile(task, ctx, hp, custom): dict],
        [train(run: TrainContext): LoadedModel],
        [load(model_dir): LoadedModel],
        [evaluate(model, df, ...): EvalResult],
        [convert(model, artifact_id, workdir): str],
        [preprocessing_manifest(...): dict],
      ),
      name: <backend>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
      w: 4.3cm,
    ),
    node(
      (1, 2),
      grid(
        columns: 3,
        gutter: 5pt,
        _impl("PytorchBackend", "pytorch"), _impl("SklearnBackend", "sklearn"), _impl("YoloBackend", "yolo"),
        _impl("VideoBackend", "video"), _impl("LlmBackend", "llm"),
      ),
      name: <impls>,
      stroke: (paint: luma(150), dash: "dotted", thickness: 0.5pt),
      inset: 4pt,
    ),
    _uml(
      (2, 0),
      [OutputSpec],
      ([name: str], [kind: OutputKind], [labels: list\[str\] | None]),
      (),
      name: <output>,
      w: 3.1cm,
    ),
    _uml(
      (2, 1),
      [LoadedModel],
      ([input_columns: list\[str\]], [output: OutputSpec]),
      ([predict(frame): DataFrame], [to_output(predictions)], [golden_prediction(predictions)], [close()]),
      name: <loaded>,
      stereo: "abstract",
      fill: rgb("#e6eefb"),
      w: 3.1cm,
    ),
    edge(<impls>, <backend>, "-|>"),
    _uses(<backend>, <ctx>, "use"),
    _uses(<backend>, <hp>, "use"),
    _uses(<backend>, <loaded>, "create"),
    edge(<backend>, <artifact>, "->", label: text(size: 7pt)[0..\*], label-fill: white),
    edge(<loaded>, <output>, "->", label: text(size: 7pt)[1], label-fill: white),
  ),
  [Sơ đồ lớp của hợp đồng backend huấn luyện: lớp trừu tượng `TrainerBackend` (các phương thức đều là phương thức lớp), các lớp nó sử dụng và năm lớp con hiện thực (khung chấm). Mũi tên đầu rỗng: kế thừa; nét đứt: phụ thuộc.],
)
