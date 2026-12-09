"""Generate chapters/ch2-design/generated-dictionary.typ (the data dictionary) from the SQLAlchemy models.

The structure (tables, columns, types, keys, indexes) is read from the live models so it cannot drift from the code;
only the Vietnamese descriptions below are hand-written. Run from the repository root with the server's interpreter:

    server/.venv/Scripts/python.exe docs/thesis/tools/gen_dictionary.py        (Windows)
    server/.venv/bin/python docs/thesis/tools/gen_dictionary.py                (Linux/macOS)

A column with no description makes the script fail loudly, so a new column cannot silently miss the dictionary.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "server"))

from sqlalchemy.dialects import postgresql  # noqa: E402

import omnitrain.db.models  # noqa: E402,F401
from omnitrain.db.base import Base  # noqa: E402

OUT = ROOT / "docs" / "thesis" / "appendix" / "generated-dictionary.typ"

# Grouping and purpose of each table, in presentation order.
GROUPS = [
    ("Tài khoản và truy cập", [
        ("users", "Tài khoản người dùng, kể cả vai trò và trạng thái vô hiệu hóa."),
        ("refresh_tokens", "Token làm mới dạng băm, thay mới sau mỗi lần dùng, theo \"họ\" để phát hiện dùng lại."),
        ("api_keys", "Khóa API cho `/api/v1`, chỉ lưu băm."),
        ("plugin_settings", "Công tắc bật/tắt của quản trị viên cho backend, mô hình, định dạng xuất, thao tác tiền xử lý, tăng cường và tác vụ."),
        ("user_integrations", "Thông tin xác thực của người dùng với dịch vụ ngoài (hiện chỉ có Hugging Face); token được mã hóa."),
    ]),
    ("Dự án và dữ liệu", [
        ("projects", "Dự án: một tác vụ của một người dùng."),
        ("datasets", "Bộ dữ liệu, quan hệ 1:1 với dự án (khóa chính chính là mã dự án)."),
        ("label_classes", "Các lớp của một bộ dữ liệu; xóa là xóa mềm."),
        ("dataset_items", "Mẫu dữ liệu: kho dữ liệu loại trùng theo nội dung, cộng các mẫu tiền xử lý và tăng cường."),
        ("text_features", "Đặc trưng của mẫu văn bản."),
        ("vision_features", "Đặc trưng của mẫu ảnh."),
        ("audio_features", "Đặc trưng của mẫu âm thanh."),
        ("video_features", "Đặc trưng của mẫu video."),
        ("tabular_features", "Giá trị các cột của mẫu dạng bảng."),
        ("annotations", "Nhãn của mẫu (lớp, giá trị số, chuỗi văn bản, nhãn theo token)."),
        ("dataset_versions", "Phiên bản của bộ dữ liệu: bản nháp (không có nhãn phiên bản) hoặc bản chụp bất biến."),
        ("dataset_version_items", "Thành viên của một phiên bản và tập (huấn luyện/kiểm định/kiểm thử) của từng mẫu."),
    ]),
    ("Huấn luyện và đánh giá", [
        ("training_runs", "Lần huấn luyện; đồng thời là hàng đợi công việc huấn luyện."),
        ("training_workers", "Máy huấn luyện từ xa được phép nhận lần huấn luyện; xác thực bằng token chỉ lưu băm."),
        ("sweeps", "Quét siêu tham số: không gian tìm kiếm và chiến lược; mỗi lần thử là một lần huấn luyện."),
        ("training_metrics", "Chỉ số theo epoch, tập và tên chỉ số của một lần huấn luyện."),
        ("run_events", "Nhật ký sự kiện có thể phát lại, nguồn của luồng SSE."),
        ("run_evaluations", "Báo cáo đánh giá của một lần huấn luyện (mỗi lần một dòng)."),
    ]),
    ("Xuất mô hình, bộ dữ liệu và mô hình riêng", [
        ("exports", "Yêu cầu xuất mô hình; đồng thời là hàng đợi công việc xuất."),
        ("published_apps", "Ứng dụng PWA của một lần huấn luyện được chia sẻ qua đường dẫn công khai; token là khóa duy nhất."),
        ("dataset_exports", "Yêu cầu xuất một bản chụp thành bộ dữ liệu tải về; đồng thời là hàng đợi công việc xuất bộ dữ liệu."),
        ("custom_models", "Mô hình riêng (Hub hoặc tải lên); đồng thời là hàng đợi công việc kiểm tra."),
    ]),
]

COMMON = {
    "id": "Khóa chính, UUIDv7 do PostgreSQL sinh (có thứ tự thời gian).",
    "created_at": "Thời điểm tạo.",
    "updated_at": "Thời điểm cập nhật gần nhất.",
    "attempt": "Số lần công việc đã được nhận.",
    "max_attempts": "Số lần nhận tối đa trước khi đánh dấu lỗi.",
    "available_at": "Thời điểm sớm nhất công việc được nhận (dùng để hoãn thử lại).",
    "claimed_by": "Định danh tiến trình đang giữ công việc.",
    "lease_expires_at": "Thời điểm hết hạn thuê công việc; quá hạn thì được xếp lại hoặc đánh lỗi.",
    "last_error": "Thông báo lỗi của lần thử gần nhất.",
    "failed_message": "Thông báo lỗi hiển thị cho người dùng khi thất bại.",
    "user_id": "Chủ sở hữu.",
}

DESC = {
    "users": {
        "name": "Tên hiển thị.",
        "email": "Email đăng nhập, lưu chữ thường, duy nhất.",
        "password_hash": "Băm argon2id của mật khẩu.",
        "role": "`user` hoặc `admin`.",
        "disabled_at": "Khác rỗng nếu tài khoản bị vô hiệu hóa.",
    },
    "refresh_tokens": {
        "family_id": "Nhóm các token trong cùng một chuỗi thay mới; bị thu hồi cả nhóm khi phát hiện dùng lại.",
        "token_hash": "Băm SHA-256 của token (token thô không được lưu).",
        "expires_at": "Hạn dùng (30 ngày).",
        "revoked_at": "Thời điểm thu hồi hoặc đã được đổi.",
        "replaced_by": "Token mới thay thế token này khi thay mới.",
    },
    "api_keys": {
        "name": "Tên gợi nhớ do người dùng đặt.",
        "key_hash": "Băm SHA-256 của khóa thô.",
        "key_prefix": "Vài ký tự đầu của khóa, chỉ để nhận diện.",
        "last_used_at": "Lần dùng gần nhất.",
        "revoked_at": "Thu hồi mềm, giữ dấu vết.",
    },
    "plugin_settings": {
        "kind": "`backend`, `builtin_model`, `export_format`, `preprocessing`, `augmentation` hoặc `task`.",
        "plugin_id": "Mã của plugin, mô hình hoặc tác vụ (chuỗi tự do, không phải kiểu liệt kê).",
        "task": "Chuỗi rỗng nghĩa là mọi tác vụ; mã tác vụ thì chỉ áp dụng cho tác vụ đó và thắng dòng chung.",
        "enabled": "Bật hay tắt; không có dòng nghĩa là bật.",
        "updated_by": "Quản trị viên thực hiện thay đổi.",
    },
    "projects": {
        "name": "Tên dự án.",
        "description": "Mô tả tùy chọn.",
        "task": "Mã tác vụ (văn bản; mỗi mã là một plugin `Task`, API kiểm tra với bảng đăng ký), không đổi sau khi tạo.",
    },
    "datasets": {
        "project_id": "Khóa chính và khóa ngoại tới dự án.",
        "modality": "Loại dữ liệu: `text`, `vision`, `audio` hoặc `tabular`.",
    },
    "label_classes": {
        "class_id": "Khóa chính, UUIDv7.",
        "dataset_id": "Bộ dữ liệu chứa lớp.",
        "name": "Tên lớp, duy nhất trong bộ dữ liệu.",
        "description": "Mô tả tùy chọn.",
        "ui_color_hex": "Màu hiển thị dạng `#RRGGBB`.",
        "is_active": "Sai nghĩa là đã xóa mềm.",
    },
    "dataset_items": {
        "dataset_id": "Bộ dữ liệu chứa mẫu.",
        "external_id": "Tên tệp gốc hoặc mã do người dùng cung cấp.",
        "storage_url": "Khóa đối tượng trong kho S3 (không có tiền tố bucket).",
        "content_hash": "Băm SHA-256 nội dung, dùng loại trùng trong kho dữ liệu.",
        "byte_size": "Dung lượng tính bằng byte.",
        "source_item_id": "Mẫu gốc trong kho mà mẫu này dẫn xuất từ đó; rỗng nếu là mẫu thật. Luôn trỏ thẳng về mẫu gốc.",
        "preprocessing": "Các thao tác tiền xử lý đã tạo ra mẫu này (nếu có).",
        "augmentation": "Các thao tác tăng cường đã tạo ra bản sao này; rỗng nếu chỉ là mẫu đã tiền xử lý.",
        "deleted_at": "Xóa mềm, dùng khi một bản chụp còn tham chiếu mẫu.",
    },
    "text_features": {
        "item_id": "Khóa chính và khóa ngoại tới mẫu.",
        "raw_text": "Nội dung văn bản.",
        "token_count": "Số token (nếu đã tính).",
        "language_code": "Mã ngôn ngữ (nếu đã xác định).",
        "meta_json": "Siêu dữ liệu tự do.",
    },
    "vision_features": {
        "item_id": "Khóa chính và khóa ngoại tới mẫu.",
        "width": "Chiều rộng (điểm ảnh).",
        "height": "Chiều cao (điểm ảnh).",
        "channels": "Số kênh màu.",
        "image_format": "`jpeg` hoặc `png`.",
        "exif_data": "Siêu dữ liệu EXIF.",
    },
    "audio_features": {
        "item_id": "Khóa chính và khóa ngoại tới mẫu.",
        "duration_seconds": "Thời lượng (giây).",
        "sample_rate_hz": "Tần số lấy mẫu (Hz).",
        "channels": "Số kênh âm thanh.",
        "audio_codec": "`wav`, `mp3`, `flac` hoặc `ogg`.",
    },
    "tabular_features": {
        "item_id": "Khóa chính và khóa ngoại tới mẫu.",
        "features_json": "Giá trị các cột của dòng dữ liệu; có chỉ mục GIN.",
    },
    "annotations": {
        "item_id": "Mẫu được gán nhãn.",
        "annotator_id": "Người hoặc nguồn gán nhãn (tùy chọn).",
        "annotation_type": "`classification`, `bounding_box`, `segmentation_mask`, `text_sequence`, `token_tags` hoặc `preference_rank`.",
        "class_id": "Lớp được gán (khóa ngoại `RESTRICT`).",
        "label_text_sequence": "Nhãn dạng chuỗi văn bản tự do.",
        "label_structured": "Nhãn có cấu trúc (giá trị hồi quy `{value}`, nhãn theo token...).",
        "confidence_score": "Độ tin cậy từ 0 đến 1 (ràng buộc kiểm tra).",
    },
    "dataset_versions": {
        "dataset_id": "Bộ dữ liệu mà phiên bản thuộc về.",
        "version_tag": "Nhãn phiên bản; rỗng nghĩa là bản nháp, khác rỗng là bản chụp bất biến. Duy nhất trong bộ dữ liệu.",
        "status": "`draft`, `building`, `ready` hoặc `failed`.",
        "item_count": "Tổng số mẫu (gồm cả mẫu tăng cường).",
        "class_count": "Số lớp.",
        "parquet_key": "Khóa đối tượng của tệp Parquet.",
        "preprocessing_config": "Cấu hình tiền xử lý đã dùng để dựng.",
        "preprocessed_count": "Số mẫu gốc bị thay bằng bản tiền xử lý (không tính vào `item_count`).",
        "preprocessing_replay": "Công thức áp dụng lại khi phục vụ: các thao tác tiền xử lý của tập huấn luyện kèm giá "
        "trị đã học từ tập huấn luyện. Do bước xây dựng bản chụp ghi, không nhận từ phía máy khách.",
        "augmentation_config": "Cấu hình tăng cường đã dùng để dựng.",
        "augmented_count": "Số bản sao tăng cường đã thêm (tính vào `item_count`).",
        "built_at": "Thời điểm dựng xong.",
    },
    "dataset_version_items": {
        "version_id": "Khóa chính (một phần), khóa ngoại tới phiên bản.",
        "item_id": "Khóa chính (một phần), khóa ngoại `RESTRICT` tới mẫu: làm cho bản chụp bất biến.",
        "split_type": "`train`, `validation` hoặc `test`.",
    },
    "user_integrations": {
        "user_id": "Khóa chính (một phần), người dùng sở hữu.",
        "provider": "Khóa chính (một phần), tên dịch vụ (`huggingface`).",
        "token_encrypted": "Token đã mã hóa (Fernet); không bao giờ được API trả về.",
        "token_hint": "Vài ký tự cuối của token, chỉ để người dùng nhận ra.",
        "account_name": "Tên tài khoản mà dịch vụ báo về khi lưu token.",
    },
    "video_features": {
        "item_id": "Khóa chính và khóa ngoại tới mẫu.",
        "width": "Chiều rộng khung hình (điểm ảnh).",
        "height": "Chiều cao khung hình (điểm ảnh).",
        "duration_seconds": "Thời lượng (giây).",
        "fps": "Số khung hình mỗi giây.",
        "frame_count": "Tổng số khung hình.",
        "container": "`mp4` hoặc `webm`.",
        "codec": "Mã bộ giải mã (fourcc), chỉ để hiển thị.",
    },
    "training_workers": {
        "name": "Tên máy do quản trị viên đặt.",
        "token_hash": "Băm SHA-256 của token `thwk_...`.",
        "enabled": "Công tắc: máy bị tắt không nhận việc mới.",
        "created_by": "Quản trị viên đăng ký máy.",
        "last_seen_at": "Lần gần nhất máy gọi API; dùng để biết máy còn trực tuyến.",
        "info": "Thông tin máy tự báo: các backend huấn luyện được, tên máy, GPU, phiên bản.",
        "revoked_at": "Thu hồi mềm; giữ dòng để lần chạy vẫn cho biết nó huấn luyện ở đâu.",
    },
    "training_runs": {
        "worker_id": "Máy huấn luyện từ xa đang hoặc đã chạy lần này; rỗng nếu chạy trên máy chủ.",
        "name": "Tên lần chạy.",
        "status": "`queued`, `running`, `succeeded`, `failed` hoặc `canceled`.",
        "project_id": "Dự án.",
        "dataset_version_id": "Bản chụp được dùng để huấn luyện.",
        "sweep_id": "Quét siêu tham số mà lần chạy là một lần thử (nếu có).",
        "trial_index": "Thứ tự lần thử trong quét.",
        "backend": "Mã backend huấn luyện (chuỗi tự do).",
        "hyperparameters": "Siêu tham số người dùng chọn, dạng camelCase.",
        "custom_model_id": "Mô hình riêng được dùng (khóa ngoại `RESTRICT`).",
        "config": "Cấu hình đã biên dịch của backend, lưu nguyên văn để tái lập.",
        "config_key": "Khóa S3 của tệp cấu hình YAML.",
        "best_epoch": "Epoch có mất mát kiểm định thấp nhất.",
        "heartbeat_at": "Nhịp tim gần nhất, dùng phát hiện lần chạy treo.",
        "cancel_requested_at": "Ý định hủy được ghi bền.",
        "started_at": "Thời điểm bắt đầu chạy.",
        "completed_at": "Thời điểm kết thúc.",
    },
    "sweeps": {
        "project_id": "Dự án.",
        "dataset_version_id": "Bản chụp dùng cho mọi lần thử.",
        "name": "Tên quét.",
        "backend": "Mã backend huấn luyện.",
        "search_space": "Ánh xạ tên siêu tham số tới danh sách giá trị ứng viên.",
        "strategy": "Mã chiến lược quét (văn bản; mỗi mã là một plugin `SweepStrategy`, ví dụ `grid`, `random`).",
        "max_trials": "Số lần thử tối đa (1-50).",
        "status": "`running`, `completed` hoặc `canceled`.",
    },
    "training_metrics": {
        "training_run_id": "Khóa chính (một phần), lần huấn luyện.",
        "epoch": "Khóa chính (một phần), số thứ tự epoch.",
        "split": "Khóa chính (một phần), tập mà chỉ số đo trên đó.",
        "metric_name": "Khóa chính (một phần), tên chỉ số.",
        "metric_value": "Giá trị chỉ số.",
    },
    "run_events": {
        "seq": "Khóa chính tăng dần; chính là mã sự kiện SSE.",
        "run_id": "Lần huấn luyện.",
        "kind": "`status` hoặc `metric`.",
        "ts": "Thời điểm ghi.",
        "payload": "Nội dung sự kiện.",
    },
    "run_evaluations": {
        "run_id": "Khóa chính và khóa ngoại tới lần huấn luyện.",
        "status": "`success` hoặc `failed`.",
        "split": "Tập được đánh giá: `test`, `validation` hoặc `full`.",
        "report_key": "Khóa S3 của báo cáo JSON.",
        "predictions_key": "Khóa S3 của tệp dự đoán Parquet.",
        "report": "Bản sao báo cáo để truy vấn.",
        "accuracy": "Độ chính xác (phi chuẩn hóa từ báo cáo, để sắp xếp nhanh).",
        "macro_f1": "F1 vĩ mô (phi chuẩn hóa từ báo cáo).",
        "evaluated_at": "Thời điểm đánh giá.",
    },
    "exports": {
        "run_id": "Lần huấn luyện được xuất.",
        "format": "Mã định dạng xuất (chuỗi tự do).",
        "status": "`pending`, `converting`, `assembling`, `ready` hoặc `failed`.",
        "bundle_key": "Khóa S3 của gói zip.",
        "byte_size": "Dung lượng gói.",
        "checksum": "SHA-256 của gói.",
        "ready_at": "Thời điểm sẵn sàng.",
    },
    "published_apps": {
        "run_id": "Lần huấn luyện được chia sẻ (mỗi lần tối đa một ứng dụng).",
        "user_id": "Người chia sẻ.",
        "token": "Chuỗi ngẫu nhiên trong đường dẫn công khai; ai có đường dẫn đều mở được ứng dụng. Tạo đường dẫn mới là thay chuỗi này.",
        "export_id": "Bản xuất `pwa_app` được phục vụ; ứng dụng đang được tạo cho tới khi bản xuất sẵn sàng.",
    },
    "dataset_exports": {
        "version_id": "Bản chụp được xuất (xóa bản chụp thì xóa theo).",
        "user_id": "Chủ sở hữu.",
        "format": "Mã định dạng xuất bộ dữ liệu (chuỗi tự do).",
        "options": "Tùy chọn của lượt xuất (`includeAugmented`).",
        "status": "`pending`, `assembling`, `ready` hoặc `failed`.",
        "bundle_key": "Khóa S3 của gói zip.",
        "byte_size": "Dung lượng gói.",
        "checksum": "SHA-256 của gói.",
        "failed_message": "Lý do lỗi.",
        "ready_at": "Thời điểm sẵn sàng.",
    },
    "custom_models": {
        "owner_user_id": "Chủ sở hữu; rỗng nghĩa là mô hình dùng chung do quản trị viên quản lý.",
        "created_by": "Người tạo.",
        "backend": "Mã backend huấn luyện.",
        "kind": "Loại mô hình do backend khai báo.",
        "name": "Tên hiển thị.",
        "description": "Mô tả.",
        "source_kind": "Mã nguồn mô hình (văn bản; mỗi mã là một plugin `ModelSource`: `hub` hoặc `upload`).",
        "source_ref": "Tham chiếu kho Hub (chỉ với nguồn Hub).",
        "revision": "Commit của Hub được ghim khi kiểm tra.",
        "storage_key": "Khóa S3 của gói tải lên.",
        "sha256": "Tổng kiểm của gói tải lên.",
        "size_bytes": "Dung lượng.",
        "spec": "Thông tin riêng của backend.",
        "tasks": "Các tác vụ mà mô hình được đưa ra cho.",
        "status": "`pending_upload`, `uploaded`, `validating`, `ready` hoặc `failed`.",
        "enabled": "Công tắc bật/tắt của chủ sở hữu hoặc quản trị viên.",
        "archived_at": "Đã lưu trữ (ẩn nhưng giữ tệp).",
    },
}

DB = postgresql.dialect()
SHORT_TYPE = {
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}


def type_of(col) -> str:
    try:
        t = col.type.compile(dialect=DB)
    except Exception:  # pragma: no cover - exotic types
        t = str(col.type)
    t = SHORT_TYPE.get(t, t)
    # A native Postgres enum compiles to its type name (e.g. `training_status`): set it as code, so a long name
    # wraps after "_" like the other identifiers in a table.
    if t.islower() and "_" in t or t in {"modality"}:
        return f"ENUM `{t}`"
    # "NUMERIC(10, 3)" must not wrap after its comma.
    return t.replace(", ", ",")


def constraints_of(col, table) -> str:
    tags = []
    if col.primary_key:
        tags.append("PK")
    if col.foreign_keys:
        for fk in col.foreign_keys:
            tags.append(f"FK → {fk.column.table.name} ({fk.ondelete or 'NO ACTION'})")
    if col.unique:
        tags.append("UNIQUE")
    if not col.nullable and not col.primary_key:
        tags.append("NOT NULL")
    if col.server_default is not None:
        default = str(getattr(col.server_default, "arg", col.server_default))
        if default not in ("uuidv7()",) and "Identity" not in default:
            tags.append("mặc định " + (default or "`''`"))
    return ", ".join(tags)


def esc(s: str) -> str:
    """Escape characters Typst would otherwise treat as markup in a table cell."""
    return s.replace("\\", "\\\\").replace("#", "\\#").replace("$", "\\$").replace("@", "\\@")


def cell(s: str) -> str:
    # Descriptions are already Typst-friendly (backticks for code). Types and constraints are escaped.
    return f"[{s}]"


def main() -> None:
    tables = {t.name: t for t in Base.metadata.sorted_tables}
    listed = [name for _, group in GROUPS for name, _ in group]
    missing_tables = set(tables) - set(listed)
    if missing_tables:
        raise SystemExit(f"Tables without a dictionary entry: {sorted(missing_tables)}")

    lines = ["// GENERATED by tools/gen_dictionary.py from the SQLAlchemy models. Do not edit by hand.",
             '#import "../template/lib.typ": *', ""]
    n = 0
    for group_title, group in GROUPS:
        lines.append(f"== {group_title}")
        lines.append("")
        for name, purpose in group:
            t = tables[name]
            n += 1
            lines.append(f"*Bảng `{name}`:* {purpose}")
            lines.append("")
            rows = []
            for col in t.columns:
                desc = DESC.get(name, {}).get(col.name) or COMMON.get(col.name)
                if desc is None:
                    raise SystemExit(f"No description for {name}.{col.name}")
                rows.append(f"    [`{col.name}`], [{esc(type_of(col))}], [{esc(constraints_of(col, t))}], [{desc}],")
            lines.append("#{")
            lines.append("set text(size: 10pt)")
            lines.append("tbl(")
            lines.append(f"  [Cấu trúc bảng `{name}`],")
            lines.append("  (3.2cm, 3.4cm, 3.3cm, 1fr),")
            lines.append("  ([Cột], [Kiểu], [Ràng buộc], [Mô tả]),")
            lines.append("  (")
            lines.extend(rows)
            lines.append("  ),")
            lines.append(")")
            lines.append("}")
            # Indexes and constraints are sets: sort them so every run writes the same file.
            idx = sorted(t.indexes, key=lambda i: i.name or "")
            cons = sorted((k for k in t.constraints if type(k).__name__ in ("UniqueConstraint", "CheckConstraint")
                           and not (type(k).__name__ == "UniqueConstraint" and len(k.columns) == 1)),
                          key=lambda k: (type(k).__name__, str(k.name), [c.name for c in k.columns]))
            extras = []
            for i in idx:
                cols = ", ".join(c.name for c in i.columns)
                kind = "chỉ mục duy nhất" if i.unique else "chỉ mục"
                if i.dialect_options["postgresql"].get("where") is not None:
                    kind += " từng phần"
                extras.append(f"{kind} `{i.name}` ({cols})")
            for k in cons:
                if type(k).__name__ == "UniqueConstraint":
                    extras.append(f"ràng buộc duy nhất ({', '.join(c.name for c in k.columns)})")
                else:
                    extras.append(f"ràng buộc kiểm tra `{k.name}`")
            if extras:
                lines.append("")
                lines.append("#[#set par(justify: false)")
                lines.append("_Chỉ mục và ràng buộc:_ " + "; ".join(extras) + ".]")
            lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT} ({n} tables)")


if __name__ == "__main__":
    main()
