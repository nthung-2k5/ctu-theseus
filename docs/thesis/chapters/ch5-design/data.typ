#import "../../template/lib.typ": *
#import "../../assets/figures/ch2.typ": *

== Thiết kế dữ liệu <sec:data-design>

=== Mô tả dữ liệu

Dữ liệu có cấu trúc nằm trong PostgreSQL 18, gồm 26 bảng do Alembic quản lý (lược đồ cơ sở là `0001_baseline`, kèm 19 bản migration sau đó). Các tệp lớn (mẫu dữ liệu, bản chụp, mô hình, gói xuất) nằm trong kho đối tượng, và cơ sở dữ liệu chỉ giữ khóa của chúng. Các bảng chia thành bốn miền: tài khoản và truy cập, dự án và dữ liệu, huấn luyện và đánh giá, xuất mô hình và mô hình riêng (@fig:er-account, @fig:er-data, @fig:er-training).

#fig-er-account() <fig:er-account>

#fig-er-data() <fig:er-data>

#fig-er-training() <fig:er-training>

*Các quyết định thiết kế dữ liệu:*

- *Khóa chính UUIDv7* do PostgreSQL sinh (`uuidv7()`, nên cần PostgreSQL 18): khóa có thứ tự theo thời gian nên chỉ mục B-tree ít bị phân mảnh, và sắp xếp theo khóa cũng chính là sắp xếp theo thời gian tạo. Riêng `run_events.seq` là số nguyên tăng tự động vì nó là mã sự kiện của luồng SSE; ID của lần huấn luyện được sinh phía ứng dụng vì khóa S3 của cấu hình cần ID trước khi chèn dòng.
- *Dự án - bộ dữ liệu 1:1:* khóa chính của `datasets` chính là mã dự án; mỗi dự án tạo kèm đúng một bộ dữ liệu và một bản nháp (`dataset_versions` có `version_tag` rỗng) trong cùng một giao dịch.
- *Bản nháp và bản chụp cùng một bảng:* `version_tag` rỗng là bản nháp, khác rỗng là bản chụp bất biến; cặp `(dataset_id, version_tag)` duy nhất. Thành viên và tập của mỗi phiên bản nằm ở `dataset_version_items` có khóa ngoại tới `dataset_items` kiểu `RESTRICT`: một mẫu mà bản chụp nào còn tham chiếu thì không thể xóa cứng, nên tính bất biến của bản chụp được bảo đảm thực sự chứ không chỉ theo quy ước. Khi người dùng "xóa" mẫu như vậy, hệ thống đặt `deleted_at` (xóa mềm).
- *Loại trùng bằng chỉ mục duy nhất từng phần:* chỉ mục duy nhất `(dataset_id, content_hash)` có điều kiện `source_item_id IS NULL`, nên chỉ mẫu gốc bị loại trùng; mẫu tiền xử lý và tăng cường (có `source_item_id`) không xung đột với mẫu gốc.
- *Mẫu dẫn xuất không tạo chuỗi:* `source_item_id` luôn trỏ thẳng về mẫu gốc, kể cả bản sao tăng cường tạo từ mẫu đã tiền xử lý. Cột `preprocessing` và `augmentation` (JSONB) ghi lại thao tác nào đã tạo ra mẫu đó; nhờ đó giao diện phân biệt được mẫu gốc, mẫu đã tiền xử lý và mẫu tăng cường.
- *Hộp bao là nhiều nhãn cho một mẫu:* mỗi hộp là một dòng `annotations` kiểu `bounding_box` mang `class_id`, với `label_structured = {x, y, w, h}` theo tỉ lệ của ảnh. Ảnh nền mang đúng một dòng không có lớp với `{"background": true}`. Mọi quy tắc (trong ảnh, kích thước dương, không trộn hộp với dấu không có đối tượng) được kiểm tra ở một mô-đun duy nhất; những nơi cần biết kiểu nhãn mang lớp của một tác vụ (bộ lọc mẫu, thống kê lớp, gộp lớp, báo cáo chất lượng dữ liệu) tra bảng đăng ký tác vụ thay vì gán cứng giá trị `classification`.
- *Ràng buộc đơn nhãn phân loại:* chỉ mục duy nhất từng phần trên `annotations(item_id)` khi `annotation_type = 'classification'`. Nếu không có chỉ mục này, hai yêu cầu gán nhãn đồng thời đều thấy "chưa có nhãn" và cùng chèn, khiến bản chụp ghi một nhãn không xác định vào tệp Parquet. Câu lệnh gán nhãn khai báo điều kiện lọc dưới dạng hằng số tường minh thay vì tham số truy vấn, nhằm tránh cơ chế tối ưu hóa của PostgreSQL chuyển sang kế hoạch thực thi tổng quát (generic plan) sau lần thực thi thứ năm - trường hợp khiến tham số trong mệnh đề `ON CONFLICT ... WHERE` không thể khớp với chỉ mục duy nhất có điều kiện (partial unique index).
- *Định danh plugin được lưu dưới dạng chuỗi và được API đối chiếu với danh mục plugin:* `projects.task`, `training_runs.backend`, `sweeps.backend`, `sweeps.strategy`, `exports.format`, `dataset_exports.format`, `plugin_settings.kind/plugin_id` đều là văn bản, không phải kiểu liệt kê của PostgreSQL, để thêm plugin không cần migration; việc kiểm tra giá trị hợp lệ được chuyển lên API, nơi giá trị được so với bảng đăng ký (mã tác vụ lạ trả về mã 422). Các thuộc tính có tập giá trị gắn chặt với logic nghiệp vụ (loại dữ liệu, kiểu nhãn, phân tập và trạng thái vòng đời) vẫn duy trì kiểu liệt kê gốc (`ENUM`) để cơ sở dữ liệu tự động thực thi ràng buộc toàn vẹn; đổi lại, việc mở rộng loại dữ liệu mới như video đòi hỏi thực hiện một bản migration (`ALTER TYPE ... ADD VALUE`).
- *Cột công việc dùng chung:* `training_runs`, `exports`, `dataset_exports` và `custom_models` cùng có `attempt`, `max_attempts`, `available_at`, `claimed_by`, `lease_expires_at`, `last_error`; cột `status` là khóa của công việc (xem @sec:arch-rationale).
- *Nơi huấn luyện là một khóa ngoại, không phải trạng thái:* `training_runs.worker_id` rỗng nghĩa là máy chủ huấn luyện. Máy huấn luyện từ xa bị thu hồi chỉ được đánh dấu (`revoked_at`) chứ không bị xóa, để lần chạy cũ vẫn cho biết nó đã huấn luyện ở đâu.
- *Bí mật được mã hóa ở tầng ứng dụng:* `user_integrations.token_encrypted` chứa bản mã; khóa chính ghép `(user_id, provider)` bảo đảm mỗi người một kết nối cho mỗi dịch vụ. Token của máy huấn luyện từ xa và khóa API chỉ được lưu dưới dạng băm.
- *Loại mô hình quyết định tác vụ:* `custom_models` không có cột danh sách tác vụ; tác vụ mà một mô hình dùng được suy ra từ `kind` qua backend, nên không thể lệch với khả năng thật của backend.
- *Sử dụng JSONB cho dữ liệu có cấu trúc linh hoạt (dynamic schema):* các thực thể có cấu trúc biến thiên theo tác vụ - gồm siêu tham số, cấu hình biên dịch, cấu hình tiền xử lý/tăng cường, báo cáo đánh giá và đặc trưng dạng bảng (có hỗ trợ chỉ mục GIN) - được lưu trữ bằng kiểu `JSONB`.
- *Cập nhật bảng tổng hợp chỉ số (metric projection) và phi chuẩn hóa:* bảng `training_metrics` (khóa chính ghép `(run, epoch, split, metric_name)`) đóng vai trò bảng tổng hợp tối ưu cho tác vụ vẽ biểu đồ, được cập nhật đồng thời với bảng nguồn `run_events` trong cùng một giao dịch để đảm bảo tính nhất quán tuyệt đối. Tương tự, bảng `run_evaluations` lưu thêm (phi chuẩn hóa) hai chỉ số phổ biến `accuracy` và `macro_f1` thành các cột riêng; điểm đánh giá hiển thị cho mọi tác vụ thì được chọn từ khối `overall` của báo cáo (@sec:srs-features, REQ-EVAL-07).
- *Xóa lan truyền (cascade delete) có kiểm soát:* Thao tác xóa dự án kích hoạt xóa lan truyền (cascade delete) toàn bộ bộ dữ liệu, bản chụp, mẫu dữ liệu, lần huấn luyện và bản xuất liên quan sau khi dịch vụ đã thu dọn các đối tượng S3 và bản ghi tham chiếu bị ràng buộc `RESTRICT`. Mô hình riêng đã được lần chạy dùng thì không xóa được (`ON DELETE RESTRICT`), chỉ lưu trữ.

=== Từ điển dữ liệu

Từ điển dữ liệu đầy đủ của 26 bảng (kiểu, khóa, ràng buộc, chỉ mục và mô tả từng cột) nằm ở @app:dictionary. Hệ thống sinh từ điển dữ liệu tự động từ các mô hình SQLAlchemy. Từ điển phản ánh lược đồ mà phiên bản mã nguồn đó khai báo.
