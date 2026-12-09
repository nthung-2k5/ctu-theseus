#import "../../template/lib.typ": *
#import "../../meta.typ": meta
#import "../../assets/figures/ch2.typ": *
#let e4b = json("../../experiments/results/e4b_plugin_registration.json")
#let layering = e4b.layering

== Kiến trúc plugin <sec:plugin-arch>

Giao diện không cần mã ở @sec:nocode-design chỉ có giá trị khi nó theo kịp những gì nền tảng làm được. Nếu mỗi tác vụ, framework hay định dạng xuất có trang giao diện và phần xử lý viết riêng, thì mỗi khả năng mới kéo theo việc sửa giao diện, sửa lược đồ cơ sở dữ liệu và sửa các khả năng đã có, và giao diện sẽ dần lệch khỏi những gì máy chủ thật sự hỗ trợ. #meta.product tránh điều này bằng cách đưa mọi thành phần mở rộng được về dạng *plugin*: một lớp tự mô tả mình (định danh, tên hiển thị, phạm vi áp dụng, các thiết lập kèm kiểu, giá trị mặc định và khoảng cho phép), còn giao diện và bước kiểm tra phía máy chủ đều đọc mô tả đó. Mục này trình bày cơ chế đăng ký (@sec:plugin-registry), cách một plugin xuất hiện trên giao diện (@sec:plugin-ui), hợp đồng của backend huấn luyện kèm ví dụ thêm một backend (@sec:plugin-backend), quy tắc phân tầng giữ cho plugin độc lập (@sec:layers) và giới hạn của cơ chế (@sec:plugin-limits). Mức độ mở rộng thực tế được đo ở @sec:test-extension.

=== Chín nhóm plugin và cơ chế đăng ký <sec:plugin-registry>

Cả chín nhóm plugin đều tuân theo một cơ chế đăng ký thống nhất (@fig:plugins). Mỗi nhóm kế thừa từ một lớp cơ sở định nghĩa phương thức `__init_subclass__`: mọi lớp con khai báo thuộc tính định danh `id` sẽ tự động được đăng ký vào đối tượng `Registry` của nhóm đó, trong khi các lớp trừu tượng trung gian không khai báo `id` chỉ đóng vai trò chia sẻ mã nguồn dùng chung. Ở lần tra cứu đầu tiên, `Registry` nạp toàn bộ mô-đun trong gói theo cơ chế nạp trễ (lazy loading). `Registry` từ chối các định danh (`id`) trùng nhau và cố định danh sách plugin sau khi khởi động. Mọi thay đổi về plugin có hiệu lực từ lần khởi động tiếp theo. Ngay khi khởi tạo ứng dụng, hàm `create_app()` kích hoạt kiểm tra danh mục đối với bốn nhóm cốt lõi (định dạng xuất, tiền xử lý, tăng cường dữ liệu và backend huấn luyện); nhờ đó, các lỗi nạp mô-đun hoặc xung đột định danh sẽ được phát hiện tức thì lúc khởi động thay vì phát sinh lỗi muộn khi có yêu cầu sử dụng. Năm nhóm còn lại (tác vụ, chỉ số đánh giá đại diện, chiến lược tìm kiếm siêu tham số, nguồn nhập mô hình tùy chỉnh và định dạng xuất bộ dữ liệu) được nạp theo nhu cầu ở lần truy vấn đầu tiên.

#fig-plugins() <fig:plugins>

#tbl(
  [Chín nhóm plugin],
  (2.8cm, 3.2cm, 4.9cm, 1fr),
  ([Nhóm], [Lớp cơ sở], [Việc lớp con phải làm], [Hiện có]),
  (
    [Tác vụ],
    [`Task`],
    [`id`, `label`, `modality`, `item_spec`, `annotation`, và (trừ tác vụ kế hoạch) `columns`, `output`, `input_fields`; `order` cho thứ tự trong bộ chọn],
    [17 tác vụ (5 ổn định, 9 thử nghiệm, 3 kế hoạch)],
    [Chỉ số đánh giá đại diện],
    [`HeadlineScore`],
    [`id` (khóa trong khối `overall` của báo cáo), `label`, `higher_is_better`, `order`],
    [9: entityF1, accuracy, map50, rocAuc, r2, rmse, mae, rougeL, silhouette],
    [Chiến lược quét],
    [`SweepStrategy`],
    [`id`, `label`, `description`, `trials(space, max_trials, rng)`],
    [5: grid, random, random_unique, balanced, one_at_a_time],
    [Nguồn mô hình riêng],
    [`ModelSource`],
    [`id`, `label`; kiểm tra tham chiếu (`normalize_ref`), `validate` (cố định phiên bản, băm), `fetch`, token của chủ (`token_for`), `worker_fetchable`],
    [2: hub, upload],
    [Backend huấn luyện],
    [`TrainerBackend`],
    [`supports`, `models`, `compile`, `train`, `evaluate`, `load`, `convert`; mô hình siêu tham số `Hyperparameters`; tùy chọn `custom_model_kinds`, `remote_custom_models`],
    [`pytorch` (6 tác vụ), `sklearn` (5), `yolo` (phân loại ảnh, phát hiện đối tượng), `video` (phân loại video), `llm` (4 tác vụ sinh văn bản)],
    [Định dạng xuất],
    [`ExportFormat`],
    [`id`, `label`, `group`, `artifact`, `assemble`],
    [8 định dạng: `onnx`, `hf_model`, bốn devkit, `pwa_app`, `flutter_app`],
    [Định dạng xuất bộ dữ liệu],
    [`DatasetExportFormat`],
    [`id`, `label`, `description`, `order`, `supports(task)`, `build(ctx)` sinh lần lượt các mục của tệp zip],
    [5: `table`, `yolo`, `coco`, `huggingface`, `raw`],
    [Tiền xử lý],
    [`Preprocessing`],
    [`id`, `modality`, `Params`, `apply` (xác định), tùy chọn `fit`],
    [11 thao tác (ảnh 2, văn bản 2, âm thanh 2, video 3, dạng bảng 2)],
    [Tăng cường dữ liệu],
    [`Augmentation`],
    [`id`, `modality`, `Params`, `apply` nhận `rng`, tùy chọn `prepare`],
    [25 thao tác (ảnh 9, văn bản 4, âm thanh 4, video 5, dạng bảng 3)],
  ),
)

@fig:class-plugins là sơ đồ lớp của chín lớp cơ sở nói trên. Các lớp này không kế thừa nhau và không biết đến nhau; điểm chung duy nhất là mỗi lớp cơ sở có một thể hiện `Registry[T]` riêng (khai báo trong cùng mô-đun) làm sổ đăng ký các lớp con. Vì mọi thuộc tính và phương thức đều ở cấp lớp, plugin không cần được khởi tạo thành đối tượng: nơi sử dụng tra lớp theo `id` rồi gọi trực tiếp phương thức của lớp.

#fig-class-plugins() <fig:class-plugins>

=== Từ plugin đến giao diện <sec:plugin-ui>

@fig:plugin-flow cho thấy khai báo của một plugin được dùng ở những đâu. Máy chủ liệt kê các plugin đã đăng ký, chỉ giữ lại những plugin áp dụng được cho tác vụ của dự án (`supports(task)`) và không bị quản trị viên tắt; giao diện tạo bộ chọn và biểu mẫu từ danh sách đó (@sec:nocode-forms). Khi người dùng gửi lựa chọn, máy chủ kiểm tra lại bằng *chính* mô hình tham số (`Params` hoặc `Hyperparameters`) và cùng bộ lọc, rồi công việc nền gọi phương thức của chính plugin. Vì giao diện và máy chủ đọc cùng một khai báo, biểu mẫu không thể đưa ra một thiết lập mà máy chủ không nhận, và một giá trị ngoài khoảng bị chặn ở cả hai nơi.

#fig-plugin-flow() <fig:plugin-flow>

@tab:plugin-ui liệt kê nơi người dùng gặp từng nhóm plugin. Với bảy trong chín nhóm, một plugin mới xuất hiện trên giao diện mà không phải sửa mã giao diện. Riêng tác vụ, bảng đăng ký tác vụ mà giao diện đọc là một tệp *sinh* từ mã máy chủ (`schema/task_registry.json`), nên cần chạy lại bước sinh tệp; biểu tượng và mô tả ngắn của tác vụ trong bộ chọn có giá trị mặc định khi chưa được khai báo. Nhóm nguồn mô hình riêng là ngoại lệ: biểu mẫu nhập mô hình tự liệt kê hai nguồn hiện có, nên một nguồn mới vẫn cần sửa giao diện.

#tbl(
  [Nơi người dùng gặp từng nhóm plugin],
  (3cm, 1fr, 1fr, 2.4cm),
  ([Nhóm], [Plugin khai báo], [Người dùng gặp ở], [Sửa giao diện]),
  (
    [Tác vụ], [Định danh, tên, loại dữ liệu, kiểu nhãn, các cột, dạng đầu vào và đầu ra khi suy luận], [Bộ chọn tác vụ khi tạo dự án; trang dữ liệu, gán nhãn và thử mô hình theo loại dữ liệu], [Không (sinh lại tệp bảng đăng ký)],
    [Backend huấn luyện], [Tác vụ hỗ trợ, danh mục mô hình nền, `Hyperparameters`, loại mô hình riêng nhận được], [Bộ chọn mô hình nền và biểu mẫu thiết lập ở trang tạo lần huấn luyện và quét], [Không],
    [Tiền xử lý, tăng cường], [Loại dữ liệu, `Params`], [Hộp thoại tạo bản chụp], [Không],
    [Định dạng xuất mô hình], [Nhóm, loại tệp mô hình cần (`artifact`)], [Thẻ "Use & share" của lần chạy, chỉ khi backend tạo được tệp đó], [Không],
    [Định dạng xuất bộ dữ liệu], [Tác vụ hỗ trợ], [Hộp thoại xuất bản chụp], [Không],
    [Chỉ số đại diện], [Tên, chiều tốt hơn, thứ tự ưu tiên], [Danh sách lần chạy, dấu lần chạy tốt nhất, so sánh lần chạy], [Không],
    [Chiến lược quét], [Tên, mô tả], [Bộ chọn chiến lược khi quét siêu tham số], [Không],
    [Nguồn mô hình riêng], [Có cần tham chiếu hay tệp tải lên, cách kiểm tra tham chiếu], [Biểu mẫu nhập mô hình], [Có],
  ),
) <tab:plugin-ui>

*Thiết lập bật/tắt của quản trị viên* là một bộ lọc chứ không phải thay đổi bảng đăng ký: plugin bị tắt biến mất khỏi các danh sách và bị từ chối ở bước kiểm tra công việc *mới*, nhưng phép tra theo định danh dùng để chạy công việc đã có không bị lọc, nên tắt một plugin không làm hỏng lần chạy hay bản xuất đang dở. Thiết lập có thể áp dụng cho mọi tác vụ hoặc cho riêng một tác vụ; thiết lập riêng được ưu tiên.

=== Hợp đồng của backend huấn luyện <sec:plugin-backend>

Nhóm backend huấn luyện có hợp đồng phức tạp nhất (@fig:class-backend). `compile` biến mô tả tác vụ, bản chụp và siêu tham số đã được kiểm tra (`HyperparamsBase`) thành cấu hình riêng của backend; `train` chỉ nhận một `TrainContext`, tức đường dẫn S3 và ba hàm gọi lại (gửi heartbeat, kiểm tra yêu cầu hủy, báo chỉ số), nên cùng một mã huấn luyện chạy được ở máy chủ lẫn máy huấn luyện từ xa; kết quả là một `LoadedModel` mà danh sách nhãn (`OutputSpec.labels`) lấy từ chính tệp mô hình; đây là cơ chế hiện thực nguyên lý N3 (@sec:p3).

#fig-class-backend() <fig:class-backend>

*Ví dụ: thêm một backend huấn luyện.* Người phát triển tạo một gói trong `plugins/backends/` và một lớp con của `TrainerBackend`:

+ Khai báo `id`, `label`, và `supports(task)` cho biết backend huấn luyện được tác vụ nào; `models(task)` trả về danh mục mô hình nền.
+ Khai báo `Hyperparameters`, một mô hình Pydantic kế thừa các thiết lập dùng chung; mỗi trường có kiểu, giá trị mặc định, khoảng cho phép và mô tả. Biểu mẫu trên giao diện được tạo từ chính các trường này, và một thiết lập backend không dùng được thì bị từ chối thay vì bị bỏ qua.
+ Cài đặt `compile`, biến tác vụ, bản chụp và thiết lập đã kiểm tra thành cấu hình riêng của backend, và ném `ConfigError` cho những lỗi người dùng có thể tự sửa.
+ Cài đặt `train` chỉ với `TrainContext`: đọc bản chụp từ kho đối tượng, báo chỉ số theo epoch (nên có mất mát trên tập kiểm định), và trả về mô hình mà danh sách lớp lấy từ chính tệp mô hình.
+ Cài đặt `load` và `convert`, và khai báo `artifacts`, tức các loại tệp mô hình backend tạo được.
+ Import thư viện học máy nặng bên trong thân phương thức chứ không ở đầu mô-đun, để việc liệt kê backend không đòi hỏi thư viện đó.

Sau khi khởi động lại dịch vụ, phần còn lại do nền tảng đảm nhận mà không phải sửa mã nào ngoài gói của backend: backend xuất hiện trong bộ chọn mô hình của các tác vụ nó hỗ trợ cùng biểu mẫu thiết lập của nó; thiết lập được kiểm tra trước khi đưa vào hàng đợi; lần chạy được xử lý qua hàng đợi, có thể chạy trên máy huấn luyện từ xa, được theo dõi trực tiếp, hủy được (backend gọi hàm kiểm tra yêu cầu hủy giữa các lô), được đánh giá và chấm điểm đại diện; mô hình được phục vụ qua API dự đoán; và các định dạng xuất cần loại tệp mà backend khai báo trong `artifacts` tự xuất hiện cho lần chạy đó. Năm backend hiện có (@tab:task-backends) đều có dạng này; chi phí thực tế khi thêm từng backend, kể cả phần mã dùng chung phải sửa, được đo ở @sec:test-extension.

=== Phân tầng mã nguồn <sec:layers>

Mã phía máy chủ được tổ chức thành nhiều tầng. Khi cần dùng mô-đun ở tầng khác, mỗi tầng chỉ được phép import mô-đun từ những tầng thấp hơn. @tab:layers tóm tắt các tầng. Quy tắc không nằm trong tài liệu mà trong một kiểm thử (`tests/test_layering.py`) đọc cây cú pháp của mọi tệp, kể cả các câu lệnh import nằm trong thân hàm (import trễ trong thân hàm vẫn cấu thành một quan hệ phụ thuộc), và báo lỗi nếu một tầng import mô-đun mà nó không được phép dùng. Mọi ngoại lệ được liệt kê trong kiểm thử kèm lý do, chẳng hạn một plugin được dùng `services.storage` (S3) và `services.plugin_settings` (thiết lập bật/tắt của quản trị viên) vì hợp đồng của backend cho phép hai dịch vụ này.

#tbl(
  [Phân tầng mã nguồn máy chủ và phạm vi import cho phép],
  (4.6cm, 1fr),
  ([Tầng], [Được import]),
  (
    [`core`],
    [Không import gì khác trong gói (hằng, `Registry`, nhóm luồng, đo lường, vết)],
    [`scoring`, `sweep_strategies`],
    [Chỉ `core`],
    [`tasks`],
    [`core`, kiểu liệt kê của cơ sở dữ liệu, `schemas`],
    [`domain`],
    [`core`, `schemas`, kiểu liệt kê, `tasks`, kiểu của `backends`; không có phiên cơ sở dữ liệu, không có HTTP],
    [Plugin: `backends`, `export`, `dataset_export`, `preprocessing`, `augmentation`, `model_sources`],
    [`core`, `domain`, `schemas`, cấu hình; ngoại lệ có lý do (S3, thiết lập bật/tắt của quản trị viên, và ở `export`/`model_sources` một phần mô hình dữ liệu; `dataset_export` không được đọc cơ sở dữ liệu)],
    [`services`],
    [Hầu hết các tầng trên và cơ sở dữ liệu; từ `jobs` chỉ được dùng bộ đăng ký hủy và bộ đánh thức dispatcher; không được import `routers` hay `worker`],
    [`jobs`, `worker`],
    [Như `services`, không được import `routers`],
    [`api` (`app`, `deps`, `lifespan`, `errors`, `routers`)],
    [Mọi tầng; và chỉ chính nó được import lớp HTTP],
  ),
) <tab:layers>

Đo trên mã ở commit được đánh giá: #layering.strictLayers tầng bị giới hạn chặt (chỉ được import những gì đã liệt kê) và #layering.looseLayers tầng chỉ bị cấm import ngược, trên #layering.importSites câu lệnh import giữa các tầng, với #layering.violations vi phạm (tập lệnh `e4b_plugin_registration.py`). Quy tắc có hai tác dụng khác. Thứ nhất, quy tắc đóng vai trò bằng chứng có thể kiểm chứng tự động cho nguyên lý N4 (@sec:p4): một plugin không thể ngầm phụ thuộc vào cơ sở dữ liệu hay lớp HTTP, nên thêm plugin không kéo theo sửa những nơi đó. Thứ hai, nó giữ được hợp đồng của máy huấn luyện từ xa: `train` chỉ truy cập kho đối tượng và các hàm gọi lại vì backend không có cách nào truy cập cơ sở dữ liệu.

=== Giới hạn của cơ chế plugin <sec:plugin-limits>

- *Loại dữ liệu và kiểu nhãn là danh sách đóng.* Các thao tác, trình gán nhãn và bước xây dựng bản chụp dựa vào chúng, nên một tác vụ cần loại dữ liệu hay kiểu nhãn mới vẫn đòi hỏi sửa mã ở những nơi đó và một migration thêm giá trị cho kiểu liệt kê.
- *Plugin nằm trong mã nguồn của nền tảng.* Không có cơ chế cài một plugin dưới dạng gói riêng, và danh sách plugin chỉ thay đổi sau khi khởi động lại.
- *Gói xuất phải được cài đặt lại ở mỗi ngôn ngữ.* Một thao tác tiền xử lý mới, hay một loại đầu vào mới của backend, chỉ là một lớp phía máy chủ, nhưng máy khách sinh sẵn ở sáu ngôn ngữ phải cài đặt lại thao tác đó (@sec:serving-design).
- *Giao diện chưa tự đọc danh sách nguồn mô hình riêng từ plugin* (@tab:plugin-ui).
