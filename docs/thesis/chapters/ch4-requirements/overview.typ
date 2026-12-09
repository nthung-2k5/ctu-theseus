#import "../../template/lib.typ": *
#import "../../meta.typ": meta
#import "../../assets/figures/ch1.typ": *

== Mô tả bài toán <sec:srs-overview>

=== Bối cảnh của sản phẩm

#meta.product là một hệ thống phần mềm độc lập, không nhằm thay thế bất kỳ nền tảng sẵn có nào. Hệ thống được cài đặt trên một máy chủ; người dùng và quản trị viên làm việc với hệ thống qua trình duyệt web. Khi cần thêm năng lực tính toán, hệ thống cho phép kết nối một hoặc nhiều *máy huấn luyện từ xa (remote worker)* để chia sẻ việc huấn luyện với máy chủ. @fig:context cho thấy hệ thống và các bên tương tác với hệ thống; kiến trúc và công nghệ bên trong được trình bày ở @ch:design.

#fig-context() <fig:context>

Ngoài người dùng và quản trị viên, hệ thống tương tác với ba bên: chương trình bên thứ ba gọi API dự đoán bằng khóa; Hugging Face Hub, khi nhập mô hình từ Hub và khi tải trọng số có sẵn lần đầu; và máy huấn luyện từ xa, vốn chỉ nhận việc và gửi kết quả về hệ thống. Các gói xuất mô hình (bộ mã nguồn, ứng dụng) chạy hoàn toàn ngoài hệ thống, trên thiết bị của người dùng cuối, và không gọi ngược về #meta.product.

=== Quy trình nghiệp vụ

@fig:process mô tả các bước người dùng thực hiện trên nền tảng. Người dùng tạo một dự án gắn với một tác vụ, đưa dữ liệu vào bản nháp, gán nhãn và chia tập, rồi chốt bản nháp thành một bản chụp bất biến (có thể kèm tiền xử lý và tăng cường dữ liệu). Mỗi lần huấn luyện đọc một bản chụp; khi huấn luyện xong, hệ thống tự đánh giá mô hình trên tập kiểm thử. Nếu kết quả chưa đạt, người dùng quay lại bổ sung hoặc sửa dữ liệu, tạo bản chụp mới, hoặc huấn luyện lại với thiết lập khác. Khi đạt, mô hình được dùng ngay trên nền tảng (thử trên giao diện, gọi API dự đoán) hoặc được xuất thành gói chạy độc lập.

#fig-process() <fig:process>

=== Các chức năng của sản phẩm

Các chức năng chính (sơ đồ use case và đặc tả ở @sec:srs-features):

- Quản lý tài khoản, phiên đăng nhập, khóa API và kết nối Hugging Face.
- Quản lý dự án; mỗi dự án gắn với một tác vụ và một bộ dữ liệu.
- Tải dữ liệu lên (tệp ảnh, âm thanh, video; văn bản trực tiếp; CSV; bộ dữ liệu định dạng YOLO) và loại bỏ dữ liệu trùng lặp dựa trên mã băm của nội dung.
- Gán nhãn: lớp, giá trị số, văn bản, nhãn cho từng từ, hộp bao; chia tập huấn luyện/kiểm định/kiểm thử; xem phân bố mẫu theo lớp và kiểm tra các vấn đề về chất lượng dữ liệu.
- Tạo bản chụp bất biến, tùy chọn kèm tiền xử lý và tăng cường dữ liệu; tải bản chụp về dưới dạng bộ dữ liệu (CSV/JSON Lines, YOLO, COCO, bố cục Hugging Face datasets hoặc bản chụp gốc).
- Huấn luyện mô hình và quét siêu tham số, trên máy chủ hoặc trên máy huấn luyện từ xa; theo dõi chỉ số trực tiếp; hủy lần chạy.
- Đánh giá mô hình (độ chính xác, F1, ma trận nhầm lẫn; mAP; MAE/RMSE/R²; chỉ số phân cụm và phát hiện bất thường) và xem các mẫu dự đoán sai.
- Suy luận trên một mẫu hoặc cả tệp CSV, bằng giao diện hoặc bằng khóa API.
- Xuất mô hình: tệp ONNX (mô hình ngôn ngữ: thư mục mô hình Hugging Face), devkit cho Python, TypeScript, C\# và Java, ứng dụng PWA và Flutter; chia sẻ ứng dụng PWA qua một đường dẫn công khai do nền tảng phục vụ.
- Nhập và dùng mô hình riêng (Hugging Face Hub, kể cả kho riêng tư, hoặc trọng số tải lên).
- Quản trị: người dùng, plugin và tác vụ, mô hình dùng chung, hàng đợi công việc, máy huấn luyện từ xa.

=== Loại dữ liệu và tác vụ

Bảng đăng ký khai báo 17 tác vụ trên 5 loại dữ liệu ở ba mức sẵn sàng (@tab:tasks). Tác vụ *ổn định* có đủ đánh giá, tiền xử lý và tăng cường; tác vụ *thử nghiệm* huấn luyện và suy luận được nhưng có thể thiếu một phần (ghi ở cột cuối); tác vụ *dự kiến* chỉ có khai báo và không tạo được dự án. Cả 14 tác vụ ngoài mức dự kiến đều huấn luyện được, và một dự án chỉ được tạo cho tác vụ đang có ít nhất một cách huấn luyện được bật (REQ-PROJ-01).

#tbl(
  [Các tác vụ theo loại dữ liệu và mức sẵn sàng],
  (2.4cm, 1fr, 2.7cm, 1fr),
  ([Loại dữ liệu], [Tác vụ], [Mức], [Giới hạn]),
  (
    [Hình ảnh], [Phân loại ảnh], [Ổn định], [],
    [], [Phát hiện đối tượng], [Thử nghiệm], [],
    [], [Phân đoạn ảnh], [Dự kiến], [],
    [Văn bản], [Phân loại văn bản], [Ổn định], [],
    [], [Phân loại token], [Thử nghiệm], [Một nhãn cho mỗi từ; mô hình nhập từ Hugging Face chỉ chạy được trong gói Python],
    [], [Sinh văn bản, tóm tắt, chuỗi sang chuỗi, hỏi đáp], [Thử nghiệm], [Cần mô hình ngôn ngữ do người dùng nhập; chỉ xuất được thành thư mục mô hình Hugging Face kèm mã Python],
    [], [Nhúng văn bản], [Dự kiến], [],
    [Âm thanh], [Phân loại âm thanh], [Ổn định], [],
    [], [Phân đoạn âm thanh], [Dự kiến], [],
    [Video], [Phân loại video], [Thử nghiệm], [Chỉ gói Python chạy được mô hình],
    [Dạng bảng], [Phân loại, hồi quy], [Ổn định], [],
    [], [Phân cụm], [Thử nghiệm], [Không cần nhãn],
    [], [Phát hiện bất thường], [Thử nghiệm], [Nhãn tùy chọn, chỉ dùng khi đánh giá],
  ),
) <tab:tasks>

=== Đặc điểm người sử dụng

#tbl(
  [Các nhóm người sử dụng],
  (3.2cm, 1fr, 4.4cm),
  ([Nhóm], [Đặc điểm], [Quyền chính]),
  (
    [Khách],
    [Chưa có tài khoản hoặc chưa đăng nhập.],
    [Đăng ký, đăng nhập.],
    [Người dùng (`user`)],
    [Nhóm quan trọng nhất: sinh viên, nhà nghiên cứu, nhóm nhỏ; biết dữ liệu của mình nhưng không nhất thiết biết học máy. Dùng thường xuyên, cần thông báo lỗi dễ hiểu.],
    [Quản lý dự án, dữ liệu, bản chụp, lần huấn luyện, bản xuất, khóa API, kết nối và mô hình riêng của chính mình.],
    [Quản trị viên (`admin`)],
    [Người vận hành hệ thống; quản lý tài khoản và plugin hoàn toàn trên giao diện, nhưng việc cài đặt máy chủ và máy huấn luyện từ xa đòi hỏi hiểu biết kỹ thuật cơ bản (dòng lệnh).],
    [Quản lý tài khoản, bật/tắt plugin và tác vụ, mô hình dùng chung, máy huấn luyện từ xa, xem toàn bộ lần chạy và hàng đợi.],
    [Chương trình bên thứ ba],
    [Chương trình gọi API dự đoán bằng khóa API do người dùng tạo.],
    [Suy luận trên các lần huấn luyện thuộc tài khoản sở hữu khóa, có giới hạn tốc độ.],
    [Máy huấn luyện từ xa],
    [Chương trình huấn luyện chạy trên một máy khác có GPU, xác thực bằng token do quản trị viên cấp.],
    [Nhận lần huấn luyện, gửi chỉ số và kết quả; không có quyền nào khác.],
    [Người dùng cuối của sản phẩm xuất],
    [Người chạy ứng dụng PWA/Flutter hoặc devkit đã xuất.],
    [Chạy suy luận trên thiết bị của mình; không tương tác với nền tảng.],
  ),
)

=== Môi trường vận hành

- *Phần cứng:* máy chủ có GPU NVIDIA để huấn luyện với tốc độ chấp nhận được; CPU vẫn chạy được nhưng chậm. Khi máy chủ không có GPU, việc huấn luyện có thể giao cho máy huấn luyện từ xa.
- *Hệ điều hành:* máy chủ chạy trên Windows (môi trường phát triển) hoặc Linux (bản triển khai chính thức). Bản Linux mới được chạy thử trên máy phát triển, chưa triển khai trên một máy chủ Linux thật.
- *Phần mềm phía người dùng:* một trình duyệt hiện đại; người dùng không cần cài thêm phần mềm nào. Phần mềm cần cài trên máy chủ được nêu ở @ch:implementation.
- *Mạng:* cần mạng tới Hugging Face Hub khi nhập mô hình từ Hub và khi tải trọng số có sẵn lần đầu; máy huấn luyện từ xa cần kết nối đi ra tới máy chủ và kho lưu trữ tệp của hệ thống.

=== Các ràng buộc về thực thi và thiết kế

- Tại mỗi thời điểm, máy chủ chỉ chạy một lần huấn luyện; mỗi máy huấn luyện từ xa cũng vậy. Năng lực huấn luyện được mở rộng bằng cách thêm máy huấn luyện từ xa, không bằng cách nhân bản máy chủ.
- Gói xuất chạy độc lập với nền tảng, trên mô hình định dạng ONNX. Gói cho mọi ngôn ngữ đều hỗ trợ phân loại, hồi quy, phát hiện đối tượng, phân cụm và phát hiện bất thường; video và mô hình văn bản nhập từ Hugging Face chỉ chạy trong gói Python. Mô hình ngôn ngữ không có gói theo ngôn ngữ, chỉ xuất được thành thư mục mô hình Hugging Face kèm mã Python.
- Tiền xử lý của bản chụp được áp dụng lại khi suy luận và trong gói xuất (tăng cường chỉ tạo thêm mẫu huấn luyện nên không cần áp dụng lại). Trong các gói xuất, thao tác video chỉ có ở gói Python; chỉ gói Python lặp lại bước nén lại ảnh JPEG nên với đầu vào JPEG, điểm số của gói khác có thể lệch nhẹ.
- Đầu ra của quá trình huấn luyện không được lưu thành nhật ký; hệ thống không có tab nhật ký.
- Giao diện viết bằng tiếng Anh; chưa có đa ngôn ngữ.

=== Các giả định và phụ thuộc

- Người dùng được tin cậy ở mức tài khoản thông thường; các kiểm tra an toàn tập trung vào dữ liệu và mô hình do người dùng đưa vào.
- Người dùng cung cấp dữ liệu có nhãn đủ chất lượng; hệ thống cảnh báo (lớp quá ít mẫu, mẫu trùng) nhưng không thay thế việc thu thập dữ liệu tốt.
- Hệ thống phụ thuộc các thư viện học máy mã nguồn mở của bên thứ ba (liệt kê ở @tab:versions) và vào Hugging Face Hub khi người dùng nhập mô hình; phiên bản các thư viện được cố định.
- Người vận hành máy huấn luyện từ xa được tin cậy ở mức được giao khóa truy cập kho lưu trữ tệp của hệ thống.
- Triển khai ở quy mô một máy chủ, một nhóm người dùng nhỏ.
