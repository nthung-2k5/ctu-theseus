# ĐẶC TẢ BÀI TOÁN

## 1. Phát biểu bài toán

**Bài toán.** Xây dựng một hệ thống web tự lưu trữ cho phép một người dùng không chuyên về học máy thực hiện trọn vẹn quy trình sau, chỉ bằng thao tác trên giao diện và không phải viết cấu hình hay mã huấn luyện:

> dữ liệu thô → dữ liệu đã gán nhãn → bản chụp dữ liệu bất biến → mô hình đã huấn luyện kèm số liệu đánh giá → dự đoán → sản phẩm có thể triển khai (tệp mô hình, bộ mã nguồn hoặc ứng dụng).

**Đầu vào.**

- Dữ liệu của người dùng thuộc một trong bốn nhóm: hình ảnh, văn bản, âm thanh hoặc dạng bảng (tệp tải lên, văn bản nhập trực tiếp hoặc tệp CSV).
- Nhãn do người dùng gán, hoặc cột nhãn có sẵn trong tệp CSV.
- Lựa chọn của người dùng: tác vụ của dự án, cách chia tập, thao tác tiền xử lý và tăng cường dữ liệu, mô hình nền (có sẵn hoặc mô hình riêng) và các siêu tham số.

**Đầu ra.**

- Bản chụp dữ liệu bất biến (tệp dữ liệu dạng cột kèm tệp mô tả) có thể dùng lại để huấn luyện nhiều lần.
- Lần huấn luyện đã hoàn tất, kèm chuỗi chỉ số theo thời gian và báo cáo đánh giá trên tập kiểm thử.
- Kết quả dự đoán cho một mẫu hoặc cho một tệp CSV.
- Gói xuất mô hình ở định dạng người dùng chọn, kèm mẫu chuẩn để tự kiểm tra.

**Vấn đề cần giải quyết.** Hệ thống phải xử lý đồng thời ba nhóm khó khăn: (1) *độ phức tạp*: ẩn cấu hình của framework học sâu sau một giao diện theo tác vụ; (2) *tính đúng đắn*: tránh rò rỉ dữ liệu giữa các tập, tránh gán sai nhãn khi xuất mô hình, bảo đảm thử nghiệm tái lập được; (3) *tính mở rộng và an toàn*: dễ thêm tác vụ, backend, định dạng xuất mới, và chấp nhận mô hình do người dùng đưa vào mà không để họ chạy mã tùy ý trên máy chủ.

## 2. Tác nhân và vai trò

| Tác nhân | Mô tả | Quyền chính |
|---|---|---|
| Khách | Chưa đăng nhập. | Đăng ký, đăng nhập. |
| Người dùng | Tài khoản có vai trò `user`. | Quản lý dự án, dữ liệu, bản chụp, lần huấn luyện, bản xuất, khóa API và mô hình riêng **của chính mình**. |
| Quản trị viên | Tài khoản có vai trò `admin`. | Mọi quyền của người dùng, cộng thêm: quản lý tài khoản, bật/tắt plugin và tác vụ, quản lý mô hình dùng chung, xem toàn bộ lần chạy, bản xuất và hàng đợi công việc. |
| Ứng dụng bên thứ ba | Chương trình gọi API bằng khóa API. | Gọi suy luận qua đường dẫn `/api/v1/**` trong phạm vi tài khoản sở hữu khóa. |
| Người dùng cuối của sản phẩm xuất | Người chạy ứng dụng PWA/Flutter hoặc devkit đã xuất. | Chạy suy luận trên thiết bị của mình; không tương tác với nền tảng. |
| Hệ thống (tác nhân nội bộ) | Bộ điều phối công việc, bộ dọn dẹp, bộ phục hồi khi khởi động. | Nhận việc từ hàng đợi, thực thi, phục hồi sau khi khởi động lại. |

Nguyên tắc phân quyền: tài nguyên của người khác luôn được trả về như **không tồn tại** (404), không phải "bị cấm" (403), để không lộ sự tồn tại của chúng. Tài khoản đầu tiên có vai trò quản trị được xác định qua danh sách email cấu hình, không có giao diện tạo quản trị viên đầu tiên.

## 3. Các tác vụ và loại dữ liệu cần hỗ trợ

Bảng đăng ký tác vụ định nghĩa 19 tác vụ thuộc bốn nhóm dữ liệu. Trong đó **13 tác vụ có thể huấn luyện** bằng backend Ludwig của đề tài; 6 tác vụ còn lại (phát hiện đối tượng, phân đoạn ảnh, phân đoạn âm thanh, phân cụm dữ liệu bảng, phát hiện bất thường dữ liệu bảng, nhúng văn bản) mới dừng ở mức khai báo trong bảng đăng ký và chưa có backend huấn luyện.

| Nhóm dữ liệu | Tác vụ có thể huấn luyện |
|---|---|
| Hình ảnh | Phân loại ảnh; mô tả ảnh (image captioning) |
| Văn bản | Phân loại văn bản; phân loại token; sinh văn bản; tóm tắt; chuỗi sang chuỗi; hỏi đáp |
| Âm thanh | Phân loại âm thanh; mô tả âm thanh; nhận dạng giọng nói |
| Dạng bảng | Phân loại; hồi quy |

Mỗi dự án gắn với **đúng một tác vụ**, và mỗi tác vụ thuộc **đúng một nhóm dữ liệu**. Tác vụ quyết định hình dạng của một mẫu dữ liệu (tệp, văn bản trực tiếp hoặc bản ghi), loại nhãn cần có, các cột của bản chụp và hợp đồng suy luận. Tiền xử lý và tăng cường dữ liệu áp dụng cho các tác vụ phân loại và hồi quy (nhãn không đổi sau biến đổi).

## 4. Yêu cầu chức năng

### 4.1. Tài khoản và truy cập

| Mã | Yêu cầu |
|---|---|
| FR-01 | Đăng ký, đăng nhập, đăng xuất, xem thông tin tài khoản hiện tại. |
| FR-02 | Phiên đăng nhập có thời hạn ngắn và tự làm mới; đăng xuất hoặc phát hiện dùng lại token làm mới thì thu hồi phiên. |
| FR-03 | Người dùng tạo, liệt kê và thu hồi khóa API để gọi suy luận từ chương trình bên ngoài. |

### 4.2. Dự án và dữ liệu

| Mã | Yêu cầu |
|---|---|
| FR-10 | Tạo, xem, đổi tên, xóa dự án; chọn tác vụ khi tạo. |
| FR-11 | Tải tệp lên kho dữ liệu của dự án; **cùng một nội dung chỉ được lưu một lần** trong mỗi dự án (loại trùng theo mã băm SHA-256). |
| FR-12 | Với văn bản và dạng bảng: nhập trực tiếp hoặc nhập từ tệp CSV; với hình ảnh và âm thanh: tải tệp. |
| FR-13 | Quản lý danh sách lớp của dự án (thêm, đổi tên, xóa, sắp xếp lại) với tác vụ phân loại. |
| FR-14 | Gán, sửa, xóa nhãn cho từng mẫu bằng giao diện phù hợp từng nhóm dữ liệu; gán nhãn hàng loạt. |
| FR-15 | Gán mẫu vào tập huấn luyện, kiểm định hoặc kiểm thử, thủ công hoặc tự động theo tỷ lệ. |
| FR-16 | Xem "sức khỏe" bộ dữ liệu: số mẫu đã/chưa gán nhãn, phân bố lớp, lớp quá ít mẫu, số mẫu trùng, thống kê riêng theo nhóm dữ liệu. |
| FR-17 | Xóa mẫu đơn lẻ hoặc hàng loạt. |

### 4.3. Bản chụp dữ liệu

| Mã | Yêu cầu |
|---|---|
| FR-20 | Tạo bản chụp từ bộ dữ liệu hiện tại: chốt các mẫu, nhãn và phép chia tập; kết quả **không thể sửa** sau khi tạo. |
| FR-21 | Chọn khi tạo bản chụp các thao tác **tiền xử lý** (hình ảnh: đổi cỡ, chuyển ảnh xám; văn bản: chữ thường, chuẩn hóa khoảng trắng; âm thanh: lấy mẫu lại, đơn kênh; dạng bảng: chuẩn hóa theo độ lệch chuẩn, đưa về khoảng min-max), và tập nào chịu tác động của từng thao tác. |
| FR-22 | Chọn thao tác **tăng cường dữ liệu** và số bản sao trên mỗi mẫu của tập huấn luyện (hình ảnh: lật, xoay, độ sáng, độ tương phản, độ bão hòa, làm mờ, cắt, nhiễu; văn bản: xóa, đổi chỗ, lặp từ, lỗi gõ; âm thanh: độ lợi, nhiễu, dịch thời gian, đổi tốc độ; dạng bảng: nhiễu, dao động tỷ lệ, bỏ đặc trưng). |
| FR-23 | Xem danh sách bản chụp và chi tiết (số mẫu theo tập, mẫu gốc/đã tiền xử lý/đã tăng cường); xóa bản chụp (xóa cả các mẫu sinh ra theo nó). |

### 4.4. Huấn luyện và đánh giá

| Mã | Yêu cầu |
|---|---|
| FR-30 | Liệt kê backend huấn luyện khả dụng cho dự án; mỗi backend cung cấp danh sách mô hình nền và siêu tham số có mô tả dễ hiểu. |
| FR-31 | Tạo lần huấn luyện từ một bản chụp với mô hình nền và siêu tham số đã chọn; cấu hình huấn luyện do hệ thống tự biên dịch. |
| FR-32 | Theo dõi trạng thái và chỉ số huấn luyện **theo thời gian thực**; kết nối lại sau khi mất kết nối thì nhận lại phần đã bỏ lỡ. |
| FR-33 | Hủy lần huấn luyện đang chạy; xóa lần huấn luyện. |
| FR-34 | Xem báo cáo đánh giá trên tập kiểm thử: với phân loại là độ chính xác, F1 từng lớp và F1 vĩ mô, ma trận nhầm lẫn; với hồi quy là MAE, RMSE, R²; xem danh sách mẫu dự đoán sai. Các tác vụ đầu ra dạng chuỗi (phân loại token, sinh văn bản, mô tả…) chưa có giao diện đánh giá riêng, chỉ báo cáo các chỉ số tổng quát mà Ludwig tính sẵn. |
| FR-35 | Tạo **quét siêu tham số** (nhiều lần huấn luyện với các tổ hợp khác nhau, theo chiến lược lưới hoặc ngẫu nhiên), xem kết quả và hủy. |
| FR-36 | Xác định epoch tốt nhất của một lần huấn luyện theo giá trị mất mát (`loss`) thấp nhất trên tập kiểm định, không phụ thuộc vào tác vụ. |

### 4.5. Suy luận

| Mã | Yêu cầu |
|---|---|
| FR-40 | Dự đoán một mẫu bằng một lần huấn luyện đã hoàn tất; đầu vào và đầu ra theo tác vụ. |
| FR-41 | Dự đoán hàng loạt: nhận tệp CSV, trả về tệp CSV đã chấm điểm. |
| FR-42 | Làm nóng mô hình trước khi dùng để giảm độ trễ lần gọi đầu. |
| FR-43 | Ứng dụng bên thứ ba gọi suy luận qua khóa API, có giới hạn tốc độ. |

### 4.6. Xuất mô hình

| Mã | Yêu cầu |
|---|---|
| FR-50 | Liệt kê định dạng xuất phù hợp với tác vụ và backend của lần huấn luyện. |
| FR-51 | Tạo bản xuất ở một trong các định dạng: **Mô hình** (ONNX, PyTorch export); **Devkit** (Python, TypeScript, C#, Java); **Ứng dụng** (PWA, Flutter). |
| FR-52 | Theo dõi trạng thái bản xuất (chờ, đang chuyển đổi, đang đóng gói, sẵn sàng, lỗi) và tải gói về khi sẵn sàng. |
| FR-53 | Mỗi gói kèm tệp tiền xử lý, danh sách lớp, hướng dẫn, mẫu chuẩn (`expected.json`) và cách tự kiểm tra (tập lệnh hoặc chức năng tích hợp trong ứng dụng). |
| FR-54 | Devkit và ứng dụng chỉ cung cấp cho mô hình có thể chuyển sang ONNX. |

### 4.7. Mô hình riêng

| Mã | Yêu cầu |
|---|---|
| FR-60 | Đăng ký mô hình riêng từ Hugging Face Hub hoặc bằng cách tải trọng số lên (tải thẳng lên kho đối tượng bằng URL ký sẵn). |
| FR-61 | Mô hình được kiểm tra tự động theo vòng đời *chờ tải lên → đã tải lên → đang kiểm tra → sẵn sàng / lỗi*, kèm thông báo lỗi người dùng hiểu và xử lý được; cho phép thử lại. |
| FR-62 | Mô hình riêng chỉ hiển thị trong bộ chọn mô hình của chủ sở hữu (hoặc của tất cả nếu do quản trị viên đăng ký dùng chung) và đúng tác vụ. |
| FR-63 | Xóa mô hình đã từng được lần huấn luyện sử dụng thì chuyển sang trạng thái lưu trữ, giữ lại tệp để các lần chạy cũ vẫn nạp và xuất được. |

### 4.8. Quản trị

| Mã | Yêu cầu |
|---|---|
| FR-70 | Quản lý người dùng: xem, đổi vai trò, vô hiệu hóa, thu hồi phiên và khóa API. Không cho phép tự hạ quyền, tự vô hiệu hóa, hay hạ/vô hiệu hóa quản trị viên hoạt động cuối cùng. |
| FR-71 | Bật/tắt backend, mô hình có sẵn, định dạng xuất, thao tác tiền xử lý và tăng cường dữ liệu, và cả tác vụ, trên toàn hệ thống hoặc cho riêng một tác vụ. Việc tắt chỉ ngăn **dùng mới**, không làm hỏng dự án, lần chạy hay bản xuất đã có. |
| FR-72 | Xem mọi lần huấn luyện và bản xuất của tất cả người dùng; hủy lần chạy, xếp lại bản xuất lỗi; xem trạng thái các hàng đợi và thông tin hệ thống. |
| FR-73 | Đăng ký và quản lý mô hình riêng dùng chung cho mọi người dùng. |

## 5. Yêu cầu phi chức năng

| Nhóm | Yêu cầu |
|---|---|
| **Tính tái lập** | Bản chụp bất biến; bản sao tăng cường sinh với hạt giống xác định theo (bản chụp, mẫu, thứ tự bản sao) nên dựng lại cho cùng kết quả; mô hình riêng từ Hub được ghim vào một commit cụ thể. |
| **Tính đúng đắn của dữ liệu** | Phép tiền xử lý cần "học" tham số (chuẩn hóa) chỉ học trên tập huấn luyện, kể cả khi áp dụng cho tập khác; tăng cường chỉ áp dụng cho tập huấn luyện; mẫu sinh ra luôn trỏ về mẫu gốc trong kho, không tạo chuỗi dẫn xuất. |
| **Tính đúng đắn của nhãn** | Thứ tự lớp khi xuất mô hình và khi báo cáo đánh giá phải lấy từ chính mô hình đã huấn luyện, không từ cơ sở dữ liệu. Bản xuất phải cho kết quả khớp mẫu chuẩn của nền tảng. |
| **Bảo mật** | Mật khẩu băm bằng argon2id; token truy cập ngắn hạn trong cookie HttpOnly; chống CSRF bằng `SameSite` và kiểm tra `Origin`; khóa API chỉ lưu dạng băm và có giới hạn tốc độ; kiểm tra vai trò quản trị từ cơ sở dữ liệu ở mỗi yêu cầu; tài nguyên của người khác trả 404. |
| **An toàn mô hình riêng** | Từ chối trọng số dạng pickle và mọi mã (`.bin`, `.pt`, `.pkl`, `.py`…), liên kết tượng trưng, đường dẫn thoát khỏi thư mục, mô hình cần `trust_remote_code`, kho Hub riêng tư hoặc bị khóa, và mô hình vượt dung lượng tối đa (mặc định 5 GiB, tính cả sau giải nén); kiểm tra lại mã băm khi dựng lại tệp. |
| **Độ tin cậy** | Công việc chạy lâu (huấn luyện, xuất, kiểm tra mô hình) đi qua hàng đợi lưu trong cơ sở dữ liệu với chuyển trạng thái có bảo vệ để không bị xử lý hai lần. Khi khởi động lại, hệ thống đánh dấu lỗi các lần huấn luyện đang chạy và xếp lại các việc xuất/kiểm tra dang dở. Huấn luyện không tự thử lại; xuất tự thử lại tối đa 3 lần. Lần huấn luyện mất nhịp tim sẽ bị đánh dấu lỗi. |
| **Hiệu năng** | Giao diện không bị chặn bởi công việc nền. Suy luận chạy ngay trong yêu cầu, giới hạn số lượt đồng thời; hết chỗ trả 503 kèm `Retry-After`; quá thời hạn (mặc định 600 giây) trả 504. Huấn luyện chạy lần lượt từng lần trên GPU. |
| **Khả năng mở rộng** | Thêm tác vụ = thêm một mục đăng ký; thêm backend, định dạng xuất, thao tác tiền xử lý hay tăng cường = thêm một lớp và khởi động lại; không đổi lược đồ cơ sở dữ liệu hay giao diện. |
| **Khả năng bảo trì** | Hợp đồng API sinh tự động từ mã nguồn và được kiểm tra không lệch bởi kiểm thử và CI; di trú lược đồ bằng Alembic; kiểm thử tự động cho dịch vụ backend. |
| **Khả năng sử dụng** | Cùng một quy trình cho mọi nhóm dữ liệu; tên và mô tả siêu tham số bằng ngôn ngữ dễ hiểu; thông báo lỗi chỉ rõ cách xử lý. |
| **Triển khai** | Chạy cục bộ bằng một lệnh; cần Docker, Postgres 18 và kho đối tượng tương thích S3; một nguồn gốc duy nhất cho giao diện và API (tránh CORS). |

## 6. Ràng buộc và giả định

**Ràng buộc kỹ thuật**

- Dịch vụ backend **phải chạy đúng một tiến trình** (một worker): bus sự kiện trong tiến trình, bộ giới hạn tốc độ khóa API, bộ nhớ đệm mô hình và GPU đều dựa vào điều này; không dùng `--reload` hay nhiều worker.
- Cần PostgreSQL 18 (dùng `uuidv7()` làm giá trị mặc định cột) và kho đối tượng tương thích S3.
- Huấn luyện học sâu cần GPU NVIDIA để đạt tốc độ thực tế; một lần chỉ chạy một lần huấn luyện.
- Chỉ có một backend huấn luyện hoàn chỉnh là Ludwig.
- Devkit và ứng dụng chỉ dùng ONNX, vì `torch_export` đòi hỏi PyTorch ở môi trường chạy, không phù hợp với client di động.
- Chưa tái hiện tiền xử lý và tăng cường của bản chụp ở bước suy luận hay xuất; mô hình chỉ nhận đúng dạng dữ liệu mà bản chụp đã chốt.
- Đầu ra huấn luyện không được ghi lại thành nhật ký; hệ thống không có tab nhật ký.

**Giả định**

- Người dùng tin cậy ở mức tài khoản thông thường, không phải đối tượng tấn công có đặc quyền; các kiểm tra an toàn tập trung vào dữ liệu và mô hình do người dùng đưa vào.
- Người dùng cung cấp dữ liệu có nhãn đủ chất lượng; nền tảng cảnh báo (lớp quá ít mẫu, mẫu trùng) nhưng không thay thế việc thu thập dữ liệu tốt.
- Việc nạp mô hình từ Hugging Face Hub cần mạng tới Hub.
- Triển khai ở quy mô một máy chủ, một nhóm người dùng nhỏ.

## 7. Các ca sử dụng chính

| Mã | Ca sử dụng | Tác nhân | Tóm tắt |
|---|---|---|---|
| UC-01 | Đăng ký và đăng nhập | Khách | Tạo tài khoản, nhận phiên đăng nhập. |
| UC-02 | Tạo dự án | Người dùng | Đặt tên, chọn tác vụ. |
| UC-03 | Nhập và gán nhãn dữ liệu | Người dùng | Tải lên hoặc nhập, tạo lớp, gán nhãn, chia tập, xem sức khỏe dữ liệu. |
| UC-04 | Tạo bản chụp | Người dùng | Chọn tiền xử lý và tăng cường, chốt thành bản chụp bất biến. |
| UC-05 | Huấn luyện mô hình | Người dùng | Chọn bản chụp, mô hình nền, siêu tham số; theo dõi chỉ số trực tiếp; có thể hủy. |
| UC-06 | Quét siêu tham số | Người dùng | Chạy nhiều lần huấn luyện, so sánh. |
| UC-07 | Xem đánh giá | Người dùng | Đọc chỉ số, ma trận nhầm lẫn, mẫu dự đoán sai. |
| UC-08 | Suy luận | Người dùng, ứng dụng bên thứ ba | Dự đoán một mẫu hoặc cả tệp CSV. |
| UC-09 | Xuất mô hình | Người dùng | Chọn định dạng, chờ đóng gói, tải về, tự kiểm tra bằng mẫu chuẩn. |
| UC-10 | Dùng mô hình riêng | Người dùng | Đăng ký, chờ kiểm tra, chọn trong bộ chọn mô hình khi huấn luyện. |
| UC-11 | Quản lý khóa API | Người dùng | Tạo, xem, thu hồi. |
| UC-12 | Quản trị người dùng và plugin | Quản trị viên | Phân quyền, bật/tắt tính năng, giám sát hàng đợi. |

**Kịch bản chính (UC-05, huấn luyện mô hình).**

1. Người dùng mở dự án, chọn một bản chụp và vào mẫu tạo lần huấn luyện.
2. Hệ thống liệt kê backend và mô hình nền được phép dùng cho tác vụ, kèm siêu tham số với giá trị mặc định.
3. Người dùng chọn mô hình, chỉnh siêu tham số và xác nhận.
4. Hệ thống kiểm tra các lựa chọn (kể cả việc plugin có đang bật và mô hình riêng có hợp lệ), ghi lần chạy vào hàng đợi và trả về ngay.
5. Bộ điều phối nhận việc bằng chuyển trạng thái có bảo vệ, tải bản chụp, biên dịch cấu hình và huấn luyện.
6. Trong khi chạy, chỉ số từng epoch được ghi thành sự kiện và đẩy tới trình duyệt.
7. Kết thúc, hệ thống đánh giá trên tập kiểm thử và lưu báo cáo; lần chạy chuyển sang hoàn tất.

**Luồng ngoại lệ.** Người dùng hủy ở bước 5–6: lần chạy dừng ở epoch tiếp theo và chuyển sang đã hủy. Máy chủ khởi động lại giữa chừng: lần chạy bị đánh dấu lỗi kèm lý do. Mô hình riêng chưa sẵn sàng hoặc bị tắt: yêu cầu bị từ chối ở bước 4.

## 8. Vòng đời các đối tượng chính

| Đối tượng | Các trạng thái và chuyển trạng thái |
|---|---|
| Bản xuất mô hình | chờ → đang chuyển đổi → đang đóng gói → **sẵn sàng** hoặc **lỗi** (tự thử lại tối đa 3 lần, cách nhau 30 giây). |
| Mô hình riêng | chờ tải lên → đã tải lên → đang kiểm tra → **sẵn sàng** hoặc **lỗi**; mô hình từ Hub bắt đầu từ *đã tải lên*. |
| Lần huấn luyện | được xếp hàng (`queued`) → đang chạy (`running`) → **thành công** (`succeeded`), **lỗi** (`failed`) hoặc **đã hủy** (`canceled`). |
| Bản chụp dữ liệu | nháp (`draft`) → đang dựng (`building`) → **sẵn sàng** (`ready`) hoặc **lỗi** (`failed`). |

Mọi chuyển trạng thái đều là thao tác so sánh-và-đổi (`UPDATE … WHERE status = …`): nếu không có dòng nào được cập nhật nghĩa là một bên khác đã xử lý trước, và kết quả đến muộn không bao giờ ghi đè trạng thái đã được phục hồi.

## 9. Quy tắc nghiệp vụ tổng hợp

1. Một dự án có đúng một tác vụ và không đổi tác vụ sau khi tạo.
2. Mẫu dữ liệu trùng nội dung trong cùng dự án chỉ lưu một lần; các mẫu sinh ra từ tiền xử lý hay tăng cường **không** được tính vào kho mẫu gốc và bị xóa cùng bản chụp.
3. Tiền xử lý **thay thế** mẫu gốc trong các tập được chọn; tăng cường **thêm** bản sao và chỉ cho tập huấn luyện.
4. Bản chụp không sửa được sau khi tạo; lần huấn luyện chỉ nhìn thấy dữ liệu mà bản chụp đã chốt.
5. Thứ tự lớp của mọi thứ đưa ra ngoài (bản xuất, báo cáo đánh giá, kết quả suy luận) lấy từ mô hình đã huấn luyện.
6. Một id mô hình riêng trong yêu cầu không bao giờ được tin cậy: phải được phân giải lại qua danh mục mô hình để kiểm tra quyền, trạng thái, tác vụ phù hợp và việc có đang bật.
7. Tắt plugin chỉ chặn việc dùng mới; việc đã có (lần chạy, bản xuất đã xếp hàng) vẫn tiếp tục.
8. Mô hình riêng đã được lần huấn luyện dùng thì chỉ lưu trữ chứ không xóa.

## 10. Tiêu chí chấp nhận

Hệ thống được xem là đáp ứng đặc tả khi:

1. Một người dùng mới có thể đi trọn quy trình UC-02 → UC-09 cho **mỗi nhóm dữ liệu** (hình ảnh, văn bản, âm thanh, dạng bảng) chỉ bằng giao diện, không viết cấu hình.
2. Với cùng bản chụp, cấu hình và hạt giống, dựng lại bản chụp cho cùng danh sách mẫu tăng cường.
3. Với mỗi định dạng xuất, kết quả chạy trên mẫu chuẩn khớp với kết quả suy luận của nền tảng trong sai số đã định.
4. Các thử nghiệm bảo mật chủ chốt cho kết quả đúng: truy cập tài nguyên người khác trả 404, tệp mô hình độc hại bị từ chối, tắt plugin không làm hỏng dữ liệu cũ.
5. Sau khi khởi động lại giữa chừng, các lần huấn luyện đang chạy được đánh dấu lỗi và các việc xuất dang dở được xếp lại, không có trạng thái mắc kẹt.
6. Bộ kiểm thử tự động của dịch vụ backend, kiểm tra kiểu và biên dịch giao diện, và kiểm tra hợp đồng API đều đạt.
