#import "../../template/lib.typ": *
#import "../../meta.typ": meta

== Các trường hợp kiểm thử chức năng <sec:test-functional>

Các trường hợp kiểm thử dưới đây được thực hiện trên giao diện của hệ thống đang chạy (môi trường ở @tab:test-environment), theo các use case ở @sec:uc-specs. Mã số của mỗi trường hợp gồm mã use case và số thứ tự.

*Cách thực hiện.* Các bước được một tập lệnh Playwright (`docs/thesis/experiments/functional/`) thực hiện trên trình duyệt Chromium như một người dùng: bấm, gõ, thả tệp, kéo chuột để vẽ hộp, chờ trạng thái đổi. Tập lệnh ghi điều nó quan sát được vào `docs/thesis/experiments/results/functional_cases.json` cùng mã commit của mã nguồn (#raw(func-data.source.commit)#if func-data.source.workingTreeClean == false [, kèm các thay đổi chưa được commit]); các bảng dưới đây đọc tệp này khi biên dịch, nên cột kết quả thực tế là điều đã thấy chứ không phải điều được mong đợi. Một trường hợp *đạt* khi kết quả thực tế đúng với kết quả mong đợi, *một phần* khi chỉ đúng một phần (phần còn lại được nêu ngay trong ô kết quả) và *không đạt* khi trái với kết quả mong đợi. 

*Môi trường chạy.* Hệ thống chạy trực tiếp, không dùng Aspire: dịch vụ bằng `uv run python main.py`, PostgreSQL 18 và RustFS trong container, giao diện là bản dựng được phục vụ bằng `vite preview`; huấn luyện chạy trên CPU. Có hai điều cần lưu ý: (1) trọng số huấn luyện trước của ResNet-18 được tải sẵn vào bộ nhớ đệm vì đường truyền chậm làm lần tải đầu vượt thời hạn heartbeat; (2) máy huấn luyện từ xa của HT-04 là một tiến trình thứ hai trên cùng máy.


#landscape[
=== Kiểm thử chức năng đăng ký, đăng nhập

#test-cases(
  [Kiểm thử chức năng đăng ký, đăng nhập],
  (
    ([FR-01_01], [Đăng ký với dữ liệu hợp lệ], [Chưa có tài khoản], [Họ tên: "Nguyễn Văn A"; email: "a\@example.com"; mật khẩu: "Matkhau123"], [1\. Mở trang đăng nhập, chọn "Register" \ 2\. Nhập dữ liệu, xác nhận mật khẩu \ 3\. Bấm gửi], [Tài khoản được tạo; chuyển tới danh sách dự án], ..res("FR-01_01")),
    ([FR-01_02], [Đăng ký với email đã tồn tại], [Đã có tài khoản a\@example.com], [Email: "A\@Example.com" (khác chữ hoa)], [1\. Chọn "Register" \ 2\. Nhập dữ liệu \ 3\. Bấm gửi], [Báo lỗi email đã được dùng; không tạo tài khoản], ..res("FR-01_02")),
    ([FR-01_03], [Đăng ký với mật khẩu quá ngắn], [Chưa có tài khoản], [Mật khẩu: "abc"], [1\. Chọn "Register" \ 2\. Nhập dữ liệu \ 3\. Bấm gửi], [Báo lỗi mật khẩu cần 8-128 ký tự], ..res("FR-01_03")),
    ([FR-01_04], [Đăng nhập sai mật khẩu], [Đã có tài khoản], [Email đúng; mật khẩu: "sai12345"], [1\. Chọn "Sign in" \ 2\. Nhập dữ liệu \ 3\. Bấm gửi], [Báo "sai email hoặc mật khẩu"; không đăng nhập], ..res("FR-01_04")),
    ([FR-01_05], [Đăng xuất], [Đang đăng nhập], [Không], [1\. Bấm đăng xuất \ 2\. Mở lại địa chỉ trang dự án], [Chuyển về trang đăng nhập], ..res("FR-01_05")),
  ),
)

=== Kiểm thử chức năng quản lý khóa API

#test-cases(
  [Kiểm thử chức năng quản lý khóa API],
  (
    ([FR-02_01], [Tạo khóa API], [Đang đăng nhập], [Tên khóa: "Script thử"], [1\. Mở trang "API keys" \ 2\. Bấm tạo, nhập tên \ 3\. Xác nhận], [Khóa đầy đủ hiện một lần kèm nút sao chép; danh sách có tiền tố của khóa], ..res("FR-02_01")),
    ([FR-02_02], [Gọi API dự đoán bằng khóa], [Có khóa; có lần chạy phân loại ảnh thành công], [Một ảnh JPEG], [1\. Gọi `POST /api/v1/predict/{run_id}` kèm khóa \ 2\. Đọc phản hồi], [Mã 200; trả về nhãn và độ tin cậy], ..res("FR-02_02")),
    ([FR-02_03], [Thu hồi khóa], [Khóa ở FR-02_01], [Không], [1\. Bấm thu hồi, xác nhận \ 2\. Gọi lại API như FR-02_02], [Khóa chuyển sang trạng thái đã thu hồi (REVOKED) và vẫn còn trong danh sách; lời gọi bị từ chối (401)], ..res("FR-02_03")),
  ),
)

=== Kiểm thử chức năng kết nối Hugging Face

#test-cases(
  [Kiểm thử chức năng kết nối Hugging Face],
  (
    ([FR-03_01], [Lưu token hợp lệ], [Có token Hugging Face], [Token đọc của tài khoản thử], [1\. Mở "Settings" > "Integrations" \ 2\. Dán token, lưu], [Hiện tên tài khoản và vài ký tự cuối của token], ..res("FR-03_01")),
    ([FR-03_02], [Lưu token sai], [Không], [Token: "hf_sai"], [1\. Dán token, lưu], [Báo token không hợp lệ; không lưu], ..res("FR-03_02")),
  ),
)

=== Kiểm thử chức năng quản lý dự án

#test-cases(
  [Kiểm thử chức năng quản lý dự án],
  (
    ([FR-04_01], [Tạo dự án hợp lệ], [Đang đăng nhập], [Tên: "Phân loại lá"; tác vụ: Image Classification], [1\. Bấm tạo dự án \ 2\. Nhập tên, chọn tác vụ \ 3\. Xác nhận], [Dự án xuất hiện trong danh sách; mở trang tổng quan dự án], ..res("FR-04_01")),
    ([FR-04_02], [Tạo dự án bỏ trống tên], [Đang đăng nhập], [Tên: ""], [1\. Bấm tạo dự án \ 2\. Chọn tác vụ, để trống tên \ 3\. Xác nhận], [Báo lỗi tên bắt buộc; không tạo dự án], ..res("FR-04_02")),
    ([FR-04_03], [Đổi tên dự án], [Dự án ở FR-04_01], [Tên mới: "Lá cây"], [1\. Mở thiết lập dự án \ 2\. Sửa tên, lưu], [Tên mới hiển thị ở danh sách], ..res("FR-04_03")),
    ([FR-04_04], [Xóa dự án], [Có một dự án thử], [Không], [1\. Chọn xóa dự án \ 2\. Xác nhận], [Dự án biến mất khỏi danh sách], ..res("FR-04_04")),
  ),
)

=== Kiểm thử chức năng tải lên dữ liệu

#test-cases(
  [Kiểm thử chức năng tải lên dữ liệu],
  (
    ([FR-05_01], [Tải thư mục ảnh theo cấu trúc lớp], [Dự án phân loại ảnh], [Thư mục `cat/`, `dog/`, mỗi lớp 20 ảnh], [1\. Mở "Add data" \ 2\. Kéo thả thư mục, xem lại \ 3\. Bấm "Upload"], [Khay tiến độ chạy; tổng kết 40 mẫu đã thêm; hai lớp được tạo theo tên thư mục], ..res("FR-05_01")),
    ([FR-05_02], [Tải lại cùng dữ liệu], [Sau FR-05_01], [Cùng thư mục], [1\. Kéo thả lại thư mục \ 2\. Xem bảng xem lại], [Mọi tệp được đánh dấu đã có và không được gửi], ..res("FR-05_02")),
    ([FR-05_03], [Lẫn tệp hỏng], [Dự án phân loại ảnh], [Một tệp văn bản đổi đuôi `.jpg` trong 10 ảnh], [1\. Kéo thả \ 2\. Bấm "Upload"], [Chỉ tệp hỏng báo lỗi, có nút thử lại; 9 ảnh còn lại được thêm], ..res("FR-05_03")),
    ([FR-05_04], [Nhập tệp CSV dạng bảng], [Dự án phân loại dữ liệu dạng bảng], [Tệp `wine.csv` (178 dòng), cột mục tiêu "class"], [1\. Mở "Add data", chọn tệp \ 2\. Chọn cột mục tiêu \ 3\. Bấm "Upload"], [Chưa có lớp: giao diện cảnh báo phải tạo lớp trước; sau khi tạo ba lớp, 178 mẫu được thêm và gán đúng lớp], ..res("FR-05_04")),
    ([FR-05_05], [Nhập bộ dữ liệu định dạng YOLO], [Dự án phát hiện đối tượng], [Thư mục YOLO hai lớp, có ảnh nền], [1\. Chọn "Import a YOLO dataset" \ 2\. Chọn thư mục, xem lại \ 3\. Bấm "Upload"], [Ảnh được nhập kèm hộp bao; ảnh nền được đánh dấu "không có đối tượng"], ..res("FR-05_05")),
  ),
)

=== Kiểm thử chức năng gán nhãn và quản lý lớp

#test-cases(
  [Kiểm thử chức năng gán nhãn và quản lý lớp],
  (
    ([FR-06_01], [Tạo nhiều lớp một lúc], [Dự án mới], ["a, b, c"], [1\. Mở thẻ lớp \ 2\. Nhập danh sách, lưu], [Ba lớp được tạo với màu khác nhau], ..res("FR-06_01")),
    ([FR-06_02], [Tạo lớp trùng tên], [Đã có lớp "a"], ["a"], [1\. Thêm lớp "a"], [Báo lỗi tên lớp đã tồn tại], ..res("FR-06_02")),
    ([FR-06_03], [Gán lớp hàng loạt], [Có 5 mẫu chưa gán], [Lớp "b"], [1\. Chọn 5 mẫu ở thẻ duyệt \ 2\. Chọn gán lớp "b"], [Thẻ lớp: lớp "b" tăng 5 mẫu, số mẫu chưa gán giảm 5], ..res("FR-06_03")),
    ([FR-06_04], [Vẽ và sửa hộp bao], [Dự án phát hiện đối tượng có ảnh], [Một hộp lớp "a"], [1\. Mở một ảnh \ 2\. Vẽ hộp, đổi lớp sang "b" \ 3\. Đóng rồi mở lại ảnh], [Hộp được lưu với lớp "b" và vị trí như đã vẽ], ..res("FR-06_04")),
    ([FR-06_05], [Gán một lớp cho cả ảnh trong dự án phát hiện đối tượng], [Dự án phát hiện đối tượng], [Chọn 3 ảnh], [1\. Chọn thao tác gán lớp hàng loạt], [Thao tác không có hoặc bị từ chối, vì lớp thuộc về từng hộp], ..res("FR-06_05")),
  ),
)

=== Kiểm thử chức năng quản lý bản nháp

#test-cases(
  [Kiểm thử chức năng quản lý bản nháp],
  (
    ([FR-07_01], [Lọc mẫu theo lớp và tập], [Bản nháp có 2 lớp, 3 tập], [Lớp "cat", tập train], [1\. Mở thẻ duyệt \ 2\. Chọn bộ lọc], [Chỉ hiện mẫu lớp "cat" thuộc tập train], ..res("FR-07_01")),
    ([FR-07_02], [Chia tập tự động có phân tầng], [Bản nháp 40 mẫu, 2 lớp], [Tỉ lệ 80/10/10, phân tầng theo lớp], [1\. Chọn chia tập tự động \ 2\. Đặt tỉ lệ, xác nhận], [Mỗi lớp có khoảng 16/2/2 mẫu ở ba tập], ..res("FR-07_02")),
    ([FR-07_03], [Xem báo cáo chất lượng dữ liệu], [Có một lớp chỉ 2 mẫu], [Không], [1\. Mở báo cáo chất lượng dữ liệu], [Cảnh báo lớp có ít hơn 3 mẫu; hiện phân bố lớp], ..res("FR-07_03")),
  ),
)

=== Kiểm thử chức năng tạo bản chụp

#test-cases(
  [Kiểm thử chức năng tạo bản chụp],
  (
    ([FR-08_01], [Tạo bản chụp không biến đổi], [Bản nháp ở FR-07_02], [Nhãn: "v1"], [1\. Mở tạo bản chụp \ 2\. Nhập nhãn, xác nhận], [Bản chụp chuyển sang sẵn sàng; số mẫu theo tập khớp bản nháp], ..res("FR-08_01")),
    ([FR-08_02], [Tạo bản chụp trùng nhãn], [Đã có "v1"], [Nhãn: "v1"], [1\. Tạo bản chụp với nhãn "v1"], [Báo lỗi nhãn đã tồn tại], ..res("FR-08_02")),
    ([FR-08_03], [Tạo bản chụp có tiền xử lý và tăng cường], [Bản nháp ở FR-07_02], [Đổi cỡ 224; lật ngang, 2 bản sao], [1\. Bật tiền xử lý, chọn đổi cỡ \ 2\. Bật tăng cường, chọn lật ngang, 2 bản sao \ 3\. Xác nhận], [Tập huấn luyện gấp 3 số mẫu gốc; tập kiểm định và kiểm thử không đổi], ..res("FR-08_03")),
    ([FR-08_04], [Sửa bản nháp sau khi chụp], [Có "v1"], [Xóa 2 mẫu khỏi bản nháp], [1\. Xóa 2 mẫu \ 2\. Mở chi tiết "v1"], [Số mẫu của "v1" không đổi], ..res("FR-08_04")),
  ),
)

=== Kiểm thử chức năng huấn luyện và quét siêu tham số

#test-cases(
  [Kiểm thử chức năng huấn luyện và quét siêu tham số],
  (
    ([FR-09_01], [Huấn luyện với thiết lập mặc định], [Có bản chụp "v1" sẵn sàng], [Tên: "run-1"; không đổi thiết lập nào], [1\. Mở tạo lần chạy \ 2\. Nhập tên, chọn "v1" \ 3\. Bấm chạy], [Lần chạy vào hàng đợi rồi chạy; kết thúc ở trạng thái thành công], ..res("FR-09_01")),
    ([FR-09_02], [Huấn luyện khi chưa có bản chụp], [Dự án chưa có bản chụp], [Không], [1\. Mở tạo lần chạy], [Nút chạy bị khóa, hiện "Build a snapshot first"], ..res("FR-09_02")),
    ([FR-09_03], [Siêu tham số ngoài khoảng], [Có "v1"], [Số epoch: 0], [1\. Mở thiết lập nâng cao \ 2\. Đặt epoch bằng 0 \ 3\. Bấm chạy], [Báo lỗi tại ô số epoch; không tạo lần chạy], ..res("FR-09_03")),
    ([FR-09_04], [Hủy lần chạy đang chạy], [Một lần chạy đang chạy], [Không], [1\. Bấm hủy, xác nhận], [Lần chạy chuyển sang "đã hủy" ngay], ..res("FR-09_04")),
    ([FR-09_05], [Quét siêu tham số dạng lưới], [Có "v1"], [Tốc độ học 0,001 và 0,01; kích thước lô 16 và 32], [1\. Mở trang quét \ 2\. Chọn giá trị, chiến lược "grid" \ 3\. Bấm chạy], [Sinh 4 lần chạy "tên - trial N"; bảng xếp hạng có 4 dòng], ..res("FR-09_05")),
  ),
)

=== Kiểm thử chức năng theo dõi chỉ số và đánh giá

#test-cases(
  [Kiểm thử chức năng theo dõi chỉ số và đánh giá],
  (
    ([FR-11_01], [Theo dõi biểu đồ trực tiếp], [Lần chạy đang huấn luyện], [Không], [1\. Mở trang lần chạy, thẻ chỉ số], [Biểu đồ thêm một điểm sau mỗi epoch], ..res("FR-11_01")),
    ([FR-11_02], [Xem báo cáo đánh giá], [Lần chạy ở FR-09_01 đã xong], [Không], [1\. Mở thẻ đánh giá], [Hiện độ chính xác, F1, ma trận nhầm lẫn và lưới mẫu dự đoán sai], ..res("FR-11_02")),
    ([FR-11_03], [So sánh hai lần chạy], [Có hai lần chạy thành công], [Không], [1\. Chọn hai lần chạy, mở so sánh], [Hiện chỉ số và cấu hình của hai lần chạy cạnh nhau], ..res("FR-11_03")),
  ),
)

=== Kiểm thử chức năng suy luận

#test-cases(
  [Kiểm thử chức năng suy luận],
  (
    ([FR-12_01], [Thử một ảnh], [Lần chạy phân loại ảnh thành công], [Một ảnh lớp "cat"], [1\. Mở thẻ "Try" \ 2\. Tải ảnh lên], [Hiện nhãn dự đoán và độ tin cậy], ..res("FR-12_01")),
    ([FR-12_02], [Dự đoán hàng loạt từ CSV], [Lần chạy dạng bảng thành công], [Tệp CSV 20 dòng, không có cột mục tiêu], [1\. Mở thẻ "Try" \ 2\. Tải tệp CSV], [Tải về tệp kết quả 20 dòng có cột dự đoán], ..res("FR-12_02")),
    ([FR-12_03], [Áp dụng lại tiền xử lý], [Lần chạy dạng bảng trên bản chụp có `Standardize`], [Một dòng dữ liệu thô của tập kiểm thử], [1\. Mở thẻ "Try" \ 2\. Nhập dòng dữ liệu thô], [Thẻ cho biết tiền xử lý được áp dụng tự động; dự đoán giống nhãn đúng của dòng], ..res("FR-12_03")),
  ),
)

=== Kiểm thử chức năng xuất mô hình

#test-cases(
  [Kiểm thử chức năng xuất mô hình],
  (
    ([FR-13_01], [Xuất ONNX], [Lần chạy phân loại ảnh thành công], [Định dạng: ONNX], [1\. Mở thẻ "Use & share" \ 2\. Chọn ONNX, tạo bản xuất \ 3\. Tải gói khi sẵn sàng], [Gói zip có `model.onnx`, `preprocessing.json` và `labels.txt` (mẫu chuẩn chỉ có trong gói devkit và ứng dụng)], ..res("FR-13_01")),
    ([FR-13_02], [Xuất Python devkit và tự kiểm tra], [Như trên], [Định dạng: Python devkit], [1\. Tạo và tải bản xuất \ 2\. Giải nén, chạy `python verify.py`], [`verify.py` báo khớp với `expected.json`], ..res("FR-13_02")),
  ),
)

=== Kiểm thử chức năng mô hình riêng

#test-cases(
  [Kiểm thử chức năng mô hình riêng],
  (
    ([FR-14_01], [Nhập mô hình công khai từ Hub], [Đang đăng nhập], [Một mô hình ViT phân loại ảnh công khai, định dạng safetensors], [1\. Mở "Imported models" \ 2\. Nhập tham chiếu Hub, xem trước \ 3\. Đặt tên, tạo], [Xem trước báo có trọng số an toàn; mô hình sẵn sàng và có trong bộ chọn mô hình nền], ..res("FR-14_01")),
    ([FR-14_02], [Tải lên mô hình chỉ có trọng số pickle], [Đang đăng nhập], [Tệp zip chứa `pytorch_model.bin`], [1\. Chọn tải tệp lên \ 2\. Chọn tệp zip], [Bị từ chối kèm lý do: không có trọng số an toàn], ..res("FR-14_02")),
  ),
)

=== Kiểm thử chức năng quản trị hệ thống

#test-cases(
  [Kiểm thử chức năng quản trị hệ thống],
  (
    ([FR-15_01], [Vô hiệu hóa người dùng], [Đăng nhập bằng quản trị viên; có tài khoản thử], [Tài khoản a\@example.com], [1\. Mở trang người dùng \ 2\. Vô hiệu hóa tài khoản \ 3\. Đăng nhập bằng tài khoản đó], [Đăng nhập bị từ chối; khóa API của tài khoản bị thu hồi], ..res("FR-15_01")),
    ([FR-15_02], [Tắt một backend], [Đăng nhập bằng quản trị viên], [Backend YOLO], [1\. Mở "Plugins & availability" \ 2\. Tắt YOLO \ 3\. Mở tạo lần chạy ở dự án phân loại ảnh], [YOLO không còn trong danh sách backend], ..res("FR-15_02")),
  ),
)

=== Kiểm thử hệ thống đầu-cuối <sec:test-system>

Năm kịch bản sau đi qua nhiều chức năng liên tiếp trên hệ thống thật (PostgreSQL, RustFS, trình duyệt; huấn luyện trên CPU), kiểm tra những điều mà kiểm thử từng chức năng không bao phủ: cả quy trình chỉ bằng giao diện (điều kiện C1), phục hồi sau khởi động lại, phát hiện đối tượng, máy huấn luyện từ xa và thêm dữ liệu có lỗi.


#test-cases(
  [Các kịch bản kiểm thử hệ thống đầu-cuối],
  (
    ([HT-01], [Quy trình đầy đủ trên giao diện với dữ liệu ảnh], [Tài khoản mới; GPU], [Hai lớp, khoảng 20 ảnh mỗi lớp], [1\. Tạo dự án Image Classification \ 2\. Tải dữ liệu, tạo bản chụp có tiền xử lý và tăng cường \ 3\. Huấn luyện ResNet-18, 3 epoch \ 4\. Xem đánh giá, thử một ảnh \ 5\. Xuất ONNX và Python devkit], [Mọi bước hoàn tất chỉ bằng giao diện; lần chạy thành công; gói xuất tải về được], ..res("HT-01")),
    ([HT-02], [Khởi động lại dịch vụ giữa chừng], [Một lần chạy đang chạy, một đang chờ trong hàng đợi, một bản xuất đang chuyển đổi], [Không], [1\. Dừng dịch vụ Python trên bảng điều khiển Aspire \ 2\. Khởi động lại], [Lần đang chạy chuyển lỗi, không tự chạy lại; lần đang chờ được nhận; bản xuất được đưa trở lại hàng đợi và hoàn tất], ..res("HT-02")),
    ([HT-03], [Phát hiện đối tượng từ bộ dữ liệu YOLO], [Dự án Object Detection], [Bộ YOLO hai lớp], [1\. Nhập bộ dữ liệu, sửa một hộp \ 2\. Tạo bản chụp, huấn luyện YOLO11n \ 3\. Xem đánh giá, thử một ảnh], [Báo cáo có mAP50; thẻ thử vẽ hộp dự đoán], ..res("HT-03")),
    ([HT-04], [Huấn luyện trên máy từ xa], [Máy thứ hai có GPU, truy cập được API và kho đối tượng], [Bản chụp sẵn sàng], [1\. Đăng ký máy, chạy tiến trình máy huấn luyện từ xa \ 2\. Tạo lần chạy; hủy một lần; tắt máy giữa một lần], [Lần chạy được máy từ xa nhận; chỉ số hiện trực tiếp; hủy dừng ở epoch kế tiếp; tắt máy làm lần chạy lỗi sau thời hạn heartbeat], ..res("HT-04")),
    ([HT-05], [Quy trình thêm dữ liệu với dữ liệu có lỗi], [Dự án phân loại ảnh], [200 ảnh, một ảnh nằm nhầm lớp, vài ảnh trùng, một tệp hỏng], [1\. Kéo thả thư mục, kéo ảnh nhầm sang lớp đúng \ 2\. Bấm Upload, đóng ngăn và chuyển trang \ 3\. Thả lại cùng dữ liệu], [Tóm tắt nêu tệp hỏng; công việc nền vẫn chạy khi đổi trang; lần thả thứ hai không gửi tệp trùng], ..res("HT-05")),
  ),
) <tab:test-system>
]
