#import "../../template/lib.typ": *
#import "../../meta.typ": meta

== Thiết kế theo chức năng <sec:fn-summary>

Mỗi chức năng được mô tả theo mục đích, giao diện, các thành phần trên giao diện, dữ liệu được sử dụng và cách xử lý. Các mục tiếp theo trình bày đầy đủ mười hai nhóm chức năng. @tab:fn-summary tóm tắt chúng và điểm thiết kế đáng chú ý nhất của mỗi nhóm.

#tbl(
  [Tóm tắt thiết kế theo chức năng],
  (3.1cm, 3.3cm, 1fr, 2.2cm),
  ([Chức năng], [Màn hình chính], [Điểm thiết kế đáng chú ý], [Chi tiết]),
  (
    [Tài khoản, khóa API], [Đăng nhập; Cài đặt], [Token làm mới được thay mới sau mỗi lần dùng, theo họ, phát hiện dùng lại; khóa và token chỉ lưu băm.], [@sec:fn-auth],
    [Dự án], [Danh sách dự án; tổng quan dự án], [Dự án, bộ dữ liệu và bản nháp tạo trong một giao dịch; trang tổng quan thể hiện bốn bước của quy trình.], [@sec:fn-project],
    [Tải dữ liệu], [Trang Dữ liệu, ngăn "Add data"], [Chuẩn bị, rà soát rồi mới tạo công việc nền (khay tải lên); kiểm tra trước để không gửi lại tệp đã có; chia tập `auto` ngay ở trình duyệt; loại trùng theo mã băm; nhập CSV và bộ dữ liệu YOLO.], [@sec:fn-upload],
    [Lớp và gán nhãn], [Trang Dữ liệu (thẻ duyệt, thẻ lớp)], [Một trình soạn nhãn theo kiểu nhãn của tác vụ; vẽ hộp bao trên ảnh; ảnh nền là trạng thái riêng.], [@sec:fn-classes],
    [Bản nháp], [Trang Dữ liệu (thẻ phân bố)], [Thao tác trên "mọi mẫu khớp bộ lọc" được chia lô; chia tập phân tầng; báo cáo chất lượng dữ liệu.], [@sec:fn-draft],
    [Bản chụp], [Tạo bản chụp; chi tiết bản chụp], [Biểu mẫu tham số tạo từ mô tả của thao tác; yêu cầu phản hồi ngay, bản chụp được xây dựng ở nền; tải bản chụp về thành bộ dữ liệu theo định dạng plugin.], [@sec:fn-snapshot],
    [Huấn luyện, quét], [Tạo lần chạy], [Biên dịch và kiểm tra cấu hình *trước* khi đưa vào hàng đợi; quét là nhiều lần chạy thường, tổ hợp do một chiến lược plugin chọn.], [@sec:fn-train],
    [Theo dõi, đánh giá], [Lần chạy (thẻ chỉ số, đánh giá)], [SSE có phát lại; điểm đánh giá theo tác vụ; mẫu dự đoán sai.], [@sec:fn-eval],
    [Suy luận], [Lần chạy (thẻ thử)], [Chạy trong chính yêu cầu; một dịch vụ cho cả phiên và khóa API.], [@sec:fn-infer],
    [Xuất mô hình], [Lần chạy (thẻ "Use & share")], [Chuyển đổi một lần cho mỗi loại tệp; gói zip tái lập được kèm mẫu chuẩn; chia sẻ ứng dụng PWA qua đường dẫn công khai trên origin riêng.], [@sec:fn-export],
    [Mô hình riêng], [Mô hình nhập], [Xem trước rồi mới tạo; một hàm duy nhất ghi tệp xuống đĩa; kiểm tra an toàn trước kiểm tra của backend.], [@sec:fn-byom],
    [Quản trị], [Khu vực quản trị], [Quyền được đọc từ cơ sở dữ liệu ở mỗi yêu cầu; thiết lập bật/tắt là bộ lọc; máy huấn luyện từ xa.], [@sec:fn-admin],
  ),
) <tab:fn-summary>

*Một quy ước giao diện xuyên suốt:* Giao diện không cài đặt cứng logic đặc thù theo từng tác vụ hay plugin ngoài những gì máy chủ khai báo: bộ chọn tác vụ, trình soạn nhãn và ô nhập suy luận đọc bảng đăng ký tác vụ; biểu mẫu siêu tham số, tiền xử lý và tăng cường được tạo từ mô tả tham số của plugin (kiểu, khoảng, giá trị mặc định, giá trị biểu thị trạng thái vô hiệu hóa); danh sách định dạng xuất và mô hình nền là danh sách máy chủ trả về. Phần giao diện phải viết riêng là phần phụ thuộc vào *đặc trưng hiển thị* của từng loại dữ liệu, gồm lưới ảnh, bảng dữ liệu, trình phát âm thanh và video, khung vẽ hộp bao.
