#import "../template/lib.typ": *
#import "../meta.typ": meta

= Danh mục các lỗi ngầm và mức xử lý của đề tài <app:taxonomy>

Bảng dưới liệt kê các lỗi cụ thể thuộc ba nhóm quyết định ở @sec:bg-hidden: lỗi tái lập (nhóm L1), tám kiểu rò rỉ trong phân loại của Kapoor và Narayanan @kapoor2023leakage (nhóm L2) và ba lỗi của khâu triển khai (nhóm L3), cùng mức xử lý của đề tài đối với từng lỗi. Do phân loại của Kapoor và Narayanan xuất phát từ các bài báo khoa học nên nó thiên về lỗi của người làm thí nghiệm hơn là lỗi của nền tảng; đề tài chỉ dùng nó làm danh mục kiểm tra chứ không xem là khung lý thuyết.

#tbl(
  [Các lỗi ngầm theo nhóm và mức xử lý của đề tài],
  (1.5cm, 4.0cm, 2.5cm, 1fr),
  ([Nhóm], [Lỗi], [Mức xử lý], [Cách xử lý hoặc lý do không xử lý]),
  (
    [L1], [Bộ dữ liệu huấn luyện thay đổi hoặc không dựng lại được @pineau2021reproducibility], [Thiết kế ngăn chặn], [Bản chụp bất biến; tăng cường có hạt giống băm từ cấu hình, nên hai bản chụp cùng dữ liệu và cùng cấu hình giống nhau từng byte (MH-01). Việc tái lập *quá trình huấn luyện* (hạt giống, tính không tất định của GPU) không được bảo đảm.],
    [L2], [Cùng một mẫu ở cả tập huấn luyện và tập kiểm thử], [Thiết kế ngăn chặn (trùng nguyên văn)], [Kho dữ liệu loại trùng theo SHA-256 nên một tệp chỉ thuộc một tập. Các mẫu gần trùng (ảnh bị cắt, đổi kích thước) không được phát hiện.],
    [L2], [Không tách riêng tập để đánh giá: mô hình được chấm điểm trên dữ liệu huấn luyện], [Một phần], [Báo cáo đánh giá ghi lại tập đã dùng; nếu không có tập kiểm thử hay kiểm định, hệ thống đánh giá trên toàn bộ dữ liệu thay vì từ chối, nhưng điểm đó được đánh dấu "(train)" và không bao giờ được xếp hạng là lần chạy tốt nhất.],
    [L2], [Thống kê tiền xử lý học trên cả tập kiểm định và tập kiểm thử], [Thiết kế ngăn chặn (đã đo với dữ liệu dạng bảng)], [Mọi thống kê mà thao tác tiền xử lý của nền tảng hoặc của backend học từ dữ liệu chỉ được tính trên tập huấn luyện; giao diện không có tùy chọn nào để làm khác đi. MH-03 kiểm tra hai backend dạng bảng.],
    [L2], [Không độc lập giữa huấn luyện và kiểm thử (cùng bệnh nhân, cùng video, cùng người nói)], [Không], [Việc chia theo lớp (phân tầng), không chia theo nhóm.],
    [L2], [Rò rỉ theo thời gian], [Không], [Việc chia tập là ngẫu nhiên, không có phương án chia theo thời gian.],
    [L2], [Đặc trưng không hợp lệ (mang thông tin về nhãn)], [Không], [Không có kiểm tra nào trên nội dung của cột.],
    [L2], [Thiên lệch lấy mẫu], [Không], [Nằm ngoài khả năng của một nền tảng.],
    [L2], [Chọn đặc trưng trên cả hai tập], [Không áp dụng], [Nền tảng không có bước chọn đặc trưng.],
    [L3], [Chỉ số lớp được đọc thành tên sai ở nơi triển khai], [Thiết kế ngăn chặn], [Danh sách lớp được đọc từ chính mô hình đã huấn luyện, không từ bảng lớp (MH-02).],
    [L3], [Đầu vào được biến đổi khác lúc huấn luyện (cách đổi kích thước ảnh, công thức phổ âm thanh, bộ tách từ, chuẩn hóa của framework)], [Thiết kế ngăn chặn (kiểm thử phần mềm)], [Cách biến đổi được ghi vào `preprocessing.json`; máy khách từ chối một cách biến đổi mà nó không biết; gói xuất có mẫu chuẩn để tự kiểm tra. Được kiểm chứng bằng kiểm thử các máy khách sinh sẵn, không bằng thực nghiệm riêng.],
    [L3], [Tiền xử lý của bản chụp không được áp dụng lại khi phục vụ @breck2017mltestscore], [Thiết kế ngăn chặn (đã đo với dữ liệu dạng bảng)], [Các bước tiền xử lý của tập huấn luyện được lưu cùng bản chụp; dịch vụ suy luận và máy khách sinh sẵn áp dụng lại chúng trước công thức của mô hình (MH-03).],
  ),
) <tab:taxonomy>
