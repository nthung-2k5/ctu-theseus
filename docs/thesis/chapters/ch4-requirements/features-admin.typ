#import "../../template/lib.typ": *

==== Mô hình riêng

#uc-spec(
  "FR-14",
  [Mô hình riêng],
  [Người dùng, Quản trị viên],
  [Không bắt buộc],
  [Cho phép huấn luyện trên mô hình mà nền tảng không có sẵn, lấy từ Hugging Face Hub hoặc từ tệp zip tải lên, một cách an toàn.],
  [Association: Người dùng (mô hình riêng), Quản trị viên (mô hình dùng chung). Extend: được mở rộng bởi Kết nối dịch vụ ngoài (FR-03). Include, Generalization: không có.],
  [
    + Người dùng mở trang "Imported models" và chọn nguồn: tham chiếu Hugging Face Hub hoặc tải tệp zip.
    + Hệ thống xem trước mô hình: kích thước, có trọng số an toàn (safetensors) không, loại mô hình suy ra từ `config.json`.
    + Người dùng đặt tên, xác nhận loại mô hình và tạo.
    + Hệ thống tải tệp về, kiểm tra mã băm và kiểm tra mô hình ở nền.
    + Khi sẵn sàng, mô hình xuất hiện trong bộ chọn mô hình nền khi huấn luyện.
  ],
  alt: [
    - 2a. Kho riêng tư mà người dùng chưa kết nối Hugging Face, hoặc mô hình chỉ có trọng số pickle hay cần mã riêng: hệ thống từ chối kèm lý do.
    - 4a. Kiểm tra lỗi: mô hình chuyển trạng thái lỗi kèm thông điệp.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-BYOM-01",
  [Đăng ký mô hình với tên (1-120 ký tự), mô tả (tối đa 2.000 ký tự), backend, loại mô hình và nguồn (hiện có Hugging Face Hub và tải lên). *Loại* mô hình quyết định nó dùng được cho tác vụ nào; không có danh sách tác vụ riêng: `hf_image` (phân loại ảnh), `hf_text` (phân loại văn bản), `hf_token` (gán nhãn theo từ), `hf_causal_lm` (bốn tác vụ sinh văn bản) và `hf_video` (phân loại video; VideoMAE, TimeSformer, ViViT). Phát hiện đối tượng, phân loại âm thanh và các tác vụ dạng bảng không nhận mô hình riêng.],
)
#req(
  "REQ-BYOM-02",
  [Xem trước khi nhập (chưa tạo bản ghi nào): với một kho Hub, hệ thống trả về commit sẽ được cố định, dung lượng, có trọng số `.safetensors` không và nội dung `config.json`; với tệp tải lên, đọc `config.json` trong zip. Kết quả dùng để gợi ý loại mô hình và báo sớm mô hình không dùng được.],
)
#req(
  "REQ-BYOM-03",
  [Với nguồn tải lên: yêu cầu URL có chữ ký tạm thời cho một tệp `.zip` chứa thư mục mô hình; từ chối tệp lớn hơn giới hạn (mặc định 5 GiB); sau khi tải, bước "hoàn tất" kiểm tra tệp đã có trên kho rồi đưa mô hình vào hàng đợi kiểm tra.],
)
#req(
  "REQ-BYOM-04",
  [Vòng đời của mô hình tùy chỉnh bao gồm các trạng thái: *chờ tải lên*, *đã tải lên*, *đang kiểm định*, *sẵn sàng* và *lỗi*(các mô hình nhập từ Hugging Face Hub khởi đầu ở trạng thái *đã tải lên*). Trong bước kiểm định, hệ thống cố định mã commit đối với kho Hub (hoặc tính mã băm toàn vẹn đối với tệp tải lên), sau đó lần lượt thực thi các kiểm tra an toàn tệp chung và kiểm tra tương thích riêng của từng backend. Mô hình vi phạm tiêu chuẩn sẽ bị đánh dấu thất bại ngay lập tức kèm thông báo lỗi có hướng dẫn khắc phục cụ thể; hệ thống chỉ tự động thử lại (tối đa 3 lần) đối với các sự cố hạ tầng bất ngờ (như gián đoạn kết nối mạng), đồng thời cho phép người dùng kích hoạt thử lại thủ công các mô hình ở trạng thái lỗi.],
)
#req(
  "REQ-BYOM-05",
  [Hệ thống kiên quyết từ chối các tệp trọng số định dạng pickle và mã nguồn thực thi (`.bin`, `.pt`, `.pkl`, `.py`...), liên kết tượng trưng (symlink), đường dẫn vượt cấp thoát thư mục (zip-slip), mô hình yêu cầu cờ `trust_remote_code`, tệp vượt ngưỡng dung lượng trước và sau khi giải nén (nhằm chống tấn công bom giải nén - zip bomb), cũng như các mô hình kiến trúc hai nhánh (dual-encoder) kiểu CLIP khi tác vụ yêu cầu mạng trích xuất đặc trưng ảnh (vision backbone). Ngoại lệ duy nhất đối với định dạng pickle cho phép một tệp `.pth` duy nhất trong gói nén tải lên được đọc ở chế độ chỉ nạp trọng số (không thực thi mã) và chuyển đổi tức thì sang định dạng `.safetensors`; toàn bộ các thành phần còn lại của hệ thống chỉ làm việc với `.safetensors`. Đối với nguồn Hugging Face Hub, hệ thống chỉ tải xuống tệp `.safetensors` cùng các tệp cấu hình dạng văn bản.],
)
#req(
  "REQ-BYOM-06",
  [Kho Hub riêng tư hoặc có điều kiện truy cập nhập được nếu chủ mô hình đã kết nối Hugging Face (REQ-INTG); việc tải dùng token của *chủ mô hình*. Mô hình dùng chung không bao giờ dùng token của ai nên phải là kho công khai.],
)
#req(
  "REQ-BYOM-07",
  [Một mô hình hoặc *dùng chung* (không có chủ, do quản trị viên quản lý) hoặc *riêng* của chủ sở hữu. Mô hình riêng của người khác không phân biệt được với mô hình không tồn tại (404, không bao giờ 403). Id `custom:{uuid}` trong yêu cầu không bao giờ được tin cậy: id luôn được phân giải lại qua danh mục mô hình.],
)
#req(
  "REQ-BYOM-08",
  [Các thuộc tính xác định mô hình (backend, loại, nguồn, phiên bản, tổng kiểm) bất biến sau khi tạo; chỉ sửa được tên, mô tả và trạng thái bật/tắt. Khi người dùng yêu cầu xóa một mô hình đã từng dùng để huấn luyện, hệ thống chuyển mô hình sang trạng thái lưu trữ, ẩn mô hình khỏi danh sách chọn và giữ lại tệp để các lần chạy trước vẫn có thể nạp hoặc xuất mô hình.],
)
#req(
  "REQ-BYOM-09",
  [Tệp mô hình chỉ được ghi xuống ổ đĩa qua một hàm xử lý duy nhất, tại một đường dẫn xác định (mã mô hình kèm phiên bản hoặc tổng kiểm), và SHA-256 được kiểm tra lại mỗi khi tệp được tạo lại; mọi nơi huấn luyện, nạp hoặc xuất một lần chạy đều đảm bảo tệp có mặt trước, kể cả sau khi khởi động lại làm mất thư mục tạm.],
)

==== Quản trị hệ thống

#uc-spec(
  "FR-15",
  [Quản trị hệ thống],
  [Quản trị viên],
  [Bắt buộc],
  [Cho người vận hành kiểm soát người dùng, các khả năng của nền tảng (plugin), hàng đợi công việc, mô hình dùng chung và máy huấn luyện từ xa.],
  [Association: Quản trị viên. Include, Extend: không có. Generalization: Quản trị viên kế thừa mọi use case của Người dùng.],
  [
    + Quản trị viên mở khu vực quản trị và xem trang tổng quan.
    + Quản trị viên tìm người dùng, đổi vai trò hoặc vô hiệu hóa tài khoản.
    + Quản trị viên bật hoặc tắt backend, mô hình, định dạng xuất, thao tác hoặc tác vụ.
    + Quản trị viên xem và hủy các lần chạy, đưa bản xuất lỗi trở lại hàng đợi, đăng ký mô hình dùng chung hoặc máy huấn luyện từ xa.
  ],
  alt: [
    - 2a. Vô hiệu hóa tài khoản: hệ thống thu hồi mọi phiên và khóa API của tài khoản đó.
    - 3a. Tắt một plugin: các danh sách và công việc mới không còn dùng được plugin đó; các công việc đã có vẫn chạy.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-ADMIN-01",
  [Mọi chức năng quản trị yêu cầu vai trò quản trị, được kiểm tra lại ở mỗi yêu cầu, nên việc nâng quyền, hạ quyền hay vô hiệu hóa có hiệu lực ngay từ yêu cầu kế tiếp. Người không phải quản trị viên nhận mã 403.],
)
#req(
  "REQ-ADMIN-02",
  [Quản lý người dùng: liệt kê (tìm theo tên hoặc email, lọc theo vai trò) kèm số dự án, lần chạy và khóa API; đổi vai trò; vô hiệu hóa và bật lại tài khoản; thu hồi mọi phiên; xem và thu hồi khóa API của người khác. Khi một tài khoản bị vô hiệu hóa, hệ thống thu hồi token làm mới và khóa API, đồng thời chặn đăng nhập; token truy cập đã cấp hết hạn sau tối đa 15 phút.],
)
#req(
  "REQ-ADMIN-03",
  [Hệ thống từ chối (400) việc tự hạ quyền hoặc tự vô hiệu hóa chính mình, và việc hạ quyền hoặc vô hiệu hóa quản trị viên hoạt động cuối cùng.],
)
#req(
  "REQ-ADMIN-04",
  [Bật/tắt theo loại: backend huấn luyện, mô hình có sẵn, định dạng xuất mô hình, định dạng xuất bộ dữ liệu, thao tác tiền xử lý, thao tác tăng cường và tác vụ; áp dụng cho mọi tác vụ hoặc riêng một tác vụ (thiết lập riêng theo tác vụ có độ ưu tiên ghi đè thiết lập chung). Không có bản ghi nghĩa là đang bật.],
)
#req(
  "REQ-ADMIN-05",
  [Thiết lập bật/tắt chỉ là *bộ lọc*: áp dụng khi liệt kê và khi kiểm tra công việc *mới*; không chặn công việc đã có. Dự án, lần chạy và bản xuất đã nằm trong hàng đợi của một thành phần đã bị vô hiệu hóa vẫn chạy và truy cập được.],
)
#req(
  "REQ-ADMIN-06",
  [Xem mọi lần huấn luyện và bản xuất của mọi người dùng (lọc theo trạng thái, email chủ sở hữu); hủy lần huấn luyện; đưa bản xuất lỗi trở lại hàng đợi; xem tổng quan hệ thống (số người dùng, dự án, lần chạy, bản xuất, mô hình nhập, backend) và tình trạng các hàng đợi.],
)
#req("REQ-ADMIN-07", [Quản trị viên đăng ký, sửa, bật/tắt và xóa mô hình dùng chung cho mọi người dùng (xem REQ-BYOM).])
#req(
  "REQ-ADMIN-08",
  [Quản lý máy huấn luyện từ xa: đăng ký (đặt tên, nhận token một lần), liệt kê kèm tình trạng trực tuyến, thông tin máy tự báo (tên máy, GPU, phiên bản, các backend) và lần chạy đang đảm nhận; bật/tắt; thu hồi (xem REQ-WORK-07). Danh sách lần chạy của quản trị cho biết mỗi lần chạy huấn luyện ở đâu.],
)
