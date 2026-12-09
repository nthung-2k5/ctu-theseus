#import "../../template/lib.typ": *
#import "../../assets/figures/ch1.typ": *

== Các yêu cầu chức năng <sec:srs-features>

=== Sơ đồ use case

Hệ thống có năm tác nhân: *Khách* (chưa có tài khoản), *Người dùng* (người xây dựng mô hình), *Quản trị viên* (người vận hành, cũng là một người dùng), *Chương trình bên thứ ba* (gọi API dự đoán bằng khóa) và *Máy huấn luyện từ xa* (nhận việc huấn luyện qua HTTP).

#fig-usecase() <fig:usecase>

@fig:usecase dùng ký hiệu UML: tác nhân là người dùng được vẽ dạng hình người, tác nhân là hệ thống khác được đánh dấu «system»; các use case nằm trong ranh giới hệ thống. Mũi tên nét đứt «include» chỉ một use case luôn được thực hiện như một phần của use case gốc (chẳng hạn mọi lần huấn luyện đều qua bước kiểm tra và biên dịch cấu hình, điều kiện C3 ở @sec:rq), còn «extend» chỉ một use case tùy chọn mở rộng use case gốc. Quản trị viên kế thừa mọi use case của người dùng. Hai nhóm use case chính được phân rã ở @fig:usecase-data và @fig:usecase-ml; đặc tả từng use case nằm ở @sec:uc-specs.

#fig-usecase-data() <fig:usecase-data>

#fig-usecase-ml() <fig:usecase-ml>


=== Đặc tả các use case <sec:uc-specs>

Mỗi use case được đặc tả bằng một bảng gồm tác nhân, mức độ cần thiết, mô tả, các mối quan hệ, luồng xử lý bình thường và các luồng luân phiên hoặc ngoại lệ. Dưới mỗi bảng là danh sách yêu cầu chi tiết, mỗi yêu cầu có một mã `REQ-...` để phần thiết kế, cài đặt và kiểm thử tham chiếu lại.

==== Quản lý tài khoản và phiên đăng nhập

#uc-spec(
  "FR-01",
  [Quản lý tài khoản và phiên đăng nhập],
  [Khách, Người dùng],
  [Bắt buộc],
  [Cho phép khách đăng ký tài khoản, người dùng đăng nhập, duy trì phiên làm việc an toàn và đăng xuất.],
  [Association: Khách (đăng ký), Người dùng (đăng nhập, đăng xuất). Include, Extend: không có. Generalization: Quản trị viên là một Người dùng.],
  [
+ Khách chọn "Register", nhập họ tên, email, mật khẩu và xác nhận mật khẩu.
+ Hệ thống kiểm tra dữ liệu, tạo tài khoản và trả về phiên đăng nhập (hai cookie HttpOnly).
+ Người dùng đã có tài khoản chọn "Sign in", nhập email và mật khẩu.
+ Hệ thống xác minh, tạo phiên và chuyển tới trang được yêu cầu.
+ Khi token truy cập hết hạn, trình duyệt tự dùng token làm mới để lấy cặp token mới.
+ Người dùng đăng xuất; hệ thống thu hồi token và xóa cookie.
  ],
  alt: [
- 2a. Email đã tồn tại: hệ thống báo lỗi (409), quay lại bước 1.
- 2b. Dữ liệu sai định dạng (email, độ dài mật khẩu): hệ thống báo lỗi tại ô tương ứng.
- 4a. Sai email hoặc mật khẩu: hệ thống báo cùng một thông báo (401) cho cả hai trường hợp.
- 4b. Tài khoản bị vô hiệu hóa: hệ thống từ chối đăng nhập (403).
- 1a, 3a. Vượt giới hạn số lần đăng ký hoặc đăng nhập: hệ thống từ chối (429) kèm `Retry-After`.
- 5a. Token làm mới đã qua sử dụng được gửi lại: hệ thống thu hồi cả họ token và yêu cầu đăng nhập lại.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-AUTH-01",
  [Đăng ký: tên dài 1-100 ký tự, email đúng định dạng và không quá 254 ký tự, mật khẩu dài 8-128 ký tự. Email được lưu dạng chữ thường; email đã tồn tại (không phân biệt hoa thường) bị từ chối bằng mã 409. Mật khẩu chỉ được lưu dưới dạng băm. Mỗi địa chỉ máy khách được đăng ký tối đa 5 lần trong một giờ.],
)
#req(
  "REQ-AUTH-02",
  [Đăng nhập: sai mật khẩu và email không tồn tại nhận cùng một thông báo (401) và cùng thời gian xử lý, để không lộ email nào đã đăng ký. Tài khoản bị vô hiệu hóa không đăng nhập được (403). Mỗi địa chỉ máy khách được thử đăng nhập tối đa 20 lần trong một phút; mỗi email được sai tối đa 10 lần trong 15 phút (lần đăng nhập đúng không bị tính). Khi vượt giới hạn, hệ thống trả về mã 429 trước khi thực hiện bất kỳ phép băm mật khẩu nào.],
)
#req(
  "REQ-AUTH-03",
  [Phiên gồm một token truy cập hiệu lực 15 phút và một token làm mới hiệu lực 30 ngày. Mã JavaScript của trang không đọc được cả hai token; token làm mới chỉ được gửi kèm các yêu cầu xác thực, không được gửi từ trang web khác, và máy chủ chỉ lưu giá trị băm của nó.],
)
#req(
  "REQ-AUTH-04",
  [Mỗi lần làm mới, token làm mới cũ bị thu hồi và một token mới được cấp trong cùng một "họ". Nếu nhận lại một token làm mới đã qua sử dụng, hệ thống coi đây là dấu hiệu lộ token, thu hồi mọi token làm mới cùng họ và yêu cầu người dùng đăng nhập lại. Tài khoản bị vô hiệu hóa không làm mới được phiên.],
)
#req("REQ-AUTH-05", [Đăng xuất thu hồi cả họ token của phiên hiện tại và xóa các cookie.])
#req(
  "REQ-AUTH-06",
  [Mọi yêu cầu ghi dùng cookie phải qua kiểm tra chống CSRF: header `Origin`, nếu có, phải trùng với máy chủ hoặc nằm trong danh sách cho phép; ngược lại, hệ thống trả về mã 403.],
)
#req(
  "REQ-AUTH-07",
  [Tài khoản có email nằm trong `OMNITRAIN_ADMIN_EMAILS` được nâng thành quản trị viên khi đăng ký hoặc đăng nhập; cơ chế này không bao giờ hạ cấp quyền hạn của bất kỳ tài khoản nào.],
)
#req(
  "REQ-AUTH-08",
  [Hệ thống luôn có quản trị viên từ lần khởi động đầu tiên: nếu cơ sở dữ liệu chưa có quản trị viên nào, một tài khoản được tạo sẵn với email `OMNITRAIN_ADMIN_EMAIL` (hoặc tài khoản thường đang dùng email đó được nâng quyền). Chỉ khi `ENVIRONMENT=development` mới có mật khẩu mặc định; với mọi giá trị khác, kể cả khi không đặt biến này, phải đặt `OMNITRAIN_ADMIN_PASSWORD`, nếu thiếu thì không tạo tài khoản nào. Các tài khoản quản trị viên đã có không bao giờ bị thay đổi.],
)

==== Quản lý khóa API

#uc-spec(
  "FR-02",
  [Quản lý khóa API],
  [Người dùng],
  [Bắt buộc],
  [Cho phép người dùng tạo, xem và thu hồi khóa API để chương trình bên ngoài gọi suy luận mà không cần phiên trình duyệt.],
  [Association: Người dùng. Include, Extend, Generalization: không có.],
  [
+ Người dùng mở trang "API keys" và chọn tạo khóa mới.
+ Người dùng nhập tên khóa và xác nhận.
+ Hệ thống sinh khóa, chỉ lưu giá trị băm, và hiển thị khóa đầy đủ một lần duy nhất.
+ Người dùng sao chép khóa; khóa xuất hiện trong danh sách với tiền tố, thời điểm tạo và lần dùng gần nhất.
  ],
  alt: [
- 2a. Tên dài quá 100 ký tự: hệ thống báo lỗi.
- 4a. Người dùng chọn thu hồi một khóa: hệ thống hỏi xác nhận, thu hồi mềm khóa đó; mọi lời gọi sau đó dùng khóa này bị từ chối (401).
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-KEY-01",
  [Tạo khóa với tên dài tối đa 100 ký tự. Khóa có dạng `thsk_` kèm 48 ký tự thập lục phân ngẫu nhiên, chỉ được trả về một lần khi tạo; hệ thống chỉ lưu băm SHA-256 và một tiền tố ngắn để nhận diện.],
)
#req(
  "REQ-KEY-02",
  [Liệt kê khóa của người dùng kèm tiền tố, thời điểm tạo và lần dùng gần nhất; thu hồi khóa là thu hồi mềm (giữ dấu vết).],
)
#req(
  "REQ-KEY-03",
  [Khóa chỉ dùng được cho `/api/v1/predict/**` và chỉ cho các lần huấn luyện thuộc tài khoản sở hữu khóa; mỗi khóa bị giới hạn 60 yêu cầu trong cửa sổ 60 giây (khi vượt, hệ thống trả về lỗi kèm `Retry-After`).],
)
#req("REQ-KEY-04", [Khi tài khoản bị vô hiệu hóa, mọi khóa của tài khoản đó bị thu hồi.])

==== Kết nối dịch vụ ngoài

#uc-spec(
  "FR-03",
  [Kết nối dịch vụ ngoài],
  [Người dùng],
  [Không bắt buộc],
  [Cho phép người dùng lưu token Hugging Face của mình để nhập mô hình từ kho riêng tư hoặc có điều kiện truy cập.],
  [Association: Người dùng. Extend: mở rộng use case Nhập mô hình riêng (FR-14). Include, Generalization: không có.],
  [
+ Người dùng mở trang "Settings", thẻ "Integrations".
+ Người dùng dán token Hugging Face và lưu.
+ Hệ thống kiểm tra token với Hugging Face, lưu token dưới dạng mã hóa.
+ Hệ thống hiển thị tên tài khoản Hugging Face và vài ký tự cuối của token.
  ],
  alt: [
- 3a. Token không hợp lệ: hệ thống từ chối và nêu lý do.
- 4a. Người dùng chọn ngắt kết nối: hệ thống xóa token đã lưu.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-INTG-01",
  [Lưu, xem trạng thái và xóa kết nối Hugging Face của chính người dùng. Token được kiểm tra với dịch vụ trước khi lưu; token không hợp lệ bị từ chối kèm lý do.],
)
#req(
  "REQ-INTG-02",
  [Token chỉ được lưu ở dạng mã hóa và không bao giờ được API trả về; giao diện chỉ hiển thị tên tài khoản và vài ký tự cuối. Một giá trị không giải mã được (khóa mã hóa đã đổi) được coi là chưa kết nối, không phải lỗi máy chủ.],
)
#req(
  "REQ-INTG-03",
  [Token của một người chỉ được dùng để tải mô hình *của chính người đó*; không bao giờ dùng cho mô hình dùng chung hay mô hình của người khác. Khi không có token, lời gọi tới Hub phải được đánh dấu rõ là ẩn danh, không được tự động dùng token cấu hình sẵn trên máy chủ.],
)

==== Quản lý dự án

#uc-spec(
  "FR-04",
  [Quản lý dự án],
  [Người dùng],
  [Bắt buộc],
  [Dự án là đơn vị làm việc gồm một tác vụ trên một bộ dữ liệu. Người dùng tạo, xem, đổi tên, sửa mô tả và xóa dự án của mình.],
  [Association: Người dùng. Include, Extend, Generalization: không có.],
  [
+ Người dùng chọn tạo dự án mới.
+ Người dùng nhập tên, mô tả (tùy chọn) và chọn tác vụ trong bộ chọn tác vụ.
+ Hệ thống kiểm tra tác vụ, tạo dự án cùng bộ dữ liệu và bản nháp trong một giao dịch.
+ Hệ thống chuyển tới trang của dự án mới.
  ],
  alt: [
- 2a. Bỏ trống tên: hệ thống báo lỗi.
- 3a. Tác vụ bị quản trị viên tắt hoặc không có backend khả dụng: hệ thống từ chối (422).
- 4a. Người dùng xóa dự án: hệ thống hỏi xác nhận, hủy các lần huấn luyện đang chạy, xóa tệp và dữ liệu của dự án.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-PROJ-01",
  [Tạo dự án với tên (bắt buộc), mô tả (tùy chọn) và tác vụ lấy từ bảng đăng ký (cột `projects.task` là văn bản chứa mã tác vụ; mã không có trong bảng đăng ký bị API từ chối). Tác vụ có thể khai báo các lớp mặc định, được tạo cùng dự án (phát hiện bất thường: `normal` và `anomaly`). Tác vụ phải đang được bật (không bị quản trị viên tắt) và phải có ít nhất một backend huấn luyện khả dụng hỗ trợ; ngược lại, hệ thống trả về mã 422. Dự án, bộ dữ liệu (1:1, mang loại dữ liệu của tác vụ) và bản nháp được tạo trong cùng một giao dịch.],
)
#req(
  "REQ-PROJ-02",
  [Tác vụ của dự án không đổi được sau khi tạo; chỉ tên và mô tả được sửa. Dự án đã tạo vẫn hoạt động bình thường nếu quản trị viên tắt tác vụ sau đó.],
)
#req(
  "REQ-PROJ-03",
  [Người dùng chỉ liệt kê và truy cập được dự án của chính mình; truy cập dự án của người khác nhận mã 403.],
)
#req(
  "REQ-PROJ-04",
  [Khi xóa dự án, hệ thống hủy các lần huấn luyện đang chờ hoặc đang chạy, xóa các tệp của dự án trong kho lưu trữ (bản chụp, mẫu, kết quả huấn luyện, gói xuất), rồi xóa các dòng dữ liệu theo tầng.],
)

==== Tải lên dữ liệu

#uc-spec(
  "FR-05",
  [Tải lên dữ liệu],
  [Người dùng],
  [Bắt buộc],
  [Đưa dữ liệu thô (tệp ảnh, âm thanh, video; văn bản; CSV; bộ dữ liệu YOLO) vào bản nháp của dự án qua ba bước: chuẩn bị, rà soát và tải lên ở chế độ nền.],
  [Association: Người dùng. Include: Loại mẫu trùng theo mã băm, Chia tập tự động. Extend: Nhập bộ dữ liệu định dạng YOLO. Generalization: không có.],
  [
+ Người dùng mở ngăn "Add data" ở trang Dữ liệu.
+ Người dùng kéo thả tệp, thư mục hoặc nhập văn bản, tệp CSV.
+ Giao diện đưa các mẫu vào khu vực chuẩn bị, đọc cấu trúc thư mục lớp và tập, băm từng tệp và hỏi máy chủ tệp nào đã có.
+ Người dùng rà soát, sửa lớp hoặc tập, rồi bấm "Upload".
+ Giao diện chia các mẫu chưa có tập theo tỉ lệ đã đặt và gửi dữ liệu bằng một công việc chạy nền; khay tiến độ hiển thị phần trăm và thời gian còn lại.
+ Hệ thống lưu mẫu, loại trùng, và giao diện hiển thị bảng tổng kết (đã thêm, đã có, lỗi).
  ],
  alt: [
- 3a. Tệp đã có trong bản nháp hoặc trùng nội dung với tệp khác: tệp không được gửi.
- 5a. Tệp quá lớn, sai định dạng hoặc không giải mã được: chỉ tệp đó bị từ chối; người dùng có thể thử lại riêng các tệp lỗi.
- 5b. Người dùng đóng ngăn hoặc chuyển trang: công việc nền vẫn tiếp tục; tải lại trang thì trình duyệt hỏi xác nhận.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-DATA-01",
  [Với tác vụ dạng tệp (hình ảnh, âm thanh, video): nhận nhiều tệp trong một lần gửi, mỗi tệp tối đa 50 MB (video: 200 MB, đọc từng tệp một để không giữ nhiều video trong bộ nhớ); loại nội dung chấp nhận do tác vụ quy định (ảnh JPEG, PNG; âm thanh WAV, MP3, FLAC, OGG; video MP4, WebM). Tệp quá lớn hoặc lỗi lưu trữ bị từ chối riêng, không làm hỏng cả lượt tải.],
)
#req(
  "REQ-DATA-02",
  [Mỗi mẫu mang một tập (huấn luyện, kiểm định hoặc kiểm thử) hoặc ở trạng thái `auto`, và tùy chọn một lớp. Tệp không nằm trong thư mục tập nào được coi là `auto`. Khi bấm Upload, các mẫu `auto` được chia ngẫu nhiên ngay ở trình duyệt theo tỉ lệ người dùng đặt (mặc định 80/10/10), có tùy chọn phân tầng theo lớp, bằng cùng thuật toán với việc chia tự động của máy chủ và chỉ tính trên các mẫu đang thêm; mẫu đã có trong bản nháp giữ tập cũ.],
)
#req(
  "REQ-DATA-03",
  [Loại trùng theo nội dung: trong cùng một dự án, hai tệp có cùng mã băm SHA-256 chỉ được lưu một lần; tải lại tệp trùng dùng lại mẫu cũ, không ghi đè nhãn đã có, và khôi phục mẫu nếu nó đã bị xóa mềm (soft delete: chỉ đánh dấu đã xóa, dữ liệu vẫn còn). Nhằm tránh truyền lại dữ liệu trùng lặp, trình duyệt băm từng tệp (SHA-256) và hỏi máy chủ những mã băm nào bản nháp đã có; tệp đã có, hoặc trùng nội dung với một tệp khác đang chờ, không được gửi. Phản hồi của máy chủ chỉ mang tính gợi ý: tệp không băm hay hỏi được vẫn được gửi và máy chủ vẫn loại trùng.],
)
#req(
  "REQ-DATA-04",
  [Với tác vụ văn bản và dữ liệu dạng bảng: thêm mẫu trực tiếp; nhập văn bản hàng loạt từ tệp `.txt`, `.md` (mỗi tệp một mẫu) hoặc `.csv`, `.tsv`, `.jsonl` (mỗi dòng một mẫu, người dùng chọn cột văn bản và cột nhãn); nhập tệp CSV cho dữ liệu dạng bảng (người dùng chọn cột mục tiêu; phân cụm không có cột mục tiêu, còn với phát hiện bất thường cột này là tùy chọn). Một lượt thêm mẫu được ghi theo lô; nếu lô vi phạm ràng buộc, hệ thống ghi nhận từng mẫu trong một điểm lưu giao dịch (savepoint) riêng, nên một mẫu lỗi không ảnh hưởng tới các mẫu khác và được báo lại kèm vị trí.],
)
#req(
  "REQ-DATA-05",
  [Nhãn trong tệp không khớp lớp nào được giữ ở trạng thái chưa gán thay vì chặn việc nhập; giao diện báo các tên lớp không khớp.],
)
#req(
  "REQ-DATA-06",
  [Với ảnh, hệ thống ghi kích thước và định dạng; ảnh thu nhỏ (128, 256, 512 điểm ảnh) được tạo ở lần yêu cầu đầu tiên rồi lưu lại; khi xóa mẫu, ảnh thu nhỏ cũng bị xóa.],
)
#req(
  "REQ-DATA-07",
  [Với video, hệ thống kiểm tra tệp giải mã được, ghi kích thước khung hình, thời lượng, số khung hình mỗi giây, số khung hình, định dạng chứa và bộ mã hóa, và trích một khung hình đại diện làm ảnh thu nhỏ. Tệp không giải mã được bị từ chối riêng.],
)
#req(
  "REQ-DATA-08",
  [Với phát hiện đối tượng, lượt tải lên nhận các hộp bao kèm theo từng tệp (không nhận một lớp chung cho cả lượt). Giao diện nhập được một bộ dữ liệu định dạng YOLO (thư mục ảnh, mỗi ảnh một tệp nhãn `.txt`, tên lớp trong `data.yaml` hoặc `classes.txt`): đọc tên lớp, đổi tọa độ tâm-kích thước sang góc-kích thước, giữ phép chia tập của bộ dữ liệu, tạo các lớp còn thiếu, và coi tệp nhãn rỗng là ảnh nền.],
)
#req(
  "REQ-DATA-09",
  [Mọi loại tác vụ dùng chung quy trình nhập dữ liệu ba bước: chuẩn bị (staging), rà soát, tải lên ở chế độ nền; hệ thống không gửi bất kỳ dữ liệu nào trước khi người dùng xác nhận Upload. Trong quá trình truyền tải, khay tiến độ hiển thị phần trăm hoàn thành, thời gian ước tính còn lại và tùy chọn hủy; khi hoàn tất, hệ thống hiển thị bảng tổng kết (số mẫu đã thêm, đã tồn tại, gặp lỗi và phân bố lớp) kèm tùy chọn thử lại riêng các tệp thất bại. Do tiến trình tải lên được quản lý trong bộ nhớ phiên trình duyệt, thao tác tải lại trang sẽ chấm dứt tiến trình và trình duyệt phải hiển thị hộp thoại xác nhận trước khi thực hiện. Các tệp tải lỗi được tách khỏi cây thư mục chuẩn bị và giữ trong danh sách quản lý của tác vụ nền cho tới khi người dùng chọn thử lại hoặc loại bỏ.],
)

==== Gán nhãn và quản lý lớp

#uc-spec(
  "FR-06",
  [Gán nhãn và quản lý lớp],
  [Người dùng],
  [Bắt buộc],
  [Tạo các lớp của dự án và gán nhãn cho từng mẫu theo kiểu nhãn của tác vụ: lớp, giá trị số, văn bản, nhãn cho từng từ hoặc hộp bao.],
  [Association: Người dùng. Include, Extend, Generalization: không có.],
  [
+ Người dùng mở thẻ lớp và tạo một hoặc nhiều lớp (mỗi dòng một tên).
+ Hệ thống lưu lớp, tự gán màu và hiển thị số mẫu theo từng tập.
+ Người dùng chọn một hoặc nhiều mẫu và gán lớp, hoặc mở một mẫu để sửa nhãn (vẽ hộp bao, gán nhãn cho từng từ, nhập giá trị).
+ Hệ thống kiểm tra và lưu nhãn.
  ],
  alt: [
- 2a. Tên lớp trùng trong dự án: hệ thống báo lỗi.
- 3a. Gán một lớp cho cả ảnh trong dự án phát hiện đối tượng: hệ thống từ chối, vì lớp thuộc về từng hộp.
- 4a. Hộp bao nằm ngoài ảnh, kích thước bằng 0 hoặc thiếu lớp: hệ thống từ chối (422).
- 4b. Người dùng xóa lớp: lớp bị xóa mềm; có thể gộp các mẫu của lớp đó vào lớp khác.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-LBL-01",
  [Mỗi lớp có tên duy nhất trong dự án (tối đa 100 ký tự), mô tả tùy chọn, màu hiển thị tự gán từ một bảng màu; hỗ trợ tạo hàng loạt từ danh sách phân tách bằng dòng hoặc dấu phẩy và lưu hàng loạt.],
)
#req(
  "REQ-LBL-02",
  [Xóa lớp là xóa mềm (`is_active = false`) để các nhãn đã gán không mất khóa ngoại; khi xóa có thể gộp các mẫu của lớp bị xóa vào lớp khác.],
)
#req(
  "REQ-LBL-03",
  [Trang Lớp hiển thị cho mỗi lớp tổng số mẫu và số mẫu theo từng tập, số mẫu chưa gán lớp; cảnh báo lớp có ít hơn 3 mẫu.],
)
#req(
  "REQ-LBL-04",
  [Gán lớp hàng loạt cho các mẫu được chọn (hoặc cho mọi mẫu khớp bộ lọc hiện tại). Mỗi mẫu có tối đa một nhãn phân loại; hai yêu cầu gán đồng thời không được tạo hai nhãn. Thao tác được xử lý theo lô để một lượt chọn hàng chục nghìn mẫu không chiếm một giao dịch kéo dài. Dự án phát hiện đối tượng từ chối thao tác này, vì ở đó lớp thuộc về từng hộp chứ không thuộc về ảnh.],
)
#req(
  "REQ-LBL-05",
  [Hỗ trợ nhãn theo loại tác vụ: lớp (phân loại), giá trị số (hồi quy, lưu dạng `{value: số}`), chuỗi văn bản tự do (các tác vụ sinh văn bản) và nhãn cho từng từ (phân loại token: mỗi từ, tách theo khoảng trắng, mang đúng một nhãn lấy từ các lớp của dự án; nhãn được gán từng từ một trong ngăn chi tiết của mẫu và được kiểm tra khớp với văn bản). Thêm, sửa tại chỗ và xóa nhãn của từng mẫu. Phân cụm không có nhãn, nên giao diện không hiện thẻ lớp; với phát hiện bất thường, nhãn là tùy chọn, mẫu chưa gán nhãn vẫn được dùng để huấn luyện.],
)
#req("REQ-LBL-06", [Với tác vụ không dùng lớp (ví dụ hồi quy), mọi thao tác gán lớp bị từ chối bằng mã 400.])
#req(
  "REQ-LBL-07",
  [Hộp bao: mỗi hộp là một nhãn riêng mang một lớp, lưu góc trên trái và kích thước `{x, y, w, h}` dưới dạng tỉ lệ (0 đến 1) của ảnh *như được hiển thị* (đã áp dụng hướng EXIF), để hộp không phụ thuộc kích thước điểm ảnh. Hộp nằm ngoài ảnh, có kích thước bằng 0 hoặc thiếu lớp bị từ chối (422). Người dùng vẽ, kéo, đổi cỡ, đổi lớp và xóa hộp trực tiếp trên ảnh.],
)
#req(
  "REQ-LBL-08",
  [Ảnh không có đối tượng nào là một mẫu huấn luyện hợp lệ và phải phân biệt được với ảnh chưa ai gán nhãn: nó mang đúng một dấu "không có đối tượng", không gắn lớp. Một ảnh không thể vừa có hộp vừa có dấu không có đối tượng. Bộ lọc mẫu, thống kê lớp, gộp lớp và báo cáo chất lượng dữ liệu đếm theo kiểu nhãn của tác vụ (hộp bao với phát hiện đối tượng), không mặc định là nhãn phân loại.],
)

==== Quản lý bản nháp dữ liệu

#uc-spec(
  "FR-07",
  [Quản lý bản nháp dữ liệu],
  [Người dùng],
  [Bắt buộc],
  [Duyệt, lọc, chia tập, xóa mẫu và xem báo cáo chất lượng dữ liệu của bản nháp trước khi chốt thành bản chụp.],
  [Association: Người dùng. Include, Extend, Generalization: không có.],
  [
+ Người dùng mở thẻ duyệt ở trang Dữ liệu.
+ Hệ thống liệt kê mẫu của bản nháp có phân trang.
+ Người dùng lọc theo tập, lớp, trạng thái nhãn hoặc tìm theo tên tệp.
+ Người dùng chọn mẫu và thực hiện thao tác: đổi tập, chia tập tự động (có phân tầng theo lớp), gán lớp hoặc xóa.
+ Người dùng mở báo cáo chất lượng dữ liệu để xem phân bố lớp, lớp quá ít mẫu và mẫu trùng.
  ],
  alt: [
- 4a. Xóa mẫu đang được một bản chụp sử dụng: mẫu chỉ bị xóa mềm, bản chụp vẫn giữ nguyên.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-DRAFT-01",
  [Liệt kê mẫu của bản nháp (hoặc của một bản chụp) có phân trang; lọc theo tập, lớp, đã/chưa gán nhãn, mẫu gốc hay mẫu tăng cường, tìm theo tên tệp; sắp xếp theo thời gian hoặc tên tệp.],
)
#req("REQ-DRAFT-02", [Gán lại tập cho các mẫu được chọn hoặc cho mọi mẫu khớp bộ lọc.])
#req(
  "REQ-DRAFT-03",
  [Chia tập tự động theo tỷ lệ huấn luyện/kiểm định/kiểm thử; có tùy chọn phân tầng theo lớp để mỗi lớp giữ cùng tỷ lệ ở các tập (chỉ áp dụng cho lớp có đủ số mẫu).],
)
#req(
  "REQ-DRAFT-04",
  [Xóa mẫu đơn lẻ hoặc hàng loạt. Mẫu đang được một bản chụp tham chiếu không bị xóa cứng (hard delete) mà bị xóa mềm (`deleted_at`), vì khóa ngoại từ bản chụp là `RESTRICT`: chính ràng buộc này bảo đảm bản chụp thật sự bất biến.],
)
#req(
  "REQ-DRAFT-05",
  [Báo cáo chất lượng dữ liệu của bản nháp gồm: số mẫu, số mẫu đã/chưa gán nhãn, phân bố lớp, các lớp quá ít mẫu, số mã băm trùng, và thống kê riêng theo loại dữ liệu (ảnh, âm thanh, văn bản, dạng bảng).],
)

==== Tạo bản chụp dữ liệu

#uc-spec(
  "FR-08",
  [Tạo bản chụp dữ liệu],
  [Người dùng],
  [Bắt buộc],
  [Chốt bản nháp thành một phiên bản bất biến dùng để huấn luyện, tùy chọn kèm tiền xử lý và tăng cường dữ liệu; bản chụp đã sẵn sàng có thể được tải về dưới dạng bộ dữ liệu.],
  [Association: Người dùng. Extend: Tiền xử lý dữ liệu, Tăng cường dữ liệu, Xuất bộ dữ liệu. Include, Generalization: không có.],
  [
+ Người dùng mở trang tạo bản chụp và nhập nhãn phiên bản.
+ Người dùng bật tiền xử lý, tăng cường (nếu cần), chọn thao tác, tham số và tập áp dụng.
+ Hệ thống kiểm tra cấu hình, tạo bản chụp ở trạng thái đang xây dựng và xây dựng nó ở chế độ nền.
+ Giao diện hiển thị trạng thái cho tới khi bản chụp sẵn sàng.
+ Người dùng (tùy chọn) mở trang chi tiết bản chụp, chọn một định dạng, xuất và tải bộ dữ liệu về.
  ],
  alt: [
- 1a. Bản nháp rỗng hoặc nhãn phiên bản đã tồn tại: hệ thống từ chối (409).
- 3a. Vượt giới hạn số thao tác hoặc số mẫu: hệ thống báo lỗi.
- 4a. Quá trình xây dựng gặp lỗi (kể cả khi máy chủ khởi động lại): bản chụp chuyển trạng thái lỗi kèm thông điệp, các mẫu dẫn xuất dở dang được thu dọn.
- 5a. Không đủ dung lượng đĩa hoặc không có dòng nào để xuất: bản xuất bộ dữ liệu chuyển sang trạng thái lỗi kèm thông điệp.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-SNAP-01",
  [Tạo bản chụp từ bản nháp không rỗng với nhãn phiên bản duy nhất trong dự án (trùng nhãn trả về mã 409). Khi chốt, toàn bộ phép chia tập của bản nháp được sao chép vào bản chụp; sau khi tạo, bản chụp không sửa được.],
)
#req(
  "REQ-SNAP-02",
  [Tạo bản chụp không sao chép tệp dữ liệu: bản chụp chỉ ghi địa chỉ của từng tệp cùng nhãn và giá trị của từng mẫu, kèm mô tả các cột và các lớp; vì vậy việc tạo bản chụp nhanh và tốn ít tài nguyên.],
)
#req(
  "REQ-SNAP-03",
  [Tiền xử lý: thao tác xác định, mỗi thao tác chọn các tập mà nó áp dụng; mẫu đã tiền xử lý *thay thế* mẫu gốc trong các tập đó, không thêm mẫu. Các phép cần "học" tham số (chuẩn hóa) luôn học trên tập huấn luyện, kể cả khi áp dụng cho tập khác. Mẫu không đổi sau tiền xử lý, hoặc thuộc tập không được chọn, giữ nguyên mẫu gốc. Tối đa 20 thao tác mỗi cấu hình và 200.000 mẫu mỗi bản chụp.],
)
#req(
  "REQ-SNAP-04",
  [Tăng cường dữ liệu: thao tác ngẫu nhiên, chỉ áp dụng cho tập huấn luyện (kiểm định và kiểm thử luôn là dữ liệu thật); thêm từ 1 đến 10 bản sao cho mỗi mẫu huấn luyện, tạo từ kết quả tiền xử lý; tổng số mẫu tăng cường tối đa 20.000. Hạt giống ngẫu nhiên được tính từ (cấu hình tăng cường, mẫu gốc, thứ tự bản sao), không phụ thuộc mã của bản chụp, nên hai bản chụp tạo từ cùng dữ liệu với cùng cấu hình chứa cùng các bản sao.],
)
#req(
  "REQ-SNAP-05",
  [Mỗi mẫu đã tiền xử lý hoặc tăng cường có một bản ghi riêng tham chiếu trực tiếp đến mẫu gốc. Các mẫu này nằm ngoài kho dữ liệu chung. Hệ thống lưu tệp dưới tiền tố riêng của bản chụp và xóa các mẫu dẫn xuất khi xóa bản chụp.],
)
#req(
  "REQ-SNAP-06",
  [Chỉ các thao tác tiền xử lý và tăng cường phù hợp với tác vụ và đang được bật mới được liệt kê và chấp nhận. Thao tác phải cùng loại dữ liệu với tác vụ và kiểu nhãn của tác vụ phải là một giá trị cho cả mẫu (không phải hộp bao, nhãn theo từ hay văn bản sinh ra); tăng cường còn đòi hỏi đầu ra là phân loại hoặc hồi quy, nên phân cụm và phát hiện bất thường chỉ có tiền xử lý, vì bản sao ngẫu nhiên làm sai lệch các cụm và đưa các dòng giả vào phần dữ liệu mà bộ phát hiện coi là bình thường; giao diện tạo biểu mẫu tham số từ mô tả của thao tác, không cần sửa mã giao diện khi thêm thao tác.],
)
#req(
  "REQ-SNAP-07",
  [Khi quá trình xây dựng gặp lỗi (kể cả khi máy chủ khởi động lại giữa chừng), bản chụp chuyển sang trạng thái lỗi kèm thông điệp, và các mẫu dẫn xuất chưa hoàn tất sẽ được thu dọn.],
)
#req(
  "REQ-SNAP-08",
  [Bản chụp của phát hiện đối tượng ghi các hộp của mỗi ảnh vào một cột: danh sách rỗng cho ảnh nền, và giá trị rỗng (null) cho ảnh chưa gán nhãn; backend huấn luyện phải bỏ qua loại thứ hai. Với video, mẫu dẫn xuất luôn được ghi lại thành WebM (VP8) để phát được trong trình duyệt; các thao tác không phát sinh thay đổi (no-op) phải trả về nguyên trạng mẫu gốc để tránh mã hóa lại có mất mát; video quá lớn để giải mã toàn bộ vào bộ nhớ bị từ chối.],
)
#req("REQ-SNAP-09", [Liệt kê, xem chi tiết (số mẫu theo tập, số mẫu gốc/đã tiền xử lý/đã tăng cường) và xóa bản chụp.])
#req(
  "REQ-SNAP-10",
  [Xuất một bản chụp đã sẵn sàng thành bộ dữ liệu tải về, giữ nguyên phép chia tập, theo một định dạng phù hợp với tác vụ và đang được bật: CSV và JSON Lines (mọi tác vụ; tệp ảnh, âm thanh, video nằm cạnh bảng); YOLO (phát hiện đối tượng và phân loại ảnh); COCO (phát hiện đối tượng); bố cục theo quy ước của thư viện Hugging Face datasets (ảnh, âm thanh, văn bản, dạng bảng); bản chụp gốc (Parquet, `manifest.json` và tệp, địa chỉ trong kho lưu trữ được đổi thành đường dẫn trong gói). Mẫu tăng cường không được đưa vào trừ khi người dùng chọn. Thêm một định dạng không đòi hỏi sửa giao diện.],
)
#req(
  "REQ-SNAP-11",
  [Việc xuất bộ dữ liệu chạy nền với các trạng thái chờ, đang đóng gói, sẵn sàng và lỗi; được thử lại tối đa 3 lần, riêng lỗi mà thử lại không khắc phục được (không đủ đĩa, không có dòng để xuất) khiến bản xuất chuyển sang lỗi ngay. Gói được nén dần xuống đĩa trong khi tải từng đợt tệp, nên bộ nhớ không tăng theo kích thước bộ dữ liệu; người dùng tải về qua URL có chữ ký tạm thời. Khi xóa bản chụp, các bản xuất của nó cũng bị xóa.],
)
