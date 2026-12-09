#import "../../template/lib.typ": *

== Các yêu cầu phi chức năng <sec:srs-nfr>

=== Yêu cầu hiệu năng

#tbl(
  [Các yêu cầu về thực thi và giới hạn định lượng],
  (2.2cm, 1fr, 4.2cm),
  ([Mã], [Yêu cầu], [Lý do cơ bản]),
  (
    [REQ-PERF-01], [Giao diện không bị chặn bởi công việc nền: tạo lần huấn luyện, tạo bản xuất, tạo bản chụp trả về ngay (HTTP 201/202).], [Việc nặng chạy trong bộ điều phối, không trong yêu cầu.],
    [REQ-PERF-02], [Tạo bản chụp chỉ ghi metadata (URI và nhãn), không sao chép byte tệp.], [Tạo bản chụp nhanh và tốn ít tài nguyên, nên được thực hiện ngay trong tiến trình dịch vụ.],
    [REQ-PERF-03], [Huấn luyện: một lần chạy tại một thời điểm trên máy chủ và trên mỗi máy huấn luyện từ xa; xuất mô hình: tối đa hai việc đồng thời; kiểm tra mô hình riêng: một việc. Chuyển đổi mô hình khi xuất được tuần tự hóa.], [Một GPU; tránh tranh chấp bộ nhớ GPU.],
    [REQ-PERF-04], [Dispatcher thăm dò hàng đợi mỗi 3 giây và được đánh thức ngay khi có việc mới.], [Nhận việc gần như tức thì mà không phải thăm dò liên tục.],
    [REQ-PERF-05], [Suy luận: tối đa 2 lượt đồng thời; chờ lượt trống tối đa 1 giây; thời gian chạy tối đa 600 giây; đầu vào tối đa 25 MB (video 100 MB); hàng loạt tối đa 10.000 dòng.], [Giới hạn bộ nhớ và độ trễ; tránh để kết nối bị giữ quá lâu khi nạp mô hình lần đầu (khởi động lạnh, cold start).],
    [REQ-PERF-06], [Bộ nhớ đệm mô hình LRU 2 mô hình; tối đa 2 lượt nạp mô hình đồng thời.], [Nạp mô hình tốn kém; không dồn nhiều mô hình lên GPU cùng lúc.],
    [REQ-PERF-07], [Một lần chạy mới chờ máy huấn luyện từ xa tối đa 20 giây; máy huấn luyện từ xa được coi là trực tuyến trong 30 giây kể từ lần liên lạc cuối.], [Không để người dùng chờ mãi một máy huấn luyện từ xa không xuất hiện; không cần cấu hình định tuyến.],
    [REQ-PERF-08], [Thao tác hàng loạt trên mẫu (gán lớp, đổi tập, xóa) được chia lô.], [Không giữ một giao dịch dài trên hàng chục nghìn dòng.],
    [REQ-PERF-09], [Kết nối theo dõi trực tiếp được gửi tín hiệu duy trì sau mỗi 15 giây không có sự kiện; trình duyệt nhận chậm đến mức tồn quá 1.000 sự kiện bị ngắt kết nối và nhận bù đủ phần đã lỡ khi kết nối lại.], [Proxy ngắt kết nối nhàn rỗi; cơ chế kiểm soát quá tải ngược (backpressure) an toàn thay vì để mất sự kiện.],
  ),
)

=== Yêu cầu an toàn

- Mỗi bước chuyển trạng thái của một công việc (huấn luyện, xuất mô hình, xuất bộ dữ liệu, kiểm tra mô hình, bản chụp) chỉ xảy ra một lần, kể cả khi nhiều bên cùng xử lý công việc đó; bên đến sau không làm gì thêm. Do vậy kết quả đến muộn không bao giờ ghi đè trạng thái đã được phục hồi (REQ-EVAL-02, REQ-EXP-10).
- Hủy một lần huấn luyện không được làm dừng máy chủ; yêu cầu hủy được ghi lại bền vững trước khi có hiệu lực.
- Việc xóa không được làm mất dữ liệu mà bản chụp cần: mẫu đang được bản chụp tham chiếu chỉ bị xóa mềm; mô hình riêng đang được lần huấn luyện dùng chỉ bị lưu trữ.
- Một lỗi trong bước đánh giá không được làm hỏng lần huấn luyện đã chạy tốt; lỗi khi tạo bản xuất không làm hỏng mô hình.
- Bản xuất phải cho kết quả đúng nhãn: danh sách lớp lấy từ mô hình, kèm mẫu chuẩn để tự kiểm tra (REQ-EXP-04, REQ-EXP-07).

=== Yêu cầu bảo mật

#tbl(
  [Các yêu cầu bảo mật],
  (2.2cm, 1fr),
  ([Mã], [Yêu cầu]),
  (
    [REQ-SEC-01], [Mật khẩu chỉ được lưu dưới dạng băm bằng một hàm băm mật khẩu có chi phí tính toán cao; một loạt đăng nhập không được làm chậm các chức năng khác. Đăng nhập và đăng ký bị giới hạn tần suất (theo địa chỉ máy khách, và theo email đối với đăng nhập sai) trước khi băm, để không ai dò được mật khẩu hàng loạt hay làm nghẽn máy chủ.],
    [REQ-SEC-02], [Token truy cập hết hạn sau 15 phút; token làm mới là chuỗi ngẫu nhiên, chỉ lưu giá trị băm, được đổi mới sau mỗi lần dùng, và việc dùng lại một token cũ bị phát hiện.],
    [REQ-SEC-03], [Cookie `HttpOnly`; `Secure` khi triển khai chính thức; chống CSRF bằng `SameSite` và kiểm tra `Origin` @owaspcsrf.],
    [REQ-SEC-04], [Khóa API chỉ lưu băm SHA-256, hiển thị đầy đủ một lần, giới hạn 60 yêu cầu mỗi phút mỗi khóa; khóa của tài khoản bị vô hiệu hóa bị thu hồi.],
    [REQ-SEC-05], [Chủ sở hữu: dự án, bản chụp, lần chạy, bản xuất, khóa API chỉ chủ sở hữu truy cập được (người khác nhận mã 403). Truy cập mô hình riêng của người khác nhận mã 404 để không lộ sự tồn tại của mô hình.],
    [REQ-SEC-06], [Quyền quản trị được đọc từ cơ sở dữ liệu ở mỗi yêu cầu; mọi lời gọi `/api/admin/**` đều được kiểm tra quyền, còn giao diện chỉ ẩn lối vào.],
    [REQ-SEC-07], [Đường dẫn chuyển hướng sau đăng nhập được kiểm tra để không chuyển ra ngoài hệ thống.],
    [REQ-SEC-08], [Trừ khi môi trường phát triển được khai báo tường minh, thiếu cấu hình bắt buộc (cơ sở dữ liệu, kho lưu trữ tệp, khóa ký token), dùng bí mật phát triển công khai hoặc khóa ký ngắn hơn 32 byte khiến dịch vụ từ chối khởi động, thay vì tự dùng giá trị của môi trường phát triển; khóa ký token không có giá trị mặc định.],
    [REQ-SEC-09], [Mô hình do người dùng đưa vào chỉ được nạp từ `.safetensors`; không chứa mã, liên kết tượng trưng hay đường dẫn thoát khỏi thư mục; kiểm tra tổng SHA-256, đặt `trust_remote_code = false`, giới hạn dung lượng (xem REQ-BYOM-05).],
    [REQ-SEC-10], [Token dịch vụ ngoài của người dùng được mã hóa khi lưu, không bao giờ trả về, chỉ dùng cho mô hình của chính người đó, và không bao giờ được gửi tới máy huấn luyện từ xa.],
    [REQ-SEC-11], [Token của máy huấn luyện chỉ lưu băm; máy huấn luyện từ xa chỉ thao tác được trên lần chạy mà nó đang đảm nhận; máy bị tắt hoặc thu hồi bị từ chối ở mọi lời gọi.],
    [REQ-SEC-12], [Mật khẩu quản trị mặc định chỉ tồn tại ở môi trường phát triển: ở mọi môi trường khác, thiếu `OMNITRAIN_ADMIN_PASSWORD` thì không tạo tài khoản quản trị nào.],
    [REQ-SEC-13], [Lỗi suy luận không rò rỉ đường dẫn hay khóa ra ngoài: máy khách chỉ nhận thông báo chung.],
  ),
)

=== Các đặc điểm chất lượng phần mềm

#tbl(
  [Các đặc điểm chất lượng và cách kiểm chứng],
  (3cm, 1fr, 3.8cm),
  ([Đặc điểm], [Yêu cầu cụ thể], [Cách kiểm chứng]),
  (
    [Tính chính xác], [Danh sách lớp của bản xuất khớp mô hình; bản xuất cho kết quả khớp mẫu chuẩn; bản chụp tạo lại cho cùng kết quả.], [Kiểm thử tự động; MH-01 đến MH-03 (@sec:test-model); mẫu chuẩn trong gói xuất.],
    [Tính tái lập], [Bản chụp bất biến; hạt giống tăng cường xác định; mô hình Hub cố định commit; gói xuất zip tái lập được.], [Kiểm thử tự động.],
    [Độ tin cậy], [Phục hồi sau khởi động lại; thử lại có giới hạn; phát hiện lần chạy treo.], [Kiểm thử vòng đời công việc; TL-01 đến TL-04 (@sec:test-nonfunctional).],
    [Khả năng mở rộng], [Thêm tác vụ chỉ cần một mục đăng ký; thêm backend, định dạng xuất, thao tác tiền xử lý hoặc tăng cường chỉ cần một lớp và một lần khởi động lại, không đổi lược đồ cơ sở dữ liệu hay giao diện (thao tác tiền xử lý mới còn phải được cài đặt trong các máy khách sinh sẵn).], [Kiểm thử plugin và kiểm thử phân tầng (@sec:verification).],
    [Khả năng bảo trì], [Hợp đồng API được sinh tự động và được kiểm tra để không lệch khỏi mã; lược đồ cơ sở dữ liệu có phiên bản; mã được kiểm tra tĩnh và kiểm tra kiểu tự động.], [CI, kiểm thử lệch hợp đồng.],
    [Khả năng kiểm thử], [Mô-đun xử lý thuần (tạo cột bản chụp, mở rộng quét, giới hạn tốc độ) tách khỏi truy cập cơ sở dữ liệu và kho lưu trữ tệp để kiểm thử riêng.], [Số kiểm thử đơn vị.],
    [Tính khả chuyển], [Máy chủ chạy trên Windows khi phát triển và trên Linux khi triển khai.], [Chạy thử bản triển khai Linux trên máy phát triển (@sec:verification); chưa thử trên máy chủ Linux thật.],
    [Tính dễ sử dụng], [Cùng một quy trình cho mọi loại dữ liệu; siêu tham số giải thích bằng ngôn ngữ thông thường; thông báo lỗi nêu cách xử lý.], [Chưa đo; đưa vào hướng phát triển (@sec:future).],
  ),
)

=== Các quy tắc nghiệp vụ

+ Một dự án có đúng một tác vụ, không đổi sau khi tạo; một tác vụ thuộc đúng một loại dữ liệu.
+ Mẫu trùng nội dung trong cùng dự án chỉ lưu một lần; mẫu sinh ra từ tiền xử lý hay tăng cường *không* thuộc kho dữ liệu chung và bị xóa cùng bản chụp.
+ Tiền xử lý *thay thế* mẫu gốc trong các tập được chọn; tăng cường *thêm* bản sao và chỉ cho tập huấn luyện.
+ Bản chụp không sửa được; lần huấn luyện chỉ nhìn thấy dữ liệu mà bản chụp đã chốt.
+ Thứ tự lớp trong mọi kết quả đưa ra ngoài (bản xuất, báo cáo đánh giá, kết quả suy luận) được lấy từ mô hình đã huấn luyện, không lấy từ cơ sở dữ liệu.
+ Sau khi quản trị viên tắt một plugin hoặc tác vụ, người dùng không thể chọn thành phần đó cho công việc mới. Các công việc đã tạo vẫn tiếp tục xử lý.
+ Mô hình riêng đã được lần huấn luyện dùng chỉ bị lưu trữ, không bị xóa.
+ Chỉ quản trị viên xem được các lần chạy, bản xuất và mô hình của mọi người dùng; quản trị viên đầu tiên được tạo sẵn lúc khởi động hoặc qua danh sách email cấu hình.
+ Chỉ tạo được dự án cho tác vụ có ít nhất một backend huấn luyện khả dụng: tác vụ ở mức kế hoạch (`planned`) không tạo được dự án; tác vụ thử nghiệm (`experimental`) tạo được nhưng có thể thiếu báo cáo đánh giá, tiền xử lý, tăng cường hoặc máy khách sinh sẵn (@tab:tasks).
+ Trong dự án phát hiện đối tượng, lớp thuộc về hộp bao; ảnh nền và ảnh chưa gán nhãn là hai trạng thái khác nhau.
+ Máy huấn luyện từ xa không bao giờ ghi trạng thái và không bao giờ nhận bí mật của người dùng.

== Các yêu cầu khác <sec:srs-other>

- *Cơ sở dữ liệu:* lược đồ cơ sở dữ liệu có phiên bản; việc cập nhật lược đồ (migration) hoàn tất trước khi dịch vụ nhận yêu cầu, và một lần cập nhật kéo dài không được khiến dịch vụ bị coi là đã ngừng hoạt động.
- *Tính mở rộng của plugin:* thêm một tác vụ, backend huấn luyện, định dạng xuất, chiến lược quét hay nguồn mô hình riêng không đòi hỏi cập nhật lược đồ cơ sở dữ liệu hay sửa giao diện; chỉ khi thêm một loại dữ liệu hoặc kiểu nhãn mới thì mới cần cập nhật lược đồ (thiết kế ở @sec:data-design).
- *Phân tầng mã:* mã máy chủ chia tầng (lõi, miền thuần, plugin, dịch vụ, công việc, HTTP) và một kiểm thử tự động từ chối các câu lệnh import sai hướng; một ngoại lệ chỉ được thêm vào danh sách cho phép kèm lý do.
- *Khả năng giám sát (Observability):* dịch vụ xuất dấu vết thực thi (traces) và chỉ số vận hành (metrics) theo chuẩn OpenTelemetry, đồng thời cung cấp endpoint `/health` phục vụ kiểm tra trạng thái sống của hệ thống và endpoint `/ready` cho biết dịch vụ đã sẵn sàng phục vụ hay chưa: truy cập được cơ sở dữ liệu và kho đối tượng, bộ ghi sự kiện, các kênh xử lý công việc và tác vụ dọn dẹp định kỳ đang chạy (trả về mã 503 kèm tên phần bị lỗi).
- *Triển khai chính thức:* hệ thống triển khai được trên một máy chủ bằng một bộ cấu hình đóng gói sẵn, có HTTPS, chỉ mở một cổng ra ngoài, kèm tập lệnh sao lưu, khôi phục và kiểm tra nhanh (smoke test); dịch vụ chạy dưới một tài khoản không có quyền quản trị. Cách triển khai cụ thể nằm ở @ch:implementation.
- *Pháp lý và bản quyền phần mềm:* ngoài họ tên, email và chuỗi băm mật khẩu phục vụ xác thực, hệ thống không thu thập thêm dữ liệu cá nhân nào khác; toàn bộ dữ liệu huấn luyện được lưu trữ cục bộ trên hạ tầng tự triển khai của người dùng. Trách nhiệm tuân thủ giấy phép sử dụng của các mô hình nhập từ Hugging Face Hub thuộc về người dùng thực hiện nhập. Một thư viện huấn luyện mà hệ thống dùng phát hành theo giấy phép AGPL-3.0, nên việc phân phối sản phẩm cần tuân thủ các ràng buộc tương ứng (@ch:implementation).
- *Tái sử dụng:* bảng đăng ký tác vụ và hợp đồng API được dùng chung giữa giao diện và máy chủ qua các tệp trong `schema/`.
