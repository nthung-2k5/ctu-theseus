#import "../template/lib.typ": *
#import "../meta.typ": meta

== Các nguyên lý và quyết định thiết kế <ch:principles>

Thiết kế của #meta.product dựa trên bốn nguyên lý (@tab:principles). N1 là nguyên lý của chính cách tiếp cận không cần mã: người dùng không phải đưa ra quyết định kỹ thuật nào để đi hết quy trình. Khi đã ẩn một quyết định khỏi người dùng, nền tảng phải tự thực hiện đúng quyết định đó, vì người không chuyên không có cách nào phát hiện khi nó sai (@sec:bg-hidden). N2 và N3 bảo đảm điều này ở hai khâu mà người dùng không còn kiểm soát trực tiếp: dữ liệu đưa vào huấn luyện và mô hình đưa vào sử dụng. N4 bảo đảm giao diện không cần mã luôn khớp với những gì các plugin thực sự hỗ trợ, nên việc bổ sung tác vụ hay framework không đòi hỏi viết thêm giao diện.

#tbl(
  [Bốn nguyên lý thiết kế, mục tiêu cụ thể (đánh số như ở @sec:rq) và các trường hợp kiểm thử tương ứng],
  (0.9cm, 3.6cm, 1fr, 1fr, 1.3cm, 2.0cm),
  ([], [Nguyên lý], [Người dùng không phải làm], [Quyết định ẩn phải đúng], [Mục tiêu], [Kiểm thử]),
  (
    [N1], [Mặc định hợp lý, ẩn tùy chọn nâng cao, kiểm tra lỗi sớm], [Viết cấu hình, chọn kiến trúc mạng và siêu tham số, viết mã đánh giá], [Mọi lựa chọn có giá trị mặc định hợp lệ; lựa chọn sai bị từ chối trước khi tốn tài nguyên; điểm tính trên dữ liệu huấn luyện không được xếp hạng], [1], [KD-01 đến KD-04],
    [N2], [Bản chụp bất biến, quy trình tạo bản chụp có tính xác định], [Quản lý tệp, phiên bản dữ liệu, hạt giống ngẫu nhiên], [L1: dữ liệu của một lần huấn luyện không đổi và tái tạo được. L2: thống kê tiền xử lý chỉ học từ tập huấn luyện], [1, 4], [MH-01, MH-03],
    [N3], [Hợp đồng triển khai lấy từ chính mô hình], [Viết dịch vụ phục vụ, cài đặt lại tiền xử lý, ánh xạ chỉ số đầu ra sang tên lớp], [L3: nơi dùng mô hình đọc đúng tên lớp và biến đổi đầu vào đúng như lúc huấn luyện], [3, 4], [MH-02, MH-03],
    [N4], [Giao diện tự cập nhật theo plugin: một nguồn định nghĩa, mở rộng bằng đăng ký], [Chờ giao diện được viết lại cho mỗi tác vụ hay framework mới], [Giao diện và máy chủ luôn nhất quán với nhau; lựa chọn nào giao diện đưa ra thì máy chủ đều chấp nhận], [2, 5], [MR-01 đến MR-03],
  ),
) <tab:principles>

=== N1: Mặc định hợp lý, ẩn tùy chọn nâng cao, kiểm tra lỗi sớm <sec:p1>

Người dùng không phải đưa ra quyết định kỹ thuật nào để bắt đầu. Mọi lựa chọn có giá trị mặc định hợp lệ, lựa chọn ít dùng chỉ hiện khi người dùng yêu cầu, và lựa chọn sai bị từ chối *trước* khi công việc được đưa vào hàng đợi, kèm thông báo cho biết phải sửa gì. Nguyên lý này hiện thực ba yêu cầu rút ra ở @sec:bg-nocode.

- *Bắt đầu từ mục đích, không từ framework:* người dùng chọn một tác vụ (chẳng hạn "phân loại ảnh") khi tạo dự án; từ đó nền tảng biết dạng dữ liệu cần tải lên, kiểu nhãn, các backend có thể huấn luyện tác vụ đó và độ đo đại diện. Không có bước chọn backend: mô hình được chọn quyết định backend, và mô hình mặc định của tác vụ được chọn sẵn.
- *Biểu mẫu tạo từ mô tả của backend:* biểu mẫu tạo lần chạy được tạo từ mô tả siêu tham số mà backend công bố (tên, mô tả, kiểu, giá trị mặc định, giới hạn). Ba thiết lập thường dùng (số epoch, kích thước lô, hạt giống) luôn hiện; các thiết lập chuyên sâu được ẩn sau nút "Show advanced settings".
- *Kiểm tra sớm:* thanh khởi chạy liệt kê điều kiện còn thiếu ("Build a snapshot first", "Define at least 2 classes") và các ô có giá trị ngoài giới hạn. Phía máy chủ, lựa chọn được kiểm tra bằng mô hình dữ liệu của backend rồi biên dịch thử; lỗi trả về mã 400 hoặc 422 và không tốn tài nguyên huấn luyện.
- *Đánh dấu thay người dùng những điều họ khó tự nhận ra:* báo cáo chất lượng dữ liệu cảnh báo lớp quá ít mẫu và mẫu trùng; điểm đánh giá tính trên dữ liệu huấn luyện được đánh dấu "(train)" và không được xếp hạng; khi bản chụp có tiền xử lý, trang thử và trang xuất cho biết các thao tác này được áp dụng tự động, để người dùng chỉ cần đưa vào dữ liệu thô.

_Phương án bị loại:_ một biểu mẫu cố định viết sẵn trong giao diện (lệch khỏi backend khi backend thay đổi); cho người dùng sửa tệp cấu hình đã biên dịch (phá điều kiện không cần mã và bỏ qua bước kiểm tra). Cấu hình đã biên dịch vẫn được hiển thị ở chế độ chỉ đọc cho người dùng muốn tìm hiểu.

=== N2: Bản chụp bất biến, tạo bản chụp có tính xác định <sec:p2>

Người dùng không phải tự quản lý tệp, phiên bản dữ liệu hay hạt giống ngẫu nhiên. Một lần huấn luyện không bao giờ đọc dữ liệu đang được sửa mà chỉ đọc một *bản chụp*: phiên bản cố định của bộ dữ liệu, không sửa được sau khi tạo và tái tạo được giống hệt từ cùng đầu vào. Mọi phép biến đổi dữ liệu (tiền xử lý, tăng cường) được thực hiện khi tạo bản chụp, không phải khi huấn luyện, nên người dùng xem được chính xác những gì mô hình sẽ học và so sánh được các lần chạy dùng cùng một bản chụp.

- *Bất biến bằng ràng buộc:* mỗi dòng thành viên của bản chụp tham chiếu mẫu bằng khóa ngoại cấm xóa; khi người dùng "xóa" một mẫu đang được dùng, mẫu chỉ bị ẩn khỏi bản nháp.
- *Kết quả biến đổi là bản ghi thật:* mẫu đã tiền xử lý và bản sao tăng cường là các dòng riêng trỏ về mẫu gốc, nên người dùng duyệt và đếm được đúng dữ liệu đưa vào huấn luyện. Tiền xử lý *thay thế* mẫu trong các tập được chọn; tăng cường chỉ *thêm* bản sao vào tập huấn luyện.
- *Thống kê chỉ học từ tập huấn luyện:* mọi tham số học từ dữ liệu (trung bình, độ lệch chuẩn, từ vựng, TF-IDF, thống kê phổ âm thanh) chỉ được tính trên tập huấn luyện; giao diện không có tùy chọn nào làm khác đi.
- *Hạt giống riêng cho từng bản sao:* băm từ cấu hình tăng cường, mã mẫu gốc và số thứ tự bản sao (không gồm mã bản chụp), nên hai bản chụp cùng cấu hình chứa cùng các bản sao.

_Phương án bị loại:_ biến đổi dữ liệu ngay trong vòng huấn luyện như các framework vẫn làm (không quan sát hay đếm được dữ liệu, tái lập phụ thuộc framework); sao chép toàn bộ tệp vào mỗi bản chụp (tốn gấp đôi dung lượng).

=== N3: Hợp đồng triển khai lấy từ chính mô hình <sec:p3>

Người dùng đưa mô hình vào sử dụng mà không phải viết dịch vụ phục vụ, cài đặt lại tiền xử lý hay tự ánh xạ chỉ số đầu ra sang tên lớp. Điều này chỉ an toàn khi mọi nơi dùng mô hình biết chính xác mô hình cần gì. Thứ tự các lớp và cách biến đổi đầu vào là thuộc tính của *mô hình đã huấn luyện*: mọi nơi dùng mô hình (suy luận trên nền tảng, báo cáo đánh giá, gói xuất) đọc hợp đồng đó từ tệp mà lần huấn luyện ghi ra (`names.json`, `preprocessing.json`), không bao giờ tạo lại từ bảng lớp trong cơ sở dữ liệu, vì cơ sở dữ liệu không biết lần huấn luyện đã gán chỉ số nào cho lớp nào.

- Mỗi backend điền danh sách nhãn của mô hình đã nạp từ chính mô hình: PyTorch theo danh sách lớp đã mã hóa, scikit-learn theo `classes_`, YOLO và video theo tên lớp mà mô hình ghi ra. Với YOLO phân loại, thư mục lớp được đặt tên bằng *chỉ số* có đệm số 0 thay vì tên lớp.
- Cách đổi kích thước ảnh, công thức phổ âm thanh và bộ tách từ được ghi tường minh trong gói xuất; máy khách *từ chối* cách biến đổi mà nó không biết thay vì tự ý làm theo mặc định.
- Mỗi gói xuất kèm một *mẫu chuẩn* (một mẫu thật và dự đoán của nền tảng cho mẫu đó) để người nhận tự kiểm tra bản cài đặt lại.
- Tiền xử lý của bản chụp cũng thuộc hợp đồng. Bước xây dựng bản chụp lưu các thao tác của tập huấn luyện cùng giá trị đã học; đây là phần duy nhất của hợp đồng đến từ bản chụp thay vì từ tệp của lần huấn luyện, và nó không nhận giá trị nào từ phía máy khách. Nơi phục vụ và gói xuất áp dụng lại công thức này cho đầu vào thô; một công thức hoặc thao tác không biết bị từ chối (kiểm thử MH-03).

_Giới hạn đã biết:_ chỉ máy khách Python lặp lại bước nén lại ảnh JPEG sau tiền xử lý, nên với đầu vào JPEG, điểm ảnh mà máy khách khác đưa vào mô hình có thể khác nhẹ; thao tác video chỉ có ở Python.

=== N4: Giao diện tự cập nhật theo plugin: một nguồn định nghĩa, mở rộng bằng đăng ký <sec:p4>

Giao diện không cần mã chỉ có giá trị khi nó theo kịp những gì nền tảng làm được. Nếu mỗi tác vụ hay framework có trang giao diện viết riêng, người dùng phải chờ giao diện được viết lại mỗi khi nền tảng có thêm khả năng mới, và giao diện có thể đưa ra lựa chọn mà máy chủ không thực hiện được. Vì vậy, mỗi thông tin có đúng một nơi định nghĩa, và giao diện đọc thông tin đó thay vì chép lại. Tác vụ, backend huấn luyện, định dạng xuất mô hình và bộ dữ liệu, thao tác tiền xử lý và tăng cường, nguồn mô hình riêng, chỉ số đánh giá đại diện và chiến lược quét đều là *plugin*: một lớp tự đăng ký và tự mô tả mình (@sec:plugin-arch).

- *Một khai báo, ba nơi dùng:* mô tả của plugin (phạm vi áp dụng, các thiết lập kèm kiểu, giá trị mặc định và khoảng cho phép) vừa dùng để tạo bộ chọn và biểu mẫu trên giao diện, vừa là mô hình mà máy chủ dùng để kiểm tra yêu cầu, vừa là mã mà công việc nền chạy. Cấu trúc dữ liệu của một tác vụ (dạng mẫu, kiểu nhãn, cột của bản chụp, dạng đầu vào và đầu ra khi suy luận) nằm ở một lớp `Task`; cách tác vụ được huấn luyện thuộc về backend.
- Bảng đăng ký tác vụ và hợp đồng API được *sinh* từ mã máy chủ; giao diện đọc chúng, và kiểm thử báo lỗi khi tệp sinh ra lệch với mã. Một tác vụ hay backend mới vì thế xuất hiện trong bộ chọn tác vụ và trong biểu mẫu huấn luyện mà không cần sửa giao diện.
- Mã plugin được lưu trong cơ sở dữ liệu dưới dạng chuỗi chứ không phải kiểu liệt kê, nên thêm plugin không cần migration.
- Phân tầng import được một kiểm thử kiểm tra tự động (@sec:layers): plugin chỉ phụ thuộc lõi và tầng miền, không truy cập cơ sở dữ liệu hay tầng HTTP, nhờ đó cùng một backend chạy được trên máy huấn luyện từ xa.
- Quản trị viên tắt một plugin bằng một bộ lọc cho danh sách và công việc *mới*; công việc đã có vẫn chạy.

_Phương án bị loại:_ viết riêng phần xử lý và trang giao diện cho từng tác vụ và framework (nhanh lúc đầu, chi phí tăng dần với mỗi tác vụ sau).

=== Các quyết định thiết kế và phương án đã xét <sec:approach>

Ngoài bốn nguyên lý, @tab:decisions tóm tắt các lựa chọn kỹ thuật quan trọng.

#tbl(
  [Các quyết định thiết kế và phương án thay thế],
  (3cm, 3.3cm, 3.3cm, 1fr),
  ([Vấn đề], [Lựa chọn], [Phương án khác đã xét], [Lý do chọn]),
  (
    [Thành phần thực thi huấn luyện], [Mỗi framework một plugin backend: PyTorch (mạng và vòng huấn luyện định nghĩa bằng mã), scikit-learn, YOLO, video và mô hình ngôn ngữ (LoRA)], [Một framework khai báo duy nhất cho mọi tác vụ], [Mạng định nghĩa bằng mã cho phép một đặc tả đầu vào duy nhất đi vào đồ thị ONNX, thống kê chỉ học từ tập huấn luyện và thứ tự lớp tường minh; mỗi framework (YOLO, video, scikit-learn, PyTorch, LoRA) là một plugin riêng, nên thêm framework không phải sửa lược đồ hay giao diện.],
    [Kiến trúc dịch vụ], [Một tiến trình FastAPI], [Cổng giao tiếp Bun/Elysia kèm tiến trình Python nối bằng NATS], [Quy mô một máy chủ không cần mở rộng ngang, còn việc tách đôi buộc phải duy trì hai bản lược đồ. Với một tiến trình, việc điều phối chỉ là một lời gọi hàm và sự kiện là các hàng trong PostgreSQL.],
    [Hàng đợi công việc], [Các bảng nghiệp vụ với `FOR UPDATE SKIP LOCKED` @postgresql], [Bảng công việc riêng; Celery với Redis hoặc RabbitMQ], [Cột trạng thái đóng vai trò khóa nên không cần thêm hạ tầng hàng đợi (@sec:arch-rationale).],
    [Cập nhật thời gian thực], [SSE kèm `Last-Event-ID` @sse], [WebSocket; cơ chế hỏi định kỳ (polling)], [Kết nối một chiều là đủ; trình duyệt tự kết nối lại; đi qua proxy HTTP thông thường.],
    [Huấn luyện trên máy khác], [Máy huấn luyện từ xa *tự lấy* việc (pull) qua HTTP, tự đọc và ghi kho đối tượng], [Máy chủ giao việc (push) tới máy huấn luyện từ xa; chia sẻ kết nối cơ sở dữ liệu; tích hợp SDK của nhà cung cấp đám mây], [Máy huấn luyện từ xa chỉ cần kết nối ra ngoài (không mở cổng vào); máy chủ không gửi thông tin bí mật về lưu trữ; không phụ thuộc nhà cung cấp; tiến trình chính vẫn là nơi duy nhất ghi trạng thái.],
    [Lưu trữ tệp], [Kho tương thích S3, định địa chỉ theo nội dung (content-addressed)], [Hệ thống tệp cục bộ], [Loại trùng theo mã băm; tải lên và tải xuống bằng URL có chữ ký tạm thời (presigned URL); framework đọc trực tiếp; máy huấn luyện từ xa có thể dùng chung.],
    [Định dạng bản chụp], [Parquet @parquet chứa địa chỉ tệp và nhãn], [Sao chép tệp vào mỗi bản chụp], [Bản chụp chỉ có kích thước cỡ siêu dữ liệu; nguyên lý N2.],
    [Xuất mô hình], [ONNX @onnx là chính; mô hình ngôn ngữ xuất thành thư mục Hugging Face (`hf_model`)], [Chỉ dùng định dạng riêng của framework], [ONNX chạy được trên nhiều ngôn ngữ và trên thiết bị của người dùng; một mô hình sinh văn bản không có đồ thị ONNX có kích thước tĩnh (static shape).],
    [Giải mã video], [OpenCV], [torchcodec], [OpenCV đi kèm FFmpeg của nó; torchcodec cần thư viện FFmpeg cài sẵn trên máy nên có thể không nạp được.],
    [Hợp đồng giao diện - máy chủ], [OpenAPI sinh từ máy chủ, máy khách sinh bằng Orval @orval], [Máy khách viết tay], [Sai lệch kiểu được phát hiện ở thời điểm biên dịch; nguyên lý N4.],
    [Quét siêu tham số], [Một plugin chiến lược chọn các tổ hợp; mỗi tổ hợp là một lần chạy thông thường], [Bộ tối ưu siêu tham số của framework; chiến lược tối ưu thích ứng (adaptive) dựa trên kết quả các lần thử trước], [Lần chạy thông thường có sẵn sự kiện, hủy và phục hồi; không tranh chấp GPU. Đổi lại, chiến lược chỉ duyệt không gian tìm kiếm mà chưa khai thác kết quả của các lần chạy trước, nên chưa hỗ trợ quét thích nghi.],
    [Cột tác vụ và chiến lược quét], [Văn bản tự do, kiểm tra ở API], [Kiểu liệt kê của PostgreSQL], [Thêm một tác vụ hay chiến lược chỉ là thêm một lớp; kiểu liệt kê buộc phải có một migration cho mỗi lần thêm.],
    [Thông tin bí mật của người dùng], [Mã hóa token Hugging Face khi lưu; chỉ dùng cho mô hình của chính người dùng đó], [Dùng token cấu hình trên máy chủ], [Token của máy chủ không bao giờ được dùng thay cho người dùng; máy huấn luyện từ xa không bao giờ nhận token.],
  ),
) <tab:decisions>
