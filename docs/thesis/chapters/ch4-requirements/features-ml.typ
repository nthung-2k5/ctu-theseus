#import "../../template/lib.typ": *

==== Huấn luyện và quét siêu tham số

#uc-spec(
  "FR-09",
  [Huấn luyện và quét siêu tham số],
  [Người dùng],
  [Bắt buộc],
  [Huấn luyện một mô hình trên một bản chụp mà không phải viết cấu hình; hoặc quét nhiều tổ hợp siêu tham số.],
  [Association: Người dùng. Include: Kiểm tra và biên dịch cấu hình. Extend: Quét siêu tham số, Dùng mô hình riêng. Generalization: không có.],
  [
+ Người dùng mở trang tạo lần huấn luyện, nhập tên và chọn bản chụp.
+ Hệ thống đề xuất backend, mô hình nền và siêu tham số mặc định; người dùng có thể thay đổi hoặc mở thiết lập nâng cao.
+ Người dùng bấm chạy.
+ Hệ thống kiểm tra, biên dịch cấu hình, tạo lần chạy ở trạng thái chờ trong hàng đợi và phản hồi ngay.
+ Bộ điều phối nhận việc, huấn luyện, rồi đánh giá mô hình trên tập kiểm thử.
  ],
  alt: [
- 3a. Thiếu điều kiện (chưa có bản chụp, chưa đủ lớp): nút chạy bị vô hiệu hóa, kèm thông báo cho biết cần làm gì.
- 4a. Bản chụp chưa sẵn sàng (409), backend hoặc mô hình bị tắt (400), siêu tham số ngoài khoảng (422): hệ thống từ chối, không tạo lần chạy.
- 5a. Người dùng hủy: lần chạy dừng ở lô dữ liệu kế tiếp và chuyển sang "đã hủy".
- 2a. Quét siêu tham số: người dùng chọn các giá trị ứng viên và chiến lược; hệ thống sinh nhiều lần chạy (tối đa 50).
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-TRAIN-01",
  [Liệt kê các backend huấn luyện khả dụng cho dự án; mỗi backend cung cấp danh sách mô hình nền (có sẵn, mô hình riêng của người dùng, mô hình dùng chung) và các siêu tham số kèm mô tả, giá trị mặc định, khoảng cho phép. Giao diện tạo biểu mẫu từ danh sách này.],
)
#req(
  "REQ-TRAIN-02",
  [Tạo lần huấn luyện với tên (1-255 ký tự), bản chụp, backend và siêu tham số. Backend được suy ra từ mô hình nền người dùng chọn; nếu không chỉ định, hệ thống dùng backend mặc định của tác vụ (@tab:task-backends), và với tác vụ không có backend mặc định thì dùng backend đầu tiên khả dụng hỗ trợ tác vụ. Hệ thống từ chối khi: bản chụp chưa ở trạng thái sẵn sàng (409); backend hoặc mô hình nền bị quản trị viên tắt (400); siêu tham số chứa tên khóa không được khai báo hoặc giá trị ngoài khoảng (422); cấu hình không biên dịch được (400, kèm lý do). Cấu hình được biên dịch và kiểm tra *trước* khi bản ghi được lưu, nên lỗi cấu hình không bao giờ phát sinh trong bộ điều phối.],
)
#req(
  "REQ-TRAIN-03",
  [Các mô hình học sâu cho ảnh, âm thanh, văn bản, dạng bảng và gán nhãn theo từ nhận các siêu tham số dùng chung (mô hình nền, số epoch 1-500, kích thước lô, tốc độ học, số epoch chờ trước khi dừng sớm, hạt giống, suy giảm trọng số, lịch tốc độ học hằng, tuyến tính hoặc cosine, số epoch khởi động, ngưỡng cắt gradient, độ chính xác hỗn hợp) và các siêu tham số riêng theo loại đầu vào: ảnh (cỡ ảnh vuông, dùng trọng số huấn luyện trước, đóng băng phần thân, lật ngang, bộ tối ưu AdamW hoặc SGD), dạng bảng (dropout, trọng số lớp theo tần suất), âm thanh (tần số lấy mẫu, độ dài đoạn, số dải mel, số đoạn chấm điểm cho mỗi bản ghi, SpecAugment), văn bản và gán nhãn theo từ (số từ tối đa, kích thước từ vựng, số lần xuất hiện tối thiểu của một từ). Mô hình nền lấy từ danh mục của tác vụ (sáu mô hình ảnh huấn luyện trước, hai mô hình âm thanh, hai mô hình văn bản học từ đầu, ba mạng nhiều tầng cho dạng bảng, một mô hình gán nhãn theo từ) hoặc là một mô hình riêng.],
)
#req(
  "REQ-TRAIN-04",
  [Phát hiện đối tượng, và phân loại ảnh khi chọn mô hình YOLO, nhận: mô hình nền (YOLO11 cỡ n, s, m, l, x), số epoch, kích thước lô, tốc độ học, số epoch chờ trước khi dừng sớm, cỡ ảnh (32-1280), bộ tối ưu (AdamW, Adam, SGD), dùng trọng số huấn luyện trước hay không, số tầng đầu được đóng băng (0-100) và hạt giống. Phân loại cần ít nhất hai lớp; phát hiện chấp nhận một lớp.],
)
#req(
  "REQ-TRAIN-05",
  [Phân loại video nhận: mô hình nền (MC3-18, R3D-18, R(2+1)D-18, S3D, Swin3D-T huấn luyện trước trên Kinetics-400), số khung hình mỗi đoạn (2-64), bước lấy khung (1-30), cỡ khung (32-512), số đoạn lấy từ mỗi video (1-10), bộ tối ưu, đóng băng phần thân, lật ngang ngẫu nhiên và hạt giống. Khung hình được lấy theo cùng một cách khi huấn luyện, đánh giá, suy luận và trong gói xuất.],
)
#req(
  "REQ-TRAIN-06",
  [Phép chia tập do người dùng gán trong bản chụp được giữ nguyên khi huấn luyện (huấn luyện, kiểm định, kiểm thử); hệ thống không chia lại ngẫu nhiên. Mọi thống kê mà quá trình huấn luyện học từ dữ liệu (trung bình, độ lệch chuẩn và giá trị thay thế ô trống của cột số, từ vựng của văn bản, trung bình và độ lệch chuẩn của phổ âm thanh, trọng số TF-IDF của văn bản) chỉ được tính trên tập huấn luyện.],
)
#req(
  "REQ-TRAIN-07",
  [Trên máy chủ, các lần huấn luyện chạy lần lượt theo thứ tự tạo, mỗi lúc chỉ một lần chạy trên GPU. Huấn luyện không bao giờ được thử lại tự động. Có thể hủy lần chạy đang chờ trong hàng đợi hoặc đang chạy (dừng ở lô dữ liệu kế tiếp, hoặc ngay sau lần fit với các mô hình không huấn luyện theo epoch; trạng thái "đã hủy" hiển thị ngay) và xóa lần chạy đã kết thúc.],
)
#req(
  "REQ-TRAIN-08",
  [Quét siêu tham số: không gian tìm kiếm ánh xạ tên siêu tham số tới danh sách giá trị ứng viên (không rỗng), một chiến lược trong số đã cài (lưới, ngẫu nhiên, ngẫu nhiên không lặp, cân bằng, từng siêu tham số một; giao diện liệt kê đúng các chiến lược đã cài; chiến lược lạ bị từ chối), số lần chạy tối đa 1-50. Mọi chiến lược đều sinh toàn bộ các lần thử ngay từ đầu, và số lần thử bị cắt ở mức tối đa, không lấy mẫu lại; chiến lược không thấy được kết quả của các lần thử trước (chưa có quét thích nghi). Mỗi lần chạy thử là một lần huấn luyện bình thường đặt tên "tên - trial N"; lần chạy không biên dịch được vẫn được ghi lại ở trạng thái lỗi để bảng xếp hạng đủ số lần thử.],
)
#req(
  "REQ-TRAIN-09",
  [Trạng thái quét tự chuyển sang hoàn tất khi mọi lần thử đã kết thúc (được tính mỗi khi đọc); hủy một lượt quét sẽ hủy mọi lần thử chưa kết thúc.],
)
#req(
  "REQ-TRAIN-10",
  [Khi dịch vụ khởi động lại, mọi lần huấn luyện đang chạy *trên máy chủ* bị đánh dấu lỗi ("máy chủ khởi động lại trong khi huấn luyện") và không được tự chạy lại; các lần đang chờ trong hàng đợi được giữ nguyên và sẽ được nhận. Lần chạy đang ở máy huấn luyện từ xa không bị can thiệp. Lần chạy không có heartbeat hoặc sự kiện nào trong 900 giây bị đánh dấu lỗi, dù chạy ở đâu.],
)
#req(
  "REQ-TRAIN-11",
  [Dùng được mô hình riêng làm mô hình nền nếu chủ dự án được phép thấy mô hình đó, ở trạng thái sẵn sàng, đang bật, chưa lưu trữ và đúng tác vụ (xem REQ-BYOM).],
)
#req(
  "REQ-TRAIN-12",
  [Với dữ liệu dạng bảng và văn bản, người dùng chọn được các mô hình học máy cổ điển, huấn luyện một lần trên CPU và không theo epoch. Các mô hình được hỗ trợ gồm gradient boosting theo histogram, rừng ngẫu nhiên, hồi quy logistic và hồi quy ridge cho dạng bảng; hồi quy logistic và Naive Bayes trên TF-IDF cho văn bản. Siêu tham số gồm số cây hoặc số vòng, độ sâu, hệ số điều chuẩn, trọng số lớp và cấu hình TF-IDF (kiểu tách từ, số n-gram tối đa, số đặc trưng tối đa, tần suất tài liệu tối thiểu, TF dạng log). Tệp mô hình do máy huấn luyện từ xa gửi về được nạp trên máy chủ mà không chạy mã tùy ý.],
)
#req(
  "REQ-TRAIN-15",
  [Hai tác vụ không giám sát trên dữ liệu dạng bảng dùng các mô hình cổ điển: phân cụm bằng k-means hoặc mô hình hỗn hợp Gauss (Gaussian mixture), và phát hiện bất thường bằng isolation forest hoặc local outlier factor ở chế độ phát hiện điểm mới (mô hình lưu cả các dòng huấn luyện). Huấn luyện không đọc nhãn: mọi dòng đều được dùng, nhãn của phát hiện bất thường (nếu có) chỉ dùng để chấm điểm. Siêu tham số riêng gồm số cụm (2-100, mặc định 3), tỉ lệ bất thường dự kiến (lớn hơn 0, tối đa 0,5; để trống thì dùng ngưỡng tự động) và số láng giềng (1-500, mặc định 20). Mô hình được huấn luyện một lần nên chỉ có một điểm mất mát: quán tính trên mỗi dòng (k-means), trung bình âm log hợp lý (Gaussian mixture) hoặc trung bình điểm bất thường.],
)
#req(
  "REQ-TRAIN-13",
  [Bốn tác vụ sinh văn bản (sinh văn bản, tóm tắt, chuỗi sang chuỗi, hỏi đáp) tinh chỉnh bằng LoRA một mô hình ngôn ngữ nhân quả (causal LM) do người dùng nhập; không có mô hình có sẵn. Siêu tham số gồm hạng, hệ số alpha và dropout của LoRA, độ dài tối đa của lời nhắc (prompt) cùng câu trả lời và của câu trả lời, số lô cộng dồn gradient, tái tính kích hoạt (gradient checkpointing) và lượng tử hóa 4 hoặc 8 bit của trọng số gốc (QLoRA, cần GPU NVIDIA). Mô hình đã huấn luyện là một thư mục mô hình Hugging Face tự chứa: phục vụ, xuất và huấn luyện trên máy huấn luyện từ xa đều không cần tệp của mô hình gốc.],
)
#req(
  "REQ-TRAIN-14",
  [Một siêu tham số mà backend không thực hiện được cho loại đầu vào hay kiểu huấn luyện của lần chạy (ví dụ số epoch với một mô hình cổ điển, hay một siêu tham số của ảnh khi huấn luyện dữ liệu dạng bảng) bị *từ chối* khi biên dịch và không được đưa vào biểu mẫu, thay vì bị bỏ qua: nếu bị bỏ qua, một lần quét theo siêu tham số đó sẽ chạy nhiều lần chạy giống hệt nhau mà không đo được gì. Có hai ngoại lệ có chủ đích, trong đó siêu tham số được bỏ qua: siêu tham số chỉ thuộc một nhóm mô hình cổ điển (số cây, độ sâu, hệ số điều chuẩn) khi mô hình được chọn thuộc nhóm khác, để một lượt quét theo cả mô hình lẫn siêu tham số đó vẫn chạy được; và các giá trị do chính mô hình riêng quy định (cỡ ảnh của mô hình ảnh nhập về; kích thước từ vựng, số lần xuất hiện tối thiểu của một từ và dropout của mô hình văn bản nhập về).],
)

==== Huấn luyện trên máy từ xa

#uc-spec(
  "FR-10",
  [Huấn luyện trên máy từ xa],
  [Quản trị viên, Máy huấn luyện từ xa],
  [Không bắt buộc],
  [Cho phép việc huấn luyện diễn ra trên một máy khác có GPU, trong khi máy chủ vẫn là nơi duy nhất giữ trạng thái.],
  [Association: Quản trị viên (đăng ký máy), Máy huấn luyện từ xa (nhận việc). Include, Extend, Generalization: không có.],
  [
+ Quản trị viên đăng ký một máy huấn luyện từ xa và nhận token (hiển thị một lần).
+ Người vận hành chạy tiến trình máy huấn luyện từ xa với token, địa chỉ API và khóa kho đối tượng.
+ Máy huấn luyện từ xa định kỳ gửi yêu cầu nhận việc; máy chủ giao một lần chạy phù hợp.
+ Máy huấn luyện từ xa huấn luyện, gửi heartbeat và chỉ số, tải kết quả lên kho đối tượng và báo kết thúc.
+ Trang lần chạy hiển thị nơi huấn luyện.
  ],
  alt: [
- 3a. Không có việc phù hợp: máy chủ trả về rỗng; máy huấn luyện từ xa chờ rồi hỏi lại.
- 4a. Máy huấn luyện từ xa mất liên lạc quá thời hạn heartbeat: lần chạy bị đánh dấu lỗi.
- 4b. Người dùng hủy lần chạy: máy huấn luyện từ xa nhận yêu cầu hủy ở lần báo kế tiếp và dừng.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-WORK-01",
  [Máy huấn luyện từ xa chủ động *lấy* việc (pull): máy chỉ mở kết nối ra ngoài (tới API và kho đối tượng), không cần mở cổng nhận kết nối và không kết nối tới cơ sở dữ liệu. Mọi thay đổi trạng thái của lần chạy vẫn do máy chủ ghi, thông qua cùng bộ ghi sự kiện mà việc huấn luyện cục bộ sử dụng.],
)
#req(
  "REQ-WORK-02",
  [Máy huấn luyện từ xa xác thực bằng token `thwk_...`, máy chủ chỉ lưu giá trị băm, và token chỉ hiển thị một lần khi đăng ký. Yêu cầu nhận việc khai báo các backend mà máy huấn luyện được và phiên bản giao thức; phiên bản khác với máy chủ bị từ chối kèm thông báo cần nâng cấp.],
)
#req(
  "REQ-WORK-03",
  [Định tuyến tự động: một lần chạy mới được *giữ lại* cho máy huấn luyện từ xa tối đa 20 giây nếu có một máy huấn luyện từ xa đang bật, chưa bị thu hồi, đã liên lạc trong vòng 30 giây gần nhất, huấn luyện được backend của lần chạy và đang rảnh; quá hạn đó, hoặc không có máy huấn luyện từ xa như vậy, máy chủ tự huấn luyện. Khi không đăng ký máy huấn luyện từ xa nào, hành vi giống hệt hệ thống không có tính năng này.],
)
#req(
  "REQ-WORK-04",
  [Một máy huấn luyện từ xa chạy mỗi lúc một lần huấn luyện. Việc nhận việc dùng cùng phép cập nhật có điều kiện như máy chủ, nên một lần chạy không bao giờ được giao cho hai bên.],
)
#req(
  "REQ-WORK-05",
  [Lần chạy dùng mô hình riêng chỉ được giao cho máy huấn luyện từ xa khi máy huấn luyện từ xa tự lấy được mô hình mà không cần bí mật nào (mô hình tải lên, hoặc mô hình Hub công khai) và backend khai báo rằng mô hình đã huấn luyện của nó nạp, phục vụ và xuất được chỉ từ kết quả của lần chạy. Mô hình Hub riêng tư luôn huấn luyện trên máy chủ: token của chủ mô hình không bao giờ rời máy chủ.],
)
#req(
  "REQ-WORK-06",
  [Máy huấn luyện từ xa gửi chỉ số theo lô kèm heartbeat; phản hồi cho biết lần chạy đã bị hủy hoặc đã kết thúc để máy huấn luyện từ xa dừng. Sự kiện đến sau khi lần chạy đã kết thúc bị bỏ qua. Khi máy báo kết quả cuối, máy chủ chỉ phản hồi thành công sau khi trạng thái cuối đã được commit; nếu không ghi được, máy chủ trả về mã 503 để máy gửi lại. Máy huấn luyện từ xa chỉ thao tác được trên lần chạy mà chính nó đang giữ.],
)
#req(
  "REQ-WORK-07",
  [Tắt một máy huấn luyện từ xa chỉ ngăn nó nhận việc mới; lần chạy đang huấn luyện vẫn tiếp tục. Thu hồi một máy huấn luyện từ xa là vĩnh viễn và chuyển ngay trạng thái lần chạy đang đảm nhiệm sang lỗi, vì máy đã bị thu hồi không còn báo cáo được. Máy huấn luyện từ xa mất liên lạc bị phát hiện bằng cùng cơ chế hết hạn heartbeat.],
)

==== Theo dõi chỉ số và đánh giá

#uc-spec(
  "FR-11",
  [Theo dõi chỉ số và đánh giá],
  [Người dùng],
  [Bắt buộc],
  [Cho người dùng thấy mô hình đang học thế nào trong lúc huấn luyện và xem báo cáo đánh giá khi kết thúc.],
  [Association: Người dùng. Include, Extend, Generalization: không có.],
  [
+ Người dùng mở trang của lần chạy.
+ Trang lần chạy nhận sự kiện trực tiếp từ máy chủ; biểu đồ chỉ số cập nhật theo từng epoch.
+ Khi huấn luyện xong, hệ thống đánh giá mô hình và lưu báo cáo.
+ Người dùng xem báo cáo (độ chính xác, F1, ma trận nhầm lẫn, mAP, sai số hoặc chỉ số không giám sát), các mẫu dự đoán sai, cấu hình đã dùng, và so sánh các lần chạy.
  ],
  alt: [
- 2a. Mất kết nối: trình duyệt kết nối lại và nhận lại các sự kiện bị lỡ, không trùng không thiếu; nếu phiên đã hết hạn, giao diện làm mới phiên rồi mới kết nối lại.
- 3a. Bản chụp không có tập kiểm thử hay kiểm định: hệ thống đánh giá trên dữ liệu huấn luyện, đánh dấu "(train)" và không xét lần chạy đó là lần chạy tốt nhất.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-EVAL-01",
  [Mỗi thay đổi trạng thái và mỗi chỉ số theo epoch (tập, tên chỉ số, giá trị hữu hạn) được ghi thành một sự kiện có số thứ tự và được đẩy ngay tới trình duyệt. Khi trình duyệt kết nối lại, người dùng nhận lại đúng phần đã bỏ lỡ, không mất và không trùng, miễn là tiến trình máy chủ vẫn đang hoạt động (sự kiện đã chuyển cho bộ ghi nhưng chưa commit sẽ mất nếu tiến trình dừng đột ngột); các sự kiện cũ hơn 7 ngày được tự động xóa.],
)
#req(
  "REQ-EVAL-02",
  [Một thay đổi trạng thái đến muộn không bao giờ làm thay đổi trạng thái của lần chạy đã kết thúc (đã thành công, lỗi hoặc đã hủy): thay đổi đó bị bỏ qua và không sinh sự kiện.],
)
#req(
  "REQ-EVAL-03",
  [Epoch tốt nhất của một lần chạy là epoch có giá trị mất mát (`loss`) trên tập kiểm định thấp nhất cho đến thời điểm đó, không phụ thuộc loại tác vụ.],
)
#req(
  "REQ-EVAL-04",
  [Sau khi huấn luyện xong, hệ thống đánh giá trên tập kiểm thử (nếu rỗng thì tập kiểm định, nếu vẫn rỗng thì toàn bộ dữ liệu) và lưu báo cáo cùng toàn bộ dự đoán. Với tác vụ phân loại, báo cáo trình bày độ chính xác, điểm F1 trung bình không trọng số giữa các lớp (macro-F1), điểm F1 và số mẫu của từng lớp. Báo cáo chỉ hiển thị ma trận nhầm lẫn khi số lớp không quá lớn. Với hồi quy: MAE, RMSE, R². Với phát hiện đối tượng: mAP50, mAP50-95, precision, recall và chỉ số theo từng lớp. Với gán nhãn theo từ: các chỉ số tính theo từ và, khi các nhãn theo dạng BIO, precision, recall và F1 theo thực thể. Với tác vụ sinh văn bản: khớp chính xác, F1 theo token, ROUGE-1/2/L, mất mát và perplexity trên tối đa 200 dòng đầu của tập được đánh giá. Với phân cụm: hệ số silhouette (trên tối đa 2.000 dòng lấy mẫu bằng hạt giống cố định), chỉ số Davies-Bouldin, chỉ số Calinski-Harabasz, quán tính trên mỗi dòng và kích thước từng cụm. Với phát hiện bất thường: tỉ lệ dòng bị đánh dấu bất thường và điểm bất thường trung bình; khi tập được đánh giá có dòng đã gán nhãn thì thêm ROC AUC, độ chính xác trung bình (average precision) và precision, recall, F1 tại ngưỡng. Báo cáo của hai tác vụ không giám sát không có ma trận nhầm lẫn hay danh sách mẫu sai. Lỗi khi đánh giá được ghi lại nhưng *không* khiến lần huấn luyện bị đánh dấu lỗi.],
)
#req(
  "REQ-EVAL-05",
  [Liệt kê các mẫu bị dự đoán sai (tối đa 500, theo độ tin cậy giảm dần) kèm nhãn thật, nhãn dự đoán, độ tin cậy và bản xem trước mẫu; có phân trang.],
)
#req(
  "REQ-EVAL-06",
  [So sánh một số lần chạy của dự án: biểu đồ một chỉ số theo epoch của các lần chạy trên cùng một hệ trục, và bảng trạng thái, điểm đánh giá, siêu tham số ban đầu của từng lần. Xem cấu hình của một lần chạy và tạo lần chạy mới từ cấu hình đó (biểu mẫu được điền sẵn).],
)

#req(
  "REQ-EVAL-07",
  [Mỗi lần chạy có một *điểm đánh giá* chọn theo báo cáo của nó: độ chính xác với bộ phân loại, mAP50 với bộ phát hiện, R² (rồi RMSE, MAE) với bộ hồi quy, F1 theo thực thể với bộ gán nhãn theo từ có nhãn BIO, ROC AUC với bộ phát hiện bất thường được chấm bằng nhãn (không có nhãn thì không có điểm đại diện), ROUGE-L với tác vụ sinh văn bản, hệ số silhouette với phân cụm; kèm tên hiển thị và chiều tối ưu ("cao hơn là tốt hơn" hay ngược lại). Danh sách lần chạy, dấu "lần chạy tốt nhất", trang tổng quan và trang so sánh dùng điểm này, không mặc định là độ chính xác. Mỗi chỉ số có thể dùng làm chỉ số đánh giá đại diện tương ứng với một plugin (một lớp cho mỗi khóa trong khối `overall`, kèm thứ tự ưu tiên): chỉ số đầu tiên theo thứ tự ưu tiên xuất hiện trong báo cáo sẽ được chọn làm đại diện, và muốn thêm một chỉ số mới chỉ cần thêm một lớp, vì giao diện đọc nhãn hiển thị và hướng tối ưu (cao hơn hay thấp hơn là tốt hơn) trực tiếp từ định nghĩa chỉ số.],
)
#req(
  "REQ-EVAL-08",
  [Điểm đánh giá ghi lại tập mà báo cáo đã dùng (kiểm thử, kiểm định hoặc toàn bộ dữ liệu). Điểm tính trên toàn bộ dữ liệu, tức gồm cả tập huấn luyện, được hiển thị kèm dấu "(train)" và không bao giờ được chọn làm lần chạy tốt nhất của dự án.],
)

==== Suy luận

#uc-spec(
  "FR-12",
  [Suy luận],
  [Người dùng, Chương trình bên thứ ba],
  [Bắt buộc],
  [Dùng mô hình đã huấn luyện để dự đoán một mẫu hoặc cả tệp CSV, từ giao diện hoặc từ chương trình bằng khóa API.],
  [Association: Người dùng (thẻ thử), Chương trình bên thứ ba (API dự đoán). Include: Kiểm tra khóa API và giới hạn tốc độ (với API). Extend, Generalization: không có.],
  [
+ Người dùng mở thẻ "Try" của một lần chạy đã thành công, hoặc chương trình gọi `POST /api/v1/predict/{run_id}` kèm khóa API.
+ Người dùng nhập hoặc tải lên một đầu vào (ảnh, văn bản, âm thanh, dòng dữ liệu) hoặc một tệp CSV.
+ Hệ thống kiểm tra đầu vào, nạp mô hình (có bộ nhớ đệm) và dự đoán ngay trong yêu cầu.
+ Hệ thống trả về nhãn, độ tin cậy hoặc giá trị dự đoán (hoặc hộp bao, nhãn theo từ, văn bản sinh ra, cụm, điểm bất thường).
  ],
  alt: [
- 1a. Khóa API sai hoặc đã thu hồi (401), lần chạy không thuộc tài khoản sở hữu khóa, hoặc vượt giới hạn 60 yêu cầu mỗi phút: hệ thống từ chối (với giới hạn tốc độ thì kèm `Retry-After`).
- 3a. Đầu vào không hợp lệ: hệ thống báo lỗi (422).
- 3b. Bản chụp của lần chạy có tiền xử lý: hệ thống áp dụng lại các thao tác đó lên đầu vào trước khi dự đoán, và thẻ thử cho biết các thao tác được áp dụng tự động.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-INFER-01",
  [Dự đoán một mẫu: đầu vào theo tác vụ: một tệp ảnh hoặc âm thanh (đúng loại nội dung, tối đa 25 MB) hoặc video (tối đa 100 MB), các trường văn bản bắt buộc không rỗng, hoặc một bản ghi dạng bảng (giá trị chuỗi hoặc số). Đầu vào sai trả về mã 422 kèm lý do.],
)
#req(
  "REQ-INFER-02",
  [Đầu ra theo loại tác vụ: phân loại (danh sách lớp và xác suất, giữ top-k với k từ 1 đến 1000), hồi quy (một giá trị), văn bản, nhãn theo token, danh sách phát hiện (hộp bao theo tỉ lệ của ảnh, lớp và độ tin cậy), cụm được gán kèm mức gần của dòng với từng cụm (giá trị cao hơn là gần hơn), hoặc điểm bất thường kèm ngưỡng (điểm cao hơn ngưỡng là bất thường).],
)
#req(
  "REQ-INFER-03",
  [Dự đoán hàng loạt: nhận tệp CSV (tối đa 10.000 dòng) cho tác vụ văn bản và dạng bảng, trả về chính các dòng đã tải lên (giá trị trước tiền xử lý) kèm các cột dự đoán, số dòng trong header `X-Row-Count` và các thao tác tiền xử lý đã áp dụng trong header `X-Preprocessing`.],
)
#req("REQ-INFER-04", [Chỉ lần huấn luyện đã thành công mới được dùng để suy luận (ngược lại, hệ thống trả về mã 409).])
#req(
  "REQ-INFER-05",
  [Tối đa 2 lượt suy luận chạy đồng thời. Yêu cầu không có lượt trống trong vòng 1 giây nhận mã 503 kèm `Retry-After: 5`; yêu cầu chạy quá 600 giây nhận mã 504. Lỗi nội bộ chỉ trả về thông báo chung, chi tiết (đường dẫn, khóa) chỉ ghi vào nhật ký máy chủ.],
)
#req(
  "REQ-INFER-06",
  [Mô hình đã nạp được giữ trong bộ nhớ đệm LRU trong tiến trình (mặc định 2 mô hình); có endpoint nạp sẵn mô hình (warm-up), giảm độ trễ của lần gọi đầu.],
)
#req(
  "REQ-INFER-07",
  [Dự đoán trên giao diện và dự đoán qua API dùng khóa dùng chung một hàm xử lý, nên cho cùng kết quả và cùng cách kiểm tra đầu vào.],
)
#req(
  "REQ-INFER-08",
  [Khi bản chụp mà lần chạy đã dùng có thao tác tiền xử lý, hệ thống áp dụng lại các thao tác của *tập huấn luyện*, theo đúng thứ tự và với đúng giá trị đã học khi xây dựng bản chụp, cho mọi đầu vào của cả hai API trước khi đưa vào mô hình; tệp được giải mã, biến đổi và mã hóa lại như khi xây dựng bản chụp. Phản hồi nêu các thao tác đã áp dụng (trường `preprocessing`), và thẻ "Try", "Use & share" cho người dùng biết cần đưa vào dữ liệu thô.],
)

==== Xuất mô hình

#uc-spec(
  "FR-13",
  [Xuất mô hình],
  [Người dùng],
  [Bắt buộc],
  [Đưa mô hình ra khỏi nền tảng dưới dạng dùng được ngay: ONNX, bộ mã nguồn máy khách, ứng dụng PWA hoặc Flutter, thư mục Hugging Face; hoặc chia sẻ mô hình dưới dạng một ứng dụng mở bằng đường dẫn công khai, để người dùng cuối sử dụng mà không phải cài đặt gì.],
  [Association: Người dùng. Include: Tạo mẫu chuẩn để tự kiểm chứng. Extend, Generalization: không có.],
  [
+ Người dùng mở thẻ "Use & share" của một lần chạy đã thành công.
+ Người dùng chọn một định dạng xuất trong danh sách các định dạng phù hợp với lần chạy.
+ Hệ thống đưa việc xuất vào hàng đợi và phản hồi ngay; bộ điều phối chuyển đổi mô hình, đóng gói kèm `preprocessing.json`, mẫu chuẩn và mã máy khách.
+ Khi bản xuất sẵn sàng, người dùng tải gói về.
  ],
  alt: [
- 3a. Chuyển đổi lỗi: bản xuất chuyển trạng thái lỗi kèm thông điệp; quản trị viên có thể đưa nó trở lại hàng đợi.
- 2a. Bản chụp có tiền xử lý: thẻ "Use & share" cho biết gói mang theo các thao tác đó và máy khách sinh sẵn áp dụng lại chúng.
- 2b. Chia sẻ dưới dạng ứng dụng: người dùng xác nhận lời cảnh báo rằng bất kỳ ai có đường dẫn cũng tải được mô hình; hệ thống tạo bản xuất PWA nếu chưa có, rồi trả về đường dẫn công khai kèm mã QR. Người dùng có thể đổi sang đường dẫn mới hoặc ngừng chia sẻ bất cứ lúc nào.
  ],
)

*Yêu cầu chi tiết:*

#req(
  "REQ-EXP-01",
  [Liệt kê các định dạng xuất phù hợp với lần chạy: phù hợp với tác vụ, backend của lần chạy thực sự tạo ra được loại tệp mô hình mà định dạng cần, và đang được bật. Định dạng có thể kèm lưu ý hiển thị cạnh lựa chọn. Devkit và ứng dụng chỉ được liệt kê cho loại mô hình mà chúng hỗ trợ: tất cả đều hỗ trợ phân loại, hồi quy và phát hiện đối tượng (kể cả ảnh, âm thanh, văn bản và dạng bảng), phân cụm và phát hiện bất thường, riêng devkit Python hỗ trợ thêm video; với các trường hợp còn lại chỉ có gói Mô hình.],
)
#req(
  "REQ-EXP-02",
  [Các định dạng: *Mô hình* (`onnx`, `hf_model`); *Devkit* (`python_devkit`, `typescript_devkit`, `csharp_devkit`, `java_devkit`); *Ứng dụng* (`pwa_app`, `flutter_app`). Devkit và ứng dụng chỉ dùng ONNX; `hf_model` chỉ dành cho mô hình ngôn ngữ, vì một mô hình sinh văn bản không có đồ thị ONNX hình dạng cố định.],
)
#req(
  "REQ-EXP-03",
  [Tạo bản xuất cho lần chạy đã thành công (nếu chưa, hệ thống trả về mã 409). Trạng thái: chờ, đang chuyển đổi, đang đóng gói, sẵn sàng hoặc lỗi. Việc chuyển đổi mô hình chỉ thực hiện một lần cho mỗi loại tệp mô hình của mỗi lần chạy; các bản xuất ở định dạng khác dùng lại kết quả này.],
)
#req(
  "REQ-EXP-04",
  [Sau khi chuyển đổi, hệ thống cho mô hình dự đoán một dòng thật của tập kiểm thử và lưu đầu vào cùng dự đoán thành *mẫu chuẩn* (`expected.json`). Khi bản chụp có tiền xử lý, đầu vào của mẫu chuẩn là mẫu gốc *trước* tiền xử lý và được đưa qua cùng cơ chế áp dụng lại như một yêu cầu suy luận; mẫu chuẩn tạo từ đầu vào đã tiền xử lý được tạo lại hoặc không được đưa vào gói.],
)
#req(
  "REQ-EXP-05",
  [Gói là tệp zip có thể tái lập (dấu thời gian cố định, mô hình lưu không nén), kèm tổng kiểm SHA-256 và dung lượng; tải xuống qua URL có chữ ký tạm thời của kho đối tượng. Gói được ghi dần xuống đĩa (dùng ZIP64 khi cần) và tải lên kho theo từng phần, nên bộ nhớ không tăng theo kích thước mô hình; trước khi tải mô hình đã chuyển đổi về để đóng gói, và trước khi chuyển đổi mô hình ngôn ngữ, hệ thống kiểm tra dung lượng đĩa trống và báo lỗi rõ ràng nếu không đủ.],
)
#req(
  "REQ-EXP-06",
  [Gói Mô hình gồm tệp mô hình, `preprocessing.json` (đúng các tham số tiền xử lý đã dùng khi huấn luyện), `labels.txt` (với phân loại) và hướng dẫn; tiền xử lý của bản chụp (nếu có) nằm trong khóa `datasetPreprocessing` của `preprocessing.json`; gói `hf_model` gồm thư mục mô hình Hugging Face, `preprocessing.json` (bố cục lời nhắc, cách cắt và giải mã tham lam), một máy khách Python, ví dụ và tập lệnh `verify`. Gói Devkit thêm mã nguồn máy khách, ví dụ, tập lệnh `verify`, mẫu chuẩn và mẫu đầu vào; devkit chỉ chứa mã nguồn, không bao gồm tệp cấu hình dự án hay tệp biên dịch (build files); hướng dẫn nêu các thư viện cần thêm. Gói Ứng dụng là ứng dụng chạy sẵn (PWA hoặc Flutter) có chức năng tự kiểm tra tích hợp.],
)
#req(
  "REQ-EXP-07",
  [Danh sách lớp của mọi bản xuất (`preprocessing.json`, `labels.txt`, mẫu chuẩn) lấy từ chính mô hình đã huấn luyện, theo đúng thứ tự lớp mà mô hình đã học, tuyệt đối không lấy từ danh sách lớp hiện tại của dự án (danh sách này có thể đã đổi, và không cho biết thứ tự lớp của mô hình).],
)
#req(
  "REQ-EXP-08",
  [Máy khách trong devkit và ứng dụng cài đặt lại tiền xử lý cho ảnh, âm thanh (phổ log-mel), văn bản (mã số của từ), dữ liệu dạng bảng và gán nhãn theo từ, cùng hậu xử lý của phát hiện đối tượng (lọc theo độ tin cậy, loại hộp chồng lấn, quy đổi ngược tọa độ sau biến đổi letterbox). Với kiểu đầu vào mà một máy khách không cài đặt (video ngoài devkit Python, bộ tách từ của Hugging Face ngoài devkit Python), máy khách báo lỗi rõ ràng thay vì trả về dự đoán sai mà không báo, còn `preprocessing.json` vẫn giữ đủ tham số để người dùng tự cài đặt. Máy khách áp dụng `datasetPreprocessing` trước công thức của mô hình và từ chối công thức hoặc thao tác mà nó không nhận ra; thao tác video chỉ được cài đặt ở Python. Mô hình văn bản của scikit-learn nhận nguyên văn bản dưới dạng một chuỗi, nên mọi máy khách gửi trực tiếp văn bản thô. Máy khách cho phân cụm và phát hiện bất thường đọc loại đầu ra này từ `preprocessing.json` và không áp dụng softmax lên mức gần của các cụm.],
)
#req(
  "REQ-EXP-09",
  [Cách đổi cỡ ảnh là một phần của gói: `preprocessing.json` ghi chế độ (kéo giãn về hình vuông, hoặc co cạnh ngắn rồi cắt giữa như YOLO phân loại). Mọi máy khách sinh sẵn cài đặt cả hai và phải *từ chối* mọi chế độ không được hỗ trợ thay vì tự ý kéo giãn ảnh.],
)
#req(
  "REQ-EXP-10",
  [Việc xuất được thử lại tối đa 3 lần, cách nhau 30 giây; khi khởi động lại, bản xuất đang dở được đưa trở lại hàng đợi (hoặc bị đánh dấu lỗi nếu hết lượt thử). Mọi lần chuyển sang trạng thái cuối đều là cập nhật có điều kiện, nên kết quả đến muộn không ghi đè trạng thái đã được phục hồi.],
)
#req(
  "REQ-EXP-11",
  [Chủ lần chạy có thể chia sẻ ứng dụng PWA của lần chạy qua một đường dẫn công khai (mỗi lần chạy có một đường dẫn, chứa một chuỗi ngẫu nhiên 128 bit); bất kỳ ai có đường dẫn đều mở và cài đặt được ứng dụng mà không cần tài khoản, và việc suy luận vẫn diễn ra trên thiết bị của người đó. Ứng dụng được phục vụ từ một origin riêng, không bao giờ dùng chung origin với giao diện nền tảng; ngoài môi trường phát triển, nếu máy chủ chưa được cấu hình origin này thì chức năng chia sẻ không khả dụng. Chủ lần chạy có thể đổi sang đường dẫn mới hoặc ngừng chia sẻ: đường dẫn cũ mất hiệu lực ngay lập tức, còn thiết bị đã cài ứng dụng vẫn dùng được bản đã cài khi không có mạng. Lần chạy thuộc loại mô hình mà ứng dụng PWA chưa hỗ trợ, hoặc có định dạng PWA bị quản trị viên tắt, thì không chia sẻ được, và giao diện nêu rõ lý do.],
)
