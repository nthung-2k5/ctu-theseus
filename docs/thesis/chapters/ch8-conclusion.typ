#import "../template/lib.typ": *
#import "../meta.typ": meta

#heading(level: 1, numbering: none)[Phần kết luận] <ch:conclusion>

== Kết quả đạt được

=== Về kiến thức và kỹ năng

Qua quá trình thực hiện đề tài, tác giả đã:

- Nắm được quy trình xây dựng một hệ thống học máy hoàn chỉnh, từ thu thập và gán nhãn dữ liệu, chia tập, tiền xử lý và tăng cường, huấn luyện, đánh giá đến triển khai, và những bước nào trong đó là rào cản đối với người không chuyên.
- Hiểu các hướng tiếp cận giúp người không chuyên dùng học máy (AutoML, công cụ ít mã, lập trình trực quan, không cần mã) và cách thiết kế một giao diện ẩn các quyết định kỹ thuật mà vẫn bảo đảm chúng đúng: giá trị mặc định, ẩn tùy chọn nâng cao, kiểm tra sớm, thứ tự lớp và tiền xử lý lấy từ chính mô hình.
- Vận dụng được các framework học máy khác nhau (PyTorch, scikit-learn, Ultralytics YOLO, Hugging Face Transformers, PEFT/LoRA) và định dạng trao đổi ONNX, cùng các cơ chế bảo đảm an toàn khi nạp mô hình (safetensors, skops).
- Thiết kế và cài đặt một ứng dụng web có kiến trúc plugin, phân tầng rõ ràng; xử lý công việc kéo dài trong ứng dụng web (hàng đợi trên PostgreSQL, luồng sự kiện SSE có phát lại, phục hồi sau khởi động lại, máy huấn luyện từ xa).
- Sử dụng các công cụ phát triển hiện đại: FastAPI, React và TypeScript, sinh mã khách từ OpenAPI (Orval), .NET Aspire để điều phối môi trường phát triển, kiểm thử tự động với pytest và `bun test`.
- Rèn luyện kỹ năng đặc tả yêu cầu, lập kế hoạch kiểm thử và viết tài liệu kỹ thuật.

=== Về chương trình và khả năng ứng dụng

Đề tài đã xây dựng #meta.product, một nền tảng web cho phép người dùng không chuyên huấn luyện và triển khai mô hình học máy mà không cần viết mã (số liệu đếm từ kho mã ngày #meta.repo-checked):

- *Không cần mã:* một quy trình đầy đủ trên dữ liệu ảnh, từ tạo dự án đến tải gói xuất về, hoàn tất bằng 22 thao tác bắt buộc trên giao diện, với một quyết định kỹ thuật duy nhất là chọn tác vụ (KD-01). Bộ chọn tác vụ và các biểu mẫu được tạo từ mô tả của plugin; mọi cặp (tác vụ, backend) huấn luyện được mà người dùng không nhập siêu tham số nào, trong khi nền tảng đưa ra trung bình 16,3 quyết định thay họ (KD-02); mọi lựa chọn sai đã thử đều bị chặn trước khi tốn GPU (KD-03). Làm cùng việc của một lần chạy bằng tay cần 79 đến 115 dòng mã và bảy thư viện. Trên ba bài toán thật với dữ liệu công khai (Bank Marketing, UIT-VSFC, Beans), mô hình huấn luyện với thiết lập mặc định có độ chính xác chênh không quá 1,6 điểm phần trăm so với chương trình viết tay, và gói xuất cho cùng nhãn với nền tảng trên mọi mẫu kiểm thử (KD-04).
- *Giao diện tự cập nhật theo plugin:* chín nhóm plugin tự đăng ký; cùng một khai báo của plugin vừa dùng để tạo bộ chọn, biểu mẫu trên giao diện, vừa được máy chủ dùng để kiểm tra yêu cầu. Một plugin mới của mỗi nhóm dài 4 đến 24 dòng và được nền tảng nhận ra mà không sửa tệp nào của nền tảng (MR-01); 8/9 nhóm không cần sửa giao diện (MR-02); các backend hiện có được thêm vào mà không cần migration (MR-03).
- *Quy trình khép kín trên một giao diện* cho năm loại dữ liệu (ảnh, văn bản, âm thanh, dữ liệu dạng bảng, video), từ dữ liệu thô đến mô hình được phục vụ. Nền tảng có 5 backend huấn luyện (PyTorch, scikit-learn, YOLO, video, mô hình ngôn ngữ với LoRA), 11 thao tác tiền xử lý, 25 thao tác tăng cường và 5 chiến lược quét siêu tham số.
- *Triển khai không cần mã:* trang thử mô hình, dự đoán hàng loạt từ tệp CSV, API dự đoán dùng khóa API kèm đoạn mã gọi soạn sẵn, chia sẻ mô hình dưới dạng ứng dụng mở bằng đường dẫn công khai hoặc mã QR, và 8 định dạng xuất (ONNX, bộ mã nguồn Python, TypeScript, C\#, Java, ứng dụng PWA và Flutter, thư mục Hugging Face) kèm mẫu chuẩn để tự kiểm tra.
- *Các quyết định ẩn được thực hiện đúng:* bản chụp tái lập được (MH-01); mô hình xuất ra gán đúng tên lớp và cho dự đoán trùng với nền tảng (MH-02); thống kê chuẩn hóa chỉ học từ tập huấn luyện (MH-03); tiền xử lý đã chọn khi tạo bản chụp được áp dụng lại ở trang thử, API và gói xuất (MH-03).
- *Gán nhãn* cho phân loại, hồi quy, văn bản, nhãn cho từng từ và hộp bao; nhập bộ dữ liệu định dạng YOLO.
- *Huấn luyện* trên máy chủ hoặc trên máy huấn luyện từ xa; quét siêu tham số; theo dõi chỉ số theo thời gian thực. Ngoài các tác vụ có nhãn, phân cụm và phát hiện bất thường trên dữ liệu dạng bảng được huấn luyện không cần nhãn.
- *Xuất bộ dữ liệu:* một bản chụp tải về được dưới dạng CSV/JSON Lines, YOLO, COCO, bố cục Hugging Face datasets hoặc bản chụp gốc.
- *Mô hình riêng* từ Hugging Face hoặc từ tệp tải lên, có các kiểm tra an toàn (không nhận pickle hay mã, chống zip-slip, ghim phiên bản và mã băm).
- *Triển khai chính thức* trên một máy chủ bằng Docker Compose (TLS qua Caddy, kiểm tra trạng thái sẵn sàng, sao lưu và khôi phục); hai quy trình chính đã được kiểm thử đầu cuối tự động trên chính bản triển khai này chạy bằng Docker Desktop.
- *Quy mô:* khoảng 33,7 nghìn dòng Python ở phía máy chủ, 30,6 nghìn dòng TypeScript ở giao diện, 26,7 nghìn dòng kiểm thử phía máy chủ; 26 bảng dữ liệu; 105 thao tác API. Bộ kiểm thử tự động phía máy chủ có 2.248 trường hợp, 2.215 đạt, 33 trường hợp được bỏ qua (32 smoke test và một kiểm thử cần thư viện `datasets`) và không có trường hợp nào thất bại (@sec:verification).

Về khả năng ứng dụng, #meta.product phù hợp cho sinh viên, giảng viên và các nhóm nhỏ cần huấn luyện mô hình cho dữ liệu của riêng mình (phân loại ảnh sản phẩm, phân loại văn bản phản hồi, dự đoán trên dữ liệu bảng) rồi đưa mô hình vào ứng dụng của họ qua API hoặc gói mã nguồn, mà không phải tự viết mã huấn luyện. Hệ thống chạy trên một máy chủ (có GPU nếu cần huấn luyện nhanh) và có thể mở rộng năng lực huấn luyện bằng các máy huấn luyện từ xa.

== Hạn chế và khó khăn <sec:limits>

*Hạn chế của chương trình:*

+ Giao diện loại bỏ các quyết định kỹ thuật khi cấu hình nhưng chưa khi diễn giải kết quả: báo cáo đánh giá dùng thuật ngữ học máy, chưa có lời giải thích bằng ngôn ngữ thông thường hay gợi ý bước tiếp theo, và giao diện chỉ có tiếng Anh.
+ Việc áp dụng lại tiền xử lý của bản chụp chưa trùng hoàn toàn ở mọi máy khách: chỉ máy khách Python lặp lại bước nén lại ảnh JPEG và thao tác video chỉ có ở Python.
+ Nền tảng không phát hiện được rò rỉ dữ liệu do mẫu gần trùng, rò rỉ theo thời gian hay theo nhóm; chỉ mẫu trùng nguyên văn bị loại.
+ Endpoint dự đoán gắn với mã của lần chạy; chưa có endpoint cố định để thay mô hình mà không đổi địa chỉ phía chương trình gọi.
+ Dịch vụ phía máy chủ phải chạy đúng một tiến trình; chỉ năng lực huấn luyện mở rộng được. Hàng đợi sự kiện nằm trong bộ nhớ, nên các sự kiện chưa ghi sẽ mất khi tiến trình dừng đột ngột (TL-04).
+ Máy khách cho video, cho mô hình văn bản dùng bộ tách từ của Hugging Face và cho mô hình ngôn ngữ chỉ có bằng Python; chưa rõ bản biên dịch gốc (native build) của gói ONNX Runtime cho Flutter có toán tử tách từ mà mô hình văn bản của scikit-learn cần hay không.
+ Ứng dụng được chia sẻ qua đường dẫn mới chỉ được mở trong Chromium trên máy tính; chưa được cài trên điện thoại Android hay iPhone (cần tên miền công khai với chứng chỉ do tổ chức chứng thực cấp), và nền tảng chưa đếm hay giới hạn số lượt truy cập một đường dẫn.
+ Ai truy cập được ứng dụng đều đăng ký được tài khoản; chưa có chế độ duyệt đăng ký, hạn mức tài nguyên hay chia GPU công bằng giữa người dùng.
+ Các thao tác tăng cường mang tính tất định (lật ảnh) tạo ra bản sao trùng nhau khi yêu cầu nhiều bản sao mà không cảnh báo.
+ Hệ thống không lưu nhật ký đầu ra của quá trình huấn luyện; một lần huấn luyện scikit-learn đang chạy không hủy được ngay.
+ Thiết lập mặc định chưa tự điều chỉnh theo dữ liệu: trên Bank Marketing và UIT-VSFC, lớp hiếm bị bỏ sót (độ phủ 23% và 14%) mà nền tảng không gợi ý bật trọng số lớp. Dự đoán hàng loạt đòi hỏi tệp có đúng tên cột của mô hình và chưa có cho ảnh; thẻ thử mô hình dạng bảng chỉ có một ô JSON (KD-04).
+ Backend YOLO kéo theo ràng buộc giấy phép AGPL-3.0.
+ Cơ chế plugin có giới hạn: loại dữ liệu và kiểu nhãn là danh sách đóng, nên tác vụ cần kiểu nhãn mới vẫn phải sửa nhiều mã dùng chung (MR-03); plugin nằm trong mã nguồn của nền tảng và chỉ có hiệu lực sau khi khởi động lại; biểu mẫu nhập mô hình chưa tự cập nhật theo plugin nguồn mô hình (MR-02); một thao tác tiền xử lý mới còn phải được cài đặt lại ở sáu máy khách sinh sẵn.

*Hạn chế của việc kiểm thử:*

+ Chưa có đánh giá với người dùng thật. Các phép đo ở @sec:test-nocode cho thấy người dùng không phải viết mã và đếm được số thao tác, số quyết định được làm thay và lượng mã được tiết kiệm, nhưng không cho biết người không chuyên có hoàn thành được quy trình, hiểu được kết quả và hài lòng với nền tảng hay không. Chương trình đối chứng ở KD-04 do chính tác giả viết nên chỉ là một điểm tham chiếu, và ba bài toán ở đó được chạy bằng tập lệnh, không phải bởi người dùng.
+ Kiểm thử trên giao diện chạy trên một máy, bằng một tập lệnh: FR-03_01 được chạy thủ công vì cần token Hugging Face thật, máy huấn luyện từ xa ở HT-04 là một tiến trình thứ hai trên cùng máy, ứng dụng Flutter mới được chạy trên Windows (chưa trên Android và iOS) và kiểm thử tải bị giới hạn bởi hạn mức 60 yêu cầu mỗi phút của khóa API (@tab:test-summary). Những điểm của sản phẩm còn chưa đạt nằm ở @tab:test-defects. Kiểm thử đầu cuối tự động của CI mới bao phủ phân loại và phân cụm dữ liệu dạng bảng và việc chia sẻ dưới dạng ứng dụng.
+ Kiểm thử tính đúng đắn của mô hình (MH-02 và MH-03) mới thực hiện cho dữ liệu dạng bảng với scikit-learn và PyTorch; với ảnh và văn bản, mới có sự khớp giữa gói Python devkit và nền tảng trên hai bộ dữ liệu thật ở KD-04.
+ Đánh giá khả năng mở rộng dùng plugin thử viết trong tập lệnh và kiểm tra ở các hàm mà endpoint gọi, chứ không qua trình duyệt; backend và định dạng xuất thử không được dùng để huấn luyện hay đóng gói thật; số liệu chi phí thêm backend (MR-03) chỉ có tám điểm và do chính tác giả của phần dùng chung viết.
+ Bộ kiểm thử mới chạy trên Windows 11; bản triển khai Docker Compose mới chạy thử trên Docker Desktop với tên miền cục bộ, chưa trên máy chủ Linux thật, tên miền công khai hay với GPU trong container; máy huấn luyện từ xa chưa được thử trên hai máy vật lý riêng. Việc tải bộ dữ liệu đã xuất bằng thư viện Hugging Face `datasets` chưa được kiểm chứng. Độ bao phủ mã chưa được đo.

*Khó khăn:* Phạm vi của đề tài rộng (năm loại dữ liệu, năm framework, tám định dạng xuất) nên phần lớn thời gian dành cho việc giữ các phần khớp nhau, nhất là hợp đồng tiền xử lý giữa nền tảng và sáu máy khách sinh sẵn. Huấn luyện mô hình thật cần GPU, trong khi máy phát triển chỉ có GPU phổ thông với bộ nhớ hạn chế. Việc ẩn các quyết định kỹ thuật khỏi người dùng đòi hỏi nền tảng tự đảm nhận đúng chúng, trong khi nhiều sai sót của hệ thống học máy không gây thông báo nào, nên phải viết các tập lệnh kiểm thử riêng mới phát hiện được.

== Hướng phát triển <sec:future>

+ *Đánh giá với người dùng:* cho một nhóm sinh viên không chuyên thực hiện trọn quy trình trên giao diện, đo tỉ lệ hoàn thành, thời gian, số lần cần trợ giúp và điểm khả dụng SUS @brooke1996sus; so sánh với cùng nhóm làm việc đó bằng một công cụ không cần mã khác.
+ *Hỗ trợ diễn giải kết quả:* giải thích các độ đo bằng lời, gợi ý bước tiếp theo (thêm dữ liệu cho lớp yếu, thử mô hình khác), giao diện tiếng Việt.
+ *Hoàn tất kiểm thử:* đưa các trường hợp kiểm thử chức năng và đầu-cuối ở @ch:evaluation vào CI, đo API dự đoán dưới tải đồng thời, mở rộng kiểm thử tính đúng đắn sang ảnh, văn bản, âm thanh, YOLO, video và mô hình ngôn ngữ, thử máy huấn luyện từ xa trên hai máy thật và triển khai trên máy chủ Linux có tên miền, chứng chỉ công khai và GPU.
+ *Mở rộng việc áp dụng lại tiền xử lý:* đo trên dữ liệu ảnh, âm thanh và video bằng mô hình huấn luyện thật, chạy ứng dụng Flutter trên Android và iOS, và bổ sung thao tác video cho các máy khách ngoài Python.
+ *Dùng chung cho nhiều người:* đăng ký có kiểm soát, hạn mức tài nguyên theo người dùng và chia hàng đợi huấn luyện công bằng.
+ *Triển khai bền vững:* một endpoint cố định cho mỗi dự án, trỏ tới lần chạy được chọn.
+ *Bổ sung máy khách* cho video và cho bộ tách từ của Hugging Face bằng TypeScript, C\#, Java và các ứng dụng.
+ *Vận hành:* thay bus trong tiến trình bằng `LISTEN/NOTIFY` của PostgreSQL để chạy được nhiều bản sao của dịch vụ; làm hàng đợi sự kiện bền vững; lưu nhật ký huấn luyện; hạn mức tài nguyên theo người dùng.
+ *Plugin cài như gói riêng:* nạp plugin từ các gói Python được cài thêm, để bên thứ ba bổ sung tác vụ hay backend mà không sửa mã nguồn của nền tảng; cho biểu mẫu nhập mô hình tự cập nhật theo plugin nguồn mô hình.
+ *Tìm siêu tham số thích nghi* (tối ưu Bayes, dừng sớm các lần thử kém) dựa trên luồng sự kiện và cơ chế hủy hiện có.
+ *Cộng tác:* chia sẻ dự án giữa nhiều người dùng và kho phiên bản mô hình.
