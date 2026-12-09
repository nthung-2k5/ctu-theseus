#import "../template/lib.typ": *
#import "../meta.typ": meta

#heading(level: 1, numbering: none)[Phần giới thiệu] <ch:intro>

== Đặt vấn đề

Trong thập niên vừa qua, học máy, đặc biệt là học sâu, đã trở thành nền tảng của nhiều ứng dụng thực tiễn, chẳng hạn nhận dạng ảnh trong y tế và nông nghiệp, phân loại văn bản trong chăm sóc khách hàng, phân loại âm thanh, hoặc dự báo trên dữ liệu dạng bảng trong tài chính và quản trị. Những người có nhu cầu dùng học máy, như một giảng viên muốn phân loại ảnh mẫu vật, một nhóm nhỏ muốn phân loại phản hồi của khách hàng hay một sinh viên ngành khác muốn dự đoán trên bảng số liệu của mình, thường có dữ liệu và biết rõ mình muốn gì, nhưng không có kỹ năng lập trình. Đối với họ, khó khăn không nằm ở việc lựa chọn kiến trúc mạng mà ở toàn bộ chuỗi công việc từ dữ liệu đến một mô hình dùng được, gồm bốn nhóm công việc:

- *Chuẩn bị dữ liệu:* thu thập, gán nhãn, loại bỏ mẫu trùng lặp, sắp xếp tệp theo quy ước của framework, chia tập huấn luyện, kiểm định và kiểm thử, tiền xử lý và tăng cường dữ liệu.
- *Cấu hình huấn luyện:* mỗi framework có cách mô tả riêng về mô hình, hàm mất mát và siêu tham số, nên người dùng phải viết mã hoặc tệp cấu hình trước khi có thể huấn luyện lần đầu.
- *Đánh giá và so sánh:* tự viết mã tính độ đo, theo dõi các lần chạy và nhớ đánh giá trên dữ liệu mô hình chưa từng gặp.
- *Triển khai mô hình:* viết một dịch vụ cung cấp endpoint dự đoán (model serving) hoặc chuyển mô hình sang một định dạng phổ dụng như ONNX @onnx, rồi cài đặt lại đúng các bước tiền xử lý ở môi trường đích và ánh xạ chỉ số đầu ra về tên lớp.

Mỗi nhóm công việc trên đều đòi hỏi viết mã, nên với người không chuyên, chúng là những rào cản khiến học máy nằm ngoài tầm với dù dữ liệu và nhu cầu đã có sẵn. Hướng tiếp cận *không cần mã (No-Code)* gỡ bỏ các rào cản này bằng cách để nền tảng đảm nhận các quyết định kỹ thuật: người dùng chỉ nêu mục đích, cung cấp dữ liệu và thao tác trên giao diện. Khi một quyết định đã được ẩn khỏi người dùng, nền tảng cũng phải bảo đảm nó được thực hiện đúng, vì người không chuyên không có cách nào nhận ra một mô hình bị đánh giá sai cách hay bị dùng khác với lúc huấn luyện.

Một giới hạn khác của cách tiếp cận này là người dùng chỉ làm được những gì công cụ đã có sẵn. Khi xuất hiện một framework, một loại tác vụ hay một định dạng triển khai mới, người dùng một công cụ không cần mã không thể tự thêm, vì thêm đồng nghĩa với viết mã; nếu mỗi khả năng có giao diện viết riêng, họ phải chờ nhà phát triển viết lại giao diện. Vì vậy, một nền tảng không cần mã cần được thiết kế để khả năng mới được thêm vào như một phần mở rộng, và giao diện tự cập nhật theo phần mở rộng đó.

Các công cụ hiện có thường chỉ giải quyết một phần của chuỗi công việc, đòi hỏi người dùng tự thiết kế quy trình, hoặc vận hành trên dịch vụ đám mây trả phí và buộc dữ liệu phải rời khỏi hệ thống của người dùng (@sec:related). Đối với sinh viên, giảng viên và các nhóm nhỏ, trở ngại nằm ở chỗ chưa có một môi trường vừa tự lưu trữ, vừa không đòi hỏi viết mã, vừa bao quát gán nhãn, nhiều loại dữ liệu và cả bước đưa mô hình vào ứng dụng. Đề tài nhắm vào khoảng trống này; khoảng trống đó hẹp hơn mệnh đề "chưa có công cụ nào", vì đã tồn tại những công cụ không cần mã có thể chạy cục bộ (@sec:gap).

== Lịch sử giải quyết vấn đề

Bài toán giảm công sức xây dựng mô hình học máy được nghiên cứu theo nhiều hướng. Học máy tự động (AutoML) xem việc chọn thuật toán và siêu tham số là một bài toán tối ưu hóa (Auto-WEKA @autoweka, Auto-sklearn @autosklearn), mở rộng sang tìm kiếm kiến trúc mạng @nas @autokeras và tổ hợp mô hình cho dữ liệu dạng bảng @h2oautoml @autogluon. Các công cụ ít mã như Ludwig @molino2019ludwig thay mã bằng tệp cấu hình khai báo, còn các công cụ lập trình trực quan như Orange @demsar2013orange và KNIME @berthold2008knime cho phép xây dựng quy trình bằng cách nối các khối trên màn hình. Song song, lĩnh vực học máy tương tác nghiên cứu cách để chính người dùng xây dựng mô hình qua giao diện @amershi2014power, và các công cụ không cần mã dành cho người mới như Teachable Machine @carney2020teachable xuất hiện cùng các nền tảng chuyên biệt cho thị giác máy tính như Roboflow @roboflow.

Các hướng tiếp cận trên để lại một khoảng trống. Thư viện AutoML và công cụ ít mã vẫn đòi hỏi viết mã hoặc cấu hình; công cụ lập trình trực quan bỏ được mã nhưng người dùng vẫn phải tự thiết kế quy trình; dịch vụ đám mây thuận tiện nhưng không cho phép tự lưu trữ; công cụ trực quan cho người mới bị giới hạn về loại dữ liệu và về khả năng triển khai. Một số công cụ mã nguồn mở gần đây, tiêu biểu là AutoTrain Advanced @thakur2024autotrain, đã cung cấp giao diện không cần mã có thể chạy cục bộ, nhưng dừng lại ở mô hình đã huấn luyện. Vì vậy, khoảng trống còn lại nằm ở độ bao phủ của quy trình không cần mã, từ dữ liệu chưa gán nhãn đến một mô hình đã nằm trong ứng dụng, ở việc các quyết định ẩn được thực hiện đúng, và ở việc giao diện không cần mã tự cập nhật theo những khả năng được thêm vào. Phần so sánh chi tiết được trình bày ở @sec:related và @sec:gap.

Do giới hạn về khả năng tiếp cận các kho lưu trữ luận văn nội bộ, và do chưa ghi nhận công bố công khai nào trong nước có cùng mục tiêu xây dựng một nền tảng không cần mã tự lưu trữ cho nhiều loại dữ liệu, đề tài đối chiếu với các giải pháp và công bố quốc tế tiêu biểu.

== Mục tiêu đề tài <sec:rq>

*Mục tiêu tổng quát:* Phân tích, thiết kế, xây dựng và kiểm thử *#meta.product*, một nền tảng web tự lưu trữ hỗ trợ huấn luyện và triển khai mô hình học máy theo hướng tiếp cận không cần mã, trong đó mọi bước của quy trình (chuẩn bị dữ liệu, huấn luyện, đánh giá, phục vụ và xuất mô hình) đều được thực hiện qua giao diện mà người dùng không phải viết mã hay tệp cấu hình.

*Mục tiêu cụ thể:*

+ *Quy trình khép kín không cần mã:* tạo dự án theo tác vụ, tải lên và gán nhãn dữ liệu, tạo bản chụp dữ liệu (snapshot: một phiên bản cố định, không sửa được của bộ dữ liệu), huấn luyện, theo dõi chỉ số và đánh giá trên một giao diện duy nhất. Mọi lựa chọn có giá trị mặc định và được kiểm tra trước khi công việc được đưa vào hàng đợi; công việc kéo dài chạy nền, cập nhật tiến độ theo thời gian thực và giữ đúng trạng thái khi bị ngắt.
+ *Nhiều loại dữ liệu:* hỗ trợ hình ảnh, văn bản, âm thanh, video và dữ liệu dạng bảng trên cùng một giao diện.
+ *Triển khai không cần mã:* phục vụ mô hình trên chính nền tảng (trang thử mô hình, API dự đoán dùng khóa API), chia sẻ mô hình dưới dạng ứng dụng qua một đường dẫn công khai, và xuất ra ngoài (ONNX, bộ mã nguồn máy khách cho Python, TypeScript, C\#, Java, ứng dụng PWA và Flutter) kèm cơ chế tự kiểm chứng, để người dùng đưa mô hình vào ứng dụng mà không viết mã phục vụ hay mã tiền xử lý.
+ *Các quyết định ẩn được thực hiện đúng:* cố định và tái tạo được dữ liệu huấn luyện, đánh giá mô hình trên dữ liệu độc lập (hoặc ghi rõ khi dùng lại dữ liệu huấn luyện), và khi triển khai dùng đúng thứ tự lớp cùng các quy tắc biến đổi đầu vào của mô hình.
+ *Giao diện tự cập nhật theo plugin, dễ mở rộng:* bổ sung tác vụ, framework huấn luyện, định dạng xuất, thao tác tiền xử lý hoặc tăng cường dữ liệu bằng một plugin, mà không phải sửa lược đồ cơ sở dữ liệu, giao diện hay các plugin khác, và plugin mới tự xuất hiện trên giao diện không cần mã (riêng một thao tác tiền xử lý mới còn phải được cài đặt trong các máy khách sinh sẵn để gói xuất áp dụng lại được); tích hợp an toàn mô hình riêng từ Hugging Face Hub hoặc từ trọng số tải lên và huấn luyện trên một máy có GPU ở nơi khác.

*Tiêu chí "không cần mã":* Trong luận văn này, không cần mã nghĩa là người dùng đi từ dữ liệu đến mô hình được phục vụ hoặc được xuất ra mà *không viết mã, không viết hay đọc tệp cấu hình và không phải tự thiết kế quy trình* (@sec:bg-nocode). Tiêu chí này được phân tách thành ba điều kiện để kiểm thử: (C1) mọi bước của quy trình thực hiện được trên giao diện; (C2) mỗi lựa chọn đều có giá trị mặc định hợp lệ để người dùng có thể bỏ qua; (C3) lựa chọn không hợp lệ bị từ chối trước khi công việc được đưa vào hàng đợi. Ba điều kiện được kiểm thử bằng các trường hợp KD-01 đến KD-03, và KD-04 đưa ba bài toán thật qua toàn bộ quy trình, so với chương trình viết tay cả về chất lượng lẫn lượng mã (@sec:test-nocode).

*Tiêu chí "mở rộng được":* mục tiêu cụ thể thứ năm được kiểm thử bằng điều kiện (C4): một plugin mới của bất kỳ nhóm nào được nền tảng nhận ra mà không sửa tệp nào khác của nền tảng, và xuất hiện trong các bộ chọn, biểu mẫu mà giao diện không cần mã tạo ra. Điều kiện này được kiểm thử bằng MR-01 đến MR-03 (@sec:test-extension).

== Đối tượng và phạm vi nghiên cứu <sec:scope>

*Đối tượng nghiên cứu:*

- Quy trình học máy từ khâu chuẩn bị dữ liệu đến khi mô hình được đưa vào sử dụng, nhìn từ phía người dùng không chuyên: những bước nào đòi hỏi viết mã hay quyết định kỹ thuật, và nền tảng có thể đảm nhận chúng ra sao.
- Các cơ chế giao diện và kiểm tra giúp người không chuyên đi hết quy trình mà không viết mã, cùng những quyết định kỹ thuật mà nền tảng phải thực hiện đúng thay cho người dùng.
- Các framework huấn luyện được tích hợp: PyTorch @pytorch (ảnh, âm thanh, văn bản, dạng bảng, gán nhãn theo từ), scikit-learn @pedregosa2011sklearn (dạng bảng và văn bản), Ultralytics YOLO (phân loại ảnh và phát hiện đối tượng), các mô hình video của torchvision và LoRA @hu2022lora trên mô hình ngôn ngữ (sinh văn bản).
- Các phương thức triển khai mô hình: phục vụ qua web, ứng dụng được chia sẻ qua đường dẫn công khai, ONNX, thư mục mô hình Hugging Face (cho mô hình ngôn ngữ), mã nguồn suy luận đa ngôn ngữ, ứng dụng PWA và ứng dụng Flutter.

*Phạm vi nghiên cứu:*

- Bảng đăng ký tác vụ khai báo 17 tác vụ ở ba mức: 5 tác vụ ổn định (_stable_: phân loại ảnh, văn bản, âm thanh, phân loại và hồi quy dữ liệu dạng bảng), 9 tác vụ thử nghiệm (_experimental_: phát hiện đối tượng, phân loại video, phân loại token, bốn tác vụ sinh văn bản, phân cụm và phát hiện bất thường trên dữ liệu dạng bảng) và 3 tác vụ ở mức kế hoạch (_planned_). Cả 14 tác vụ không ở mức kế hoạch đều có backend huấn luyện.
- Năm backend huấn luyện: PyTorch, scikit-learn, YOLO, video và mô hình ngôn ngữ (LoRA).
- Phục vụ mô hình trên nền tảng, chia sẻ mô hình dưới dạng ứng dụng qua đường dẫn công khai, và tám định dạng xuất: ONNX, thư mục mô hình Hugging Face, bộ mã nguồn (devkit) cho Python, TypeScript, C\# và Java, ứng dụng PWA và Flutter.
- Tải bản chụp về thành bộ dữ liệu (CSV/JSON Lines, YOLO, COCO, bố cục Hugging Face datasets, bản chụp gốc).
- Quản trị hệ thống: tài khoản, khóa API, bật hoặc tắt plugin, hàng đợi công việc và máy huấn luyện từ xa.
- Triển khai chính thức trên một máy chủ bằng Docker Compose, kèm sao lưu và khôi phục.

*Ngoài phạm vi:*

- Nghiên cứu thuật toán AutoML mới (tìm kiếm kiến trúc mạng, meta-learning); đề tài tích hợp các framework sẵn có.
- Chất lượng *tối ưu* của mô hình trên dữ liệu thực, vì chất lượng này phụ thuộc vào dữ liệu và framework.
- Các mô hình yêu cầu mã Python riêng của tác giả mô hình, vì việc nạp chúng đồng nghĩa với chạy mã không tin cậy trên máy chủ.
- Ba tác vụ ở mức kế hoạch (phân đoạn ảnh, phân đoạn âm thanh, nhúng văn bản) và việc khảo sát người dùng.

== Nội dung nghiên cứu <sec:process>

=== Quy trình thực hiện

Đề tài được thực hiện theo quy trình phát triển phần mềm lặp, mỗi vòng lặp hoàn thiện một lát cắt chức năng từ giao diện đến cơ sở dữ liệu, và các tài liệu được viết theo mẫu của Khoa Công nghệ phần mềm: đặc tả yêu cầu, thiết kế, kế hoạch kiểm thử và các trường hợp kiểm thử @hiep2015kientruc @danh-dbclpm. Các bước chính gồm:

+ *Khảo sát:* tìm hiểu quy trình học máy, những rào cản đối với người không chuyên, các hướng tiếp cận không cần mã và các công cụ hiện có để xác định yêu cầu (@ch:background).
+ *Đặc tả yêu cầu:* xác định tác nhân, use case, yêu cầu chức năng và phi chức năng (@ch:requirements).
+ *Thiết kế và cài đặt:* xác định các nguyên lý thiết kế, thiết kế giao diện không cần mã, kiến trúc, dữ liệu và từng chức năng; cài đặt dịch vụ phía máy chủ, giao diện và các plugin (@ch:design).
+ *Kiểm thử và đánh giá:* kiểm thử tự động, kiểm thử chức năng trên giao diện, đánh giá mức độ không cần mã, đánh giá khả năng mở rộng, kiểm thử tính đúng đắn của mô hình triển khai và kiểm thử phi chức năng (@ch:evaluation).

Toàn bộ đề tài do một sinh viên (#meta.student-name) thực hiện. Lý do chọn các phương án kiến trúc được trình bày ở @sec:p4 và @sec:approach.

=== Công nghệ sử dụng

- *Phía máy chủ:* Python 3.12, FastAPI và Pydantic @fastapi, SQLAlchemy, PostgreSQL 18 @postgresql (dữ liệu, hàng đợi công việc và nhật ký sự kiện), kho đối tượng tương thích S3.
- *Huấn luyện và xuất mô hình:* PyTorch @pytorch, scikit-learn @pedregosa2011sklearn, Ultralytics YOLO @ultralytics, Transformers @transformers và PEFT (LoRA @hu2022lora), ONNX và ONNX Runtime @onnx.
- *Giao diện:* React, Vite, TypeScript, Mantine, TanStack Router/Query; mã gọi API sinh tự động bằng Orval @orval.
- *Môi trường phát triển:* .NET Aspire @aspire điều phối các dịch vụ; uv @uv và Bun quản lý gói; pytest, ruff và Biome để kiểm thử và kiểm tra tĩnh.

== Những đóng góp chính của đề tài

*Về sản phẩm:*

+ *Một nền tảng không cần mã, tự lưu trữ* bao phủ chuỗi từ dữ liệu thô đến mô hình được dùng trong ứng dụng, gồm 17 tác vụ khai báo trên 5 loại dữ liệu, 5 backend huấn luyện, 8 định dạng xuất mô hình, 5 định dạng xuất bộ dữ liệu, 11 thao tác tiền xử lý, 25 thao tác tăng cường dữ liệu, 5 chiến lược tìm kiếm siêu tham số và 9 chỉ số đánh giá đại diện. Một quy trình đầy đủ hoàn tất bằng 22 thao tác bắt buộc trên giao diện, với một quyết định kỹ thuật duy nhất là chọn tác vụ (KD-01). Trên ba bài toán thật với dữ liệu công khai (Bank Marketing, UIT-VSFC, Beans), mô hình huấn luyện với thiết lập mặc định có độ chính xác chênh không quá 1,6 điểm phần trăm so với chương trình viết tay, và gói xuất cho cùng nhãn với nền tảng trên mọi mẫu kiểm thử (KD-04).
+ *Triển khai không cần mã theo hai cách:* trên nền tảng, một mô hình đã huấn luyện được thử ngay trên trang của lần chạy và được gọi qua API dự đoán bằng khóa API; ngoài nền tảng, gói xuất mang theo mô hình, mô tả tiền xử lý, mã nguồn máy khách và một mẫu chuẩn để tự kiểm tra. Ở cả hai cách, tiền xử lý đã chọn khi tạo bản chụp được áp dụng lại cho dữ liệu thô.
+ *Mô hình riêng và huấn luyện từ xa:* nhập mô hình từ Hugging Face Hub hoặc tệp tải lên với các kiểm tra an toàn (chỉ nhận safetensors, không chạy mã của tác giả mô hình); máy huấn luyện từ xa chủ động nhận việc qua HTTP nên không cần mở cổng kết nối đến và không nhận thông tin bí mật từ máy chủ.

*Về kỹ thuật:*

+ *Giao diện sinh từ mô tả của plugin:* bộ chọn tác vụ, biểu mẫu huấn luyện, biểu mẫu tiền xử lý và tăng cường, danh sách định dạng xuất đều được tạo từ mô tả mà plugin công bố, với giá trị mặc định cho mọi lựa chọn và kiểm tra trước khi đưa vào hàng đợi. Mọi cặp tác vụ và backend đều huấn luyện được mà người dùng không nhập siêu tham số nào, trong khi nền tảng đưa ra trung bình 16,3 quyết định thay họ (KD-02); làm cùng việc của một lần chạy bằng tay cần từ 79 đến 115 dòng mã (KD-04).
+ *Kiến trúc plugin mà giao diện tự cập nhật theo:* chín nhóm plugin tự đăng ký (tác vụ, backend huấn luyện, định dạng xuất mô hình, định dạng xuất bộ dữ liệu, tiền xử lý, tăng cường dữ liệu, nguồn mô hình riêng, chỉ số đánh giá đại diện, chiến lược tìm kiếm siêu tham số); cùng một khai báo của plugin vừa dùng để tạo giao diện, vừa được máy chủ dùng để kiểm tra yêu cầu. Một plugin mới của mỗi nhóm dài 4 đến 24 dòng và được nền tảng nhận ra mà không sửa tệp nào của nền tảng, 8/9 nhóm không cần sửa giao diện (MR-01, MR-02); các backend hiện có được thêm vào mà không cần migration nào (MR-03).
+ *Các quyết định ẩn được bảo đảm:* bản chụp bất biến có tăng cường tái lập được; thống kê tiền xử lý chỉ học từ tập huấn luyện; danh sách lớp và cách biến đổi đầu vào đọc từ chính mô hình đã huấn luyện. Các trường hợp kiểm thử ở @sec:test-model cho thấy hai bản chụp cùng cấu hình giống nhau từng byte (720/720 phép thử), và trên mô hình dạng bảng huấn luyện thật, tên lớp trong gói xuất cho độ chính xác bằng chính backend (97,2-97,5%), và dữ liệu thô gửi tới mô hình được tiền xử lý lại như lúc tạo bản chụp nên cho cùng dự đoán với đầu vào đã tiền xử lý.

== Bố cục luận văn

Luận văn gồm phần giới thiệu, phần nội dung với bốn chương, phần kết luận, tài liệu tham khảo và phụ lục.

- *Phần giới thiệu* trình bày vấn đề, lịch sử giải quyết vấn đề, mục tiêu, đối tượng và phạm vi, nội dung nghiên cứu và các đóng góp.
- *@ch:requirements* mô tả bài toán và đặc tả yêu cầu: tác nhân, sơ đồ use case, đặc tả từng use case cùng các yêu cầu chức năng chi tiết, và các yêu cầu phi chức năng.
- *@ch:background* trình bày cơ sở lý thuyết: quy trình học máy và rào cản đối với người không chuyên, các hướng tiếp cận không cần mã, AutoML, các framework, triển khai mô hình, những quyết định nền tảng phải thực hiện thay người dùng, và so sánh các giải pháp liên quan.
- *@ch:design* trình bày thiết kế và cài đặt: các nguyên lý thiết kế, thiết kế giao diện không cần mã, kiến trúc plugin mà giao diện tự cập nhật theo, kiến trúc hệ thống, thiết kế triển khai mô hình, thiết kế dữ liệu, thiết kế theo chức năng và cài đặt.
- *@ch:evaluation* trình bày kế hoạch kiểm thử, kết quả kiểm thử tự động, các trường hợp kiểm thử chức năng, đánh giá mức độ không cần mã, đánh giá khả năng mở rộng, kiểm thử tính đúng đắn của mô hình triển khai, kiểm thử phi chức năng và đánh giá kết quả.
- *Phần kết luận* tổng kết kết quả đạt được, hạn chế và hướng phát triển.
- *Phụ lục:* A (cài đặt và sử dụng), B (từ điển dữ liệu), C (các endpoint API), D (danh mục các lỗi ngầm và mức xử lý).
