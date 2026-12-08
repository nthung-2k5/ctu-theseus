# CHƯƠNG 1. GIỚI THIỆU

## 1.1. Đặt vấn đề

Trong thập niên vừa qua, học sâu (deep learning) đã trở thành nền tảng của nhiều ứng dụng thực tế: nhận dạng ảnh trong y tế và nông nghiệp, phân loại văn bản và phân tích cảm xúc trong chăm sóc khách hàng, nhận dạng giọng nói, dự báo trên dữ liệu dạng bảng trong tài chính và quản trị. Nhu cầu ứng dụng ngày càng rộng, nhưng số người có thể tự xây dựng một mô hình học sâu hoàn chỉnh vẫn còn hạn chế. Nguyên nhân không chỉ nằm ở việc chọn kiến trúc mạng, mà ở cả một chuỗi công việc kéo dài từ dữ liệu đến sản phẩm:

- **Chuẩn bị dữ liệu:** thu thập, gán nhãn, loại bỏ trùng lặp, chia tập huấn luyện/kiểm định/kiểm thử, tiền xử lý và tăng cường dữ liệu. Chỉ cần một sai sót nhỏ, chẳng hạn chuẩn hóa dữ liệu bằng thống kê tính trên cả tập kiểm thử, cũng đủ làm rò rỉ thông tin và khiến kết quả đánh giá trở nên không đáng tin.
- **Cấu hình huấn luyện:** mỗi framework có cách mô tả mô hình, bộ mã hóa, hàm mất mát và siêu tham số riêng. Người mới phải đọc nhiều tài liệu và viết mã hoặc tệp cấu hình thủ công trước khi huấn luyện được lần đầu.
- **Quản lý thử nghiệm:** theo dõi chỉ số theo thời gian, so sánh các lần chạy, lưu lại dữ liệu và cấu hình đã dùng để có thể tái lập kết quả.
- **Đưa mô hình vào sử dụng:** chuyển mô hình sang định dạng phổ dụng (như ONNX), tái hiện đúng bước tiền xử lý và hậu xử lý ở môi trường đích, và ánh xạ đúng chỉ số đầu ra về tên lớp. Lỗi ở khâu cuối này đặc biệt nguy hiểm: mô hình vẫn chạy, vẫn trả về dự đoán với độ tin cậy cao, nhưng gán nhãn sai một cách âm thầm.

Các công cụ hiện có thường chỉ giải quyết một phần của chuỗi này, hoặc chạy trên dịch vụ đám mây trả phí khiến dữ liệu phải rời khỏi hệ thống của người dùng. Với sinh viên, nhà nghiên cứu và các nhóm nhỏ, vốn có ngân sách và nhân lực hạn chế, thiếu một môi trường tự lưu trữ, dễ cài đặt và bao quát toàn bộ quy trình từ dữ liệu thô đến mô hình triển khai được. Đề tài này được thực hiện nhằm giải quyết khoảng trống đó.

## 1.2. Lịch sử giải quyết vấn đề

Bài toán giảm công sức xây dựng mô hình học máy được nghiên cứu dưới tên gọi **học máy tự động (AutoML)** và đã phát triển qua nhiều giai đoạn.

**Tự động chọn mô hình và siêu tham số.** Các công trình đầu tiên coi việc chọn thuật toán và siêu tham số là một bài toán tối ưu hóa. Auto-WEKA (Thornton và cs., 2013) đề xuất bài toán CASH (chọn thuật toán kết hợp tối ưu siêu tham số) trên dữ liệu dạng bảng; Auto-sklearn (Feurer và cs., 2015) bổ sung meta-learning và kết hợp nhiều mô hình. Các thư viện về sau như H2O AutoML và AutoGluon-Tabular (Erickson và cs., 2020) tập trung vào việc xếp chồng và kết hợp mô hình để đạt độ chính xác cao với rất ít thao tác.

**Tìm kiếm kiến trúc mạng thần kinh.** Với học sâu, hướng tiếp cận tìm kiếm kiến trúc mạng (Neural Architecture Search – NAS), khởi đầu từ công trình của Zoph và Le (2017), tự động thiết kế mạng nhưng đòi hỏi tài nguyên tính toán rất lớn. AutoKeras (Jin và cs., 2019) đưa ý tưởng này vào một thư viện dễ dùng hơn trên nền Keras.

**Dịch vụ AutoML đám mây.** Từ khoảng năm 2018, các nhà cung cấp đám mây giới thiệu dịch vụ AutoML (Google Cloud AutoML, sau đó là Vertex AI; Amazon SageMaker Autopilot; Azure Automated ML) cho phép tải dữ liệu lên và nhận về mô hình mà không cần viết mã. Các dịch vụ này giảm đáng kể rào cản kỹ thuật, nhưng thường tính phí theo mức sử dụng, đòi hỏi đưa dữ liệu lên hạ tầng của nhà cung cấp, và việc đưa mô hình ra khỏi hệ sinh thái của họ không phải lúc nào cũng thuận tiện.

**Công cụ trực quan cho người mới.** Teachable Machine (Google, 2017) cho phép huấn luyện nhanh bộ phân loại ảnh, âm thanh và tư thế ngay trong trình duyệt, rất phù hợp cho giáo dục nhưng giới hạn về loại tác vụ và khả năng kiểm soát. Hugging Face AutoTrain hướng tới việc tinh chỉnh các mô hình trên Hugging Face Hub với thao tác tối thiểu.

**Khai báo thay cho lập trình.** Ludwig (Molino và cs., 2019, Uber) theo hướng khác: người dùng khai báo kiểu của các đặc trưng đầu vào và đầu ra trong một tệp cấu hình, framework tự dựng mô hình, huấn luyện và đánh giá. Cách tiếp cận này giữ được khả năng kiểm soát, hỗ trợ nhiều loại dữ liệu và rất phù hợp để làm bộ máy huấn luyện, song bản thân Ludwig là thư viện dòng lệnh: người dùng vẫn phải tự chuẩn bị dữ liệu, viết cấu hình, quản lý thử nghiệm và xuất mô hình.

**Các công cụ bổ trợ.** Quy trình còn có những công cụ chuyên biệt cho từng khâu: Label Studio và CVAT cho gán nhãn, MLflow và Weights & Biases cho theo dõi thử nghiệm, ONNX (2017) làm định dạng trao đổi mô hình. Người dùng phải tự ghép các công cụ rời rạc này lại với nhau.

**Nhận xét.** Từ các hướng trên, có thể thấy: (1) các thư viện AutoML mã nguồn mở tập trung vào bước huấn luyện và thường yêu cầu viết mã; (2) các dịch vụ đám mây thuận tiện nhưng phụ thuộc nhà cung cấp và chi phí; (3) hiếm có giải pháp tự lưu trữ nào gói gọn toàn bộ chuỗi gán nhãn, đóng băng dữ liệu, huấn luyện, suy luận và xuất mô hình dưới dạng mã nguồn hoặc ứng dụng chạy được trên thiết bị người dùng, đồng thời đảm bảo tính tái lập. Đây là khoảng trống mà đề tài hướng tới.

## 1.3. Mục tiêu đề tài

**Mục tiêu tổng quát.** Thiết kế và xây dựng **OmniTrain**, một nền tảng AutoML trên nền web, tự lưu trữ, cho phép người dùng đi từ dữ liệu thô đến mô hình học sâu có thể triển khai mà không cần viết cấu hình thủ công.

**Mục tiêu cụ thể.**

1. Cung cấp quy trình khép kín trên một giao diện web: tạo dự án theo tác vụ, tải lên và gán nhãn dữ liệu, tạo bản chụp dữ liệu, huấn luyện, theo dõi chỉ số, suy luận và xuất mô hình.
2. Hỗ trợ bốn loại dữ liệu: hình ảnh, văn bản, âm thanh và dạng bảng.
3. Bảo đảm tính tái lập và đúng đắn của thử nghiệm: dữ liệu huấn luyện được chốt thành bản chụp bất biến, việc tiền xử lý không làm rò rỉ thông tin từ tập kiểm định và kiểm thử, và nhãn của mô hình xuất ra luôn khớp với mô hình đã huấn luyện.
4. Cho phép xuất mô hình ở nhiều dạng phù hợp từng nhu cầu: tệp mô hình thô, bộ mã nguồn tích hợp (devkit) cho nhiều ngôn ngữ, và ứng dụng chạy sẵn, kèm cách tự kiểm tra kết quả.
5. Thiết kế kiến trúc dễ mở rộng, để thêm tác vụ, framework huấn luyện, định dạng xuất, thao tác tiền xử lý hay tăng cường dữ liệu mới mà không phải sửa nhiều nơi.
6. Cho phép người dùng sử dụng mô hình riêng (nhập từ Hugging Face Hub hoặc tải trọng số lên) một cách an toàn.

## 1.4. Đối tượng nghiên cứu

- **Quy trình học máy từ đầu đến cuối** (end-to-end machine learning workflow) và các khâu cấu thành: quản lý dữ liệu, gán nhãn, tạo bản chụp, huấn luyện, đánh giá, suy luận và xuất mô hình.
- **Framework học sâu khai báo Ludwig** và cách biên dịch mô tả tác vụ của người dùng thành cấu hình huấn luyện.
- **Các định dạng và cách thức triển khai mô hình**: ONNX, PyTorch export, mã nguồn suy luận đa ngôn ngữ, ứng dụng web tiến bộ (PWA) và ứng dụng Flutter.
- **Kiến trúc phần mềm của một nền tảng web có tác vụ nền kéo dài**: hàng đợi công việc, truyền dữ liệu thời gian thực, xác thực và phân quyền.

## 1.5. Phạm vi nghiên cứu

**Trong phạm vi:**

- Bốn nhóm dữ liệu (modality): hình ảnh, văn bản, âm thanh, dạng bảng. Bảng đăng ký tác vụ mô tả 19 tác vụ thuộc bốn nhóm này, trong đó 13 tác vụ huấn luyện được bằng backend Ludwig (phân loại, hồi quy và các tác vụ văn bản/ảnh/âm thanh sinh chuỗi). Trọng tâm của đề tài là các tác vụ phân loại và hồi quy, là những tác vụ có đầy đủ đánh giá, tiền xử lý và tăng cường dữ liệu tương ứng; 6 tác vụ còn lại (phát hiện đối tượng, phân đoạn, phân cụm, phát hiện bất thường, nhúng văn bản) mới chỉ được khai báo.
- Một backend huấn luyện hoàn chỉnh là Ludwig. Kiến trúc cho phép thêm backend khác nhưng đề tài không hiện thực thêm.
- Xuất mô hình sang ONNX và PyTorch, bộ devkit cho Python, TypeScript, C# và Java, ứng dụng PWA và Flutter.
- Quản trị cơ bản: tài khoản người dùng, khóa API, bật/tắt plugin và theo dõi hàng đợi công việc.

**Ngoài phạm vi:**

- Huấn luyện phân tán nhiều máy hoặc nhiều tiến trình; hệ thống chạy trong một tiến trình duy nhất và tận dụng một GPU.
- Nghiên cứu thuật toán AutoML mới (tìm kiếm kiến trúc mạng, meta-learning); đề tài tích hợp và hoàn thiện quy trình dựa trên framework sẵn có.
- Các mô hình cần mã Python riêng của tác giả mô hình, vì việc nạp chúng đồng nghĩa với chạy mã không tin cậy trên máy chủ.
- Việc tái hiện tiền xử lý và tăng cường dữ liệu của bản chụp tại thời điểm suy luận hoặc xuất mô hình: mô hình đã huấn luyện chỉ nhận đúng dạng dữ liệu mà bản chụp đã chốt.

## 1.6. Phương pháp nghiên cứu

Đề tài kết hợp nghiên cứu lý thuyết và phát triển phần mềm theo hướng thực nghiệm:

1. **Nghiên cứu tài liệu:** khảo sát các hướng AutoML, các công cụ hiện có, tài liệu của Ludwig, ONNX và các framework phía client để xác định yêu cầu và khoảng trống.
2. **Phân tích yêu cầu và thiết kế:** xác định các tác nhân (người dùng, quản trị viên, ứng dụng bên thứ ba qua khóa API), các luồng nghiệp vụ, mô hình dữ liệu, bố cục lưu trữ đối tượng và hợp đồng giao tiếp giữa giao diện và dịch vụ backend.
3. **Phát triển lặp theo từng lát cắt chức năng:** mỗi vòng lặp hoàn thiện một phần của quy trình (dữ liệu, bản chụp, huấn luyện, xuất mô hình, quản trị), kiểm thử rồi mới chuyển sang phần kế tiếp. Khi phát hiện hạn chế về kiến trúc, tiến hành tái cấu trúc (xem mục 1.8).
4. **Kiểm thử tự động:** kiểm thử đơn vị và tích hợp bằng pytest cho dịch vụ backend; kiểm tra kiểu và biên dịch cho giao diện; kiểm tra rằng hợp đồng API sinh ra từ mã nguồn khớp với bản được đưa vào kho mã.
5. **Đánh giá:** chạy thử toàn bộ quy trình trên các bộ dữ liệu mẫu thuộc từng loại dữ liệu và đối chiếu kết quả của bản xuất mô hình với dự đoán của chính nền tảng.

## 1.7. Nội dung nghiên cứu

1. Khảo sát lý thuyết về AutoML, học sâu khai báo và các cách triển khai mô hình.
2. Phân tích yêu cầu chức năng và phi chức năng của nền tảng.
3. Thiết kế kiến trúc tổng thể: dịch vụ web, cơ sở dữ liệu, kho lưu trữ đối tượng, hàng đợi công việc và cơ chế cập nhật thời gian thực.
4. Thiết kế **bảng đăng ký tác vụ** (task registry) làm nguồn tham chiếu duy nhất cho loại dữ liệu, loại nhãn, cột của bản chụp và cấu hình huấn luyện.
5. Thiết kế và hiện thực **bản chụp dữ liệu bất biến**, cùng cơ chế tiền xử lý và tăng cường dữ liệu theo kiểu plugin, bảo đảm không rò rỉ thông tin giữa các tập.
6. Hiện thực **backend huấn luyện** Ludwig: biên dịch cấu hình, huấn luyện, ghi nhận chỉ số, đánh giá, quét siêu tham số, huấn luyện trên mô hình riêng.
7. Thiết kế và hiện thực **các định dạng xuất mô hình** (mô hình, devkit, ứng dụng) với bước tự kiểm tra bằng mẫu chuẩn.
8. Xây dựng giao diện web cho từng loại dữ liệu và khu vực quản trị.
9. Kiểm thử, đánh giá và rút ra hạn chế, hướng phát triển.

## 1.8. Quy trình thực hiện

Đề tài được thực hiện từ giữa tháng 5/2026 theo mô hình phát triển lặp, với các giai đoạn chính sau:

| Giai đoạn | Công việc chính |
|---|---|
| 1. Khảo sát và chuẩn bị | Tìm hiểu AutoML, Ludwig, các định dạng xuất mô hình; chọn công nghệ; dựng khung dự án và giao diện nền. |
| 2. Dữ liệu | Tài khoản và dự án; tải dữ liệu lên kho lưu trữ có loại bỏ trùng lặp theo mã băm; gán nhãn theo từng loại dữ liệu. |
| 3. Bản chụp và huấn luyện | Tạo bản chụp bất biến; biên dịch tác vụ thành cấu hình Ludwig; chạy huấn luyện, hủy, theo dõi chỉ số thời gian thực; đánh giá và suy luận. |
| 4. Xuất mô hình | Chuyển đổi sang ONNX/PyTorch; sinh devkit và ứng dụng; mẫu chuẩn và cách tự kiểm tra. |
| 5. Tiền xử lý, tăng cường dữ liệu và quản trị | Plugin tiền xử lý và tăng cường dữ liệu; quét siêu tham số; bật/tắt plugin; quản lý người dùng; mô hình riêng. |
| 6. Hợp nhất kiến trúc | Gộp cổng giao tiếp Bun/Elysia và tiến trình huấn luyện Python (nối với nhau bằng NATS JetStream) thành một dịch vụ FastAPI duy nhất, vì khả năng mở rộng ngang của thiết kế cũ chưa bao giờ được dùng đến. |
| 7. Kiểm thử, hoàn thiện, viết luận văn | Bổ sung kiểm thử, sửa lỗi, cải thiện giao diện và viết tài liệu. |

Mã nguồn được quản lý bằng Git với hơn 190 lần ghi nhận thay đổi (commit); các kiểm tra tự động (kiểm tra kiểu, biên dịch giao diện, kiểm thử pytest, lint) được chạy sau mỗi thay đổi đáng kể.

## 1.9. Công nghệ phát triển ứng dụng

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Giao diện | React 19, Vite, TypeScript, TanStack Router và Query, Mantine, Tailwind CSS v4 | Ứng dụng web một trang; quản lý dữ liệu từ máy chủ và định tuyến. |
| Máy khách API | Orval (sinh mã từ OpenAPI), axios | Sinh máy khách có kiểu từ hợp đồng API, tránh lệch giữa giao diện và máy chủ. |
| Dịch vụ backend | Python 3.12, FastAPI, Uvicorn, Pydantic | API HTTP, kiểm tra dữ liệu vào/ra, sinh đặc tả OpenAPI. |
| Cơ sở dữ liệu | PostgreSQL 18, SQLAlchemy (bất đồng bộ), asyncpg, Alembic | Lưu dự án, dữ liệu, lần chạy, chỉ số, sự kiện; hàng đợi công việc; di trú lược đồ. |
| Lưu trữ đối tượng | RustFS (tương thích S3), boto3, s3fs, Parquet (pyarrow) | Lưu tệp dữ liệu, bản chụp, kết quả huấn luyện và gói xuất mô hình. |
| Học sâu | Ludwig, PyTorch, torchvision, torchaudio, Hugging Face Transformers | Huấn luyện, đánh giá, suy luận. |
| Xuất mô hình | ONNX, ONNX Runtime, PyTorch export | Chuyển đổi và kiểm tra mô hình xuất. |
| Ứng dụng đích | PWA, Flutter, Python, TypeScript, C#, Java | Mục tiêu của các gói xuất mô hình. |
| Xác thực | JWT, token làm mới dạng bất định, argon2id, khóa API | Đăng nhập, phân quyền, truy cập từ bên thứ ba. |
| Điều phối và triển khai | .NET Aspire (viết bằng TypeScript), YARP, Docker | Dựng toàn bộ hệ thống, một nguồn gốc (origin) duy nhất cho giao diện và API. |
| Chất lượng mã | pytest, Biome, Ruff, GitHub Actions | Kiểm thử, kiểm tra kiểu, định dạng và tích hợp liên tục. |
| Quan sát | OpenTelemetry | Thu thập vết và số đo của dịch vụ. |

## 1.10. Những đóng góp chính của đề tài

1. **Một nền tảng tích hợp, tự lưu trữ** bao phủ toàn bộ chuỗi từ dữ liệu thô đến sản phẩm có thể triển khai trên một giao diện duy nhất, thay cho việc ghép nhiều công cụ rời rạc.
2. **Kiến trúc dẫn dắt bởi bảng đăng ký tác vụ và plugin:** thêm một tác vụ chỉ cần thêm một mục đăng ký; thêm backend huấn luyện, định dạng xuất, thao tác tiền xử lý hoặc tăng cường dữ liệu là thêm một lớp, không cần đổi lược đồ cơ sở dữ liệu hay giao diện.
3. **Tính tái lập và chống rò rỉ dữ liệu:** bản chụp bất biến; tiền xử lý theo từng tập với các phép cần "học" tham số (như chuẩn hóa) luôn chỉ học trên tập huấn luyện; tăng cường dữ liệu chỉ áp dụng cho tập huấn luyện và sinh ngẫu nhiên có hạt giống xác định, nên dựng lại bản chụp cho cùng kết quả.
4. **Xuất mô hình đúng nhãn và có thể kiểm chứng:** danh sách lớp luôn được lấy từ chính mô hình đã huấn luyện chứ không từ cơ sở dữ liệu; mỗi gói xuất kèm mẫu chuẩn và cách tự kiểm tra, để người dùng xác nhận bản cài đặt lại tiền xử lý khớp với dự đoán của nền tảng.
5. **Đa dạng hình thức triển khai:** từ tệp mô hình thô, mã nguồn tích hợp cho bốn ngôn ngữ, đến ứng dụng PWA và Flutter chạy suy luận hoàn toàn trên thiết bị của người dùng cuối.
6. **Mô hình riêng an toàn:** cho phép dùng mô hình từ Hugging Face Hub hoặc tải trọng số lên, nhưng từ chối trọng số dạng pickle, mã tùy ý, liên kết tượng trưng và đường dẫn thoát khỏi thư mục, kiểm tra mã băm khi dựng lại tệp; mô hình đã được lần chạy sử dụng chỉ bị lưu trữ chứ không bị xóa.
7. **Thiết kế vận hành gọn nhẹ:** một tiến trình duy nhất, dùng chính các bảng nghiệp vụ làm hàng đợi công việc với chuyển trạng thái có bảo vệ, có khả năng phục hồi sau khi khởi động lại; chỉ số huấn luyện truyền theo thời gian thực qua server-sent events và có thể phát lại khi kết nối lại.

## 1.11. Bố cục luận văn

Luận văn gồm sáu chương:

- **Chương 1. Giới thiệu:** trình bày vấn đề, lịch sử giải quyết, mục tiêu, đối tượng, phạm vi, phương pháp, nội dung nghiên cứu, quy trình thực hiện, công nghệ sử dụng, đóng góp chính và bố cục luận văn.
- **Chương 2. Cơ sở lý thuyết và công nghệ:** học sâu và AutoML; học sâu khai báo và Ludwig; các định dạng xuất mô hình (ONNX, PyTorch export); các kiến thức về xây dựng dịch vụ web, hàng đợi công việc, xác thực và truyền dữ liệu thời gian thực.
- **Chương 3. Phân tích và thiết kế hệ thống:** yêu cầu chức năng và phi chức năng, kiến trúc tổng thể, mô hình dữ liệu, bố cục lưu trữ đối tượng, thiết kế bảng đăng ký tác vụ, bản chụp, hàng đợi công việc và các định dạng xuất.
- **Chương 4. Hiện thực hệ thống:** chi tiết hiện thực từng thành phần của dịch vụ backend, giao diện web, các plugin và quy trình xuất mô hình, kèm giao diện minh họa.
- **Chương 5. Kiểm thử và đánh giá:** chiến lược kiểm thử, kết quả kiểm thử tự động, chạy thử toàn bộ quy trình trên các bộ dữ liệu mẫu, đối chiếu kết quả của bản xuất mô hình với dự đoán của nền tảng, nhận xét và hạn chế.
- **Chương 6. Kết luận và hướng phát triển:** tổng kết kết quả đạt được và đề xuất hướng phát triển tiếp theo (huấn luyện phân tán, tiền xử lý khi suy luận, thêm backend huấn luyện, đánh giá với người dùng thực tế).
