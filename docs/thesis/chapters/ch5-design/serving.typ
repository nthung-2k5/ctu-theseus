#import "../../template/lib.typ": *
#import "../../meta.typ": meta

== Luồng phục vụ và triển khai mô hình <sec:serving-design>

Khi huấn luyện thành công, người dùng có thể thử mô hình ngay trên nền tảng hoặc xuất mô hình để triển khai bên ngoài. Cả hai thao tác đều thực hiện được từ trang của lần chạy mà không cần viết mã. Xem @fig:seq-infer và @fig:seq-export.

*Phục vụ trên nền tảng.* Thẻ "Try" của lần chạy nhận một đầu vào theo tác vụ (một tệp ảnh, âm thanh hoặc video; một đoạn văn bản; một dòng dữ liệu dạng bảng) hoặc một tệp CSV để dự đoán hàng loạt, và hiển thị kết quả kèm độ tin cậy (hộp bao được vẽ lên ảnh với phát hiện đối tượng). Chương trình bên ngoài gọi cùng dịch vụ qua `POST /api/v1/predict/{run_id}` (và `/batch`), xác thực bằng một khóa API gửi trong tiêu đề `Authorization: Bearer`; thẻ "Export" hiển thị sẵn đoạn mã gọi API cho tác vụ. Hai đường gọi này dùng chung một dịch vụ suy luận, nên dự đoán trên trang và qua API luôn giống nhau. Các tham số vận hành của dịch vụ được tóm tắt ở @tab:serving-limits.

#tbl(
  [Các tham số vận hành của dịch vụ suy luận],
  (4.6cm, 1fr),
  ([Tham số], [Giá trị và lý do]),
  (
    [Bộ nhớ đệm mô hình], [LRU, 2 mô hình; tối đa 2 lượt nạp đồng thời. Nạp mô hình (đọc từ kho đối tượng, dựng mạng) tốn kém, nên mô hình được giữ lại giữa các yêu cầu; có thể được nạp sẵn trước khi người dùng gửi yêu cầu đầu tiên.],
    [Số lượt suy luận đồng thời], [2. Một yêu cầu không có chỗ trong 1 giây được trả về 503 kèm `Retry-After: 5` thay vì giữ kết nối, vì một luồng đang chạy không thể bị ngắt.],
    [Giới hạn đầu vào], [25 MB mỗi tệp (video 100 MB); 10.000 dòng mỗi tệp hàng loạt; quá hạn sau 600 giây.],
    [Khóa API], [Chỉ dùng được cho `/api/v1/predict/**` và cho các lần chạy thuộc chủ sở hữu khóa; 60 yêu cầu mỗi phút cho mỗi khóa; khóa chỉ được lưu dưới dạng mã băm.],
  ),
) <tab:serving-limits>

*Xuất mô hình độc lập ngoài nền tảng:* Người dùng có thể lựa chọn một trong tám định dạng đóng gói: tệp mô hình ONNX thuần, bộ mã nguồn máy khách (devkit) cho Python, TypeScript, C\# hoặc Java, ứng dụng web tiến bộ (PWA), ứng dụng Flutter, và thư mục mô hình Hugging Face (dành riêng cho mô hình ngôn ngữ). Quá trình xuất được thực thi bất đồng bộ trên kênh xử lý riêng (tối đa hai tác vụ đồng thời), bao gồm chuyển đổi mô hình sang định dạng đích (nếu chưa có sẵn) và đóng gói lưu trữ trên kho đối tượng. Gói được ghi dần xuống đĩa rồi tải lên kho theo từng phần, nên bộ nhớ của dịch vụ không tăng theo kích thước mô hình. Mỗi gói xuất bao gồm tệp mô hình, đặc tả `preprocessing.json` ghi nhận chính xác các bước tiền xử lý đầu vào mà mô hình yêu cầu (phương thức thay đổi kích thước ảnh, công thức phổ âm thanh, bộ tách từ) kèm danh sách nhãn trích xuất trực tiếp từ mô hình (nguyên lý N3), cùng một mẫu chuẩn thực tế trích từ tập kiểm thử (ở dạng thô, trước tiền xử lý của bản chụp) và kết quả dự đoán tham chiếu của nền tảng. Thông qua kịch bản (script) tự kiểm chứng đính kèm, phía triển khai có thể thực thi trực tiếp mô hình trên mẫu chuẩn và đối chiếu kết quả, loại bỏ nhu cầu phải mặc định tin tưởng vào tính đúng đắn của phần mã tiền xử lý được cài đặt lại.

*Áp dụng lại tiền xử lý của bản chụp:* Mô hình học từ dữ liệu đã qua các thao tác tiền xử lý mà người dùng chọn khi tạo bản chụp (chuẩn hóa, co giãn, đổi kích thước), nên cả hai đường triển khai phải thực hiện lại đúng các thao tác đó trên dữ liệu thô; trường hợp kiểm thử MH-03 cho thấy nếu bỏ qua, độ chính xác trên dữ liệu dạng bảng có thể giảm rất mạnh mà không có thông báo lỗi. Khi dựng bản chụp, hệ thống ghi vào cột `dataset_versions.preprocessing_replay` một công thức có phiên bản (`dataset_ops_v1`) gồm các thao tác của *tập huấn luyện* theo đúng thứ tự, kèm tham số và giá trị đã học (trung bình và độ lệch chuẩn, hoặc giá trị nhỏ nhất và lớn nhất). Chỉ lấy thao tác của tập huấn luyện vì chúng quyết định những gì mô hình đã học; một thao tác chỉ chạy trên tập kiểm định hay kiểm thử chỉ thay đổi dữ liệu dùng để chấm điểm. Công thức do bước dựng ghi, không nhận từ phía máy khách; bản chụp không lưu công thức sẽ được fit lại trên đúng các mẫu gốc của tập huấn luyện khi cần đến lần đầu. Dịch vụ suy luận áp dụng công thức lên từng đầu vào bằng cùng đoạn mã mà bước dựng bản chụp dùng, kể cả bước mã hóa lại tệp. Gói xuất mang công thức trong khóa `datasetPreprocessing` của `preprocessing.json`; máy khách sinh sẵn thực hiện nó trước công thức của mô hình và từ chối công thức hay thao tác không biết. Tăng cường dữ liệu chỉ tạo thêm mẫu huấn luyện nên không cần áp dụng lại.

*Giới hạn của cả hai đường:* Chỉ máy khách Python lặp lại bước nén lại ảnh JPEG sau tiền xử lý, nên với đầu vào JPEG, các máy khách khác có thể nhận điểm ảnh khác nhẹ; thao tác video chỉ có ở Python. Với mô hình phân cụm và phát hiện bất thường, đồ thị ONNX trả về mức gần của dòng với từng cụm (xác suất hoặc khoảng cách lấy số đối) hay điểm bất thường, được khai báo thành loại đầu ra riêng trong `preprocessing.json` để máy khách phân loại không áp dụng softmax lên chúng. Ngoài ra, endpoint dự đoán gắn với mã của lần chạy: chưa có một "endpoint triển khai" cố định để thay mô hình mà không cần thay đổi đường dẫn cấu hình ở phía ứng dụng gọi API.
