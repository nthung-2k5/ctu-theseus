# OmniTrain: Nền tảng AutoML hỗ trợ huấn luyện, đánh giá và xuất mô hình học sâu mà không cần viết cấu hình thủ công

**Tóm tắt**

Học sâu hiện được ứng dụng trên dữ liệu hình ảnh, văn bản, âm thanh và dữ liệu dạng bảng ở nhiều lĩnh vực, nhưng việc xây dựng một mô hình hoạt động được vẫn khó đối với người không chuyên. Người dùng phải viết cấu hình riêng cho từng framework, chuẩn bị và chia dữ liệu sao cho tái lập được, theo dõi thử nghiệm và chuyển mô hình sang dạng có thể triển khai. Các công cụ hiện có thường chỉ giải quyết một phần quy trình hoặc phụ thuộc vào dịch vụ đám mây trả phí, khiến sinh viên, nhà nghiên cứu và nhóm nhỏ thiếu môi trường tự lưu trữ cho toàn bộ quy trình.

Đề tài nhằm thiết kế và xây dựng OmniTrain, một nền tảng AutoML trên nền web giúp người dùng đi từ dữ liệu thô đến mô hình có thể triển khai mà không cần viết cấu hình thủ công. Nền tảng hỗ trợ dữ liệu hình ảnh, văn bản, âm thanh và dạng bảng, bảo đảm mọi thử nghiệm tái lập được, và dễ mở rộng thêm tác vụ, framework huấn luyện và định dạng xuất mới.

OmniTrain dùng Ludwig, một framework học sâu theo hướng khai báo, làm bộ máy huấn luyện. Ứng dụng web React giao tiếp với một dịch vụ FastAPI duy nhất, dùng PostgreSQL và kho đối tượng tương thích S3, toàn bộ được điều phối bằng .NET Aspire. Bảng đăng ký tác vụ là nguồn tham chiếu duy nhất cho giao diện, lược đồ dữ liệu và cấu hình Ludwig; các backend huấn luyện, định dạng xuất, tiền xử lý và tăng cường dữ liệu đều là plugin. Dữ liệu được chốt thành các bản chụp (snapshot) bất biến, tác vụ chạy lâu đi qua hàng đợi công việc lưu trong cơ sở dữ liệu, và chỉ số huấn luyện được truyền tới trình duyệt theo thời gian thực. Người dùng cũng có thể huấn luyện trên mô hình riêng từ Hugging Face Hub hoặc tải trọng số lên, sau khi qua bước kiểm tra an toàn.

Kết quả là một nền tảng hoạt động được, bao phủ toàn bộ quy trình: tải lên và gán nhãn dữ liệu, tạo snapshot kèm tiền xử lý và tăng cường dữ liệu, huấn luyện và quét siêu tham số với chỉ số thời gian thực, suy luận và quản trị hệ thống. Mô hình có thể được xuất dưới dạng ONNX hoặc PyTorch, bộ mã nguồn devkit cho Python, TypeScript, C# và Java, hoặc ứng dụng Progressive Web App và Flutter chạy suy luận ngay trên thiết bị người dùng. Mỗi bản xuất kèm một mẫu chuẩn (golden sample) để đối chiếu kết quả với dự đoán của nền tảng.

Tóm lại, việc kết hợp framework huấn luyện khai báo với kiến trúc plugin dựa trên bảng đăng ký có thể giảm đáng kể công sức đi từ dữ liệu đến mô hình được triển khai, đồng thời giữ thử nghiệm tái lập được và hệ thống dễ mở rộng. Phiên bản hiện tại chạy một tiến trình trên một GPU; hướng phát triển tiếp theo gồm huấn luyện phân tán, tiền xử lý khi suy luận, thêm backend huấn luyện và đánh giá với người dùng thực tế.

**Từ khóa:** AutoML, học sâu, Ludwig, xuất mô hình, tái lập, nền tảng web
