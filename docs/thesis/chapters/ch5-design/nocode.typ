#import "../../template/lib.typ": *
#import "../../meta.typ": meta

== Thiết kế giao diện không cần mã <sec:nocode-design>

Mục này mô tả cách nguyên lý N1 (@sec:p1) được hiện thực trên giao diện: người dùng đi theo một hành trình cố định, ở mỗi bước chỉ quyết định những điều thuộc về dữ liệu và mục đích của mình, còn mọi quyết định kỹ thuật được nền tảng đưa ra thay và được kiểm tra trước khi tốn tài nguyên.

=== Hành trình của người dùng

Người dùng bắt đầu bằng việc tạo một dự án và chọn *tác vụ*, tức điều mình muốn mô hình làm (phân loại ảnh, phát hiện đối tượng, phân loại văn bản, hồi quy trên dữ liệu dạng bảng, ...), chứ không chọn framework hay kiến trúc mạng. Bộ chọn tác vụ được tạo từ bảng đăng ký tác vụ mà máy chủ công bố (nguyên lý N4), nên mỗi tác vụ được liệt kê cùng loại dữ liệu và mức ổn định của nó. Từ tác vụ, nền tảng suy ra dạng dữ liệu cần tải lên, kiểu nhãn, công cụ gán nhãn, các mô hình huấn luyện được và độ đo dùng để xếp hạng các lần chạy.

Sau đó, trang của dự án trình bày quy trình thành bốn bước cố định: *dữ liệu → bản chụp → huấn luyện → dùng mô hình*. Mỗi bước hiển thị trạng thái hiện tại (số mẫu, số bản chụp, lần chạy tốt nhất), bước kế tiếp được làm nổi bật, và một bước chưa thể bắt đầu thì ghi rõ bước nào phải hoàn thành trước. Nhờ đó, người dùng chưa biết quy trình học máy vẫn biết việc tiếp theo cần làm.

=== Quyết định của người dùng và quyết định của nền tảng

@tab:nocode-mechanisms liệt kê, cho từng bước, những gì người dùng phải quyết định, những gì nền tảng quyết định thay, và rào cản mà người dùng sẽ gặp nếu làm cùng việc đó trực tiếp bằng framework. Cột cuối nêu các trường hợp kiểm thử kiểm chứng phần nền tảng làm thay; mã dạng FR-xx chỉ nhóm trường hợp kiểm thử chức năng của use case tương ứng (@sec:test-functional).

#tbl(
  [Phân chia quyết định giữa người dùng và nền tảng ở từng bước],
  (2.0cm, 3.4cm, 1fr, 1fr, 2.0cm),
  ([Bước], [Người dùng quyết định], [Nền tảng quyết định thay], [Nếu dùng framework trực tiếp], [Kiểm thử]),
  (
    [Dữ liệu],
    [Tác vụ; tệp hoặc bảng cần tải lên; nhãn của từng mẫu],
    [Nhận tệp, thư mục, tệp nén, CSV hoặc bộ dữ liệu định dạng YOLO; loại mẫu trùng theo nội dung; chia tập tự động (phân tầng theo lớp với tác vụ phân loại); báo cáo chất lượng dữ liệu chỉ ra lớp quá ít mẫu],
    [Sắp xếp tệp theo quy ước của framework, tự loại trùng, tự viết mã chia tập],
    [FR-04, FR-05, FR-07],
    [Bản chụp],
    [Có hay không dùng tiền xử lý, tăng cường; chọn thao tác từ danh sách],
    [Tham số của thao tác được hiển thị thành biểu mẫu; thống kê chỉ học trên tập huấn luyện; hạt giống cho từng bản sao; bản chụp không sửa được],
    [Tự viết mã biến đổi, tự cố định hạt giống, tự lưu phiên bản dữ liệu],
    [FR-08, MH-01, MH-03],
    [Huấn luyện],
    [Tên lần chạy; tùy chọn: mô hình khác, số epoch, kích thước lô],
    [Mô hình mặc định và backend tương ứng; mọi siêu tham số còn lại; cấu hình huấn luyện được biên dịch từ bản chụp; kiểm tra trước khi đưa vào hàng đợi],
    [Viết mã hoặc tệp cấu hình, biết tên kiến trúc mạng và ý nghĩa của từng siêu tham số],
    [KD-02, KD-03, FR-09],
    [Đánh giá],
    [Không có],
    [Chọn độ đo đại diện theo tác vụ; tính trên tập kiểm thử (hoặc kiểm định); đánh dấu "(train)" và không dùng để xếp hạng khi chỉ có tập huấn luyện],
    [Tự viết mã tính độ đo và tự nhớ phải đánh giá trên dữ liệu mô hình chưa từng gặp],
    [FR-11],
    [Dùng mô hình],
    [Thử trên trang, gọi API hay xuất ra; định dạng xuất],
    [Áp dụng lại tiền xử lý của bản chụp; biến đổi đầu vào và tên lớp lấy từ mô hình; đoạn mã gọi API soạn sẵn; mã nguồn máy khách và mẫu chuẩn trong gói xuất],
    [Tự viết dịch vụ phục vụ, cài đặt lại tiền xử lý và ánh xạ tên lớp ở nơi đích],
    [MH-02, MH-03, FR-12, FR-13],
  ),
) <tab:nocode-mechanisms>

Như vậy, quyết định bắt buộc duy nhất mang tính kỹ thuật mà người dùng phải đưa ra là chọn tác vụ, và quyết định đó được diễn đạt bằng mục đích ("phân loại ảnh") thay vì bằng thuật ngữ của framework. Số thiết lập mà nền tảng điền thay ở bước huấn luyện, và số dòng mã cần viết nếu làm cùng việc bằng tay, được đo ở @sec:test-nocode.

=== Biểu mẫu sinh từ mô tả của plugin <sec:nocode-forms>

Các biểu mẫu cấu hình không được viết sẵn trong giao diện mà được tạo từ mô tả do plugin công bố. Mỗi backend khai báo siêu tham số của mình bằng một mô hình dữ liệu Pydantic, gồm kiểu, giá trị mặc định, giới hạn, mô tả và nhóm hiển thị. Máy chủ chuyển mô hình đó thành danh sách các mô tả tham số (`ParamSpec`: tên, nhãn, mô tả, kiểu `int`, `float`, `bool` hoặc `choice`, giá trị mặc định, giới hạn, bước nhảy, danh sách lựa chọn và nhóm) và trả về qua `GET /api/projects/{id}/training-backends`, cùng danh sách mô hình có sẵn của từng backend. Giao diện hiển thị mỗi kiểu bằng một điều khiển tương ứng (ô số có giới hạn, công tắc, danh sách chọn), xếp theo nhóm, và đặt sẵn giá trị mặc định.

Cùng một cơ chế được dùng cho các thao tác tiền xử lý và tăng cường dữ liệu (biểu mẫu tạo bản chụp), cho danh sách định dạng xuất và cho trang quản trị plugin. Hệ quả là một backend, một thao tác hay một định dạng mới xuất hiện trên giao diện ngay khi plugin được cài, không cần sửa mã giao diện (nguyên lý N4; cơ chế ở @sec:plugin-arch, đo ở @sec:test-extension).

Biểu mẫu tạo lần chạy (@fig:screen-training-new) chia thành hai cột: bên trái là *cái gì được huấn luyện* (tên lần chạy, mô hình nền, bản chụp), bên phải là *huấn luyện như thế nào*. Không có bước chọn backend: danh sách mô hình gộp mô hình của mọi backend, mô hình mặc định của tác vụ được chọn sẵn, và mô hình được chọn quyết định backend cùng các thiết lập hiển thị ở cột phải. Bản chụp mới nhất cũng được chọn sẵn. Cột phải luôn hiện các thiết lập thường dùng (số epoch, kích thước lô, hạt giống và các thiết lập cơ bản của loại đầu vào); mọi siêu tham số khác nằm sau nút "Show advanced settings (n)", trong đó n là số thiết lập đang được ẩn. Hai phần dùng chung một trạng thái nên việc thu gọn không làm mất giá trị đã nhập.

Việc kiểm tra diễn ra ở hai lớp. Trên giao diện, một giá trị ngoài giới hạn được báo ngay tại ô nhập, và nút khởi chạy bị vô hiệu hóa cho đến khi không còn điều kiện nào thiếu ("Fix the highlighted settings", "Build a snapshot first", "Give the run a name", "Define at least 2 classes"). Trên máy chủ, yêu cầu được kiểm tra lại bằng chính mô hình dữ liệu của backend rồi được biên dịch thử thành cấu hình huấn luyện; chỉ khi cả hai bước thành công thì lần chạy mới được đưa vào hàng đợi. Cấu hình đã biên dịch được lưu cùng lần chạy và hiển thị ở chế độ chỉ đọc.

=== Đọc kết quả và dùng mô hình

Sau khi huấn luyện, người dùng không phải chọn độ đo. Mỗi tác vụ có một *chỉ số đại diện* do một plugin chỉ số quy định (độ chính xác cho phân loại, mAP50 cho phát hiện đối tượng, R² cho hồi quy, F1 theo thực thể cho gán nhãn theo từ, ROUGE-L cho sinh văn bản, ...), kèm hướng tốt hơn (cao hay thấp). Danh sách lần chạy, dấu "lần chạy tốt nhất" và trang so sánh đều đọc chỉ số này, nên giao diện không phải biết tác vụ nào dùng độ đo nào. Một điểm chỉ tính được trên dữ liệu huấn luyện được đánh dấu "(train)" và không bao giờ được chọn là tốt nhất.

Để dùng mô hình, người dùng có bốn lựa chọn trên trang của lần chạy, đều không cần viết mã: thử trực tiếp với một đầu vào (@fig:screen-playground), gọi API dự đoán bằng khóa API với đoạn mã mẫu soạn sẵn, xuất mô hình theo một trong tám định dạng, hoặc chia sẻ mô hình dưới dạng ứng dụng qua một đường dẫn công khai (@fig:screen-export). Thiết kế của các cách triển khai này được trình bày ở @sec:serving-design.

=== Giới hạn của thiết kế

Giao diện loại bỏ các quyết định kỹ thuật khi *cấu hình* mô hình, nhưng chưa loại bỏ nhu cầu hiểu biết khi *diễn giải* kết quả. Báo cáo đánh giá vẫn trình bày ma trận nhầm lẫn và các độ đo bằng thuật ngữ học máy, chưa có lời giải thích bằng ngôn ngữ thông thường, và giao diện chỉ có tiếng Anh. Ngoài ra, nền tảng không gợi ý khi nào nên thu thập thêm dữ liệu hay thử mô hình khác. Mức độ mà người không chuyên đọc hiểu và hành động được theo các báo cáo này chưa được đánh giá với người dùng thật (@sec:limits).
