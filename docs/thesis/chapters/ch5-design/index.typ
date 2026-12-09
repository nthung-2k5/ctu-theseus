#import "../../template/lib.typ": *
#import "../../meta.typ": meta
#import "../../assets/figures/ch1.typ": fig-deployment

= Thiết kế và cài đặt giải pháp <ch:design>

Chương này trình bày thiết kế và cài đặt của #meta.product theo thứ tự từ phía người dùng đi vào bên trong hệ thống: các nguyên lý và quyết định thiết kế (@ch:principles); thiết kế giao diện không cần mã, tức cách người dùng thực hiện trọn quy trình mà không viết mã (@sec:nocode-design); tổng quan hệ thống; kiến trúc plugin, cơ chế giúp giao diện đó luôn khớp với những gì nền tảng hỗ trợ (@sec:plugin-arch); kiến trúc hệ thống (@sec:architecture); thiết kế hai cách triển khai mô hình (@sec:serving-design); thiết kế dữ liệu (@sec:data-design); thiết kế theo chức năng (@sec:fn-summary) và cài đặt (@ch:implementation). Từ điển dữ liệu đầy đủ nằm ở @app:dictionary.

#include "../ch3-principles.typ"
#include "nocode.typ"

== Tổng quan hệ thống

*Phạm vi:* Thiết kế bao phủ toàn bộ sản phẩm đã được đặc tả: ứng dụng web, dịch vụ backend, tiến trình máy huấn luyện từ xa, cơ sở dữ liệu, kho đối tượng và các gói xuất. Các thành phần của bên thứ ba (PyTorch, scikit-learn, Ultralytics, torchvision, PostgreSQL, RustFS) được sử dụng nguyên trạng và chỉ mô tả ở mức giao diện tích hợp.

*Ba tầng, một tiến trình backend:*

- *Tầng trình bày:* ứng dụng một trang bằng React, chỉ giao tiếp với backend qua HTTP, bằng mã gọi API sinh tự động từ đặc tả OpenAPI. Các biểu mẫu cấu hình được tạo từ mô tả plugin mà backend trả về (@sec:nocode-forms).
- *Tầng nghiệp vụ:* một dịch vụ FastAPI chứa các router, các dịch vụ miền, bộ điều phối công việc nền, bộ ghi sự kiện và các plugin. Huấn luyện, xuất và suy luận chạy trong tiến trình này trên các nhóm luồng riêng; riêng huấn luyện còn có thể chạy trên máy huấn luyện từ xa.
- *Tầng dữ liệu:* PostgreSQL cho dữ liệu có cấu trúc (kiêm hàng đợi công việc và nhật ký sự kiện) và một kho đối tượng tương thích S3 cho các tệp lớn.

*Cấu trúc triển khai:* Khi phát triển, toàn bộ các thành phần được khởi chạy bằng .NET Aspire; reverse proxy YARP đặt giao diện và API dưới cùng một nguồn gốc (origin), nhờ đó không cần cấu hình CORS và cookie phiên đăng nhập được dùng chung (@fig:deploy). Máy huấn luyện từ xa chỉ giao tiếp với API và đọc, ghi trực tiếp vào kho đối tượng; trình duyệt tải tệp lên và xuống kho đối tượng qua URL có chữ ký tạm thời. Bản triển khai sản xuất thay Aspire và YARP bằng Docker Compose và máy chủ web Caddy (@ch:implementation).

#fig-deployment() <fig:deploy>

*Các tác vụ và backend huấn luyện:* Mỗi tác vụ ở @tab:tasks được huấn luyện bởi một hoặc nhiều backend, mỗi backend bọc một framework học máy (@tab:task-backends). Khi tác vụ có nhiều backend, backend mặc định là backend được dùng khi người dùng không chọn mô hình của backend khác; giao diện không có bộ chọn backend riêng, vì mô hình người dùng chọn đã quyết định backend.

#tbl(
  [Backend huấn luyện của từng tác vụ],
  (1fr, 3.6cm, 1fr),
  ([Tác vụ], [Backend], [Framework]),
  (
    [Phân loại ảnh], [`pytorch` (mặc định), `yolo`], [PyTorch, torchvision, Transformers; Ultralytics YOLO],
    [Phát hiện đối tượng], [`yolo`], [Ultralytics YOLO],
    [Phân loại văn bản], [`pytorch` (mặc định), `sklearn`], [PyTorch, Transformers; scikit-learn],
    [Phân loại token], [`pytorch`], [PyTorch, Transformers],
    [Sinh văn bản, tóm tắt, chuỗi sang chuỗi, hỏi đáp], [`llm`], [PyTorch, Transformers, PEFT (LoRA)],
    [Phân loại âm thanh], [`pytorch`], [PyTorch],
    [Phân loại video], [`video`], [PyTorch, torchvision, OpenCV],
    [Phân loại, hồi quy dạng bảng], [`sklearn` (mặc định), `pytorch`], [scikit-learn; PyTorch],
    [Phân cụm, phát hiện bất thường], [`sklearn`], [scikit-learn],
  ),
) <tab:task-backends>

*Từ nguyên lý đến cấu trúc:* @tab:principle-to-design cho biết vị trí hiện thực của từng nguyên lý trong thiết kế.

#tbl(
  [Thành phần hiện thực từng nguyên lý thiết kế],
  (1cm, 1fr, 1fr),
  ([], [Cấu trúc hiện thực], [Mục]),
  (
    [N1],
    [Bộ chọn tác vụ tạo từ bảng đăng ký tác vụ; biểu mẫu tạo từ mô tả siêu tham số của backend; mô hình và giá trị mặc định được chọn sẵn; thiết lập nâng cao ẩn sau một nút; kiểm tra và biên dịch thử trước khi đưa vào hàng đợi; chỉ số đại diện theo tác vụ, điểm tính trên dữ liệu huấn luyện không được dùng để xếp hạng; tiền xử lý của bản chụp được áp dụng lại tự động và được thông báo ở trang thử, trang xuất],
    [@sec:nocode-design; @sec:serving-design],
    [N2],
    [Bản nháp và bản chụp trong cùng bảng; khóa ngoại cấm xóa từ thành viên bản chụp tới mẫu; mẫu dẫn xuất là dòng thật trỏ về mẫu gốc; hạt giống băm từ (cấu hình tăng cường, mẫu gốc, thứ tự)],
    [@sec:data-design; @sec:fn-snapshot],
    [N3],
    [Trường nhãn của mô hình đã nạp trong hợp đồng backend; tệp tên lớp trong kết quả huấn luyện; công thức tiền xử lý lưu cùng bản chụp; mẫu chuẩn trong gói xuất],
    [@sec:arch-decomp; @sec:serving-design; @sec:fn-export],
    [N4],
    [Tác vụ và tám họ plugin khác tự đăng ký; bộ chọn và biểu mẫu tạo từ mô tả của plugin, máy chủ kiểm tra lại bằng cùng mô tả; thiết lập bật/tắt là bộ lọc; định danh plugin được lưu dưới dạng chuỗi; phân tầng import được kiểm thử; bảng đăng ký tác vụ và hợp đồng API sinh từ mã],
    [@sec:plugin-arch; @sec:data-design; @ch:implementation],
  ),
) <tab:principle-to-design>

Ngoài bốn nguyên lý, phần hạ tầng công việc nền (hàng đợi, sự kiện, phục hồi) được thiết kế để thao tác "bấm huấn luyện rồi theo dõi" của người dùng luôn cho trạng thái đúng; cơ sở của phần này nằm ở @sec:arch-rationale.

#include "plugins.typ"
#include "architecture.typ"
#include "serving.typ"
#include "data.typ"
#include "functions.typ"
#include "functions-data.typ"
#include "functions-ml.typ"
#include "../ch6-implementation.typ"
