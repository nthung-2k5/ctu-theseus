#import "../template/lib.typ": *

= Từ điển dữ liệu <app:dictionary>

Từ điển của 27 bảng dưới đây được *sinh tự động từ các mô hình SQLAlchemy* bằng `tools/gen_dictionary.py`: kiểu, khóa, ràng buộc và chỉ mục lấy trực tiếp từ mã, chỉ phần mô tả là viết tay (và công cụ dừng lại nếu một bảng hay cột chưa có mô tả). Nhờ đó, các thông tin cấu trúc trong từ điển phản ánh mô hình SQLAlchemy tại thời điểm sinh tài liệu. Ký hiệu: PK là khóa chính, FK là khóa ngoại kèm hành vi khi xóa. Các quyết định thiết kế dữ liệu được giải thích ở @sec:data-design.

#include "generated-dictionary.typ"
