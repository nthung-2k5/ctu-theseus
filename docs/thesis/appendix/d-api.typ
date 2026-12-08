#import "../template/lib.typ": *

= Danh sách các endpoint API <app:api>

Các bảng dưới liệt kê 105 thao tác của hợp đồng OpenAPI (`schema/openapi.json`). Công cụ `tools/gen_api_table.py` *sinh tự động* các bảng từ lược đồ OpenAPI, vì vậy nội dung bảng phản ánh phiên bản lược đồ dùng để sinh tài liệu. Tiền tố chung là `/api`; phần trong dấu ngoặc nhọn là tham số. Khi dịch vụ chạy, có thể tra cứu kiểu dữ liệu và mã lỗi của các thao tác khai báo trong OpenAPI tại `/api/docs`.

Các endpoint cố ý *không* nằm trong lược đồ nên không có trong bảng:

- `GET /api/runs/{run_id}/events`: luồng SSE của một lần huấn luyện (hỗ trợ `Last-Event-ID`, hoặc tham số `lastEventId` cho một `EventSource` mới, vốn không gửi được tiêu đề đó).
- `GET /api/exports/{export_id}/download` và `GET /api/dataset-exports/{export_id}/download`: chuyển hướng 302 tới URL có chữ ký tạm thời của gói xuất mô hình hoặc bộ dữ liệu.
- `POST /api/v1/predict/{run_id}/sync`: bí danh của `POST /api/v1/predict/{run_id}`, để các chương trình khách đang dùng đường dẫn này vẫn gọi được API.
- `GET /health` và `GET /ready`: kiểm tra tiến trình còn sống và dịch vụ đã sẵn sàng làm việc (ngoài tiền tố `/api`).

Nhóm `worker` là giao thức của máy huấn luyện từ xa (xác thực bằng token `thwk_...`), không dành cho trình duyệt.

#include "generated-api.typ"
