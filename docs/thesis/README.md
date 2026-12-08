# Luận văn: OmniTrain (Typst project)

Luận văn tốt nghiệp *"Xây dựng nền tảng web hỗ trợ huấn luyện và triển khai mô hình học máy theo hướng tiếp cận
No-Code"*, Trường CNTT & TT, Đại học Cần Thơ. Văn bản luận văn chỉ nằm trên máy này (`.gitignore`), nhưng `experiments/` và `tools/` (trừ hai
công cụ trang bìa) được đưa vào kho mã để người ngoài chạy lại được các thực nghiệm.

## Dựng PDF

```bash
cd docs/thesis
typst compile main.typ thesis.pdf      # hoặc: typst watch main.typ thesis.pdf
```

Cần Typst >= 0.15 và phông *Times New Roman*; gói `fletcher` và `cetz` được Typst tự tải lần đầu (cần mạng một lần).
Bản hiện tại dài 227 trang (có 15 ảnh màn hình thật; ngày 02/12/2026 các ca kiểm thử chức năng, kịch bản đầu-cuối và kiểm thử tải đã được chạy thật). Đối chiếu lần cuối với mã ở commit `4637f57` ngày 01/12/2026: pytest đầy đủ (2215 đạt,
33 bỏ qua), 13 thực nghiệm chạy lại trên cây mã sạch, lượt biên dịch và chạy máy khách sinh sẵn (`-m clients`, 14 đạt;
tự kiểm tra PWA 2 đạt), số liệu kiểm tra tĩnh và quy mô mã đo lại. Kết quả đầu cuối tự động (Playwright, bản Docker
Compose, sao lưu và khôi phục) ở @sec:test-e2e được ghi tay từ lượt chạy cùng ngày trên cùng mã sản phẩm.

## Bố cục

Luận văn theo bố cục của Trường CNTT&TT, theo hướng ứng dụng (như các luận văn tham khảo của Khoa): phần giới thiệu,
phần nội dung bốn chương, phần kết luận. Tên tệp giữ số cũ vì các script ghi vào `chapters/ch7-evaluation/results-data.typ`.

| Phần | Nội dung | Tệp |
| --- | --- | --- |
| Phần giới thiệu | đặt vấn đề, lịch sử giải quyết, mục tiêu, đối tượng và phạm vi, nội dung nghiên cứu (quy trình, công nghệ), đóng góp, bố cục | `chapters/ch1-introduction.typ` |
| Chương 1 | Đặc tả yêu cầu: mô tả bài toán, quy trình nghiệp vụ, sơ đồ ca sử dụng, đặc tả ca sử dụng FR-01..FR-15 kèm yêu cầu chi tiết `REQ-...`, yêu cầu phi chức năng | `chapters/ch4-requirements/` |
| Chương 2 | Cơ sở lý thuyết: học máy và quy trình, các lỗi L1-L3, công nghệ, khảo sát sản phẩm liên quan, khoảng trống | `chapters/ch2-background.typ` |
| Chương 3 | Thiết kế và cài đặt: nguyên lý N1-N5 và quyết định thiết kế, kiến trúc, sơ đồ lớp, phục vụ mô hình, dữ liệu, thiết kế theo chức năng (12 nhóm), cài đặt | `chapters/ch5-design/` (gồm `ch3-principles.typ` và `ch6-implementation.typ`) |
| Chương 4 | Kiểm thử và đánh giá: kế hoạch, kiểm thử tự động, ca kiểm thử chức năng FR-xx_yy, kiểm thử hệ thống HT-01..08, tính đúng đắn của mô hình MH-01..07, phi chức năng (HN, TL, BM), tổng hợp | `chapters/ch7-evaluation/` (`plan`, `verification`, `functional`, `quality`) |
| Phần kết luận | kết quả đạt được (bản thân, chương trình), hạn chế và khó khăn, hướng phát triển | `chapters/ch8-conclusion.typ` |
| Phụ lục | A cài đặt và sử dụng, B từ điển dữ liệu, C API | `appendix/a-install.typ`, `c-dictionary.typ`, `d-api.typ` |

```text
main.typ                  điểm vào; thứ tự trang theo bản của tác giả; trang ngăn "Phần nội dung" và "Phụ lục"
meta.typ                  mọi giá trị riêng của tác giả và của đề tài (kể cả mã commit được đánh giá)
refs.bib                  tài liệu tham khảo (BibTeX)
template/                 style.typ (kiểu chữ, đề mục, đánh số, part-page), cover.typ, helpers.typ
front/                    xác nhận chỉnh sửa, lời cảm ơn, nhận xét GVHD, cam kết, tóm tắt (Việt/Anh), từ viết tắt
chapters/  appendix/      nội dung (xem bảng trên)
assets/figures/           sơ đồ viết bằng Typst (ch1.typ: triển khai, ca sử dụng UML tổng quát và phân rã; ch2.typ: kiến trúc, sơ đồ lớp, ER, trạng thái, tuần tự)
assets/screens/           ảnh chụp màn hình (index.typ là bảng đăng ký; thiếu ảnh thì hiện ô giữ chỗ)
experiments/              mười ba tập lệnh thực nghiệm và results/*.json mà Chương 4 đọc trực tiếp (có trong kho mã)
tools/                    script sinh các phần phụ thuộc mã nguồn
reference/                mẫu của Bộ môn, các trang gốc của tác giả, bản nháp Markdown ban đầu
```

## Những phần được sinh tự động (đừng sửa tay)

| Tệp | Sinh bởi | Từ |
| --- | --- | --- |
| `appendix/generated-dictionary.typ` | `server/.venv/Scripts/python.exe docs/thesis/tools/gen_dictionary.py` | các mô hình SQLAlchemy (dừng nếu bảng/cột thiếu mô tả) |
| `appendix/generated-api.typ` | `python docs/thesis/tools/gen_api_table.py` | `schema/openapi.json` |
| `chapters/ch7-evaluation/results-data.typ` | `python docs/thesis/tools/collect_results.py LOG` | nhật ký `pytest -v` |
| `experiments/results/*.json` | `experiments/e*.py` (chạy bằng Python của `server/.venv`) | chính mã của nền tảng |

Chương 4 (Đánh giá kiểm thử) không chứa con số nhập tay cho kết quả kiểm thử phía máy chủ và thực nghiệm: nó đọc các tệp trên lúc biên
dịch. `verification.typ` có một phép kiểm: thêm một tệp kiểm thử mới mà không xếp nó vào một nhóm thì biên dịch dừng.
Các con số khác trong văn bản (số dòng mã, số commit, kết quả `bun test`, Biome, ruff, phiên bản thư viện) được
đo ngày 01/12/2026 ở commit `4637f57` và *không* tự cập nhật.

Mỗi tệp kết quả ghi thêm khóa `source` (commit và `workingTreeClean`) của mã được đo. `docs/` nằm trong `.gitignore`, nên
thư mục `experiments/` chưa được lưu trong git: muốn người ngoài chạy lại được thì phải đưa nó ra khỏi `.gitignore`
hoặc lưu trữ cùng commit đã ghi. E5 huấn luyện thật bốn mô hình (backend scikit-learn và PyTorch, hai bộ dữ liệu; vài phút); E3d buộc dừng một tiến trình thật.

Các thực nghiệm E3a-E3d cần PostgreSQL: đặt `EXPERIMENT_DATABASE_URI` (tên cơ sở dữ liệu phải chứa "experiment"; tập
lệnh tự tạo rồi xóa nó, và không được trùng với cơ sở dữ liệu mà một phiên pytest đang dùng).

## Việc phải làm trước khi nộp

1. (Xong ngày 02/12/2026) Các ca kiểm thử chức năng, kịch bản HT-01..08 và kiểm thử tải HN-02..04 đã chạy bằng
   `experiments/functional/` (cd web; `bun run ../docs/thesis/experiments/functional/run.ts <nhóm> [mã ca]`); kết quả ở
   `experiments/results/functional_cases.json`, bảng đọc tệp này khi biên dịch (`res(id)`, `tally(...)` trong
   `template/helpers.typ`). Lượt đầu (giữ ở `functional_cases_first_run.json`) tìm ra bảy lỗi; đã sửa trong `server/` và
   `web/` rồi chạy lại toàn bộ trên cơ sở dữ liệu mới: 48/48 ca chức năng đạt (FR-03_01 do tác giả chạy tay vì cần token thật; mục này nằm trong JSON với
   `manual: true` và sẽ mất nếu chạy lại từ đầu), HT-04/06/07 và HN-02..04 đạt một phần. **Các sửa lỗi chưa commit**: commit xong thì chạy lại
   (hoặc sửa trường `source` trong tệp JSON cho đúng) để luận văn không còn ghi "chưa được commit". Số liệu pytest ở
   Chương 4 vẫn là của commit `4637f57`, trước các sửa lỗi này.
2. Muốn chạy lại: PostgreSQL 18 (CSDL riêng, mới), RustFS, `uv run python main.py` (cổng 8010), `vite preview` với
   `OMNITRAIN_API_PROXY`, và trọng số ResNet-18 đã nằm trong bộ nhớ đệm. Thứ tự nhóm: g1, g2, g3, g4, g5, g5b, g6, g4b.
3. Commit phần thay đổi của `experiments/` (E5 đo thêm hai đường áp dụng lại, sửa phép kiểm cây mã sạch trong
   `_common.py`, kết quả mới), `tools/gen_dictionary.py` và `tools/gen_api_table.py`.
4. (Xong ngày 02/12/2026) 15 ảnh màn hình đã chụp từ ứng dụng đang chạy với dữ liệu mẫu tự dựng (ảnh vẽ bằng PIL), đăng ký ở
   `assets/screens/index.typ`; muốn thay ảnh khác thì ghi đè `assets/screens/<khóa>.png`.
5. Kiểm tra hai mục giáo trình ĐHCT mới thêm vào `refs.bib` (`hiep2015kientruc`, `danh-dbclpm`: tác giả, năm, nhà xuất bản).
6. Bảng so sánh với các sản phẩm liên quan (Chương 2) chỉ dựa trên tài liệu công khai tra ngày 16/10/2026.
7. Điền chữ ký, ngày tháng trên các trang xác nhận, lời cảm ơn, nhận xét, cam kết; sửa chữ "slient" trong `front/abstract.typ`.
