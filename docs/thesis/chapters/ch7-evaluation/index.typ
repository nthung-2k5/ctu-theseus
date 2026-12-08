#import "../../template/lib.typ": *
#import "../../meta.typ": meta

= Kiểm thử và đánh giá <ch:evaluation>

Chương này trình bày việc kiểm thử và đánh giá #meta.product: kế hoạch kiểm thử, kết quả của bộ kiểm thử tự động, các trường hợp kiểm thử chức năng và kiểm thử hệ thống theo từng use case ở @ch:requirements, đánh giá mức độ không cần mã (@sec:test-nocode), tức mục tiêu chính của đề tài, đánh giá khả năng mở rộng bằng plugin (@sec:test-extension), kiểm thử tính đúng đắn của các quyết định mà nền tảng đưa ra thay người dùng ở khâu triển khai mô hình, kiểm thử phi chức năng (hiệu năng, độ tin cậy, bảo mật), và cuối cùng là đánh giá chung.

*Nguồn gốc số liệu:* kết quả pytest được đọc từ nhật ký lần chạy ngày #meta.repo-checked trên commit #raw(meta.repo-commit) (qua `tools/collect_results.py`); các số liệu ở @sec:test-nocode, @sec:test-extension, @sec:test-model và @sec:test-nonfunctional được đọc tự động khi biên dịch tài liệu từ các tệp JSON tại `docs/thesis/experiments/results/`, do các tập lệnh trong `docs/thesis/experiments/` ghi ra. Kết quả của các trường hợp kiểm thử chức năng, kịch bản đầu-cuối và kiểm thử tải được đọc từ `experiments/results/functional_cases.json`, do một tập lệnh điều khiển trình duyệt ghi ra khi chạy trên hệ thống thật (@sec:test-functional).

#include "plan.typ"
#include "verification.typ"
#include "functional.typ"
#include "quality.typ"
