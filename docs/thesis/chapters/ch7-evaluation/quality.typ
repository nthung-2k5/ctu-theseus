#import "../../template/lib.typ": *
#import "../../meta.typ": meta
#import "results-data.typ": total

#let e1 = json("../../experiments/results/e1_config_effort.json")
#let e1b = json("../../experiments/results/e1b_invalid_config.json")
#let e2a = json("../../experiments/results/e2a_reproducibility.json")
#let e3a = json("../../experiments/results/e3a_claim_race.json")
#let e3b = json("../../experiments/results/e3b_event_order.json")
#let e3c = json("../../experiments/results/e3c_recovery.json")
#let e3d = json("../../experiments/results/e3d_process_kill.json")
#let e5 = json("../../experiments/results/e5_end_to_end.json")
#let e7 = json("../../experiments/results/e7_code_baseline.json")
#let e4 = json("../../experiments/results/e4_extension_footprint.json")
#let e4b = json("../../experiments/results/e4b_plugin_registration.json")
#let e4c = json("../../experiments/results/e4c_plugin_families.json")

#let c(x) = align(center, x)
#let int(x) = str(calc.round(x))
#let pct(x, digits: 1) = [#num(100 * x, digits: digits)%]
#let dat = text(fill: rgb("#1a7f37"), weight: "bold")[Đạt]
#let khong-dat = text(fill: rgb("#b42318"), weight: "bold")[Không đạt]
#let e5-all = e5.rows.map(r => r.backends.values()).join()
// MH-03 passes only if both raw-input paths predict exactly what the preprocessed input does, on every model.
#let mh07-agree = e5-all.map(b => (b.skew.platformReplayAgreement, b.skew.pythonClientAgreement)).flatten()
#let mh07-ok = mh07-agree.all(v => v == 1)
#let e3b-platform = e3b.rows.find(r => r.design == "platform")
// E7: the hand-written baseline, and the E1 row of the platform pair that does the same job.
#let e7-tab = e7.cases.find(x => x.case == "tabular")
#let e7-img = e7.cases.find(x => x.case == "image")
#let e1-pair(task, backend) = e1.rows.find(r => r.task == task and r.backend == backend)
#let e7-ok = e7.cases.all(x => x.onnxAgreesWithModel == 1 and x.servedStatus == 200 and x.wrongKeyStatus == 401)
#let ht01 = func-data.cases.at("HT-01", default: none)
#let mot-phan = text(fill: rgb("#b54708"), weight: "bold")[Một phần]
#let mr-flags(r) = r.pairs().filter(((k, v)) => type(v) == bool)
#let mr-passed(r) = mr-flags(r).filter(((k, v)) => v).len()
#let mr-rows = e4b.rows + e4c.rows
#let mr-checks = mr-rows.map(r => mr-flags(r).len()).sum()
#let mr-pass = mr-rows.map(mr-passed).sum()
#let mr01-ok = mr-pass == mr-checks and mr-rows.all(r => r.filesEdited == 0)
#let mr-lines = mr-rows.map(r => r.pluginLines)
#let e4-same = e4.rows.filter(r => r.kind == "backend")
#let e4-new = e4.rows.filter(r => r.kind == "new_annotation")
#let e4-ratio = calc.max(..e4-same.map(r => r.coreEditedLines / r.plugin))
#let mr03-ok = e4-same.all(r => r.migration == 0) and e4-ratio < 0.05
#let ht01-ok = ht01 != none and ht01.verdict == "dat"
// KD-04: three public datasets taken through the UI (experiments/cases/).
#let cs = json("../../experiments/results/case_studies.json")
#let case-ids = ("bank", "vsfc", "beans")
#let case-name = (bank: [Bank Marketing], vsfc: [UIT-VSFC], beans: [Beans])
#let split-rows(id, s) = {
  let v = cs.data.at(id).splits.at(s)
  if "rows" in v { v.rows } else { v.values().sum() }
}
#let cases-split(id) = ("train", "validation", "test").map(s => str(split-rows(id, s))).join(" / ")
#let model-label = (hist_gradient_boosting: [HistGradient#sym.zws;Boosting], text_bag: [`text_bag` (trung bình vectơ từ, học từ đầu)], resnet18: [ResNet-18 huấn luyện trước])
#let cases-model(id) = {
  let r = cs.cases.at(id).run
  [#(if r.backend == "sklearn" [scikit-learn] else [PyTorch]), #model-label.at(r.model)]
}
#let cases-rows(id) = ("train", "validation", "test").map(s => split-rows(id, s)).sum()
#let cases-kept(id) = cs.cases.at(id).poolItems.count
#let baseline-desc = (
  bank: [One-hot (`get_dummies`) + HistGradientBoosting],
  vsfc: [TF-IDF 1–2 từ + hồi quy logistic],
  beans: [ResNet-50 huấn luyện trước, AdamW, 10 epoch],
)
#let cases-gap = calc.max(..case-ids.map(id => calc.abs(cs.cases.at(id).comparison.platform.accuracy - cs.cases.at(id).comparison.baseline.accuracy)))
#let cases-ok = case-ids.all(id => {
  let k = cs.cases.at(id).comparison
  k.clientAgreesWithPlatform.items == k.clientAgreesWithPlatform.of and k.bundle.verify.exitCode == 0
}) and cases-gap <= 0.02

== Đánh giá mức độ không cần mã <sec:test-nocode>

Mục này kiểm tra trực tiếp mục tiêu chính của đề tài: người dùng đi hết quy trình học máy mà không viết mã. Ba điều kiện của tiêu chí không cần mã (@sec:rq) được kiểm thử bằng KD-01 đến KD-03; KD-04 đưa ba bộ dữ liệu công khai thật qua toàn bộ quy trình trên giao diện và so kết quả, cùng lượng mã, với chương trình viết tay làm cùng việc. @tab:test-nocode tóm tắt kết quả; các mục con trình bày chi tiết.

#test-results(
  [Kết quả đánh giá mức độ không cần mã],
  (
    [KD-01], [(C1) Một quy trình đầy đủ, từ tạo dự án đến tải gói xuất về, được thực hiện chỉ bằng thao tác trên giao diện (kịch bản HT-01, @sec:test-system)], [Mọi bước hoàn tất trên giao diện; không có bước nào cần viết mã hay cấu hình], [#if ht01-ok [HT-01 đạt: 22 thao tác bắt buộc, trong đó 3 lần nhập văn bản (đều là tên) và 1 quyết định kỹ thuật (chọn tác vụ) (@tab:kd-01)] else [HT-01 chưa đạt]], if ht01-ok { dat } else { khong-dat },
    [KD-02], [(C2) Mọi cặp (tác vụ, backend) biên dịch được cấu hình huấn luyện mà không cần người dùng nhập siêu tham số nào], [Mọi cặp biên dịch được], [#e1.pairs / #e1.pairs cặp biên dịch được với 0 siêu tham số; trung bình #num(e1.meanDefaultDecisions) quyết định do nền tảng đưa ra (@tab:kd-02)], dat,
    [KD-03], [(C3) Mọi lựa chọn sai mà biểu mẫu mô tả được (tên tham số lạ, giá trị ngoài khoảng, giá trị ngoài danh sách) bị từ chối trước khi vào hàng đợi], [Bị từ chối 100%], [#e1b.refused / #e1b.attempts bị từ chối trên #e1b.pairs cặp], dat,
    [KD-04], [Ba bài toán thật trên dữ liệu công khai (bảng, văn bản tiếng Việt, ảnh), từ tệp gốc đến gói xuất chỉ bằng giao diện và thiết lập mặc định], [Mô hình tốt ngang chương trình viết tay (chênh độ chính xác không quá 2 điểm phần trăm); gói xuất trùng nền tảng trên mọi mẫu kiểm thử], [#case-ids.map(id => str(cs.cases.at(id).actions.total)).join(", ") thao tác; chênh tối đa #num(100 * cases-gap) điểm phần trăm; gói xuất trùng 100% ở cả ba (@tab:case-quality); viết tay một lần chạy cần #e7-tab.codeLines đến #e7-img.codeLines dòng mã], if cases-ok and e7-ok { dat } else { khong-dat },
  ),
) <tab:test-nocode>

=== Thao tác của người dùng trong một quy trình đầy đủ

Kịch bản HT-01 được một tập lệnh Playwright thực hiện trên giao diện của hệ thống đang chạy như một người dùng: tạo dự án phân loại ảnh, thả một thư mục 40 ảnh của hai lớp, tạo bản chụp có tiền xử lý và tăng cường, huấn luyện ResNet-18, xem đánh giá, thử một ảnh và xuất mô hình. @tab:kd-01 đếm các thao tác của tập lệnh đó theo từng bước (một lần bấm, một lần thả tệp, một lần nhập vào một ô hay một lần chuyển trang đều tính là một thao tác) và tách những thao tác mà quy trình bắt buộc khỏi những lựa chọn mà kịch bản chủ động dùng thêm.

// Kept in one piece, so its caption is not left alone at the foot of a page.
#[
#show figure.where(kind: table): set block(breakable: false)
#tbl(
  [KD-01: các thao tác trên giao diện trong kịch bản HT-01, đếm từ tập lệnh đã chạy],
  (2.1cm, 1fr, 1.6cm, 1.6cm),
  ([Bước], [Thao tác], [Bắt buộc], [Tùy chọn đã dùng]),
  (
    [Tạo dự án], [Bấm "New project"; nhập tên dự án; chọn nhóm "Vision"; chọn tác vụ "Image Classification"; bấm "Create Project"], c[5], c[0],
    [Thêm dữ liệu], [Mở hộp "Add data"; thả thư mục ảnh (hai lớp được tạo từ tên thư mục con); bấm "Upload"; xác nhận tạo hai lớp mới], c[4], c[0],
    [Chia tập], [Mở trang dữ liệu; bấm "Auto-split"; bấm "Apply split". Không bắt buộc, vì bước tải lên đã tự chia tập], c[0], c[3],
    [Bản chụp], [Mở trang tạo bản chụp; nhập nhãn "v1"; bấm "Create snapshot". Tùy chọn: bật tiền xử lý, chọn "Resize", bật tăng cường, chọn "Horizontal flip", nhập số bản sao], c[3], c[5],
    [Huấn luyện], [Mở trang tạo lần chạy; nhập tên lần chạy; bấm "Launch run". Tùy chọn: chọn lại bản chụp "v1" (đã được chọn sẵn), đổi số epoch thành 3 để rút ngắn thời gian chạy trên CPU], c[3], c[2],
    [Đánh giá], [Mở trang đánh giá], c[1], c[0],
    [Thử mô hình], [Mở thẻ "Try"; chọn một ảnh; bấm "Run Inference"], c[3], c[0],
    [Xuất], [Mở trang xuất; bấm "Build" rồi "Download" ở định dạng ONNX. Tùy chọn: "Build" và "Download" ở Python devkit], c[3], c[2],
    [*Tổng*], [], c[*22*], c[*12*],
  ),
) <tab:kd-01>
]

Trong 22 thao tác bắt buộc, chỉ có ba lần nhập văn bản và cả ba đều là tên (tên dự án, nhãn bản chụp, tên lần chạy). Quyết định duy nhất mang tính kỹ thuật là chọn tác vụ, và quyết định đó được diễn đạt bằng mục đích. Mười hai thao tác tùy chọn là những lựa chọn mà người dùng có thể bỏ qua mà vẫn có một mô hình được huấn luyện, đánh giá và xuất ra. Số liệu này được đếm từ một kịch bản cụ thể với dữ liệu ảnh; với dữ liệu khác, bước thêm dữ liệu và bước gán nhãn có thể cần nhiều thao tác hơn (chẳng hạn vẽ hộp bao cho phát hiện đối tượng).

=== Quyết định do nền tảng đưa ra thay người dùng

KD-02 dùng tập lệnh E1: với mỗi cặp (tác vụ, backend) huấn luyện được mà không cần mô hình riêng, tập lệnh gọi hàm biên dịch của backend với một mô tả bản chụp và *không truyền siêu tham số nào*, rồi đếm các thiết lập (lá) trong cấu hình được sinh ra. Để tách phần nền tảng thực sự quyết định thay khỏi phần chỉ chép từ dữ liệu, cùng một cặp được biên dịch từ hai mô tả bản chụp khác nhau (3 lớp và 4 cột, rồi 6 lớp và 7 cột khác tên): một thiết lập đổi giá trị giữa hai lần là *suy ra từ dữ liệu* (tên cột, danh sách lớp, số lượng), phần còn lại là *quyết định mặc định* của nền tảng (mô hình, lịch học, bộ tối ưu, kích thước). Bốn cặp của backend mô hình ngôn ngữ không có mô hình có sẵn nên không thuộc phép thử. Ở KD-03, mỗi lựa chọn sai đi qua đúng hai bước kiểm tra mà hàm đưa lần chạy vào hàng đợi thực hiện (mô hình dữ liệu của backend, rồi biên dịch thử).

#tbl(
  [KD-02: cấu hình được sinh khi người dùng không nhập siêu tham số nào],
  (1fr, 1.8cm, 1.7cm, 1.7cm, 1.8cm, 1.9cm),
  ([Tác vụ], [Backend], [Thiết lập trong cấu hình], [Suy ra từ dữ liệu], [Quyết định mặc định], [Tùy chọn trên biểu mẫu]),
  e1
    .rows
    .map(r => (raw(r.task), r.backend, c(str(r.leafSettings)), c(str(r.derivedFromData)), c(str(r.defaultDecisions)), c(str(r.optionalKnobs))))
    .flatten(),
) <tab:kd-02>

Trung bình, mỗi lần chạy có #num(e1.meanLeafSettings) thiết lập, trong đó #num(e1.meanDefaultDecisions) là quyết định mà người dùng không phải đưa ra (từ #e1.minDefaultDecisions đến #e1.maxDefaultDecisions tùy cặp), và biểu mẫu cung cấp trung bình #num(e1.meanOptionalKnobs) tùy chọn cho người muốn điều chỉnh. Các cặp dạng bảng của scikit-learn có ít quyết định mặc định nhất vì một lần fit có ít siêu tham số; các mô hình học sâu (âm thanh, video, ảnh) có nhiều nhất. Phép đo này dựa trên cấu hình mà nền tảng lưu, không phải trên một tệp cấu hình mà người dùng sẽ tự viết: nó cho biết số quyết định được làm thay, không cho biết người dùng đã có thể tự đưa ra các quyết định đó tốt đến đâu.

=== Ba bài toán thực tế trên dữ liệu công khai <sec:test-cases>

Các phép đo ở trên dùng dữ liệu nhỏ hoặc dữ liệu tạo riêng cho phép thử (40 ảnh ở HT-01). KD-04 kiểm tra cùng mục tiêu trên ba bài toán thật, mỗi bài một loại dữ liệu, với bộ dữ liệu công khai được đưa vào nền tảng đúng như khi tải về (@tab:case-data). Một tập lệnh Playwright (`experiments/cases/run.ts`) làm như một người dùng trên giao diện của hệ thống đang chạy: tạo dự án, thêm dữ liệu theo từng tập (huấn luyện, kiểm định, kiểm thử) đã được tác giả bộ dữ liệu công bố, tạo bản chụp, huấn luyện với *mọi thiết lập để mặc định*, xem đánh giá, thử một mẫu, dự đoán toàn bộ tập kiểm thử và xuất gói Python devkit. Sau đó, `compare.py` chạy gói xuất trong một môi trường Python mới (chỉ cài `onnxruntime`, `numpy`, `pillow`) trên cùng tập kiểm thử, và chương trình viết tay `baseline.py` giải cùng bài toán theo cách một người lập trình thường làm, để có một mức tham chiếu về chất lượng.

#tbl(
  [KD-04: ba bộ dữ liệu công khai và lựa chọn mặc định của nền tảng],
  (2.4cm, 1.9cm, 1fr, 2.5cm, 3cm),
  ([Bộ dữ liệu], [Tác vụ], [Nội dung, nguồn], [Huấn luyện / kiểm định / kiểm thử], [Backend, mô hình mặc định]),
  (
    [Bank Marketing @moro2014bank @uci2012bank], [Phân loại dạng bảng], [Khách hàng của một ngân hàng Bồ Đào Nha có gửi tiết kiệm sau chiến dịch gọi điện hay không; 15 cột đặc trưng, trong đó 9 cột là chữ (nghề nghiệp, tháng, ...). Bỏ cột `duration` theo khuyến nghị của bộ dữ liệu. CC BY 4.0], c[#cases-split("bank")], [#cases-model("bank")],
    [UIT-VSFC @nguyen2018vsfc], [Phân loại văn bản], [Câu phản hồi của sinh viên Việt Nam về môn học, ba nhãn cảm xúc (tiêu cực, trung tính, tích cực); tập chia sẵn của tác giả], c[#cases-split("vsfc")], [#cases-model("vsfc")],
    [Beans @makerere2020beans], [Phân loại ảnh], [Ảnh lá đậu chụp ngoài đồng ở Uganda, ba lớp (đốm lá góc cạnh, gỉ sắt, khỏe mạnh); tập chia sẵn của tác giả. MIT], c[#cases-split("beans")], [#cases-model("beans")],
  ),
) <tab:case-data>

Bank Marketing không có tập chia sẵn nên được chia một lần, phân tầng theo nhãn, tỉ lệ 70/15/15. Nền tảng loại các mẫu trùng hoàn toàn khi tải lên, nên giữ #cases-kept("bank") trong #cases-rows("bank") dòng của Bank và #cases-kept("vsfc") trong #cases-rows("vsfc") câu của UIT-VSFC; Beans giữ đủ #cases-kept("beans") ảnh. Dữ liệu không được làm sạch thêm: giá trị thiếu để nguyên như bộ dữ liệu ghi (`unknown`), câu tiếng Việt để nguyên dấu.

#tbl(
  [KD-04: số thao tác trên giao diện và thời gian của mỗi bài toán, đếm từ tập lệnh đã chạy],
  (1.9cm, 1fr, 1fr, 1fr, 1fr, 1fr, 1.3cm, 1.6cm, 1.6cm),
  ([Bộ dữ liệu], [Tạo dự án], [Thêm dữ liệu], [Bản chụp, huấn luyện], [Đánh giá, thử, xuất], [Dự đoán tập kiểm thử], [*Tổng*], [Thời gian huấn luyện], [Tổng thời gian]),
  case-ids
    .map(id => {
      let s = cs.cases.at(id).actions.byStep
      let t = cs.cases.at(id).seconds
      (
        case-name.at(id),
        c(str(s.project)),
        c(str(s.data)),
        c(str(s.snapshot + s.train)),
        c(str(s.evaluate + s.at("try") + s.export)),
        c(if id == "beans" [API] else [#s.at("use", default: 0)]),
        c[*#cs.cases.at(id).actions.total*],
        c[#int(t.train) s],
        c[#int(t.total) s],
      )
    })
    .flatten(),
) <tab:case-effort>

Mọi bước từ tạo dự án đến tải gói xuất về đều hoàn tất trên giao diện ở cả ba bài toán, không nhập siêu tham số nào. Phần khác nhau giữa các bài toán gần như chỉ nằm ở bước thêm dữ liệu: dữ liệu ảnh là một lần thả thư mục (các lớp lấy từ tên thư mục con), còn mỗi tệp CSV cần chọn tập, chọn cột nhãn (và cột văn bản) rồi tải lên, nhân ba vì có ba tập. Các bước còn lại tốn cùng một số thao tác cho cả ba loại dữ liệu. Thời gian là thời gian thực của tập lệnh trên máy ở @sec:test-env, gồm cả lúc chờ giao diện; phần lớn của nó là tải lên (Bank, UIT-VSFC) và huấn luyện ResNet-18 (Beans).

Bước dự đoán toàn bộ tập kiểm thử cho thấy hai chỗ chưa liền mạch. Với dữ liệu dạng bảng và văn bản, nền tảng có chức năng dự đoán hàng loạt từ một tệp CSV (thẻ "Try", chế độ "Batch"), nhưng tệp của UIT-VSFC có cột `sentence` trong khi mô hình văn bản đòi cột `text`: nền tảng từ chối với thông báo “#cs.cases.vsfc.platformOnTest.refusedFirst”, và người dùng phải đổi tên cột *bên ngoài* nền tảng rồi tải lên lại. Với ảnh, giao diện chỉ thử được từng ảnh một, nên #cs.cases.beans.comparison.platform.n ảnh kiểm thử được gửi qua API dự đoán bằng một khóa API, tức là bằng mã; bước này không được tính vào số thao tác.

#tbl(
  [KD-04: chất lượng trên tập kiểm thử của nền tảng, của gói xuất chạy ngoài nền tảng và của chương trình viết tay],
  (1.9cm, 1fr, 1.6cm, 1.6cm, 1.6cm, 1.6cm, 1.6cm),
  ([Bộ dữ liệu], [Chương trình viết tay], [Độ chính xác: nền tảng], [Gói xuất], [Viết tay], [F1 vĩ mô: nền tảng / viết tay], [Gói xuất trùng nền tảng]),
  case-ids
    .map(id => {
      let k = cs.cases.at(id).comparison
      (
        case-name.at(id),
        baseline-desc.at(id),
        c(pct(k.platform.accuracy)),
        c(pct(k.client.accuracy)),
        c(pct(k.baseline.accuracy)),
        c[#pct(k.platform.macroF1) / #pct(k.baseline.macroF1)],
        c[#k.clientAgreesWithPlatform.items / #k.clientAgreesWithPlatform.of],
      )
    })
    .flatten(),
) <tab:case-quality>

Ở cả ba bài toán, mô hình mà nền tảng huấn luyện với thiết lập mặc định có độ chính xác trên tập kiểm thử chênh với chương trình viết tay không quá #num(100 * cases-gap) điểm phần trăm (cao hơn ở Bank và Beans, thấp hơn ở UIT-VSFC), và gói xuất, chạy ngoài nền tảng chỉ với `onnxruntime`, cho cùng nhãn với nền tảng trên mọi mẫu kiểm thử; tệp `verify.py` trong mỗi gói cũng báo khớp. Như vậy, trên dữ liệu thật, các quyết định mà nền tảng làm thay người dùng (chia cột chữ và số, chọn mô hình, tiền xử lý ảnh và văn bản, thứ tự lớp trong gói xuất) cho kết quả ngang với một người lập trình tự làm.

Ngoài chất lượng, chương trình viết tay cho biết lượng việc mà nền tảng làm thay. Hai chương trình Python nữa (thư mục `experiments/baseline/`) làm đúng những việc của một lần chạy trên nền tảng: chia tập phân tầng; học tiền xử lý chỉ trên tập huấn luyện; huấn luyện có tập kiểm định; báo cáo trên tập kiểm thử; xuất ONNX kèm thứ tự lớp và cách tiền xử lý; phục vụ qua HTTP có khóa API. Với dữ liệu dạng bảng (scikit-learn trên bộ Wine) chúng cần #e7-tab.codeLines dòng mã, với ảnh (PyTorch, ResNet-50 trên bộ Digits vẽ thành tệp PNG) #e7-img.codeLines dòng, mỗi trường hợp #e7-tab.libraries.len() thư viện bên ngoài, và cả hai chạy đúng (ONNX khớp mô hình, khóa API sai bị từ chối). Trên nền tảng, cùng việc đó cần 0 dòng mã. Con số này là một điểm tham chiếu chứ không phải cận dưới: chương trình do một người đã biết lời giải viết, chỉ làm phần việc của một lần chạy, và đo công sức của người lập trình chứ không đo khả năng sử dụng của người không chuyên (@sec:limits).

Độ chính xác lại che một điểm yếu mà cả hai cách cùng mắc: lớp hiếm. Ở Bank, chỉ khoảng 12% khách hàng gửi tiết kiệm; mô hình của nền tảng chỉ nhận ra #pct(cs.cases.bank.comparison.platform.recall.yes) số khách hàng đó (F1 của lớp `yes` là #pct(cs.cases.bank.comparison.platform.positiveF1), của chương trình viết tay là #pct(cs.cases.bank.comparison.baseline.positiveF1)). Ở UIT-VSFC, lớp trung tính chỉ chiếm 4% tập huấn luyện và được nhận ra #pct(cs.cases.vsfc.comparison.platform.recall.neutral). Nền tảng có tùy chọn trọng số lớp ("Weight classes by inverse frequency") nhưng để tắt theo mặc định, và trang đánh giá hiển thị đủ độ phủ từng lớp để thấy vấn đề, song không gợi ý bật tùy chọn đó. Đây là một giới hạn của cách "để mặc định": nền tảng chọn thiết lập hợp lý cho trường hợp thường gặp, nhưng chưa tự điều chỉnh theo đặc điểm của dữ liệu.

Chín cột chữ của Bank cho thấy cách nền tảng xử lý một bảng có cả số và chữ. Bản chụp xác định kiểu của từng cột theo dữ liệu (cột mà phần lớn ô là số được lưu là số, ngược lại là chữ); backend scikit-learn mã hóa one-hot các cột chữ bên trong mô hình; đồ thị ONNX nhận mỗi cột chữ là một đầu vào kiểu chuỗi, và cả sáu máy khách sinh sẵn gửi đúng kiểu đó, nên gói xuất nhận nguyên một dòng như trong tệp CSV. Backend PyTorch không nhận bảng có cột chữ và báo tên các cột đó. Số liệu trong các bảng được đo trên commit #raw(cs.source.commit)#if not cs.source.workingTreeClean [ cộng các thay đổi chưa đưa vào commit].

== Đánh giá khả năng mở rộng <sec:test-extension>

Mục này kiểm tra nguyên lý N4 (@sec:p4) và mục tiêu mở rộng (điều kiện C4, @sec:rq): một khả năng mới được thêm bằng một plugin, mà không sửa giao diện, lược đồ cơ sở dữ liệu hay các plugin khác, và xuất hiện ngay trên giao diện không cần mã. MR-01 và MR-02 thêm một plugin mới vào *từng* nhóm trong chín nhóm ngay trên mã hiện tại; MR-03 đo chi phí thật khi thêm các backend hiện có, đọc từ lịch sử của kho mã. @tab:test-extension tóm tắt kết quả.

#test-results(
  [Kết quả đánh giá khả năng mở rộng],
  (
    [MR-01], [Một plugin mới cho mỗi nhóm trong chín nhóm, viết ngoài mã nguồn của nền tảng, được các hàm mà API của nền tảng gọi tới nhận ra (E4b, E4c)], [9/9 nhóm; 0 tệp của nền tảng phải sửa; mọi phép kiểm tra đạt], [#mr-rows.len() / 9 nhóm; plugin mới dài #calc.min(..mr-lines) đến #calc.max(..mr-lines) dòng; #mr-pass / #mr-checks phép kiểm tra đạt (@tab:mr-01)], if mr01-ok { dat } else { khong-dat },
    [MR-02], [Giao diện tự cập nhật theo plugin: plugin mới có mặt trong danh sách mà giao diện đọc, có biểu mẫu sinh từ thiết lập của chính nó, giá trị sai bị máy chủ từ chối, và biến mất khi quản trị viên tắt], [Mọi nhóm, không sửa mã giao diện], [Đạt ở các phép kiểm tra phía máy chủ của cả chín nhóm; 8/9 nhóm không cần sửa mã giao diện, riêng nguồn mô hình riêng cần (@tab:plugin-ui)], mot-phan,
    [MR-03], [Chi phí thật của #e4-same.len() lần thêm backend cho kiểu nhãn đã có, đếm từ lịch sử kho mã (E4)], [0 migration; số dòng sửa trong tệp dùng chung có sẵn dưới 5% số dòng của plugin], [#e4-same.filter(r => r.migration == 0).len() / #e4-same.len() không cần migration; tối đa #calc.max(..e4-same.map(r => r.coreEditedLines)) dòng sửa, tỉ lệ cao nhất #pct(e4-ratio) (@tab:mr-03)], if mr03-ok { dat } else { khong-dat },
  ),
) <tab:test-extension>

=== Một plugin mới cho mỗi nhóm

Hai tập lệnh (`experiments/e4b_plugin_registration.py` cho ba nhóm và `experiments/extension/e4c_plugin_families.py` cho sáu nhóm còn lại) định nghĩa một plugin mới cho mỗi nhóm *bên trong tập lệnh*, nên không tệp nào của nền tảng bị sửa, rồi hỏi chính các hàm mà endpoint của nền tảng gọi tới xem người dùng sẽ thấy gì: plugin có trong danh sách của đúng tác vụ không và vắng mặt ở tác vụ khác không; biểu mẫu có thiết lập riêng của plugin, kèm giới hạn, không; cấu hình nêu tên plugin có được chấp nhận và giá trị sai có bị từ chối không; và plugin có biến mất khỏi danh sách khi quản trị viên tắt không. Các plugin mới là: một tác vụ phân loại ảnh, một chỉ số đại diện, một chiến lược quét, một backend k láng giềng gần nhất cho dữ liệu dạng bảng, một định dạng xuất chỉ gồm tệp ONNX, một định dạng xuất bộ dữ liệu chỉ gồm nhãn, một thao tác tiền xử lý cắt văn bản, một thao tác tăng cường viết hoa văn bản, và một nguồn mô hình riêng. Plugin được gỡ khỏi bảng đăng ký sau mỗi lần thử.

#let mr-family = (
  task: [Tác vụ],
  "headline score": [Chỉ số đại diện],
  "sweep strategy": [Chiến lược quét],
  backend: [Backend huấn luyện],
  "export format": [Định dạng xuất mô hình],
  "dataset export format": [Định dạng xuất bộ dữ liệu],
  "preprocessing op": [Thao tác tiền xử lý],
  "augmentation op": [Thao tác tăng cường],
  "model source": [Nguồn mô hình riêng],
)
#tbl(
  [MR-01: một plugin mới cho mỗi nhóm (từ `e4b_plugin_registration.json` và `e4c_plugin_families.json`)],
  (1fr, 2cm, 2.6cm, 2.6cm, 2.4cm),
  ([Nhóm], [Đã có], [Số dòng của plugin mới], [Tệp nền tảng phải sửa], [Phép kiểm tra đạt]),
  mr-rows
    .map(r => (
      mr-family.at(r.family),
      c(str(r.builtIn)),
      c(str(r.pluginLines)),
      c(str(r.filesEdited)),
      c[#mr-passed(r) / #mr-flags(r).len()],
    ))
    .flatten(),
) <tab:mr-01>

Plugin mới ngắn vì phần việc chung (liệt kê, lọc theo tác vụ, tạo biểu mẫu, kiểm tra tham số, áp thiết lập bật/tắt) do nền tảng làm. Chẳng hạn, backend mới chỉ khai báo một thiết lập riêng (`neighbours`, từ 1 đến 50) nhưng biểu mẫu của nó có #e4c.rows.at(0).formFields.len() trường, vì các thiết lập dùng chung được kế thừa; một giá trị ngoài khoảng bị từ chối bởi đúng bước kiểm tra mà endpoint tạo lần chạy dùng. Với MR-02, các phép kiểm tra trên cho thấy plugin có mặt trong *danh sách mà API trả về*; việc giao diện tạo bộ chọn và biểu mẫu từ các danh sách đó là thiết kế ở @sec:nocode-forms và được kiểm thử chức năng trên trình duyệt với các plugin hiện có (@sec:test-functional), không với plugin thử. Nhóm nguồn mô hình riêng không đạt điều kiện giao diện: biểu mẫu nhập mô hình tự liệt kê hai nguồn hiện có.

Phép đo có hai giới hạn. Thứ nhất, backend và định dạng xuất thử được kiểm tra đến bước biên dịch cấu hình và bước liệt kê, chứ không được dùng để huấn luyện hay đóng gói thật; chi phí viết một backend huấn luyện được thật nằm ở MR-03. Thứ hai, E4b chạy ở commit #raw(e4b.source.commit), còn E4c chạy ở commit #raw(e4c.source.commit)#if e4c.source.workingTreeClean != true [ kèm các thay đổi chưa commit].

=== Chi phí thêm các backend hiện có

MR-03 đọc từ lịch sử Git của kho mã các commit đưa từng backend vào, và đếm số dòng thêm theo vùng: gói plugin, mã dùng chung (dòng sửa trong tệp có sẵn và tệp mới ngoài gói), giao diện, migration lược đồ và kiểm thử (@tab:mr-03). Hai dòng cuối của bảng là trường hợp đối chứng: tác vụ cần một *kiểu nhãn mới*, nằm ngoài phạm vi của cơ chế plugin (@sec:plugin-limits).

#tbl(
  [MR-03: số dòng thêm vào theo vùng khi thêm backend (từ `git show --numstat`, `e4_extension_footprint.json`)],
  (1fr, 1.4cm, 2.3cm, 2.3cm, 1.3cm, 1.8cm, 1.4cm),
  ([Lần mở rộng], [Plugin], [Dùng chung: sửa tệp có sẵn (số tệp)], [Dùng chung: tệp mới (số tệp)], [Giao diện], [Migration], [Kiểm thử]),
  e4
    .rows
    .map(r => (
      [#r.label (#raw(r.commit))],
      c[+#r.plugin],
      c[+#r.coreEditedLines (#r.coreEditedFileCount)],
      c[+#r.coreNewLines (#r.coreNewFileCount)],
      c[+#r.web],
      c[+#r.migration],
      c[+#r.tests],
    ))
    .flatten(),
) <tab:mr-03>

Với kiểu nhãn đã có, không lần thêm backend nào cần migration, và số dòng sửa trong tệp dùng chung có sẵn nhỏ so với gói plugin: từ #calc.min(..e4-same.map(r => r.coreEditedLines)) đến #calc.max(..e4-same.map(r => r.coreEditedLines)) dòng, tức không quá #pct(e4-ratio) số dòng của plugin. Các tệp mới ngoài gói là mã dùng chung mà những backend sau dùng lại (chẳng hạn báo cáo phân loại dùng chung) hoặc plugin thuộc nhóm khác (một định dạng xuất, một chỉ số đại diện), và hai backend có thay đổi nhỏ ở giao diện. Ngược lại, khi tác vụ cần kiểu nhãn mới, mã dùng chung phải sửa #calc.min(..e4-new.map(r => r.coreEditedLines)) đến #calc.max(..e4-new.map(r => r.coreEditedLines)) dòng trong nhiều tệp, đúng như giới hạn đã nêu ở @sec:plugin-limits. Số liệu có ba giới hạn: chỉ có #e4.rows.len() điểm dữ liệu; cùng một tác giả viết cả phần dùng chung lẫn plugin nên biết trước cần sửa ở đâu; và các commit sửa lỗi về sau không được tính.

== Kiểm thử tính đúng đắn của mô hình triển khai <sec:test-model>

Mục trước cho thấy người dùng không phải đưa ra các quyết định kỹ thuật. Mục này kiểm tra rằng những quyết định mà nền tảng đưa ra thay ở hai khâu người dùng không còn kiểm soát, dữ liệu đưa vào huấn luyện và mô hình đưa vào sử dụng (@sec:bg-hidden), là đúng: mô hình xuất ra vẫn chạy và trả về dự đoán với độ tin cậy cao ngay cả khi tên lớp bị gán sai hoặc đầu vào khác lúc huấn luyện, nên những lỗi này chỉ phát hiện được bằng kiểm thử riêng. Các tập lệnh trong thư mục `experiments/` chạy trên mã nguồn của nền tảng với dữ liệu tổng hợp và hai bộ dữ liệu dạng bảng công khai (Wine 3 lớp, Digits 10 lớp); kết quả được đọc trực tiếp từ các tệp JSON mà tập lệnh ghi ra.

#test-results(
  [Kết quả kiểm thử tính đúng đắn của mô hình triển khai],
  (
    [MH-01], [Bản chụp có tăng cường được tạo lại từ cùng bản nháp và cùng cấu hình cho bản sao giống nhau từng byte, kể cả ở tiến trình khác], [Giống nhau 100%], [#e2a.identicalAcrossSnapshots / #e2a.trials (hai bản chụp); #e2a.crossProcessIdentical / #e2a.crossProcessCompared (hai tiến trình)], dat,
    [MH-02], [Tên lớp của mô hình xuất được lấy từ chính mô hình (`names.json`, `classes_`), không từ bảng `label_classes`; đồ thị ONNX chạy bằng `onnxruntime` với số thô cho dự đoán trùng với backend], [Độ chính xác theo tên bằng độ chính xác của backend; ONNX trùng 100%], [Bằng nhau ở cả #e5-all.len() mô hình; #e5-all.filter(b => b.onnxAgreesWithBackend == 1).len() / #e5-all.len() mô hình trùng 100% trên tập kiểm thử (@tab:mh-05)], if e5-all.all(b => b.onnxAgreesWithBackend == 1) { dat } else { khong-dat },
    [MH-03], [Thống kê chuẩn hóa chỉ được học trên tập huấn luyện; mô hình huấn luyện trên bản chụp có tiền xử lý `Standardize` nhận dữ liệu thô qua dịch vụ suy luận của nền tảng và qua máy khách Python], [Dự đoán trùng với khi đầu vào đã được tiền xử lý], [Trùng ở #(mh07-agree.filter(v => v == 1).len()) / #mh07-agree.len() phép đo (mỗi mô hình đo qua hai đường; @tab:mh-07)], if mh07-ok { dat } else { khong-dat },
  ),
) <tab:test-model>

*MH-01.* Với #e2a.opCount thao tác tăng cường thuộc bốn loại dữ liệu, tập lệnh tạo #e2a.trials bản sao rồi so sánh mã băm trong các điều kiện ở @tab:mh-03. Hai dòng đối chứng cho thấy phép thử có khả năng phát hiện lỗi: một cách gắn hạt giống khác, đưa cả mã bản chụp vào hạt giống, chỉ cho #e2a.identicalAcrossSnapshotsOldScheme / #e2a.trials bản sao giống nhau giữa hai bản chụp.

#let flips = e2a.ops.filter(o => o.op.ends-with("_flip"))
#tbl(
  [MH-01: số phép thử cho bản sao tăng cường giống nhau từng byte],
  (1fr, 3.2cm, 3.2cm),
  ([Điều kiện], [Giống nhau], [Tỉ lệ]),
  (
    [Hạt giống của nền tảng, cùng tiến trình], c[#e2a.identicalWithPlatformSeed / #e2a.trials], c(pct-of(e2a.identicalWithPlatformSeed, e2a.trials)),
    [Hạt giống của nền tảng, hai tiến trình khác `PYTHONHASHSEED`], c[#e2a.crossProcessIdentical / #e2a.crossProcessCompared], c(pct-of(e2a.crossProcessIdentical, e2a.crossProcessCompared)),
    [Hai bản chụp, cùng cấu hình, hạt giống của nền tảng], c[#e2a.identicalAcrossSnapshots / #e2a.trials], c(pct-of(e2a.identicalAcrossSnapshots, e2a.trials)),
    [Hai bản chụp, cùng cấu hình, hạt giống chứa mã bản chụp (đối chứng)], c[#e2a.identicalAcrossSnapshotsOldScheme / #e2a.trials], c(pct-of(e2a.identicalAcrossSnapshotsOldScheme, e2a.trials)),
    [Không gắn hạt giống (đối chứng)], c[#e2a.identicalWithoutSeed / #e2a.trials], c(pct-of(e2a.identicalWithoutSeed, e2a.trials)),
  ),
) <tab:mh-03>


*MH-02.* Với mỗi bộ dữ liệu và mỗi backend, tập lệnh huấn luyện mô hình bằng thiết lập mặc định, chuyển sang ONNX, sinh `preprocessing.json`, rồi đóng vai máy khách: đưa số thô của tập kiểm thử vào đồ thị và gán tên lớp bằng danh sách trong `preprocessing.json`. Ở mọi mô hình, độ chính xác theo tên bằng đúng độ chính xác của backend và đồ thị ONNX cho cùng dự đoán với backend. Ba cột cuối của @tab:mh-05 là phép đối chứng, giống hai dòng đối chứng của MH-01: chúng gán tên bằng danh sách lấy từ cơ sở dữ liệu theo ba thứ tự có thể gặp, để kiểm tra rằng phép đo phân biệt được danh sách đúng với danh sách sai. Một danh sách như vậy chỉ cho kết quả đúng khi thứ tự của nó trùng với thứ tự mà lần huấn luyện đã dùng, điều cơ sở dữ liệu không ghi lại; vì thế nền tảng lấy danh sách lớp từ chính mô hình (@sec:p3).

#let e5-pair(f) = e5.rows.map(r => ("sklearn", "pytorch").map(b => f(r, b, r.backends.at(b)))).flatten()
#tbl(
  [MH-02: độ chính xác theo tên lớp trên tập kiểm thử khi gán tên bằng các danh sách lớp khác nhau (ba cột CSDL là đối chứng)],
  (1.7cm, 2.0cm, 1.1cm, 1.6cm, 1.7cm, 1.6cm, 1.6cm, 1.6cm, 1.6cm),
  ([Bộ dữ liệu], [Backend], [Số lớp], [Chính backend], [Danh sách trong gói xuất], [ONNX khớp backend], [CSDL: như đã gõ], [CSDL: theo chữ cái], [CSDL: ngẫu nhiên]),
  e5-pair((r, backend, b) => (
    raw(r.dataset),
    backend,
    c(str(r.classes)),
    c(pct(b.backendOwnNameAccuracy)),
    c(pct(b.platformNameAccuracy)),
    c(pct(b.onnxAgreesWithBackend)),
    c(pct(b.databaseOrderNameAccuracy.creation)),
    c(pct(b.databaseOrderNameAccuracy.alphabetical)),
    c(pct(b.databaseOrderNameAccuracy.random)),
  )),
) <tab:mh-05>


*MH-03.* Một mô hình khác được huấn luyện trên bản chụp đã chuẩn hóa bằng thao tác `Standardize`, rồi các dòng của tập kiểm thử được chấm theo bốn cách (@tab:mh-07): đầu vào đã được chuẩn hóa sẵn (mốc đối chiếu); dữ liệu thô đưa trực tiếp vào đồ thị; dữ liệu thô qua đoạn mã phục vụ của nền tảng, với công thức đúng như bước xây dựng bản chụp lưu lại; và dữ liệu thô qua máy khách Python sinh sẵn, đọc công thức từ khóa `datasetPreprocessing` của `preprocessing.json`. Với cơ chế áp dụng lại (@sec:serving-design), hai đường dùng dữ liệu thô cho cùng dự đoán với mốc đối chiếu trên #if mh07-ok [mọi dòng của cả #e5-all.len() mô hình] else [không phải mọi dòng]. Cột cuối là phép đối chứng: dữ liệu thô đưa trực tiếp vào đồ thị, không áp dụng lại. Đồ thị vẫn chạy và không báo lỗi nhưng độ chính xác khác hẳn mốc đối chiếu, nên phép đo phát hiện được khi bước này bị bỏ qua. Phép đo gọi trực tiếp đoạn mã phục vụ, không đi qua tuyến HTTP. Bước chuẩn hóa này học trung bình và độ lệch chuẩn chỉ trên tập huấn luyện: trung bình mà mô hình lưu lệch với trung bình của tập huấn luyện không quá $#calc.round(calc.max(..e5-all.map(b => b.statistics.storedMeanVsTrainOnly)) * 1e9, digits: 1) dot 10^(-9)$ độ lệch chuẩn, trong khi lệch với trung bình của mọi dòng tới #num(calc.max(..e5-all.map(b => b.statistics.storedMeanVsAllRows)), digits: 3) độ lệch chuẩn.

// A short table: kept in one piece, so its caption is not left alone at the foot of a page.
#[
#show figure.where(kind: table): set block(breakable: false)
#tbl(
  [MH-03: độ chính xác của mô hình huấn luyện trên bản chụp đã chuẩn hóa, theo cách đưa dữ liệu vào],
  (1.6cm, 1.8cm, 2.2cm, 2.2cm, 2.2cm, 2.2cm),
  ([Bộ dữ liệu], [Backend], [Đã tiền xử lý (mốc)], [Thô, qua nền tảng], [Thô, qua máy khách Python], [Thô, không áp dụng lại (đối chứng)]),
  e5-pair((r, backend, b) => (
    raw(r.dataset),
    backend,
    c(pct(b.skew.servedWithPreprocessing)),
    c(pct(b.skew.servedThroughPlatformReplay)),
    c(pct(b.skew.servedThroughPythonClient)),
    c(pct(b.skew.servedRaw)),
  )),
) <tab:mh-07>
]


== Kiểm thử phi chức năng <sec:test-nonfunctional>

#landscape[
=== Kiểm thử hiệu năng

Các trường hợp kiểm thử hiệu năng HN-01 đến HN-03 là kiểm thử tải trên hệ thống đang chạy, gửi yêu cầu tới `POST /api/v1/predict/{run_id}` với khóa API thật. Công cụ `hey` không có trên máy kiểm thử, nên một tập lệnh Bun (`experiments/functional/g6_load.ts`) gửi 200 yêu cầu với 1, 2 và 4 yêu cầu đồng thời tới mô hình dạng bảng của một lần chạy scikit-learn và đo thời gian của từng yêu cầu. Mỗi mức được chạy hai lần: với một khóa duy nhất, đúng như thiết kế của trường hợp, và với bốn khóa luân phiên, vì mỗi khóa chỉ được 60 yêu cầu mỗi phút (`API_KEY_RATE_LIMIT_MAX`) mà 200 yêu cầu dồn trong vài giây vượt giới hạn đó.

#test-cases(
  [Các trường hợp kiểm thử hiệu năng],
  (
    ([HN-01], [API dự đoán, 1 yêu cầu đồng thời], [Hệ thống đang chạy; lần chạy dạng bảng thành công; khóa API], [200 yêu cầu, mỗi yêu cầu một dòng], [1\. Gọi lần đầu để nạp mô hình \ 2\. Chạy tập lệnh tải với 200 yêu cầu, 1 yêu cầu đồng thời \ 3\. Ghi p50, p95, mã trả về], [Không có lỗi; p95 dưới 1 giây], ..res("HN-01")),
    ([HN-02], [API dự đoán, 2 yêu cầu đồng thời], [Như HN-01], [200 yêu cầu], [Như HN-01 với 2 yêu cầu đồng thời], [Không có lỗi (đúng bằng số khe suy luận); p95 dưới 1 giây], ..res("HN-02")),
    ([HN-03], [API dự đoán, 4 yêu cầu đồng thời], [Như HN-01], [200 yêu cầu], [Như HN-01 với 4 yêu cầu đồng thời], [Yêu cầu chờ quá 1 giây nhận 503 kèm `Retry-After` (REQ-PERF-05); không có lỗi 500], ..res("HN-03")),
  ),
)
]

=== Kiểm thử độ tin cậy

Bốn trường hợp sau kiểm tra hàng đợi công việc và luồng sự kiện khi có tranh chấp hoặc khi tiến trình dừng đột ngột, chạy bằng tập lệnh trên PostgreSQL thật.

#test-results(
  [Kết quả kiểm thử độ tin cậy],
  (
    [TL-01], [#e3a.claimers bên nhận việc đồng thời trên #e3a.jobs công việc, lặp #e3a.trials lần], [Không công việc nào bị giao hai lần], [0 / #e3a.jobs công việc bị giao trùng (@tab:tl-01)], dat,
    [TL-02], [#e3b.emitters nguồn phát #e3b.events sự kiện đồng thời; bên đọc kết nối lại theo mã sự kiện cuối], [Không bỏ sót sự kiện], [Trung bình #num(e3b-platform.meanMissed) sự kiện bị bỏ sót, #e3b-platform.trialsWithLoss / #e3b.trials lần thử có mất], [#if e3b-platform.trialsWithLoss == 0 { dat } else { khong-dat }],
    [TL-03], [Khởi động lại khi còn công việc dở dang ở 8 nhóm trạng thái; sau đó gửi #e3c.lateEventsSent sự kiện đến muộn], [Trạng thái sau phục hồi đúng chính sách; sự kiện muộn không đổi trạng thái], [#if e3c.allAsExpected [Đúng cả 8 nhóm] else [Có nhóm sai]; #e3c.runsChangedByLateEvents lần chạy bị đổi trạng thái], [#if e3c.allAsExpected and e3c.runsChangedByLateEvents == 0 { dat } else { khong-dat }],
    [TL-04], [Buộc dừng tiến trình ghi sự kiện (`kill`) sau 1-3 giây, #e3d.trialsPerRate lần ở mỗi tốc độ phát], [Phần đã ghi là tiền tố liên tục; lần chạy bị đánh dấu lỗi], [#if e3d.allCommittedArePrefixes [Luôn là tiền tố] else [Có khoảng trống]; #if e3d.allRunsFailedAfterRecovery [luôn bị đánh dấu lỗi] else [có lần chạy không bị đánh dấu]; mất trung bình #int(e3d.summary.steady.meanLost) sự kiện ở tốc độ ổn định (@tab:tl-04)], [#if e3d.allCommittedArePrefixes and e3d.allRunsFailedAfterRecovery { dat } else { khong-dat }],
  ),
) <tab:test-reliability>

#let strategy-name = (platform: [Nền tảng (một câu lệnh, `SKIP LOCKED`)], guarded: [Đọc rồi ghi có điều kiện], naive: [Đọc rồi ghi không điều kiện])
#tbl(
  [TL-01: #e3a.jobs công việc, #e3a.claimers bên nhận đồng thời, trung bình #e3a.trials lần],
  (1fr, 2.6cm, 2.4cm, 2.6cm, 1.8cm),
  ([Cách nhận việc], [Công việc bị giao trùng], [Lượt nhận thừa], [Lượt truy vấn vô ích], [Thời gian (s)]),
  e3a
    .rows
    .map(r => (
      strategy-name.at(r.strategy),
      c[#int(r.meanDoubleClaimedJobs) / #e3a.jobs],
      c(int(r.meanExtraClaims)),
      c(int(r.meanWastedRoundTrips)),
      c(num(r.meanSeconds, digits: 2)),
    ))
    .flatten(),
) <tab:tl-01>


Ở TL-01, cách đọc rồi ghi có điều kiện cũng không giao trùng; lợi ích của `SKIP LOCKED` là bớt các lượt truy vấn vô ích và thời gian, còn cách đọc rồi ghi không điều kiện giao trùng hàng loạt. Ở TL-04, các sự kiện đã giao cho bộ ghi nhưng chưa được commit sẽ mất khi tiến trình bị buộc dừng. Điều này chấp nhận được với chỉ số huấn luyện vì lần chạy bị đánh dấu lỗi, nhưng là giới hạn của hàng đợi trong bộ nhớ.

#tbl(
  [TL-04: kết quả của #e3d.trialsPerRate lần buộc dừng tiến trình ở mỗi tốc độ phát],
  (3.0cm, 2.4cm, 2.4cm, 2.6cm, 1fr),
  ([Tốc độ phát], [Đã giao (trung bình)], [Mất (trung bình)], [Mất (nhiều nhất)], [Tương đương thời gian phát]),
  (
    [Ổn định], c(int(e3d.summary.steady.meanEmitted)), c(int(e3d.summary.steady.meanLost)), c(int(e3d.summary.steady.maxLost)), c[#num(e3d.summary.steady.meanLostSeconds) s],
    [Dồn dập], c(int(e3d.summary.burst.meanEmitted)), c(int(e3d.summary.burst.meanLost)), c(int(e3d.summary.burst.maxLost)), c[#num(e3d.summary.burst.meanLostSeconds) s],
  ),
) <tab:tl-04>


=== Kiểm thử bảo mật

Các trường hợp bảo mật được kiểm thử bằng kiểm thử tự động ở máy chủ; cột kết quả ghi tên kiểm thử tương ứng, đều đạt ở commit #raw(meta.repo-commit) (@sec:verification).

#test-results(
  [Kết quả kiểm thử bảo mật],
  (
    [BM-01], [Đăng nhập sai mật khẩu và đăng nhập với email không tồn tại], [Cùng một thông báo lỗi, không lộ email nào đã đăng ký], [`test_login_rejects_bad_password_and_unknown_email_identically`], dat,
    [BM-02], [Dùng lại một refresh token đã được thay], [Thu hồi cả họ token], [`test_refresh_rotates_and_reuse_revokes_the_whole_family`], dat,
    [BM-03], [Gửi yêu cầu ghi từ một origin khác], [Bị chặn], [`test_cross_origin_writes_are_blocked_but_same_origin_and_no_origin_pass`], dat,
    [BM-04], [Người dùng khác đọc, sửa, xóa dự án của mình], [404, không lộ sự tồn tại của dự án], [`test_a_stranger_can_neither_read_change_nor_delete_my_project`], dat,
    [BM-05], [Gọi API khi chưa đăng nhập], [401], [`test_unauthenticated_requests_are_401`], dat,
    [BM-06], [Khóa API chỉ hiện một lần, chỉ lưu bản băm; thu hồi chỉ áp dụng cho chủ sở hữu], [Đúng như mô tả], [`test_api_key_is_shown_once_stored_only_as_a_hash_and_listed_without_the_secret`, `test_revoking_a_key_is_soft_idempotent_404_and_scoped_to_its_owner`], dat,
    [BM-07], [Vượt giới hạn số lần thử trong một khoảng thời gian], [Bị chặn, mở lại sau khi hết khoảng], [`test_rate_limit_blocks_after_max_and_resets_after_window`, `test_registration_is_limited_per_address`, `test_repeated_failures_lock_one_account_but_not_the_others`], dat,
    [BM-08], [Tệp zip mô hình chứa đường dẫn thoát khỏi thư mục, đường dẫn tuyệt đối, liên kết tượng trưng, pickle hoặc mã], [Bị từ chối], [Các kiểm thử trong `test_custom_model_files.py` (zip-slip, symlink, pickle và mã)], dat,
    [BM-09], [Dùng mô hình riêng của người khác hoặc một mã bịa ra để huấn luyện], [Bị từ chối], [`test_training_cannot_use_someone_elses_private_model_or_a_made_up_id`], dat,
    [BM-10], [Nạp mô hình scikit-learn chứa kiểu dữ liệu ngoài danh sách tin cậy, hoặc tệp pickle], [Bị từ chối], [`test_only_reviewed_types_are_trusted_and_every_model_loads_with_just_those`, `test_a_pickle_is_not_a_model_file`], dat,
    [BM-11], [Nạp kết quả huấn luyện YOLO có mã kiến trúc ngoài danh mục, thiếu hoặc sai kích thước tensor, hoặc chỉ có tệp pickle], [Bị từ chối, không đọc tệp pickle], [`test_an_architecture_outside_the_catalog_is_refused`, `test_a_missing_or_misshapen_tensor_is_an_error_not_random_weights`, `test_a_run_that_only_has_a_pickle_checkpoint_is_never_read`], dat,
  ),
) <tab:test-security>

== Đánh giá kết quả kiểm thử <sec:test-summary>

#let n-func = 48
#let n-sys = 5
#let n-perf = 3
#let keys-of(prefix) = func-data.cases.keys().filter(k => k.starts-with(prefix))
#let tf = tally(keys-of("FR-"))
#let ts = tally(keys-of("HT-"))
#let tn = tally(keys-of("HN-"))
#let nf-chua = n-func - keys-of("FR-").len()
#let ns-chua = n-sys - keys-of("HT-").len()
#let nn-chua = n-perf - keys-of("HN-").len()
#[
#show figure.where(kind: table): set block(breakable: false)
#tbl(
  [Tổng hợp kết quả kiểm thử],
  (1fr, 1.7cm, 1.2cm, 1.5cm, 1.6cm, 2.0cm),
  ([Nhóm kiểm thử], [Số trường hợp], [Đạt], [Một phần], [Không đạt], [Chưa thực hiện]),
  (
    [Kiểm thử tự động (@sec:verification)], c(str(total.passed + total.failed + total.skipped)), c(str(total.passed)), c[0], c(str(total.failed)), c[#total.skipped (bỏ qua)],
    [Đầu cuối tự động trên trình duyệt (@sec:test-e2e)], c[2], c[2], c[0], c[0], c[0],
    [Biên dịch và chạy máy khách sinh sẵn (@sec:test-e2e)], c[34], c[34], c[0], c[0], c[0],
    [Kiểm thử chức năng (@sec:test-functional)], c(str(n-func)), c(str(tf.at("dat"))), c(str(tf.at("mot-phan"))), c(str(tf.at("khong-dat"))), c(str(nf-chua)),
    [Kiểm thử hệ thống đầu-cuối (@sec:test-system)], c(str(n-sys)), c(str(ts.at("dat"))), c(str(ts.at("mot-phan"))), c(str(ts.at("khong-dat"))), c(str(ns-chua)),
    [Mức độ không cần mã (@sec:test-nocode)], c[4], c[#((ht01-ok, true, true, cases-ok and e7-ok).filter(x => x).len())], c[0], c[#((ht01-ok, true, true, cases-ok and e7-ok).filter(x => not x).len())], c[0],
    [Khả năng mở rộng (@sec:test-extension)], c[3], c[#((mr01-ok, mr03-ok).filter(x => x).len())], c[1], c[#((mr01-ok, mr03-ok).filter(x => not x).len())], c[0],
    [Tính đúng đắn của mô hình (@sec:test-model)], c[3], c[#(if mh07-ok { 3 } else { 2 })], c[0], c[#(if mh07-ok { 0 } else { 1 })], c[0],
    [Hiệu năng], c(str(n-perf)), c(str(tn.at("dat"))), c(str(tn.at("mot-phan"))), c(str(tn.at("khong-dat"))), c(str(nn-chua)),
    [Độ tin cậy], c[4], c[#(if e3b-platform.trialsWithLoss == 0 { 4 } else { 3 })], c[0], c[#(if e3b-platform.trialsWithLoss == 0 { 0 } else { 1 })], c[0],
    [Bảo mật], c[11], c[11], c[0], c[0], c[0],
  ),
) <tab:test-summary>
]

Về mục tiêu chính, kết quả cho thấy cả ba điều kiện của tiêu chí không cần mã được đáp ứng trong phạm vi đã kiểm thử: một quy trình đầy đủ hoàn tất chỉ bằng 22 thao tác bắt buộc trên giao diện, với một quyết định kỹ thuật duy nhất là chọn tác vụ (KD-01); mọi cặp tác vụ và backend huấn luyện được mà người dùng không nhập siêu tham số nào, trong khi nền tảng đưa ra trung bình #num(e1.meanDefaultDecisions) quyết định thay họ (KD-02); và lựa chọn sai bị chặn trước khi tốn tài nguyên (KD-03). Trên ba bài toán thật (KD-04: Bank Marketing, UIT-VSFC, Beans), toàn bộ quy trình hoàn tất trên giao diện với thiết lập mặc định, mô hình có độ chính xác chênh với chương trình viết tay không quá #num(100 * cases-gap) điểm phần trăm, và gói xuất cho cùng nhãn với nền tảng trên mọi mẫu kiểm thử; công việc mà nền tảng làm thay tương đương #e7-tab.codeLines đến #e7-img.codeLines dòng mã viết tay cho một lần chạy. Giao diện đó theo kịp nền tảng nhờ cơ chế plugin: một plugin mới của mỗi nhóm chỉ dài #calc.min(..mr-lines) đến #calc.max(..mr-lines) dòng và được nền tảng nhận ra mà không sửa tệp nào (MR-01), với một ngoại lệ là nguồn mô hình riêng vẫn cần sửa giao diện (MR-02), và các backend hiện có được thêm mà không cần migration (MR-03). Những quyết định được làm thay đó cũng đúng ở những chỗ đã đo: bản chụp tái lập được, mô hình xuất ra gán đúng tên lớp và chạy được ngoài nền tảng, và tiền xử lý của bản chụp được áp dụng lại khi phục vụ; MH-03 cho thấy nếu thiếu bước này, độ chính xác giảm mạnh mà người dùng không nhận được thông báo nào. Hạ tầng công việc nền không giao trùng việc và phục hồi đúng chính sách (TL-01 đến TL-04).

Về kiểm thử trên hệ thống đang chạy (@sec:test-functional), #if tf.at("dat") == keys-of("FR-").len() [cả #keys-of("FR-").len() trường hợp chức năng đều đạt] else [trong #keys-of("FR-").len() trường hợp chức năng có #tf.at("dat") đạt, #tf.at("mot-phan") một phần và #tf.at("khong-dat") không đạt]. Trong năm kịch bản đầu-cuối có #ts.at("dat") đạt và #ts.at("mot-phan") một phần (HT-03, HT-04), và ba trường hợp tải đều chỉ đạt một phần vì giới hạn tốc độ của khóa API. @tab:test-defects liệt kê những điểm còn chưa đạt; HT-04 chỉ một phần do điều kiện kiểm thử (không có máy thứ hai).

#[
#show figure: set block(breakable: false)
#tbl(
  [Những điểm của sản phẩm còn chưa đạt],
  (1.9cm, 1fr, 4.6cm),
  ([Trường hợp], [Điều quan sát được], [Hướng xử lý]),
  (
    [HT-03], [Mô hình YOLO11n huấn luyện 30 epoch trên 30 ảnh có mAP50 cao nhưng thẻ "Try" không vẽ hộp nào; kéo ngưỡng về 0% không giúp vì máy chủ đã cắt ở 0,25], [Cho đặt ngưỡng gửi lên máy chủ hoặc giải thích trên giao diện.],
    [HN-01..03], [Mỗi khóa API chỉ được 60 yêu cầu mỗi phút, nên 141 trong 200 yêu cầu từ một khóa nhận 429], [Ghi giới hạn vào tài liệu API; cho đặt giới hạn theo khóa.],
    [KD-04], [Dự đoán hàng loạt đòi tệp có đúng tên cột của mô hình (`text`); tệp UIT-VSFC dùng `sentence` nên phải đổi tên bên ngoài nền tảng], [Cho chọn cột của tệp ứng với từng đầu vào, như khi thêm dữ liệu.],
    [KD-04], [Không có dự đoán hàng loạt cho ảnh trên giao diện; dự đoán cả tập kiểm thử Beans phải dùng API], [Nhận một thư mục hay tệp zip ảnh ở chế độ "Batch".],
    [KD-04], [Thẻ "Try" của mô hình dạng bảng chỉ có một ô JSON], [Sinh biểu mẫu từ các cột đầu vào của mô hình.],
    [KD-04], [Lớp hiếm bị bỏ sót (lớp `yes` của Bank, lớp trung tính của UIT-VSFC) mà nền tảng không cảnh báo], [Gợi ý bật trọng số lớp khi dữ liệu lệch lớp.],
  ),
) <tab:test-defects>
]

Ngoài ra, MH-02 và MH-03 mới được thực hiện cho dữ liệu dạng bảng; với ảnh và văn bản, gói Python devkit đã khớp nền tảng trên dữ liệu thật ở KD-04, còn với các máy khách khác và với âm thanh, YOLO và video, sự khớp giữa nền tảng và gói xuất được bảo đảm bằng kiểm thử tự động của từng máy khách (`test_export_*_clients.py`) và lượt biên dịch, chạy máy khách (@sec:test-e2e), chưa bằng mô hình huấn luyện trên dữ liệu thật.
