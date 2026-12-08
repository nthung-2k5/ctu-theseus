// Diagrams of Chapter 4 (requirements). Each is a function so that a chapter file only says `#fig-usecase()`.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../../template/helpers.typ": *
#import "@preview/cetz:0.4.2"

#let _box(pos, body, name: none, fill: luma(246), stroke: 0.7pt, w: auto) = node(
  pos,
  align(center, text(size: 9.5pt, body)),
  name: name,
  fill: fill,
  stroke: stroke,
  shape: fletcher.shapes.rect,
  corner-radius: 4pt,
  inset: 7pt,
  width: w,
)

/// The runtime topology started by the Aspire AppHost: what talks to what.
#let fig-deployment() = figure(
  diagram(
    spacing: (0.85cm, 1.3cm),
    edge-stroke: 0.7pt,
    mark-scale: 85%,
    _box((0, 0), [Trình duyệt \ (người dùng)], name: <browser>, fill: rgb("#e6eefb")),
    _box((0, 2), [Chương trình \ bên thứ ba \ (khóa API)], name: <ext>, fill: rgb("#e6eefb")),
    _box((1, 1), [Proxy YARP \ `:8080`], name: <proxy>, fill: rgb("#fff4d6")),
    _box((2, 0), [Web \ React + Vite], name: <web>),
    _box((2, 2), [API (FastAPI) \ dispatcher + backend \ huấn luyện \ (một tiến trình, GPU)], name: <api>, fill: rgb("#e4f4e4")),
    _box((1, 4), [Máy huấn luyện \ từ xa (GPU)], name: <worker>, fill: rgb("#e4f4e4")),
    _box((3, 1), [PostgreSQL 18 \ (container)], name: <pg>, fill: rgb("#f0e6f8")),
    _box((3, 3), [RustFS (kho S3) \ (container)], name: <s3>, fill: rgb("#f0e6f8")),
    _box((2, 4), [Hugging Face Hub \ (bên ngoài)], name: <hub>, fill: luma(232)),
    _box((0, 3), [Bảng điều khiển \ Aspire], name: <dash>, fill: luma(232)),
    edge(<browser>, <proxy>, "->", label: text(size: 8pt)[HTTP], label-side: left),
    edge(<ext>, <proxy>, "->", label: text(size: 8pt)[`/api/v1/**`], label-side: right, label-pos: 0.78),
    edge(<proxy>, <web>, "->", label: text(size: 8pt)[`/`]),
    edge(<proxy>, <api>, "->", label: text(size: 8pt)[`/api/**`], label-side: left, label-pos: 0.45),
    edge(<api>, <pg>, "<->", label: text(size: 8pt)[asyncpg], label-side: right),
    edge(<api>, <s3>, "<->", label: text(size: 8pt)[S3 API], label-side: right),
    edge(<browser>, <s3>, "->", bend: -35deg, stroke: (dash: "dashed", thickness: 0.7pt), label: text(size: 8pt)[URL có chữ ký tạm thời], label-side: right, label-pos: 0.2),
    edge(<api>, <hub>, "->", label: text(size: 8pt)[HTTPS], label-side: right, label-pos: 0.7),
    edge(<worker>, <api>, "->", label: text(size: 8pt)[`/api/worker`], label-side: left),
    edge(<worker>, <s3>, "<->", stroke: (dash: "dashed", thickness: 0.7pt), label: text(size: 8pt)[S3 trực tiếp], label-side: right, label-pos: 0.7),
    edge(<api>, <dash>, "->", label: text(size: 8pt)[OTLP], label-side: left, label-pos: 0.8),
  ),
  caption: [Cấu trúc triển khai của hệ thống khi chạy bằng .NET Aspire.],
  kind: image,
  supplement: "Hình",
)

/// The system as one box and the parties outside it: what the problem statement needs, with no technology named.
#let fig-context() = figure(
  diagram(
    spacing: (0.8cm, 1.1cm),
    edge-stroke: 0.7pt,
    mark-scale: 85%,
    _box((1, 1), [*Nền tảng huấn luyện và \ triển khai mô hình*], name: <sys>, fill: rgb("#e4f4e4"), w: 4cm),
    _box((0, 0), [Người dùng \ (trình duyệt)], name: <user>, fill: rgb("#e6eefb")),
    _box((2, 0), [Quản trị viên \ (trình duyệt)], name: <admin>, fill: rgb("#e6eefb")),
    _box((0, 2), [Chương trình \ bên thứ ba \ (khóa API)], name: <ext>, fill: rgb("#e6eefb")),
    _box((2, 2), [Máy huấn luyện \ từ xa (GPU)], name: <worker>, fill: rgb("#e4f4e4")),
    _box((1, 3), [Kho mô hình \ Hugging Face Hub], name: <hub>, fill: luma(232)),
    _box((3, 1), [Ứng dụng của \ người dùng cuối \ (gói xuất)], name: <app>, fill: luma(232)),
    edge(<user>, <sys>, "<->", label: text(size: 8pt)[dữ liệu, cấu hình, \ kết quả], label-side: left),
    edge(<admin>, <sys>, "<->", label: text(size: 8pt)[quản trị], label-side: left),
    edge(<ext>, <sys>, "<->", label: text(size: 8pt)[dự đoán], label-side: right),
    edge(<worker>, <sys>, "<->", label: text(size: 8pt)[nhận việc, \ báo kết quả], label-side: right, label-pos: 0.4),
    edge(<sys>, <hub>, "->", label: text(size: 8pt)[tải mô hình], label-side: left),
    edge(<sys>, <app>, "->", stroke: (dash: "dashed", thickness: 0.7pt), label: text(size: 8pt)[tải gói về], label-side: left),
  ),
  caption: [Hệ thống và các bên tương tác với hệ thống.],
  kind: image,
  supplement: "Hình",
)

// -- Use-case diagrams (UML notation) ---------------------------------------------------------------
// Actors are stick figures (a non-human actor is a box marked «system»), use cases are ovals inside the system
// boundary, «include» and «extend» are dashed arrows, and the hollow-headed arrow is a generalisation.

#let _stick = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  circle((0, 1.0), radius: 0.16, stroke: 0.7pt)
  line((0, 0.84), (0, 0.42), stroke: 0.7pt)
  line((-0.28, 0.7), (0.28, 0.7), stroke: 0.7pt)
  line((0, 0.42), (-0.22, 0), stroke: 0.7pt)
  line((0, 0.42), (0.22, 0), stroke: 0.7pt)
})

#let _actor(pos, body, name) = node(
  pos,
  stack(dir: ttb, spacing: 3pt, align(center, _stick), align(center, text(size: 9pt, weight: "bold", body))),
  name: name,
  stroke: none,
  inset: 2pt,
)

#let _sys-actor(pos, body, name) = node(
  pos,
  align(center, text(size: 8.5pt)[«system» \ #text(weight: "bold", size: 9pt, body)]),
  name: name,
  fill: rgb("#e6eefb"),
  stroke: 0.8pt,
  shape: fletcher.shapes.rect,
  inset: 5pt,
)

#let _uc(pos, body, name, w: 5cm, fill: luma(248)) = node(
  pos,
  align(center, text(size: 9pt, body)),
  name: name,
  shape: fletcher.shapes.pill,
  stroke: 0.7pt,
  fill: fill,
  inset: 5pt,
  width: w,
)

/// An actor's association. It ends exactly at the use case's left tip, not at its centre: every left tip lines up,
/// so a line to a use case far above or below cannot cross the ones between. Fletcher does not trim a line to a
/// node at a relative point correctly, so that end is not snapped. `w` is the use case's width.
#let _assoc(a, b, w: 5cm) = edge(a, (rel: (-w / 2, 0pt), to: b), "-", snap-to: (auto, none))
/// «include» / «extend»: the label sits above the arrow, never on it, so it cannot hide the arrowhead. An «extend»
/// arrow points left (from the extension to its base), so "above" is its right-hand side.
#let _dep(a, b, kind) = edge(
  a,
  b,
  "->",
  stroke: (dash: "dashed", thickness: 0.6pt),
  label: text(size: 7.5pt)[«#kind»],
  label-side: if kind == "extend" { right } else { left },
  label-sep: 2pt,
  // Along the arrow: a diagonal arrow's label then stays beside it instead of reaching into the next use case.
  label-angle: auto,
)
#let _boundary(title, ..members) = (
  node(enclose: members.pos(), stroke: 0.8pt, fill: none, inset: 10pt, corner-radius: 3pt, snap: false),
)

/// The overall use-case diagram.
#let fig-usecase() = figure(
  {
    set par(justify: false, first-line-indent: 0pt)
    diagram(
      spacing: (1.6cm, 0.4cm),
      edge-stroke: 0.6pt,
      mark-scale: 80%,
      node((1.5, -1.2), text(size: 9.5pt, weight: "bold")[Hệ thống OmniTrain], name: <sys>, stroke: none),
      _actor((0, 0), [Khách], <guest>),
      _actor((0, 6.0), [Người dùng], <user>),
      _actor((0, 12.6), [Quản trị viên], <admin>),
      _sys-actor((0, 15.6), [Chương trình \ bên thứ ba], <ext>),
      _sys-actor((0, 17.2), [Máy huấn luyện \ từ xa], <worker>),
      _uc((1, 0), [Đăng ký, đăng nhập], <u1>),
      _uc((1, 1.2), [Quản lý dự án và lớp], <u2>),
      _uc((1, 2.4), [Tải lên và gán nhãn dữ liệu], <u3>),
      _uc((1, 3.6), [Tạo bản chụp dữ liệu], <u4>),
      _uc((1, 4.8), [Huấn luyện mô hình], <u5>),
      _uc((1, 6.0), [Theo dõi chỉ số, xem đánh giá], <u6>),
      _uc((1, 7.2), [Suy luận trên giao diện \ (một mẫu, tệp CSV)], <u7>),
      _uc((1, 8.4), [Xuất mô hình, devkit, ứng dụng], <u8>),
      _uc((1, 9.6), [Nhập mô hình riêng], <u9>),
      _uc((1, 10.8), [Quản lý khóa API, \ kết nối Hugging Face], <u10>),
      _uc((1, 12.0), [Quản lý người dùng], <u11>),
      _uc((1, 13.2), [Bật/tắt plugin, giám sát hàng đợi], <u12>),
      _uc((1, 14.4), [Quản lý máy huấn luyện từ xa], <u14>),
      _uc((1, 15.6), [Gọi API dự đoán bằng khóa API], <u13>),
      _uc((1, 17.2), [Nhận việc, báo chỉ số và kết quả], <u15>),
      _uc((2, 2.4), [Loại mẫu trùng theo mã băm], <x1>, w: 4.2cm, fill: luma(240)),
      _uc((2, 3.6), [Tiền xử lý, tăng cường dữ liệu], <x2>, w: 4.2cm, fill: luma(240)),
      _uc((2, 4.8), [Kiểm tra và biên dịch \ cấu hình trước khi xếp hàng], <x3>, w: 4.2cm, fill: luma(240)),
      _uc((2, 6.0), [Quét siêu tham số], <x4>, w: 4.2cm, fill: luma(240)),
      _uc((2, 8.4), [Tạo mẫu chuẩn để tự kiểm chứng], <x5>, w: 4.2cm, fill: luma(240)),
      _uc((2, 15.6), [Kiểm tra khóa API, \ giới hạn tốc độ], <x6>, w: 4.2cm, fill: luma(240)),
      .._boundary([], <sys>, <u1>, <u15>, <x1>, <x6>),
      _assoc(<guest>, <u1>),
      _assoc(<user>, <u2>), _assoc(<user>, <u3>), _assoc(<user>, <u4>), _assoc(<user>, <u5>),
      _assoc(<user>, <u6>), _assoc(<user>, <u7>), _assoc(<user>, <u8>), _assoc(<user>, <u9>),
      _assoc(<user>, <u10>),
      _assoc(<admin>, <u11>), _assoc(<admin>, <u12>), _assoc(<admin>, <u14>),
      edge(<admin>, <user>, "-|>"),
      _assoc(<ext>, <u13>),
      _assoc(<worker>, <u15>),
      _dep(<u3>, <x1>, "include"),
      _dep(<x2>, <u4>, "extend"),
      _dep(<u5>, <x3>, "include"),
      _dep(<x4>, <u5>, "extend"),
      _dep(<u8>, <x5>, "include"),
      _dep(<u13>, <x6>, "include"),
    )
  },
  caption: [Sơ đồ use case tổng quát của hệ thống (ký hiệu UML; mũi tên rỗng: Quản trị viên kế thừa mọi use case của Người dùng).],
  kind: image,
  supplement: "Hình",
)

/// Decomposition of the data use cases.
#let fig-usecase-data() = figure(
  {
    set par(justify: false, first-line-indent: 0pt)
    diagram(
      spacing: (1.6cm, 0.55cm),
      edge-stroke: 0.6pt,
      mark-scale: 80%,
      node((1.5, -1.2), text(size: 9.5pt, weight: "bold")[Quản lý dữ liệu], name: <sys>, stroke: none),
      _actor((0, 4.2), [Người dùng], <user>),
      _uc((1, 1.2), [Tải dữ liệu lên \ (tệp, văn bản, CSV)], <d1>),
      _uc((1, 2.4), [Quản lý lớp \ (thêm, đổi tên, gộp)], <d2>),
      _uc((1, 3.6), [Gán nhãn mẫu (lớp, giá trị, \ văn bản, thẻ từ, hộp bao)], <d3>),
      _uc((1, 4.8), [Thao tác hàng loạt \ (gán lớp, đổi tập, xóa)], <d4>),
      _uc((1, 6.0), [Xem phân bố lớp và \ báo cáo sức khỏe dữ liệu], <d5>),
      _uc((1, 7.2), [Tạo bản chụp dữ liệu], <d6>),
      _uc((2, 0), [Loại mẫu trùng theo mã băm], <e1>, w: 4.2cm, fill: luma(240)),
      _uc((2, 1.2), [Chia tập tự động], <e2>, w: 4.2cm, fill: luma(240)),
      _uc((2, 2.4), [Nhập bộ dữ liệu \ định dạng YOLO], <e3>, w: 4.2cm, fill: luma(240)),
      _uc((2, 6.6), [Tiền xử lý dữ liệu], <e4>, w: 4.2cm, fill: luma(240)),
      _uc((2, 7.8), [Tăng cường dữ liệu \ (chỉ tập huấn luyện)], <e5>, w: 4.2cm, fill: luma(240)),
      _uc((2, 9.0), [Xuất bộ dữ liệu \ từ bản chụp], <e6>, w: 4.2cm, fill: luma(240)),
      .._boundary([], <sys>, <d1>, <d6>, <e1>, <e5>, <e6>),
      _assoc(<user>, <d1>), _assoc(<user>, <d2>), _assoc(<user>, <d3>),
      _assoc(<user>, <d4>), _assoc(<user>, <d5>), _assoc(<user>, <d6>),
      _dep(<d1>, <e1>, "include"),
      _dep(<d1>, <e2>, "include"),
      _dep(<e3>, <d1>, "extend"),
      _dep(<e4>, <d6>, "extend"),
      _dep(<e5>, <d6>, "extend"),
      _dep(<e6>, <d6>, "extend"),
    )
  },
  caption: [Sơ đồ use case phân rã: nhóm quản lý dữ liệu.],
  kind: image,
  supplement: "Hình",
)

/// Decomposition of the training and deployment use cases.
#let fig-usecase-ml() = figure(
  {
    set par(justify: false, first-line-indent: 0pt)
    diagram(
      spacing: (1.6cm, 0.55cm),
      edge-stroke: 0.6pt,
      mark-scale: 80%,
      node((1.5, -1.8), text(size: 9.5pt, weight: "bold")[Huấn luyện và triển khai], name: <sys>, stroke: none),
      _actor((0, 3.0), [Người dùng], <user>),
      _sys-actor((0, 8.4), [Chương trình \ bên thứ ba], <ext>),
      _uc((1, 0), [Huấn luyện mô hình], <m1>),
      _uc((1, 1.2), [Theo dõi tiến độ trực tiếp], <m2>),
      _uc((1, 2.4), [Hủy lần chạy], <m3>),
      _uc((1, 3.6), [Xem đánh giá, \ so sánh các lần chạy], <m4>),
      _uc((1, 4.8), [Thử mô hình trên giao diện], <m5>),
      _uc((1, 6.0), [Dự đoán hàng loạt từ tệp CSV], <m6>),
      _uc((1, 7.2), [Xuất mô hình], <m7>),
      _uc((1, 8.4), [Gọi API dự đoán], <m8>),
      _uc((2, -0.6), [Kiểm tra và biên dịch \ cấu hình], <n1>, w: 4.2cm, fill: luma(240)),
      _uc((2, 0.6), [Quét siêu tham số], <n2>, w: 4.2cm, fill: luma(240)),
      _uc((2, 1.8), [Dùng mô hình riêng], <n3>, w: 4.2cm, fill: luma(240)),
      _uc((2, 7.2), [Tạo mẫu chuẩn \ để tự kiểm chứng], <n4>, w: 4.2cm, fill: luma(240)),
      _uc((2, 8.4), [Kiểm tra khóa API, \ giới hạn tốc độ], <n5>, w: 4.2cm, fill: luma(240)),
      .._boundary([], <sys>, <m1>, <m8>, <n1>, <n5>),
      _assoc(<user>, <m1>), _assoc(<user>, <m2>), _assoc(<user>, <m3>), _assoc(<user>, <m4>),
      _assoc(<user>, <m5>), _assoc(<user>, <m6>), _assoc(<user>, <m7>),
      _assoc(<ext>, <m8>),
      _dep(<m1>, <n1>, "include"),
      _dep(<n2>, <m1>, "extend"),
      _dep(<n3>, <m1>, "extend"),
      _dep(<m7>, <n4>, "include"),
      _dep(<m8>, <n5>, "include"),
    )
  },
  caption: [Sơ đồ use case phân rã: nhóm huấn luyện và triển khai mô hình.],
  kind: image,
  supplement: "Hình",
)

/// The user's workflow on the platform as a UML activity diagram.
#let fig-process() = figure(
  {
    set par(justify: false, first-line-indent: 0pt)
    let act(pos, body, name) = node(
      pos,
      align(center, text(size: 9pt, body)),
      name: name,
      shape: fletcher.shapes.rect,
      corner-radius: 6pt,
      stroke: 0.7pt,
      fill: luma(248),
      inset: 6pt,
      width: 2.6cm,
    )
    diagram(
      spacing: (0.7cm, 1.1cm),
      edge-stroke: 0.6pt,
      mark-scale: 80%,
      node((0, 0), [], name: <start>, shape: fletcher.shapes.circle, fill: black, stroke: none, inset: 4pt),
      act((1, 0), [Tạo dự án, \ chọn tác vụ], <p1>),
      act((2, 0), [Tải lên dữ liệu \ vào bản nháp], <p2>),
      act((3, 0), [Gán nhãn, \ chia tập], <p3>),
      act((4, 0), [Tạo bản chụp (tiền xử lý, tăng cường)], <p4>),
      act((4, 1), [Huấn luyện \ mô hình], <p5>),
      act((3, 1), [Đánh giá trên \ tập kiểm thử], <p6>),
      node((2, 1), text(size: 8.5pt)[Kết quả \ đạt?], name: <dec>, shape: fletcher.shapes.diamond, stroke: 0.7pt, fill: rgb("#fff4d6"), inset: 6pt),
      act((1, 1), [Phục vụ trên nền tảng (thử, API dự đoán)], <p7>),
      act((1, 2), [Xuất gói mô hình \ (ONNX, devkit, ứng dụng)], <p8>),
      node((0, 1.5), [], name: <end>, shape: fletcher.shapes.circle, fill: black, stroke: 0.7pt, inset: 3.5pt, extrude: (0, 2.5)),
      edge(<start>, <p1>, "->"),
      edge(<p1>, <p2>, "->"),
      edge(<p2>, <p3>, "->"),
      edge(<p3>, <p4>, "->"),
      edge(<p4>, <p5>, "->"),
      edge(<p5>, <p6>, "->"),
      edge(<p6>, <dec>, "->"),
      edge(<dec>, <p3>, "->", label: text(size: 8pt)[chưa đạt], label-side: right),
      edge(<dec>, <p7>, "->", label: text(size: 8pt)[đạt], label-side: left),
      edge(<dec>, <p8>, "->", label: text(size: 8pt)[đạt], label-side: left, label-sep: 0pt),
      edge(<p7>, <end>, "->"),
      edge(<p8>, <end>, "->"),
    )
  },
  caption: [Quy trình nghiệp vụ của người dùng trên OmniTrain (sơ đồ hoạt động UML).],
  kind: image,
  supplement: "Hình",
)
