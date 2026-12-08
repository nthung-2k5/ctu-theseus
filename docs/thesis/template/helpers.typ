// Small building blocks shared by every chapter: highlighted TODO markers, screenshot placeholders, requirement
// and test-case tables, and the two diagram kinds Typst has no package for (sequence and state diagrams).

#import "@preview/cetz:0.4.2"
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../assets/screens/index.typ": shots

// -- Things the author still has to supply -------------------------------------------------------

/// A visible marker for a value the tooling could not know (a name, a measurement, a screenshot).
#let todo(body) = highlight(fill: rgb("#fff3a8"), extent: 1pt)[⟦TODO: #body⟧]

/// A picture slot for a screen capture. Put the image at `assets/screens/<key>.png` and add the key to
/// `assets/screens/index.typ`; until then the slot renders as a clearly marked placeholder that keeps its place
/// in the layout, so the page count and the list of figures are already right.
#let screenshot(key, caption, height: 7cm) = {
  figure(
    if key in shots {
      // A tall capture is scaled down to fit `max-height`, so one screenshot never takes a page.
      layout(size => {
        let path = "../assets/screens/" + shots.at(key)
        let wide = image(path, width: size.width)
        if measure(wide).height > 9.5cm { align(center, image(path, height: 9.5cm)) } else { wide }
      })
    } else {
      rect(
        width: 100%,
        height: height,
        stroke: (paint: luma(120), thickness: 0.8pt, dash: "dashed"),
        fill: luma(246),
      )[
        #set align(center + horizon)
        #set par(first-line-indent: 0pt)
        #text(size: 11pt, fill: luma(90))[Chèn ảnh chụp màn hình \ #raw(key + ".png")]
      ]
    },
    caption: caption,
    kind: image,
    supplement: "Hình",
  )
}

// -- Tables ------------------------------------------------------------------------------------------

/// A captioned table with a header row. `cols` is the column spec, `head` the header cells, `rows` a flat array of
/// cells (row-major). Wrapping keeps the call sites short.
#let tbl(caption, cols, head, rows, ..args) = figure(
  table(
    columns: cols,
    table.header(..head),
    ..rows,
    ..args,
  ),
  caption: caption,
  kind: table,
  supplement: "Bảng",
)

/// A requirement block: tag, description, priority.
#let req(tag, body) = block(breakable: false, above: 0.8em, below: 0.4em, [
  #set par(first-line-indent: 0pt)
  #strong[#tag:] #body
])

/// `key: value` two-column table without a header row (a feature's description, a test case).
#let kv(caption: none, rows) = {
  let cells = rows.map(r => (table.cell(fill: luma(240), strong(r.at(0))), r.at(1))).flatten()
  let t = table(
    columns: (3.4cm, 1fr),
    align: (left + top, left + top),
    stroke: 0.5pt + luma(60),
    ..cells,
  )
  if caption == none { t } else { figure(t, caption: caption, kind: table, supplement: "Bảng") }
}

// -- Diagrams -----------------------------------------------------------------------------------------

/// A UML-style sequence diagram. `parts` is an array of participant names; `msgs` is an array of
/// `(from, to, label)` or `(from, to, label, kind)` where `from`/`to` are indices into `parts` and kind is
/// "call" (default, solid), "return" (dashed) or "note" (a box spanning from..to, `label` inside).
#let sequence(parts, msgs, step: none, row: 1.05) = {
  set par(justify: false, first-line-indent: 0pt)
  let n = parts.len()
  let w = 15.0 // text width in cm
  let dx = if step == none { w / n } else { step }
  let total-h = msgs.len() * row + 1.6
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    let x(i) = dx * (i + 0.5)
    // Lifelines and the participant boxes at the top.
    for (i, p) in parts.enumerate() {
      line((x(i), -0.9), (x(i), -total-h), stroke: (paint: luma(150), dash: "dashed", thickness: 0.6pt))
      content(
        (x(i), -0.4),
        box(
          width: dx * 1cm - 0.25cm,
          inset: 3pt,
          stroke: 0.6pt,
          fill: luma(240),
          radius: 2pt,
          align(center, text(size: 9.5pt, weight: "bold", p)),
        ),
      )
    }
    for (k, m) in msgs.enumerate() {
      let y = -1.0 - (k + 0.6) * row
      let kind = if m.len() > 3 { m.at(3) } else { "call" }
      let (a, b, label) = (m.at(0), m.at(1), m.at(2))
      if kind == "note" {
        let x0 = x(calc.min(a, b)) - dx * 0.42
        let x1 = x(calc.max(a, b)) + dx * 0.42
        rect((x0, y - 0.3), (x1, y + 0.3), fill: rgb("#fff9db"), stroke: 0.5pt + luma(150))
        content(((x0 + x1) / 2, y), text(size: 9pt, label))
      } else if a == b {
        // A message to self: a small loop on the right of the lifeline.
        line(
          (x(a), y + 0.15),
          (x(a) + 0.7, y + 0.15),
          (x(a) + 0.7, y - 0.25),
          (x(a), y - 0.25),
          mark: (end: ">", fill: black),
          stroke: 0.7pt,
        )
        content((x(a) + 0.8, y - 0.05), anchor: "west", box(fill: white, inset: 1.5pt, text(size: 9pt, label)))
      } else {
        let st = if kind == "return" { (dash: "dashed", thickness: 0.7pt) } else { 0.7pt }
        line((x(a), y), (x(b), y), mark: (end: ">", fill: if kind == "return" { none } else { black }), stroke: st)
        content(
          ((x(a) + x(b)) / 2, y + 0.3),
          box(fill: white, inset: 1.5pt, text(size: 9pt, label)),
        )
      }
    }
  })
}

/// A state machine: `states` is an array of `(id, label, (col, row))` (+ optional `"final"`/`"fail"` marker as 4th)
/// and `trans` is an array of `(from, to, label)` or `(from, to, label, "curve")` giving `edge` bend.
#let states(states, trans, spacing: (3.6cm, 1.9cm), width: 100%) = {
  set par(justify: false, first-line-indent: 0pt)
  let colour(kind) = if kind == "fail" { rgb("#fde4e1") } else if kind == "final" { rgb("#e4f4e4") } else if (
    kind == "start"
  ) { rgb("#e6eefb") } else { luma(246) }
  align(center, diagram(
    spacing: spacing,
    node-stroke: 0.7pt,
    node-corner-radius: 5pt,
    edge-stroke: 0.7pt,
    mark-scale: 90%,
    ..states.map(s => node(
      s.at(2),
      text(size: 10pt, s.at(1)),
      shape: fletcher.shapes.rect,
      name: label(s.at(0)),
      fill: colour(if s.len() > 3 { s.at(3) } else { none }),
      inset: 7pt,
    )),
    ..trans.map(t => edge(
      label(t.at(0)),
      label(t.at(1)),
      "->",
      label: text(size: 8.5pt, t.at(2)),
      label-side: if t.len() > 4 { t.at(4) } else { left },
      bend: if t.len() > 3 and t.at(3) != none { t.at(3) } else { 0deg },
      // Optional sixth item: where along the arrow the label sits (0.5, the middle, by default).
      label-pos: if t.len() > 5 { t.at(5) } else { 0.5 },
      label-sep: 2pt,
    )),
  ))
}

/// A small helper for a database table in an ER diagram: bold name, then one line per column.
#let er-table(name, cols) = {
  set text(size: 8.5pt)
  set par(first-line-indent: 0pt, leading: 0.35em, justify: false)
  align(left, block(width: 3.5cm, [
    #align(center, strong(text(size: 9pt, name)))
    #v(-0.3em)
    #line(length: 100%, stroke: 0.5pt)
    #v(-0.2em)
    #cols.join(linebreak())
  ]))
}

// -- Function-design tables ("Thiết kế theo chức năng") ---------------------------------

/// "Các thành phần trong giao diện": `rows` is a flat array of cells, three per row (control type, default value,
/// note); the STT column is added automatically.
#let ui-table(caption, rows) = tbl(
  caption,
  (1cm, 4.2cm, 3.4cm, 1fr),
  ([STT], [Thành phần / loại điều khiển], [Giá trị mặc định], [Lưu ý]),
  rows.chunks(3).enumerate().map(((i, r)) => (str(i + 1), r.at(0), r.at(1), r.at(2))).flatten(),
)

/// "Dữ liệu được sử dụng": rows are `(table, "TSXQ")` where each letter present means the function does that
/// (T = thêm, S = sửa, X = xóa, Q = truy vấn).
#let data-used(caption, rows) = tbl(
  caption,
  (1cm, 1fr, 1.5cm, 1.5cm, 1.5cm, 2cm),
  ([STT], [Bảng / cấu trúc dữ liệu], [Thêm], [Sửa], [Xóa], [Truy vấn]),
  rows
    .enumerate()
    .map(((i, r)) => {
      let m(ch) = if r.at(1).contains(ch) { align(center)[✓] } else { align(center)[-] }
      (str(i + 1), r.at(0), m("T"), m("S"), m("X"), m("Q"))
    })
    .flatten(),
)

// -- Experiment reporting ------------------------------------------------------------------------------------

/// A horizontal bar for a value inside a table cell, followed by the number: makes a column readable at a glance.
#let hbar(value, max, label: none, width: 2.6cm, fill: luma(110)) = {
  let frac = if max == 0 { 0 } else { calc.min(1, calc.max(0, value / max)) }
  box(width: width, height: 0.7em, fill: luma(232), baseline: 0.05em, align(left, rect(
    width: frac * 100%,
    height: 100%,
    fill: fill,
    stroke: none,
  )))
  h(4pt)
  if label == none { str(calc.round(value, digits: 1)) } else { label }
}

/// Format a number with a decimal comma (Vietnamese convention) and a fixed number of digits.
/// Always exactly `digits` decimals, so a column of numbers lines up ("+0,10", not "+0,1").
#let num(x, digits: 1) = {
  let parts = str(calc.round(x, digits: digits)).split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  if digits > 0 { parts.at(0) + "," + frac + "0" * (digits - frac.len()) } else { parts.at(0) }
}

/// A count out of a total as a percentage with a decimal comma and no space before the sign: "97,2%".
#let pct-of(part, whole, digits: 1) = num(100 * part / whole, digits: digits) + "%"

// -- Use-case specification ("Đặc tả use case") ------------------------------------------------------

/// One use case in the faculty's layout: name and id, primary actor, necessity, summary, relationships, the normal
/// flow and the alternate or exceptional flows. `normal` and `alt` are content (usually a numbered list).
#let uc-spec(id, name, actor, need, summary, relations, normal, alt: [Không có.]) = {
  let h(body) = table.cell(fill: luma(240), strong(body))
  figure(
    table(
      columns: (3.6cm, 1fr),
      align: (left + top, left + top),
      h[Tên use case], [#name (#strong(id))],
      h[Tác nhân chính], actor,
      h[Mức độ cần thiết], need,
      h[Mô tả tóm tắt], summary,
      h[Các mối quan hệ], relations,
      h[Luồng xử lý bình thường], normal,
      h[Luồng luân phiên, ngoại lệ], alt,
    ),
    caption: [Đặc tả use case #id: #name],
    kind: table,
    supplement: "Bảng",
  )
}

// -- Test-case tables ("Các trường hợp kiểm thử") -------------------------------------------------------

/// Placeholder for a case with no recorded run (a case the script could not run, or one not listed in the data file).
#let chua-chay = text(fill: luma(110), style: "italic")[Chưa thực hiện]

/// What the browser script (`experiments/functional/`) observed, by case id: `(actual, verdict, ranAt, seconds)`.
/// `verdict` is `dat`, `mot-phan` or `khong-dat`. A case that is not in the file has not been run.
#let func-data = json("../experiments/results/functional_cases.json")

/// The last two cells of a test-case row: the observed result and the verdict.
#let res(id) = {
  let entry = func-data.cases.at(id, default: none)
  if entry == none { return (chua-chay, chua-chay) }
  let verdict = if entry.verdict == "dat" [Đạt] else if entry.verdict == "mot-phan" [*Một phần*] else [*Không đạt*]
  (entry.actual, verdict)
}

/// How many of `ids` ended each way: `(dat, mot-phan, khong-dat, chua)`.
#let tally(ids) = {
  let out = (dat: 0, "mot-phan": 0, "khong-dat": 0, chua: 0)
  for id in ids {
    let entry = func-data.cases.at(id, default: none)
    let key = if entry == none { "chua" } else { entry.verdict }
    out.insert(key, out.at(key) + 1)
  }
  out
}

/// Monospace text inside a test table. The global `raw` rule sets an absolute size, which would otherwise beat the
/// smaller cell size, so it is set again from the cell size (Courier-like fonts look larger, hence the 0.92). Long
/// identifiers get a break point after each underscore so they wrap instead of running into the next column.
#let _table-raw(size, body) = {
  show raw: set text(size: size * 0.92)
  show raw.line: it => {
    show "_": it => [#it#sym.zws]
    it
  }
  body
}

/// A table of test cases in the faculty's layout. `rows` is an array of
/// `(id, description, precondition, data, steps, expected, actual, verdict)`; the last two are `..res(id)`.
/// Eight columns do not fit a portrait page at a readable size, so these tables sit on landscape pages
/// (`landscape` below) and their columns share whatever width the page gives them.
#let test-cases(caption, rows, size: 11pt) = figure(
  _table-raw(size, {
    show "@": it => [#it#sym.zws]
    table(
      columns: (1.3fr, 1.7fr, 1.7fr, 2fr, 2.4fr, 2.1fr, 3.9fr, 1.1fr),
      table.header([Mã số], [Mô tả], [Điều kiện], [Dữ liệu kiểm thử], [Các bước thực hiện], [Kết quả mong đợi], [Kết quả thực tế], [Đánh giá]),
      ..rows.flatten().map(x => text(size: size, x)),
    )
  }),
  caption: caption,
  kind: table,
  supplement: "Bảng",
)

/// Turns the pages of `body` to landscape; the running header and footer follow the turned page.
#let landscape(body) = {
  set page(flipped: true)
  body
}

/// A shorter test-case table for cases that are run by a script (no UI steps): id, case, expected, actual, verdict.
#let test-results(caption, rows) = figure(
  _table-raw(10pt, table(
    columns: (1.5cm, 1fr, 3.6cm, 3.6cm, 1.5cm),
    table.header([Mã số], [Trường hợp kiểm thử], [Kết quả mong đợi], [Kết quả thực tế], [Đánh giá]),
    ..rows.flatten().map(x => text(size: 10pt, x)),
  )),
  caption: caption,
  kind: table,
  supplement: "Bảng",
)
