// The two cover pages of "Mẫu viết báo cáo niên luận": the outer cover (student only) and the inner cover
// (advisor on the left, student on the right). Both sit inside a thick page border.

#let _frame = place(
  top + left,
  dx: 1.5cm,
  dy: 1.5cm,
  rect(width: 100% - 3cm, height: 100% - 3cm, stroke: 2.2pt),
)

#let _header(meta, department: false) = {
  set align(center)
  set text(size: 14pt, font: (
    "Times New Roman",
    "Wingdings",
    "Segoe UI Emoji",
  ))
  set par(first-line-indent: 0pt, leading: 0.55em)
  strong(meta.university)
  linebreak()
  strong(meta.school)
  if department {
    linebreak()
    strong(meta.department)
  }
  linebreak()
  [-----#text(font: "Wingdings", "\u{F097}")🕮#text(font: "Wingdings", "\u{F098}")-----]
}

#let _title-block(meta) = {
  set align(center)
  set par(first-line-indent: 0pt, leading: 0.6em)
  image("../CTU_logo.png", height: 4cm)
  v(0.8cm)
  set text(size: 15pt)
  strong[#meta.doc-type \ #meta.major]
  v(1.6cm)
  text(size: 16pt, weight: "bold")[Đề tài]
  v(0.3cm)
  text(size: 18pt, weight: "bold")[#upper(meta.title)]
}

#let cover-outer(meta) = page(
  margin: (top: 2.5cm, bottom: 2.5cm, left: 3cm, right: 2.5cm),
  numbering: none,
  header: none,
  footer: none,
  background: _frame,
)[
  #set text(font: "Times New Roman", size: 13pt, lang: "vi")
  #_header(meta)
  #v(0.6cm)
  #_title-block(meta)
  #v(1.6cm)
  #set text(size: 15pt)
  #align(center)[
    #set par(first-line-indent: 0pt, leading: 0.6em)
    #strong[Sinh viên: #meta.student-name \ Mã số sinh viên: #meta.student-id \ Khóa: #meta.cohort]
  ]
  #v(1fr)
  #align(center)[#text(weight: "bold", style: "italic")[#meta.place, #meta.date]]
]

#let cover-inner(meta) = page(
  margin: (top: 2.5cm, bottom: 2.5cm, left: 3cm, right: 2.5cm),
  numbering: none,
  header: none,
  footer: none,
  background: _frame,
)[
  #set text(font: "Times New Roman", size: 13pt, lang: "vi")
  #_header(meta, department: true)
  #v(0.6cm)
  #_title-block(meta)
  #align(center)[#upper(text(size: 13pt, weight: "bold")[(#meta.title-en)])]
  #v(1.6cm)
  #set text(size: 15pt)
  #grid(
    columns: (1.5fr, 1fr),
    gutter: 3cm,
    align: (left + top, left + top),
    {
      set par(first-line-indent: 0pt, leading: 0.6em)
      strong[Giảng viên hướng dẫn]
      linebreak()
      meta.advisor
    },
    {
      set par(first-line-indent: 0pt, leading: 0.6em)
      strong[Sinh viên thực hiện]
      linebreak()
      meta.student-name
      linebreak()
      [MSSV: #meta.student-id]
      linebreak()
      [Khóa: #meta.cohort]
    },
  )
  #v(1fr)
  #align(center)[#emph(strong[#meta.place, #meta.date])]
]
