#set text(
  font: "Times New Roman",
  size: 13pt,
  lang: "vi",
)

#include "form.typ"
#pagebreak()

#set par(
  leading: 0.6em,
  justify: true,
)

#counter(page).update(1)

#set page(
  paper: "a4",
  margin: (
    top: 3cm,
    bottom: 3cm,
    left: 3.5cm,
    right: 2cm,
  ),
  numbering: "i",
  header: [
    #set text(style: "italic", fill: luma(120), size: 10pt)
    
    Xây dựng nền tảng web hỗ trợ huấn luyện và triển khai mô hình học máy theo hướng tiếp cận No-Code
    
    #line(length: 100%, stroke: 0.5pt + luma(120))
  ],
  footer: [
    #set text(8pt, fill: luma(120))
    #grid(
      columns: (1fr, 1fr, 1fr),
      align: (left + horizon, center + horizon, right + horizon),
      [GVHD: Trương Minh Thái], [#context counter(page).display()], [SVTH: Nguyễn Trường Hưng],
    )
  ],
)

#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 16pt, weight: "bold")
  block(above: 1.5em, below: 1em, upper(it))
}

#set heading(numbering: (..nums) => {
  let list = nums.pos()
  if list.len() > 1 {
    numbering("1.1.1.", ..list.slice(1))
  }
})
#show heading.where(level: 2): it => {
  set text(size: 13pt, weight: "bold")
  block(above: 1.2em, below: 0.8em, it)
}

#show heading.where(level: 3): it => {
  set text(size: 13pt, weight: "bold")
  block(above: 1em, below: 0.6em, it)
}

#show heading.where(level: 4): it => {
  set text(size: 13pt, weight: "bold")
  block(above: 0.8em, below: 0.4em, it)
}

#set par(first-line-indent: (amount: 1cm, all: true))

#include "thank-you.typ"
#pagebreak()
#include "comment.typ"
#pagebreak()
#include "commitment.typ"
#pagebreak()

= MỤC LỤC
#outline(
  title: none,
  depth: 3,
)

#pagebreak()

= DANH MỤC BẢNG
#outline(
  title: none,
  target: figure.where(kind: table),
)

#pagebreak()

= DANH MỤC HÌNH ẢNH
#outline(
  title: none,
  target: figure.where(kind: image),
)

#pagebreak()

#counter(page).update(1)
#set page(numbering: "1")

#include "abstract.typ"

#pagebreak()