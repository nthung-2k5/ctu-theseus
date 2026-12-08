// Luận văn tốt nghiệp: entry point. Build with:  typst compile main.typ thesis.pdf
// Page order and the running header/footer follow the author's own pages (reference/user-pages/main.typ).
// Structure: Phần giới thiệu, Phần nội dung (four chapters), Phần kết luận, references and the appendices.
// Every editable value is in meta.typ.
#import "template/lib.typ": *
#import "meta.typ": meta

#set document(title: meta.title, author: meta.student-name)
#show: thesis

// -- Covers and the confirmation form (no header, no page number) ------------------------------
// #cover-outer(meta)
// #cover-inner(meta)

#include "front/form.typ"

// -- Front matter: roman page numbers, running header and footer ----------------------------
#set page(numbering: "i", header: running-header(meta), footer: running-footer(meta))
#counter(page).update(1)

#include "front/thank-you.typ"
#pagebreak()
#include "front/comment.typ"
#pagebreak()
#include "front/commitment.typ"
#pagebreak()

#outline-style[
  #outline(title: [Mục lục], depth: 3, indent: 1.2em)
]
#pagebreak()
#outline-style(bold-top: false)[
  #outline(title: [Danh mục bảng], target: figure.where(kind: table))
]
#pagebreak()
#outline-style(bold-top: false)[
  #outline(title: [Danh mục hình ảnh], target: figure.where(kind: image))
]
#pagebreak()
#include "front/abbreviations.typ"
#pagebreak()

// -- Abstract and body: arabic page numbers (as in the author's layout, from the abstract) ------
#set page(numbering: "1")
#counter(page).update(1)

#include "front/abstract.typ"
#pagebreak()

// Body, following the faculty's layout: an introduction, four chapters, then the conclusion.
// File names keep their earlier numbering (scripts write into chapters/ch7-evaluation/results-data.typ):
//   Phần giới thiệu  chapters/ch1-introduction.typ
//   Chương 1         chapters/ch4-requirements/index.typ   Đặc tả yêu cầu
//   Chương 2         chapters/ch2-background.typ           Cơ sở lý thuyết
//   Chương 3         chapters/ch5-design/index.typ         Thiết kế và cài đặt (includes ch3-principles and ch6-implementation)
//   Chương 4         chapters/ch7-evaluation/index.typ     Kiểm thử và đánh giá
//   Phần kết luận    chapters/ch8-conclusion.typ
#include "chapters/ch1-introduction.typ"

#part-page[Phần nội dung][]
#include "chapters/ch4-requirements/index.typ"
#include "chapters/ch2-background.typ"
#include "chapters/ch5-design/index.typ"
#include "chapters/ch7-evaluation/index.typ"

// The conclusion is unnumbered like the introduction: with the heading counter back at 0 its sections are
// numbered "1.", "2." (see heading-numbering in template/style.typ).
#counter(heading).update(0)
#include "chapters/ch8-conclusion.typ"

// -- References ------------------------------------------------------------------------------
#bibliography("refs.bib", title: [Tài liệu tham khảo], style: "ieee", full: false)

// -- Appendices: "Phụ lục A", figures and tables numbered A.1, A.2 ----------------------------
#part-page[Phụ lục][]
#counter(heading).update(0)
#set heading(numbering: appendix-numbering)
#set figure(numbering: n => numbering("A", calc.quo(n, 1000)) + "." + str(n - calc.quo(n, 1000) * 1000))

#include "appendix/a-install.typ"
#include "appendix/c-dictionary.typ"
#include "appendix/d-api.typ"
#include "appendix/e-taxonomy.typ"
