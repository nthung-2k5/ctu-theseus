// Global typography and element styling:
//   A4, margins top 3 cm / bottom 3 cm / left 3.5 cm / right 2 cm, Unicode, Times New Roman 13 pt, line spacing 1.2.

#let body-font = "Times New Roman"
#let mono-font = ("Consolas", "Courier New")

// Heading numbering. The heading counter only steps for numbered headings, so the unnumbered front-matter and part
// titles ("LỜI CẢM ƠN", "PHẦN GIỚI THIỆU", "PHẦN KẾT LUẬN") are written with `numbering: none` and leave it at 0:
//   counter == 0       -> a section inside the Introduction / Conclusion, numbered "1.", "2.", "1.1."
//   level 1            -> "Chương 1."
//   deeper             -> "1.1.", "1.1.1."
#let heading-numbering(..n) = {
  let nums = n.pos()
  if nums.at(0) == 0 {
    if nums.len() == 1 { return none }
    let rest = nums.slice(1).map(str).join(".")
    return if nums.len() == 2 { rest + "." } else { rest }
  }
  if nums.len() == 1 { return "Chương " + str(nums.at(0)) }
  nums.map(str).join(".")
}

#let appendix-numbering(..n) = {
  let nums = n.pos()
  let letter = numbering("A", nums.at(0))
  if nums.len() == 1 { return "Phụ lục " + letter }
  letter + "." + nums.slice(1).map(str).join(".")
}

#let thesis(body) = {
  set page(
    paper: "a4",
    margin: (top: 3cm, bottom: 3cm, left: 3.5cm, right: 2cm),
  )
  set text(font: body-font, size: 13pt, lang: "vi", region: "VN")
  set par(
    justify: true,
    leading: 0.6em,
    spacing: 0.9em,
    first-line-indent: (amount: 1cm, all: true),
  )

  // -- Headings -----------------------------------------------------------------------------
  set heading(numbering: heading-numbering, supplement: [Mục])
  // A chapter's numbering already says "Chương 3" / "Phụ lục A", so a reference to it needs no supplement.
  show heading.where(level: 1): set heading(supplement: none)
  show heading: set text(font: body-font, weight: "bold")
  show heading: set par(first-line-indent: 0pt, justify: false)

  show heading.where(level: 1): it => {
    pagebreak(weak: true)
    // Figures and tables restart at every chapter: the counter is set to chapter * 1000 and the numbering
    // function below splits it back into "chapter.index". Being a pure function of the counter value, it also
    // gives the right number in the lists of figures and tables and in references.
    context {
      let chapter = counter(heading).at(it.location()).first()
      counter(figure.where(kind: image)).update(chapter * 1000)
      counter(figure.where(kind: table)).update(chapter * 1000)
      counter(figure.where(kind: raw)).update(chapter * 1000)
    }
    // A part divider ("PHẦN I") is a level-1 heading whose supplement is [Phần]: alone on its page, lower down.
    if it.supplement == [Phần] {
      v(7cm)
      block(width: 100%, align(center, text(size: 22pt, weight: "bold", upper(it.body))))
      return
    }
    set text(size: 16pt)
    // "CHƯƠNG 1" / "PHỤ LỤC A" on its own line above the title; unnumbered titles have neither.
    let label = if it.numbering != none {
      numbering(it.numbering, ..counter(heading).at(it.location()))
    }
    block(width: 100%, above: 1.5em, below: 1em, align(center)[
      #if label != none [#upper(label) \ ]
      #upper(it.body)
    ])
  }
  show heading.where(level: 2): it => {
    set text(size: 13pt, weight: "bold")
    block(above: 1.2em, below: 0.8em, sticky: true, it)
  }
  show heading.where(level: 3): it => {
    set text(size: 13pt, weight: "bold")
    block(above: 1em, below: 0.6em, sticky: true, it)
  }
  show heading.where(level: 4): it => {
    set text(size: 13pt, weight: "bold")
    block(above: 0.8em, below: 0.4em, sticky: true, it)
  }

  // -- Lists ----------------------------------------------------------------------------------
  set list(marker: [-], indent: 0.6cm, body-indent: 0.4cm, spacing: 0.55em)
  set enum(indent: 0.6cm, body-indent: 0.4cm, spacing: 0.55em)
  show list: set par(first-line-indent: 0pt)
  show enum: set par(first-line-indent: 0pt)
  show terms: set par(first-line-indent: 0pt)

  // -- Figures, tables, code ------------------------------------------------------------------
  // "Hình 2.3" / "Bảng 1.2": see the level-1 heading rule for how the chapter is carried in the counter.
  let fig-number(n) = {
    let chapter = calc.quo(n, 1000)
    let index = calc.rem(n, 1000)
    if chapter == 0 { str(index) } else { str(chapter) + "." + str(index) }
  }
  set figure(numbering: fig-number, gap: 0.9em)
  show figure.where(kind: image): set figure(supplement: "Hình")
  show figure.where(kind: table): set figure(supplement: "Bảng")
  show figure.where(kind: raw): set figure(supplement: "Mã nguồn")
  show figure.where(kind: table): set figure.caption(position: top)
  show figure: set block(breakable: true, above: 1.2em, below: 1.2em)
  show figure.caption: set text(size: 12pt)
  show figure.caption: set par(first-line-indent: 0pt, justify: false)
  show figure.where(kind: table): set block(breakable: true)
  // A picture and its caption below it never part.
  show figure.where(kind: image): set block(breakable: false)
  show figure: set par(first-line-indent: 0pt)
  show figure.caption: it => context {
    // "Hình 2.3: Caption", with the label in bold.
    strong[#it.supplement #it.counter.display(it.numbering)#it.separator]
    it.body
  }
  set figure.caption(separator: ". ")
  // A table's caption sits above it: keep it on the same page as the table's first rows.
  show figure.caption.where(kind: table): it => block(sticky: true, width: 100%, it)

  set table(
    stroke: 0.5pt + luma(60),
    inset: (x: 6pt, y: 5pt),
    align: (col, row) => if row == 0 { center + horizon } else { left + top },
  )
  show table: set text(size: 11.5pt)
  // Long identifiers in tables (file paths, function names) may break after "_", "/" and ".", and inside a
  // CamelCase name before a capital ("DatasetExport|Format"). A break is only taken when the name does not fit.
  show table: it => {
    show raw.line: l => {
      show regex("[_/.]"): c => [#c#sym.zws]
      show regex("[a-z][A-Z]"): c => [#c.text.at(0)#sym.zws#c.text.at(1)]
      l
    }
    it
  }
  show table: set par(first-line-indent: 0pt, justify: false, leading: 0.55em)
  show table.header: set text(weight: "bold")
  show table.header: set table.cell(fill: luma(230))

  show raw: set text(font: mono-font, size: 10.5pt)
  show raw.where(block: true): it => block(
    width: 100%,
    fill: luma(247),
    stroke: 0.5pt + luma(200),
    inset: 8pt,
    radius: 2pt,
    breakable: true,
    it,
  )
  show raw.where(block: true): set par(first-line-indent: 0pt, justify: false, leading: 0.5em)

  show link: set text(fill: rgb("#1a4b8c"))
  show ref: it => {
    // "(Hình 2.3)" style references stay plain text; only external links are coloured.
    // A section of the unnumbered Introduction or Conclusion is numbered "3." on its heading; a reference to it
    // reads "Mục 3" (and "Mục 2.1"), without the heading's trailing dot.
    let el = it.element
    if el != none and el.func() == heading and el.level > 1 {
      context {
        let nums = counter(heading).at(el.location())
        if nums.first() == 0 {
          link(el.location(), [Mục #nums.slice(1).map(str).join(".")])
        } else {
          it
        }
      }
    } else {
      it
    }
  }

  // Quotation / emphasis in Vietnamese texts.
  set quote(block: true)
  show quote: set par(first-line-indent: 0pt)

  body
}

// Outline entries: dotted leaders; in the table of contents the level-1 entries (chapters) are bold. The lists of
// figures and tables pass `bold-top: false`, since all their entries are level 1.
#let outline-style(body, bold-top: true) = {
  show outline.entry.where(level: 1): it => {
    if bold-top {
      v(0.5em, weak: true)
      strong(it)
    } else {
      it
    }
  }
  set par(first-line-indent: 0pt, leading: 0.55em, justify: false)
  body
}

// The author's running header and footer (see reference/user-pages/main.typ): the thesis title in small grey italics
// above a rule; supervisor, page number and student in the footer. Applied after the confirmation form.
#let running-header(meta) = [
  #set text(style: "italic", fill: luma(120), size: 10pt)
  #set par(first-line-indent: 0pt, justify: false)
  #meta.title
  #line(length: 100%, stroke: 0.5pt + luma(120))
]

#let running-footer(meta) = [
  #set text(8pt, fill: luma(120))
  #grid(
    columns: (1fr, 1fr, 1fr),
    align: (left + horizon, center + horizon, right + horizon),
    [GVHD: #meta.advisor-short], [#context counter(page).display()], [SVTH: #meta.student-name],
  )
]

/// A part divider page: `#part-page[Phần I][Nghiên cứu]`. Listed in the table of contents, not numbered.
#let part-page(label, title, body: none) = {
  // One line, so the table of contents shows "Phần I: Nghiên cứu" on a single row.
  heading(numbering: none, supplement: [Phần], if title == [] { label } else [#label: #title])
  if body != none {
    v(1cm)
    set par(first-line-indent: 0pt)
    align(center, block(width: 80%, text(style: "italic", body)))
  }
}
