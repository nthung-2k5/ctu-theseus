#import "../template/lib.typ": *
#import "../meta.typ": meta

#set par(first-line-indent: 0pt, leading: 0.65em, spacing: 1.2em)

#grid(
  columns: (1fr, 1.4fr),
  gutter: 10pt,
  [
    #set text(size: 12pt)
    #align(center)[
      #meta.university\
      #text(weight: "bold")[#meta.school]
      #line(length: 45%, stroke: 0.8pt)
    ]
  ],
  [
    #set text(size: 12pt)
    #align(center)[
      #text(weight: "bold")[CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM]\
      #text(weight: "bold")[#underline(offset: 6pt, stroke: 0.5pt)[Độc lập - Tự do - Hạnh phúc]]
    ]
  ],
)

#align(center)[
  #text(size: 16pt, weight: "bold")[XÁC NHẬN CHỈNH SỬA LUẬN VĂN \ THEO YÊU CẦU CỦA HỘI ĐỒNG]
]

#par(justify: true)[
  Tên luận văn (tiếng Việt và tiếng Anh): #meta.title (#meta.title-en)
]

#grid(
  columns: (1.3fr, 1fr),
  [Họ tên sinh viên: #meta.student-name], [MASV: #meta.student-id],
)

Mã lớp: #meta.class-code

Đã báo cáo tại hội đồng ngành: #meta.major-name

Ngày báo cáo: #meta.date

Luận văn đã được chỉnh sửa theo góp ý của Hội đồng.

#v(1em)

#align(right)[
  #block(width: 55%)[
    #align(center)[
      #text(style: "italic")[Cần Thơ, ngày ...... tháng ...... năm 20......]\
      #text(weight: "bold")[Giáo viên hướng dẫn]\
      #text(style: "italic", size: 11pt)[(Ký và ghi họ tên)]
    ]
  ]
]