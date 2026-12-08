"""One-off: build front/*.typ from the author's original pages in reference/user-pages/.

The text of the originals is kept as written; only (a) the hard-coded title, names, class, dates are replaced by
`meta` fields so there is a single source of truth, and (b) level-1 headings of unnumbered pages become
`#heading(numbering: none)[...]`, so they do not advance the chapter counter. Re-running regenerates the files
from the originals, which is the way to pick up later edits to them.
"""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "reference" / "user-pages"
DST = ROOT / "front"
BS = chr(92)  # a backslash: Typst's line break
HDR = '#import "../template/lib.typ": *\n#import "../meta.typ": meta\n\n'


def rd(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


def wr(name: str, text: str) -> None:
    (DST / name).write_text(HDR + text, encoding="utf-8")


def must(text: str, old: str, new: str) -> str:
    if old not in text:
        raise SystemExit(f"Expected text not found: {old[:70]!r}")
    return text.replace(old, new)


SIGN_OLD = f"Cần Thơ, ngày ...... tháng ...... năm 2026 {BS}"
SIGN_NEW = f"#meta.place, ngày ...... tháng ...... năm #meta.year {BS}"

# -- confirmation form (first page after the covers)
s = rd("form.typ")
s = must(s, f"ĐẠI HỌC CẦN THƠ{BS}\n      #text(weight: \"bold\")[TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG]",
         f"#meta.university{BS}\n      #text(weight: \"bold\")[#meta.school]")
s = must(s, "Xây dựng nền tảng web hỗ trợ huấn luyện và triển khai mô hình học máy theo hướng tiếp cận No-Code (Building a web-based platform for machine learning model training and deployment using a No-Code approach)",
         "#meta.title (#meta.title-en)")
s = must(s, "[Họ tên sinh viên: Nguyễn Trường Hưng], [MASV: B2303819]", "[Họ tên sinh viên: #meta.student-name], [MASV: #meta.student-id]")
s = must(s, "Mã lớp: DI2396A1", "Mã lớp: #meta.class-code")
s = must(s, "Đã báo cáo tại hội đồng ngành: Kỹ thuật phần mềm", "Đã báo cáo tại hội đồng ngành: #meta.major-name")
s = must(s, "Ngày báo cáo: 12/2026", "Ngày báo cáo: #meta.date")
# The original form was included BEFORE the author's paragraph settings, so it has Typst's default paragraphs.
s = "#set par(first-line-indent: 0pt, leading: 0.65em, spacing: 1.2em)\n\n" + s
wr("form.typ", s)

# -- acknowledgements
s = rd("thank-you.typ")
s = must(s, "= LỜI CẢM ƠN", "#heading(numbering: none)[LỜI CẢM ƠN]")
s = must(s, SIGN_OLD, SIGN_NEW)
wr("thank-you.typ", s)

# -- supervisor's comments
s = rd("comment.typ")
s = must(s, "= NHẬN XÉT CỦA GIÁO VIÊN HƯỚNG DẪN", "#heading(numbering: none)[NHẬN XÉT CỦA GIÁO VIÊN HƯỚNG DẪN]")
wr("comment.typ", s)

# -- commitment
s = rd("commitment.typ")
s = must(s, "= CAM KẾT KẾT QUẢ", "#heading(numbering: none)[CAM KẾT KẾT QUẢ]")
s = must(s, "Xây dựng nền tảng web hỗ trợ huấn luyện và triển khai mô hình học máy theo hướng tiếp cận No-Code", "#meta.title")
s = must(s, "TS. Trương Minh Thái", "#meta.advisor")
s = must(s, SIGN_OLD, SIGN_NEW)
wr("commitment.typ", s)

# -- abstract (Vietnamese then English)
s = rd("abstract.typ")
s = must(s, "= TÓM TẮT", "#heading(numbering: none)[TÓM TẮT]")
s = must(s, "= ABSTRACT", "#heading(numbering: none)[ABSTRACT]")
wr("abstract.typ", s)

print("front pages written:", ", ".join(sorted(p.name for p in DST.glob("*.typ"))))
