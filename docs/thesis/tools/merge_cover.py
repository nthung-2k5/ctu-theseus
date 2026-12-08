"""Put cover.pdf in front of the exported thesis PDF.

    python docs/thesis/tools/merge_cover.py                  # main.pdf  -> B2303819_NguyenTruongHung_LuanVan.pdf
    python docs/thesis/tools/merge_cover.py --build          # run `typst compile main.typ main.pdf` first
    python docs/thesis/tools/merge_cover.py --thesis thesis.pdf -o final.pdf

Needs `pip install pypdf`. The cover pages come first, then every page of the thesis; the thesis's bookmarks and
internal links are kept (the page numbers printed on its pages are text, so they are unchanged).
"""

import argparse
import pathlib
import subprocess
import sys

try:
    from pypdf import PdfReader, PdfWriter
except ImportError:
    sys.exit("pypdf is not installed: run `pip install pypdf`")

THESIS_DIR = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cover", type=pathlib.Path, default=THESIS_DIR / "cover.pdf")
    parser.add_argument("--thesis", type=pathlib.Path, default=THESIS_DIR / "main.pdf")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=THESIS_DIR / "B2303819_NguyenTruongHung_LuanVan.pdf")
    parser.add_argument("--build", action="store_true", help="compile main.typ to --thesis before merging")
    args = parser.parse_args()

    if args.build:
        subprocess.run(["typst", "compile", "main.typ", str(args.thesis)], cwd=THESIS_DIR, check=True)
    for path in (args.cover, args.thesis):
        if not path.is_file():
            sys.exit(f"not found: {path}")
    if args.output.resolve() in (args.cover.resolve(), args.thesis.resolve()):
        sys.exit("the output must not overwrite an input")

    cover, thesis = PdfReader(args.cover), PdfReader(args.thesis)
    writer = PdfWriter()
    writer.append(cover, import_outline=False)
    writer.append(thesis)
    if thesis.metadata:
        writer.add_metadata({k: v for k, v in thesis.metadata.items() if isinstance(v, str)})
    with open(args.output, "wb") as out:
        writer.write(out)
    print(f"{args.output}: {len(cover.pages)} cover + {len(thesis.pages)} thesis = {len(writer.pages)} pages")


if __name__ == "__main__":
    main()
