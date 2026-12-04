"""E7: how much code does one platform run replace? A hand-written baseline for two common cases.

For a table (Wine, scikit-learn) and for images (Digits drawn as PNG files in class folders, PyTorch), the scripts in
this folder do by hand what one platform run does through the web interface: split the data (stratified 70/15/15),
fit preprocessing on the training rows only, train with a validation split, report on the test split, export ONNX
with the class order and the preprocessing it needs, and serve it over HTTP behind an API key. They are written to
be short, not defensive: they are a reference point, not a lower bound, and they leave out what the platform also does
(labelling, upload and de-duplication, run tracking, snapshots, sweeps, client bundles).

This script runs every baseline for real (the HTTP servers through FastAPI's test client) so that the line counts
belong to programs that work, then counts their code lines: lines that hold a token other than a comment or a
docstring. Run with the server's interpreter:

    server/.venv/Scripts/python.exe docs/thesis/experiments/baseline/e7_code_baseline.py
"""

import ast
import importlib
import io
import os
import pathlib
import sys
import tempfile
import tokenize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from _common import save  # noqa: E402

STDLIB = set(sys.stdlib_module_names)


def code_lines(path: pathlib.Path) -> int:
    source = path.read_text(encoding="utf-8")
    docstrings: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.update(range(first.lineno, first.end_lineno + 1))
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
            tokenize.ENCODING}
    lines: set[int] = set()
    for tok in tokenize.tokenize(io.BytesIO(source.encode()).readline):
        if tok.type not in skip:
            lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(lines - docstrings)


def libraries(path: pathlib.Path) -> list[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return sorted(n for n in names if n not in STDLIB)


def serve(module: str, model_dir: pathlib.Path, request: dict) -> dict:
    from fastapi.testclient import TestClient

    os.environ["MODEL_DIR"] = str(model_dir)
    os.environ["API_KEY"] = "baseline-key"
    sys.modules.pop(module, None)
    client = TestClient(importlib.import_module(module).app)
    refused = client.post("/predict", headers={"Authorization": "Bearer wrong"}, **request).status_code
    answer = client.post("/predict", headers={"Authorization": "Bearer baseline-key"}, **request)
    return {"status": answer.status_code, "wrongKeyStatus": refused, "body": answer.json()}


def main() -> None:
    import numpy as np
    from PIL import Image
    from sklearn.datasets import load_digits, load_wine

    import image_train
    import tabular_train

    work = pathlib.Path(tempfile.mkdtemp(prefix="e7_"))
    wine = load_wine(as_frame=True).frame.rename(columns={"target": "cultivar"})
    wine.to_csv(work / "wine.csv", index=False)
    tab = tabular_train.main(str(work / "wine.csv"), "cultivar", str(work / "tab"))
    row = wine.drop(columns=["cultivar"]).iloc[0].to_dict()
    tab_served = serve("tabular_serve", work / "tab", {"json": [row]})

    digits = load_digits()
    for i, (pixels, target) in enumerate(zip(digits.images, digits.target)):
        folder = work / "digits" / f"digit_{target}"
        folder.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray((pixels * 255 / 16).astype(np.uint8)).resize((64, 64), Image.NEAREST).convert("RGB")
        img.save(folder / f"{i}.png")
    img = image_train.main(str(work / "digits"), str(work / "img"), "3")
    sample = next((work / "digits" / "digit_7").iterdir())
    img_served = serve("image_serve", work / "img", {"files": {"file": (sample.name, sample.read_bytes(), "image/png")}})

    cases = []
    for name, dataset, result, served, files in (
        ("tabular", "wine", tab, tab_served, ("tabular_train.py", "tabular_serve.py")),
        ("image", "digits", img, img_served, ("image_train.py", "image_serve.py")),
    ):
        cases.append(
            {
                "case": name,
                "dataset": dataset,
                "files": {f: code_lines(HERE / f) for f in files},
                "codeLines": sum(code_lines(HERE / f) for f in files),
                "libraries": sorted({lib for f in files for lib in libraries(HERE / f)}),
                "testAccuracy": result["testAccuracy"],
                "onnxAgreesWithModel": result["onnxAgreesWithModel"],
                "servedStatus": served["status"],
                "wrongKeyStatus": served["wrongKeyStatus"],
                "servedAnswer": served["body"],
            }
        )
        print(cases[-1])
    save("e7_code_baseline", {"cases": cases})


if __name__ == "__main__":
    main()
