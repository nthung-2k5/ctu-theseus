"""Case studies, second half: runs the exported Python client of each case in a fresh virtual environment, then
scores the platform, the client and the hand-written baseline on the same test split and writes the comparison into
results/case_studies.json (the part run.ts wrote stays as it is).

    server/.venv/Scripts/python.exe compare.py <cases dir> <bank|beans|vsfc> ...

Needs `uv` on PATH. The bundle's README says `pip install onnxruntime numpy pillow`; the fresh environment gets
exactly that, so the client runs with nothing of the platform installed.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

from sklearn.metrics import accuracy_score, f1_score, recall_score

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "case_studies.json"


def scores(rows: list[dict], positive: str | None) -> dict:
    y = [r["label"] for r in rows]
    p = [r["prediction"] for r in rows]
    labels = sorted(set(y))
    out = {
        "n": len(rows),
        "accuracy": accuracy_score(y, p),
        "macroF1": f1_score(y, p, labels=labels, average="macro", zero_division=0),
        "recall": dict(zip(labels, recall_score(y, p, labels=labels, average=None, zero_division=0).tolist())),
    }
    if positive:
        out["positiveF1"] = f1_score(y, p, pos_label=positive, average="binary", zero_division=0)
    return out


def run_client(cases: pathlib.Path, case: str) -> dict:
    bundle = cases / "out" / case / "python_devkit.zip"
    folder = cases / "out" / case / "bundle"
    shutil.rmtree(folder, ignore_errors=True)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(folder)
    venv = folder / ".venv"
    subprocess.run(["uv", "venv", "--clear", str(venv)], check=True, capture_output=True)
    python = venv / "Scripts" / "python.exe"
    subprocess.run(["uv", "pip", "install", "--python", str(python), "onnxruntime", "numpy", "pillow"], check=True, capture_output=True)
    verify = subprocess.run([str(python), "verify.py"], cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
    out = cases / "out" / case / "client_test_predictions.json"
    subprocess.run([str(python), "-I", str(HERE / "client_predict.py"), case, str(cases / "data"), str(out)], cwd=folder, check=True, env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\\Windows", "PATH": str(venv / "Scripts")})
    # -I drops the current directory from sys.path; client_predict puts the bundle folder back explicitly
    packages = subprocess.run(["uv", "pip", "list", "--python", str(python)], capture_output=True, text=True).stdout
    return {
        "files": sorted(n for n in zipfile.ZipFile(bundle).namelist() if not n.endswith("/")),
        "verify": {"exitCode": verify.returncode, "lastLine": (verify.stdout.strip().splitlines() or [""])[-1][:200]},
        "packages": [line.split()[0] for line in packages.splitlines()[2:] if line.strip()],
        "predictions": json.loads(out.read_text(encoding="utf-8")),
    }


def main(cases: pathlib.Path, ids: list[str]) -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    for case in ids:
        entry = results["cases"][case]
        positive = "yes" if case == "bank" else None
        platform = json.loads((cases / "out" / case / "platform_test_predictions.json").read_text(encoding="utf-8"))
        client = run_client(cases, case)
        baseline = json.loads((cases / "out" / "baseline" / f"{case}.json").read_text(encoding="utf-8"))
        client_rows = client["predictions"]["rows"]
        if len(client_rows) != len(platform):
            raise SystemExit(f"{case}: client scored {len(client_rows)} items, platform {len(platform)}")
        # CSV cases follow the test file's row order; images are matched by file name
        if case == "beans":
            by_file = {r["file"]: r for r in platform}
            platform = [by_file[r["file"]] for r in client_rows]
        agree = sum(a["prediction"] == b["prediction"] for a, b in zip(platform, client_rows))
        entry["comparison"] = {
            "platform": scores(platform, positive),
            "client": scores(client_rows, positive),
            "baseline": scores(baseline["rows"], positive),
            "clientAgreesWithPlatform": {"items": agree, "of": len(platform)},
            "clientSeconds": client["predictions"]["seconds"],
            "baselineSeconds": baseline["seconds"],
            "bundle": {k: v for k, v in client.items() if k != "predictions"},
        }
        print(case, json.dumps({k: entry["comparison"][k] for k in ("clientAgreesWithPlatform",)}), "accuracy platform/client/baseline",
              round(entry["comparison"]["platform"]["accuracy"], 4), round(entry["comparison"]["client"]["accuracy"], 4), round(entry["comparison"]["baseline"]["accuracy"], 4))
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), sys.argv[2:])
