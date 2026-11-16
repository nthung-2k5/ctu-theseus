"""E4 (RQ1, principle 4): what did adding a trainer backend actually cost outside its own package?

The claim is that a new training framework is "one package, no change to the core, the database or the web app".
This reads the commits in the repository's own history that added a backend (or a new kind of label) and counts the
lines each one touched, by area. It is an observation about how the platform was really extended, not a simulation:

  * 397f3f3  YOLO for a task that already existed (image classification)
  * 37b476d  the video backend, for a task whose data model was added in an earlier commit
  * 3c93486  the scikit-learn backend, for tasks that already existed (tabular, text)
  * 4fd6251  the PyTorch backend for image, tabular and audio classification
  * d77c6fa  text classification added to the PyTorch backend
  * 987ddef  the language-model backend (LoRA) with its own export format and headline score
  * cc2f46e  object detection: a NEW kind of annotation (boxes) together with its backend, as a contrast
  * fcfb6b2 + 6efa8f9  token classification: a second NEW kind of label (one tag per word) and its backend

"Plugin" is what lives in the backend's own package; "core" is every other Python file the commit touched (the shared
code, the other plugin families, the export templates), listed by name. Run from anywhere inside the repository.
"""

import subprocess
from typing import Any

from _common import ROOT, save

COMMITS: list[tuple[tuple[str, ...], str, str]] = [
    (("397f3f3",), "Backend YOLO cho tác vụ đã có (phân loại ảnh)", "backend"),
    (("37b476d",), "Backend video cho tác vụ đã khai báo", "backend"),
    (("3c93486",), "Backend scikit-learn cho tác vụ đã có (dạng bảng, văn bản)", "backend"),
    (("4fd6251",), "Backend PyTorch cho ảnh, dạng bảng, âm thanh", "backend"),
    (("d77c6fa",), "Phân loại văn bản bổ sung vào backend PyTorch", "backend"),
    (("987ddef",), "Backend mô hình ngôn ngữ (LoRA) kèm định dạng xuất và điểm đánh giá riêng", "backend"),
    (("cc2f46e",), "Phát hiện đối tượng: kiểu nhãn mới (hộp bao) kèm backend", "new_annotation"),
    (("fcfb6b2", "6efa8f9"), "Phân loại token: kiểu nhãn mới (một thẻ cho mỗi từ) kèm backend", "new_annotation"),
]


def area(path: str) -> str:
    if any(f"/backends/{name}/" in path for name in ("yolo", "video", "scikit", "pytorch", "llm")):
        return "plugin"
    if "/tests/" in path:
        return "tests"
    if path.endswith((".md",)):
        return "docs"
    if path.endswith(("uv.lock", "pyproject.toml")):
        return "dependencies"
    if path.startswith("schema/"):
        return "generated"
    if "/migrations/" in path:
        return "migration"
    if path.startswith("web/"):
        return "web"
    return "core"


def measure(commits: tuple[str, ...]) -> dict[str, Any]:
    added: dict[str, int] = {}
    files: dict[str, set[str]] = {}
    new_core_lines = 0
    new_core_files: set[str] = set()
    subjects = []
    for commit in commits:
        out = subprocess.run(
            ["git", "show", "--numstat", "--format=", commit], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        created = set(
            subprocess.run(
                ["git", "show", "--name-only", "--format=", "--diff-filter=A", commit],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()
        )
        for line in out.splitlines():
            parts = line.split("	")
            if len(parts) != 3 or parts[0] == "-":
                continue
            a = area(parts[2])
            added[a] = added.get(a, 0) + int(parts[0])
            files.setdefault(a, set()).add(parts[2])
            if a == "core" and parts[2] in created:
                new_core_lines += int(parts[0])
                new_core_files.add(parts[2])
        subjects.append(
            subprocess.run(
                ["git", "log", "-1", "--format=%s", commit], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    return {
        "added": added,
        "files": {k: len(v) for k, v in files.items()},
        "coreFiles": sorted(p.split("/")[-1] for p in files.get("core", set())),
        "coreNewLines": new_core_lines,
        "coreNewFiles": sorted(p.split("/")[-1] for p in new_core_files),
        "subject": " + ".join(subjects),
    }



def main() -> None:
    rows = []
    for commits, label, kind in COMMITS:
        commit = "+".join(commits)
        m = measure(commits)
        a = m["added"]
        rows.append(
            {
                "commit": commit,
                "label": label,
                "kind": kind,
                "subject": m["subject"],
                "plugin": a.get("plugin", 0),
                "core": a.get("core", 0),
                "coreFiles": m["files"].get("core", 0),
                "coreFileNames": m["coreFiles"],
                "coreNewLines": m["coreNewLines"],
                "coreNewFileCount": len(m["coreNewFiles"]),
                "coreNewFileNames": m["coreNewFiles"],
                "coreEditedLines": a.get("core", 0) - m["coreNewLines"],
                "coreEditedFileCount": m["files"].get("core", 0) - len(m["coreNewFiles"]),
                "web": a.get("web", 0),
                "migration": a.get("migration", 0),
                "tests": a.get("tests", 0),
                "generated": a.get("generated", 0),
            }
        )
        r = rows[-1]
        print(f"  {commit} plugin +{r['plugin']}  core +{r['core']} in {r['coreFiles']} files  web +{r['web']}  migration +{r['migration']}  tests +{r['tests']}")
    save("e4_extension_footprint", {"rows": rows})


if __name__ == "__main__":
    main()
