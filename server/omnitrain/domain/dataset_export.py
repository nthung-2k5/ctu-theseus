"""Pure helpers for exporting a snapshot as a dataset (plugins/dataset_export/): safe names, which files to deflate,
and an image's size as it is displayed."""

import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from PIL import Image

# Already compact: deflating them again costs time and saves next to nothing.
_COMPACT_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".gif", ".webp", ".mp4", ".webm", ".mov", ".avi", ".mkv", ".mp3", ".flac", ".ogg",
     ".m4a", ".parquet", ".zip", ".gz"}
)  # fmt: skip
# Names Windows refuses as a file or folder, whatever the extension.
_RESERVED = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(10))})
_MAX_SEGMENT = 100
# EXIF orientations that turn the stored picture a quarter turn, so its displayed width is its stored height.
_ROTATED_ORIENTATIONS = frozenset({5, 6, 7, 8})
_EXIF_ORIENTATION = 0x0112


def split_s3_uri(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key


def file_extension(path: str) -> str:
    """The lower-case extension of a key or URI, including the dot ("" for none)."""
    return PurePosixPath(path).suffix.lower()


def member_compression(path: str) -> bool:
    """Whether a zip member at `path` is worth deflating."""
    return file_extension(path) not in _COMPACT_EXTENSIONS


def safe_path_segment(name: str) -> str:
    """`name` as one folder or file name that every common file system accepts. Not unique: see `unique_segments`."""
    cleaned = re.sub(r'[/\\:*?"<>|\x00-\x1f\x7f]', "_", name).strip(" .")[:_MAX_SEGMENT].rstrip(" .")
    if not cleaned:
        return "unnamed"
    if cleaned.split(".")[0].lower() in _RESERVED:
        return f"_{cleaned}"
    return cleaned


def unique_segments(names: Iterable[str]) -> dict[str, str]:
    """Each name mapped to a safe segment of its own. Compared without case, because some file systems ignore it."""
    taken: set[str] = set()
    out: dict[str, str] = {}
    for name in names:
        base = safe_path_segment(name)
        candidate, n = base, 2
        while candidate.lower() in taken:
            candidate, n = f"{base}_{n}", n + 1
        taken.add(candidate.lower())
        out[name] = candidate
    return out


def displayed_image_size(path: Path) -> tuple[int, int]:
    """(width, height) as the image is shown, with its EXIF orientation applied: the size boxes are fractions of.
    Reads the header only."""
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(_EXIF_ORIENTATION) in _ROTATED_ORIENTATIONS:
            return height, width
        return width, height
