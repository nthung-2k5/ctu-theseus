"""Write a zip without holding its members in memory.

A member's content is bytes (small generated files), a file on disk, or one entry of another zip; only bytes members are
ever in memory whole. The zip is reproducible: entries get a fixed timestamp and permissions, so the same members
produce the same bytes whether their content came from memory or from disk. Sizes are declared up front, so `zipfile`
switches to ZIP64 by itself for a member over 2 GiB. Standard library only.
"""

import hashlib
import io
import shutil
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

# A fixed timestamp keeps an archive reproducible.
ZIP_EPOCH = (2020, 1, 1, 0, 0, 0)
COMPRESS_LEVEL = 6
CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class ArchiveMember:
    """One entry of another zip (its path or its bytes), copied through without loading it."""

    archive: Path | bytes
    name: str


type Source = bytes | Path | ArchiveMember


@contextmanager
def open_archive(archive: Path | bytes) -> Iterator[zipfile.ZipFile]:
    with zipfile.ZipFile(io.BytesIO(archive) if isinstance(archive, bytes) else archive) as opened:
        yield opened


@contextmanager
def open_source(source: Source) -> Iterator[tuple[IO[bytes], int]]:
    """The content of a member as a readable stream, with its size."""
    if isinstance(source, bytes):
        yield io.BytesIO(source), len(source)
    elif isinstance(source, Path):
        with source.open("rb") as stream:
            yield stream, source.stat().st_size
    else:
        with open_archive(source.archive) as archive:
            info = archive.getinfo(source.name)
            with archive.open(info) as stream:
                yield stream, info.file_size


@dataclass
class ZipMember:
    path: str
    data: Source
    # Already compact content (model weights, images) is stored (level 0) instead of deflated.
    compress: bool = True

    def read_bytes(self) -> bytes:
        """The whole content. For tests and small files: a large member should only ever be streamed."""
        with open_source(self.data) as (stream, _size):
            return stream.read()


def _set_level(info: zipfile.ZipInfo, level: int) -> None:
    # Python 3.13 made this attribute public; before it, `zipfile` reads the private one.
    setattr(info, "compress_level" if hasattr(zipfile.ZipInfo, "compress_level") else "_compresslevel", level)


def write_zip(members: Iterable[ZipMember], target: Path | IO[bytes]) -> None:
    """Write `members`, in order, to a file path or a seekable binary stream. The iterable is consumed lazily, so a
    producer may fetch a member's file just before it is written and delete it afterwards."""
    with zipfile.ZipFile(target, "w") as archive:
        for member in members:
            info = zipfile.ZipInfo(member.path, date_time=ZIP_EPOCH)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED if member.compress else zipfile.ZIP_STORED
            _set_level(info, COMPRESS_LEVEL)
            with open_source(member.data) as (stream, size):
                # Declaring the size is what lets `zipfile` choose ZIP64 for a large member.
                info.file_size = size
                with archive.open(info, "w") as out:
                    shutil.copyfileobj(stream, out, CHUNK_BYTES)


def sha256_file(path: Path) -> str:
    """Of the finished file: `zipfile` seeks back to patch headers, so it cannot be hashed while being written."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
