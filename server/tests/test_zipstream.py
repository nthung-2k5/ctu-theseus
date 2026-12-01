"""The streaming zip writer: reproducible whatever a member's source, and ZIP64 when a member is large."""

import hashlib
import io
import struct
import zipfile

from omnitrain.core.zipstream import ZIP_EPOCH, ArchiveMember, ZipMember, sha256_file, write_zip

PAYLOAD = bytes(range(256)) * 20_000  # about 5 MB, so a streamed copy takes several chunks


def inner_zip(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def zipped(members) -> bytes:
    buf = io.BytesIO()
    write_zip(members, buf)
    return buf.getvalue()


def test_a_member_gives_the_same_bytes_from_memory_a_file_or_another_zip(tmp_path):
    on_disk = tmp_path / "weights.bin"
    on_disk.write_bytes(PAYLOAD)
    archive = inner_zip(tmp_path / "model.zip", {"weights.bin": PAYLOAD})

    for compress in (True, False):
        sources = [PAYLOAD, on_disk, ArchiveMember(archive, "weights.bin"),
                   ArchiveMember(archive.read_bytes(), "weights.bin")]  # fmt: skip
        outputs = {zipped([ZipMember("weights.bin", source, compress)]) for source in sources}
        assert len(outputs) == 1


def test_it_writes_what_writestr_writes():
    """The format is unchanged from the in-memory writer this replaced, so a bundle's checksum does not move."""
    expected = io.BytesIO()
    with zipfile.ZipFile(expected, "w") as archive:
        for path, data, compress in (("a.txt", b"hello" * 100, True), ("model.onnx", PAYLOAD, False)):
            info = zipfile.ZipInfo(path, date_time=ZIP_EPOCH)
            info.external_attr = 0o644 << 16
            kind = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
            archive.writestr(info, data, compress_type=kind, compresslevel=6)

    members = [ZipMember("a.txt", b"hello" * 100), ZipMember("model.onnx", PAYLOAD, compress=False)]
    assert zipped(members) == expected.getvalue()


def test_writing_to_a_file_and_hashing_it(tmp_path):
    target = tmp_path / "out.zip"
    write_zip([ZipMember("a.txt", b"a")], target)
    assert target.read_bytes() == zipped([ZipMember("a.txt", b"a")])
    assert sha256_file(target) == hashlib.sha256(target.read_bytes()).hexdigest()


def test_members_are_consumed_one_at_a_time(tmp_path):
    """A producer can fetch a file just before it is written and delete it right after."""
    log = []

    def produce():
        for i in range(3):
            path = tmp_path / f"{i}.bin"
            path.write_bytes(bytes([i]) * 10)
            log.append(f"made {i}")
            yield ZipMember(f"{i}.bin", path)
            path.unlink()
            log.append(f"dropped {i}")

    write_zip(produce(), tmp_path / "out.zip")
    assert log == ["made 0", "dropped 0", "made 1", "dropped 1", "made 2", "dropped 2"]
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert archive.read("2.bin") == b"\x02" * 10


def test_a_member_past_the_zip64_limit_gets_a_zip64_record(tmp_path, monkeypatch):
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1000)  # rather than writing 2 GiB
    source = tmp_path / "big.bin"
    source.write_bytes(PAYLOAD)
    target = tmp_path / "out.zip"
    write_zip([ZipMember("big.bin", source, compress=False)], target)

    raw = target.read_bytes()
    name_length, extra_length = struct.unpack("<HH", raw[26:30])
    extra = raw[30 + name_length : 30 + name_length + extra_length]
    assert struct.unpack("<H", extra[:2])[0] == 0x0001  # the ZIP64 extended information field
    with zipfile.ZipFile(target) as archive:
        assert archive.read("big.bin") == PAYLOAD and archive.testzip() is None


def test_read_bytes_reads_every_kind_of_source(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"xyz")
    archive = inner_zip(tmp_path / "a.zip", {"f": b"xyz"})
    for source in (b"xyz", path, ArchiveMember(archive, "f")):
        assert ZipMember("f", source).read_bytes() == b"xyz"
