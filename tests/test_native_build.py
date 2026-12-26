"""native/build.py unpacks its tarballs safely on every Python it supports.

Python 3.11.4 and later have tarfile's "data" filter. Earlier 3.11 releases
do not, and build.py checks each member itself. CI's Pythons all have the
filter, so the fallback case makes tarfile act as 3.11.0 to 3.11.3 did.
GPL-3.0, as every file under tests/ is (see tests/LICENSE).
"""

import importlib.util
import io
import sys
import tarfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "native_build", ROOT / "native" / "build.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def _tarball(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for member, data in members:
            tar.addfile(member, io.BytesIO(data) if data is not None else None)
    return path


def _file(name, data=b"x", mode=0o644):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    member.mode = mode
    return member, data


def _link(name, target, kind):
    member = tarfile.TarInfo(name)
    member.type = kind
    member.linkname = target
    return member, None


@pytest.fixture(params=["filter", "fallback"])
def extract(request, monkeypatch):
    if request.param == "fallback":
        # build.py sees a tarfile without data_filter, and extractall takes no
        # filter and extracts every member as given, as before 3.11.4.
        monkeypatch.setattr(build, "tarfile", types.SimpleNamespace())
        extractall = tarfile.TarFile.extractall

        def old_extractall(self, path=".", members=None, *, numeric_owner=False):
            return extractall(
                self, path, members, numeric_owner=numeric_owner, filter="fully_trusted"
            )

        monkeypatch.setattr(tarfile.TarFile, "extractall", old_extractall)
    return build._extract


def test_extracts_files_and_drops_special_mode_bits(tmp_path, extract):
    archive = _tarball(
        tmp_path / "ok.tar.gz",
        [_file("pkg/a.txt", b"hello"), _file("pkg/bin/run", b"#!", mode=0o4777)],
    )
    target = tmp_path / "out"
    target.mkdir()
    with tarfile.open(archive) as tar:
        extract(tar, target)
    assert (target / "pkg" / "a.txt").read_bytes() == b"hello"
    if sys.platform != "win32":  # Windows' stat gives only the read-only bit.
        assert (target / "pkg" / "bin" / "run").stat().st_mode & 0o7777 == 0o755


@pytest.mark.parametrize(
    "member",
    [
        _file("../escape.txt"),
        _link("pkg/sym", "/etc/passwd", tarfile.SYMTYPE),
        _link("pkg/hard", "/etc/passwd", tarfile.LNKTYPE),
    ],
    ids=["dotdot", "symlink", "hardlink"],
)
def test_refuses_unsafe_members(tmp_path, extract, member):
    archive = _tarball(tmp_path / "bad.tar.gz", [member])
    target = tmp_path / "out"
    target.mkdir()
    with tarfile.open(archive) as tar, pytest.raises((SystemExit, tarfile.TarError)):
        extract(tar, target)
    assert not (tmp_path / "escape.txt").exists()
    assert list(target.rglob("*")) == []


def test_absolute_name_stays_inside(tmp_path, extract):
    # The data filter drops the leading "/"; the fallback refuses the member.
    archive = _tarball(tmp_path / "abs.tar.gz", [_file("/abs.txt")])
    target = tmp_path / "out"
    target.mkdir()
    with tarfile.open(archive) as tar:
        try:
            extract(tar, target)
        except SystemExit:
            assert not hasattr(build.tarfile, "data_filter")
    assert all(path.resolve().is_relative_to(target) for path in target.rglob("*"))
