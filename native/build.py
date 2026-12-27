"""Build the C and C++ libraries libpixlstash links for HEIC, HEIF and AVIF.

The backend opens these formats with pillow-heif (HEIC and HEIF) and with
Pillow's own AVIF plugin. To give the same pixels, the crate links the same
libraries at the same versions, built with the same options:

- libheif 1.23.7 with libde265 1.1.3, as pillow-heif 1.9.0 builds them
  (``libheif/build_libs.py`` in its sdist). No other codec, so libheif
  refuses an AV1 or JPEG item exactly as pillow-heif does.
- libavif 1.4.2 with dav1d 1.5.3 and libyuv at libavif's pinned commit, as
  Pillow 13.0.0 builds them (``wheels-dependencies.sh``). libyuv does the
  YUV to RGB step; without it the pixels differ.

The libraries are built static, with hidden symbols, into one prefix, with
``avif_shim.c``, which makes the calls Pillow's ``_avif.c`` makes. The crate's
``build.rs`` links them from that prefix when the ``native`` feature is on.

Every source is pinned: a tarball by SHA-256, a git checkout by its full
commit id, which git checks. Nothing unpinned is fetched: libavif's own
``LOCAL`` fetches find their sources in place already.

Usage::

    python native/build.py [--prefix DIR] [--work DIR] [--jobs N]

The prefix defaults to ``target/native``, where ``build.rs``
looks; ``LIBPIXLSTASH_NATIVE`` points ``build.rs`` elsewhere. Needs cmake,
ninja, meson, nasm (x86-64) and a C and C++ compiler: on Windows, MSVC's,
from a shell where ``vcvars64.bat`` has run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CRATE = HERE.parent

TARBALLS = {
    "libde265": (
        "https://github.com/strukturag/libde265/releases/download/v1.1.3/libde265-1.1.3.tar.gz",
        "554228bd17788c99a7e63b37ab5634722190e6e2bf60c1dcb01cef328e133905",
    ),
    "libheif": (
        "https://github.com/strukturag/libheif/releases/download/v1.23.7/libheif-1.23.7.tar.gz",
        "f7483e818503ea6224c8863e4a56ac02c7089021a98472c811c12aa19faf2475",
    ),
}

# (repository, full commit id). The tag each commit carries is in the comment.
CHECKOUTS = {
    # v1.4.2
    "libavif": (
        "https://github.com/AOMediaCodec/libavif",
        "c5240fc79fe5c2407e10afd35f5505ef6333ea49",
    ),
    # 1.5.3, the build Pillow 13.0.0's wheels report. GitHub's mirror of
    # code.videolan.org; the commit id is the same.
    "dav1d": (
        "https://github.com/videolan/dav1d",
        "b546257f770768b2c88258c533da38b91a06f737",
    ),
    # AVIF_LIBYUV_TAG in libavif 1.4.2's cmake/Modules/LocalLibyuv.cmake.
    "libyuv": (
        "https://chromium.googlesource.com/libyuv/libyuv",
        "644251f252a84bf8ce91ff0aca86a9b16b069ab8",
    ),
}

# pillow-heif 1.9.0's libheif options, less the encoder (x265), which a
# decoder does not need. Every codec libheif would pick up from the build
# machine is named off, so what is installed there cannot change the build.
LIBHEIF_OPTIONS = [
    "-DWITH_X264=OFF",
    "-DWITH_X264_PLUGIN=OFF",
    "-DWITH_VVDEC=OFF",
    "-DWITH_VVDEC_PLUGIN=OFF",
    "-DWITH_VVENC=OFF",
    "-DWITH_VVENC_PLUGIN=OFF",
    "-DWITH_UVG266=OFF",
    "-DWITH_UVG266_PLUGIN=OFF",
    "-DWITH_FFMPEG_DECODER=OFF",
    "-DWITH_FFMPEG_DECODER_PLUGIN=OFF",
    "-DWITH_WEBCODECS=OFF",
    "-DWITH_UNCOMPRESSED_CODEC=OFF",
    "-DWITH_OPENJPH_DECODER=OFF",
    "-DWITH_OPENJPH_ENCODER=OFF",
    "-DWITH_OpenH264_DECODER=OFF",
    "-DWITH_OpenH264_ENCODER=OFF",
    "-DWITH_HEADER_COMPRESSION=OFF",
    "-DWITH_LIBDE265=ON",
    "-DWITH_LIBDE265_PLUGIN=OFF",
    "-DWITH_X265=OFF",
    "-DWITH_X265_PLUGIN=OFF",
    "-DWITH_AOM_DECODER=OFF",
    "-DWITH_AOM_DECODER_PLUGIN=OFF",
    "-DWITH_AOM_ENCODER=OFF",
    "-DWITH_AOM_ENCODER_PLUGIN=OFF",
    "-DWITH_RAV1E=OFF",
    "-DWITH_RAV1E_PLUGIN=OFF",
    "-DWITH_DAV1D=OFF",
    "-DWITH_DAV1D_PLUGIN=OFF",
    "-DWITH_SvtEnc=OFF",
    "-DWITH_SvtEnc_PLUGIN=OFF",
    "-DWITH_KVAZAAR=OFF",
    "-DWITH_KVAZAAR_PLUGIN=OFF",
    "-DWITH_JPEG_DECODER=OFF",
    "-DWITH_JPEG_ENCODER=OFF",
    "-DWITH_OpenJPEG_DECODER=OFF",
    "-DWITH_OpenJPEG_ENCODER=OFF",
    "-DENABLE_PLUGIN_LOADING=OFF",
    "-DWITH_LIBSHARPYUV=OFF",
    "-DWITH_EXAMPLES=OFF",
    "-DWITH_EXAMPLE_HEIF_VIEW=OFF",
    "-DWITH_GDK_PIXBUF=OFF",
    "-DBUILD_TESTING=OFF",
    "-DCMAKE_DISABLE_FIND_PACKAGE_JPEG=ON",
    "-DCMAKE_DISABLE_FIND_PACKAGE_PNG=ON",
]

# Pillow 13.0.0's libavif options for decoding. Its encoder (aom) and
# libsharpyuv only make AVIF files, so they are left out. Pillow also uses
# link-time optimisation, which a static library for Rust's linker cannot.
LIBAVIF_OPTIONS = [
    "-DAVIF_CODEC_DAV1D=LOCAL",
    "-DAVIF_LIBYUV=LOCAL",
    "-DAVIF_CODEC_AOM=OFF",
    "-DAVIF_LIBSHARPYUV=OFF",
    "-DAVIF_BUILD_APPS=OFF",
    "-DAVIF_BUILD_TESTS=OFF",
    "-DCMAKE_BUILD_TYPE=MinSizeRel",
]

# Every static library linked, in link order. ``build.rs`` reads this list
# from ``link.txt`` in the prefix.
LINK_ORDER = ["pixlstash_native", "heif", "de265", "avif", "yuv", "dav1d"]


# On Windows a header marks its functions as imported from a DLL unless told
# the library is static. libheif reads libde265's header, and the shim
# libavif's, so every build gets the defines. CMake adds CFLAGS and CXXFLAGS
# to its own flags; it does not replace them.
WINDOWS_STATIC_DEFINES = "/DLIBDE265_STATIC_BUILD /DLIBHEIF_STATIC_BUILD"


def _build_env() -> dict[str, str]:
    env = dict(os.environ)
    if sys.platform == "win32":
        for name in ("CFLAGS", "CXXFLAGS"):
            env[name] = f"{env.get(name, '')} {WINDOWS_STATIC_DEFINES}".strip()
    return env


def _run(args: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=cwd, check=True, env=env)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract(tar: tarfile.TarFile, target: Path) -> None:
    """Extract a tarball, refusing links and paths outside ``target``.

    Python 3.11.4 and 3.12 do this with the "data" filter. Earlier 3.11
    releases have no filter, so each member is checked here first, with
    the same rules.
    """
    if hasattr(tarfile, "data_filter"):
        tar.extractall(target, filter="data")
        return
    root = target.resolve()
    members = tar.getmembers()
    for member in members:
        if not (member.isfile() or member.isdir()):
            raise SystemExit(f"{tar.name}: refusing {member.name!r}, not a file")
        path = (root / member.name).resolve()
        if os.path.isabs(member.name) or not path.is_relative_to(root):
            raise SystemExit(f"{tar.name}: refusing {member.name!r}, outside")
        member.mode &= 0o755
    tar.extractall(target, members=members)


def _tarball(name: str, downloads: Path, sources: Path) -> Path:
    url, sha256 = TARBALLS[name]
    archive = downloads / url.rsplit("/", 1)[1]
    if not archive.exists() or _sha256(archive) != sha256:
        partial = archive.with_suffix(".part")
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        got = _sha256(partial)
        if got != sha256:
            partial.unlink()
            raise SystemExit(f"{url}: SHA-256 {got}, expected {sha256}")
        partial.replace(archive)
    target = sources / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        _extract(tar, target)
    (inner,) = target.iterdir()
    return inner


def _patch_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{path}: the text to patch is not there once")
    path.write_text(text.replace(old, new))


def _patch_dav1d_for_msvc(dav1d: Path) -> None:
    """Two changes for MSVC.

    Let its preprocessor read dav1d's stand-in ``stdatomic.h``. The header
    asks ``defined(__clang__) && __has_include_next(...)``, which is false
    for ``cl``. Current ``cl`` still rejects the undefined
    ``__has_include_next`` (C7780), so the test becomes ``0``: the same
    answer, for the only compiler this build uses on Windows.

    Link the C runtime statically (``b_vscrt=mt``), as every other library
    here does. libavif runs dav1d's meson with fixed options, so the default
    goes in dav1d's ``project()``.
    """
    _patch_once(
        dav1d / "include" / "compat" / "msvc" / "stdatomic.h",
        "#if defined(__clang__) && __has_include_next(<stdatomic.h>)",
        "#if 0 /* libpixlstash: cl, never clang-cl */",
    )
    _patch_once(
        dav1d / "meson.build",
        "    default_options: ['c_std=c99',\n",
        "    default_options: ['c_std=c99', 'b_vscrt=mt',\n",
    )


def _checkout(name: str, target: Path) -> Path:
    url, commit = CHECKOUTS[name]
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    _run(["git", "init", "-q"], target)
    _run(["git", "fetch", "-q", "--depth", "1", url, commit], target)
    _run(
        ["git", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"],
        target,
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=target,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != commit:
        raise SystemExit(f"{url}: checked out {head}, expected {commit}")
    return target


def _patch_libavif_unknown_properties(avif: Path) -> None:
    """Do not copy the item properties libavif does not know to each item.

    An item can name one property many times, and many items can name the same
    one. libavif copies the property's data each time, for a caller that reads
    ``avifImage::properties``. Nothing here reads it, so the copies are left
    out. An item with an unknown property that it marks as essential is still
    ignored.

    libavif's open pull request 3466 keeps the property and stores its data
    once. This change can go when a release has that.
    """
    _patch_once(
        avif / "src" / "read.c",
        """\
                // Will be forwarded to the user through avifImage::properties.
                avifProperty * dstProp = (avifProperty *)avifArrayPush(&item->properties);
                AVIF_CHECKERR(dstProp != NULL, AVIF_RESULT_OUT_OF_MEMORY);
                dstProp->isOpaque = AVIF_TRUE;
                memcpy(dstProp->type, srcProp->type, sizeof(dstProp->type));
                memcpy(dstProp->u.opaque.usertype, srcProp->u.opaque.usertype, sizeof(dstProp->u.opaque.usertype));
                AVIF_CHECKRES(
                    avifRWDataSet(&dstProp->u.opaque.boxPayload, srcProp->u.opaque.boxPayload.data, srcProp->u.opaque.boxPayload.size));
""",
        """\
                // libpixlstash: nothing reads unknown properties, so they are not copied to the item.
""",
    )


def _patch_libavif_joined_data(avif: Path) -> None:
    """Free an item's joined data as soon as nothing reads it.

    When the file holds an item's data in several places, libavif joins them in
    a new buffer. It made the buffers of all the tiles before it decoded the
    first one, and kept each buffer until the file was closed. Now:

    - A tile's data is read just before the tile is decoded.
    - The buffer goes to dav1d, which frees it when no frame needs it any more.
      This is only for a file with one picture, because the layers of a
      progressive one share the buffer. Freeing it straight after the decode
      would be too early: dav1d can still hold a part of a frame that the data
      did not finish.
    - The buffer of an EXIF or XMP item is freed once the picture has its copy.

    An item that is read again is joined again.
    """
    read = avif / "src" / "read.c"
    _patch_once(
        read,
        """\
            sample->partialData = item->partialMergedExtents;
""",
        """\
            sample->partialData = item->partialMergedExtents;
            if (item->ownsMergedExtents && !partialByteCount && !offset && decoder->imageCount == 1) {
                // libpixlstash: the sample takes the joined data over from the item.
                sample->ownsData = AVIF_TRUE;
                sample->partialData = AVIF_FALSE;
                item->ownsMergedExtents = AVIF_FALSE;
                memset(&item->mergedExtents, 0, sizeof(item->mergedExtents));
            }
""",
    )
    _patch_once(
        read,
        """\

        avifDecodeSample * sample = &tile->input->samples.sample[nextImageIndex];
        avifResult prepareResult = avifDecoderPrepareSample(decoder, sample, 0);
        if (prepareResult != AVIF_RESULT_OK) {
            return prepareResult;
        }
""",
        "",
    )
    _patch_once(
        read,
        """\
        const avifDecodeSample * sample = &tile->input->samples.sample[nextImageIndex];
        if (sample->data.size < sample->size) {
""",
        """\
        avifDecodeSample * sample = &tile->input->samples.sample[nextImageIndex];
        // libpixlstash: read here, not for all tiles before the first decode.
        AVIF_CHECKRES(avifDecoderPrepareSample(decoder, sample, 0));
        if (sample->data.size < sample->size) {
""",
    )
    _patch_once(
        read,
        """\
            AVIF_CHECKRES(avifImageSetMetadataXMP(image, xmpContents.data, xmpContents.size));
        }
""",
        """\
            AVIF_CHECKRES(avifImageSetMetadataXMP(image, xmpContents.data, xmpContents.size));
        }
        if (item->ownsMergedExtents) {
            avifRWDataFree(&item->mergedExtents); // libpixlstash: the image has its own copy.
        }
""",
    )
    dav1d = avif / "src" / "codec_dav1d.c"
    _patch_once(
        dav1d,
        """\
    // This data is owned by the decoder; nothing to free here
    (void)buf;
    (void)cookie;
""",
        """\
    (void)buf;
    avifFree(cookie); // libpixlstash: the data the sample handed over, or NULL.
""",
    )
    _patch_once(
        dav1d,
        """\
    if (dav1d_data_wrap(&dav1dData, sample->data.data, sample->data.size, avifDav1dFreeCallback, NULL) != 0) {
        return AVIF_FALSE;
    }
""",
        """\
    void * handedOver = sample->ownsData ? (void *)sample->data.data : NULL;
    if (dav1d_data_wrap(&dav1dData, sample->data.data, sample->data.size, avifDav1dFreeCallback, handedOver) != 0) {
        return AVIF_FALSE;
    }
    if (handedOver) {
        // libpixlstash: dav1d frees the data now. The sample is read again if it is decoded again.
        memset(&((avifDecodeSample *)sample)->data, 0, sizeof(sample->data));
        ((avifDecodeSample *)sample)->ownsData = AVIF_FALSE;
    }
""",
    )


def _patch_libavif_empty_extents(avif: Path) -> None:
    """Keep one of an item's extents when they take no space in the file.

    An extent is a place in the file where an item has data. The file can say
    that its index, offset and length take 0 bytes each. An item's extents are
    then all the same and empty, and it can claim 65,535 of them in 6 bytes.
    libavif stored each one. One is enough to mark the item as listed.

    libavif's open pull request 3372 refuses such a file. That is not used: the
    pictures of an animation do not need these items, and Pillow opens it.
    """
    _patch_once(
        avif / "src" / "read.c",
        """\
        for (int extentIter = 0; extentIter < extentCount; ++extentIter) {
""",
        """\
        if (extentCount > 1 && !indexSize && !offsetSize && !lengthSize) {
            extentCount = 1; // libpixlstash: the others are the same and empty.
        }
        for (int extentIter = 0; extentIter < extentCount; ++extentIter) {
""",
    )


def _cmake(
    source: Path, build: Path, prefix: Path, options: list[str], jobs: int
) -> None:
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    _run(
        [
            "cmake",
            str(source),
            "-G",
            "Ninja",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            "-DCMAKE_C_VISIBILITY_PRESET=hidden",
            "-DCMAKE_CXX_VISIBILITY_PRESET=hidden",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            # Windows: the C and C++ runtimes linked in statically, so the
            # module needs no msvcp140.dll, which Python does not ship and a
            # clean Windows lacks. The Rust side matches (.cargo/config.toml).
            *(
                [
                    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
                    "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW",
                ]
                if sys.platform == "win32"
                else []
            ),
            *options,
        ],
        build,
        _build_env(),
    )
    _run(["cmake", "--build", ".", "--parallel", str(jobs)], build, _build_env())
    _run(["cmake", "--install", "."], build)


def _copy_built(build: Path, prefix: Path, name: str) -> None:
    """Put a static library libavif built but did not install into the prefix."""
    found = [
        p for p in build.rglob(f"*{name}.a") if p.name in (f"lib{name}.a", f"{name}.a")
    ]
    found += [p for p in build.rglob(f"{name}.lib")]
    if not found:
        raise SystemExit(f"libavif's build made no static {name} library")
    shutil.copy2(found[0], prefix / "lib" / found[0].name)


def _msvc_names(prefix: Path) -> None:
    """Give each library the name Rust's MSVC linker looks for, ``NAME.lib``.

    CMake names some ``libNAME.lib``, and meson names dav1d ``libdav1d.a``
    even when MSVC's ``lib.exe`` made it. Either is the same COFF archive.
    """
    lib = prefix / "lib"
    for name in LINK_ORDER:
        wanted = lib / f"{name}.lib"
        if wanted.exists():
            continue
        for other in (f"lib{name}.lib", f"lib{name}.a"):
            if (lib / other).exists():
                shutil.copy2(lib / other, wanted)
                break
        else:
            raise SystemExit(f"no static {name} library in {lib}")


def _check_tools() -> None:
    """Stop at once, naming each missing tool, rather than partway through."""
    tools = ["cmake", "ninja", "meson", "git"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        tools.append("nasm")  # dav1d's assembly; arm64 needs none
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        raise SystemExit(
            f"native/build.py needs {', '.join(missing)} on PATH. meson and "
            'ninja come from pip: pip install "meson==1.6.1" "ninja==1.13.0". '
            "cmake, git and nasm come from the system's package manager."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", type=Path, default=CRATE / "target" / "native")
    parser.add_argument("--work", type=Path, default=CRATE / "target" / "native-build")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()
    _check_tools()
    prefix, work = args.prefix.resolve(), args.work.resolve()
    downloads, sources, builds = work / "downloads", work / "src", work / "build"
    for folder in (downloads, sources, builds):
        folder.mkdir(parents=True, exist_ok=True)
    if prefix.exists():
        # Only a folder this script made, or an empty one, is cleared: a
        # mistyped --prefix must not delete anything else.
        if any(prefix.iterdir()) and not (prefix / "native.json").is_file():
            raise SystemExit(
                f"{prefix} is not empty and was not made by build.py; "
                "give an empty or new folder as --prefix"
            )
        shutil.rmtree(prefix)
    (prefix / "lib").mkdir(parents=True)
    # The marker goes in first, so a run that stops part way leaves a
    # folder the next run may clear. The full record replaces it at the end.
    (prefix / "native.json").write_text('{"complete": false}\n')

    de265 = _tarball("libde265", downloads, sources)
    _cmake(
        de265,
        builds / "libde265",
        prefix,
        [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DENABLE_SDL=OFF",
            "-DENABLE_DECODER=OFF",
            "-DENABLE_ENCODER=OFF",
        ],
        args.jobs,
    )
    heif = _tarball("libheif", downloads, sources)
    _cmake(
        heif,
        builds / "libheif",
        prefix,
        ["-DCMAKE_BUILD_TYPE=Release", *LIBHEIF_OPTIONS],
        args.jobs,
    )

    avif = _checkout("libavif", sources / "libavif")
    dav1d = _checkout("dav1d", avif / "ext" / "dav1d")
    if sys.platform == "win32":
        _patch_dav1d_for_msvc(dav1d)
    _checkout("libyuv", avif / "ext" / "libyuv")
    _patch_libavif_unknown_properties(avif)
    _patch_libavif_joined_data(avif)
    _patch_libavif_empty_extents(avif)
    _cmake(avif, builds / "libavif", prefix, LIBAVIF_OPTIONS, args.jobs)
    for name in ("yuv", "dav1d"):
        if not any((prefix / "lib").glob(f"*{name}.*")):
            _copy_built(builds / "libavif", prefix, name)

    _cmake(HERE, builds / "shim", prefix, ["-DCMAKE_BUILD_TYPE=Release"], args.jobs)
    if sys.platform == "win32":
        _msvc_names(prefix)
    # Each library's own licence text, which a built wheel must carry.
    licences = prefix / "licenses"
    licences.mkdir()
    for name, text in {
        "libde265": de265 / "COPYING",
        "libheif": heif / "COPYING",
        "libavif": avif / "LICENSE",
        "dav1d": avif / "ext" / "dav1d" / "COPYING",
        "libyuv": avif / "ext" / "libyuv" / "LICENSE",
    }.items():
        shutil.copy2(text, licences / f"{name}.txt")
    # build.rs refuses a prefix whose shim, or whose pinned versions and
    # options, are not the ones in the tree.
    shutil.copy2(HERE / "avif_shim.c", prefix / "avif_shim.c")
    shutil.copy2(HERE / "build.py", prefix / "build.py")
    (prefix / "link.txt").write_text("\n".join(LINK_ORDER) + "\n")
    (prefix / "native.json").write_text(
        json.dumps(
            {"link": LINK_ORDER, "tarballs": TARBALLS, "checkouts": CHECKOUTS}, indent=2
        )
        + "\n"
    )
    print(f"native libraries in {prefix}", file=sys.stderr)


if __name__ == "__main__":
    main()
