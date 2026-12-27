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


def _patch_libavif_item_search(avif: Path) -> None:
    """Find an item by its id without reading the whole list of items.

    A file can list a great many items in little space. For each entry that
    named an item, libavif searched its list from the start, so a file with
    twice the entries took four times as long to open. Four more steps did
    the same. Now:

    - The items are also in a tree, by the bits of their ids. A search takes
      at most 33 steps, whatever ids the file has. The list and its order stay.
    - The search for an id no item has uses the tree.
    - The search for the alpha item of each grid cell, and for the inputs of
      each tone-mapped item, reads only the items that name that cell or item.
    - The search for a sample transform item is left out, as nothing here asks
      for one. libavif found it and then did not use it.

    The tree needs no memory of its own, so there is nothing more that can fail
    or that must be freed. libavif's open pull requests 3466 and 3550 make the
    first two searches fast in other ways.
    """
    read = avif / "src" / "read.c"
    _patch_once(
        read,
        """\
    struct avifMeta * meta; // Unowned; A back-pointer for convenience
""",
        """\
    struct avifMeta * meta; // Unowned; A back-pointer for convenience
    struct avifDecoderItem * idChild[2]; // libpixlstash: see avifMetaFindItemSlot()
    uint32_t firstLink;                  // libpixlstash: see avifMetaLinkItems()
    uint32_t nextLink;                   // libpixlstash: see avifMetaLinkItems()
""",
    )
    _patch_once(
        read,
        """\
    avifDecoderItemArray items;
""",
        """\
    avifDecoderItemArray items;
    avifDecoderItem * itemsByID; // libpixlstash: see avifMetaFindItemSlot()
""",
    )
    _patch_once(
        read,
        """\
static avifResult avifMetaFindOrCreateItem(avifMeta * meta, uint32_t itemID, avifDecoderItem ** item)
{
    *item = NULL;
    AVIF_ASSERT_OR_RETURN(itemID != 0);

    for (uint32_t i = 0; i < meta->items.count; ++i) {
        if (meta->items.item[i]->id == itemID) {
            *item = meta->items.item[i];
            return AVIF_RESULT_OK;
        }
    }
""",
        """\
// libpixlstash: returns the place that points to the item with this ID. It holds NULL if there is no
// such item. The items form a binary tree: each step down takes the next bit of the ID, lowest first.
// Two items cannot share all 32 bits, so there are at most 33 steps. Places are inside |meta| and the
// items, which do not move when |meta->items| grows.
static avifDecoderItem ** avifMetaFindItemSlot(avifMeta * meta, uint32_t itemID)
{
    avifDecoderItem ** slot = &meta->itemsByID;
    for (uint32_t bits = itemID; *slot != NULL && (*slot)->id != itemID; bits >>= 1) {
        slot = &(*slot)->idChild[bits & 1];
    }
    return slot;
}

// libpixlstash: for each item, links the items that name it in dimgForID (or else in auxForID), in the
// order of |meta->items|. The links are indices in |meta->items|. UINT32_MAX ends them.
static void avifMetaLinkItems(avifMeta * meta, avifBool byDimgForID)
{
    for (uint32_t i = 0; i < meta->items.count; ++i) {
        meta->items.item[i]->firstLink = UINT32_MAX;
    }
    for (uint32_t i = meta->items.count; i > 0; --i) {
        avifDecoderItem * item = meta->items.item[i - 1];
        avifDecoderItem * named = *avifMetaFindItemSlot(meta, byDimgForID ? item->dimgForID : item->auxForID);
        if (named != NULL) {
            item->nextLink = named->firstLink;
            named->firstLink = i - 1;
        }
    }
}

static avifResult avifMetaFindOrCreateItem(avifMeta * meta, uint32_t itemID, avifDecoderItem ** item)
{
    *item = NULL;
    AVIF_ASSERT_OR_RETURN(itemID != 0);

    avifDecoderItem ** slot = avifMetaFindItemSlot(meta, itemID);
    if (*slot != NULL) {
        *item = *slot;
        return AVIF_RESULT_OK;
    }
""",
    )
    _patch_once(
        read,
        """\
    (*item)->id = itemID;
    (*item)->meta = meta;
""",
        """\
    (*item)->id = itemID;
    (*item)->meta = meta;
    *slot = *item;
""",
    )
    _patch_once(
        read,
        """\
        uint32_t newItemID = 0;
        avifBool isUsed;
        do {
            ++newItemID;
            isUsed = AVIF_FALSE;
            for (uint32_t i = 0; i < meta->items.count; ++i) {
                if (meta->items.item[i]->id == newItemID) {
                    isUsed = AVIF_TRUE;
                    break;
                }
            }
        } while (isUsed && newItemID != 0);
""",
        """\
        uint32_t newItemID = 1;
        while (*avifMetaFindItemSlot(meta, newItemID) != NULL) {
            ++newItemID;
        }
""",
    )
    _patch_once(
        read,
        """\
    uint32_t alphaItemCount = 0;
""",
        """\
    uint32_t alphaItemCount = 0;
    avifMetaLinkItems(meta, /*byDimgForID=*/AVIF_FALSE);
""",
    )
    _patch_once(
        read,
        """\
            for (uint32_t j = 0; j < meta->items.count; ++j) {
""",
        """\
            for (uint32_t j = item->firstLink; j != UINT32_MAX; j = meta->items.item[j]->nextLink) {
""",
    )
    _patch_once(
        read,
        """\
                                                         uint32_t * gainMapItemID)
{
""",
        """\
                                                         uint32_t * gainMapItemID)
{
    avifMetaLinkItems(data->meta, /*byDimgForID=*/AVIF_TRUE);
""",
    )
    _patch_once(
        read,
        """\
            for (uint32_t otherItemIndex = 0; otherItemIndex < data->meta->items.count; ++otherItemIndex) {
                avifDecoderItem * otherItem = data->meta->items.item[otherItemIndex];
""",
        """\
            avifDecoderItem * otherItem;
            for (uint32_t i = item->firstLink; i != UINT32_MAX; i = otherItem->nextLink) {
                otherItem = data->meta->items.item[i];
""",
    )
    _patch_once(
        read,
        """\
        avifDecoderItem * const sampleTransformItem = avifDecoderDataFindSampleTransformImageItem(data);
""",
        """\
        // libpixlstash: search only if the caller asks for it.
        avifDecoderItem * const sampleTransformItem = (decoder->imageContentToDecode & AVIF_IMAGE_CONTENT_SAMPLE_TRANSFORMS)
                                                          ? avifDecoderDataFindSampleTransformImageItem(data)
                                                          : NULL;
""",
    )


def _patch_libavif_property_room(avif: Path) -> None:
    """Make room for the properties of an item when it has them.

    libavif made room for 16 properties, 1,152 bytes, for each item, and a file
    names an item in 4 bytes. So a 5 MB file took up to 1.8 GB. Now there is
    room for one property, and it doubles when it is full. The room for the
    properties of each entry of a track's ``stsd`` box changes the same way.
    """
    for owner in ("(*item)", "description"):
        _patch_once(
            avif / "src" / "read.c",
            f"avifArrayCreate(&{owner}->properties, sizeof(avifProperty), 16)",
            f"avifArrayCreate(&{owner}->properties, sizeof(avifProperty), 1)",
        )


def _patch_libavif_chunk_search(avif: Path) -> None:
    """Find the entry of ``stsc`` for each chunk without reading them all.

    ``stsc`` says how many frames each chunk of a track holds. libavif read
    its entries from the end for each chunk, twice. The entries of one box
    rise, so a binary search finds the same one.
    """
    read = avif / "src" / "read.c"
    _patch_once(
        read,
        """\
    uint32_t sampleCount = 0;
    for (int sampleToChunkIndex = sampleToChunks->count - 1; sampleToChunkIndex >= 0; --sampleToChunkIndex) {
        const avifSampleTableSampleToChunk * sampleToChunk = &sampleToChunks->sampleToChunk[sampleToChunkIndex];
        if (sampleToChunk->firstChunk <= (chunkIndex + 1)) {
            sampleCount = sampleToChunk->samplesPerChunk;
            break;
        }
    }
    return sampleCount;
""",
        """\
    // libpixlstash: firstChunk rises, see avifParseSampleToChunkBox(). |begin| ends as the number of
    // entries that start at this chunk or before it. The last of them is the one for this chunk.
    uint32_t begin = 0;
    uint32_t end = sampleToChunks->count;
    while (begin < end) {
        const uint32_t middle = begin + (end - begin) / 2;
        if (sampleToChunks->sampleToChunk[middle].firstChunk <= (chunkIndex + 1)) {
            begin = middle + 1;
        } else {
            end = middle;
        }
    }
    return (begin > 0) ? sampleToChunks->sampleToChunk[begin - 1].samplesPerChunk : 0;
""",
    )
    _patch_once(
        read,
        """\
    uint32_t prevFirstChunk = 0;
""",
        """\
    uint32_t prevFirstChunk = 0;
    if (entryCount > 0) {
        // libpixlstash: a second box starts at chunk 1 again, so no chunk uses the entries before it.
        // Without them, firstChunk rises through the whole array.
        sampleTable->sampleToChunks.count = 0;
    }
""",
    )


def _patch_libavif_metadata_search(avif: Path) -> None:
    """Read the bytes of an AVIF's Exif and XMP items once, not once per item.

    Thousands of items can name the same bytes. libavif joined, searched and
    copied them for each item, and then kept only the last Exif and the last
    XMP. Now it goes through the items twice:

    - The first round checks every item, in the same order and for the same
      errors, and copies nothing. The search for the TIFF header skips the
      blocks of 256 bytes in which an earlier item found that none ends.
    - The second round reads the two items that are kept, as before.

    The search reads the file as one buffer, as ``avif_shim.c`` gives it to
    libavif. libavif has no change for this, in a release or in a pull request.
    """
    read = avif / "src" / "read.c"
    _patch_once(
        read,
        """\
    avifRWData idat;

""",
        """\
    avifRWData idat;
    avifRWData cleanBlocks; // libpixlstash: see avifDecoderItemCheckExif()

""",
    )
    _patch_once(
        read,
        """\
    avifRWDataFree(&meta->idat);
    avifArrayDestroy(&meta->sampleTransformExpression);
""",
        """\
    avifRWDataFree(&meta->idat);
    avifRWDataFree(&meta->cleanBlocks);
    avifArrayDestroy(&meta->sampleTransformExpression);
""",
    )
    _patch_once(
        read,
        """\
    if (item->mergedExtents.data && !item->partialMergedExtents) {
""",
        """\
    // libpixlstash: if |outData| is NULL, this only checks that the item can be read.
    if (outData != NULL && item->mergedExtents.data && !item->partialMergedExtents) {
""",
    )
    _patch_once(
        read,
        """\
    if (!singlePersistentBuffer) {
""",
        """\
    if (!singlePersistentBuffer && outData != NULL) {
""",
    )
    _patch_once(
        read,
        """\
        } else {
            AVIF_ASSERT_OR_RETURN(item->ownsMergedExtents);
""",
        """\
        } else if (outData != NULL) {
            AVIF_ASSERT_OR_RETURN(item->ownsMergedExtents);
""",
    )
    _patch_once(
        read,
        """\
    outData->data = item->mergedExtents.data + offset;
    outData->size = readOutputSize;
""",
        """\
    if (outData == NULL) {
        return AVIF_RESULT_OK;
    }
    outData->data = item->mergedExtents.data + offset;
    outData->size = readOutputSize;
""",
    )
    _patch_once(
        read,
        """\
// If colorId == 0 (a sentinel value as item IDs must be nonzero), accept any found EXIF/XMP metadata. Passing in 0
""",
        """\
// libpixlstash: makes the checks of avifDecoderFindMetadata() on an Exif item that can be read, without joining its
// extents. clean[i] is the number of blocks, from block i on, in which other items found that no TIFF header ends.
static avifResult avifDecoderItemCheckExif(const avifDecoderItem * item, avifIO * io)
{
    avifRWData * cleanBlocks = &item->meta->cleanBlocks; // The blocks of the file, then those of idat.
    const size_t blockCount = (size_t)io->sizeHint / 256 + 1;
    if (cleanBlocks->data == NULL) {
        AVIF_CHECKRES(avifRWDataRealloc(cleanBlocks, 2 * blockCount * sizeof(size_t)));
        memset(cleanBlocks->data, 0, cleanBlocks->size);
    }
    size_t * clean = (size_t *)cleanBlocks->data + (item->idatStored ? blockCount : 0);
    avifROData raw = { item->meta->idat.data, item->meta->idat.size };
    if (!item->idatStored) {
        AVIF_CHECKRES(io->read(io, 0, 0, (size_t)io->sizeHint, &raw));
    }
    uint32_t declared = 0; // The first four bytes of the item, exif_tiff_header_offset.
    uint32_t last = 0;     // The last four bytes so far.
    size_t place = 0;      // The place in the item.
    for (uint32_t extentIter = 0; extentIter < item->extents.count; ++extentIter) {
        const avifExtent * extent = &item->extents.extent[extentIter];
        for (size_t i = 0; i < extent->size; ++i, ++place) {
            const size_t at = (size_t)extent->offset + i;
            if (at % 256 == 0 && i >= 3 && place >= 7 && clean[at / 256] > 0 && extent->size - i >= 256) {
                const size_t skip = AVIF_MIN(clean[at / 256], (extent->size - i) / 256) * 256;
                clean[at / 256] += clean[at / 256 + clean[at / 256]]; // The next item skips more at once.
                last = (raw.data[at + skip - 3] << 16) | (raw.data[at + skip - 2] << 8) | raw.data[at + skip - 1];
                i += skip - 1;
                place += skip - 1;
                continue;
            }
            last = (last << 8) | raw.data[at];
            if (place == 3) {
                declared = last;
            } else if (place >= 7 && (last == 0x49492A00 || last == 0x4D4D002A)) { // "II*\\0" or "MM\\0*"
                // As in avifGetExifTiffHeaderOffset(), a header in the last four bytes does not count.
                const avifBool counts = place - 3 < AVIF_MIN(item->size - 4, UINT32_MAX);
                return (counts && place - 7 == declared) ? AVIF_RESULT_OK : AVIF_RESULT_INVALID_EXIF_PAYLOAD;
            }
            if (at % 256 == 255 && i >= 258 && place >= 262) {
                clean[at / 256] = 1;
            }
        }
    }
    return AVIF_RESULT_INVALID_EXIF_PAYLOAD;
}

// If colorId == 0 (a sentinel value as item IDs must be nonzero), accept any found EXIF/XMP metadata. Passing in 0
""",
    )
    _patch_once(
        read,
        """\
        // Nothing to do!
        return AVIF_RESULT_OK;
    }

    for (uint32_t itemIndex = 0; itemIndex < meta->items.count; ++itemIndex) {
        avifDecoderItem * item = meta->items.item[itemIndex];
        if (!item->size) {
""",
        """\
        // Nothing to do!
        return AVIF_RESULT_OK;
    }

    // libpixlstash: |image| keeps the last Exif item and the last XMP item. Round 0 checks every item, and round 1
    // reads those two.
    const avifDecoderItem * lastExif = NULL;
    const avifDecoderItem * lastXMP = NULL;
    for (int round = 0; round < 2; ++round)
    for (uint32_t itemIndex = 0; itemIndex < meta->items.count; ++itemIndex) {
        avifDecoderItem * item = meta->items.item[itemIndex];
        if (!item->size || (round == 1 && item != lastExif && item != lastXMP)) {
""",
    )
    _patch_once(
        read,
        """\
            avifROData exifContents;
""",
        """\
            if (round == 0) {
                AVIF_CHECKRES(avifDecoderItemRead(item, decoder->io, NULL, 0, 0, &decoder->diag));
                AVIF_CHECKRES(avifDecoderItemCheckExif(item, decoder->io));
                lastExif = item;
                continue;
            }
            avifROData exifContents;
""",
    )
    _patch_once(
        read,
        """\
            avifROData xmpContents;
""",
        """\
            if (round == 0) {
                AVIF_CHECKRES(avifDecoderItemRead(item, decoder->io, NULL, 0, 0, &decoder->diag));
                lastXMP = item;
                continue;
            }
            avifROData xmpContents;
""",
    )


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
    _patch_libavif_item_search(avif)
    _patch_libavif_property_room(avif)
    _patch_libavif_chunk_search(avif)
    _patch_libavif_metadata_search(avif)
    _checkout("libyuv", avif / "ext" / "libyuv")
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
