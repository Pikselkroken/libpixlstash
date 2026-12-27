"""HEIC and HEIF through libheif, AVIF through libavif, against Pillow.

The backend opens HEIC and HEIF with pillow-heif's plugin and AVIF with
Pillow's own, then turns the picture upright with ``exif_transposed``. The
crate links the same libraries at the same versions, so the pixels and the
orientation must be exactly the same, for whole files and for damaged ones.

The files are written here with the encoders pillow-heif (x265) and Pillow
(aom) ship, so each case is known: every chroma layout, odd sizes, alpha,
premultiplied alpha, grey, 10 and 12 bits, grids, rotation boxes, and EXIF
and XMP orientations with and without them.
"""

import functools
import importlib.metadata
import io
import os
import random
import struct
import sys
import tempfile
import time

import libpixlstash
import numpy as np
import pillow_heif
import pytest
from PIL import Image

from reference import exif_transposed
from test_decode import _decode_under_a_memory_limit, linux_only

pillow_heif.register_heif_opener()


def _picture(
    width: int, height: int, channels: int = 3, deep: bool = False
) -> np.ndarray:
    """A gradient with noise, so chroma and edges matter."""
    rng = np.random.default_rng(width * 1000 + height + channels)
    y, x = np.mgrid[0:height, 0:width]
    base = [
        x * 255 // max(width - 1, 1),
        y * 255 // max(height - 1, 1),
        (x + y) * 7 % 256,
    ]
    base += [(x * y) % 256] * (channels - 3)
    pixels = np.clip(
        np.stack(base, -1) + rng.integers(-40, 40, (height, width, channels)), 0, 255
    )
    pixels = pixels.astype(np.uint8)
    if deep:
        low = rng.integers(0, 256, pixels.shape, dtype=np.uint16)
        return (pixels.astype(np.uint16) << 8) | low
    return pixels


def _exif(orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    return exif.tobytes()


def _patch_exif_orientation(data: bytes, value: int) -> bytes:
    """Set the EXIF orientation entry, which must hold 1, to `value`, in
    place: a file whose EXIF says one thing and whose boxes another."""
    little = b"\x12\x01\x03\x00\x01\x00\x00\x00\x01\x00"
    big = b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x01"
    assert data.count(little) + data.count(big) == 1
    if little in data:
        return data.replace(little, little[:8] + bytes([value, 0]))
    return data.replace(big, big[:8] + bytes([0, value]))


def _heif_cases(folder: str) -> list[str]:
    names = []

    def save(name, picture, **options):
        picture.save(os.path.join(folder, name), **options)
        names.append(name)

    for width, height in [(97, 61), (64, 64), (1, 1), (2, 3), (513, 257)]:
        for chroma in (420, 422, 444):
            save(
                f"rgb_{width}x{height}_{chroma}.heic",
                Image.fromarray(_picture(width, height)),
                quality=80,
                chroma=chroma,
            )
    save(
        "lossless_444.heic", Image.fromarray(_picture(160, 90)), quality=-1, chroma=444
    )
    save("rgba.heic", Image.fromarray(_picture(97, 61, 4), "RGBA"), quality=80)
    # Premultiplied alpha opens as RGBa, which Pillow un-premultiplies.
    premultiplied = pillow_heif.from_bytes(
        "RGBa", (97, 61), _picture(97, 61, 4).tobytes()
    )
    premultiplied.save(os.path.join(folder, "rgba_premultiplied.heic"), quality=80)
    names.append("rgba_premultiplied.heic")
    save("grey.heic", Image.fromarray(_picture(97, 61)[..., 0], "L"), quality=80)
    for orientation in range(1, 9):
        save(
            f"orientation_{orientation}.heic",
            Image.fromarray(_picture(97, 61)),
            quality=80,
            exif=_exif(orientation),
        )
    for tile in (64, 128):
        save(
            f"grid_{tile}.heic",
            Image.fromarray(_picture(513, 257)),
            quality=80,
            tile_size=tile,
        )
    save(
        "grid_turned.heic",
        Image.fromarray(_picture(513, 257)),
        quality=80,
        tile_size=128,
        exif=_exif(6),
    )
    for bits, twelve in ((10, False), (12, True)):
        pillow_heif.options.SAVE_HDR_TO_12_BIT = twelve
        try:
            for mode in ("RGB;16", "RGBA;16"):
                channels = 4 if mode.startswith("RGBA") else 3
                deep = pillow_heif.from_bytes(
                    mode, (97, 61), _picture(97, 61, channels, True).tobytes()
                )
                name = f"deep{bits}_{channels}.heic"
                deep.save(os.path.join(folder, name), quality=80)
                names.append(name)
            grey = pillow_heif.from_bytes(
                "I;16", (97, 61), _picture(97, 61, 3, True)[..., 0].copy().tobytes()
            )
            grey.save(os.path.join(folder, f"grey{bits}.heic"), quality=80)
            names.append(f"grey{bits}.heic")
        finally:
            pillow_heif.options.SAVE_HDR_TO_12_BIT = False
    # EXIF that says 6 in a file with no rotation box: pillow-heif resets it
    # to 1, so the picture stays as stored.
    plain = os.path.join(folder, "orientation_1.heic")
    with open(plain, "rb") as file:
        data = file.read()
    with open(os.path.join(folder, "exif_only_6.heic"), "wb") as file:
        file.write(_patch_exif_orientation(data, 6))
    names.append("exif_only_6.heic")
    # XMP orientations in both forms, which pillow-heif removes, and one in
    # a form it does not remove, which Pillow then reads.
    picture = Image.fromarray(_picture(97, 61))
    for name, xmp in {
        "xmp_attribute.heic": b'<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>',
        "xmp_element.heic": b"<x:xmpmeta><tiff:Orientation>3</tiff:Orientation></x:xmpmeta>",
        "xmp_spaced.heic": b"<x:xmpmeta><tiff:Orientation>8 </tiff:Orientation></x:xmpmeta>",
        "xmp_latin1.heic": b'<x:xmpmeta caf\xe9="1"><rdf:Description tiff:Orientation="1"/></x:xmpmeta>',
        "xmp_tail.heic": b'<x:xmpmeta tiff:Orientation="5"/>\x00tiff:Orientation="7"',
    }.items():
        save(name, picture, quality=80, xmp=xmp)
    # Text that is not UTF-8, with no orientation before the last NUL and
    # one after it. pillow-heif's save would cut it at the NUL, so the
    # latin-1 byte goes in after saving.
    xmp = b'<x cafe="1"/>\x00<x tiff:Orientation="6"/>'
    save("xmp_latin1_tail.heic", picture, quality=80, xmp=xmp)
    path = os.path.join(folder, "xmp_latin1_tail.heic")
    with open(path, "rb") as file:
        data = file.read()
    assert data.count(xmp) == 1
    with open(path, "wb") as file:
        file.write(data.replace(xmp, xmp.replace(b"cafe", b"caf\xe9")))
    return names


def _avif_cases(folder: str) -> list[str]:
    names = []

    def save(name, picture, **options):
        picture.save(os.path.join(folder, name), **options)
        names.append(name)

    for width, height in [(97, 61), (64, 64), (1, 1), (2, 3), (513, 257)]:
        for sub in ("4:2:0", "4:2:2", "4:4:4", "4:0:0"):
            picture = Image.fromarray(_picture(width, height))
            save(
                f"rgb_{width}x{height}_{sub[::2]}.avif",
                picture,
                quality=75,
                subsampling=sub,
            )
    picture = Image.fromarray(_picture(97, 61))
    save("limited.avif", picture, quality=75, range="limited")
    save("lossless.avif", picture, quality=100, subsampling="4:4:4")
    save("rgba.avif", Image.fromarray(_picture(97, 61, 4), "RGBA"), quality=75)
    rgba = Image.fromarray(_picture(97, 61, 4), "RGBA")
    save("rgba_premultiplied.avif", rgba, quality=75, alpha_premultiplied=True)
    save("grey.avif", Image.fromarray(_picture(97, 61)[..., 0], "L"), quality=75)
    for orientation in range(1, 9):
        save(
            f"orientation_{orientation}.avif",
            picture,
            quality=75,
            exif=_exif(orientation),
        )
    # EXIF that says 6 with no rotation box: Pillow writes the boxes' 1 over
    # it. Pillow's writer moves an orientation out of the EXIF and into the
    # boxes, so a 4-byte Make entry is turned into an orientation entry.
    make = Image.Exif()
    make[0x010F] = "cam"
    save("make.avif", picture, quality=75, exif=make.tobytes())
    with open(os.path.join(folder, "make.avif"), "rb") as file:
        data = file.read()
    entry = b"\x01\x0f\x00\x02\x00\x00\x00\x04cam\x00"
    assert data.count(entry) == 1
    with open(os.path.join(folder, "exif_only_6.avif"), "wb") as file:
        file.write(
            data.replace(entry, b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00")
        )
    names.append("exif_only_6.avif")
    # XMP with no EXIF and no boxes: Pillow reads it.
    save("xmp_3.avif", picture, quality=75, xmp=b'<x:xmpmeta tiff:Orientation="3"/>')
    return names


@pytest.fixture(scope="module")
def heif_files(tmp_path_factory) -> tuple[str, list[str]]:
    folder = str(tmp_path_factory.mktemp("heif"))
    return folder, _heif_cases(folder)


@pytest.fixture(scope="module")
def avif_files(tmp_path_factory) -> tuple[str, list[str]]:
    folder = str(tmp_path_factory.mktemp("avif"))
    return folder, _avif_cases(folder)


def _backend(path: str) -> np.ndarray | str:
    """What the backend gets: the upright RGB pixels, or the error."""
    try:
        with Image.open(path) as picture:
            return np.asarray(exif_transposed(picture).convert("RGB"))
    except Exception as error:  # noqa: BLE001 - any refusal counts as one
        return f"{type(error).__name__}: {error}"


def _ours(path: str) -> np.ndarray | str:
    try:
        return libpixlstash.read(path, upright=True)[0]
    except (ValueError, MemoryError) as error:
        return f"{type(error).__name__}: {error}"


def _compare(path: str) -> str:
    theirs, ours = _backend(path), _ours(path)
    if isinstance(theirs, str) or isinstance(ours, str):
        assert isinstance(theirs, str) and isinstance(ours, str), (
            f"{path}: Pillow {theirs!s:.200} | ours {ours!s:.200}"
        )
        return "both refuse"
    assert theirs.shape == ours.shape, path
    assert np.array_equal(theirs, ours), (
        f"{path}: {int(np.abs(theirs.astype(int) - ours).max())} levels apart"
    )
    return "same"


def test_every_heif_case_opens_as_in_pillow(heif_files):
    folder, names = heif_files
    assert len(names) == 43
    outcomes = {name: _compare(os.path.join(folder, name)) for name in names}
    assert set(outcomes.values()) == {"same"}


def test_an_exif_orientation_with_no_rotation_box_is_ignored_as_pillow_heif_does(
    heif_files,
):
    folder, _ = heif_files
    pixels, orientation = libpixlstash.read(os.path.join(folder, "exif_only_6.heic"))
    assert orientation == 1
    assert pixels.shape == (61, 97, 3)


def test_an_xmp_orientation_pillow_heif_leaves_is_applied(heif_files):
    folder, _ = heif_files
    _, orientation = libpixlstash.read(os.path.join(folder, "xmp_spaced.heic"))
    assert orientation == 8
    for name in (
        "xmp_attribute.heic",
        "xmp_element.heic",
        "xmp_tail.heic",
        "xmp_latin1_tail.heic",
    ):
        assert libpixlstash.read(os.path.join(folder, name))[1] == 1, name


def test_a_heif_holding_av1_is_refused_as_pillow_heif_refuses_it(tmp_path):
    """pillow-heif's libheif has no AV1 decoder. A file with the HEIF brand
    `mif1` goes to pillow-heif first, which opens it and then fails, so
    Pillow's AVIF plugin never sees it."""
    avif = tmp_path / "picture.avif"
    Image.fromarray(_picture(97, 61)).save(avif, quality=75)
    data = avif.read_bytes()
    assert data[8:12] == b"avif"
    heif = tmp_path / "picture.heif"
    heif.write_bytes(data[:8] + b"mif1" + data[12:])
    assert "both refuse" == _compare(str(heif))
    with pytest.raises(ValueError, match="does not decode this picture"):
        libpixlstash.read(str(heif))


def test_every_avif_case_opens_as_in_pillow(avif_files):
    folder, names = avif_files
    assert len(names) == 36
    outcomes = {name: _compare(os.path.join(folder, name)) for name in names}
    assert set(outcomes.values()) == {"same"}


def test_the_avif_orientation_is_the_one_pillow_writes(avif_files):
    folder, _ = avif_files
    read = lambda name: libpixlstash.read(os.path.join(folder, name))[1]  # noqa: E731
    assert [read(f"orientation_{o}.avif") for o in range(1, 9)] == list(range(1, 9))
    assert read("exif_only_6.avif") == 1
    assert read("xmp_3.avif") == 3


@pytest.mark.parametrize(
    "old, new",
    [
        # libavif accepts bytes before the TIFF header, where the offset in
        # front of the block points past them. Pillow strips only Exif\0\0.
        (b"Exif\x00\x00MM\x00*", b"Exiz\x00\x00MM\x00*"),
        # No TIFF header at all: libavif refuses the file itself.
        (b"MM\x00*", b"XX*\x00"),
    ],
    ids=["pillow refuses", "libavif refuses"],
)
def test_an_avif_whose_exif_pillow_cannot_load_is_refused(
    avif_files, tmp_path, old, new
):
    folder, _ = avif_files
    with open(os.path.join(folder, "make.avif"), "rb") as file:
        data = file.read()
    assert data.count(old) == 1
    broken = tmp_path / "broken_exif.avif"
    broken.write_bytes(data.replace(old, new))
    assert _compare(str(broken)) == "both refuse"


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("kind", ["heif", "avif"])
def test_a_damaged_file_opens_as_in_pillow_or_both_refuse_it(
    heif_files, avif_files, kind, seed
):
    """Cut files and flipped bytes, in the container and in the HEVC or AV1
    stream: the decoders conceal some damage, and must conceal it the same."""
    folder, names = heif_files if kind == "heif" else avif_files
    r = random.Random(seed)
    outcomes = []
    for name in r.sample(names, 6):
        with open(os.path.join(folder, name), "rb") as file:
            data = bytearray(file.read())
        if r.random() < 0.3:
            data = data[: r.randrange(12, len(data))]
        else:
            for _ in range(r.randint(1, 8)):
                at = r.randrange(12, len(data))
                data[at] = r.randrange(256)
        handle, path = tempfile.mkstemp(suffix=f".{kind}")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            outcomes.append(_compare(path))
        finally:
            os.unlink(path)
    assert outcomes


def _box(kind: str, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind.encode()) + body


@functools.cache
def _av1(mode: str) -> tuple[bytes, bytes]:
    """The AV1 frame of a 64x64 picture, and the ``av1C`` box that goes with it."""
    out = io.BytesIO()
    picture = Image.fromarray(_picture(64, 64)).convert(mode)
    picture.save(out, "AVIF", quality=60, speed=10)
    avif = out.getvalue()
    config = avif.index(b"av1C") - 4
    size = struct.unpack_from(">I", avif, config)[0]
    return avif[avif.index(b"mdat") + 4 :], avif[config : config + size]


def _avif_of_items(items, references=(), order="", group=(), places=()) -> bytes:
    """An AVIF that lists ``items``, each an id and a kind. The first is the
    picture: one frame, or a grid of at most 256 rows. The kind of an Exif item
    is its data, as a tuple of the parts to store.

    ``references`` are (type, from id, to ids). ``order`` is the order of the
    boxes that name items, ``group`` the ids in an ``altr`` group, and
    ``places`` more ids for ``iloc``, which says where each item's data is."""
    (colour, colour_config), (grey, grey_config) = _av1("RGB"), _av1("L")
    main = items[0][0]
    cells = sum(len(to) for kind, by, to in references if (kind, by) == ("dimg", main))
    rows = max(1, min(cells, 256))
    columns = max(1, cells // rows)
    grid = struct.pack(">4B2H", 0, 0, rows - 1, columns - 1, columns * 64, rows * 64)
    properties = [
        _box("ispe", struct.pack(">3I", 0, 64, 64)),
        colour_config,
        grey_config,
        _box("auxC", bytes(4), b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0"),
        _box("ispe", struct.pack(">3I", 0, columns * 64, rows * 64)),
    ]
    # The type, data and properties of each kind. 0x80 marks a property a
    # reader must know.
    kinds = {
        "colour": (b"av01", (colour,), b"\1\x82"),
        "alpha": (b"av01", (grey,), b"\1\x83\4"),
        "alpha without av1C": (b"av01", (grey,), b"\1\4"),
        "colour, 40 properties": (b"av01", (colour,), b"\1" * 39 + b"\x82"),
        "grid": (b"grid", (grid,), b"\5"),
    }
    listed = [
        (i, b"Exif", kind, b"")
        if isinstance(kind, tuple)
        else (i, *kinds.get(kind, (kind.encode(), (colour,), b"")))
        for i, kind in items
    ]
    exif = (part for _, kind, parts, _ in listed if kind == b"Exif" for part in parts)
    stored = list(dict.fromkeys([colour, grey, grid, *exif]))
    data = b"".join(stored)

    def meta(start: int) -> bytes:
        """The ``meta`` box, for a file whose data starts at ``start``."""
        at = {
            part: struct.pack(">II", start + data.index(part), len(part))
            for part in stored
        }
        extents = [
            struct.pack(">IHHH", i, 0, 0, len(parts)) + b"".join(at[p] for p in parts)
            for i, _, parts, _ in listed
        ]
        extents += [struct.pack(">IHHH", i, 0, 0, 0) for i in places]
        infos = [
            _box("infe", struct.pack(">IIH4sx", 3 << 24, i, 0, kind))
            for i, kind, _, _ in listed
        ]
        used = [struct.pack(">IB", i, len(p)) + p for i, _, _, p in sorted(listed)]
        named = [
            _box(kind, struct.pack(f">IH{len(to)}I", by, len(to), *to))
            for kind, by, to in references
        ]
        together = struct.pack(f">III{len(group)}I", 0, 99, len(group), *group)
        boxes = {
            "pitm": [struct.pack(">II", 1 << 24, main)],
            "iloc": [struct.pack(">IHI", 2 << 24, 0x4400, len(extents)), *extents],
            "iinf": [struct.pack(">II", 1 << 24, len(infos)), *infos],
            "iref": [struct.pack(">I", 1 << 24), *named],
            "iprp": [
                _box("ipco", *properties),
                _box("ipma", struct.pack(">II", 1 << 24, len(used)), *used),
            ],
            "grpl": [_box("altr", together)] if group else [],
        }
        return _box(
            "meta",
            bytes(4),
            _box("hdlr", bytes(8), b"pict", bytes(13)),
            *(_box(kind, *boxes[kind]) for kind in (order or " ".join(boxes)).split()),
        )

    brands = b"avifmif1miaf" + b"tmap" * any(kind == "tmap" for _, kind in items)
    head = _box("ftyp", b"avif", bytes(4), brands)
    return head + meta(len(head) + len(meta(0)) + 8) + _box("mdat", data)


def _grid_with_alpha(ids, second=()) -> tuple[list, list]:
    """The items and references of a grid whose cells each have an alpha item.
    ``ids`` are the grid's, its cells' and their alphas'. ``second`` are more
    alphas, for the first cells."""
    count = len(ids) // 2
    main, cells, alphas = ids[0], ids[1 : count + 1], [*ids[count + 1 :], *second]
    items = [(main, "grid"), *((i, "colour") for i in cells)]
    items += [(i, "alpha") for i in alphas]
    of_cells = [("auxl", a, [c]) for a, c in zip(alphas, [*cells, *cells])]
    return items, [("dimg", main, cells), *of_cells]


ONE, TOP = [(1, "colour")], 0xFFFFFFFF
# What Pillow and the crate do, and the arguments for _avif_of_items.
ITEM_LISTS = {
    "one-item": ("same", ONE),
    "alpha": ("same", [*ONE, (2, "alpha")], [("auxl", 2, [1])]),
    "two-alphas": (
        "same",
        [*ONE, (7, "alpha"), (3, "alpha")],
        [("auxl", 3, [1]), ("auxl", 7, [1])],
    ),
    "grid": (
        "same",
        [(1, "grid"), (2, "colour"), (3, "colour")],
        [("dimg", 1, [3, 2])],
    ),
    "grid-with-alpha": ("same", *_grid_with_alpha([1, 2, 3, 4, 5, 6, 7])),
    "many-properties": (
        "same",
        [(1, "grid"), (2, "colour, 40 properties"), (3, "colour, 40 properties")],
        [("dimg", 1, [2, 3])],
    ),
    "ids-in-no-order": ("same", *_grid_with_alpha([9, 4, 12, 2, 8, 1, 3])),
    "large-ids": (
        "same",
        *_grid_with_alpha([TOP, TOP - 1, 1 << 31, 1 << 30, TOP >> 1, 3 << 30, 1]),
    ),
    "same-low-bits": ("same", *_grid_with_alpha([i << 24 for i in range(1, 8)])),
    "named-before-listed": (
        "same",
        *_grid_with_alpha([1, 5, 4, 3, 2]),
        "grpl iprp iref pitm iinf iloc",
    ),
    "cell-with-two-alphas": (
        "both refuse",
        *_grid_with_alpha([1, 2, 3, 4, 5], second=[6]),
    ),
    "names-ids-not-listed": ("same", ONE, [("cdsc", 8, [1]), ("dimg", 9, [TOP, 6])]),
    "tone-mapped": (
        "same",
        [*ONE, (2, "tmap"), (3, "alpha")],
        [("dimg", 2, [1, 3])],
        "",
        [2, 1],
    ),
    "tone-mapped-of-one": ("both refuse", [*ONE, (2, "tmap")], [("dimg", 2, [1])]),
    "sample-transform": (
        "same",
        [*ONE, (2, "sato"), (3, "colour")],
        [("dimg", 2, [1, 3])],
        "",
        [2, 1],
    ),
    "id-twice": ("both refuse", [*ONE, *ONE]),
    "id-twice-without-data": ("same", ONE, [], "", [], [7, 7]),
    "id-0": ("both refuse", ONE, [], "", [], [0]),
    "id-0-named": ("both refuse", ONE, [("cdsc", 2, [0])]),
}


@pytest.mark.parametrize("name", ITEM_LISTS)
def test_an_avif_item_list_opens_as_in_pillow(name, tmp_path):
    """Whole, and cut short."""
    outcome, *arguments = ITEM_LISTS[name]
    avif = _avif_of_items(*arguments)
    path = tmp_path / "items.avif"
    path.write_bytes(avif)
    assert _compare(str(path)) == outcome
    for length in range(24, len(avif), 97):
        path.write_bytes(avif[:length])
        _compare(str(path))


def _many_items(kind: str) -> tuple:
    if kind == "entries":
        ids = range(2, 45_002)
        named = [("cdsc", i, [1]) for i in ids]
        return [*ONE, *((i, "data") for i in ids)], named
    if kind == "alpha-of-each-cell":
        # The last alpha has no settings, so the file is refused, but after
        # all the searches. To decode this many cells takes seconds.
        items, named = _grid_with_alpha(range(1, 2 * 32_768 + 2))
        return [*items[:-1], (items[-1][0], "alpha without av1C")], named
    if kind == "tone-mapped":
        ids = range(2, 30_002)
        named = [("dimg", i, [i + 100_000, i + 200_000]) for i in ids]
        return [*ONE, *((i, "tmap") for i in ids)], named
    assert kind == "sample-transform"
    group = range(100_000, 1_100_000)
    return [*ONE, *((i, "sato") for i in range(2, 30_002))], [], "", group


@pytest.mark.parametrize(
    "kind", ["entries", "alpha-of-each-cell", "tone-mapped", "sample-transform"]
)
def test_an_avif_with_many_items_opens_quickly(kind, tmp_path):
    """libavif searched its whole list of items for each of them, in five
    places. These files of 2 to 5 MB took it 20 seconds and more to open. They
    now take a fraction of a second."""
    path = tmp_path / "many.avif"
    path.write_bytes(_avif_of_items(*_many_items(kind)))
    start = time.monotonic()
    outcome = _ours(str(path))
    seconds = time.monotonic() - start
    assert seconds < 5, seconds
    assert isinstance(outcome, str) == (kind == "alpha-of-each-cell"), outcome


def test_an_avif_with_many_exif_items_opens_quickly(tmp_path):
    """libavif joined, searched and copied the bytes of every Exif item, and
    kept only the last. The file of 1.7 MB at the end took it 20 seconds and
    more to open. A few items first, which must open as in Pillow."""

    def exif(*cuts: int, zeros: int = 0, wrong: int = 0) -> tuple[bytes, ...]:
        """An Exif item, cut into parts at ``cuts``. Its first four bytes say
        where the TIFF header is, ``wrong`` bytes away."""
        data = struct.pack(">I", zeros + 6 + wrong) + bytes(zeros) + _exif(1)
        return tuple(data[a:b] for a, b in zip((0, *cuts), (*cuts, None)))

    def avif(kinds) -> bytes:
        items = list(enumerate(kinds, 2))
        return _avif_of_items([*ONE, *items], [("cdsc", i, [1]) for i, _ in items])

    good, far = exif(), exif(zeros=2_000)  # Pillow loads the first only.
    pair = (exif(zeros=300)[0] + far[0],)  # The next item starts inside this one.
    unloadable = (good[0][:16],)  # by Pillow, though libavif accepts it
    path = tmp_path / "exif.avif"
    for outcome, *kinds in (
        ("same", good, far, far, exif(2, 11, 13), exif(2_012, zeros=2_000), good),
        ("same", pair, far, pair, good),
        ("same", unloadable, good),
        ("both refuse", good, unloadable),
        ("both refuse", good, exif(wrong=1), good),
        ("both refuse", far, far, exif(zeros=2_000, wrong=-1), good),
        ("both refuse", far, far, (far[0][:2_000],), good),
    ):
        path.write_bytes(avif(kinds))
        assert _compare(str(path)) == outcome, kinds

    path.write_bytes(avif([*[exif(zeros=1_000_000)] * 11_000, good]))
    start = time.monotonic()
    outcome = _ours(str(path))
    seconds = time.monotonic() - start
    assert seconds < 5, seconds
    assert not isinstance(outcome, str), outcome


def _avif_animation(in_chunks, chunks: int, frames: int, unknown: int = 0) -> bytes:
    """An AVIF animation of 64x64 frames, all the same.

    ``in_chunks`` are its ``stsc`` boxes, which say how many frames each chunk
    holds: lists of (first chunk, frames in it and in those after it).
    ``frames`` is the number of frames with a size, ``unknown`` the number of
    settings of a kind no reader knows."""
    frame, config = _av1("RGB")
    settings = _box(
        "av01",
        struct.pack(">6xH16x2H50x", 1, 64, 64),
        _box("free") * 20,  # so that the settings are the 21st property
        config,
    )

    def table(kind: str, rows: list[bytes], *head: bytes) -> bytes:
        return _box(kind, bytes(4), *head, struct.pack(">I", len(rows)), *rows)

    def moov(start: int) -> bytes:
        """The ``moov`` box, for a file whose data starts at ``start``."""
        tables = [
            table("stsd", [_box("none")] * unknown + [settings]),
            table("stts", [struct.pack(">2I", frames, 1)]),
            *(
                table(
                    "stsc",
                    [struct.pack(">3I", first, count, 1) for first, count in box],
                )
                for box in in_chunks
            ),
            table("stsz", [struct.pack(">I", len(frame))] * frames, bytes(4)),
            table("stco", [struct.pack(">I", start)] * chunks),
        ]
        media = _box(
            "mdia",
            _box("mdhd", bytes(12), struct.pack(">2I4x", 30, frames)),
            _box("hdlr", bytes(8), b"pict", bytes(13)),
            _box("minf", _box("stbl", *tables)),
        )
        shown = struct.pack(">12xI4xI52x2I", 1, frames, 64 << 16, 64 << 16)
        return _box("moov", _box("trak", _box("tkhd", shown), media))

    head = _box("ftyp", b"avis", bytes(4), b"avismsf1miaf")
    return head + moov(len(head) + len(moov(0)) + 8) + _box("mdat", frame * 9)


@pytest.mark.parametrize(
    ("in_chunks", "chunks", "frames"),
    [
        ([[(1, 1)]], 3, 3),
        ([[(1, 1), (3, 2), (4, 3)]], 5, 1 + 1 + 2 + 3 + 3),
        ([[(1, 2), (9, 5)]], 3, 2 + 2 + 2),
        ([[(1, 1), (2, 5), (3, 9)], [(1, 2), (3, 1)]], 4, 2 + 2 + 1 + 1),
        ([[(1, 2), (2, 1)], []], 3, 2 + 1 + 1),
    ],
    ids=["one", "three", "one-past-the-end", "two-boxes", "empty-second-box"],
)
def test_an_avif_animation_has_the_frames_pillow_finds(
    in_chunks, chunks, frames, tmp_path
):
    """It opens if there is a size for each frame, and is refused if one is
    missing. So both count the frames of all chunks the same."""
    path = tmp_path / "animation.avif"
    path.write_bytes(_avif_animation(in_chunks, chunks, frames))
    with Image.open(path) as picture:
        assert picture.n_frames == frames
    assert _compare(str(path)) == "same"
    path.write_bytes(_avif_animation(in_chunks, chunks, frames - 1))
    assert _compare(str(path)) == "both refuse"


def test_an_avif_animation_with_many_chunks_opens_quickly(tmp_path):
    """libavif read the ``stsc`` box from its end for each chunk. This file of
    3.6 MB took it 20 seconds and more to open."""
    chunks = 300_000
    past_the_end = [(i, 1) for i in range(chunks + 1, chunks + 100_001)]
    path = tmp_path / "chunks.avif"
    path.write_bytes(_avif_animation([[(1, 1), *past_the_end]], chunks, chunks))
    start = time.monotonic()
    outcome = _ours(str(path))
    seconds = time.monotonic() - start
    assert seconds < 5, seconds
    assert outcome.shape == (64, 64, 3)


@linux_only
@pytest.mark.parametrize("kind", ["items", "settings"])
def test_an_avif_with_many_items_or_settings_fits_in_memory(kind, tmp_path):
    """libavif made room for 16 properties for each item a file names, and for
    each kind of settings in an animation. These files of 4 and 8 MB took it
    1.2 GB and more, and now take a third of that or less."""
    if kind == "items":
        # 1,000,000 ids that only references name.
        named = [("dimg", i, range(i * 62_500, (i + 1) * 62_500)) for i in range(2, 18)]
        avif = _avif_of_items(ONE, named)
    else:
        avif = _avif_animation([[(1, 1)]], 1, 1, unknown=1_000_000)
    path = tmp_path / "many.avif"
    path.write_bytes(avif)
    assert _decode_under_a_memory_limit(path) == "decoded (64, 64, 3)"


def test_the_installed_wheel_carries_each_linked_librarys_licence():
    """The wheel links these libraries, so it must carry their licences.
    maturin leaves out a license-files pattern that matches nothing, without
    an error, so this checks the package CI built and installed."""
    files = {
        f.name
        for f in importlib.metadata.distribution("libpixlstash").files
        if "/licenses/" in f.as_posix()
    }
    linked = {"libheif", "libde265", "libavif", "dav1d", "libyuv"}
    assert {f"{name}.txt" for name in linked} <= files, files


def _pe_imports(path) -> list[str]:
    """The DLL names in a PE32+ file's import table."""
    data = open(path, "rb").read()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe : pe + 4] == b"PE\0\0"
    sections, optional_size = struct.unpack_from("<2xH12xH", data, pe + 4)
    optional = pe + 24
    assert struct.unpack_from("<H", data, optional)[0] == 0x20B  # PE32+
    import_rva = struct.unpack_from("<I", data, optional + 112 + 8)[0]
    table = [
        struct.unpack_from("<8xII4xI", data, optional + optional_size + 40 * i)
        for i in range(sections)
    ]  # (size, rva, file offset) of each section

    def offset(rva: int) -> int:
        size, start, raw = next(t for t in table if t[1] <= rva < t[1] + t[0])
        return raw + rva - start

    names, at = [], offset(import_rva)
    while (name_rva := struct.unpack_from("<12xI", data, at)[0]) != 0:
        name = offset(name_rva)
        names.append(data[name : data.index(b"\0", name)].decode("ascii"))
        at += 20
    return names


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows module")
def test_the_windows_module_needs_no_visual_cpp_runtime():
    """CPython ships vcruntime140.dll but not msvcp140.dll, and a clean
    Windows has neither unless something installed Visual C++. So the module
    must carry its runtime statically: wrong if it imports any of them."""
    module = libpixlstash.libpixlstash.__file__
    imports = [name.lower() for name in _pe_imports(module)]
    assert not [n for n in imports if n.startswith(("msvcp", "vcruntime"))], imports
