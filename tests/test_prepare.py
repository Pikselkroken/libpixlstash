"""clip_prepare_files and clip_prepare_frames against the Python they replaced.

Before libpixlstash, the image embedding task read each picture with Pillow,
turned upright by ``exif_transposed``, hashed the full frame (``_python_dhash`` below, the task's code as
it was), reduced it with CLIP's first resize and ran ``preprocess_image``.
Libraries hold the hashes and vectors that made, so the crate must give the
same hash and exactly the same CLIP input, from one decode, for every format
it reads.
"""

import errno
import os
import struct
import zlib

import libpixlstash
import numpy as np
import pillow_heif
import pytest
from PIL import Image

from reference import clip_first_resize, clip_preprocess, exif_transposed

pillow_heif.register_heif_opener()


def _pixels(width: int, height: int, seed: int) -> np.ndarray:
    """A gradient with noise, so the hash has bits of both kinds."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack(
        [x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1), (x * y) % 256], -1
    )
    return np.clip(base + rng.integers(-60, 60, (height, width, 3)), 0, 255).astype(
        np.uint8
    )


def _python_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """``ImageEmbeddingTask._compute_dhash`` as the task had it, kept unchanged
    as the reference for the hashes libraries already store."""
    resample = getattr(Image, "Resampling", Image).LANCZOS
    img = image.convert("L").resize((hash_size + 1, hash_size), resample)
    pixels = np.asarray(img, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"


def _task(image: Image.Image) -> tuple[np.ndarray, str]:
    """What the task made from a decoded picture in Python."""
    rgb = exif_transposed(image).convert("RGB")
    dhash = _python_dhash(rgb)
    small = clip_first_resize(rgb)
    reduced = rgb if small.width * small.height >= rgb.width * rgb.height else small
    return clip_preprocess(reduced), dhash


SIZES = [
    (1, 1),
    (2, 3),
    (9, 8),
    (224, 224),
    (225, 223),
    (640, 31),
    (31, 640),
    (1201, 797),
]


def _cases(folder: str) -> list[str]:
    paths = []

    def save(name: str, image: Image.Image, **options) -> None:
        path = os.path.join(folder, name)
        image.save(path, **options)
        paths.append(path)

    for i, (w, h) in enumerate(SIZES):
        rgb = Image.fromarray(_pixels(w, h, i))
        save(f"q{i}.jpg", rgb, quality=85)
        save(f"s{i}.jpg", rgb, quality=90, subsampling=0)
        save(f"p{i}.png", rgb)
        save(f"w{i}.webp", rgb, quality=80)
    big = _pixels(1201, 797, 99)
    save("grey.png", Image.fromarray(big[..., 0], "L"))
    save("rgba.png", Image.fromarray(np.dstack([big, big[..., :1]]), "RGBA"))
    save("palette.png", Image.fromarray(big).quantize(64))
    save("palette.gif", Image.fromarray(big).quantize(200))
    save("picture.bmp", Image.fromarray(big))
    save("picture.tif", Image.fromarray(big), compression="tiff_lzw")
    save("deep.png", Image.fromarray(big[..., 0].astype(np.uint16) * 257))
    save("cmyk.jpg", Image.fromarray(big).convert("CMYK"), quality=90)
    save(
        "lossless.webp",
        Image.fromarray(np.dstack([big, big[..., 1:2]]), "RGBA"),
        lossless=True,
    )
    save("photo.heic", Image.fromarray(big), quality=80)
    save("photo.avif", Image.fromarray(big), quality=75)
    # Turned by its EXIF: the task does not turn it, nor does the crate.
    exif = Image.Exif()
    exif[0x0112] = 6
    save("turned.jpg", Image.fromarray(big), quality=85, exif=exif.tobytes())
    return paths


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> list[str]:
    return _cases(str(tmp_path_factory.mktemp("prepare")))


def test_every_picture_gives_the_tasks_input_and_hash(cases):
    inputs, hashes, errors = libpixlstash.clip_prepare_files(cases, workers=4)
    assert errors == {}
    assert inputs.shape == (len(cases), 3, 224, 224) and inputs.dtype == np.float32
    for i, path in enumerate(cases):
        with Image.open(path) as image:
            want, want_hash = _task(image)
        assert hashes[i] == want_hash, path
        assert np.array_equal(inputs[i], want), path


def _over_white(image: Image.Image) -> Image.Image:
    """The picture as a viewer shows it, made with Pillow alone."""
    if image.mode.startswith("I;16"):
        return Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    white = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(white, image.convert("RGBA"))


def _png(pixels: np.ndarray, bits: int, colour: int, *chunks) -> bytes:
    """A PNG of big-endian samples, with any ``chunks`` before them."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + crc

    height, width = pixels.shape[:2]
    head = struct.pack(">IIBBBBB", width, height, bits, colour, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    chunks = [(b"IHDR", head), *chunks, (b"IDAT", zlib.compress(rows)), (b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunk(*c) for c in chunks)


# Every set of masks Pillow reads a 32-bit BMP with: red, green, blue, alpha.
BMP_MASKS = [
    (0xFF0000, 0xFF00, 0xFF, 0),
    (0xFF000000, 0xFF0000, 0xFF00, 0),
    (0xFF000000, 0xFF00, 0xFF, 0),
    (0xFF000000, 0xFF0000, 0xFF00, 0xFF),
    (0xFF, 0xFF00, 0xFF0000, 0xFF000000),
    (0xFF0000, 0xFF00, 0xFF, 0xFF000000),
    (0xFF000000, 0xFF00, 0xFF, 0xFF0000),
    (0, 0, 0, 0),
]


def _transparent_cases(folder: str) -> list[str]:
    """Pictures of 224 by 224, which CLIP's resize leaves alone, so its input
    holds every pixel. The RGBA ones hold every colour with every alpha."""
    i = np.arange(224 * 224).reshape(224, 224)
    colours = [(i // 256 * 3 + k) % 256 for k in range(3)]
    rgba = np.stack([*colours, i % 256], -1).astype(np.uint8)
    rgb = rgba[..., :3]
    deep = (i * 13 % 65536).astype(np.uint16)
    # 16-bit samples with `rgba` as their high bytes and noise as their low.
    wide = np.random.default_rng(5).integers(0, 256, (224, 224, 4, 2), np.uint8)
    wide[..., 0] = rgba
    paths = []

    def save(name: str, picture, **options) -> None:
        paths.append(os.path.join(folder, name))
        if isinstance(picture, np.ndarray):
            picture = Image.fromarray(picture)
        picture.save(paths[-1], **options)

    def write(name: str, data: bytes) -> None:
        paths.append(os.path.join(folder, name))
        with open(paths[-1], "wb") as file:
            file.write(data)

    turned = Image.Exif()
    turned[0x0112] = 6
    save("rgba.png", rgba, exif=turned.tobytes())
    save("la.png", rgba[..., 2:])
    save("deep.png", deep)
    save("grey-key.png", rgba[..., 0], transparency=7)
    save("bit-key.png", rgba[..., 0] > 127, transparency=0)
    save("rgb-key.png", rgb, transparency=(3, 4, 5))
    write("rgba16.png", _png(wide, 16, 6))
    key = struct.pack(">3H", 3, 4, 5)
    write("rgb16-key.png", _png(wide[:, :, :3], 16, 2, (b"tRNS", key)))
    save("exact.webp", rgba, lossless=True, exact=True)
    # With EXIF, the file and the picture in it each say if there is alpha.
    save("exif.webp", rgba, lossless=True, exact=True, exif=turned.tobytes())
    save("lossy.webp", rgba, quality=80)
    save("rgba.avif", rgba)
    save("rgba.heic", rgba)
    size = (224, 224)
    premultiplied = pillow_heif.from_bytes("RGBa", size, rgba.tobytes())
    save("premultiplied.heic", premultiplied, quality=80)
    save("deep.heic", pillow_heif.from_bytes("I;16", size, deep.tobytes()))
    for name, colours, options in (
        ("alphas.png", 64, {"transparency": bytes(range(3, 53))}),
        ("alphas4.png", 16, {"transparency": bytes(range(3, 253, 20))}),
        ("key.png", 64, {"transparency": 9}),
        ("key.gif", 64, {"transparency": 9}),
    ):
        save(name, Image.fromarray(rgb).quantize(colours), **options)

    save("rgba-lzw.tif", rgba, compression="tiff_lzw")
    save("la.tif", rgba[..., 2:])
    save("deep.tif", deep)
    palette = Image.fromarray(rgb).quantize(64).convert("PA")
    palette.putalpha(Image.fromarray(rgba[..., 3]))
    save("pa.tif", palette)
    save("rgba.tif", rgba)

    def patched(name: str, source: str, *patches: tuple[bytes, bytes]) -> None:
        with open(os.path.join(folder, source), "rb") as file:
            data = file.read()
        for old, new in patches:
            assert data.count(old) == 1, name
            data = data.replace(old, new)
        write(name, data)

    def tag(number: int, value: int, kind: int = 3) -> bytes:
        return struct.pack("<HHII", number, kind, 1, value)

    # The fourth sample as something else than alpha, and as an alpha the
    # colours are multiplied by.
    patched("rgbx.tif", "rgba.tif", (tag(338, 2), tag(338, 0)))
    patched("premultiplied.tif", "rgba.tif", (tag(338, 2), tag(338, 1)))
    # One strip of 99 rows: Pillow leaves the rows below it transparent.
    patched("short.tif", "la.tif", (tag(278, 224, 4), tag(278, 99, 4)))
    # 16-bit samples, stored low byte first.
    patched(
        "rgba16.tif",
        "rgba.tif",
        (struct.pack("<4H", 8, 8, 8, 8), struct.pack("<4H", 16, 16, 16, 16)),
        (rgba.tobytes(), wide[..., ::-1].tobytes()),
    )

    # Pillow writes a BMP without the mask that makes the fourth byte alpha.
    head = struct.pack("<IiiHHIIiiII", 56, 224, -224, 1, 32, 3, 0, 0, 0, 0, 0)
    head = b"BM" + struct.pack("<IHHI", 0, 0, 0, 70) + head
    for n, masks in enumerate(BMP_MASKS):
        write(f"masks{n}.bmp", head + struct.pack("<4I", *masks) + rgba.tobytes())
    return paths


def test_viewer_colours_are_pillows_over_white(tmp_path):
    paths = _transparent_cases(str(tmp_path))
    inputs, hashes, errors = libpixlstash.clip_prepare_files(paths, viewer_colours=True)
    assert errors == {}
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            want, want_hash = _task(_over_white(exif_transposed(image)))
        assert np.array_equal(inputs[i], want), path
        assert hashes[i] == want_hash, path


def _palette_png(alphas: bytes, palette: bytes) -> bytes:
    """A 2 by 2 PNG of the palette entries 0 to 3."""
    chunks = [(b"PLTE", palette)] if palette else []
    pixels = np.arange(4, dtype=np.uint8).reshape(2, 2)
    return _png(pixels, 8, 3, *chunks, (b"tRNS", alphas))


def test_odd_palettes_have_pillows_viewer_colours(tmp_path):
    """Alphas past the end of the palette, and the last alpha Pillow loses
    where it reads as a newline."""
    paths = [tmp_path / name for name in ("past.png", "newline.png", "none.png")]
    paths[0].write_bytes(_palette_png(b"\x40\x80\xc0\x20", bytes(range(90, 96))))
    paths[1].write_bytes(_palette_png(b"\xff\0\n", bytes(range(90, 102))))
    paths[2].write_bytes(_palette_png(b"\x40", b""))
    inputs, _, errors = libpixlstash.clip_prepare_files(paths, viewer_colours=True)
    assert list(errors) == [2] and type(errors[2]) is ValueError
    for i, path in enumerate(paths[:2]):
        with Image.open(path) as image:
            want, _ = _task(_over_white(image))
        assert np.array_equal(inputs[i], want), path


def test_a_cmyk_picture_has_no_viewer_colours(tmp_path):
    paths = [tmp_path / "a.jpg", tmp_path / "a.tif"]
    for path in paths:
        Image.new("CMYK", (8, 8), (90, 60, 30, 9)).save(path)
    _, _, errors = libpixlstash.clip_prepare_files(paths, viewer_colours=True)
    assert sorted(errors) == [0, 1]
    assert all(type(e) is ValueError and "CMYK" in str(e) for e in errors.values())
    assert libpixlstash.clip_prepare_files(paths)[2] == {}


def test_the_hash_is_the_tasks_on_any_rgb_frame():
    for seed, (w, h) in enumerate(SIZES + [(4000, 3000), (17, 1)]):
        frame = _pixels(w, h, seed + 100)
        assert libpixlstash.dhash(frame) == _python_dhash(Image.fromarray(frame)), (
            w,
            h,
        )


def test_frames_give_the_tasks_input_and_hash():
    frames = [
        _pixels(w, h, 7 + i)
        for i, (w, h) in enumerate([(1280, 720), (720, 1280), (300, 300)])
    ]
    inputs, hashes, errors = libpixlstash.clip_prepare_frames(frames, threads=2)
    assert errors == {}
    for i, frame in enumerate(frames):
        want, want_hash = _task(Image.fromarray(frame))
        assert hashes[i] == want_hash
        assert np.array_equal(inputs[i], want)


def test_each_failure_is_its_own_exception_and_the_rest_still_finish(cases, tmp_path):
    damaged = tmp_path / "damaged.png"
    (large,) = [path for path in cases if path.endswith("p7.png")]
    with open(large, "rb") as file:
        damaged.write_bytes(file.read()[:2000])
    text = tmp_path / "notes.jpg"
    text.write_text("not a picture")
    paths = [
        cases[0],
        str(tmp_path / "missing.png"),
        str(damaged),
        str(tmp_path),
        str(text),
        cases[1],
    ]
    inputs, hashes, errors = libpixlstash.clip_prepare_files(paths, workers=3)
    assert sorted(errors) == [1, 2, 3, 4]
    assert isinstance(errors[1], OSError) and errors[1].errno == errno.ENOENT
    assert isinstance(errors[2], ValueError)
    assert isinstance(errors[3], OSError)
    assert isinstance(errors[4], ValueError)
    for i in errors:
        assert hashes[i] is None and np.isnan(inputs[i]).all()
    for i in (0, 5):
        with Image.open(paths[i]) as image:
            want, want_hash = _task(image)
        assert hashes[i] == want_hash and np.array_equal(inputs[i], want)


def test_a_cancelled_batch_starts_nothing(cases):
    cancel = libpixlstash.Cancel()
    cancel.set()
    assert cancel.is_set()
    _, hashes, errors = libpixlstash.clip_prepare_files(cases[:5], cancel=cancel)
    assert sorted(errors) == list(range(5))
    assert all(isinstance(e, libpixlstash.Cancelled) for e in errors.values())
    assert hashes == [None] * 5
    cancel.clear()
    assert libpixlstash.clip_prepare_files(cases[:2], cancel=cancel)[2] == {}


def test_a_frame_that_is_not_rgb_is_refused():
    _, hashes, errors = libpixlstash.clip_prepare_frames(
        [np.zeros((8, 8, 4), np.uint8)]
    )
    assert hashes == [None] and isinstance(errors[0], ValueError)
    with pytest.raises(ValueError):
        libpixlstash.dhash(np.zeros((8, 8), np.uint8))


def test_a_read_error_carries_its_errno_from_every_function(tmp_path):
    """The backend's registry decides from errno whether to read again."""
    missing = str(tmp_path / "missing.gif")
    for call in (libpixlstash.read, libpixlstash.gif_is_animated):
        with pytest.raises(FileNotFoundError) as caught:
            call(missing)
        assert caught.value.errno == errno.ENOENT, call
