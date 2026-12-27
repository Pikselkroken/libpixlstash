"""Write the starting pictures for the fuzz targets, into ``seeds/<target>/``.

Each is a small made-up picture, saved by Pillow or pillow-heif in one of the
layouts the crate decodes. No outside file is used. The fuzzer starts from
these, so each one should reach code the others do not.

    pip install -r tests/requirements.txt
    python fuzz/make_seeds.py
"""

import io
import shutil
import struct
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image

SEEDS = Path(__file__).resolve().parent / "seeds"
WIDTH, HEIGHT = 35, 27

pillow_heif.register_heif_opener()


def _picture() -> Image.Image:
    """An RGBA picture with a smooth part, a noisy part and a clear part."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    pixels = np.stack(
        [x * 7, y * 9, (x + y) * 4, np.where(x < 6, 0, 255 - y * 3)], axis=-1
    )
    pixels[HEIGHT // 2 :, WIDTH // 2 :, :3] = rng.integers(
        0, 256, (HEIGHT - HEIGHT // 2, WIDTH - WIDTH // 2, 3)
    )
    return Image.fromarray(pixels.astype(np.uint8), "RGBA")


def _write(
    target: str,
    name: str,
    picture: Image.Image,
    fmt: str,
    orientation: int | None = None,
    **options,
) -> None:
    if orientation is not None:
        # A big-endian TIFF header, then one directory with one entry: tag
        # 0x0112, type 3 (a 16-bit number), one value. No directory follows.
        options["exif"] = struct.pack(
            ">6s2sHIHHHIHxxI", b"Exif", b"MM", 42, 8, 1, 0x0112, 3, 1, orientation, 0
        )
    out = io.BytesIO()
    picture.save(out, fmt, **options)
    (SEEDS / target / name).write_bytes(out.getvalue())


def main() -> None:
    rgba = _picture()
    rgb = rgba.convert("RGB")
    grey = rgb.convert("L")
    bits = rgb.convert("1")
    palette = rgb.quantize(16)
    grey16 = Image.fromarray(np.asarray(grey).astype(np.uint16) * 257)
    second = rgba.transpose(Image.Transpose.ROTATE_180)

    shutil.rmtree(SEEDS, ignore_errors=True)
    for target in ("jpeg", "png", "webp", "gif", "bmp", "tiff", "heif", "avif"):
        (SEEDS / target).mkdir(parents=True)

    _write("jpeg", "420.jpg", rgb, "JPEG", subsampling="4:2:0", orientation=6)
    _write(
        "jpeg", "422-restarts.jpg", rgb, "JPEG", subsampling=1, restart_marker_rows=1
    )
    _write("jpeg", "444-progressive.jpg", rgb, "JPEG", subsampling=0, progressive=True)
    _write("jpeg", "grey.jpg", grey, "JPEG")
    _write("jpeg", "cmyk.jpg", rgb.convert("CMYK"), "JPEG")

    _write("png", "rgb.png", rgb, "PNG", orientation=8)
    _write("png", "rgba.png", rgba, "PNG")
    _write("png", "palette-clear.png", palette, "PNG", transparency=0)
    _write("png", "bits.png", bits, "PNG")
    _write("png", "grey16.png", grey16, "PNG")

    _write("webp", "lossy.webp", rgb, "WEBP", quality=60, orientation=3)
    _write("webp", "lossy-alpha.webp", rgba, "WEBP", quality=60)
    _write("webp", "lossless.webp", rgba, "WEBP", lossless=True, exact=True)
    _write(
        "webp", "lossless-palette.webp", palette.convert("RGB"), "WEBP", lossless=True
    )
    _write("webp", "animated.webp", rgba, "WEBP", save_all=True, append_images=[second])

    _write("gif", "still.gif", palette, "GIF", interlace=1)
    _write("gif", "plain-clear.gif", palette, "GIF", interlace=0, transparency=0)
    _write("gif", "bits.gif", bits, "GIF")
    _write("gif", "animated.gif", rgb, "GIF", save_all=True, append_images=[second])

    _write("bmp", "rgb.bmp", rgb, "BMP")
    _write("bmp", "rgba.bmp", rgba, "BMP")
    _write("bmp", "palette.bmp", palette, "BMP")
    _write("bmp", "bits.bmp", bits, "BMP")

    _write("tiff", "raw.tif", rgb, "TIFF", tiffinfo={0x0112: 5})
    _write("tiff", "raw-big-endian.tif", grey16.convert("I;16B"), "TIFF")
    _write("tiff", "raw-grey16.tif", grey16, "TIFF")
    _write("tiff", "packbits.tif", palette, "TIFF", compression="packbits")
    _write("tiff", "lzw.tif", rgb, "TIFF", compression="tiff_lzw", tiffinfo={317: 2})
    _write("tiff", "deflate.tif", rgba, "TIFF", compression="tiff_adobe_deflate")
    _write("tiff", "bits-lzw.tif", bits, "TIFF", compression="tiff_lzw")
    _write("tiff", "jpeg.tif", rgb, "TIFF", compression="jpeg")

    _write("heif", "420.heic", rgb, "HEIF", quality=50, orientation=6)
    _write("heif", "444-alpha.heic", rgba, "HEIF", quality=50, chroma=444)
    _write("heif", "grey.heic", grey, "HEIF", quality=50)
    _write("heif", "10-bit.heic", grey16, "HEIF", quality=50)

    _write("avif", "420.avif", rgb, "AVIF", quality=50, orientation=6)
    _write("avif", "444-alpha.avif", rgba, "AVIF", quality=50, subsampling="4:4:4")
    _write("avif", "grey.avif", grey, "AVIF", quality=50)
    _write("avif", "animated.avif", rgb, "AVIF", save_all=True, append_images=[second])

    # pillow-heif is asked about this brand first. Pillow's AVIF plugin gets
    # the file only when pillow-heif cannot open it, so damaged copies of this
    # one reach both decoders.
    avif = (SEEDS / "avif" / "420.avif").read_bytes()
    (SEEDS / "heif" / "mif1-av1.heif").write_bytes(avif[:8] + b"mif1" + avif[12:])


if __name__ == "__main__":
    main()
