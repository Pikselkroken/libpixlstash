"""Time libpixlstash's preprocessing against the Python it replaces.

Run after building the module into the environment, from the repository root::

    python benches/bench_preprocess.py

The first table times one picture at a time, best of several runs, so the
figures compare the code rather than the machine's load. OpenCV uses its own
threads for a resize; the "1 thread" column turns those off. libpixlstash uses
one thread per picture.

The second table is throughput: a batch of pictures prepared one after
another, then several at a time on a thread per core. Python's several at a
time is a thread pool, as the backend's WD14 loader uses; Pillow, OpenCV and
libpixlstash all release the GIL while they work.

libpixlstash is given ``np.asarray(picture)``, as the backend would give it,
and copies it in. Making that array is a copy inside Pillow, so its cost is
shown on its own line.

The third table is the tag task's work on picture files: read, decode, turn
upright, make the tagger's input and cut a centre crop. The task does it on
four Python threads, so libpixlstash gets four workers.
"""

import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import libpixlstash
import numpy as np
from PIL import Image

# The Python reference lives with the tests (GPL-3.0, as this file is).
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")
)
from reference import clip_preprocess as clip_preprocess_py  # noqa: E402
from reference import (  # noqa: E402
    exif_transposed,
    pixlstash_tagger_input,
    quality_crop,
    wd14_preprocess,
)

SIZES = {
    "camera 4000x3000": (3000, 4000),
    "screenshot 1920x1080": (1080, 1920),
    "thumbnail 512x512": (512, 512),
}
REPEATS = 7
BATCH = 16


def best(function, *args) -> float:
    """The fastest of several runs, in milliseconds."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function(*args)
        times.append(time.perf_counter() - start)
    return min(times) * 1000


def main() -> None:
    rng = np.random.default_rng(0)
    print(f"{'picture':22} {'step':6} {'python':>9} {'py 1 thread':>12} {'rust':>8}")
    for label, (h, w) in SIZES.items():
        picture = Image.fromarray(_pictures(rng, h, w))
        pixels = np.asarray(picture)
        cv2.setNumThreads(-1)
        clip_py = best(clip_preprocess_py, picture)
        wd14_py = best(wd14_preprocess, picture)
        cv2.setNumThreads(1)
        wd14_py_1 = best(wd14_preprocess, picture)
        cv2.setNumThreads(-1)
        clip_rs = best(libpixlstash.clip_preprocess, pixels)
        wd14_rs = best(libpixlstash.wd14_preprocess, pixels)
        print(f"{label:22} {'CLIP':6} {clip_py:8.1f}  {clip_py:11.1f}  {clip_rs:7.1f}")
        print(
            f"{label:22} {'WD14':6} {wd14_py:8.1f}  {wd14_py_1:11.1f}  {wd14_rs:7.1f}"
        )
        print(
            f"{label:22} {'asarray':6} {'':>8}  {'':>11}  {best(np.asarray, picture):7.1f}"
        )

    throughput(rng)
    tag_task(rng)


def _pictures(rng, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    pixels = np.stack([xx % 256, yy % 256, (xx + yy) % 256], -1).astype(np.uint8)
    return pixels ^ rng.integers(0, 16, pixels.shape, np.uint8)


def throughput(rng) -> None:
    """Pictures per second for a batch, one at a time and several at a time."""
    cores = os.cpu_count() or 1
    print(f"\nthroughput, {BATCH} pictures, pictures per second ({cores} threads)")
    print(
        f"{'picture':22} {'step':6} {'python':>9} {'py pool':>9} {'rust':>8} {'rust batch':>11}"
    )
    cv2.setNumThreads(-1)
    pool = ThreadPoolExecutor(max_workers=cores)
    for label, (h, w) in SIZES.items():
        pictures = [Image.fromarray(_pictures(rng, h, w)) for _ in range(BATCH)]
        pixels = [np.asarray(p) for p in pictures]
        rate = lambda ms: BATCH / ms * 1000  # noqa: E731
        for step, py_fn, rs_fn, rs_batch in (
            (
                "CLIP",
                clip_preprocess_py,
                libpixlstash.clip_preprocess,
                libpixlstash.clip_preprocess_batch,
            ),
            (
                "WD14",
                wd14_preprocess,
                libpixlstash.wd14_preprocess,
                libpixlstash.wd14_preprocess_batch,
            ),
        ):
            serial_py = best(lambda: [py_fn(p) for p in pictures])
            pooled_py = best(lambda: list(pool.map(py_fn, pictures)))
            serial_rs = best(lambda: [rs_fn(p) for p in pixels])
            batch_rs = best(lambda: rs_batch(pixels))
            print(
                f"{label:22} {step:6} {rate(serial_py):9.0f} {rate(pooled_py):9.0f} "
                f"{rate(serial_rs):8.0f} {rate(batch_rs):11.0f}"
            )
    pool.shutdown()


def tag_task(rng) -> None:
    """Pictures per second for a batch of files, prepared for each tagger."""
    turned = Image.Exif()
    turned[0x0112] = 6
    kinds = {
        "PNG 832x1216": ((1216, 832), "png", {}),
        "WebP 832x1216": ((1216, 832), "webp", {"quality": 90}),
        "JPEG 4000x3000": ((3000, 4000), "jpg", {"quality": 90}),
        "JPEG on its side": ((3000, 4000), "jpg", {"quality": 90, "exif": turned}),
    }
    print(f"\ntag task, {BATCH} files, pictures per second (4 threads)")
    print(f"{'file':22} {'tagger':10} {'python':>9} {'rust':>8}")
    cv2.setNumThreads(-1)
    with ThreadPoolExecutor(4) as pool, tempfile.TemporaryDirectory() as folder:
        for label, ((h, w), suffix, options) in kinds.items():
            path = os.path.join(folder, f"picture.{suffix}")
            Image.fromarray(_pictures(rng, h, w)).save(path, **options)
            paths = [path] * BATCH
            for tagger, full_py, prepare in (
                (
                    "PixlStash",
                    pixlstash_tagger_input,
                    libpixlstash.pixlstash_tagger_prepare_files,
                ),
                ("WD14", wd14_preprocess, libpixlstash.wd14_prepare_files),
            ):

                def one(path):
                    with Image.open(path) as image:
                        picture = exif_transposed(image).convert("RGB")
                    return full_py(picture), quality_crop(picture, None, 320, None)

                python = best(lambda: list(pool.map(one, paths)))
                rust = best(lambda: prepare(paths, faces=[None] * BATCH, workers=4))
                print(
                    f"{label:22} {tagger:10} {BATCH / python * 1000:9.1f} "
                    f"{BATCH / rust * 1000:8.1f}"
                )


if __name__ == "__main__":
    main()
