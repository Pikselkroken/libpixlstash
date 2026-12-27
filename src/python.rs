//! The Python module: numpy arrays in, numpy arrays out.
//!
//! An image is a `uint8` array of shape `(height, width)` for grey,
//! `(height, width, 3)` for RGB or `(height, width, 4)` for RGBA, in any
//! memory layout. Each function
//! releases the GIL while it works, so loader threads run in parallel.
//!
//! Every picture is copied while the GIL is held, before any work starts.
//! Reading numpy's memory in place with the GIL released is not safe, even
//! for a read-only array over a `bytes` object: numpy can make a writeable
//! array over the same `bytes` (an unpickled array is one), and
//! `ndarray.__setstate__` can free the `bytes` from another thread. Both
//! were shown in review, the second as a crash.
//!
//! The `_batch` functions prepare many pictures at once, one picture per
//! thread at a time. That is where the threads go: one picture's work is
//! small and already uses vector instructions, and pictures are independent,
//! so running several side by side scales with the cores and needs no
//! coordination inside a picture.

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{PyMemoryError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::batch::{Panicked, guarded, guarded as no_panic, parallel_map, parallel_map_with};
use crate::chain::{ChainError, ClipImage, DEFAULT_BATCH, Wd14};
use crate::decode::DecodeError;
use crate::image::{Image, ImageError, ImageView, check_size};
use crate::prepare::{self, ClipPrepared, FaceBox, PrepareError, QualityCrops, TaggerPrepared};
use crate::runtime::{self, Model, ModelError, Provider};
use crate::{opencv, orient, pillow, preprocess};

fn value_error(err: ImageError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Copy a numpy array's pixels into `buffer`, reusing its memory, and say
/// whether the array had a channel axis, so the result can be given back in
/// the same shape.
///
/// A C-ordered array is copied in one go. Any other is read in logical order,
/// so a reversed, sliced or Fortran-ordered view works too. (`as_slice`
/// alone would also take a Fortran-ordered array, whose memory is not in row
/// order.)
///
/// A reused buffer matters for large pictures: much of the cost of copying
/// into a fresh 36 MB buffer is the kernel handing out its pages, and the
/// copy is made while the GIL is held, so other threads wait for it.
fn copy_pixels(array: &PyReadonlyArrayDyn<'_, u8>, mut buffer: Vec<u8>) -> PyResult<(Image, bool)> {
    let shape = array.shape().to_vec();
    let (height, width, channels, has_axis) = match shape.as_slice() {
        [h, w] => (*h, *w, 1, false),
        [h, w, c] => (*h, *w, *c, true),
        _ => {
            return Err(PyValueError::new_err(format!(
                "an image is (height, width) or (height, width, channels); got shape {shape:?}"
            )));
        }
    };
    buffer.clear();
    if array.is_c_contiguous()
        && let Ok(slice) = array.as_slice()
    {
        buffer.extend_from_slice(slice);
    } else {
        buffer.extend(array.as_array().iter().copied());
    }
    let image = Image::new(width, height, channels, buffer).map_err(value_error)?;
    Ok((image, has_axis))
}

/// [`copy_pixels`] into a new buffer, for a `uint8` array given as `object`.
///
/// rust-numpy's read borrow of the array is released here, before the caller
/// releases the GIL. Held across that, it panicked when it was released: if
/// another thread had swapped the array's memory meanwhile (with
/// `__setstate__`), rust-numpy no longer found its record of the borrow, and
/// a panic while releasing it aborts the process.
fn to_image(object: &Bound<'_, PyAny>) -> PyResult<(Image, bool)> {
    let array = object.extract::<PyReadonlyArrayDyn<'_, u8>>()?;
    copy_pixels(&array, Vec::new())
}

/// Give an [`Image`] back as a numpy array.
fn to_array<'py>(
    py: Python<'py>,
    image: Image,
    with_axis: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let (w, h, c) = (image.width(), image.height(), image.channels());
    let flat = PyArray1::from_vec(py, image.into_data());
    let shape: Vec<usize> = if with_axis || c != 1 {
        vec![h, w, c]
    } else {
        vec![h, w]
    };
    flat.reshape(shape)
}

/// Give a float vector back as a numpy array of the given shape.
fn to_float_array<'py>(
    py: Python<'py>,
    values: Vec<f32>,
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    PyArray1::from_vec(py, values).reshape(shape)
}

/// Resize as Pillow's ``Image.resize((width, height), filter)`` does for an
/// ``L``, ``RGB`` or ``RGBA`` image (a 4-channel array is RGBA).
///
/// ``filter`` is ``"nearest"``, ``"box"``, ``"bilinear"``, ``"hamming"``,
/// ``"bicubic"`` or ``"lanczos"``.
#[pyfunction]
#[pyo3(signature = (image, width, height, filter = "bicubic"))]
fn resize_pillow<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    width: usize,
    height: usize,
    filter: &str,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    no_panic(|| {
        let nearest = filter.eq_ignore_ascii_case("nearest");
        let filter = if nearest {
            None
        } else {
            Some(
                pillow::Filter::from_name(filter)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown filter {filter:?}")))?,
            )
        };
        let (img, axis) = to_image(&image)?;
        let out = py
            .detach(|| match filter {
                Some(filter) => pillow::resize(img.view(), width, height, filter),
                None => pillow::resize_nearest(img.view(), width, height),
            })
            .map_err(value_error)?;
        to_array(py, out, axis)
    })
}

/// Resize as ``cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)``.
#[pyfunction]
fn resize_area<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    no_panic(|| {
        let (img, axis) = to_image(&image)?;
        let out = py
            .detach(|| opencv::resize_area(img.view(), width, height))
            .map_err(value_error)?;
        to_array(py, out, axis)
    })
}

create_exception!(
    libpixlstash,
    InternalError,
    PyRuntimeError,
    "A bug in libpixlstash, met on this input. A ``RuntimeError``, so \
     ``except Exception`` catches it; its own class, so a caller can tell it \
     from a model's failure."
);

/// An [`InternalError`] for a panic in this crate. PyO3 would raise
/// `PanicException`, which derives from `BaseException`, so a caller's
/// `except Exception` would not catch it.
fn panic_error(message: &str) -> PyErr {
    InternalError::new_err(format!("libpixlstash failed: {message}"))
}

/// Every function and method of the module runs its body in [`no_panic`],
/// which turns a panic into [`panic_error`].
impl From<Panicked> for PyErr {
    fn from(p: Panicked) -> Self {
        panic_error(&p.0)
    }
}

/// The ``OSError`` for a file that could not be read, with the system's
/// error number: ``errno`` everywhere, and ``winerror`` on Windows. The
/// backend decides from these whether a read is tried again later. PyO3's
/// own conversion picks the right subclass but sets neither.
fn os_error(err: std::io::Error) -> PyErr {
    let message = err.to_string();
    match err.raw_os_error() {
        // OSError(errno, strerror, filename, winerror) takes errno from the
        // Windows code, and picks the subclass from errno.
        #[cfg(windows)]
        Some(code) => PyOSError::new_err((0, message, Option::<String>::None, code)),
        #[cfg(not(windows))]
        Some(code) => PyOSError::new_err((code, message)),
        None => PyErr::from(err),
    }
}

fn decode_error(err: DecodeError) -> PyErr {
    match err {
        DecodeError::OutOfMemory(_) => PyMemoryError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Decode a picture file's bytes (JPEG, PNG, WebP, GIF, BMP, TIFF, and
/// HEIC, HEIF and AVIF where the module has them) to the RGB pixels
/// ``Image.open(...).convert("RGB")`` gives, as a ``uint8`` array of shape
/// ``(height, width, 3)``, and the EXIF orientation (1 to 8) the backend
/// would turn it by.
///
/// With ``upright=True`` the pixels are turned upright already, as
/// ``exif_transposed(Image.open(...)).convert("RGB")`` gives them, and the
/// orientation says what was done.
///
/// A ``bytes`` object cannot change or be freed while this holds it, so it
/// is read where it is, with the GIL released.
#[pyfunction]
#[pyo3(signature = (data, upright = false))]
fn decode<'py>(
    py: Python<'py>,
    data: Bound<'py, PyBytes>,
    upright: bool,
) -> PyResult<(Bound<'py, PyArrayDyn<u8>>, u16)> {
    no_panic(|| {
        let bytes = data.as_bytes();
        let (image, orientation) =
            py.detach(|| decode_one(bytes, upright).map_err(decode_error))?;
        // rust-numpy panics when numpy cannot be imported, for one, which a
        // process short of memory meets here.
        Ok((to_array(py, image, true)?, orientation))
    })
}

/// [`decode`] for a file, read without the GIL.
///
/// Only a regular file of at most 1 GiB is read; anything else is an
/// ``OSError``.
#[pyfunction]
#[pyo3(signature = (path, upright = false))]
fn read<'py>(
    py: Python<'py>,
    path: PathBuf,
    upright: bool,
) -> PyResult<(Bound<'py, PyArrayDyn<u8>>, u16)> {
    no_panic(|| {
        let (image, orientation) = py.detach(|| -> PyResult<(Image, u16)> {
            let bytes = crate::decode::read_file(&path).map_err(os_error)?;
            decode_one(&bytes, upright).map_err(decode_error)
        })?;
        // rust-numpy panics when numpy cannot be imported, for one, which a
        // process short of memory meets here.
        Ok((to_array(py, image, true)?, orientation))
    })
}

/// Whether the file is a GIF with more than one frame, as Pillow's
/// ``Image.open(path).is_animated`` says, read without the GIL and without
/// decoding pixels.
///
/// Only a regular file of at most 1 GiB is read; anything else is an
/// ``OSError``. A file that is not a GIF, or that Pillow could not open or
/// check, is a ``ValueError``.
#[pyfunction]
fn gif_is_animated(py: Python<'_>, path: PathBuf) -> PyResult<bool> {
    no_panic(|| {
        py.detach(|| -> PyResult<bool> {
            let bytes = crate::decode::read_file(&path).map_err(os_error)?;
            crate::gif::is_animated(&bytes).map_err(decode_error)
        })
    })
}

fn decode_one(bytes: &[u8], upright: bool) -> Result<(Image, u16), DecodeError> {
    let decoded = crate::decode::decode(bytes)?;
    let orientation = decoded.orientation;
    let image = if upright {
        decoded.upright()?
    } else {
        decoded.image
    };
    Ok((image, orientation))
}

/// Turn the image upright for an EXIF orientation of 1 to 8, as
/// ``ImageOps.exif_transpose`` does.
#[pyfunction]
fn exif_transpose<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    orientation: u16,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    no_panic(|| {
        let (img, axis) = to_image(&image)?;
        let out = py
            .detach(|| orient::exif_transpose(img.view(), orientation))
            .map_err(value_error)?;
        to_array(py, out, axis)
    })
}

/// CLIP's preprocessing: a ``float32`` array of shape ``(3, 224, 224)``.
///
/// ``image`` is the picture's grey, RGB or RGBA pixels. For a ``P`` or ``1``
/// picture, pass ``picture.convert("RGB")`` and ``nearest=True``: Pillow
/// resizes those with nearest neighbour.
#[pyfunction]
#[pyo3(signature = (image, nearest = false))]
fn clip_preprocess<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    nearest: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    no_panic(|| {
        let (img, _) = to_image(&image)?;
        let out = py
            .detach(|| preprocess::clip_preprocess(img.view(), nearest))
            .map_err(value_error)?;
        let side = preprocess::CLIP_IMAGE_SIZE;
        to_float_array(py, out, vec![3, side, side])
    })
}

/// WD14's preprocessing of an RGB image: a ``float32`` BGR array of shape
/// ``(size, size, 3)``.
#[pyfunction]
#[pyo3(signature = (image, size = preprocess::WD14_IMAGE_SIZE))]
fn wd14_preprocess<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    size: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    no_panic(|| {
        let (img, _) = to_image(&image)?;
        let out = py
            .detach(|| preprocess::wd14_preprocess(img.view(), size))
            .map_err(value_error)?;
        to_float_array(py, out, vec![size, size, 3])
    })
}

/// The thread count for a batch of `n` pictures: `threads` if given, else
/// one per core. Never more than there are cores or pictures: more threads
/// would not run any faster, and each holds a copy of a picture.
fn batch_threads(threads: Option<usize>, n: usize) -> PyResult<usize> {
    let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let wanted = at_least_one("threads", threads)?.map_or(cores, |t| t.min(cores));
    Ok(wanted.min(n).max(1))
}

/// A count from Python, such as a batch size or a thread count: at least 1.
fn at_least_one<T: Into<Option<usize>> + Copy>(name: &str, count: T) -> PyResult<T> {
    match count.into() {
        Some(0) => Err(PyValueError::new_err(format!("{name} must be at least 1"))),
        _ => Ok(count),
    }
}

/// Prepare each of `images` with `work`, `threads` pictures at a time, into
/// one buffer of `per` values per picture.
///
/// Each thread takes the next picture, holds the GIL only to copy it in,
/// and prepares it without the GIL. So the pictures are never all copied up
/// front: one per thread is, into a buffer the thread reuses.
///
/// If a picture fails, the batch stops. The `ValueError` names the lowest
/// failing picture among those started, with the original error as its
/// cause; with several threads, which pictures started can vary.
fn run_batch<F>(
    py: Python<'_>,
    images: &[Py<PyAny>],
    per: usize,
    threads: Option<usize>,
    work: F,
) -> PyResult<Vec<f32>>
where
    F: Fn(usize, ImageView<'_>) -> Result<Vec<f32>, ImageError> + Sync,
{
    let n = images.len();
    let threads = batch_threads(threads, n)?;
    let total = n
        .checked_mul(per)
        .ok_or_else(|| PyMemoryError::new_err("the batch's output is too large"))?;
    let mut out = Vec::new();
    // A failed allocation would abort the process, so ask first.
    out.try_reserve_exact(total).map_err(|err| {
        PyMemoryError::new_err(format!(
            "cannot allocate {n} pictures of {per} values: {err}"
        ))
    })?;
    out.resize(total, 0f32);
    let failed = AtomicBool::new(false);
    let slots: Vec<Mutex<&mut [f32]>> = out.chunks_mut(per).map(Mutex::new).collect();
    let results = py.detach(|| {
        parallel_map_with(n, threads, |spare: &mut Vec<u8>, i| -> PyResult<()> {
            // Once a picture has failed, the rest are not started.
            if failed.load(Ordering::Relaxed) {
                return Ok(());
            }
            let result = Python::attach(|py| {
                let array = images[i].bind(py).extract::<PyReadonlyArrayDyn<'_, u8>>()?;
                copy_pixels(&array, std::mem::take(spare))
            })
            .and_then(|(img, _)| {
                // A bug met on this picture names it, with the panic's own
                // message.
                let values = guarded(|| work(i, img.view()).map_err(value_error));
                *spare = img.into_data();
                values
            })
            .and_then(|values| {
                // Checked so a wrong length is an error, not a panic in
                // `copy_from_slice`.
                if values.len() != per {
                    return Err(PyValueError::new_err(format!(
                        "prepared {} values, expected {per}",
                        values.len()
                    )));
                }
                slots[i]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .copy_from_slice(&values);
                Ok(())
            });
            failed.fetch_or(result.is_err(), Ordering::Relaxed);
            result
        })
    });
    drop(slots);
    match results
        .into_iter()
        .enumerate()
        .find_map(|(i, r)| Some((i, r.err()?)))
    {
        Some((i, err)) => {
            // Keep the original error, a TypeError for a wrong dtype say, as
            // the cause. A bug stays an InternalError.
            let named = if err.is_instance_of::<InternalError>(py) {
                InternalError::new_err(format!("picture {i}: {err}"))
            } else {
                PyValueError::new_err(format!("picture {i}: {err}"))
            };
            named.set_cause(py, Some(err));
            Err(named)
        }
        None => Ok(out),
    }
}

/// [`clip_preprocess`] for many pictures: a ``float32`` array of shape
/// ``(len(images), 3, 224, 224)``.
///
/// ``nearest``, if given, holds one flag per picture, as ``nearest`` in
/// ``clip_preprocess``. ``threads`` defaults to one per core.
#[pyfunction]
#[pyo3(signature = (images, nearest = None, threads = None))]
fn clip_preprocess_batch<'py>(
    py: Python<'py>,
    images: Vec<Py<PyAny>>,
    nearest: Option<Vec<bool>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    no_panic(|| {
        let nearest = nearest.unwrap_or_else(|| vec![false; images.len()]);
        if nearest.len() != images.len() {
            return Err(PyValueError::new_err(format!(
                "{} pictures but {} nearest flags",
                images.len(),
                nearest.len()
            )));
        }
        let side = preprocess::CLIP_IMAGE_SIZE;
        let out = run_batch(py, &images, 3 * side * side, threads, |i, img| {
            preprocess::clip_preprocess(img, nearest[i])
        })?;
        to_float_array(py, out, vec![images.len(), 3, side, side])
    })
}

/// [`wd14_preprocess`] for many RGB pictures: a ``float32`` array of shape
/// ``(len(images), size, size, 3)``. ``threads`` defaults to one per core.
#[pyfunction]
#[pyo3(signature = (images, size = preprocess::WD14_IMAGE_SIZE, threads = None))]
fn wd14_preprocess_batch<'py>(
    py: Python<'py>,
    images: Vec<Py<PyAny>>,
    size: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    no_panic(|| {
        check_size(size, size).map_err(value_error)?;
        let out = run_batch(py, &images, size * size * 3, threads, |_, img| {
            preprocess::wd14_preprocess(img, size)
        })?;
        to_float_array(py, out, vec![images.len(), size, size, 3])
    })
}

create_exception!(
    libpixlstash,
    Cancelled,
    pyo3::exceptions::PyException,
    "A picture a cancelled batch did not start."
);

/// A flag a batch checks between pictures. Set it from any thread to stop
/// the batch: pictures under way finish, and the rest fail with
/// ``Cancelled``.
#[pyclass(frozen)]
struct Cancel {
    set: AtomicBool,
}

#[pymethods]
impl Cancel {
    #[new]
    fn new() -> Self {
        Cancel {
            set: AtomicBool::new(false),
        }
    }

    /// Stop the batches that hold this flag.
    fn set(&self) {
        self.set.store(true, Ordering::Relaxed);
    }

    /// Clear the flag, for a batch that is started again.
    fn clear(&self) {
        self.set.store(false, Ordering::Relaxed);
    }

    /// Whether the flag is set.
    fn is_set(&self) -> bool {
        self.set.load(Ordering::Relaxed)
    }
}

/// The Python exception for one picture's [`PrepareError`], as
/// [`chain_error`] gives them, and ``Cancelled`` for a picture a cancelled
/// batch did not start.
fn prepare_error(err: PrepareError) -> PyErr {
    match err {
        PrepareError::Read(e) => os_error(e),
        PrepareError::Decode(e) => decode_error(e),
        PrepareError::Image(e) => value_error(e),
        PrepareError::Cancelled => Cancelled::new_err("the batch was cancelled"),
        PrepareError::Panic(message) => panic_error(&message),
    }
}

/// The prepared pictures as ``(inputs, hashes, errors)``: CLIP's inputs as a
/// ``float32`` array of shape ``(n, 3, 224, 224)``, the dHashes as a list of
/// 16 hex digits, and a dict from the place of each picture that failed to
/// its exception. A failed picture's input is NaN and its hash ``None``.
type Prepared<'py> = (
    Bound<'py, PyArrayDyn<f32>>,
    Vec<Option<String>>,
    Bound<'py, PyDict>,
);

fn prepared<'py>(
    py: Python<'py>,
    results: Vec<Result<ClipPrepared, PrepareError>>,
) -> PyResult<Prepared<'py>> {
    let (prepared, errors) = split(py, results, prepare_error)?;
    let (inputs, hashes): (Vec<_>, Vec<_>) = prepared
        .into_iter()
        .map(|p| p.map(|p| (p.input, p.dhash)).unzip())
        .unzip();
    let side = preprocess::CLIP_IMAGE_SIZE;
    Ok((rows(py, inputs, &[3, side, side])?, hashes, errors))
}

/// Each picture's answer, `None` where it failed, and a dict from the place
/// of each picture that failed to its exception.
fn split<'py, T, E>(
    py: Python<'py>,
    results: Vec<Result<T, E>>,
    error: fn(E) -> PyErr,
) -> PyResult<(Vec<Option<T>>, Bound<'py, PyDict>)> {
    let errors = PyDict::new(py);
    let mut answers = Vec::with_capacity(results.len());
    for (i, result) in results.into_iter().enumerate() {
        answers.push(match result {
            Ok(answer) => Some(answer),
            Err(err) => {
                errors.set_item(i, error(err).into_value(py))?;
                None
            }
        });
    }
    Ok((answers, errors))
}

/// One row per picture, NaN for a picture that failed, as a ``float32``
/// array of shape ``(len(rows), *shape)``.
fn rows<'py>(
    py: Python<'py>,
    rows: Vec<Option<Vec<f32>>>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let n = rows.len();
    let per: usize = shape.iter().product();
    let mut values = Vec::new();
    values
        .try_reserve_exact(n * per)
        .map_err(|e| PyMemoryError::new_err(format!("{n} rows of {per} values: {e}")))?;
    for row in rows {
        match row {
            Some(row) => values.extend(row),
            None => values.extend(std::iter::repeat_n(f32::NAN, per)),
        }
    }
    to_float_array(py, values, [&[n], shape].concat())
}

/// What the image embedding task makes from each picture file, from one
/// decode, turned upright by its EXIF orientation: CLIP's input and the dHash.
///
/// Returns ``(inputs, hashes, errors)``: a ``float32`` array of shape
/// ``(len(paths), 3, 224, 224)``, a list of 16-digit hex hashes, and a dict
/// from the place of each picture that failed to its exception: an
/// ``OSError`` for a file that cannot be read, a ``MemoryError`` for a
/// picture there is no memory for, a ``ValueError`` for one that does not
/// decode, ``Cancelled`` for one a cancelled batch did not start, and an
/// ``InternalError`` for a bug met on it. A failed picture's input is NaN
/// and its hash ``None``; the others are still made.
///
/// ``workers`` pictures are prepared at a time, without the GIL; by default
/// one per core. Setting ``cancel`` stops the batch between pictures.
#[pyfunction]
#[pyo3(signature = (paths, workers = None, cancel = None))]
fn clip_prepare_files<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    workers: Option<usize>,
    cancel: Option<Py<Cancel>>,
) -> PyResult<Prepared<'py>> {
    no_panic(|| {
        let workers = batch_threads(workers, paths.len())?;
        let never = AtomicBool::new(false);
        let results = py.detach(|| {
            let flag = cancel.as_ref().map_or(&never, |c| &c.get().set);
            prepare::clip_prepare_files(&paths, workers, flag)
        });
        prepared(py, results)
    })
}

/// [`clip_prepare_files`] for frames already decoded, such as a video's,
/// given as RGB ``uint8`` arrays of shape ``(height, width, 3)``.
///
/// Returns ``(inputs, hashes, errors)`` as ``clip_prepare_files`` does. The
/// frames are copied in while the GIL is held, then prepared without it,
/// ``threads`` at a time.
#[pyfunction]
#[pyo3(signature = (frames, threads = None))]
fn clip_prepare_frames<'py>(
    py: Python<'py>,
    frames: Vec<Bound<'py, PyAny>>,
    threads: Option<usize>,
) -> PyResult<Prepared<'py>> {
    no_panic(|| {
        let threads = batch_threads(threads, frames.len())?;
        let images = frames
            .iter()
            .map(|frame| to_image(frame).map(|(image, _)| image))
            .collect::<PyResult<Vec<Image>>>()?;
        let results = py.detach(|| {
            parallel_map(images.len(), threads, |i| {
                guarded(|| prepare::clip_prepare(&images[i]))
            })
        });
        prepared(py, results)
    })
}

/// The dHash of an RGB ``uint8`` array of shape ``(height, width, 3)``, as
/// the image embedding task makes it: 16 hex digits.
#[pyfunction]
fn dhash(py: Python<'_>, image: Bound<'_, PyAny>) -> PyResult<String> {
    no_panic(|| {
        let (img, _) = to_image(&image)?;
        py.detach(|| prepare::dhash(&img)).map_err(prepare_error)
    })
}

/// ``(full, crops, kinds, errors)``, as [`pixlstash_tagger_prepare_files`]
/// describes them.
type TaggerArrays<'py> = (
    Bound<'py, PyArrayDyn<u8>>,
    Option<Bound<'py, PyArrayDyn<u8>>>,
    Vec<Option<&'static str>>,
    Bound<'py, PyDict>,
);

/// Pictures of `side` x `side` pixels in 3 channels, one after another in one
/// buffer. A missing one is zeros.
fn square_rows<'a>(
    pictures: impl ExactSizeIterator<Item = Option<&'a Image>>,
    side: usize,
) -> PyResult<Vec<u8>> {
    let (n, per) = (pictures.len(), side * side * 3);
    let mut out = Vec::new();
    out.try_reserve_exact(n.saturating_mul(per))
        .map_err(|e| PyMemoryError::new_err(format!("{n} pictures of {per} bytes: {e}")))?;
    for picture in pictures {
        match picture {
            Some(picture) => out.extend_from_slice(picture.data()),
            None => out.resize(out.len() + per, 0),
        }
    }
    Ok(out)
}

/// Run `prepare`, one of the crate's functions for a tagger whose input is
/// `side` x `side` pixels, and give its pictures back as arrays.
fn tagger_arrays<'py>(
    py: Python<'py>,
    paths: &[PathBuf],
    side: usize,
    crops: Option<&QualityCrops>,
    workers: Option<usize>,
    cancel: Option<&Py<Cancel>>,
    prepare: impl FnOnce(usize, &AtomicBool) -> Vec<Result<TaggerPrepared, PrepareError>> + Send,
) -> PyResult<TaggerArrays<'py>> {
    let n = paths.len();
    let workers = batch_threads(workers, n)?;
    check_size(side, side).map_err(value_error)?;
    if let Some(crops) = crops {
        check_size(crops.size, crops.size).map_err(value_error)?;
        if crops.faces.len() != n {
            return Err(PyValueError::new_err(format!(
                "faces has {} entries for {n} paths",
                crops.faces.len()
            )));
        }
        if crops
            .face_scale
            .is_some_and(|s| !(s > 0.0 && s.is_finite()))
        {
            return Err(PyValueError::new_err(
                "face_scale must be a number above 0, or None",
            ));
        }
    }
    let (results, full, cut) = py.detach(|| {
        let never = AtomicBool::new(false);
        let results = prepare(workers, cancel.map_or(&never, |c| &c.get().set));
        let full = results.iter().map(|r| Some(&r.as_ref().ok()?.full));
        let full = square_rows(full, side)?;
        let cut = results
            .iter()
            .map(|r| Some(&r.as_ref().ok()?.crop.as_ref()?.0));
        let cut = crops.map(|c| square_rows(cut, c.size)).transpose()?;
        PyResult::Ok((results, full, cut))
    })?;
    let (prepared, errors) = split(py, results, prepare_error)?;
    let kinds = prepared
        .into_iter()
        .map(|p| p?.crop.map(|(_, kind)| kind.as_str()))
        .collect();
    let array = |rows, side| PyArray1::from_vec(py, rows).reshape(vec![n, side, side, 3]);
    let cut = crops
        .zip(cut)
        .map(|(c, rows)| array(rows, c.size))
        .transpose()?;
    Ok((array(full, side)?, cut, kinds, errors))
}

/// What the tag task makes from each picture file for the PixlStash tagger,
/// from one decode, turned upright by its EXIF orientation: the tagger's
/// input and a quality crop.
///
/// Only the first frame of an animated file is used, as Pillow gives it. A
/// caller who needs the video path's frame must send such files there: for a
/// transparent GIF, OpenCV gives other pixels.
///
/// Returns ``(full, crops, kinds, errors)``:
///
/// - ``full``: a ``uint8`` RGB array of shape ``(len(paths), 576, 576, 3)``,
///   each whole picture resized with Pillow's bilinear filter.
/// - ``crops``: a ``uint8`` RGB array of shape ``(len(paths), crop_size,
///   crop_size, 3)``, or ``None`` without ``faces``.
/// - ``kinds``: what each crop shows. ``"face"``; ``"upscaled_face"``, with
///   ``face_scale``, a face whose square was smaller than the crop;
///   ``"centre"``, for a picture with no face; ``"small_face"``, with
///   ``face_scale``, the centre for a face under 48 pixels; or ``None`` for no
///   crop.
/// - ``errors``: a dict from the place of each picture that failed to its
///   exception, as ``clip_prepare_files`` gives it.
///
/// ``uint8`` has no NaN, so a failed picture's rows are **zeros**, which is
/// also a black picture: look in ``errors`` before using a row. A picture can
/// also miss only its crop. That is not an error: its ``kinds`` entry is
/// ``None``, its row in ``crops`` is zeros, and its row in ``full`` is good.
///
/// ``faces`` has one entry for each path: the box of the picture's largest
/// face as four numbers ``(x1, y1, x2, y2)`` in pixels of the upright picture,
/// or ``None`` for a picture with no face. The square cut around a face is
/// ``face_scale`` times the long side of its box, or ``crop_size`` pixels when
/// ``face_scale`` is ``None``. It slides inward at the picture's edge. A box is
/// refused, and gives no crop, when it has no size, when its centre is not in
/// the picture, or when a number in it is NaN or infinite. So ``(0, 0, 0, 0)``
/// gives no crop, while ``None`` gives the centre crop.
///
/// An entry that is not four numbers is a ``ValueError`` or a ``TypeError`` for
/// the whole call, raised before any picture is read. It does not name the
/// picture, so check stored boxes first.
///
/// ``workers`` pictures are prepared at a time, without the GIL; by default
/// one per core. Setting ``cancel`` stops the batch between pictures.
#[pyfunction]
#[pyo3(signature = (paths, faces = None, crop_size = 320, face_scale = None, workers = None, cancel = None))]
fn pixlstash_tagger_prepare_files<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    faces: Option<Vec<Option<FaceBox>>>,
    crop_size: usize,
    face_scale: Option<f64>,
    workers: Option<usize>,
    cancel: Option<Py<Cancel>>,
) -> PyResult<TaggerArrays<'py>> {
    no_panic(|| {
        let crops = faces.as_deref().map(|faces| QualityCrops {
            faces,
            size: crop_size,
            face_scale,
        });
        let (crops, side) = (crops.as_ref(), prepare::PIXLSTASH_TAGGER_IMAGE_SIZE);
        tagger_arrays(
            py,
            &paths,
            side,
            crops,
            workers,
            cancel.as_ref(),
            |n, flag| prepare::pixlstash_tagger_prepare_files(&paths, crops, n, flag),
        )
    })
}

/// [`pixlstash_tagger_prepare_files`] for the WD14 tagger.
///
/// ``full`` is WD14's input: a ``uint8`` **BGR** array of shape ``(len(paths),
/// size, size, 3)``, each whole picture on a white square. Its numbers are the
/// ones ``wd14_preprocess`` gives, so ``full.astype(numpy.float32)`` is what
/// the model takes. ``crops`` stays RGB. The other arguments and results are
/// the same, and so are the rules for a wrong ``faces`` entry and for an
/// animated file.
///
/// A picture with a side over 32,768 pixels is a ``ValueError``, as in
/// ``wd14_preprocess``, and it gives no crop.
#[pyfunction]
#[pyo3(signature = (paths, size = preprocess::WD14_IMAGE_SIZE, faces = None, crop_size = 320, face_scale = None, workers = None, cancel = None))]
#[expect(clippy::too_many_arguments, reason = "each is an argument in Python")]
fn wd14_prepare_files<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    size: usize,
    faces: Option<Vec<Option<FaceBox>>>,
    crop_size: usize,
    face_scale: Option<f64>,
    workers: Option<usize>,
    cancel: Option<Py<Cancel>>,
) -> PyResult<TaggerArrays<'py>> {
    no_panic(|| {
        let crops = faces.as_deref().map(|faces| QualityCrops {
            faces,
            size: crop_size,
            face_scale,
        });
        let crops = crops.as_ref();
        tagger_arrays(
            py,
            &paths,
            size,
            crops,
            workers,
            cancel.as_ref(),
            |n, flag| prepare::wd14_prepare_files(&paths, size, crops, n, flag),
        )
    })
}

fn model_error(err: ModelError) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

/// The Python exception for one picture's [`ChainError`]: an `OSError` (with
/// its errno) for a file that cannot be read, so a caller can tell a missing
/// drive from a damaged picture; a `ValueError` for a picture that does not
/// decode or cannot be prepared; a `MemoryError` for a picture there is no
/// memory for; a `RuntimeError` for a failed model; an [`InternalError`], a
/// `RuntimeError` too, for a bug in this crate met on that picture.
fn chain_error(err: ChainError) -> PyErr {
    match err {
        ChainError::Read(e) => os_error(e),
        ChainError::Model(e) => model_error(e),
        ChainError::Panic(message) => panic_error(&message),
        ChainError::Decode(e) => decode_error(e),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Load ONNX Runtime from its shared library, given as an absolute path
/// (``libonnxruntime.so.1.x``, ``libonnxruntime.1.x.dylib`` or
/// ``onnxruntime.dll``). Once per process; loading the same library again
/// does nothing. The ``onnxruntime`` Python package's copy works:
/// ``onnxruntime/capi/`` holds it.
#[pyfunction]
fn load_onnxruntime(py: Python<'_>, library: PathBuf) -> PyResult<()> {
    no_panic(|| py.detach(|| runtime::load(&library)).map_err(model_error))
}

/// A ``providers`` list as ONNX Runtime's Python API takes it: names, or
/// ``(name, options)`` pairs whose values are turned to text with ``str``.
fn providers(list: Option<Vec<Bound<'_, PyAny>>>) -> PyResult<Vec<Provider>> {
    list.unwrap_or_default()
        .into_iter()
        .map(|entry| {
            if let Ok(name) = entry.extract::<String>() {
                return Ok(Provider::new(name, Vec::new()));
            }
            let (name, options): (String, Bound<'_, PyDict>) = entry.extract()?;
            let options = options
                .iter()
                .map(|(key, value)| Ok((key.extract::<String>()?, value.str()?.to_string())))
                .collect::<PyResult<_>>()?;
            Ok(Provider::new(name, options))
        })
        .collect()
}

/// Log, on the ``libpixlstash`` logger, why a provider `model` was asked
/// for is not used.
fn log_warnings(py: Python<'_>, model: &Model) -> PyResult<()> {
    if model.warnings().is_empty() {
        return Ok(());
    }
    let logger = py
        .import("logging")?
        .call_method1("getLogger", ("libpixlstash",))?;
    for warning in model.warnings() {
        logger.call_method1("warning", ("%s", warning))?;
    }
    Ok(())
}

/// CLIP's visual model, from a picture's file to its unit-length embedding,
/// as the image-embedding task makes it. Call ``load_onnxruntime`` first.
///
/// ``path`` is the visual half of Immich's ViT-B-32 export
/// (``visual/model.onnx``). ``threads`` is ONNX Runtime's thread count for
/// each batch's run; by default it uses every core. ``providers`` is a list
/// of execution providers in the form ONNX Runtime's ``InferenceSession``
/// takes; by default the model runs on the CPU. A provider that cannot be
/// used is logged on the ``libpixlstash`` logger and left out.
#[pyclass(frozen)]
struct ClipImageModel {
    inner: ClipImage,
}

#[pymethods]
impl ClipImageModel {
    #[new]
    #[pyo3(signature = (path, threads = None, providers = None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        threads: Option<usize>,
        providers: Option<Vec<Bound<'_, PyAny>>>,
    ) -> PyResult<Self> {
        no_panic(|| {
            at_least_one("threads", threads)?;
            let providers = self::providers(providers)?;
            let inner = py
                .detach(|| ClipImage::open(&path, threads, &providers))
                .map_err(model_error)?;
            log_warnings(py, inner.model())?;
            Ok(ClipImageModel { inner })
        })
    }

    /// The execution providers the model runs on, the CPU last.
    #[getter]
    fn providers(&self) -> Vec<&'static str> {
        self.inner.model().providers().to_vec()
    }

    /// The embeddings of the pictures in ``paths``, read as stored (or
    /// turned upright with ``upright=True``): ``workers`` pictures prepared
    /// at a time, one per thread, and up to ``batch`` per model run. The
    /// export PixlStash uses takes one picture per run, so its batches are
    /// of one.
    ///
    /// Returns ``(vectors, errors)``: a ``float32`` array of shape
    /// ``(len(paths), 512)``, and a dict from the place of each picture that
    /// failed to its exception. A failed picture's row is NaN; the others are
    /// still made.
    #[pyo3(signature = (paths, workers = None, upright = false, batch = DEFAULT_BATCH))]
    fn embed_files<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<PathBuf>,
        workers: Option<usize>,
        upright: bool,
        batch: usize,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f32>>, Bound<'py, PyDict>)> {
        no_panic(|| {
            let workers = batch_threads(workers, paths.len())?;
            let batch = at_least_one("batch", batch)?;
            let results = py.detach(|| self.inner.embed_files(&paths, workers, batch, upright));
            let (vectors, errors) = split(py, results, chain_error)?;
            Ok((rows(py, vectors, &[ClipImage::DIMENSIONS])?, errors))
        })
    }
}

/// One picture's tags, or `None` when it failed.
type PictureTags = Option<Vec<String>>;

/// WD14's model and tag list
/// (``SmilingWolf/wd-*-tagger-v3``), from a picture's file to its
/// tags, as the tagging task makes them. Call ``load_onnxruntime`` first.
///
/// ``model`` is its ``model.onnx`` and ``tags`` its ``selected_tags.csv``.
/// ``threads`` is ONNX Runtime's thread count for each batch's run; by
/// default it uses every core. ``providers`` is as for ``ClipImageModel``.
#[pyclass(frozen)]
struct Wd14Model {
    inner: Wd14,
}

#[pymethods]
impl Wd14Model {
    #[new]
    #[pyo3(signature = (model, tags, threads = None, providers = None))]
    fn new(
        py: Python<'_>,
        model: PathBuf,
        tags: PathBuf,
        threads: Option<usize>,
        providers: Option<Vec<Bound<'_, PyAny>>>,
    ) -> PyResult<Self> {
        no_panic(|| {
            at_least_one("threads", threads)?;
            let providers = self::providers(providers)?;
            let inner = py
                .detach(|| Wd14::open(&model, &tags, threads, &providers))
                .map_err(model_error)?;
            log_warnings(py, inner.model())?;
            Ok(Wd14Model { inner })
        })
    }

    /// The execution providers the model runs on, the CPU last.
    #[getter]
    fn providers(&self) -> Vec<&'static str> {
        self.inner.model().providers().to_vec()
    }

    /// The general tags' names as the tag file gives them, in the order of
    /// ``probabilities``' columns.
    #[getter]
    fn general_tags(&self) -> PyResult<Vec<String>> {
        no_panic(|| Ok(self.inner.general_tags().map(str::to_owned).collect()))
    }

    /// The probability of each general tag for the pictures in ``paths``,
    /// turned upright as the tagging task reads them: ``workers`` pictures
    /// prepared at a time, one per thread, and ``batch`` per model run.
    ///
    /// Returns ``(probabilities, errors)``: a ``float32`` array of shape
    /// ``(len(paths), len(general_tags))``, and a dict from the place of each
    /// picture that failed to its exception. A failed picture's row is NaN.
    #[pyo3(signature = (paths, workers = None, batch = DEFAULT_BATCH))]
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<PathBuf>,
        workers: Option<usize>,
        batch: usize,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f32>>, Bound<'py, PyDict>)> {
        no_panic(|| {
            let workers = batch_threads(workers, paths.len())?;
            let batch = at_least_one("batch", batch)?;
            let results = py.detach(|| self.inner.probabilities_files(&paths, workers, batch));
            let (values, errors) = split(py, results, chain_error)?;
            Ok((
                rows(py, values, &[self.inner.general_tags().len()])?,
                errors,
            ))
        })
    }

    /// The tags of the pictures in ``paths``, as the tagging task stores
    /// them: each general tag at or above ``threshold`` and not named in
    /// ``exclude`` (by its name in the tag file), most probable first, with
    /// underscores turned to spaces and in lower case.
    ///
    /// Returns ``(tags, errors)``: one list of tags per picture, ``None`` for
    /// a picture that failed, and a dict from its place to its exception.
    #[pyo3(signature = (paths, *, threshold, exclude = Vec::new(), workers = None, batch = DEFAULT_BATCH))]
    fn tag_files<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<PathBuf>,
        threshold: f64,
        exclude: Vec<String>,
        workers: Option<usize>,
        batch: usize,
    ) -> PyResult<(Vec<PictureTags>, Bound<'py, PyDict>)> {
        no_panic(|| {
            let workers = batch_threads(workers, paths.len())?;
            let batch = at_least_one("batch", batch)?;
            let exclude: HashSet<String> = exclude.into_iter().collect();
            let results = py.detach(|| {
                self.inner
                    .probabilities_files(&paths, workers, batch)
                    .into_iter()
                    .map(|r| {
                        r.and_then(|p| guarded(|| Ok(self.inner.tags(&p, threshold, &exclude))))
                    })
                    .collect::<Vec<_>>()
            });
            split(py, results, chain_error)
        })
    }
}

/// The ``libpixlstash`` Python module.
#[pymodule]
fn libpixlstash(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("InternalError", m.py().get_type::<InternalError>())?;
    m.add("Cancelled", m.py().get_type::<Cancelled>())?;
    m.add_class::<Cancel>()?;
    m.add_function(wrap_pyfunction!(clip_prepare_files, m)?)?;
    m.add_function(wrap_pyfunction!(clip_prepare_frames, m)?)?;
    m.add_function(wrap_pyfunction!(dhash, m)?)?;
    m.add_function(wrap_pyfunction!(pixlstash_tagger_prepare_files, m)?)?;
    m.add_function(wrap_pyfunction!(wd14_prepare_files, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(gif_is_animated, m)?)?;
    m.add_function(wrap_pyfunction!(load_onnxruntime, m)?)?;
    m.add_class::<ClipImageModel>()?;
    m.add_class::<Wd14Model>()?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(resize_pillow, m)?)?;
    m.add_function(wrap_pyfunction!(resize_area, m)?)?;
    m.add_function(wrap_pyfunction!(exif_transpose, m)?)?;
    m.add_function(wrap_pyfunction!(clip_preprocess, m)?)?;
    m.add_function(wrap_pyfunction!(wd14_preprocess, m)?)?;
    m.add_function(wrap_pyfunction!(clip_preprocess_batch, m)?)?;
    m.add_function(wrap_pyfunction!(wd14_preprocess_batch, m)?)?;
    Ok(())
}
