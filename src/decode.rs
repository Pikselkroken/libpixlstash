//! Decoding pictures to the RGB pixels Pillow gives: JPEG, PNG, WebP, GIF,
//! BMP and TIFF here, and HEIC, HEIF and AVIF through `heif` and `avif`.
//!
//! The backend opens a picture with Pillow and calls `convert("RGB")`. Every
//! stored vector and tag came from those bytes, so the decoders here must
//! give the same ones:
//!
//! - JPEG: `zune-jpeg`, which reproduces libjpeg-turbo's integer IDCT and
//!   fancy upsampling, the decoder Pillow's wheels ship. CMYK and greyscale
//!   come out as Pillow converts them.
//! - PNG: the `png` crate. PNG is lossless, so only Pillow's conversions
//!   matter: palette lookup, alpha dropped, low bit depths scaled, 16-bit
//!   colour cut to its high byte, and 16-bit grey clipped at 255, as Pillow's
//!   `I;16` to `RGB` conversion does.
//! - WebP: `image-webp`, which reproduces libwebp's lossy decoding including
//!   its fancy upsampling.
//!
//! `tests/test_parity.py` compares every byte with Pillow.
//!
//! Only the first frame of an animation is decoded. The backend reads
//! animations through its video path instead.

use std::cell::Cell;
use std::fmt;
use std::fs::File;
use std::io::{self, Cursor, Read};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use crate::exif;
use crate::image::{ImageError, check_size};
use crate::{Image, orient};

/// Why a picture could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// Not a JPEG, PNG, WebP, GIF, BMP, TIFF, HEIC, HEIF or AVIF.
    Format,
    /// The file is damaged or truncated; the decoder's message.
    Corrupt(String),
    /// The picture is too large to decode.
    Image(ImageError),
    /// The memory for the pixels could not be allocated.
    OutOfMemory(String),
    /// A valid picture this crate does not decode: a WebP that needs more
    /// decoder memory than its limit, the working memory for its size and
    /// file plus [`WEBP_TABLE_BYTES`]. Pillow may open it. (`image-webp`
    /// 0.2.5 does not count lossless Huffman tables yet: see the README.)
    Unsupported(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Format => write!(
                f,
                "not a JPEG, PNG, WebP, GIF, BMP, TIFF, HEIC, HEIF or AVIF picture"
            ),
            DecodeError::Corrupt(message) => write!(f, "the picture does not decode: {message}"),
            DecodeError::Image(error) => error.fmt(f),
            DecodeError::OutOfMemory(message) => write!(f, "out of memory: {message}"),
            DecodeError::Unsupported(message) => {
                write!(f, "libpixlstash does not decode this picture: {message}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<ImageError> for DecodeError {
    fn from(error: ImageError) -> Self {
        DecodeError::Image(error)
    }
}

/// The largest file [`read_file`] reads: 1 GiB. A picture under
/// [`crate::image::MAX_PIXELS`] compresses far below that, unless it is
/// stored without compression on purpose.
pub const MAX_FILE_BYTES: u64 = 1 << 30;

/// Read a picture file whole, refusing anything but a regular file and
/// files over [`MAX_FILE_BYTES`].
///
/// `std::fs::read` would read `/dev/zero` until memory runs out, and a huge
/// file whole even though the picture in it is small.
///
/// # Errors
///
/// The I/O error, `InvalidInput` for a directory, device or pipe, and
/// `FileTooLarge` for a file over the limit.
pub fn read_file(path: &Path) -> io::Result<Vec<u8>> {
    let not_a_file = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", path.display()),
        )
    };
    // Checked before opening too: opening a named pipe waits for a writer.
    if !std::fs::metadata(path)?.is_file() {
        return Err(not_a_file());
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(not_a_file());
    }
    let too_large = || {
        io::Error::new(
            io::ErrorKind::FileTooLarge,
            format!("{} is larger than {MAX_FILE_BYTES} bytes", path.display()),
        )
    };
    if metadata.len() > MAX_FILE_BYTES {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(metadata.len() as usize)
        .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
    // The file can grow after the check; read one byte past the limit to
    // see that.
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_large());
    }
    Ok(bytes)
}

/// A zeroed buffer of `len` bytes, or an error instead of the abort a
/// failed `vec![0; len]` gives.
fn zeroed(len: usize) -> Result<Vec<u8>, DecodeError> {
    let mut buffer = with_capacity(len)?;
    buffer.resize(len, 0);
    Ok(buffer)
}

/// An empty buffer with room for `len` bytes, or an error instead of an
/// abort.
pub(crate) fn with_capacity(len: usize) -> Result<Vec<u8>, DecodeError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|e| DecodeError::OutOfMemory(format!("{len} bytes: {e}")))?;
    Ok(buffer)
}

/// Check that `len` more bytes of memory can be had, by reserving them and
/// giving them back.
///
/// The JPEG and WebP decoders allocate their own working memory, and a
/// failed allocation there ends the process. Asking first turns the usual
/// case, a picture too large for the memory that is left, into
/// [`DecodeError::OutOfMemory`]. It is a check, not a guarantee: memory
/// another thread takes between the check and the decoder's allocation can
/// still end the process.
fn ensure_free(len: usize, what: &str) -> Result<(), DecodeError> {
    with_capacity(len).map_err(|e| match e {
        DecodeError::OutOfMemory(message) => DecodeError::OutOfMemory(format!("{what}: {message}")),
        other => other,
    })?;
    Ok(())
}

/// A decode that needs more than this takes [`LARGE_DECODES`] first.
const LARGE_DECODE_BYTES: usize = 256 << 20;

/// Held while a large picture is checked and decoded. [`ensure_free`]
/// checks the memory one decode needs; without this, several threads could
/// each pass the check and then all allocate. Smaller pictures run side by
/// side.
static LARGE_DECODES: Mutex<()> = Mutex::new(());

thread_local! {
    /// Whether this thread holds [`LARGE_DECODES`]. A decoder that calls
    /// another, as a TIFF calls the JPEG decoder for each strip, would
    /// otherwise wait on its own lock for ever.
    static HOLDS_LARGE_DECODES: Cell<bool> = const { Cell::new(false) };
}

/// [`LARGE_DECODES`] while it is held by this guard; nothing for a small
/// decode or one inside a large decode on the same thread.
pub(crate) struct LargeDecode(Option<MutexGuard<'static, ()>>);

impl Drop for LargeDecode {
    fn drop(&mut self) {
        if self.0.is_some() {
            HOLDS_LARGE_DECODES.set(false);
        }
    }
}

/// [`LARGE_DECODES`], for a decode that needs `bytes` in all; nothing for a
/// smaller one, or when this thread holds it already.
pub(crate) fn large_decode(bytes: usize) -> LargeDecode {
    if bytes <= LARGE_DECODE_BYTES || HOLDS_LARGE_DECODES.get() {
        return LargeDecode(None);
    }
    let guard = LARGE_DECODES.lock().unwrap_or_else(|e| e.into_inner());
    HOLDS_LARGE_DECODES.set(true);
    LargeDecode(Some(guard))
}

/// Bytes a decoder may need beyond the output: `bytes_per_pixel` for each
/// of `width * height` pixels, rounded up to whole 16-pixel blocks.
fn working_memory(width: usize, height: usize, bytes_per_pixel: usize) -> usize {
    width
        .next_multiple_of(16)
        .saturating_mul(height.next_multiple_of(16))
        .saturating_mul(bytes_per_pixel)
}

/// A picture's file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// JPEG, including MPO, whose first frame is a JPEG.
    Jpeg,
    /// PNG; for APNG, the default image.
    Png,
    /// WebP; for an animation, the first frame.
    Webp,
    /// GIF; for an animation, the first frame.
    Gif,
    /// BMP.
    Bmp,
    /// TIFF; the first image, turned upright as Pillow 13 turns it.
    Tiff,
    /// HEIC or HEIF, which the backend opens with pillow-heif: an ISO base
    /// media file whose major brand pillow-heif's plugin accepts. Its
    /// primary image, as libheif turns and crops it.
    Heif,
    /// AVIF, which the backend opens with Pillow's own plugin: the major
    /// brand `avif` or `avis`. The first frame.
    Avif,
}

/// The major brands pillow-heif's plugin accepts. It is registered before
/// Pillow's AVIF plugin, so it is asked first about `mif1` and `msf1`.
const HEIF_BRANDS: [&[u8; 4]; 10] = [
    b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"mif1", b"msf1",
];

/// The major brands only Pillow's AVIF plugin accepts.
const AVIF_BRANDS: [&[u8; 4]; 2] = [b"avif", b"avis"];

/// The major brand of an ISO base media file: the four bytes after `ftyp`.
fn major_brand(data: &[u8]) -> Option<&[u8]> {
    (data.get(4..8)? == b"ftyp")
        .then(|| data.get(8..12))
        .flatten()
}

/// A decoded picture: its RGB pixels as stored, and the EXIF orientation
/// the backend would turn it by.
#[derive(Debug, Clone)]
pub struct Decoded {
    /// The pixels as `Image.open(path).convert("RGB")` gives them.
    pub image: Image,
    /// 1 to 8; see [`crate::exif`].
    pub orientation: u16,
    /// The file's format.
    pub format: Format,
}

impl Decoded {
    /// The picture turned upright, as the backend's `exif_transposed(...)
    /// .convert("RGB")` gives it.
    ///
    /// # Errors
    ///
    /// [`DecodeError::OutOfMemory`] when there is no memory for the turned
    /// copy.
    pub fn upright(self) -> Result<Image, DecodeError> {
        if self.orientation == 1 {
            return Ok(self.image);
        }
        let buffer = with_capacity(self.image.data().len())?;
        Ok(
            orient::exif_transpose_into(&self.image, self.orientation, buffer)
                .expect("the orientation is always 1 to 8"),
        )
    }
}

/// The format `data` starts with, if it is one this module decodes.
pub fn sniff(data: &[u8]) -> Option<Format> {
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(Format::Jpeg)
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Format::Png)
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some(Format::Webp)
    } else if crate::gif::sniff(data) {
        Some(Format::Gif)
    } else if crate::bmp::sniff(data) {
        Some(Format::Bmp)
    } else if crate::tiff::sniff(data) {
        Some(Format::Tiff)
    } else if major_brand(data).is_some_and(|b| HEIF_BRANDS.iter().any(|h| h[..] == *b)) {
        Some(Format::Heif)
    } else if major_brand(data).is_some_and(|b| AVIF_BRANDS.iter().any(|a| a[..] == *b)) {
        Some(Format::Avif)
    } else {
        None
    }
}

/// Decode a JPEG, PNG, WebP, GIF, BMP or TIFF file's bytes to RGB, as
/// Pillow does.
///
/// # Errors
///
/// [`DecodeError::Format`] for any other format, [`DecodeError::Corrupt`]
/// for a damaged file, and [`DecodeError::Image`] for a picture over
/// [`crate::image::MAX_PIXELS`], which Pillow refuses as a decompression
/// bomb. The size is checked from the header, before the pixels are
/// allocated. [`DecodeError::Unsupported`] for a WebP whose decoding needs
/// more memory than [`WEBP_TABLE_BYTES`] allows, except, for now, a lossless
/// WebP's Huffman tables, which `image-webp` 0.2.5 does not count (see the
/// README's known gap).
pub fn decode(data: &[u8]) -> Result<Decoded, DecodeError> {
    let format = sniff(data).ok_or(DecodeError::Format)?;
    let (image, meta) = match format {
        Format::Jpeg => (decode_jpeg(data)?, exif::jpeg_metadata(data)),
        Format::Png => (
            decode_png(data)?,
            exif::png_metadata(data).map_err(corrupt)?,
        ),
        Format::Webp => (decode_webp(data)?, exif::webp_metadata(data)),
        // Pillow reads no EXIF from either.
        Format::Gif => (crate::gif::decode(data)?, exif::Metadata::default()),
        Format::Bmp => (crate::bmp::decode(data)?, exif::Metadata::default()),
        // Pillow turns a TIFF upright as it loads it, so nothing is left to
        // turn.
        Format::Tiff => (crate::tiff::decode(data)?, exif::Metadata::default()),
        Format::Heif | Format::Avif => return decode_isobmff(data, format),
    };
    Ok(Decoded {
        image,
        orientation: meta.orientation(),
        format,
    })
}

/// HEIC, HEIF and AVIF, through the libraries the backend's plugins use.
#[cfg(feature = "native")]
fn decode_isobmff(data: &[u8], format: Format) -> Result<Decoded, DecodeError> {
    use crate::heif::Outcome;
    if format == Format::Heif {
        match crate::heif::decode(data)? {
            Outcome::Decoded(image, orientation) => {
                return Ok(Decoded {
                    image,
                    orientation,
                    format,
                });
            }
            // Pillow asks its AVIF plugin next, which accepts only these.
            Outcome::NotOpened(_) if matches!(major_brand(data), Some(b"mif1" | b"msf1")) => {}
            Outcome::NotOpened(error) => return Err(error),
        }
    }
    let (image, orientation) = crate::avif::decode(data)?;
    Ok(Decoded {
        image,
        orientation,
        format: Format::Avif,
    })
}

/// Without the `native` feature there is no HEIC, HEIF or AVIF decoder.
#[cfg(not(feature = "native"))]
fn decode_isobmff(_data: &[u8], format: Format) -> Result<Decoded, DecodeError> {
    Err(DecodeError::Unsupported(format!(
        "{format:?}: libpixlstash was built without the native feature"
    )))
}

pub(crate) fn corrupt(error: impl fmt::Display) -> DecodeError {
    DecodeError::Corrupt(error.to_string())
}

/// Pixels of `channels` samples appended to `rgb` as `convert("RGB")` makes
/// them: RGB copied, alpha dropped, and any other count taken as grey.
pub(crate) fn extend_rgb(rgb: &mut Vec<u8>, samples: &[u8], channels: usize) {
    match channels {
        3 => rgb.extend_from_slice(samples),
        4 => rgb.extend(
            samples
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]]),
        ),
        _ => rgb.extend(samples.iter().flat_map(|&v| [v, v, v])),
    }
}

/// Pixel `x` of a row packed `bits` (1, 2 or 4) to a sample, first pixel in
/// the high bits.
pub(crate) fn index_at(src: &[u8], x: usize, bits: u8) -> u8 {
    let bits = usize::from(bits);
    let at = x * bits;
    src[at / 8] >> (8 - bits - at % 8) & ((1 << bits) - 1)
}

pub(crate) fn truncated() -> DecodeError {
    corrupt("image file is truncated")
}

pub(crate) fn decode_jpeg(data: &[u8]) -> Result<Image, DecodeError> {
    decode_jpeg_as(data, true)
}

/// A three-component JPEG's samples as stored, with no colour conversion:
/// how libtiff has libjpeg decode a JPEG-compressed RGB TIFF.
pub(crate) fn decode_jpeg_unconverted(data: &[u8]) -> Result<Image, DecodeError> {
    decode_jpeg_as(data, false)
}

fn decode_jpeg_as(data: &[u8], convert: bool) -> Result<Image, DecodeError> {
    match decode_jpeg_with(data, true, convert) {
        Ok(image) => Ok(image),
        // libjpeg-turbo carries on past damaged scan data with a warning,
        // which Pillow ignores, so such a picture opens there. It refuses a
        // file that ends before the decoder is done. A complete file reaches
        // its end-of-image marker; a truncated one does not.
        Err(strict_error) if ends_after_scan(data) => {
            decode_jpeg_with(data, false, convert).map_err(|lenient_error| match lenient_error {
                // Out of memory clears with time; the damage does not. Say
                // the one the task can act on.
                DecodeError::OutOfMemory(_) => lenient_error,
                _ => strict_error,
            })
        }
        Err(strict_error) => Err(strict_error),
    }
}

/// A JPEG's size and component count from its frame header, without
/// decoding it.
pub(crate) fn jpeg_size(data: &[u8]) -> Result<(usize, usize, usize), DecodeError> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::options::DecoderOptions;

    let options = DecoderOptions::default()
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX));
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(data), options);
    decoder.decode_headers().map_err(corrupt)?;
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| corrupt("no frame header"))?;
    let components = decoder
        .input_colorspace()
        .ok_or_else(|| corrupt("no frame header"))?
        .num_components();
    Ok((width, height, components))
}

fn decode_jpeg_with(data: &[u8], strict: bool, convert: bool) -> Result<Image, DecodeError> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;

    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        // JPEG's own limit; the pixel count is checked below.
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
        .set_strict_mode(strict);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(data), options);
    decoder.decode_headers().map_err(corrupt)?;
    if !convert {
        let stored = decoder
            .input_colorspace()
            .ok_or_else(|| corrupt("no frame header"))?;
        if stored.num_components() != 3 {
            return Err(corrupt("an unconverted JPEG needs three components"));
        }
        decoder.set_options(options.jpeg_set_out_colorspace(stored));
    }
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| corrupt("no frame header"))?;
    check_size(width, height)?;
    let size = decoder
        .output_buffer_size()
        .ok_or_else(|| corrupt("the picture is too large"))?;
    // A progressive picture is held as 16-bit coefficients for each
    // component until its last scan. A baseline one whose components come
    // in separate scans is held as 32-bit coefficients. A baseline one with
    // every component in its first scan needs a row of blocks.
    let info = decoder.info().ok_or_else(|| corrupt("no frame header"))?;
    let components = usize::from(info.components);
    let (bytes_per_component, what) = if info.sof.is_progressive() {
        (2, "a progressive JPEG's coefficients")
    } else if first_scan_components(data).is_some_and(|n| n < components) {
        (4, "a multi-scan JPEG's coefficients")
    } else {
        (0, "")
    };
    let working = working_memory(width, height, bytes_per_component * components);
    let _large = large_decode(size.saturating_add(working));
    let mut pixels = zeroed(size)?;
    if working > 0 {
        ensure_free(working, what)?;
    }
    decoder.decode_into(&mut pixels).map_err(jpeg_error)?;
    Ok(Image::new(width, height, 3, pixels)?)
}

/// `zune-jpeg`'s error as a [`DecodeError`]. Where it could not allocate
/// its coefficients it says so in words, and that is
/// [`DecodeError::OutOfMemory`], which the task retries, not a damaged file.
fn jpeg_error(error: zune_jpeg::errors::DecodeErrors) -> DecodeError {
    match error {
        zune_jpeg::errors::DecodeErrors::FormatStatic(message)
            if message.starts_with("Could not allocate") =>
        {
            DecodeError::OutOfMemory(message.to_string())
        }
        other => corrupt(other),
    }
}

/// The number of components the first scan holds, if the segments up to it
/// can be walked.
fn first_scan_components(data: &[u8]) -> Option<usize> {
    first_scan(data)
        .and_then(|at| data.get(at + 4))
        .map(|&n| usize::from(n))
}

/// Whether an end-of-image marker follows the first scan. In scan data a
/// 0xFF byte is always followed by 0x00 or a marker, so `FF D9` there is the
/// end of the image. The scan is found by walking the segments, because an
/// EXIF thumbnail inside APP1 has a scan and an end marker of its own.
fn ends_after_scan(data: &[u8]) -> bool {
    first_scan(data).is_some_and(|at| data[at..].windows(2).any(|w| w == [0xFF, 0xD9]))
}

/// Where the first scan's marker is, if the segments up to it can be walked.
fn first_scan(data: &[u8]) -> Option<usize> {
    let mut at = 2; // after SOI
    while at + 4 <= data.len() {
        if data[at] != 0xFF {
            return None;
        }
        match data[at + 1] {
            0xFF => at += 1, // fill byte
            0xDA => return Some(at),
            0x01 | 0xD0..=0xD8 => at += 2,
            0xD9 => return None,
            _ => at += 2 + usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]])),
        }
    }
    None
}

fn decode_png(data: &[u8]) -> Result<Image, DecodeError> {
    use png::{BitDepth, ColorType, Transformations};

    // The default limit of 64 MiB bounds what the decoder allocates for
    // itself: chunk data and one row. The pixel buffer is ours, sized from
    // the header after `check_size`.
    let mut decoder = png::Decoder::new(Cursor::new(data));
    // Palette, low bit depths and tRNS expanded to 8 bits; 16 bits kept,
    // because Pillow treats 16-bit grey unlike the other 16-bit types.
    decoder.set_transformations(Transformations::EXPAND);
    decoder.set_ignore_text_chunk(true);
    // `convert("RGB")` does not apply the ICC profile, and unpacking it
    // costs memory a small file can make huge.
    decoder.set_ignore_iccp_chunk(true);
    let header = decoder.read_header_info().map_err(corrupt)?;
    let (width, height) = (header.width as usize, header.height as usize);
    let stored = header.color_type;
    check_size(width, height)?;
    let mut reader = decoder.read_info().map_err(corrupt)?;
    let mut buffer = zeroed(
        reader
            .output_buffer_size()
            .ok_or_else(|| corrupt("the picture is too large"))?,
    )?;
    let (color_type, bit_depth) = reader.output_color_type();
    read_rows(
        &mut reader,
        &mut buffer,
        width,
        height,
        color_type,
        bit_depth,
    )?;
    let channels = color_type.samples();
    let wide = bit_depth == BitDepth::Sixteen;
    let bytes_per_sample = if wide { 2 } else { 1 };

    let mut rgb = with_capacity(width * height * 3)?;
    for pixel in buffer.chunks_exact(channels * bytes_per_sample) {
        // Sample `i`: its high byte for 16 bits, as Pillow's `;16B` unpackers
        // take it.
        let sample = |i: usize| pixel[i * bytes_per_sample];
        match (stored, channels) {
            // 16-bit grey opens as mode I;16 (with or without tRNS, which
            // EXPAND turns into an alpha channel), and I;16 to RGB clips.
            (ColorType::Grayscale, _) if wide => {
                let v = u16::from_be_bytes([pixel[0], pixel[1]]).min(255) as u8;
                rgb.extend([v, v, v]);
            }
            (_, 1 | 2) => {
                let v = sample(0);
                rgb.extend([v, v, v]);
            }
            (_, 3 | 4) => rgb.extend([sample(0), sample(1), sample(2)]),
            _ => return Err(corrupt(format!("{channels} channels after expansion"))),
        }
    }
    Ok(Image::new(width, height, 3, rgb)?)
}

/// Read every row of the image into `buffer`, and stop there.
///
/// Pillow stops reading once the last row is filled, so it opens a file
/// whose end is cut off after that: the zlib checksum, the last chunk's CRC
/// and the `IEND` chunk. `Reader::next_frame` fails on such a file.
fn read_rows(
    reader: &mut png::Reader<Cursor<&[u8]>>,
    buffer: &mut [u8],
    width: usize,
    height: usize,
    color_type: png::ColorType,
    bit_depth: png::BitDepth,
) -> Result<(), DecodeError> {
    use png::InterlaceInfo;

    let bits_per_pixel = color_type.samples() * bit_depth as usize;
    let stride = reader
        .output_line_size(width as u32)
        .ok_or_else(|| corrupt("the picture is too large"))?;
    if buffer.len() < stride * height {
        return Err(corrupt("the row size does not match the image size"));
    }
    let interlaced = reader.info().interlaced;
    let mut row = vec![0; stride];
    for y in 0..row_count(width, height, interlaced) {
        match reader.read_row(&mut row).map_err(corrupt)? {
            // Rows without interlacing come in order.
            Some(InterlaceInfo::Null(_)) => {
                buffer[y * stride..(y + 1) * stride].copy_from_slice(&row);
            }
            // The pass's own width bounds what is read from `row`.
            Some(InterlaceInfo::Adam7(info)) => {
                png::expand_interlaced_row(buffer, stride, &row, &info, bits_per_pixel as u8);
            }
            None => return Err(corrupt("fewer rows than the header gives")),
        }
    }
    // Read on to the end of the pixel data, which checks the last chunk's
    // CRC: damaged pixel data is refused, as Pillow's zlib refuses it. A file
    // that simply ends is accepted, as Pillow accepts it.
    match reader.read_row(&mut row) {
        Ok(_) => Ok(()),
        Err(png::DecodingError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            Ok(())
        }
        Err(e) => Err(corrupt(e)),
    }
}

/// The rows a PNG holds: `height`, or for Adam7 the rows of its seven
/// passes, leaving out passes with no pixels as the decoder does.
fn row_count(width: usize, height: usize, interlaced: bool) -> usize {
    if !interlaced {
        return height;
    }
    const PASSES: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    PASSES
        .iter()
        .map(|&(x0, y0, dx, dy)| {
            let columns = width.saturating_sub(x0).div_ceil(dx);
            let rows = height.saturating_sub(y0).div_ceil(dy);
            if columns == 0 { 0 } else { rows }
        })
        .sum()
}

/// The memory `image-webp` may take for a WebP beyond the pixels: mostly
/// lossless Huffman tables. A picture names up to 65,536 groups of five
/// tables, and a group's tables take up to 50 KiB, so a file of a few MB
/// can ask for over 3 GB. libwebp's encoder writes at most 2,600 groups
/// (`MAX_HUFF_IMAGE_SIZE`), 130 MiB at most. A file that needs more is
/// valid but refused as [`DecodeError::Unsupported`], for the backend to
/// open with Pillow. `image-webp` 0.2.5 does not count the tables against
/// this limit yet (see the README's known gap).
pub const WEBP_TABLE_BYTES: usize = 160 << 20;

fn decode_webp(data: &[u8]) -> Result<Image, DecodeError> {
    let first = match data.get(12..16) {
        Some(b"VP8X") => Some(first_picture(data)?),
        _ => None,
    };
    let copied = first.as_ref().map_or(0, Vec::len);
    let data = first.as_deref().unwrap_or(data);
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(data)).map_err(corrupt)?;
    let (width, height) = decoder.dimensions();
    let (width, height) = (width as usize, height as usize);
    check_size(width, height)?;
    let size = decoder
        .output_buffer_size()
        .ok_or_else(|| corrupt("the picture is too large"))?;
    // Lossy decoding without alpha keeps its planes: under four bytes a
    // pixel. Alpha is decoded as a lossless picture beside them, lossless
    // decoding keeps its own copy of the pixels and of each transform's
    // output, and an animation a canvas and a frame: up to eight.
    let lossy = decoder.is_lossy() && !decoder.has_alpha() && !decoder.is_animated();
    // The lossy decoder also copies the file's partitions, once.
    let working =
        working_memory(width, height, if lossy { 4 } else { 8 }).saturating_add(data.len());
    let _large = large_decode(size.saturating_add(working).saturating_add(copied));
    let mut buffer = zeroed(size)?;
    ensure_free(working, "the WebP decoder's working memory")?;
    // `image-webp` counts what it allocates and fails cleanly past a limit.
    // Beyond the working memory checked above, the limit allows for the
    // tables (not counted by 0.2.5 yet: the README's known gap), which almost no picture comes near, so they are not reserved,
    // and for the lossy decoder's buffer for its last partition, which grows
    // to a power of two before it is copied.
    let limit = working
        .saturating_add(data.len().checked_next_power_of_two().unwrap_or(usize::MAX))
        .saturating_add(WEBP_TABLE_BYTES);
    decoder.set_memory_limit(limit);
    decoder
        .read_image(&mut buffer)
        .map_err(|error| match error {
            image_webp::DecodingError::MemoryLimitExceeded => DecodeError::Unsupported(format!(
                "the WebP needs more than {} MiB of decoder memory",
                limit >> 20
            )),
            other => corrupt(other),
        })?;
    if decoder.has_alpha() {
        let mut rgb = with_capacity(width * height * 3)?;
        extend_rgb(&mut rgb, &buffer, 4);
        Ok(Image::new(width, height, 3, rgb)?)
    } else {
        Ok(Image::new(width, height, 3, buffer)?)
    }
}

/// The first picture of an extended (`VP8X`) WebP, in a container that
/// `image-webp` reads as libwebp, and so Pillow, reads the file's own.
/// libwebp:
///
/// - takes an animation frame's size from the frame itself, not from its
///   `ANMF` chunk, and never blends the first frame, so transparent pixels
///   keep their colour;
/// - opens a file whose flags name an `EXIF`, `XMP ` or `ALPH` chunk that is
///   not there, or whose `ANIM` chunk is longer than it needs;
/// - takes whether a still lossless picture has alpha from the picture's own
///   header, whatever the flags say;
/// - passes over an animation frame without a picture, and over every frame
///   of a picture whose flags do not name an animation;
/// - counts a chunk's pad byte in the least size of an `ANIM` (6) or `ANMF`
///   (16) chunk, so one byte fewer passes;
/// - refuses a file with a `VP8X` chunk that is not ten bytes long, a chunk
///   that is out of place or runs past the end, or a frame that does not fit
///   the canvas (a still picture must fill it).
///
/// The VP8 decoder sizes its planes from the frame's header and compares
/// sizes only after decoding. The check here keeps a file of a few hundred
/// bytes from making it allocate 400 MB.
fn first_picture(data: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let damaged = || corrupt("a WebP chunk is damaged or out of place");
    let int24 = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], 0]);
    let stored = |body: &[u8]| 8 + body.len().next_multiple_of(2);
    let push = |out: &mut Vec<u8>, kind: &[u8], body: &[u8]| {
        out.extend_from_slice(kind);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        out.resize(out.len().next_multiple_of(2), 0);
    };

    let end = (u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize).saturating_add(8);
    let mut whole = end <= data.len();
    let animated = data.get(20).is_some_and(|flags| flags & 0x02 != 0);
    let body = data.get(12..end.min(data.len())).unwrap_or_default();
    let mut chunks = riff_chunks(body, animated);
    let header = match chunks.next() {
        Some((_, body, _)) if body.len() == 10 && body[0] & !0x3E == 0 => body,
        _ => return Err(damaged()),
    };
    let (across, down) = (int24(header, 4) + 1, int24(header, 7) + 1);

    let mut out = Vec::new();
    let (mut anim, mut frame, mut alpha) = (false, None, None);
    for (kind, body, fits) in chunks {
        whole &= fits;
        // A picture comes right after its `ANMF` header, or its `ALPH`.
        let (in_frame, with_alpha): (Option<&[u8]>, Option<&[u8]>) = (frame.take(), alpha.take());
        if with_alpha.is_some() && kind != b"VP8 " {
            return Err(damaged());
        }
        match kind {
            b"ANIM" if body.len() >= 5 => anim = true,
            b"ANMF" if anim && body.len() >= 15 => frame = animated.then_some(body),
            // libwebp passes over it after a picture said to have no alpha.
            b"ALPH" if !animated && header[0] & 0x10 == 0 && !out.is_empty() => {}
            b"ALPH" => (frame, alpha) = (in_frame, Some(body)),
            b"VP8 " | b"VP8L" => {
                let (width, height) = frame_size(kind, body).ok_or_else(damaged)?;
                let size = 16 + with_alpha.map_or(0, stored) + stored(body);
                let (fills, placed) = match in_frame {
                    Some(head) => (
                        2 * int24(head, 0) + width <= across && 2 * int24(head, 3) + height <= down,
                        size <= head.len().next_multiple_of(2),
                    ),
                    None => (
                        (width, height) == (across, down),
                        !animated && !anim && out.is_empty(),
                    ),
                };
                if !fills {
                    return Err(corrupt(format!(
                        "a VP8 frame of {width}x{height} in a {across}x{down} picture"
                    )));
                }
                if !placed {
                    return Err(damaged());
                }
                if !out.is_empty() {
                    continue;
                }
                // All of it is in the file, but for a last chunk's pad byte.
                out = with_capacity(data.len() + 1)?;
                out.extend_from_slice(&data[..12]);
                push(&mut out, b"VP8X", header);
                // Only the flags for animation and alpha, and alpha only
                // where it is. A still lossless picture's own header says so.
                out[20] &= if animated || with_alpha.is_some() {
                    0x12
                } else {
                    0x02
                };
                if !animated && kind == b"VP8L" {
                    out[20] |= body[4] & 0x10; // `frame_size` read this byte.
                }
                if let Some(head) = in_frame {
                    // Its colour and loop count do not change the first frame.
                    push(&mut out, b"ANIM", &[0; 6]);
                    out.extend_from_slice(b"ANMF");
                    out.extend_from_slice(&(size as u32).to_le_bytes());
                    out.extend_from_slice(&head[..6]);
                    out.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
                    out.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
                    out.extend_from_slice(&head[12..15]);
                    out.push(0x02); // Not blended.
                }
                if let Some(alpha) = with_alpha {
                    push(&mut out, b"ALPH", alpha);
                }
                push(&mut out, kind, body);
            }
            b"ANIM" | b"ANMF" | b"VP8X" => return Err(damaged()),
            _ => {}
        }
    }
    if !whole || frame.is_some() || alpha.is_some() || out.is_empty() {
        return Err(damaged());
    }
    let size = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    Ok(out)
}

/// The size in the header of a `VP8 ` or `VP8L` chunk. `None` for another
/// kind of chunk, a wrong signature, a VP8 frame that is not a key frame and
/// a size of zero. The decoder checks the rest of the header.
fn frame_size(kind: &[u8], body: &[u8]) -> Option<(u32, u32)> {
    let (width, height) = match (kind, body) {
        (b"VP8 ", [tag, _, _, 0x9D, 0x01, 0x2A, w0, w1, h0, h1, ..]) if tag & 1 == 0 => (
            u32::from_le_bytes([*w0, *w1 & 0x3F, 0, 0]),
            u32::from_le_bytes([*h0, *h1 & 0x3F, 0, 0]),
        ),
        (b"VP8L", [0x2F, a, b, c, d, ..]) => {
            let bits = u32::from_le_bytes([*a, *b, *c, *d]);
            ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        }
        _ => return None,
    };
    (width > 0 && height > 0).then_some((width, height))
}

/// The chunks of a RIFF body, as (kind, data, whole). A chunk that says it
/// runs past the end is the last. It has the bytes that are there and is not
/// `whole`. With `frames`, the chunks inside an `ANMF` chunk come after it.
fn riff_chunks(mut data: &[u8], frames: bool) -> impl Iterator<Item = (&[u8], &[u8], bool)> {
    std::iter::from_fn(move || {
        let kind = data.get(..4)?;
        let len = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?) as usize;
        let end = 8usize.saturating_add(len);
        let body = &data[8..end.min(data.len())];
        let next = end.saturating_add(len & 1);
        let whole = next <= data.len();
        let next = if frames && kind == b"ANMF" {
            8 + 16
        } else {
            next
        };
        data = data.get(next..).unwrap_or_default();
        Some((kind, body, whole))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_decode_inside_another_on_one_thread_does_not_wait_for_itself() {
        // A TIFF holds the lock while each JPEG strip takes it again.
        let (send, receive) = std::sync::mpsc::channel();
        let (finish, done) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            let outer = large_decode(LARGE_DECODE_BYTES + 1);
            let inner = large_decode(LARGE_DECODE_BYTES + 1);
            send.send(()).unwrap();
            drop(inner);
            drop(outer);
            // Released: the next large decode on this thread holds the lock
            // again, until it is done.
            let again = large_decode(LARGE_DECODE_BYTES + 1);
            send.send(()).unwrap();
            done.recv().unwrap();
            drop(again);
        });
        let wait = std::time::Duration::from_secs(10);
        assert!(
            receive.recv_timeout(wait).is_ok(),
            "the inner decode waited"
        );
        assert!(
            receive.recv_timeout(wait).is_ok(),
            "the third decode waited"
        );
        assert!(
            LARGE_DECODES.try_lock().is_err(),
            "the third decode ran unlocked"
        );
        finish.send(()).unwrap();
        // And another thread can take it once that one is done.
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _held = large_decode(LARGE_DECODE_BYTES + 1);
            send.send(()).unwrap();
        });
        assert!(
            receive.recv_timeout(wait).is_ok(),
            "the lock was never released"
        );
    }

    #[test]
    fn a_jpeg_coefficient_buffer_that_cannot_be_had_is_out_of_memory() {
        use zune_jpeg::errors::DecodeErrors;
        let short = DecodeErrors::FormatStatic("Could not allocate baseline coefficient buffer");
        assert!(matches!(jpeg_error(short), DecodeError::OutOfMemory(_)));
        let damaged = DecodeErrors::FormatStatic("Bad Huffman table");
        assert!(matches!(jpeg_error(damaged), DecodeError::Corrupt(_)));
    }

    #[test]
    fn a_chunk_that_runs_past_the_end_is_still_walked() {
        let mut data = b"VP8X".to_vec();
        data.extend(10u32.to_le_bytes());
        data.extend([0; 10]);
        data.extend(b"VP8 ");
        data.extend(0x7FFF_FFF0u32.to_le_bytes());
        data.extend(b"frame");
        let chunks: Vec<_> = riff_chunks(&data, true).collect();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1], (&b"VP8 "[..], &b"frame"[..], false));
    }

    #[test]
    fn a_still_lossless_webp_says_itself_whether_it_is_transparent() {
        for (flag, said) in [(0, 0), (0, 0x10), (0x10, 0), (0x10, 0x10)] {
            let mut file = b"RIFF\x24\0\0\0WEBPVP8X\x0A\0\0\0".to_vec();
            file.extend([flag, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            file.extend(b"VP8L\x05\0\0\0\x2F\0\0\0");
            file.extend([said, 0]);
            let flags = first_picture(&file).unwrap()[20];
            assert_eq!(flags, said, "the container's flag is {flag:#x}");
        }
    }

    #[test]
    fn other_formats_are_refused_by_name() {
        assert_eq!(decode(b"\0\0\0\x0cjP  ").unwrap_err(), DecodeError::Format);
        assert_eq!(decode(b"").unwrap_err(), DecodeError::Format);
    }

    #[test]
    fn a_truncated_file_is_an_error_not_a_picture() {
        // A tiny valid PNG, cut before its pixel data ends.
        let png: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE,
        ];
        assert!(matches!(decode(png), Err(DecodeError::Corrupt(_))));
    }
}
