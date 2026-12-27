//! Fuzz targets for the decoders, one per format, run by hand or on a
//! schedule. They are not part of the library: this folder is its own Cargo
//! workspace, and the crate and the wheel do not contain it.
//!
//! They need cargo-fuzz and a nightly compiler, which only these commands
//! use. The library still builds with the version in `rust-toolchain.toml`:
//!
//! ```text
//! rustup toolchain install nightly-2026-12-01 --profile minimal
//! cargo +nightly-2026-12-01 install cargo-fuzz --version 0.13.2 --locked
//! ```
//!
//! The C libraries are built a second time, with the address sanitizer and
//! with the coverage counters that lead the fuzzer into them:
//!
//! ```text
//! export CFLAGS="-fsanitize=address,fuzzer-no-link -g -fno-omit-frame-pointer"
//! CC=clang CXX=clang++ CXXFLAGS="$CFLAGS" python native/build.py \
//!     --prefix target/native-fuzz --work target/native-fuzz-work
//! ```
//!
//! Then, for one format, ten minutes from the seeds in `seeds/`:
//!
//! ```text
//! mkdir -p fuzz/corpus/avif
//! LIBPIXLSTASH_NATIVE="$PWD/target/native-fuzz" cargo +nightly-2026-12-01 \
//!     fuzz run avif fuzz/corpus/avif fuzz/seeds/avif -- -max_total_time=600 \
//!     -max_len=262144 -timeout=300 -rss_limit_mb=6144 -malloc_limit_mb=3072
//! ```
//!
//! The limits are wide on purpose. A small valid file can hold a picture at the
//! crate's pixel limit. In this build, such files took up to two minutes. Most
//! took under 1.3 GB, but a JPEG with one scan per component took 3.4 GB, with
//! 2.9 GB of it in one allocation.
//!
//! The `png`, `fdeflate` and `miniz_oxide` crates skip checksums in a fuzzing
//! build, so a reported file may need its checksums corrected before the
//! library shows the same fault.

use libfuzzer_sys::Corpus;
use libpixlstash::decode::{Format, decode, sniff};

/// Decode `data` and turn it upright, as every caller does, if it is a file
/// of `format`. Any other file belongs to another target, so it is not kept.
/// A file may be refused; it must not panic, abort or touch memory it should
/// not.
pub fn run(data: &[u8], format: Format) -> Corpus {
    if sniff(data) != Some(format) {
        return Corpus::Reject;
    }
    if let Ok(picture) = decode(data) {
        let _ = picture.upright();
    }
    Corpus::Keep
}
