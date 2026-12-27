#![no_main]

use libpixlstash::decode::Format;

libfuzzer_sys::fuzz_target!(|data: &[u8]| -> libfuzzer_sys::Corpus {
    libpixlstash_fuzz::run(data, Format::Jpeg)
});
