# Review context for the AI reviewer

libpixlstash: a Rust crate (`src/`) with Python bindings (PyO3, `src/python.rs`)
that decodes pictures and prepares them for models, giving exactly the bytes
Pillow and OpenCV give. It links C libraries for HEIC, HEIF and AVIF
(`native/`). Loaded by `.github/workflows/ai-review.yml` from `main`.

## How to review

- Report only defects you can point at in the diff: a wrong result, a crash, a
  memory-safety or security hole, or a broken rule below. Say what input
  breaks it.
- Skip style, naming, formatting and lint; rustfmt, clippy, ruff and CI cover
  them. Skip speculative "consider adding" advice and do not restate what the
  diff does.
- Few findings beat many. No findings is a valid review.

## Already enforced by CI, do not report

rustfmt, clippy and ruff warnings; unpinned action references; the release workflow
restoring a cache or publishing from anything but a `v*` tag
(`tests/test_release_workflow.py`).

## Known non-findings, do not report

None of these excuses a memory-safety, data-loss or secret-exposure defect:
report those whatever this list says.

- **Code that does not exist.** A suggestion that relies on an existing
  function, type or config key must name one that exists in the repository;
  check before suggesting it. Proposing a new helper is fine when the
  suggestion includes it.
- **Arithmetic that looks odd.** The Pillow and OpenCV ports keep the
  originals' arithmetic on purpose: Pillow's 22-bit fixed-point weights and
  8-bit intermediate image, OpenCV's `f32` area sums in their original order.
  "Use f64", "round instead of truncate" or "reorder this sum" changes the
  output bytes and is wrong, unless the diff itself departs from the original.
- **Copies in `src/python.rs`.** Every picture is copied in from numpy while
  the GIL is held, on purpose: reading numpy's memory in place with the GIL
  released is not safe. Do not suggest borrowing the array instead.

## Rules to check

- **Byte for byte.** A change to decoding, resizing or preprocessing must keep
  the output identical to Pillow, OpenCV or `tests/reference.py`, and the
  parity tests (`tests/test_parity.py` and the decode tests) must cover it with
  no tolerance. A tolerance added to a parity assertion is a finding.
- **Untrusted input.** Every file is untrusted. A size, count or offset read
  from a file must be checked before it sizes an allocation or indexes a
  buffer. An allocation sized from file data without a limit, a `unwrap()` or
  `expect()` on file data, or a panic a file can trigger is a finding. A
  decoder returns an error; it never aborts the process.
- **Unsafe code.** Each `unsafe` block states the invariant it relies on, and
  the code before it establishes that invariant. An `unsafe` block without one
  is a finding.
- **The GIL.** Work on pixels runs with the GIL released; Python objects are
  touched only while it is held.
- **C libraries.** `native/build.py` pins every library by SHA-256 or full
  commit id. A new or changed download without one is a finding. Symbols stay
  hidden in the wheel.
- **Tests.** A test that would still pass with the fix reverted is a finding.

## Repository rules

- The library (`src/`, `native/`, `build.rs`) is Apache-2.0. `tests/` and
  `benches/` are GPL-3.0 because they hold code copied from PixlStash. Code
  copied from `tests/` or `benches/` into the library is a finding.
- A port of outside code keeps its source's notice, and the source and its
  licence are listed in `THIRD_PARTY_NOTICES.md`. A new dependency compiled
  into the wheel whose licence is not covered there is a finding.
- No real home paths or real addresses in code, tests or docs.
