# Claude instructions for libpixlstash

libpixlstash decodes pictures and prepares them for models in Rust, for
Python, giving exactly the bytes Pillow and OpenCV give. PixlStash
(<https://github.com/pikselkroken/pixlstash>) is its main user. The README
explains the design; read the section for the code you change.

## Working in the checkout

Several agent sessions can share one clone. They cannot see each other. Before
you change anything, run `git status && git branch --show-current`. If the tree
has changes you did not make, or the branch is another session's work, say so
and stop.

Start each piece of work on its own branch from `main`:

```
git fetch origin && git checkout -b <branch> origin/main
```

Stage files by name. Never use `git add -A`, and never stage a file you did
not write in this session. Do not create a worktree on your own.

## Licences: keep the two parts apart

- **The library** (`src/`, `native/`, `build.rs`) is Apache-2.0.
- **`tests/` and `benches/`** are GPL-3.0 (`tests/LICENSE`). `tests/reference.py`
  is copied from PixlStash, which is GPL-3.0.
- **Never copy code from `tests/` or `benches/` into the library.** Write it
  again from the outside source (Pillow, OpenCV), not from the reference.
- `Cargo.toml`'s `include` lists what goes to crates.io. Keep it a list of what
  to upload, so `tests/` and `benches/` never ship.
- A port of outside code keeps its source's notice, and
  `THIRD_PARTY_NOTICES.md` names the source and holds its licence. A new crate
  compiled into the wheel needs its licence covered there too.

## Byte for byte

- The Pillow and OpenCV ports keep the originals' arithmetic exactly. Do not
  "improve" an odd-looking step; it is there because the original does it.
- Every decode, resize or preprocessing change is checked against Pillow,
  OpenCV or `tests/reference.py` with no tolerance. Never add a tolerance to a
  parity assertion to make it pass.
- `tests/requirements.txt` pins the versions the crate reproduces. Move a pin
  only together with the port it checks.

## Untrusted input

Every file is untrusted. Check a size, count or offset from a file before it
sizes an allocation or indexes a buffer. Decoders return errors; nothing a
file holds may panic or abort the process. Every `unsafe` block says which
invariant it relies on.

## Fixing bugs

- Find the root cause. Reproduce it, fix it where every caller goes through,
  then prove it with a test.
- Fix every case: grep for the similar call sites and state the count first.
- Show every new assertion failing: break the code it guards, watch the test
  go red, then restore the code.
- No fallbacks unless they are approved in the conversation.

## Before you finish

```
cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked
ruff check tests scripts benches && ruff format --check tests scripts benches
python -m pytest tests          # after maturin develop --release
```

The Python module needs the C libraries: `python native/build.py` once.

## CI and security review

Any change to `.github/`, `native/build.py`, a dependency, or the release path
gets an independent security review before it is pushed. The author does not
certify their own change. The release workflow must keep publishing only the
wheels its build jobs hashed; `tests/test_release_workflow.py` guards that.

## Pull requests and issues

Every PR title and description follows `.github/pull-requests.md`:

@.github/pull-requests.md

Every issue follows `.github/issues.md`:

@.github/issues.md

- **A PR's base is `main`.** Never another PR's branch.
- **Fix a CI failure on the PR's own branch.** Do not open a second PR for it.
- **Answer a review in three steps:** push the fix, reply on the thread with
  the commit and what changed, then resolve the thread. Never resolve a thread
  without a reply, or one you did not act on. If you disagree, reply and say
  why, and leave the thread open for a person.

### Say what to test, in the session, never in the PR

Only the session that wrote a change knows how to check it. Tell the person in
the session: where to test it, what to look at, the expected values, what
"wrong" looks like, and what you could not test yourself.

Never put a test plan in a PR body, a commit message or a PR comment. A PR is
public and permanent: no path under `$HOME`, no listing of anyone's files.

## Stand-in values

Pushes are scanned for secrets and private information. Use `192.0.2.x`,
`198.51.100.x` or `203.0.113.x` for an example address, `/home/me/` for a home
path, `me@example.com` for an email, and a value starting `test-` or
`example-` for a made-up token. The owner's own email in `pyproject.toml`'s
`authors` is there on purpose.

## Commit messages

Short and clear: what changes and why.
