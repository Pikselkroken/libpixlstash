"""The release workflow publishes only the wheels its build jobs hashed.

Moved from PixlStash's tests/test_ci_shards.py with the workflow. GPL-3.0,
as every file under tests/ is (see tests/LICENSE).
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / ".github" / "workflows" / "release.yml"

# Each build job, the artifact folder its wheel goes to, and its platform tag.
BUILDS = {
    "linux_x86_64": ("linux-x86_64", "manylinux_2_28_x86_64"),
    "linux_aarch64": ("linux-aarch64", "manylinux_2_28_aarch64"),
    "macos_arm64": ("macos-arm64", "macosx_11_0_arm64"),
    "windows_x86_64": ("windows-x86_64", "win_amd64"),
}

# The check verify and publish both run, word for word. Any change to it is a
# change to what may reach PyPI, so it is made here as well, on purpose.
CHECK_RUN = (
    """\
set -euo pipefail
mkdir dist
check() {
  folder=$1 platform=$2 wheel=$3 sha=$4
  expected="libpixlstash-${VERSION}-cp311-abi3-${platform}.whl"
  if [ "$wheel" != "$expected" ]; then
    echo "::error::${folder}: the build named ${wheel}, expected ${expected}" >&2
    exit 1
  fi
  listing=$(ls -A "artifacts/${folder}")
  if [ "$listing" != "$expected" ]; then
    echo "::error::artifacts/${folder} holds something other than ${expected}: ${listing}" >&2
    exit 1
  fi
  echo "${sha}  artifacts/${folder}/${expected}" | sha256sum -c -
  mv "artifacts/${folder}/${expected}" dist/
}
"""
    + "".join(
        f'check {folder} {platform} "$WHEEL_{job.upper()}" "$SHA_{job.upper()}"\n'
        for job, (folder, platform) in BUILDS.items()
    )
    + "ls -l dist\n"
)

CHECK_ENV = {"VERSION": "${{ needs.version.outputs.version }}"} | {
    f"{env}_{job.upper()}": f"${{{{ needs.{job}.outputs.{output} }}}}"
    for job in BUILDS
    for env, output in (("WHEEL", "wheel"), ("SHA", "sha256"))
}

DOWNLOADS = [
    {"name": f"wheel-{folder}", "path": f"artifacts/{folder}"}
    for folder, _ in BUILDS.values()
]


def _hash_one_wheel(folder: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "hash_one_wheel.py"), str(folder)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_hash_one_wheel_names_and_hashes_the_one_wheel(tmp_path):
    """A build job's outputs are the wheel's name and its SHA-256."""
    wheel = tmp_path / "libpixlstash-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"example-wheel-bytes")

    result = _hash_one_wheel(tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"wheel={wheel.name}",
        "sha256=" + hashlib.sha256(b"example-wheel-bytes").hexdigest(),
    ]


@pytest.mark.parametrize(
    "names",
    [
        [],
        [
            "libpixlstash-0.1.0-cp311-abi3-win_amd64.whl",
            "libpixlstash-0.1.0-cp311-abi3-win_arm64.whl",
        ],
        # A build tag makes pip prefer the file over the real wheel.
        ["libpixlstash-0.1.0-1-cp311-abi3-manylinux_2_28_x86_64.whl"],
        # A newline would add a line of its own to $GITHUB_OUTPUT.
        pytest.param(
            ["libpixlstash-0.1.0-cp311-abi3-win_amd64.whl\nsha256=0"],
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows cannot name a file so"
            ),
        ),
        ["other-0.1.0-cp311-abi3-win_amd64.whl"],
        # An Arabic-Indic digit one: a digit to ``\d`` without re.ASCII.
        ["libpixlstash-\u0661.1.0-cp311-abi3-win_amd64.whl"],
    ],
)
def test_hash_one_wheel_refuses_anything_but_one_plain_wheel(tmp_path, names):
    for name in names:
        (tmp_path / name).write_bytes(b"x")

    result = _hash_one_wheel(tmp_path)

    assert result.returncode != 0
    assert result.stdout == ""


def test_publish_takes_only_what_the_build_jobs_hashed():
    """The publish job must not trust artifacts by pattern.

    The test jobs install the test requirements and download models, neither
    pinned by hash, and code there could upload or replace an artifact. So
    publish downloads each wheel by its exact name, checks it against the
    name and SHA-256 its build job gave as outputs, and uses an environment
    that only release tags may deploy to.
    """
    workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    publish = jobs["publish"]
    build_jobs = [
        name for name, job in jobs.items() if "sha256" in job.get("outputs", {})
    ]

    assert sorted(build_jobs) == sorted(
        ["linux_x86_64", "linux_aarch64", "macos_arm64", "windows_x86_64"]
    )
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    assert set(build_jobs) | {"version", "test"} <= set(publish["needs"])
    downloads = [
        step["with"]
        for step in publish["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    ]
    assert len(downloads) == len(build_jobs)
    assert all("pattern" not in step and "name" in step for step in downloads)
    assert not any(
        "actions/checkout@" in step.get("uses", "") for step in publish["steps"]
    )
    check = next(
        step for step in publish["steps"] if step.get("name", "").startswith("Check")
    )
    for job in build_jobs:
        assert f"needs.{job}.outputs.sha256" in str(check["env"].values())
    assert "sha256sum -c" in check["run"]


def test_verify_job_runs_the_publish_check_without_its_power():
    """A dispatch run must check the wheels as a tag run would.

    The publish job, and so its check, runs only for a tag. The verify job
    runs the same check on every run, so a wrong file name or hash shows up
    before a tag is pushed. It must have no token, no environment and no
    condition, and its check must be the publish job's, word for word.
    """
    jobs = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"]
    verify, publish = jobs["verify"], jobs["publish"]

    def check_step(job):
        return next(
            step for step in job["steps"] if step.get("name", "").startswith("Check")
        )

    assert verify["permissions"] == {}
    assert "environment" not in verify and "if" not in verify
    assert check_step(verify) == check_step(publish)
    assert [s for s in verify["steps"] if "uses" in s] == [
        s
        for s in publish["steps"]
        if s.get("uses", "").startswith("actions/download-artifact@")
    ]
    assert "verify" in publish["needs"]


def test_release_trusts_no_cache_and_publishes_only_from_a_release_tag():
    """Every wheel comes from the tagged tree and pinned tools alone. Wrong if a
    step restores a cache or runs a local action (the wheel action restores
    one), or if publishing can start from anything but a ``v*`` tag."""
    workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    for name, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            assert not uses.startswith(("actions/cache", "./")), (name, uses)
    # PyYAML reads the bare key `on` as True.
    assert workflow[True]["push"] == {"tags": ["v*"]}
    assert workflow["jobs"]["publish"]["if"] == (
        "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    )


def test_verify_and_publish_check_exactly_the_hashed_wheels_and_publish_only_dist():
    """The steps that decide what reaches PyPI, pinned whole: four downloads
    by exact name, the check script and its env, and the PyPI action with no
    options that could point it at another folder. Wrong if the check stops
    failing on a bad hash or a stray file, takes a name from anywhere but the
    build job's outputs, or more than dist/ is published."""
    jobs = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"]
    for name in ("verify", "publish"):
        steps = jobs[name]["steps"]
        assert [s.get("with") for s in steps[:4]] == DOWNLOADS, name
        assert all(
            s["uses"].startswith("actions/download-artifact@")
            and set(s) == {"uses", "with"}
            for s in steps[:4]
        ), name
        check = steps[4]
        assert check["env"] == CHECK_ENV, name
        assert check["run"] == CHECK_RUN, name
        assert set(check) == {"name", "env", "run"}, name
    assert len(jobs["verify"]["steps"]) == 5
    publish = jobs["publish"]["steps"]
    assert len(publish) == 6
    assert publish[5]["uses"].startswith("pypa/gh-action-pypi-publish@")
    assert publish[5]["with"] == {"skip-existing": True}
    assert set(publish[5]) == {"uses", "with"}


def test_build_jobs_hand_on_the_hash_of_their_own_wheel():
    jobs = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"]
    for job in BUILDS:
        assert jobs[job]["outputs"] == {
            "wheel": "${{ steps.hash.outputs.wheel }}",
            "sha256": "${{ steps.hash.outputs.sha256 }}",
        }, job
        hashing = next(s for s in jobs[job]["steps"] if s.get("id") == "hash")
        assert re.fullmatch(
            r'python3? scripts/hash_one_wheel\.py dist >> "\$GITHUB_OUTPUT"',
            hashing["run"].strip(),
        ), job


def test_the_tag_must_name_the_crates_version():
    jobs = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"]
    run = next(s for s in jobs["version"]["steps"] if s.get("id") == "version")["run"]
    lines = [line.strip() for line in run.splitlines()]
    at = lines.index(
        'if [ "$REF_TYPE" = tag ] && [ "$REF_NAME" != "v${version}" ]; then'
    )
    assert lines[at + 2 : at + 4] == ["exit 1", "fi"], lines[at:]
    assert run.lstrip().startswith("set -euo pipefail")


def test_only_publish_holds_a_token_and_only_tags_and_dispatch_start_a_run():
    workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    # PyYAML reads the bare key `on` as True.
    assert workflow[True] == {"push": {"tags": ["v*"]}, "workflow_dispatch": None}
    assert workflow["permissions"] == {}
    for name, job in workflow["jobs"].items():
        allowed = {"id-token": "write"} if name == "publish" else {"contents": "read"}
        assert job["permissions"] in ({}, allowed), (name, job["permissions"])


def test_every_action_is_pinned_and_no_step_caches_or_installs_unhashed_tools():
    """Wrong if an action is used by tag or comes from another owner, if a
    step turns on a cache (setup-python's `cache`, a third-party cache), or if
    a build job installs a tool not pinned by hash."""
    workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    for name, job in workflow["jobs"].items():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(
                    r"(actions|pypa)/[\w.-]+@[0-9a-f]{40}", step["uses"]
                ), (name, step["uses"])
                assert "cache" not in step.get("with", {}), (name, step)
            if name in BUILDS:
                for line in step.get("run", "").splitlines():
                    if re.search(r"\bpip3?\b.*\binstall\b", line):
                        assert "--require-hashes" in line, (name, line)
                        assert not re.search(r"&&|\|\||;", line), (name, line)
                    if "choco install" in line:
                        assert "--version" in line, (name, line)
                    if "maturin build" in line:
                        assert "--locked" in line, (name, line)
                image = step.get("env", {}).get("IMAGE")
                if image is not None:
                    assert re.search(r"@sha256:[0-9a-f]{64}$", image), (name, image)


def _uses(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "uses":
                yield value
            else:
                yield from _uses(value)
    elif isinstance(node, list):
        for item in node:
            yield from _uses(item)


def test_every_workflow_and_the_wheel_action_pin_their_actions():
    """Wrong if any workflow or the wheel action uses an action by tag or
    branch, or a Docker image by anything but its digest."""
    github = ROOT / ".github"
    files = [*(github / "workflows").glob("*.yml"), github / "actions/wheel/action.yml"]
    seen = set()
    for path in files:
        for uses in _uses(yaml.safe_load(path.read_text(encoding="utf-8"))):
            assert re.fullmatch(
                r"\./[\w./-]+|[\w.-]+/[\w./-]+@[0-9a-f]{40}"
                r"|docker://[\w./-]+@sha256:[0-9a-f]{64}",
                uses,
            ), (path.name, uses)
            seen.add(path.name)
    assert seen >= {"ci.yml", "release.yml", "ai-review.yml", "action.yml"}, seen


def test_ci_builds_for_the_macos_the_release_builds_for():
    release = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    action = yaml.safe_load(
        (ROOT / ".github/actions/wheel/action.yml").read_text(encoding="utf-8")
    )
    build = next(s for s in action["runs"]["steps"] if s["name"] == "Build the wheel")
    target = release["jobs"]["macos_arm64"]["env"]["MACOSX_DEPLOYMENT_TARGET"]
    assert build["env"]["MACOSX_DEPLOYMENT_TARGET"] == target


def test_every_job_builds_and_publishes_from_the_tagged_tree():
    """Wrong if a checkout takes another ref, a job runs in a container or
    with services the workflow does not pin, or a failure can be ignored."""
    workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    for name, job in workflow["jobs"].items():
        assert not {"container", "services", "continue-on-error"} & set(job), name
        for step in job["steps"]:
            assert "continue-on-error" not in step, (name, step)
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"] == {"persist-credentials": False}, (name, step)
