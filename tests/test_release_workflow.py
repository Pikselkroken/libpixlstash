"""The release workflow publishes only the wheels its build jobs hashed.

Moved from PixlStash's tests/test_ci_shards.py with the workflow. GPL-3.0,
as every file under tests/ is (see tests/LICENSE).
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / ".github" / "workflows" / "release.yml"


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
