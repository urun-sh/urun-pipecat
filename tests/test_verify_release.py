# SPDX-License-Identifier: BSD 2-Clause License
#
# Tests for scripts/verify-release.py. The script is standalone (not part of
# the installed package), so it is loaded from its file path. Every network
# and subprocess seam is injected: these tests never touch pypi.org, the
# GitHub API, or a real venv.

import hashlib
import importlib.util
import json
import pathlib
import shutil
import tempfile
import urllib.error

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "verify-release.py"
)

SDIST_NAME = "urun_pipecat-0.1.0.tar.gz"
WHEEL_NAME = "urun_pipecat-0.1.0-py3-none-any.whl"
SDIST_BLOB = b"this is the sdist the release workflow built"
WHEEL_BLOB = b"this is the wheel the release workflow built"
SDIST_SHA = hashlib.sha256(SDIST_BLOB).hexdigest()
WHEEL_SHA = hashlib.sha256(WHEEL_BLOB).hexdigest()


def _load():
    spec = importlib.util.spec_from_file_location("verify_release", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fetcher(responses):
    """A fetch_json seam following the script's contract: bytes on 200,
    ``None`` on 404."""

    def fetch(url):
        if url in responses:
            return json.dumps(responses[url]).encode()
        return None

    return fetch


def _fetcher_bytes(responses):
    """A fetch_bytes seam answering urls from a dict of url -> bytes."""

    def fetch(url):
        if url in responses:
            return responses[url]
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    return fetch


def _fake_pypi(sdist=SDIST_NAME, wheel=WHEEL_NAME,
               sdist_sha=SDIST_SHA, wheel_sha=WHEEL_SHA):
    return {
        "info": {"name": "urun-pipecat", "version": "0.1.0"},
        "urls": [
            {
                "filename": sdist,
                "digests": {"sha256": sdist_sha},
                "url": "https://files.pythonhosted.org/" + sdist,
            },
            {
                "filename": wheel,
                "digests": {"sha256": wheel_sha},
                "url": "https://files.pythonhosted.org/" + wheel,
            },
        ],
    }


def _fake_github(sdist=SDIST_NAME, wheel=WHEEL_NAME):
    return {
        "tag_name": "v0.1.0",
        "assets": [
            {
                "name": sdist,
                "digest": "sha256:" + SDIST_SHA,
                "browser_download_url": "https://github.com/" + sdist,
            },
            {
                "name": wheel,
                "digest": "sha256:" + WHEEL_SHA,
                "browser_download_url": "https://github.com/" + wheel,
            },
        ],
    }


class _Completed:
    def __init__(self, returncode, stdout, stderr):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _happy_runner():
    """A runner for the venv/install/import steps of a passing verification."""

    def run(argv, timeout=None):
        argv_text = " ".join(str(a) for a in argv)
        if "venv" in argv_text:
            return _Completed(0, "", "")
        if "install" in argv_text and argv_text.endswith("urun-pipecat==0.1.0"):
            return _Completed(0, "Installed urun-pipecat-0.1.0", "")
        if "import urun_pipecat; print(urun_pipecat.__version__)" in argv_text:
            return _Completed(0, "0.1.0\n", "")
        raise AssertionError(f"unexpected command: {argv_text}")

    calls = []

    def runner(argv, timeout=None):
        calls.append(argv)
        return run(argv, timeout)

    runner.calls = calls
    return runner


def _full_seams():
    """Fetchers for a passing offline verification of urun-pipecat 0.1.0."""
    fetch_json = _fetcher({
        "https://pypi.org/pypi/urun-pipecat/0.1.0/json": _fake_pypi(),
    })
    fetch_bytes = _fetcher_bytes({
        "https://github.com/" + SDIST_NAME: SDIST_BLOB,
        "https://github.com/" + WHEEL_NAME: WHEEL_BLOB,
    })
    return fetch_json, fetch_bytes


def _release_fetcher(body=None, outcome="present", detail=""):
    """A fetch_release seam: (outcome, body, detail) for one release url."""
    if body is None:
        body = _fake_github()

    def fetch(url):
        return outcome, json.dumps(body).encode(), detail

    return fetch


def _scrub_credentials(monkeypatch):
    """Leave the script no credential to find: no token in the environment
    and no gh on the machine."""
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)


# --- registry answers -------------------------------------------------------


def test_missing_pypi_version_fails():
    """A version PyPI does not serve is a failed check, not a green line."""
    verify = _load()
    fetch = _fetcher({})  # every url 404s (the fetch seam answers None)
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.check_pypi_version(fetch, "urun-pipecat", "0.1.0")
    assert excinfo.value.name == "pypi_version"


def test_registry_unreachable_is_reported_separately(monkeypatch):
    """A network failure must not read as 'release bad' or 'release good':
    the fetch maps connection failures to RegistryUnreachable (exit code 2),
    never to a named failed check or to success."""
    verify = _load()

    def urlopen(request, timeout=None):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(verify.urllib.request, "urlopen", urlopen)
    with pytest.raises(verify.RegistryUnreachable):
        verify._fetch_json("https://pypi.org/pypi/urun-pipecat/0.1.0/json")


def test_pypi_json_without_files_fails():
    """A JSON 200 with no distribution urls is still not a published release."""
    verify = _load()
    fetch = _fetcher({"https://pypi.org/pypi/urun-pipecat/0.1.0/json": {"urls": []}})
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.check_pypi_version(fetch, "urun-pipecat", "0.1.0")
    assert excinfo.value.name == "pypi_version"


# --- built-artifact comparison ---------------------------------------------


def test_github_release_assets_pick_one_sdist_and_one_wheel():
    """Exactly one sdist and one wheel are selected from the release assets."""
    verify = _load()
    release = _fake_github()
    release["assets"].append(
        {"name": "multiple.intoto.jsonl", "browser_download_url": "x"}
    )
    sdist, wheel = verify.pick_release_assets(release)
    assert sdist["name"] == SDIST_NAME
    assert wheel["name"] == WHEEL_NAME


def test_github_release_without_a_wheel_fails():
    verify = _load()
    release = {"tag_name": "v0.1.0", "assets": []}
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.pick_release_assets(release)
    assert excinfo.value.name == "github_release"


def test_matching_bytes_pass():
    verify = _load()
    verify.check_artifacts_match(
        _fake_pypi()["urls"],
        [(dict(name=SDIST_NAME), SDIST_BLOB), (dict(name=WHEEL_NAME), WHEEL_BLOB)],
    )  # no raise


def test_sha256_mismatch_names_the_file():
    """PyPI serving different bytes than the build is the headline failure."""
    verify = _load()
    rebuilt = WHEEL_BLOB + b" (rebuilt)"
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.check_artifacts_match(
            _fake_pypi()["urls"],
            [(dict(name=SDIST_NAME), SDIST_BLOB), (dict(name=WHEEL_NAME), rebuilt)],
        )
    assert excinfo.value.name == "artifacts_match"
    assert WHEEL_NAME in excinfo.value.detail


def test_wheel_absent_from_pypi_fails():
    verify = _load()
    urls = _fake_pypi()["urls"]
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.check_artifacts_match(
            urls[:1],  # the sdist only; PyPI never listed the wheel
            [(dict(name=SDIST_NAME), SDIST_BLOB), (dict(name=WHEEL_NAME), WHEEL_BLOB)],
        )
    assert excinfo.value.name == "artifacts_match"
    assert "not listed" in excinfo.value.detail


# --- pyproject defaults -----------------------------------------------------


def test_package_and_repo_come_from_pyproject():
    verify = _load()
    text = (
        '[project]\nname = "urun-pipecat"\n\n'
        '[project.urls]\nRepository = "https://github.com/urun-sh/urun-pipecat"\n'
    )
    tmp = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    tmp.write(text)
    tmp.close()
    package, repo = verify.pyproject_defaults(pathlib.Path(tmp.name))
    assert package == "urun-pipecat"
    assert repo == "urun-sh/urun-pipecat"


# --- end-to-end orchestration (offline, seams injected) ---------------------


def test_full_verification_passes_and_prints_machine_readable_lines(capsys):
    verify = _load()
    fetch_json, fetch_bytes = _full_seams()
    checks = verify.run_verification(
        "urun-pipecat",
        "0.1.0",
        "urun-sh/urun-pipecat",
        fetch_json=fetch_json,
        fetch_bytes=fetch_bytes,
        run_command=_happy_runner(),
        fetch_release=_release_fetcher(),
        token_lookup=lambda: None,
    )
    assert [check.name for check in checks] == [
        "pypi_version",
        "github_release",
        "artifacts_match",
        "clean_install",
        "import_version",
    ]
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith(("ok ", "fail "))]
    assert lines, "verification printed no per-check lines"
    assert all(line.startswith("ok ") for line in lines)
    assert any(line.split()[1] == "artifacts_match" for line in lines)
    result_line = [line for line in out.splitlines() if line.startswith("RESULT ")][-1]
    payload = json.loads(result_line[len("RESULT "):])
    assert payload["ok"] is True
    assert payload["version"] == "0.1.0"
    assert all(check["status"] == "ok" for check in payload["checks"])


def test_full_verification_installs_from_pypi_without_local_paths():
    """The clean-venv install pins the exact PyPI specifier, no local files."""
    verify = _load()
    fetch_json, fetch_bytes = _full_seams()
    runner = _happy_runner()
    verify.run_verification(
        "urun-pipecat",
        "0.1.0",
        "urun-sh/urun-pipecat",
        fetch_json=fetch_json,
        fetch_bytes=fetch_bytes,
        run_command=runner,
        fetch_release=_release_fetcher(),
        token_lookup=lambda: None,
    )
    installs = [argv for argv in runner.calls if "install" in [str(a) for a in argv]]
    assert installs, "no install command ran"
    for argv in installs:
        text = [str(a) for a in argv]
        assert "https://pypi.org/simple" in text
        assert "urun-pipecat==0.1.0" in text
        assert not any(arg.endswith(".whl") or arg.endswith(".tar.gz") for arg in text)


def test_import_reporting_a_wrong_version_fails():
    verify = _load()

    def run(argv, timeout=None):
        argv_text = " ".join(str(a) for a in argv)
        if "import urun_pipecat; print(urun_pipecat.__version__)" in argv_text:
            return _Completed(0, "0.0.9\n", "")  # installed package lies
        if "venv" in argv_text or "install" in argv_text:
            return _Completed(0, "", "")
        raise AssertionError(f"unexpected command: {argv_text}")

    with pytest.raises(verify.VerificationError) as excinfo:
        verify.check_import_version(run, "urun_pipecat", "0.1.0", "/venv/bin/python")
    assert excinfo.value.name == "import_version"
    assert "0.0.9" in excinfo.value.detail


# --- the GitHub release verdict must never be faked --------------------------


def test_authenticated_404_means_release_missing(monkeypatch):
    """A 404 on a call that carried a credential is a real absence: GitHub
    answers 404 for a tag with no release, not for one it cannot show."""
    verify = _load()
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")

    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(verify.urllib.request, "urlopen", urlopen)
    fetch_json, fetch_bytes = _full_seams()
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.run_verification(
            "urun-pipecat",
            "0.1.0",
            "urun-sh/urun-pipecat",
            fetch_json=fetch_json,
            fetch_bytes=fetch_bytes,
            run_command=_happy_runner(),
            fetch_release=verify._fetch_release,
        )
    assert excinfo.value.name == "github_release"
    assert excinfo.value.reason == "missing"


def test_anonymous_404_is_cannot_verify_never_missing(monkeypatch, capsys):
    """A private repository answers 404 to anonymous callers, so an
    anonymous 404 cannot distinguish 'no release' from 'cannot see'. The
    check must refuse the missing-release verdict and fail as unverifiable."""
    verify = _load()
    _scrub_credentials(monkeypatch)

    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(verify.urllib.request, "urlopen", urlopen)
    fetch_json, fetch_bytes = _full_seams()
    with pytest.raises(verify.VerificationError) as excinfo:
        verify.run_verification(
            "urun-pipecat",
            "0.1.0",
            "urun-sh/urun-pipecat",
            fetch_json=fetch_json,
            fetch_bytes=fetch_bytes,
            run_command=_happy_runner(),
            fetch_release=verify._fetch_release,
        )
    assert excinfo.value.name == "github_release"
    assert excinfo.value.reason == "cannot_verify"
    assert "missing" not in excinfo.value.detail.lower()
    out = capsys.readouterr().out
    result = [line for line in out.splitlines() if line.startswith("RESULT ")][-1]
    payload = json.loads(result[len("RESULT "):])
    assert payload["ok"] is False
    check = next(c for c in payload["checks"] if c["name"] == "github_release")
    assert check["reason"] == "cannot_verify"


def test_http_401_and_403_cannot_verify(monkeypatch):
    """A rejected credential means no answer was had, not an absent release."""
    verify = _load()
    monkeypatch.setenv("GITHUB_TOKEN", "rejected-token")
    url = "https://api.github.com/repos/urun-sh/urun-pipecat/releases/tags/v0.1.0"
    for code in (401, 403):

        def urlopen(request, timeout=None, code=code):
            raise urllib.error.HTTPError(request.full_url, code, "denied", {}, None)

        monkeypatch.setattr(verify.urllib.request, "urlopen", urlopen)
        outcome, body, detail = verify._fetch_release(url)
        assert outcome == "cannot_verify"


def test_present_release_with_both_assets_is_ok():
    """A release the fetch returns present passes as before, with the two
    assets named in the check detail."""
    verify = _load()
    fetch_json, fetch_bytes = _full_seams()
    checks = verify.run_verification(
        "urun-pipecat",
        "0.1.0",
        "urun-sh/urun-pipecat",
        fetch_json=fetch_json,
        fetch_bytes=fetch_bytes,
        run_command=_happy_runner(),
        fetch_release=_release_fetcher(),
        token_lookup=lambda: None,
    )
    github = next(check for check in checks if check.name == "github_release")
    assert github.status == "ok"
    assert github.reason == "present"
    assert SDIST_NAME in github.detail
    assert WHEEL_NAME in github.detail
