#!/usr/bin/env python3
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Verify a published urun-pipecat release end to end, from a human's machine.

Run after the release workflow has finished for a ``v*`` tag:

    .venv/bin/python scripts/verify-release.py <version>

The script re-checks, against the public registries, the same contract the
release workflow enforces:

1. the PyPI JSON API serves the package at the given version,
2. the sdist and wheel attached to the ``v<version>`` GitHub release (the
   exact distributions the workflow built and published) appear on PyPI
   with identical sha256 digests,
3. a clean venv installs ``<package>==<version>`` from pypi.org (no local
   path, no cache), and
4. the installed package imports and reports exactly that version.

Output is machine-readable: one ``ok <check> <detail>`` or ``fail <check>
<detail>`` line per check, then a final ``RESULT {json}`` line. Exit codes:
``0`` verified, ``1`` a named check failed, ``2`` a registry or tooling was
unreachable or a check could not be verified — a network failure, a rejected
credential, or an anonymous answer from a private-repository endpoint never
prints a green line or a fabricated verdict.

No network access in the test suite: tests inject the fetch and command
seams; see tests/test_verify_release.py.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

PYPI_INDEX_URL = "https://pypi.org/simple"
PYPI_JSON_URL = "https://pypi.org/pypi/{package}/{version}/json"
GITHUB_RELEASE_URL = "https://api.github.com/repos/{repo}/releases/tags/{tag}"
USER_AGENT = "urun-verify-release/1"
HTTP_TIMEOUT = 30.0
INSTALL_TIMEOUT = 900.0

_SDIST_SUFFIX = ".tar.gz"
_WHEEL_SUFFIX = ".whl"


class VerificationError(Exception):
    """A named check failed. Exit code 1, or 2 when ``reason`` is
    ``"cannot_verify"``: the check had no answer, so no verdict exists —
    that must not read as the release being bad."""

    def __init__(self, name, detail, reason=None):
        super().__init__(f"{name}: {detail}")
        self.name = name
        self.detail = detail
        self.reason = reason


class RegistryUnreachable(Exception):
    """The registry (or GitHub) did not answer. Exit code 2."""

    def __init__(self, host, detail):
        super().__init__(f"{host}: {detail}")
        self.host = host
        self.detail = detail


class Check:
    def __init__(self, name, status, detail, reason=None):
        self.name = name
        self.status = status  # "ok" or "fail"
        self.detail = detail
        self.reason = reason  # None, "present", "missing", or "cannot_verify"

    def as_dict(self):
        payload = {"name": self.name, "status": self.status, "detail": self.detail}
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def as_line(self):
        return f"{self.status} {self.name} {self.detail}"


def github_token():
    """A credential for the GitHub API: ``GH_TOKEN`` or ``GITHUB_TOKEN``
    from the environment, else the token ``gh`` is signed in with. None
    means the call would be anonymous — and a private repository then
    answers 404 exactly like an absent release, so absence cannot be told
    from invisibility."""
    for variable in ("GH_TOKEN", "GITHUB_TOKEN"):
        token = os.environ.get(variable)
        if token:
            return token
    if shutil.which("gh"):
        result = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=HTTP_TIMEOUT,
            check=False,
        )
        if result.returncode == 0:
            token = (result.stdout or "").strip()
            if token:
                return token
    return None


def _authorization_header(url, token):
    """The Authorization header value for a url, or no header.

    The token goes only to GitHub hosts: the API and the release asset
    downloads. The browser download endpoint honors it for personal access
    tokens; GitHub App tokens are API-only, so with a credential the check
    downloads assets from the API's octet-stream endpoint instead (see
    _asset_download_url).
    """
    if token and url.startswith(("https://api.github.com/", "https://github.com/")):
        return f"Bearer {token}"
    return None


def _fetch_bytes(url):
    """GET a url; 404 answers (not a network fault), other HTTP failures and
    connection problems raise RegistryUnreachable."""
    headers = {"User-Agent": USER_AGENT}
    authorization = _authorization_header(url, github_token())
    if authorization:
        headers["Authorization"] = authorization
    if url.startswith("https://api.github.com/") and "/releases/assets/" in url:
        # Without this the API serves the asset's JSON metadata, not bytes.
        headers["Accept"] = "application/octet-stream"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                    timeout=HTTP_TIMEOUT) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise RegistryUnreachable(
            urllib.parse.urlsplit(url).netloc,
            f"answered HTTP {error.code} for {url}",
        ) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RegistryUnreachable(
            urllib.parse.urlsplit(url).netloc,
            f"could not reach {url}: {error}",
        ) from error


def _fetch_json(url):
    """GET a JSON document with the same 404/unreachable contract."""
    body = _fetch_bytes(url)
    if body is None:
        return None
    try:
        json.loads(body)
    except ValueError as error:
        raise RegistryUnreachable(
            urllib.parse.urlsplit(url).netloc,
            f"unparseable JSON from {url}: {error}",
        ) from error
    return body


def _fetch_release(url):
    """GET a GitHub release payload as a three-way outcome.

    Returns ``(outcome, body, detail)``: ``"present"`` (body is the JSON
    payload), ``"missing"`` (a 404 from a call that carried a credential),
    or ``"cannot_verify"`` (no credential, HTTP 401/403, or a network
    failure — the check has no answer, so it must not judge the release).
    Other HTTP failures raise RegistryUnreachable.
    """
    headers = {"User-Agent": USER_AGENT}
    token = github_token()
    authorization = _authorization_header(url, token)
    if authorization:
        headers["Authorization"] = authorization
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                    timeout=HTTP_TIMEOUT) as response:
            return "present", response.read(), ""
    except urllib.error.HTTPError as error:
        if error.code == 404 and token:
            return "missing", None, f"GitHub answered 404 for {url} with a credential attached"
        if error.code == 404:
            return "cannot_verify", None, (
                f"GitHub answered 404 for {url} without any credential; the "
                "repository is private or the release is absent, and an "
                "anonymous caller cannot tell which"
            )
        if error.code in (401, 403):
            who = "the credential was rejected" if token else "no credential was sent"
            return "cannot_verify", None, (
                f"GitHub answered HTTP {error.code} for {url}: {who}"
            )
        raise RegistryUnreachable(
            urllib.parse.urlsplit(url).netloc,
            f"answered HTTP {error.code} for {url}",
        ) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return "cannot_verify", None, f"could not reach {url}: {error}"


def check_pypi_version(fetch_json, package, version):
    """The PyPI JSON API must serve the package at this version, with files.

    Returns the ``urls`` list (one entry per published file). Raises
    VerificationError("pypi_version", ...) when the version is absent.
    """
    url = PYPI_JSON_URL.format(package=package, version=version)
    body = fetch_json(url)
    if body is None:
        raise VerificationError(
            "pypi_version",
            f"PyPI does not serve {package} {version} (the JSON API answered 404). "
            "The publish either never ran or never finished; re-dispatch the "
            "release workflow from the tag once the registry is reachable.",
        )
    try:
        document = json.loads(body)
    except ValueError as error:
        raise VerificationError(
            "pypi_version", f"PyPI served unparseable JSON for {version}: {error}"
        ) from error
    urls = document.get("urls") or []
    if not urls:
        raise VerificationError(
            "pypi_version",
            f"PyPI serves {package} {version} with no distribution files; the "
            "upload is incomplete.",
        )
    return urls


def pick_release_assets(release):
    """Select exactly one sdist and one wheel from a GitHub release payload.

    These assets are the distributions the release workflow built and
    attached — the baseline "what was built" that PyPI must match.
    """
    assets = release.get("assets") or []
    sdists = [a for a in assets if a.get("name", "").endswith(_SDIST_SUFFIX)]
    wheels = [a for a in assets if a.get("name", "").endswith(_WHEEL_SUFFIX)]
    if len(sdists) != 1 or len(wheels) != 1:
        raise VerificationError(
            "github_release",
            f"the GitHub release must carry exactly one .tar.gz and one .whl "
            f"(found {len(sdists)} and {len(wheels)}); the workflow did not "
            "finish attaching its build.",
        )
    return sdists[0], wheels[0]


def check_artifacts_match(pypi_urls, built_files):
    """Every built artifact must appear on PyPI with an identical sha256.

    ``built_files`` is a list of (asset, bytes): the asset's download was
    fetched and hashed, so the comparison is byte-for-byte against what the
    release workflow built, regardless of any API digest fields.
    """
    served = {entry["filename"]: entry for entry in pypi_urls}
    for asset, blob in built_files:
        name = asset["name"]
        want = hashlib.sha256(blob).hexdigest()
        entry = served.get(name)
        if entry is None:
            raise VerificationError(
                "artifacts_match",
                f"{name} is on the GitHub release but not listed on PyPI for "
                "this version; the publish is incomplete.",
            )
        got = (entry.get("digests") or {}).get("sha256") or ""
        if got != want:
            raise VerificationError(
                "artifacts_match",
                f"{name}: PyPI serves sha256 {got or '<none>'}, the build is "
                f"{want}; the published bytes differ from the tested "
                "artifacts. Remove the PyPI files (or re-cut the release); "
                "do not re-upload a rebuild.",
            )


def _asset_download_url(asset, token):
    """Where to download a release asset from.

    With a credential, the API's octet-stream endpoint serves the asset
    even when the repository is private and for GitHub App tokens; the
    browser download url answers only where the repository is public.
    Anonymous callers have only the browser url.
    """
    api_url = asset.get("url") or ""
    if token and api_url.startswith("https://api.github.com/"):
        return api_url
    return asset["browser_download_url"]


def pyproject_defaults(pyproject_path):
    """Package name and owner/repo from pyproject.toml, for running the
    script from a checkout without repeating the names on the command line."""
    import tomllib

    with open(pyproject_path, "rb") as handle:
        document = tomllib.load(handle)
    package = document["project"]["name"]
    repository = document["project"]["urls"]["Repository"]
    parts = urllib.parse.urlsplit(repository)
    if parts.netloc != "github.com":
        raise SystemExit(
            f"pyproject.toml Repository {repository!r} is not a GitHub URL; "
            "pass --repo explicitly."
        )
    repo = parts.path.strip("/").removesuffix(".git")
    return package, repo


def check_install(run_command, package, version, install_timeout):
    """Install ``<package>==<version>`` into a fresh venv, from pypi.org only.

    Prefers uv (the repo's own tooling) and falls back to venv+pip. Returns
    (tool name, path to the venv's python). Raises VerificationError(
    "clean_install", ...) on any failure.
    """
    venv_dir = tempfile.mkdtemp(prefix="verify-release-")
    specifier = f"{package}=={version}"
    if shutil.which("uv"):
        tool = "uv"
        python_path = os.path.join(venv_dir, "bin", "python")
        run_command(
            ["uv", "venv", "--python", sys.executable, venv_dir],
            timeout=install_timeout,
        )
        run_command(
            [
                "uv", "pip", "install", "--python", python_path,
                "--no-cache", "--index-url", PYPI_INDEX_URL, specifier,
            ],
            timeout=install_timeout,
        )
    else:
        tool = "venv+pip"
        python_path = os.path.join(venv_dir, "bin", "python")
        run_command(
            [sys.executable, "-m", "venv", venv_dir],
            timeout=install_timeout,
        )
        run_command(
            [
                python_path, "-m", "pip", "install", "--no-cache-dir",
                "--disable-pip-version-check", "--index-url", PYPI_INDEX_URL,
                specifier,
            ],
            timeout=install_timeout,
        )
    return tool, venv_dir, python_path


def check_import_version(run_command, module, version, python_path):
    """The installed package must import and report exactly ``version``."""
    code = f"import {module}; print({module}.__version__)"
    result = run_command([python_path, "-c", code], timeout=60.0)
    reported = (result.stdout or "").strip()
    if result.returncode != 0:
        raise VerificationError(
            "import_version",
            f"importing {module} in the clean venv failed: "
            f"{(result.stderr or '').strip() or 'non-zero exit'}",
        )
    if reported != version:
        raise VerificationError(
            "import_version",
            f"imported {module} reports {reported or '<nothing>'}, expected "
            f"{version}; the installed package is not this release.",
        )
    return reported


def _run_command(argv, timeout):
    """Default command seam. Raises VerificationError("clean_install", ...)
    naming the failing step.

    Child processes run with an ambient-Python scrubbed environment: a stray
    PYTHONPATH (an editor tooling checkout, say) must not shadow the clean
    venv's own site-packages during the import check.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise VerificationError(
            "clean_install", f"timed out after {timeout:.0f}s: {' '.join(argv)}"
        ) from error
    except FileNotFoundError as error:
        raise VerificationError(
            "clean_install", f"tooling missing ({error.filename}): {' '.join(argv)}"
        ) from error


def run_verification(
    package,
    version,
    repo,
    *,
    tag_prefix="v",
    fetch_json=_fetch_json,
    fetch_bytes=_fetch_bytes,
    fetch_release=_fetch_release,
    token_lookup=github_token,
    run_command=_run_command,
    install_timeout=INSTALL_TIMEOUT,
    keep_venv=False,
):
    """Run every check, printing one line each; raises on the first failure."""
    checks = []
    scratch = {"venv_dir": None}

    def record(check):
        checks.append(check)
        print(check.as_line(), flush=True)

    module = package.replace("-", "_")
    try:
        urls = check_pypi_version(fetch_json, package, version)
        record(Check(
            "pypi_version",
            "ok",
            f"PyPI serves {package} {version} with {len(urls)} files",
        ))

        tag = f"{tag_prefix}{version}"
        outcome, release_body, detail = fetch_release(
            GITHUB_RELEASE_URL.format(repo=repo, tag=tag)
        )
        if outcome == "cannot_verify":
            raise VerificationError(
                "github_release",
                f"cannot verify the GitHub release for tag {tag} in {repo}: "
                f"{detail}. No answer was had, so no verdict — the release is "
                "neither confirmed present nor declared absent.",
                reason="cannot_verify",
            )
        if outcome == "missing":
            raise VerificationError(
                "github_release",
                f"no GitHub release for tag {tag} in {repo} ({detail}); the "
                f"release workflow did not finish (or the tag did not match "
                f"{package}).",
                reason="missing",
            )
        sdist, wheel = pick_release_assets(json.loads(release_body))
        record(Check(
            "github_release",
            "ok",
            f"release present; sdist={sdist['name']} wheel={wheel['name']}",
            reason="present",
        ))

        built_files = []
        for asset in (sdist, wheel):
            blob = fetch_bytes(_asset_download_url(asset, token_lookup()))
            if blob is None:
                raise VerificationError(
                    "github_release",
                    f"GitHub asset {asset['name']} could not be downloaded "
                    "(404); cannot hash the build it stands for.",
                )
            built_files.append((asset, blob))
        check_artifacts_match(urls, built_files)
        record(Check(
            "artifacts_match",
            "ok",
            "sdist and wheel sha256 digests match the GitHub release build",
        ))

        tool, venv_dir, python_path = check_install(
            run_command, package, version, install_timeout
        )
        scratch["venv_dir"] = venv_dir
        record(Check(
            "clean_install",
            "ok",
            f"installed {package}=={version} from pypi.org into a clean venv "
            f"({tool}, {venv_dir})",
        ))

        reported = check_import_version(run_command, module, version, python_path)
        record(Check(
            "import_version",
            "ok",
            f"{module} reports {reported}",
        ))
        print(result_line(package, version, repo, checks), flush=True)
        return checks
    except VerificationError as error:
        record(Check(error.name, "fail", error.detail, reason=error.reason))
        print(result_line(package, version, repo, checks), flush=True)
        raise
    except RegistryUnreachable as error:
        record(Check(
            "registry_unreachable",
            "fail",
            f"{error.host}: {error.detail}; cannot verify {package} {version} "
            "while the registry is unreachable",
        ))
        print(result_line(package, version, repo, checks), flush=True)
        raise
    finally:
        # Remove the scratch venv; a failed cleanup is never fatal.
        if not keep_venv and scratch["venv_dir"]:
            shutil.rmtree(scratch["venv_dir"], ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify that PyPI serves a released version whose bytes "
        "match the tested build and that a clean install works.",
    )
    parser.add_argument("version", help="the released version, e.g. 0.2.0")
    parser.add_argument("--package", help="PyPI project name (default: read "
                        "pyproject.toml in the current directory)")
    parser.add_argument("--repo", help="GitHub owner/name the release lives in "
                        "(default: pyproject.toml Repository URL)")
    parser.add_argument("--tag-prefix", default="v",
                        help="prefix before the version in the release tag "
                        "(default: v, i.e. tag v0.2.0 for version 0.2.0)")
    parser.add_argument("--install-timeout", type=float, default=INSTALL_TIMEOUT,
                        help="seconds allowed for the clean install "
                        f"(default {INSTALL_TIMEOUT:.0f})")
    parser.add_argument("--keep-venv", action="store_true",
                        help="keep the scratch venv for debugging")
    args = parser.parse_args(argv)

    package, repo = args.package, args.repo
    if package is None or repo is None:
        default_package, default_repo = pyproject_defaults("pyproject.toml")
        package = package or default_package
        repo = repo or default_repo

    try:
        run_verification(
            package,
            args.version,
            repo,
            tag_prefix=args.tag_prefix,
            install_timeout=args.install_timeout,
            keep_venv=args.keep_venv,
        )
    except RegistryUnreachable:
        return 2
    except VerificationError as error:
        # A check that had no answer (network failure, rejected credential,
        # an anonymous 404 from a private repository) is exit code 2: no
        # verdict was reached, which is not the same as a failed release.
        return 2 if error.reason == "cannot_verify" else 1
    return 0


def result_line(package, version, repo, checks):
    """The machine-readable summary line: ``RESULT {json}``."""
    payload = {
        "package": package,
        "version": version,
        "repo": repo,
        "ok": all(check.status == "ok" for check in checks),
        "checks": [check.as_dict() for check in checks],
    }
    return f"RESULT {json.dumps(payload)}"


if __name__ == "__main__":
    sys.exit(main())
