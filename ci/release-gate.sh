#!/usr/bin/env bash
# Release gate for a v* tag (frozen tag.yml lane), ported from the retired
# release.yaml jobs version + python-gate: the tag must match pyproject.toml and
# be canonical PEP 440; the built wheel must install and import in a clean
# consumer. Leaves dist/ for the frozen publish job (PyPI, trusted publishing).
set -euo pipefail
GITHUB_OUTPUT="$(mktemp)"
# --- version (was job `version`)
case "$GITHUB_REF" in
  refs/tags/v*) version="${GITHUB_REF#refs/tags/v}" ;;
  *)
    echo "::error::release runs only from a v* tag ref (got ${GITHUB_REF}). For a re-run, dispatch this workflow from the tag."
    exit 1
    ;;
esac
py="$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
if [ "$version" != "$py" ]; then
  echo "::error::tag v${version} does not match pyproject.toml version (${py}); fix the version and re-tag."
  exit 1
fi
# pipecat-urun ships one package from the repo root, so the wheel
# embeds the root LICENSE and there is no per-package copy to diff
# (sense-sdk checks its python/ and typescript/ copies here).
test -f LICENSE
# The tag decides the release class, so it must be a canonical
# PEP 440 string: rc/dev segments make a prerelease (never
# "latest"); post releases are final. Parse with the stdlib —
# the runner makes no packaging guarantee — and refuse anything
# non-canonical rather than guessing.
python3 - "$version" "$GITHUB_OUTPUT" <<'PY'
import re
import sys

version, out_path = sys.argv[1], sys.argv[2]
m = re.fullmatch(
    r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?P<pre>a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?(?:\.dev(?P<dev>[0-9]+))?"
    r"(?:\+[a-z0-9]+(?:[-._][a-z0-9]+)*)?",
    version,
)
if m is None:
    print(
        f"::error::tag v{version} is not a canonical PEP 440 version "
        "(expected e.g. v0.2.0 or v0.2.0rc1); re-tag canonically."
    )
    sys.exit(1)
prerelease = "true" if (m.group("pre") or m.group("dev")) else "false"
with open(out_path, "a", encoding="utf-8") as f:
    f.write(f"prerelease={prerelease}\n")
print(f"Releasing urun-pipecat v{version} (prerelease={prerelease}).")
PY
echo "version=${version}" >> "$GITHUB_OUTPUT"

VERSION="$version"; export VERSION
prerelease="$(sed -n "s/^prerelease=//p" "$GITHUB_OUTPUT")"
# --- Build the release distributions (sdist + wheel)
uv build
# --- Record the built distribution filenames
sdist="$(basename "$(ls dist/urun_pipecat-*.tar.gz)")"
wheel="$(basename "$(ls dist/urun_pipecat-*.whl)")"
echo "Built ${sdist} and ${wheel}."

# --- Install the wheel into a clean consumer outside the checkout
CONSUMER="$RUNNER_TEMP/py-consumer"
mkdir -p "$CONSUMER"
cp dist/urun_pipecat-*.whl "$RUNNER_TEMP/"
uv venv "$CONSUMER/.venv"
uv pip install --python "$CONSUMER/.venv/bin/python" \
  "$RUNNER_TEMP"/urun_pipecat-*.whl

# --- Check the installed wheel imports and reports the release version
cd "$RUNNER_TEMP/py-consumer"
.venv/bin/python - <<'PY'
import os
import subprocess
import sys

import urun_pipecat
from urun_pipecat import llm, stt, tts
# The wheel must carry the mapped voice-agent mic example, and its
# module must resolve the bundled picker by package-relative import.
from urun_pipecat.examples.voice_agent_mic import pipecat_mic

assert urun_pipecat.__version__ == os.environ["VERSION"], (
    urun_pipecat.__version__,
    os.environ["VERSION"],
)
print("clean consumer imports urun_pipecat", urun_pipecat.__version__)
# The short `python -m` entry point must come up and parse args
# from the installed wheel alone.
subprocess.run(
    [sys.executable, "-m", "urun_pipecat.examples.mic", "--help"],
    check=True,
)
print("clean consumer runs urun_pipecat.examples.mic --help")
PY

cd "$GITHUB_WORKSPACE"
# GitHub release with the exact distributions (was job github-release; it now
# precedes the upload, which is idempotent: skip-existing + the registry check).
flags=(--prerelease=false --latest); [ "$prerelease" = true ] && flags=(--prerelease)
gh release view "v${VERSION}" >/dev/null 2>&1 || gh release create "v${VERSION}" dist/* --title "v${VERSION}" --generate-notes "${flags[@]}"
