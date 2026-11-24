# Contributing

For bugs and feature requests, open a GitHub issue with the package version,
runtime, expected result, and a small reproduction using synthetic inputs.
For security reports, follow [SECURITY.md](SECURITY.md) instead. Be respectful
and keep discussions focused on the code. Support is provided through issues
on a best-effort basis.

## Development

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). From the repository
root:

```sh
uv venv --clear .venv
uv pip install --python .venv/bin/python -e ".[dev,example]"
.venv/bin/ruff check src tests examples
PYTHONPATH=src:. .venv/bin/python -m pytest tests/ -v
```

The tests run offline against local fakes of uRun's lanes. Running a live
example sends audio to the configured endpoint and may incur charges; it is
not needed for an ordinary contribution. Never commit credentials,
recordings of other people, or private infrastructure details.

## Pull requests

Keep changes focused, describe any behavior or compatibility changes, and
include the checks you ran. Preserve public API names and the exported
constants; the README documents them as the package contract. The package
supports pipecat-ai 1.11.0 through 1.17.0 — keep both ends working.

The release workflow publishes on `v*` tags; do not create release tags as
part of a contribution. By submitting a pull request, you agree that your
contribution is licensed under the repository's
[BSD-2-Clause license](LICENSE).
