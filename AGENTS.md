# urun-pipecat contributor guidance

Guidance for maintainers and coding agents working in this repository.
External contributors should start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Repository contracts

- This repository ships one package: `urun-pipecat` (import `urun_pipecat`),
  a set of thin Pipecat service subclasses for uRun's OpenAI-compatible
  inference endpoint. `pipecat-ai[openai]>=1.11,<2` is the only runtime
  dependency; keep it that way.
- Three public services, all requiring a uRun API key at construction (the
  `api_key` argument or `URUN_API_KEY`, with a loud failure when missing):
  `UrunLLMService` (chat completions; reasoning streams as thought frames,
  never as spoken text), `UrunTTSService` (`/v1/audio/speech`, 24 kHz mono
  PCM16), and `UrunSTTService` (realtime transcription session over
  WebSocket; uRun offers no server-side VAD on that session, so the
  pipeline's local VAD drives the commits).
- The default endpoint is `https://inference.urun.sh`; every service accepts
  a `base_url` override, which is how examples and tests target other
  deployments. Never hardcode another endpoint into the package.
- Preserve public API names and the exported constants in `__init__.py`;
  the README documents them as the package contract.
- `voice_profile` is reserved for the uRun voice streaming profile: it must
  keep raising `NotImplementedError` while the profile is unavailable, with
  no silent fallback to unprofiled streaming.
- Public documentation, comments, and error messages must make sense without
  private repositories, tickets, or company-specific shorthand. Describe the
  technical contract, not the tracking ticket.

## Local checks

- Development uses [uv](https://docs.astral.sh/uv/) and Python 3.11+. From
  the repository root:

  ```sh
  uv venv --clear .venv
  uv pip install --python .venv/bin/python -e ".[dev,example]"
  .venv/bin/ruff check src tests examples
  PYTHONPATH=src:. .venv/bin/python -m pytest tests/ -v
  ```

- The tests run offline against local fakes of uRun's lanes: no network, no
  API key, CPU only. Live examples send audio to the configured endpoint and
  can incur charges; run them only when explicitly requested, with
  credentials from the environment. Never commit credentials or recordings.
- CI runs the suite on Python 3.11–3.13 with the pipecat-ai range resolved
  from `pyproject.toml`, plus a floor job that pins `pipecat-ai==1.11.0`
  (the minimum supported version); keep compatibility with the floor.
  Packaging changes must pass the clean-consumer check in the release
  workflow, so test the built wheel outside the checkout if you touch
  packaging.

## Release

- Releases are tag-driven, mirroring `urun-sense`: bump `version` in
  `pyproject.toml`, add a `CHANGELOG.md` entry, then tag and push
  `v<version>`. The tag's version must match `pyproject.toml` exactly.
- The `v*` workflow builds with `uv build`, checks the distributions, and
  publishes to PyPI via trusted publishing, then verifies the published
  bytes from a clean consumer. Its release jobs are gated to the repository
  named in the workflow — `urun-sh/urun-pipecat` — so a tag publishes only
  when pushed there; a tag in any other repository does nothing. Creating
  or pushing a release tag is a publishing action — never do it as part of
  an ordinary change.
- Maintainer commits are signed; pull requests are squash-merged onto `main`
  after review and green CI.
