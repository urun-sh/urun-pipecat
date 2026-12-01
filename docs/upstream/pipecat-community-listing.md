# URU-698: optional community-integration listing in pipecat-ai/docs

Draft for the optional upstream listing of `urun-pipecat` in Pipecat's
documentation, plus the exact contribution path. **This is a draft, not an
open upstream PR** — per the issue, the upstream PR is a separate,
owner-gated step that requires PyPI publication (URU-696) and a public
repository decision first.

## Evidence — what we read

| Source | What it established |
| --- | --- |
| [pipecat/COMMUNITY_INTEGRATIONS.md](https://github.com/pipecat-ai/pipecat/blob/main/COMMUNITY_INTEGRATIONS.md) (`main`, 2026-12-01) | The submission process: standalone pip package, repo requirements, the four docs edits, demo video in the PR description, Discord post. |
| [pipecat-ai/docs `api-reference/server/services/supported-services.mdx`](https://github.com/pipecat-ai/docs/blob/main/api-reference/server/services/supported-services.mdx) | The tables we would add rows to. Floe is listed three times — LLM, STT, TTS — one row per service category, each linking a per-category page. |
| [pipecat-ai/docs `api-reference/server/services/llm/floe.mdx`](https://github.com/pipecat-ai/docs/blob/main/api-reference/server/services/llm/floe.mdx) | The page template: frontmatter, `CommunityMaintained` badge snippet, Overview, CardGroup, Installation, Prerequisites, Configuration (`ParamField`), Usage, Compatibility. Floe is the closest model — a multi-service (STT+LLM+TTS) community package, like ours. |
| [pipecat-ai/docs `snippets/community-maintained.mdx`](https://github.com/pipecat-ai/docs/blob/main/snippets/community-maintained.mdx) | The shared badge component: `maintainer`, `maintainerUrl`, `repo` props. |
| [pipecat-ai/docs `docs.json`](https://github.com/pipecat-ai/docs/blob/main/docs.json) | Navigation pages arrays (`navigation.tabs[0].groups[...].pages`) and the `redirects` array pattern (`/server/services/<category>/<name>` → `/api-reference/server/services/<category>/<name>`). |
| [pipecat-ai/docs `CONTRIBUTING.md`](https://github.com/pipecat-ai/docs/blob/main/CONTRIBUTING.md) | Fork/branch/PR flow, Node version (`.nvmrc` = 24.19.0), prettier via husky pre-commit, `npx mint broken-links` CI. |

There is **no formal per-page template file** in the docs repo; the
convention lives in `COMMUNITY_INTEGRATIONS.md` (step 4) plus the existing
community pages. We followed the Floe pages as the model, which
`COMMUNITY_INTEGRATIONS.md` itself recommends ("copy an existing community
page, e.g. `image-generation/replicate.mdx`").

## What the listing claims (and how each claim is true)

- **Services listed:** `UrunLLMService` (LLM row), `UrunSTTService` (STT
  row), `UrunTTSService` (TTS row). The s2s services
  (`UrunRealtimeVoiceService`, `UrunColocated`) are **not** in the draft —
  the "Realtime LLM" table is for speech-to-speech providers; add a row
  there only if the owner wants the colocation path listed too.
- **Install:** `pip install urun-pipecat` / `uv add urun-pipecat`,
  pinned `urun-pipecat==0.1.0` (the version in `pyproject.toml`).
  **Caveat:** `pyproject.toml` is at 0.1.0 but the first release is not on
  PyPI yet (README says so). At upstream-PR time, substitute the actually
  published version — the Setup column and the pages must match PyPI.
- **Credentials:** `URUN_API_KEY` (required; or the `api_key` argument).
  Optional overrides: `URUN_BASE_URL`, `URUN_STT_BASE_URL`, `URUN_MODEL`,
  `URUN_TTS_MODEL`, `URUN_STT_MODEL`.
- **Snippets:** copied from this repo's own shipped example code
  (`src/urun_pipecat/examples/config.py::build_services` and the README
  usage section), not invented. `UrunSTTService` behavior (no server-side
  VAD; local VAD drives commits) is stated as the README states it.
- **Compatibility:** tested with `pipecat-ai` 1.11.0 (minimum) and 1.17.0,
  dependency pinned `>=1.11.0,<2.0`.

## Edit 1 — rows in `supported-services.mdx`

Three rows, alphabetical in their tables, modeled on the Floe rows:

LLM table (after [Together AI](/api-reference/server/services/llm/together)):

```mdx
| [uRun](/api-reference/server/services/llm/urun)                     | `uv add urun-pipecat`             | Community  |
```

STT table (alphabetical placement):

```mdx
| [uRun](/api-reference/server/services/stt/urun)                 | `uv add urun-pipecat`                                                         | Community  |
```

TTS table (alphabetical placement):

```mdx
| [uRun](/api-reference/server/services/tts/urun)                   | `uv add urun-pipecat`                                                                           | Community  |
```

## Edit 2 — service pages (three files)

Naming note for the PR text: Pipecat's community naming convention is
`pipecat-{vendor}`; ours is `urun-pipecat` (uRun is the vendor, "pipecat"
the suffix). Existing listed packages deviate from the convention too
(e.g. `finchvox`, `floe-guard`, `traceAI-pipecat`); flag the mismatch
explicitly in the PR description and accept the maintainers' call.

### `api-reference/server/services/llm/urun.mdx`

````mdx
---
title: "uRun LLM"
sidebarTitle: "uRun"
description: "OpenAI-compatible chat completions on uRun's inference endpoint — streaming, tools, and reasoning streamed as thought frames, never as spoken text"
---

import { CommunityMaintained } from "/snippets/community-maintained.mdx";

<CommunityMaintained
  maintainer="uRun"
  maintainerUrl="https://github.com/urun-sh"
  repo="https://github.com/urun-sh/urun-pipecat"
/>

## Overview

`UrunLLMService` extends Pipecat's `OpenAILLMService` to work with uRun's
OpenAI-compatible inference endpoint (`https://inference.urun.sh/v1`):
streaming chat completions, tools, and structured output. Reasoning-capable
uRun models stream reasoning on the delta's `reasoning_content` field — the
service maps it to `LLMThoughtStartFrame` / `LLMThoughtTextFrame` /
`LLMThoughtEndFrame`, so reasoning is available to observers and logging
without being sent to TTS. A uRun API key is required at construction and a
missing key fails there, loudly, not on the first request.

<CardGroup cols={2}>
  <Card
    title="Source Repository"
    icon="github"
    href="https://github.com/urun-sh/urun-pipecat"
  >
    Source code, examples, and issues for the uRun integration
  </Card>
  <Card title="PyPI Package" icon="cube" href="https://pypi.org/project/urun-pipecat/">
    The `urun-pipecat` package on PyPI
  </Card>
  <Card title="uRun" icon="book" href="https://docs.urun.sh">
    Documentation for the uRun inference API
  </Card>
</CardGroup>

## Installation

This is a community-maintained package distributed separately from
`pipecat-ai`:

```bash
uv add urun-pipecat
```

It needs Python 3.11+ and installs a single runtime dependency,
`pipecat-ai[openai]>=1.11,<2`.

## Prerequisites

1. **uRun account**: sign up at [urun.sh](https://urun.sh)
2. **API key**: a uRun organization API key
   (`urun_sk_...`). uRun has no default model: `GET /v1/models` with your
   API key is the authoritative model list.

### Required Environment Variables

- `URUN_API_KEY`: your uRun organization API key

Optional: `URUN_BASE_URL` (chat/speech lane override),
`URUN_MODEL` (chat model id).

## Configuration

<ParamField path="api_key" type="str" default="None">
  uRun organization API key. Falls back to the `URUN_API_KEY` environment
  variable if not provided. Raises if neither is set.
</ParamField>

<ParamField path="base_url" type="str" default="https://inference.urun.sh/v1">
  uRun's OpenAI-compatible chat base URL; override to target another
  deployment.
</ParamField>

<ParamField path="settings">
  `UrunLLMService.Settings`: `model` (any id from `GET /v1/models` — uRun
  has no default model, the service's default is a convenience only) and
  `system_instruction`.
</ParamField>

## Usage

```python
from urun_pipecat import UrunLLMService

llm = UrunLLMService()  # uses URUN_API_KEY from the environment
```

or explicitly:

```python
llm = UrunLLMService(
    api_key="urun_sk_...",
    settings=UrunLLMService.Settings(
        model="qwen3.8-27b:nvfp4",  # any id from GET /v1/models
        system_instruction="You are a helpful voice assistant.",
    ),
)
```

Use it anywhere a Pipecat LLM service fits, e.g. in a `Pipeline`:

```python
pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,  # <- UrunLLMService
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

See the [source repository](https://github.com/urun-sh/urun-pipecat) for
complete runnable voice pipelines.

## Compatibility

Tested with `pipecat-ai` 1.11.0 (the minimum) and 1.17.0, pinned
`>=1.11.0,<2.0`. Check the
[source repository](https://github.com/urun-sh/urun-pipecat) for the latest
tested version and changelog.
````

### `api-reference/server/services/stt/urun.mdx`

````mdx
---
title: "uRun Speech-to-Text"
sidebarTitle: "uRun"
description: "Realtime streaming transcription over uRun's WebSocket session — interim and final transcript frames, commit-driven finals on the pipeline's local VAD"
---

import { CommunityMaintained } from "/snippets/community-maintained.mdx";

<CommunityMaintained
  maintainer="uRun"
  maintainerUrl="https://github.com/urun-sh"
  repo="https://github.com/urun-sh/urun-pipecat"
/>

## Overview

`UrunSTTService` extends Pipecat's `OpenAIRealtimeSTTService` for uRun's
realtime transcription session (`wss://inference.urun.sh/v1/realtime`):
streaming interim and final transcript frames. uRun binds the session to
its model at WebSocket upgrade time, so the service appends `&model=...`
to the session URL at connect time and strips the model from the session
configuration it sends afterwards (the bound session refuses an update
naming one).

The session offers **no server-side turn detection**: the service requires
the pipeline's local VAD (e.g. Silero), which drives the audio-buffer
commits — keep `turn_detection` off (the service default) and wire a VAD
analyzer into the user context aggregator. Finals are commit-driven and
arrive at utterance boundaries rather than continuously.

<CardGroup cols={2}>
  <Card
    title="Source Repository"
    icon="github"
    href="https://github.com/urun-sh/urun-pipecat"
  >
    Source code, examples, and issues for the uRun integration
  </Card>
  <Card title="PyPI Package" icon="cube" href="https://pypi.org/project/urun-pipecat/">
    The `urun-pipecat` package on PyPI
  </Card>
  <Card title="uRun" icon="book" href="https://docs.urun.sh">
    Documentation for the uRun inference API
  </Card>
</CardGroup>

## Installation

This is a community-maintained package distributed separately from
`pipecat-ai`:

```bash
uv add urun-pipecat
```

It needs Python 3.11+ and installs a single runtime dependency,
`pipecat-ai[openai]>=1.11,<2`.

## Prerequisites

1. **uRun account**: sign up at [urun.sh](https://urun.sh)
2. **API key**: a uRun organization API key
   (`urun_sk_...`)
3. **A local VAD** in the pipeline (e.g. Silero) — the session has no
   server-side turn detection.

### Required Environment Variables

- `URUN_API_KEY`: your uRun organization API key

Optional: `URUN_STT_BASE_URL` (realtime lane override),
`URUN_STT_MODEL` (transcription model id; the service default is
`nemotron-3.5-asr:fp16`).

## Configuration

<ParamField path="api_key" type="str" default="None">
  uRun organization API key. Falls back to the `URUN_API_KEY` environment
  variable if not provided. Raises if neither is set.
</ParamField>

<ParamField path="base_url" type="str" default="wss://inference.urun.sh/v1/realtime">
  uRun's realtime transcription WebSocket base URL; override to target
  another deployment.
</ParamField>

<ParamField path="settings">
  `UrunSTTService.Settings`: `model` (transcription model id) and
  `turn_detection` — keep it off (the default): the pipeline's local VAD
  drives the commits.
</ParamField>

## Usage

```python
from urun_pipecat import UrunSTTService

stt = UrunSTTService()  # uses URUN_API_KEY from the environment
```

The shipped examples wire it with Silero VAD driving the commits:

```python
llm, stt, tts = build_services(config, system_instruction=SYSTEM_INSTRUCTION)

user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
    context,
    user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(),
    ),
)

pipeline = Pipeline(
    [
        transport.input(),
        stt,  # STT — uRun realtime transcription session
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

See the [source repository](https://github.com/urun-sh/urun-pipecat) for
complete runnable voice pipelines.

## Compatibility

Tested with `pipecat-ai` 1.11.0 (the minimum) and 1.17.0, pinned
`>=1.11.0,<2.0`. Check the
[source repository](https://github.com/urun-sh/urun-pipecat) for the latest
tested version and changelog.
````

### `api-reference/server/services/tts/urun.mdx`

````mdx
---
title: "uRun Text-to-Speech"
sidebarTitle: "uRun"
description: "Speech synthesis on uRun's /v1/audio/speech lane — 24 kHz mono PCM16, any voice the model publishes"
---

import { CommunityMaintained } from "/snippets/community-maintained.mdx";

<CommunityMaintained
  maintainer="uRun"
  maintainerUrl="https://github.com/urun-sh"
  repo="https://github.com/urun-sh/urun-pipecat"
/>

## Overview

`UrunTTSService` is a thin wrapper over Pipecat's `OpenAITTSService` for
uRun's `/v1/audio/speech` lane (24 kHz mono PCM16). uRun validates voice
strings server-side against the model's published list and answers a `400`
naming the accepted set, so the client does not duplicate the list.

<CardGroup cols={2}>
  <Card
    title="Source Repository"
    icon="github"
    href="https://github.com/urun-sh/urun-pipecat"
  >
    Source code, examples, and issues for the uRun integration
  </Card>
  <Card title="PyPI Package" icon="cube" href="https://pypi.org/project/urun-pipecat/">
    The `urun-pipecat` package on PyPI
  </Card>
  <Card title="uRun" icon="book" href="https://docs.urun.sh">
    Documentation for the uRun inference API
  </Card>
</CardGroup>

## Installation

This is a community-maintained package distributed separately from
`pipecat-ai`:

```bash
uv add urun-pipecat
```

It needs Python 3.11+ and installs a single runtime dependency,
`pipecat-ai[openai]>=1.11,<2`.

## Prerequisites

1. **uRun account**: sign up at [urun.sh](https://urun.sh)
2. **API key**: a uRun organization API key
   (`urun_sk_...`)

### Required Environment Variables

- `URUN_API_KEY`: your uRun organization API key

Optional: `URUN_BASE_URL` (chat/speech lane override),
`URUN_TTS_MODEL` (speech model id).

## Configuration

<ParamField path="api_key" type="str" default="None">
  uRun organization API key. Falls back to the `URUN_API_KEY` environment
  variable if not provided. Raises if neither is set.
</ParamField>

<ParamField path="base_url" type="str" default="https://inference.urun.sh/v1">
  uRun's speech base URL; override to target another deployment.
</ParamField>

<ParamField path="settings">
  `UrunTTSService.Settings`: `model` (default
  `qwen3-tts-customvoice:bf16`) and `voice` (default "Ryan"; any voice
  string — uRun validates server-side and a `400` names the accepted set).
</ParamField>

## Usage

```python
from urun_pipecat import UrunTTSService

tts = UrunTTSService()  # uses URUN_API_KEY from the environment
```

See the [source repository](https://github.com/urun-sh/urun-pipecat) for
complete runnable voice pipelines.

## Compatibility

Tested with `pipecat-ai` 1.11.0 (the minimum) and 1.17.0, pinned
`>=1.11.0,<2.0`. Check the
[source repository](https://github.com/urun-sh/urun-pipecat) for the latest
tested version and changelog.
````

## Edit 3 — `docs.json` navigation

Add each page path to the matching `pages` array (alphabetical placement):

```json
// LLM group:
"api-reference/server/services/llm/urun",
// STT group:
"api-reference/server/services/stt/urun",
// TTS group:
"api-reference/server/services/tts/urun",
```

## Edit 4 — `docs.json` redirects

Following the existing pattern (`"source": "/server/services/<category>/<name>"`):

```json
{ "source": "/server/services/llm/urun", "destination": "/api-reference/server/services/llm/urun" },
{ "source": "/server/services/stt/urun", "destination": "/api-reference/server/services/stt/urun" },
{ "source": "/server/services/tts/urun", "destination": "/api-reference/server/services/tts/urun" }
```

## Edit 5 — PR description requirements

Per `COMMUNITY_INTEGRATIONS.md` step 5: the PR description must link a
30–60 s demo video showing the integration's core function **and**
interruption handling. Our `recorded` example shows interruption (a second
recorded utterance interrupts the bot mid-answer), so a screen recording of
`python -m urun_pipecat.examples.recorded input-24k.wav` satisfies both —
but someone must record it; that is a human step.

After submitting, post in the `#community-integrations` Discord channel.

## Contribution steps (pipecat-ai/docs)

1. Fork [pipecat-ai/docs](https://github.com/pipecat-ai/docs); clone your
   fork; branch from `main`.
2. Node version from `.nvmrc` (currently 24.19.0); `npm install` (installs
   the husky pre-commit hook); `npx mint dev` to preview at
   `https://localhost:3000`.
3. Make edits 1–4 above.
4. Check for broken links: `npx mint broken-links`.
5. Commit (pre-commit formats staged files via prettier; 2-space indent,
   double quotes). Push and open a PR against `pipecat-ai/docs@main`.

### Stated requirements (verified 2026-12-01)

- **No DCO or CLA.** Neither the docs repo's `CONTRIBUTING.md` nor
  pipecat's `CONTRIBUTING.md` mentions DCO, CLA, or commit sign-off; the
  docs workflows (`.github/workflows/`: `broken-links`, `check-imports`,
  `check-reference`, `metadata-lint`) contain no CLA bot. Nothing to sign.
- **CI on every PR:** `mint broken-links` (fails the PR with a comment on
  broken links), `check-imports` (code-sample imports must resolve against
  pipecat), `check-reference`, and `metadata-lint` (frontmatter lint).
  Our pages' imports — `CommunityMaintained`, `ParamField`, `Card`,
  `CardGroup` — are all used by existing pages, so they should pass.
- **Formatting:** prettier (`.prettierrc`: 2-space indent, double quotes,
  semicolons) applied by the husky pre-commit hook; `npm run format`
  formats by hand.
- **Code of Conduct:** Contributor Covenant v2.1.

### Potential submission blockers

- **Fork permissions:** none — the docs repo is public; a GitHub account
  can fork and open a PR. No automated submission from this lane is
  planned anyway; the PR is owner-gated.
- **CLA/DCO signature:** none required (verified above).
- **PyPI:** the pages link `https://pypi.org/project/urun-pipecat/` and
  pin a version — the package must be published first (URU-696), else the
  broken-links-style checks and reviewers hit a dead link.
- **Repo visibility:** the badge and rows link
  `https://github.com/urun-sh/urun-pipecat`, which must be public — an
  explicit owner decision (kept separate in ENG-730).
- **`check-imports`:** it resolves code-sample imports against the
  `pipecat` checkout, not against community packages. Verify what it does
  with `from urun_pipecat import ...` before relying on CI being green;
  existing community pages (e.g. Floe) import their own packages, so the
  script evidently tolerates that — confirm rather than assume.
- **Naming mismatch:** `urun-pipecat` vs the `pipecat-{vendor}` convention
  — state it in the PR text; maintainers decide.
