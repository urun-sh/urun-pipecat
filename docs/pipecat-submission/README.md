# Pipecat docs submission

This directory holds the change that lists uRun as a community integration in
the [Pipecat documentation](https://docs.pipecat.ai), following Pipecat's
[community integrations guide](https://github.com/pipecat-ai/pipecat/blob/main/COMMUNITY_INTEGRATIONS.md).
It is kept here until it is opened as a pull request on
[pipecat-ai/docs](https://github.com/pipecat-ai/docs).

`urun-s2s.patch` is one commit against pipecat-ai/docs `main` at
`60f5375351ddb3b06bbf07fde6d6021747cd4792`. It makes these changes:

- `api-reference/server/services/s2s/urun.mdx`: a new service page for
  `UrunRealtimeVoiceService` with the community-maintained badge, overview,
  installation, prerequisites, configuration, usage, notes and compatibility.
- `api-reference/server/services/supported-services.mdx`: a `Community` row
  in the Realtime LLM table.
- `docs.json`: the page in the Realtime LLM navigation group. It adds no
  redirect: the docs repository's `CLAUDE.md` asks for redirects only when a
  published page moves, and the other community pages in this group have
  none.
- `llms.txt` and `llms-full.txt`: regenerated with
  `node scripts/gen-llms-txt.mjs`, which the docs CI requires.

## Apply and submit

```bash
gh repo fork pipecat-ai/docs --clone
cd docs
git switch -c urun-s2s
git am /path/to/urun-pipecat/docs/pipecat-submission/urun-s2s.patch
git push -u origin urun-s2s
```

If `main` has moved and `llms.txt` or `llms-full.txt` no longer apply, take
the other three files from the patch and run `node scripts/gen-llms-txt.mjs`.

Then open the pull request with the title and body below, add the demo video
link, and post the pull request in the `#community-integrations` channel of
the [Pipecat Discord](https://discord.gg/pipecat).

The page links
[`examples/voice-agent-bot.py`](https://github.com/urun-sh/urun-pipecat/blob/main/examples/voice-agent-bot.py),
so this repository's `main` must have it before the pull request is opened.

## Pull request

Title:

```text
Add uRun Voice Agent to the Realtime LLM services (community)
```

Body:

```markdown
Adds uRun's community-maintained speech-to-speech service to the Realtime LLM
services.

- `api-reference/server/services/s2s/urun.mdx`: new service page for
  `UrunRealtimeVoiceService`, with the community-maintained badge.
- `supported-services.mdx`: a Community row in the Realtime LLM table.
- `docs.json`: the page in the Realtime LLM navigation group. No redirect,
  since the page is new.
- `llms.txt`, `llms-full.txt`: regenerated with `node scripts/gen-llms-txt.mjs`.

The integration is https://github.com/urun-sh/urun-pipecat (PyPI:
[`urun-pipecat`](https://pypi.org/project/urun-pipecat/)). It is developed and
maintained by the uRun team and tested with Pipecat 1.11.0 and 1.18.0.

Demo video (a restaurant order, with an interruption): <VIDEO LINK>

Package name: the package was published as `urun-pipecat` before we saw the
`pipecat-{vendor}` convention. We'd like to keep that name. If you'd rather
list `pipecat-urun`, we'll publish it as a compatible distribution.

Checks run locally: `mint validate`,
`mint broken-links --check-anchors --check-redirects`,
`node scripts/docs-meta-lint.mjs`, `node scripts/check-imports.mjs`,
`python3 scripts/check-reference.py` on the changed pages, and
`prettier --check` on the changed files.
```
