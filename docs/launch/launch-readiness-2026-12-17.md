# Launch readiness: uRun voice integrations (launch Thu 2026-12-17)

Scope:
- The public packages `urun-pipecat` (PyPI), `urun-livekit` (PyPI) and `@urun-sh/agents-js` (npm, part of urun-ts).
- Their source repositories.
- The Voice Integrations PRFAQ.

Method:
- Tests ran once on the published versions inside uRun dev sandboxes (E2B, linux x86_64), against prod `https://inference.urun.sh/v1` with a normal organization key.
- Report date: 2026-12-14. All times are UTC.

Sandboxes:

| Id | Contents |
|---|---|
| `s7e5840dd95665d6618819e99eb7d94d1` | Pipecat installs, live lane probes, urun-ts |
| `s53092ead4e8b74a0cf8bf322b29332ce` | LiveKit installs, livekit-server room, secret scans |
| `s57e3f8fc122a9ff686795a57ebfc50aa` | Voice-agent PRFAQ snippet runs 1–5 and Pipecat runs (§8). The hub reclaimed it at about 20:47Z, so its logs are gone; the rows in §8 were captured from its output before that |
| `sa0212110921e0f2caae97c2834d0785f` | Voice-agent LiveKit runs 6–8, `voice-agent` / `sense-latest:bf16` comparison (§8) |

PRFAQ: [`prfaq.md`](prfaq.md), a full rewrite that covers only the voice-agent realtime session. It replaces the November 25 draft.

---

## 0. Launch scope

The launch supports one product: the `voice-agent` realtime session, in which uRun runs the whole speech-in, speech-out cascade. Individual models (chat, STT, TTS) are not supported products at launch, even where `GET /v1/models` lists them. Per-model services and their package defaults (`UrunLLMService`, `UrunTTSService`, `UrunSTTService`, `urun_livekit.STT`, agents-js STT and TTS) are out of scope for launch.

The launch therefore needs only the voice-agent path:
- Pipecat: `UrunRealtimeVoiceService` in `urun-pipecat` 0.1.2, which is on PyPI.
- LiveKit: `urun_livekit.RealtimeModel` in `urun-livekit` 0.1.1, which is on PyPI.

Both ran verbatim against prod on 2026-12-14 (§8). What this test plan measured for individual models is kept in §9 for reference; none of it blocks the launch.

## 1. Blockers and owners

Launch blockers (voice-agent path only):

| # | Blocker | Evidence | Owner | Path |
|---|---|---|---|---|
| L1 | `urun-livekit` 0.1.2 failed to publish (trusted-publisher error on the tag run); PyPI has 0.1.1, whose README needs the LiveKit CLI to create a join token | `pip index versions urun-livekit` → 0.1.1 | Repo admin | Fix the PyPI trusted publisher, re-run the tag workflow (a human publishing action) |
| L2 | `@urun-sh/agents-js` is not on npm. A launch blocker only if JS is in launch scope; the PRFAQ does not mention it | `npm view @urun-sh/agents-js` → E404 | Repo admin | Needs an npm publisher and a workflow edit |

Launch risk on the voice-agent path (owner decides whether it blocks):

| # | Risk | Evidence | Owner | Path |
|---|---|---|---|---|
| R1 | The voice-agent capacity queue held new sessions for 20–30 s or more at 20:42–20:43Z. Speech sent during the wait got no reply and no error | §2, item 5; §8 LK3–LK5 | Runtime Eng | Raise capacity or bound the wait with an error before launch; otherwise the PRFAQ's FAQ 5 text stands |

Not launch blockers, but required before the repositories go public (§6):

| # | Item | Evidence | Owner | Path |
|---|---|---|---|---|
| F1 | All CI calls reusable workflows in a private repo (`urun-sh/dagger-pipeline`) | `.github/workflows/{pr,main,tag}.yml` | Repo admin | Resolve before any visibility flip, or the required check `pipeline / gate` and tag publishing stop working |
| F2 | README links to the private `urun-sh/examples` repository (rtvi-voice-client) | urun-pipecat README L297, L320 | Repo admin | Publish that repo or drop the links |
| F3 | macOS install and import unverified | T1 | Anyone with a Mac (about 10 min) | `uv venv --python 3.12 && uv pip install urun-pipecat urun-livekit` and import both; record the result here. The PRFAQ claims Linux only until then |

## 2. Findings that are not blockers

1. **A voice-agent session can stay silent.** One of four `UrunRealtimeVoiceService` runs (19:21Z) got no reply audio and no error event within 23 s of the user's speech, using the same input that worked at 19:13Z and 19:34Z. The four runs at 20:39–20:41Z all answered. This is a Runtime Eng item: a silent session should at least emit an error. The PRFAQ states it (FAQ 5).
2. **`voice-agent` is not in `GET /v1/models`.** Its readiness and cold-start behavior cannot be read there, so the PRFAQ makes no cold-start claim for it.
3. **`RealtimeModel` limits** (urun-livekit 0.1.1): `Agent.instructions`, tools and local chat history are not sent to the session; only the assistant's transcript is returned; no barge-in. The PRFAQ states them (FAQ 5).
4. **livekit-agents 1.9.2** (current minor): urun-livekit's suite has 2 failures, the same on 0.1.1 and main:
   - `test_retry_after_failure_before_ack_re_delivers_held_audio`
   - `test_idle_drop_between_turns_retries_without_losing_the_next_turn`

   Both raise `APIConnectionError: uRun realtime session closed unexpectedly` on the realtime path. The package pins `livekit-agents==1.8.13`, so installs are unaffected. Fix before widening the pin.
5. **The voice-agent session has a capacity queue with no bound the client can see.** At 20:42–20:43Z, three LiveKit sessions in a row got `session.queued` for 20–30 s or more. One reached `session.created` after 29.6 s; two were still queued when the participant left after 33 s. Speech sent while queued got no reply, and no error was raised. Sessions at 20:48–20:50Z were admitted in under 0.4 s. This is a Runtime Eng item: report a queue position or ETA, or bound the wait with an error. The PRFAQ states it (FAQ 5).
6. **`voice-agent` and `sense-latest:bf16` are different things on the realtime endpoint** (§8, T12). Only `voice-agent` answered speech. It answered at 20:51Z while the three other listed models had 0 runtimes, so its availability cannot be inferred from `/v1/models`.
7. **Rate limiting:** a 40-request burst returned 40× 200, with no 429 and no `ratelimit` headers. The "rate limit" error path could not be exercised.

## 3. Test plan and results

Each line was executed once. PASS or FAIL describes what was observed; BLOCKED means a named blocker prevents it.

### T1: fresh install, import, version (published packages)

Sandbox `s7e…`, `uv venv --python 3.X` plus `uv pip install` from PyPI, 2026-12-14 (`t1_install.sh`).

| Line | Result | Evidence |
|---|---|---|
| urun-pipecat, py3.10 | FAIL (by design) | `Requires-Python >=3.11` for 0.1.0–0.1.2 |
| urun-pipecat, py3.11 | PASS | 0.1.2, pipecat-ai 1.18.0, 22 exports import |
| urun-pipecat, py3.12 | PASS | same |
| urun-pipecat, py3.13 | PASS | same |
| urun-livekit, py3.10 | FAIL (by design) | `Requires-Python >=3.12` |
| urun-livekit, py3.11 | FAIL (by design) | same |
| urun-livekit, py3.12 | PASS | `__version__` 0.1.1, livekit-agents 1.8.13; `DEFAULT_BASE_URL, DEFAULT_MODEL, RealtimeModel, SAMPLE_RATE, STT` |
| urun-livekit, py3.13 | PASS | same |
| @urun-sh/agents-js, npm | FAIL | `npm error code E404` (L2) |
| macOS (any) | NOT RUN | uRun sandboxes are linux only, and no macOS host was available. Both wheels are pure Python (`py3-none-any`), but their framework dependencies ship native wheels, so macOS needs one run on real hardware before the docs claim it (F3). |

The coverage target was py3.10–3.13. The README floors (3.11 / 3.12) are deliberate; the PRFAQ states them (FAQ 2).

### T2: voice-agent session on prod (raw WS)

Sandbox `s7e…`, `t2_lanes.py`.

| Line | Result | Evidence |
|---|---|---|
| Realtime `voice-agent` (raw WS) | PASS | 6.24 s reply; first audio 0.72 s after end of speech; transcript "Hello! Thanks for the launch test…" |

### T3: voice-agent examples end to end against prod

| Line | Result | Evidence |
|---|---|---|
| Pipecat realtime: `UrunRealtimeVoiceService(model="voice-agent")` | PASS | 7.08 s reply audio, no errors |
| LiveKit realtime: urun-livekit 0.1.1 `native_room` worker + livekit-server dev, scripted participant | PASS | agent joined; 33.36 s of agent audio, 293 voiced 10 ms frames (`s53…`, `t3_lk_participant.py`). The first-audio latency measurement was unreliable and is not reported. |

### T4: November 25 PRFAQ snippets, verbatim

| Snippet | Construct | Live |
|---|---|---|
| A (Pipecat services, L26–30) on 0.1.2 | PASS | FAIL: individual models refused (§9) |
| B (stock `OpenAILLMService`, L21) | PASS | PASS (§9) |
| C (LiveKit cascade, L36–50) on 0.1.1 + `livekit-agents[openai,silero]==1.8.13` | PASS; `TurnHandlingOptions` exists in 1.8.13 | FAIL: STT 404, TTS 404 (§9) |

All three describe individual models, which are out of scope; the rewritten PRFAQ drops them. Its snippets are in §8.

### T5: framework matrix (current and previous minor)

| Line | Result | Evidence |
|---|---|---|
| pipecat-ai 1.18.0 (current) | PASS | construct; urun-pipecat suite 259 passed, 1 skipped |
| pipecat-ai 1.17.0 (previous minor) | PASS | construct |
| pipecat-ai 1.11.0 (declared floor) | PASS offline | suite 259 passed, 1 skipped |
| livekit-agents 1.9.2 (current) | FAIL (2 tests) | 51 passed / 2 failed on 0.1.1; 71 / 2 on main (§2, item 4); construct PASS |
| livekit-agents 1.8.13 (pinned) | PASS | 53 passed; construct PASS |
| @livekit/agents 1.12.0 (agents-js) | PASS offline | `pnpm typecheck` clean, 54/54 tests, build OK |

### T6: error paths

| Line | Result | Evidence |
|---|---|---|
| Bad key, realtime WS | PASS | upgrade refused, HTTP 401 |
| Bad key, HTTP | PASS | 401 |
| Rate limit | NOT REPRODUCIBLE | 40-request burst → 40× 200, no 429, no headers |

### T7: latency sanity (prod)

| Lane | Observed |
|---|---|
| `voice-agent` realtime | first audio 0.72 s after end of speech (raw WS, T2) |
| `voice-agent` start-up | no cold start observed. Admission was under 0.4 s except at 20:42–20:43Z, when the capacity queue held three sessions for 20–30 s or more (§2, item 5). Its readiness is not in `/v1/models` |

### T8: docs links

| Link | Result |
|---|---|
| `docs.pipecat.ai/client-sdk/introduction` | 404 → fixed to `/client/introduction` in urun-pipecat#25 |
| README relative links on PyPI | broken → absolute GitHub URLs in urun-pipecat#25 |
| `github.com/urun-sh/urun-pipecat`, `urun-livekit` links | 404 while the repos are private (resolve on flip) |
| `github.com/urun-sh/examples` | private repo (F2) |
| urun-livekit 0.1.1 PyPI README | documents `lk token create`; main documents the 0.1.2 `token` command (resolves when 0.1.2 publishes, L1) |
| All other external links (console, docs.urun.sh, livekit, astral, pypi, sense-sdk) | 200 |

## 4. PRs opened from this test plan

| PR | Kind | State |
|---|---|---|
| urun-sh/urun-pipecat#25 | OSS readiness: PyPI README, links, internal refs, CODEOWNERS | open, CLEAN |
| urun-sh/urun-livekit#18 | OSS readiness: gitleaks lane + allowlist, internal comments, CODEOWNERS | open, CLEAN |
| urun-sh/urun-pipecat#26 | `voice=None` omits the field for fixed-voice TTS | closed: individual models out of scope |
| urun-sh/urun-pipecat#27 | Defaults → individually served models | closed: same |
| urun-sh/urun-livekit#19 | STT default → parakeet | closed: same |
| urun-sh/urun-ts#926 | agents-js TTS `voice: null` omits the field | closed: same |
| urun-sh/urun-ts#927 | agents-js defaults → individually served models | closed: same |

## 5. OSS readiness

### urun-pipecat

| Item | State |
|---|---|
| LICENSE | BSD-2-Clause, © Urun Platform, Inc. Matches pipecat-ai (BSD-2). OK |
| README | PyPI install, quickstart, model defaults. The stale "not on PyPI yet" text is fixed in #25 |
| CONTRIBUTING / SECURITY.md | present; security contact is the urun.sh/contact page |
| CODEOWNERS | missing → added in #25 (`* @mpups`; replace with a team when one exists) |
| Secret scan, full history | gitleaks: 0 findings |
| Internal refs | removed in #25: an internal planning doc (`docs/upstream/pipecat-community-listing.md`), private-repo mentions in AGENTS.md, a CI comment, and a deploy comment. Remaining: `.github/workflows/*.yml` header comments name an internal design doc. These files are frozen and need a human edit (F1). |
| CI, fork PRs | `pull_request` (not `pull_request_target`); fork PRs get a read-only token and no secrets. `secrets: inherit` and `id-token: write` do not reach forks. All jobs call the private `dagger-pipeline` (F1). |

### urun-livekit

| Item | State |
|---|---|
| LICENSE | **Mismatch flag:** BSD-2-Clause, while upstream livekit-agents is Apache-2.0. Compatible (a permissive license depending on Apache-2.0), but it differs from the ecosystem. Not changed. |
| README / CONTRIBUTING / SECURITY.md | present; SECURITY points to GitHub private reporting (enable it, see checklist) or urun.sh/contact |
| CODEOWNERS | missing → added in #18 |
| Secret scan, full history | gitleaks: 10 hits, all test HS256 fixtures (`env-secret-long-enough-for-hs256`, `arg-secret-long-enough-for-hs256`) in `tests/test_tokens.py`, commits a4cd88c0b8 and 8c67ef9ecd. False positives, allowlisted by exact value in #18's `.gitleaks.toml`; a positive control still fires. |
| Internal refs | CI and deploy comments removed in #18; frozen workflow headers remain (F1) |
| CI, fork PRs | same shape as urun-pipecat; #18 adds a `secrets` lane |

### urun-ts (agents-js)

| Item | State |
|---|---|
| LICENSE | **Mismatch flag:** MIT at the repo root, while upstream @livekit/agents is Apache-2.0. `packages/agents-js/` has no LICENSE of its own and `files: ["dist"]`, so an npm tarball ships without a license file. Not changed. |
| README / CONTRIBUTING / SECURITY.md | present at the root; SECURITY contact is a security@ mailbox |
| CODEOWNERS | missing |
| Secret scan, full history | gitleaks: 4 hits, `generic-api-key` at `packages/core/src/gateway.test.ts:483,505` (commits a1c673c72f, b6b1ea4e0a), test fixtures. trufflehog: 27 unverified `URI`/`FTP` detections, all placeholder credentials in conformance and prober tests, configs and READMEs. All false positives. |
| Internal refs | heavy. In 940 tracked files: tracker ids in 140 files; private-repo names in 131 and 21 files; internal region and cluster names in 119; private IPv4 literals in 22; delivery-tooling references in 67; committed `__pycache__` (4), `CLAUDE.md`, `SEAMS-FOUND.md`. |
| CI, fork PRs | `pull_request` only, no `pull_request_target`; several workflows read secrets, which are empty on forks, so those jobs fail on fork PRs. Two jobs use third-party Blacksmith runners. |

**Recommendation for agents-js:** publish it from a new public repository containing only `packages/agents-js` (history filtered), rather than flipping urun-ts. Making urun-ts public would publish everything in the Internal refs row. This is a human decision.

## 6. Visibility flip checklist (do not execute without sign-off)

Nothing in this report changed visibility or settings.

Before flipping **urun-pipecat** and **urun-livekit**:
1. F1: make `pr.yml`, `main.yml` and `tag.yml` work from a public repo. Either publish the reusable workflows or vendor them, and remove the internal-doc header comment (human edit; bots cannot write workflows).
2. Merge urun-pipecat#25 and urun-livekit#18.
3. F2: publish `urun-sh/examples` or remove its two README links.
4. Decide on this `docs/launch/` directory: it records an internal launch process. Delete it or keep it, deliberately.
5. Re-run gitleaks on the final `main` of each repo (`gitleaks git --redact`, plus `gitleaks dir`); expect 0 with the committed config.
6. Settings to apply at flip, as their own reviewed step:
   - Enable private vulnerability reporting.
   - Require approval for workflows from first-time outside contributors.
   - Turn on secret scanning and push protection.
   - Keep the branch protection on `main` with the required check `pipeline / gate`.
7. Replace `@mpups` in CODEOWNERS with a team.
8. Flip visibility.
9. Then verify:
   - the README links resolve;
   - a fork PR runs `pipeline / gate` without secrets;
   - the PyPI project pages link to the public repos.

For **agents-js**: do not flip urun-ts. Create a public repo from filtered history, then:
1. Add a LICENSE inside the package.
2. Add CODEOWNERS and SECURITY.
3. Set up the npm publisher (L2).
4. Repeat steps 5–9 above.

## 7. PRFAQ

The November 25 draft described individual models (STT, chat, TTS) as products, and its snippets failed live (T4). [`prfaq.md`](prfaq.md) replaces it with a rewrite that covers only the voice-agent realtime session: Pipecat through `UrunRealtimeVoiceService`, LiveKit through `urun_livekit.RealtimeModel`. It keeps the session's real limits (no `Agent.instructions` or tools in LiveKit, no barge-in in `RealtimeModel`, the silent run). Every snippet in it ran verbatim against prod (§8). Its internal FAQ names what is deliberately not claimed: individual models, tools and instructions, barge-in in LiveKit, voice-agent cold starts, macOS, agents-js and livekit-agents 1.9.

Publishing it requires L1 (urun-livekit 0.1.2 on PyPI) and a re-run of both snippets on launch morning.

## 8. Rewritten PRFAQ snippets, verbatim, live

Setup:
- Sandboxes `s57e3f8fc122a9ff686795a57ebfc50aa` (runs PC1–PC5, LK1–LK5) and `sa0212110921e0f2caae97c2834d0785f` (LK6–LK8, T12). Python 3.12, clean installs from PyPI: urun-pipecat 0.1.2 with pipecat-ai 1.18.0; urun-livekit 0.1.1 with livekit-agents 1.8.13 and livekit 1.2.1; livekit-server v1.14.0 in `--dev` mode.
- Input: 4.24 s of recorded speech (24 kHz mono PCM16), the same file for every run.
- FAQ 3 (`t11_va_pc.py`): the snippet text is `exec`'d verbatim, then the service is driven with the speech, paced at real time, followed by 2 s of silence and a 15 s listen. PASS means more than 0.5 s of reply audio and no `ErrorFrame`.
- FAQ 4 (`t11_va_lk_worker.py`): the snippet is the worker's `entry` verbatim, run with `cli.run_app(WorkerOptions(entrypoint_fnc=entry))` under `dev`. A scripted participant (`t3_lk_participant.py`) joins a fresh room, publishes the speech as its microphone and records the agent's audio for 25 s. PASS means the agent joined and more than 0.2 s of voiced audio came back.

| Run | Start (UTC) | Snippet | Result | Evidence |
|---|---|---|---|---|
| PC1 | 20:39:33 | FAQ 3 Pipecat | PASS | 6.52 s reply audio, no `ErrorFrame` |
| PC2 | 20:39:57 | FAQ 3 Pipecat | PASS | 5.32 s reply audio, no `ErrorFrame` |
| PC3 | 20:40:20 | FAQ 3 Pipecat | PASS | 5.20 s reply audio, no `ErrorFrame` |
| PC4 | 20:40:43 | FAQ 3 Pipecat | PASS | 5.68 s reply audio, no `ErrorFrame` |
| PC5 | 20:44:11 | FAQ 7 Pipecat, bad key | PASS | `ErrorFrame` "Error connecting: server rejected WebSocket connection: HTTP 401" (`t11_badkey_pc.py`) |
| LK1 | 20:36:41 | FAQ 4 LiveKit | FAIL | the agent did not join the room within the participant's 30 s wait. It was the worker's first job, and its log was lost with the sandbox |
| LK2 | 20:37:52 | FAQ 4 LiveKit | PASS | agent joined; 401 voiced 10 ms frames (4.0 s) of reply |
| LK3 | 20:42:09 | FAQ 4 LiveKit | FAIL | agent joined; `session.queued` at +1 s and +21 s, never `session.created` before the participant left at +36 s; no reply, no error |
| LK4 | 20:42:45 | FAQ 4 LiveKit | FAIL | agent joined; `session.queued` ×2, `session.created` after 29.6 s, after the speech; no reply before the participant left 3 s later |
| LK5 | 20:43:19 | FAQ 4 LiveKit | FAIL | same as LK3 |
| LK6 | 20:47:56 | FAQ 4 LiveKit, participant waits 40 s before speaking | PASS | `session.created` in 0.34 s; 81 voiced frames (0.8 s) |
| LK7 | 20:49:13 | same | PASS | `session.created` in 0.28 s; 224 voiced frames (2.2 s) |
| LK8 | 20:50:25 | same | PASS | `session.created` in 0.37 s; 297 voiced frames (3.0 s) |

LiveKit runs LK1–LK5 used `t3_lk_participant.py`, which speaks 2 s after the agent joins. LK6–LK8 used `t11_lk_participant.py`, the same script with a 40 s wait (`PRE_SPEECH_WAIT=40`), so the agent's session is admitted before the user speaks. The participant's first-audio timer is not usable (negative values) and is not reported. "Voiced" counts 10 ms frames with a peak above 500.

**T12: `voice-agent` vs `sense-latest:bf16`** (`t12_va_identity.py`, sandbox `sa02…`, raw WebSocket, same 4.24 s of speech, 3 s of silence, then 20 s of listening):

| Time (UTC) | Read | Result |
|---|---|---|
| 20:51:44 | `GET /v1/models` | `sense-latest:bf16` ready, 2 runtimes. `parakeet-tdt-0.6b-v3:bf16`, `qwen3-tts-1.7b-base:bf16` and `qwen3.8-27b:nvfp4` `ready: false`, 0 runtimes. `voice-agent` not listed |
| 20:51:44 | realtime `model=voice-agent` | `session.created`, then `session.dialing {"model": "voice-agent"}`; at +4.9 s, user transcript "Hello from Urun. This is a launch test of speech synthesis."; `session.ready {"model": "voice-agent"}`; 5.44 s of reply audio, transcript "Hey there! Nice to hear from you. I'm all set up and ready to go." |
| 20:52:12 | realtime `model=sense-latest:bf16` | upgrade accepted; `session.created`, `session.dialing {"model": "sense-latest:bf16"}`, `session.media`, `conversation.created`; then nothing: no commit, transcript or audio in 27 s |

## 9. Appendix: individual models (out of scope for launch)

Kept for reference. None of this blocks the launch (§0).

Prod `GET /v1/models` at 18:53Z listed:
- `parakeet-tdt-0.6b-v3:bf16` (`ready: false`, 0 runtimes);
- `qwen3-tts-1.7b-base:bf16` and `qwen3.8-27b:nvfp4` (`ready: true`, 1 runtime each);
- `sense-latest:bf16` (`ready: true`, 2 runtimes).

Measured on 2026-12-14:
- **STT:** no model returned a transcript.
  - `nemotron-3.5-asr:fp16` returned 404 `model_not_found` (batch) and HTTP 404 (realtime).
  - `parakeet-tdt-0.6b-v3:bf16` returned 503 `model_not_serving` (batch) and `queue_timeout` after 30.7 s (realtime).
- **TTS:**
  - `qwen3-tts-customvoice:bf16`, the default in all three packages, is not served (404).
  - `qwen3-tts-1.7b-base:bf16` refuses any request carrying `voice` (400 "its voice is fixed at deploy time"). Without `voice`, it answered in 1.3–1.8 s warm.
- **Chat:** `qwen3.8-27b:nvfp4` streamed with TTFT 0.20–0.64 s warm and a separate `reasoning_content`; tool calls worked. Its first content delta starts with `"\n\n"`. A system-only request returns a misleading streamed `server_error` "model is overloaded".
- **`sense-latest:bf16`** answers chat by echoing the prompt.
- **Cold starts (scale-to-zero after ~7 min idle):**
  - qwen3.8: first 200 after 745 s.
  - TTS base: about 4.5 min once and about 20 min once (19:13–19:33Z). `UrunTTSService` gave up after 349 s.
  - parakeet: never in more than 15 min.
- **Package findings:**
  - pipecat-ai 1.11's TTS stop-frame timeout (3 s) misreports slow TTS as "no audio".
  - agents-js's default `timeoutMs` (10 s) is shorter than cold TTS.
- Earlier runs of standalone chat and TTS snippets (stock `OpenAILLMService`, `UrunLLMService`, `UrunTTSService`, LiveKit `openai.LLM` and `openai.TTS`) all passed when warm at 19:33–19:34Z, and failed with 503 `model_warming` or timeouts while a model was cold. Scripts: `t2_lanes.py`, `t9_stt.py`, `t10_prfaq_pc.py`, `t10_prfaq_lk.py`.

The fix and default PRs for these models (urun-pipecat#26/#27, urun-livekit#19, urun-ts#926/#927) are closed (§4).
