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

PRFAQ line edits: [`prfaq-edits.md`](prfaq-edits.md).

---

## 0. LAUNCH BLOCKER: prod serves no STT

No speech-to-text model on prod returns a transcript. Every cascaded example (STT → LLM → TTS) in both frameworks, and every PRFAQ promise of "uRun transcription", fails today.

Exact calls, 2026-12-14, sandbox `s7e…`, script `t9_stt.py`. Audio is 4.24 s of 24 kHz mono PCM16 speech.

```
18:53:27Z GET  /v1/models  parakeet-tdt-0.6b-v3:bf16  {"ready": false, "ready_runtimes": 0}
18:53:27Z GET  /v1/models  qwen3-tts-1.7b-base:bf16   {"ready": true,  "ready_runtimes": 1}
18:53:27Z GET  /v1/models  qwen3.8-27b:nvfp4          {"ready": true,  "ready_runtimes": 1}
18:53:27Z GET  /v1/models  sense-latest:bf16          {"ready": true,  "ready_runtimes": 2}
          (nemotron-3.5-asr:fp16 is not listed)

18:53:27Z POST /v1/audio/transcriptions model=nemotron-3.5-asr:fp16
          -> 404 {"type":"invalid_request_error","code":"model_not_found",
                  "message":"The model 'nemotron-3.5-asr:fp16' does not exist or you do not have access to it."}
18:53:27Z WS   wss://inference.urun.sh/v1/realtime?intent=transcription&model=nemotron-3.5-asr%3Afp16
          -> server rejected WebSocket connection: HTTP 404 (0.1 s)
18:53:28Z POST /v1/audio/transcriptions model=parakeet-tdt-0.6b-v3:bf16
          -> 503 {"type":"model_unavailable","code":"model_not_serving",
                  "message":"the model is not being served right now"}
18:53:58Z WS   wss://inference.urun.sh/v1/realtime?intent=transcription&model=parakeet-tdt-0.6b-v3%3Abf16
          -> session.queued, session.queued, error after 30.7 s:
             {"type":"server_error","code":"queue_timeout",
              "message":"the request timed out waiting for a member to serve it"}
```

The same results hold through the packages:
- urun-pipecat 0.1.2's README recorded example, with defaults: `RuntimeError: … Error connecting to OpenAI Realtime STT: server rejected WebSocket connection: HTTP 404`.
- With the fallback defaults (parakeet, urun-pipecat#27): no transcript arrives. The pipeline then runs the LLM on an empty user turn, and fails as described in §2, item 4.

Status:
- Runtime Eng's primary plan is to serve `nemotron-3.5-asr:fp16` and `qwen3-tts-customvoice:bf16` on prod by Tue 2026-12-15 20:00Z.
- Fallback: the parakeet/base-TTS default switches are open as draft PRs (urun-pipecat#27, urun-livekit#19, urun-ts#927). Parakeet itself still needs serving replicas.
- Final call: Wed 2026-12-16 12:00Z.

TTS has the same gap in a smaller form. `qwen3-tts-customvoice:bf16`, the default in all three packages, is not served (404 `model_not_found`). The only TTS model, `qwen3-tts-1.7b-base:bf16`, refuses any request carrying `voice` (400 "this model does not accept a per-request voice; its voice is fixed at deploy time"). Before urun-pipecat#26 and urun-ts#926, neither package could omit `voice`.

## 1. Blockers and owners

| # | Blocker | Evidence | Owner | Path |
|---|---|---|---|---|
| B1 | No STT on prod | §0 | Runtime Eng | Serve nemotron by Tue 20:00Z, or parakeet replicas plus the draft PRs |
| B2 | Default TTS model not served; base model refuses `voice` | §0, T2 | Runtime Eng; package fix in urun-pipecat#26 / urun-ts#926 | Serve customvoice, or ship #26 as 0.1.3 and the fallback defaults |
| B3 | Scale-to-zero cold start beyond every SDK timeout | §4 | Runtime Eng | Keep a minimum of one replica for launch models from Wed until after launch |
| B4 | `urun-livekit` 0.1.2 failed to publish (trusted-publisher error on the tag run); PyPI has 0.1.1 | `pip index versions urun-livekit` → 0.1.1 | Repo admin | Fix the PyPI trusted publisher, re-run the tag workflow (a human publishing action) |
| B5 | `@urun-sh/agents-js` is not on npm | `npm view @urun-sh/agents-js` → E404 | Repo admin | Needs an npm publisher and a workflow edit; until then the PRFAQ must not mention JS |
| B6 | All CI calls reusable workflows in a private repo (`urun-sh/dagger-pipeline`) | `.github/workflows/{pr,main,tag}.yml` | Repo admin | Must be resolved before any visibility flip, or the required check `pipeline / gate` and tag publishing stop working |
| B7 | README links to the private `urun-sh/examples` repository (rtvi-voice-client) | urun-pipecat README L297, L320 | Repo admin | Publish that repo or drop the links |
| B8 | macOS install and import unverified | T1 | Anyone with a Mac (about 10 min) | `uv venv --python 3.12 && uv pip install urun-pipecat urun-livekit` and import both; record the result here |

## 2. Findings that are not blockers

1. **livekit-agents 1.9.2** (current minor): urun-livekit's suite has 2 failures, the same on 0.1.1 and main:
   - `test_retry_after_failure_before_ack_re_delivers_held_audio`
   - `test_idle_drop_between_turns_retries_without_losing_the_next_turn`

   Both raise `APIConnectionError: uRun realtime session closed unexpectedly`. The package pins `livekit-agents==1.8.13`, so installs are unaffected. Fix before widening the pin.
2. **pipecat-ai 1.11.0 floor with live TTS.** The 1.11 TTS context has a 3 s stop-frame timeout (`stop_frame_timeout_s=3.0`). When time to first byte exceeds it, the context reports "completed with no audio" even though audio arrives. After three in a row (`max_consecutive_zero_audio_contexts=3`) the service is unusable. Today's TTS time to first byte is 1.3–20 s. 1.18.0 is fine.
3. **agents-js default `timeoutMs` 10000** is shorter than today's TTS wall time (15–26 s per utterance on first calls), so the first attempts time out.
4. **A system-only chat request returns a misleading error.** Pipecat sends one when a user turn is empty. The response is a streamed `server_error` "the model is overloaded right now; retry shortly", while the same request with a user message streams normally (18:52Z, curl). Expected a 400, not an overload. This is a Runtime Eng item.
5. **`sense-latest:bf16`** is listed with `ready: true` but answers a chat request by echoing the prompt. Keep it out of voice-agent docs.
6. **`voice-agent`** (the realtime speech-to-speech session) works but is not in `GET /v1/models`, which contradicts the PRFAQ's "use `GET /v1/models` to check".
7. **Rate limiting:** a 40-request burst returned 40× 200, with no 429 and no `ratelimit` headers. The "rate limit" error path could not be exercised.
8. **Stock `OpenAILLMService`** against Qwen3.8 drops reasoning (correct), but the first content delta starts with `"\n\n"`. TTS may speak a short pause.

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
| @urun-sh/agents-js, npm | FAIL | `npm error code E404` (B5) |
| macOS (any) | NOT RUN | uRun sandboxes are linux only, and no macOS host was available. Both wheels are pure Python (`py3-none-any`), but their framework dependencies ship native wheels, so macOS needs one run on real hardware before the docs claim it. |

The coverage target was py3.10–3.13. The README floors (3.11 / 3.12) are deliberate; the docs must state them (PRFAQ edit E4).

### T2: model lanes on prod (raw HTTP/WS)

Sandbox `s7e…`, `t2_lanes.py`.

| Line | Result | Evidence |
|---|---|---|
| `GET /v1/models` | PASS | 4 models (see §0); 172–243 ms |
| Chat `qwen3.8-27b:nvfp4`, streaming | PASS | TTFT 0.20 s, total 0.48 s once warm; `reasoning_content` separate from `content` |
| Chat tool call | PASS | streamed `get_weather {"city":"Paris"}`; next request with the tool result answered |
| TTS `qwen3-tts-customvoice:bf16` | FAIL | 404 `model_not_found` (B2) |
| TTS `qwen3-tts-1.7b-base:bf16` with voice | FAIL | 400 "does not accept a per-request voice" |
| TTS `qwen3-tts-1.7b-base:bf16` without voice | PASS | TTFB 5.35 s, 4.24 s of audio |
| STT nemotron / parakeet | FAIL | §0 (B1) |
| Realtime `voice-agent` (raw WS) | PASS | 6.24 s reply; first audio 0.72 s after end of speech; transcript "Hello! Thanks for the launch test…" |

### T3: examples end to end against prod

| Line | Result | Evidence |
|---|---|---|
| Pipecat STT example (`examples.recorded`, defaults, 0.1.2) | FAIL | WS 404 (§0) |
| Pipecat STT example with parakeet (#27) | FAIL | no transcript; see §2, item 4 (18:48Z, 18:49Z) |
| Pipecat LLM: `UrunLLMService` qwen3.8 | PASS | 0.74 s, "Paris…", 161 reasoning chars emitted as thought frames, none spoken |
| Pipecat LLM: stock `OpenAILLMService` + `base_url` | PASS | 0.66 s; reasoning dropped; leading `"\n\n"` (§2, item 8) |
| Pipecat TTS: `UrunTTSService` 0.1.2 defaults | FAIL | customvoice 404 |
| Pipecat TTS: `UrunTTSService(voice=None)` base model (#26) | PASS | 1.84 s and 1.92 s audio, no error frames; `voice="Ryan"` → 400 ErrorFrame |
| Pipecat realtime: `UrunRealtimeVoiceService(model="voice-agent")` | PASS | 7.08 s reply audio, no errors |
| LiveKit realtime: urun-livekit 0.1.1 `native_room` worker + livekit-server dev, scripted participant | PASS | agent joined; 33.36 s of agent audio, 293 voiced 10 ms frames (`s53…`, `t3_lk_participant.py`). The first-audio latency measurement was unreliable and is not reported. |
| LiveKit STT (`urun_livekit.STT`) | BLOCKED (B1) | same lane as §0 |
| LiveKit `openai.LLM` → qwen3.8 | PASS | 2.64 s, "The capital of France is Paris." |
| LiveKit `openai.TTS` customvoice "Ryan" (PRFAQ verbatim) | FAIL | 404 |
| LiveKit `openai.TTS` base "Ryan" | FAIL | 400 fixed voice |
| LiveKit `openai.TTS` base, `voice=openai.NOT_GIVEN` | PASS | 2.25 s audio in 3.0 s |
| agents-js TTS `voice: null` (#926) | PASS | 2.16 s audio in 25.7 s; 2.00 s in 14.9 s (`timeoutMs: 60000`) |
| agents-js TTS default `voice: 'Ryan'` | FAIL | `queue_timeout` (customvoice not served) |

### T4: PRFAQ snippets, verbatim

| Snippet | Construct | Live |
|---|---|---|
| A (Pipecat services, L26–30) on 0.1.2 | PASS | FAIL: defaults refused (B1, B2) |
| B (stock `OpenAILLMService`, L21) | PASS | PASS (T3) |
| C (LiveKit, L36–50) on 0.1.1 + `livekit-agents[openai,silero]==1.8.13` | PASS; `TurnHandlingOptions` exists in 1.8.13 | FAIL: STT 404, TTS 404 |
| A′ (edit E5) | PASS (fix + fallback code) | LLM PASS, TTS PASS, STT BLOCKED |
| C′ (edits E8/E9) | PASS | LLM PASS, TTS PASS, STT BLOCKED |

### T5: framework matrix (current and previous minor)

| Line | Result | Evidence |
|---|---|---|
| pipecat-ai 1.18.0 (current) | PASS | construct; urun-pipecat suite 259 passed, 1 skipped |
| pipecat-ai 1.17.0 (previous minor) | PASS | construct LLM/STT/TTS |
| pipecat-ai 1.11.0 (declared floor) | PASS offline / partial live | suite 259 passed, 1 skipped; live TTS see §2, item 2 |
| livekit-agents 1.9.2 (current) | FAIL (2 tests) | 51 passed / 2 failed on 0.1.1; 71 / 2 on main (§2, item 1); construct PASS |
| livekit-agents 1.8.13 (pinned) | PASS | 53 passed; construct PASS |
| @livekit/agents 1.12.0 (agents-js) | PASS offline | `pnpm typecheck` clean, 54/54 tests, build OK |

### T6: error paths

| Line | Result | Evidence |
|---|---|---|
| Bad key, HTTP | PASS | 401 |
| Bad key, realtime WS | PASS | upgrade refused, HTTP 401 |
| Model not found | PASS | 404 `model_not_found`, clear message |
| Model not serving | PASS (clear) | 503 `model_not_serving` (batch); realtime is `queue_timeout` after ~31 s, which a client cannot tell apart from overload |
| Cold model | PASS (clear) | 503 `model_warming` "the model is starting; retry shortly" after 105 s |
| Rate limit | NOT REPRODUCIBLE | 40-request burst → 40× 200, no 429, no headers |
| Pipecat surfaces errors | PASS | TTS 400 → `ErrorFrame`; STT 404 → fatal pipeline error with the server text |

### T7: latency sanity (prod, warm unless noted)

| Lane | Observed |
|---|---|
| `GET /v1/models` | 172–243 ms |
| qwen3.8 chat TTFT | 0.20–0.64 s; short completions 0.26–0.87 s total (`warm2.py`, 21 probes 18:36–18:50Z) |
| TTS base, short input | 1.28–1.83 s total once warm; 7–20 s in the first five minutes after warm-up |
| TTS base, 4.24 s utterance | TTFB 5.35 s |
| `voice-agent` realtime | first audio 0.72 s after end of speech |
| STT | none (B1) |
| Cold start, qwen3.8 | first 200 after **745 s** (7 attempts) |
| Cold start, TTS base | 503 `model_warming` at 105 s; first 200 about 4.5 min after the first request |
| Cold start, parakeet | never (0 replicas; probed for >15 min) |
| Scale-down | qwen3.8, TTS and parakeet all `ready:false, ready_runtimes:0` by 18:34Z after ~7 min idle |

### T8: docs links

| Link | Result |
|---|---|
| `docs.pipecat.ai/client-sdk/introduction` | 404 → fixed to `/client/introduction` in urun-pipecat#25 |
| README relative links on PyPI | broken → absolute GitHub URLs in urun-pipecat#25 |
| `github.com/urun-sh/urun-pipecat`, `urun-livekit` links | 404 while the repos are private (resolve on flip) |
| `github.com/urun-sh/examples` | private repo (B7) |
| urun-livekit 0.1.1 PyPI README | documents `lk token create`; main documents the 0.1.2 `token` command (resolves when 0.1.2 publishes) |
| All other external links (console, docs.urun.sh, livekit, astral, pypi, sense-sdk) | 200 |

## 4. PRs opened from this test plan

| PR | Kind | State at writing |
|---|---|---|
| urun-sh/urun-pipecat#25 | OSS readiness: PyPI README, links, internal refs, CODEOWNERS | CLEAN |
| urun-sh/urun-pipecat#26 | Bug fix: `voice=None` omits the field for fixed-voice TTS | CLEAN |
| urun-sh/urun-pipecat#27 | DRAFT fallback: defaults parakeet / base TTS / no voice (stacked on #26) | draft |
| urun-sh/urun-livekit#18 | OSS readiness: gitleaks lane + allowlist, internal comments, CODEOWNERS | CLEAN |
| urun-sh/urun-livekit#19 | DRAFT fallback: STT default parakeet | draft |
| urun-sh/urun-ts#926 | Bug fix: agents-js TTS `voice: null` omits the field | CI running |
| urun-sh/urun-ts#927 | DRAFT fallback: agents-js defaults (depends on #926) | draft |

## 5. OSS readiness

### urun-pipecat

| Item | State |
|---|---|
| LICENSE | BSD-2-Clause, © Urun Platform, Inc. Matches pipecat-ai (BSD-2). OK |
| README | PyPI install, quickstart, model defaults. The stale "not on PyPI yet" text is fixed in #25 |
| CONTRIBUTING / SECURITY.md | present; security contact is the urun.sh/contact page |
| CODEOWNERS | missing → added in #25 (`* @mpups`; replace with a team when one exists) |
| Secret scan, full history | gitleaks: 0 findings |
| Internal refs | removed in #25: an internal planning doc (`docs/upstream/pipecat-community-listing.md`), private-repo mentions in AGENTS.md, a CI comment, and a deploy comment. Remaining: `.github/workflows/*.yml` header comments name an internal design doc. These files are frozen and need a human edit (B6). |
| CI, fork PRs | `pull_request` (not `pull_request_target`); fork PRs get a read-only token and no secrets. `secrets: inherit` and `id-token: write` do not reach forks. All jobs call the private `dagger-pipeline` (B6). |

### urun-livekit

| Item | State |
|---|---|
| LICENSE | **Mismatch flag:** BSD-2-Clause, while upstream livekit-agents is Apache-2.0. Compatible (a permissive license depending on Apache-2.0), but it differs from the ecosystem. Not changed. |
| README / CONTRIBUTING / SECURITY.md | present; SECURITY points to GitHub private reporting (enable it, see checklist) or urun.sh/contact |
| CODEOWNERS | missing → added in #18 |
| Secret scan, full history | gitleaks: 10 hits, all test HS256 fixtures (`env-secret-long-enough-for-hs256`, `arg-secret-long-enough-for-hs256`) in `tests/test_tokens.py`, commits a4cd88c0b8 and 8c67ef9ecd. False positives, allowlisted by exact value in #18's `.gitleaks.toml`; a positive control still fires. |
| Internal refs | CI and deploy comments removed in #18; frozen workflow headers remain (B6) |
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
1. B6: make `pr.yml`, `main.yml` and `tag.yml` work from a public repo. Either publish the reusable workflows or vendor them, and remove the internal-doc header comment (human edit; bots cannot write workflows).
2. Merge urun-pipecat#25 and urun-livekit#18.
3. B7: publish `urun-sh/examples` or remove its two README links.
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
3. Set up the npm publisher (B5).
4. Repeat steps 5–9 above.

## 7. PRFAQ review

See [`prfaq-edits.md`](prfaq-edits.md) for 15 old→new edits (E1–E15). They use only models prod serves today, and include a swap-back rule if Runtime Eng serves nemotron and customvoice by Wed 12:00Z. Summary:
- dates moved to Dec 17;
- "reference worker / checkout" replaced by `pip install urun-livekit`;
- Python floors stated;
- both snippets switched to served models, with `voice=None` / `NOT_GIVEN` for the fixed-voice TTS;
- the models table filled from `/v1/models`, plus `voice-agent`;
- "what is proven" rewritten from §3;
- a cold-start readiness gate added;
- the internal tracking line deleted;
- no JavaScript mention while agents-js is not on npm.
