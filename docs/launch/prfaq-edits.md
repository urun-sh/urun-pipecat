# PRFAQ edits: Voice agents in Pipecat and LiveKit (launch 2026-12-17)

These are line edits to the PRFAQ text of 2026-12-14 (74 lines). Line numbers are from that text. Each edit is evidence-backed: see
[`launch-readiness-2026-12-17.md`](launch-readiness-2026-12-17.md) for the
runs.

**Model rule.** Every model id below is one that `GET https://inference.urun.sh/v1/models`
returned on 2026-12-14, or the `voice-agent` realtime session, which answered
live. This follows the plan where prod keeps serving what it serves today.

**Swap-back.** If Runtime Eng serves `nemotron-3.5-asr:fp16` and
`qwen3-tts-customvoice:bf16` on prod before the Wed 2026-12-16 12:00Z call,
keep the original snippet lines L26–L30 and L46–L49 (skip E5, E8 and E9), and
use those two ids in the E11 table. Apply the other edits as written. Then
re-run both snippets live, because on 2026-12-14 their models were refused
with WS 404 (nemotron) and HTTP 404 `model_not_found` (customvoice).

**Hard blocker.** On 2026-12-14, prod returned **no transcripts from any STT
model**:
- `nemotron-3.5-asr:fp16` → WS 404.
- `parakeet-tdt-0.6b-v3:bf16` → `session.queued`, then `queue_timeout` after
  about 31 s, because the pool has no replicas.

Any line that promises transcription (L12, L14, L23, L33, L46) is false until
one STT model serves.

---

### E1: L7, dates

Old:
> PRFAQ | Drafted November 25, 2026 | Target: December 3, 2026

New:
> PRFAQ | Drafted November 25, 2026 | Updated December 14, 2026 | Target: December 17, 2026

### E2: L12, date and LiveKit deliverable

Old:
> December 3, 2026 — Python developers can now use uRun for speech recognition, chat, or speech generation in the voice agents they already run. Today uRun released `urun-pipecat`, a package for existing Pipecat pipelines, and a reference worker for LiveKit rooms. Developers can switch one model at a time and keep their existing tools and conversation logic.

New:
> December 17, 2026 — Python developers can now use uRun for speech recognition, chat, or speech generation in the voice agents they already run. Today uRun released two packages on PyPI: `urun-pipecat` for existing Pipecat pipelines and `urun-livekit` for LiveKit Agents workers. Developers can switch one model at a time and keep their existing tools and conversation logic.

`urun-livekit` 0.1.1 is on PyPI; 0.1.2 failed to publish. "Reference worker" now refers to `urun-livekit` plus its `native_room` example.

### E3: L16, starting point

Old:
> Start with a Pipecat example or the LiveKit reference worker. Both use your uRun API key for inference. No OpenAI key is required.

New:
> Start with `pip install urun-pipecat` or `pip install urun-livekit` and the example each package ships. Both use your uRun API key for inference. No OpenAI key is required.

### E4: new sentence after L16 (Python floor)

Add:
> `urun-pipecat` needs Python 3.11 or newer; `urun-livekit` needs Python 3.12 or newer.

Evidence: T1. On Python 3.10, both packages refuse to install; on 3.11, `urun-livekit` refuses.

### E5: L26–L30, Pipecat snippet A (models prod serves)

Old:
```
stt = UrunSTTService()
llm = UrunLLMService(settings=UrunLLMService.Settings(model="qwen3.8-27b:nvfp4"))
tts = UrunTTSService()
```

New:
```
stt = UrunSTTService(settings=UrunSTTService.Settings(model="parakeet-tdt-0.6b-v3:bf16"))
llm = UrunLLMService(settings=UrunLLMService.Settings(model="qwen3.8-27b:nvfp4"))
tts = UrunTTSService(settings=UrunTTSService.Settings(model="qwen3-tts-1.7b-base:bf16", voice=None))
```

Why:
- The 0.1.2 defaults are `nemotron-3.5-asr:fp16` and `qwen3-tts-customvoice:bf16`, and prod refuses both.
- `qwen3-tts-1.7b-base:bf16` answers 400 "this model does not accept a per-request voice" to any voice.
- `voice=None` needs urun-pipecat#26, which is merge-ready but unreleased, plus a 0.1.3 release.
- In 0.1.2, `voice=None` fails client-side. If 0.1.3 does not ship by launch, drop the `tts` line and say "keep your current TTS".

Status: this exact text constructs on fix + fallback code. Live: LLM PASS, TTS (base, no voice) PASS. STT is BLOCKED (no parakeet replicas).

### E6: L33, LiveKit lead-in

Old:
> 3. What do I change in LiveKit? In an existing worker entrypoint, the smallest change is the `stt` argument. Keep your current LLM and voice if you only want to try transcription. The reference worker uses uRun for all three:

New:
> 3. What do I change in LiveKit? Install `urun-livekit` (it pins `livekit-agents==1.8.13`). In an existing worker entrypoint, the smallest change is the `stt` argument. Keep your current LLM and voice if you only want to try transcription. To use uRun for all three:

### E7: L39, import comment

Old:
```
from urun_livekit import STT  # supplied by the reference worker checkout
```

New:
```
from urun_livekit import STT  # pip install urun-livekit
```

### E8: L46, STT model

Old:
```
    stt=STT(model="nemotron-3.5-asr:fp16", **hub),
```

New:
```
    stt=STT(model="parakeet-tdt-0.6b-v3:bf16", **hub),
```

### E9: L48–L49, TTS model and voice

Old:
```
    tts=openai.TTS(model="qwen3-tts-customvoice:bf16", voice="Ryan",
                   response_format="pcm", sample_rate=24000, **hub),
```

New:
```
    tts=openai.TTS(model="qwen3-tts-1.7b-base:bf16", voice=NOT_GIVEN,  # voice is fixed by the model
                   response_format="pcm", sample_rate=24000, **hub),
```

and add `from openai import NOT_GIVEN` after L38.

Why: `openai.TTS` always sends a `voice` (default `ash`), and the base model refuses any voice with a 400. Passing `NOT_GIVEN` makes the OpenAI client omit the field.

Live on livekit-agents 1.8.13:

| Voice argument | Result |
|---|---|
| `voice=NOT_GIVEN` | 2.25 s audio in 3.0 s |
| `voice="Ryan"` | 400 |
| customvoice, verbatim | 404 |

The full edited snippet constructs. `TurnHandlingOptions` (L37/L45) exists in 1.8.13: keep it.

### E10: L53, add the join command

Old:
> … A participant joins using a LiveKit room token.

New:
> … A participant joins using a LiveKit room token; for local testing, `urun_livekit.room_token(room, identity)` mints one.

`room_token` is in 0.1.2 only. If 0.1.2 is not on PyPI by launch, drop this clause.

### E11: L57, fill the models table

Replace the empty table with:

| Speech to speech | LLMs | STT | TTS |
|---|---|---|---|
| `voice-agent` (realtime session: `wss://inference.urun.sh/v1/realtime?model=voice-agent`) | `qwen3.8-27b:nvfp4`: 262,144-token context, reasoning, tool calls | `parakeet-tdt-0.6b-v3:bf16` | `qwen3-tts-1.7b-base:bf16`: one fixed voice; send no `voice` |

Notes:
- `voice-agent` is not returned by `/v1/models`. Either list it there or say so next to the table; otherwise the "Use `GET /v1/models`" sentence contradicts the table.
- Leave out `sense-latest:bf16`: it is listed, but a chat request returns the prompt text, so it is not a voice-agent model.
- The STT cell is valid only once parakeet has serving replicas.

### E12: L63, start point

Old:
> 8. Where do I start or send feedback? At release, use the tested Pipecat package example or the pinned LiveKit worker checkout. Send feedback through the uRun console.

New:
> 8. Where do I start or send feedback? At release, install `urun-pipecat` or `urun-livekit` from PyPI and run the example each README starts with. Send feedback through the uRun console.

### E13: L68, what is proven

Old:
> What is proven as of November 25? The Pipecat services and examples are on main; its release-candidate proof is still in progress. For LiveKit, 24 CPU tests passed …

New:
> What is proven as of December 14 (published packages, clean installs in uRun sandboxes, against prod with a normal key)?
> - urun-pipecat 0.1.2 installs on Python 3.11–3.13 with pipecat-ai 1.11.0, 1.17.0 and 1.18.0.
> - Qwen3.8 streams through `UrunLLMService` and through stock `OpenAILLMService`, with reasoning kept separate from spoken text. It streamed a `get_weather` tool call and answered the tool result on the next request.
> - The `voice-agent` realtime session answered in Pipecat and in a LiveKit room. In the room, urun-livekit 0.1.1 ran its native-room worker against a local LiveKit server and produced 33 s of agent audio.
> - TTS works only with `qwen3-tts-1.7b-base:bf16` and no voice.
> - No STT model produced a transcript on prod, so no cascaded conversation (STT → LLM → TTS) has been heard in either framework.
> - urun-livekit's suite passes on livekit-agents 1.8.13, the pinned version. On 1.9.2 two retry tests fail.
> - Interruption cutoff at the receiver was not measured.

### E14: L70, one more prerequisite

Append:
> Confirm `GET /v1/models` on prod shows `ready: true` for the STT and TTS models the docs name, and that a pool which scaled to zero answers the first request within the SDK timeouts. On December 14, Qwen3.8's first answer after scale-to-zero took 745 s.

### E15: L74, remove the internal tracking line

Delete:
> Where is delivery tracked? Pipecat December release · LiveKit December room spike · LiveKit worker API specification.

These are internal tracker names with no public meaning.

### Not in the PRFAQ, keep it that way

`@urun-sh/agents-js` (LiveKit agents-js) is not on npm (`npm view` → E404), so the PRFAQ must not mention a JavaScript package.
