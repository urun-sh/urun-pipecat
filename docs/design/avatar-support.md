# Design: talking-avatar support for Pipecat and LiveKit Agents

Status: proposal, awaiting approval. Planning only; nothing here is built.

## Decision summary

1. **Build option (a): an audio-driven avatar.** The framework keeps its own
   STT, LLM and TTS. Its TTS audio drives uRun's Realita model in `refa2v` mode,
   which returns lip-synced video with that same audio. This is the pattern
   every hosted avatar vendor uses in both frameworks (Simli, Tavus, HeyGen,
   Anam, Bey, bitHuman), so the adapters stay thin and follow existing
   conventions.
2. **Python first, adapter in the worker.** Ship
   `urun_livekit.avatar.AvatarSession` and `urun_pipecat.UrunAvatarVideoService`.
   Both receive the avatar's media in the agent process and republish it there.
   This needs no new hosted service and no customer LiveKit credentials on
   uRun's side.
3. **Use one shared Python media leg.** It is a receive-only client of the uRun
   SFU (H.264 + Opus) and is the largest new component. Both Python adapters
   use it.
4. **Then a hosted bridge for agents-js.** A uRun service joins the customer's
   LiveKit room, the way Tavus and Anam do, and runs the same Python code. The
   JS plugin then stays thin, with no H.264 decoder in Node.
5. **Expect these costs:** about **+1.3 s** of added reply latency on average
   (range 0.9–1.7 s) [INFERENCE, measured in phase 0], and **8 RTX PRO 6000
   GPUs held for each connected avatar session**. Mark must accept both or
   choose otherwise (Open questions 1–2).

Next action: Mark answers the open questions, then phase 0 runs (about 3 h,
one worker).

## 1. How each framework does avatars today

### LiveKit Agents (Python 1.8.13 pinned by urun-livekit; 1.9.x current)

The module is `livekit.agents.voice.avatar`. Its API is identical in 1.8.13 and
1.9.2.

| Interface | Contract |
| --- | --- |
| `AvatarSession` (ABC) | Abstract `avatar_identity`. `provider`. `start(agent_session, room)` wires metrics and waits for the participant. `wait_for_join(timeout=30)`. `aclose()` removes the avatar participant. |
| `DataStreamAudioOutput(room, destination_identity, sample_rate, wait_remote_track, clear_buffer_timeout=2.0)` | The agent's audio goes to another participant: PCM is sent as a byte stream on topic `lk.audio_stream`. Interrupts use the RPC `lk.clear_buffer`. Playback is reported back with the RPCs `lk.playback_started` and `lk.playback_finished(position, interrupted)`. |
| `DataStreamAudioReceiver` | The avatar side of the same protocol. |
| `QueueAudioOutput` | An in-process audio tail for local avatars. |
| `VideoGenerator` (ABC) | `push_audio(frame \| AudioSegmentEnd)`, `clear_buffer()`, async-iterates `VideoFrame \| AudioFrame \| AudioSegmentEnd`. |
| `AvatarRunner(room, audio_recv, video_gen, options=AvatarOptions(w, h, fps, sample_rate, channels))` | Publishes the generator's audio and video through `rtc.AVSynchronizer`. It also reports playback start and finish to the receiver. Its default queue is 100 ms. |

Two plugin shapes exist:

- **Hosted participant** (Tavus, Anam, Bey, Hedra, LemonSlice):
  1. `start()` mints a token with `job_ctx.create_participant_token(kind="agent", attributes={ATTRIBUTE_PUBLISH_ON_BEHALF: <agent identity>})`.
  2. It calls the vendor API with the LiveKit URL and that token. The vendor
     joins the room.
  3. It calls `agent_session.output.replace_audio_tail(DataStreamAudioOutput(..., sample_rate=24000, wait_remote_track=KIND_VIDEO))`.
- **Local runner** (bitHuman local mode): `replace_audio_tail(QueueAudioOutput())`
  plus an in-process `AvatarRunner` that publishes from the agent's own
  participant.

agents-js (`@livekit/agents` 1.12) exports only `AvatarSession`,
`DataStreamAudioOutput` and `QueueAudioOutput`. It has no `AvatarRunner` or
receiver, so every JS avatar plugin is a hosted participant. uRun's agents-js
adapters live in `@urun-sh/agents-js`. That package currently provides a
realtime model, STT and TTS, with peer dependency `@livekit/agents ^1.11`.

### Pipecat (floor 1.11, current 1.18)

An avatar is an `AIService` placed after TTS. The pattern is
`SimliVideoService` (`pipecat/services/simli/video.py`), and `HeyGenVideoService`
is the same shape:

1. It consumes `TTSAudioRawFrame` / `SpeechOutputAudioRawFrame`, resamples, and
   sends the audio to the vendor.
2. It swallows the bot audio, so the transport plays the avatar's copy instead.
3. It pushes back `OutputImageRawFrame` (RGB, with pts) plus the avatar's audio
   as `TTSAudioRawFrame`.
4. On `InterruptionFrame` it clears the vendor's buffer.

The output transport needs `video_out_enabled=True` and a frame size. This works
with every Pipecat transport (Daily, LiveKit, SmallWebRTC, WebSocket). Tavus,
HeyGen and LemonSlice also ship transports in which the vendor joins a Daily
room itself. All the frame types above exist at the 1.11 floor.

## 2. What uRun has

### Models

| App / pool | What it does | Shape per session | Fit |
| --- | --- | --- | --- |
| **Realita** (`sensenova-realita-v1:fp8`, pool `realita-realtime`) | MiniMax-H3 fine-tune on LightX2V, causal, FP8. Modes: `ref2va` (image + prompt → video + its own speech); **`refa2v` (image + prompt + caller audio → lip-synced video, with that audio played back with it)**; `refa2va` (cloned voice). | `rtx6000:8`, Ulysses sequence parallel, one caller per member. Vendor figure: 24.8–25.3 fps at 768p on 8 GPUs. Prod pool: 2 members per region. | **Primary.** `refa2v` is exactly the audio-driven avatar contract. |
| ltx-realtime (`ltx-realtime:nvfp4`) | LTX-2.5 22B, prompt-steered 121-frame (5 s) clips plus a 65-frame `loop` idle. Generates its own audio. | `rtx6000:2` | No audio-driven mode and multi-second steer latency. Loose-sync avatar only. |
| liveavatar | Wan2.2-S2V-14B + LiveAvatar LoRA, mic audio in. | `b200:4` | Legacy: ~2.2 s per 48-frame rev, 30 s cold start. At most a fallback engine. |
| qwen-avatar | LLM + LTX "mouth" in one function, `SAY:` / `DO:` contract. | `rtx6000:2` | Never booted. Precedent for option (b). |

Realita mechanics that set latency, interruption and cost (`backend/app.py`,
`backend/realita_runtime/{controls,engine}.py`):

- **Chunk grid.** Chunks are 17 frames at 24 fps, so **708.3 ms each**. Chunk
  *k* starts at *k*·708.3 ms on the run clock.
- **Streaming director.** `DirectionQueue` is a plan-ahead queue. Directions
  switch only at a chunk boundary, before that chunk's denoise. `replace: true`
  drops not-yet-started entries and cuts the entry in force at the next
  boundary. The next direction's text is encoded one chunk early.
- **Driving audio (`refa2v`).**
  - `_LiveDrivingAudio` is a growing buffer with a 15 s causal encoder window.
  - Each chunk takes its slice at the boundary. **Generation never waits:**
    missing audio is padded with silence, and later audio is appended after
    the padding.
  - Audio fed ahead of time waits in the buffer, so a TTS faster than realtime
    is fine.
  - **No call drops audio that is buffered but not yet consumed.** The member
    accepts only `session.update`, `input_stream.append` on `direction`, and
    `session.reset_context`. A new run starts a new KV cache, which is too heavy
    for a barge-in.
- **Egress.**
  - The member holds no media buffer and paces nothing. A chunk's frames leave
    after the next chunk's first denoise step (`decode_lag` 0; each extra step
    is about 130 ms).
  - Media is H.264 + Opus, with pts counted in 48 kHz samples.
  - The member runs continuously while a client is attached, listening
    included. It ends 10 s after the last client leaves.

### Hub realtime API

- **Session flow.** `/v1/realtime` is an OpenAI-GA WebSocket. It emits
  `session.created` → `session.dialing` → `session.media {sfu: {url, token, gen, room, expires_at, viewer_token?}}`
  → `session.updated` → `session.ready`.
- **Generic escape hatch.** A member advertises `realtime_session`, and the
  adapter accepts exactly what it declares:
  - `session.update` `session.params` merges (RFC 7396) and is validated
    against `params_schema`, or refused with `invalid_value`.
  - `input_stream.append {stream, t, events}` is validated against the stream's
    `events_schema`.
  - `session.reset_context`.
  - **A new member control needs no hub change**, provided it is declared in
    the schema.
- **Driving audio.** On a duplex engine (`realtime_turns: "engine"`),
  `input_audio_buffer.append` is forwarded live to the member's inbound audio.
  `input_audio_buffer.clear` cannot retract audio that was already forwarded.
- **No member → client event lane.** The escape hatch is client → member only.
  A member cannot tell a WebSocket client "sample N played" today.
- **Media path.**
  - Video reaches clients only through the SFU room join (`session.media`
    grant). That join uses QUIC/WebTransport with WebCodecs where available
    and falls back to WebRTC.
  - QUIC is opt-in on calls via `?transport=quic`, with a 300 s token that is
    refreshed by `POST /v1/realtime/calls/<id>/media`.
  - The OpenAI WebRTC SDP path (`/v1/realtime/calls`) carries audio and the
    events channel only, with **no video m-line**.
- **Clients.** Viewer-leg clients exist only in TypeScript (`@urun-sh/core`
  `attachGrant`; headless Node via werift, proven by urun-live's LTX tap).
  urun-python has the SFU signaling dialect, aiortc H.264 depayload and PyAV,
  but only on the member (egress) side. **No Python client can receive SFU
  video.**
- **40 ms rule.** The SFU paces each viewer on one session clock:
  `slot = anchor + media_ms + D`, with D (jitter only) capped at 40 ms and
  backlog beyond D + 40 ms pulled in by dropping. **Any bridge we add must not
  hold a standing buffer above 40 ms.** In particular, `AvatarRunner`'s 100 ms
  default queue must be lowered.

### Prior art in uRun

urun-live already runs an agent-driven avatar:

- A Node tap dials `ltx-realtime` over `/v1/realtime`, joins the SFU as a
  viewer, passes H.264 through and decodes Opus.
- A director turns the voice agent's lines into prompts.
- Lips are not synced to the agent's voice, which stays the call audio.
- It also gives a browser a play-only viewer token to watch the uRun room
  directly.

## 3. Options

Latency is measured from the end of user speech to the first visible and
audible reply.

These symbols are shared by all options:

- **E**: framework endpointing.
- **S**: STT final.
- **L**: LLM time to first sentence.
- **T**: TTS first audio.
- **B**: wait for the next chunk boundary, U(0, 708) ms with a mean of 354.
- **G**: one chunk's generation, about 708 ms. This holds by construction,
  since the member runs at realtime.
- **H**: hand-off of one denoise step, about 130 ms.
- **P**: SFU pacer, ≤ 40 ms.
- **N**: network plus the adapter's decode and re-encode, 50–150 ms
  [INFERENCE].

**Audio is delayed together with the video.** Realita returns the driving
audio welded to its frames, and that copy is the one the user hears.

### (a) Audio-driven avatar plugin: framework TTS → Realita `refa2v` (recommended)

- **API shape.**
  - LiveKit: `avatar = urun_livekit.avatar.AvatarSession(reference_image=..., prompt=...)`,
    then `await avatar.start(session, room=ctx.room)`.
  - Pipecat: `UrunAvatarVideoService(reference_image=..., prompt=...)` placed
    after the TTS.
  - Both map to:
    1. `session.update` with `params {mode: "refa2v", reference_image, global_prompt, resolution}`.
    2. Driving audio via `input_audio_buffer.append`.
    3. Optional gestures via the `direction` stream (`speech: "silent"` entries
       with `action`).
- **Transport.**
  - Phase 1 (in-worker): adapter → hub WebSocket carries control and driving
    audio. Member → SFU → **Python viewer leg** in the worker → decode →
    `AvatarRunner` (LiveKit) or `OutputImageRawFrame` + audio (Pipecat).
  - Phase 2 (hosted): the same leg runs in a uRun bridge that joins the
    customer's room as a `publish_on_behalf` participant. It receives audio
    over the `lk.audio_stream` DataStream protocol.
- **Latency.** E + S + L + T + **(B + G + H + P + N ≈ 0.9–1.7 s, mean ~1.3 s)**
  [INFERENCE]. Only the bracketed part is the avatar's cost. 768p versus 544p
  does not change it, because the chunk period is fixed.
- **Interruption.**
  1. The framework clears: LiveKit `clear_buffer()`, Pipecat `InterruptionFrame`.
  2. The adapter mutes its local audio at once (≤ 40 ms queue) and sends a new
     Realita control, `input_stream.append` `driving` `{"clear": true}`. The
     member drops all samples it has not consumed.
  3. Chunks already taken still render: up to one chunk plus a hand-off, about
     0.85 s, of lip motion without sound.
  4. Then the avatar returns to rest-on-silence.
  5. Playback position is first estimated from audio played (LiveKit does the
     same in `DataStreamAudioOutput`). It becomes exact once the member can
     echo marks (phase 2).
- **GPU cost.** 8× RTX PRO 6000 (a whole x8 node) for the entire connected
  time, plus the customer's own STT/LLM/TTS. The bridge or worker CPU is about
  1–2 cores per session for H.264 decode and re-encode [INFERENCE].
- **Build where.** See the phased plan. Realita gets a `driving` clear (and
  later marks). A new Python viewer leg. Two Python adapters. Later a hosted
  bridge, a JS plugin, and a hub member → client event lane.

### (b) uRun speech-to-speech + avatar end to end

- **API shape.** One uRun session runs ears, brain, voice and face. The s2s
  pool's output audio is routed into a Realita `refa2v` member on the server.
  The framework is only transport: a LiveKit participant or an RTVI client.
  It has no `AgentSession` and no Pipecat graph doing work.
- **Transport.** The user's mic goes to uRun, and A/V comes back from uRun. In
  LiveKit this needs the hosted bridge, which subscribes to the user's track.
- **Latency.** Server VAD + s2s first audio + (B + G + H + P), saving the
  framework's network hops (~100–300 ms) [INFERENCE].
- **Interruption.** The best of all options. s2s barge-in clears driving audio
  inside uRun, with no client round trip. The residual is the same as (a).
- **GPU cost.** An s2s seat plus 8× RTX PRO 6000.
- **Build where.**
  - Hub/SFU: cross-session media routing (s2s output producer → Realita
    inbound). This is new SFU work of a few days [INFERENCE].
  - Plus everything in (a) Phase 2 for LiveKit delivery.
- **Why not first.** It does not satisfy the ask: the customer's LLM, tools
  and TTS voice are replaced by the s2s trio. It is a later "hosted avatar
  agent" product.

### (c) Alternatives considered

| Option | Shape | Latency | Interruption | GPU | Verdict |
| --- | --- | --- | --- | --- | --- |
| **(c1) Text-directed Realita (`ref2va` / `refa2va`)**: the LLM's sentences go to `direction` `speak` entries; Realita makes voice and face | Pipecat: a `TTSService` subclass whose `run_tts(text)` yields Realita's audio plus image frames. LiveKit: a TTS plugin plus `AvatarRunner`. | E + S + L(first full sentence) + B + G + H + P + N. This saves T but waits for a whole sentence, so it is roughly equal to (a) [INFERENCE] | `replace: true` with a silent entry cuts at the next boundary; residual ≤ ~1.4 s | 8× RTX PRO 6000; no TTS lane | Cheap add-on once (a)'s media leg exists. Voice is Realita's (or cloned), and word timing is approximate (pacing is 2.5 words/s + 0.5 s). Offer after (a). |
| (c2) Client-direct video: the framework drives over the WebSocket, and the end-user app joins the uRun room with the `session.media` viewer token | No bridge, no decode | Lowest: saves N | As (a) | As (a) | Not a LiveKit/Pipecat avatar: the room has no avatar participant and LiveKit egress does not record it. Keep as a custom-frontend path and use it in phase 0. |
| (c3) LTX loop avatar with loose sync (the urun-live precedent) | Prompt-steered clips; the agent's audio is the call audio | Steer-to-visible was multi-second | `cut` at a clip boundary | 2× RTX PRO 6000 | No lip sync. Rejected for conversation; fine for ambient presence. |
| (c4) liveavatar (Wan-S2V) as the engine for (a) | Same adapter, different model | ~2.2 s per rev | Unknown | 4× B200 | Only if Realita's cost is unacceptable and liveavatar is revived. |
| (c5) Extend `/v1/realtime/calls` WebRTC SDP with a video m-line | Any standard WebRTC stack (aiortc, browser) gets video without the SFU dialect | As (a) | As (a) | As (a) | A valid alternative to the Python viewer leg: it moves the work into hub-sfu and makes OpenAI-style WebRTC clients avatar-capable. Decide in phase 0 (Open question 4). |

## 4. Recommendation and phased plan

Recommend **(a)**. It matches both frameworks' native avatar contracts
(`VideoGenerator` / `AvatarSession`; Simli-shaped `AIService`). It keeps the
customer's LLM, tools and TTS voice. It needs no hub change for phase 1,
because the escape hatch carries the new Realita control. Add **(c1)** as a
cheap follow-on. Keep **(b)** as a separate product decision.

Estimates are active hours for one worker. Workers within a phase run in
parallel, so a phase's wall time is its longest item plus review and merge.

### Phase 0: measure before building (1 worker, ~3 h)

1. Dial `realita-realtime` over `/v1/realtime` from a script with
   `mode: "refa2v"`. Feed a 10 s TTS clip by `input_audio_buffer.append`,
   once unpaced and once paced at realtime. Watch through the existing Node
   viewer tap or a browser viewer (option c2).
2. Record four numbers:
   - append → first audible and visible frame (p50 and p95 over 20 turns);
   - silence → speech onset alignment;
   - the residual after stopping mid-sentence;
   - viewer-leg bitrate at 1344x768 and 960x544.
3. Confirm that the driving audio arrives at 48 kHz on the member's inbound
   path through the WebSocket.
4. Replace the [INFERENCE] figures in this doc with the measured ones.

Acceptance: the latency row is measured, or phase 1 stops with a written
reason.

### Phase 1: Python in-worker avatar (4 workers in parallel, ~1 working day wall)

| Worker | Build | Est. | Acceptance |
| --- | --- | --- | --- |
| W1 Realita app | Declare a `driving` input stream: `{"clear": true}` drops unconsumed `_LiveDrivingAudio` samples and resets `padded`. Optional `{"mark": "<id>"}` records the sample offset for phase 2. | 4 h | Unit test: feed 3 s, clear at 1 s, and the next chunk is silent. Promoted via the app's normal tag flow. |
| W2 Python viewer leg | Receive-only SFU client: attach grant → signaling (`start`/`rtpCapabilities`/`createWebRtcTransport`/`consume`/`resumeConsumer`) → aiortc H.264 + Opus → PyAV decode → async iterator of `(pts, rgb)` and `(pts, pcm48k)`. Jitter ≤ 40 ms. Reconnect via `session.media` refresh. | 8–12 h | Live smoke against `realita-realtime` shows frames with monotonic pts, and decode keeps up at 24 fps on 2 cores. |
| W3 `urun_livekit.avatar` | `AvatarSession` (local mode): dial uRun, `replace_audio_tail(QueueAudioOutput(sample_rate=24000))`, and a `UrunVideoGenerator` that feeds W2 into `AvatarRunner(_queue_size_ms=40)`. `clear_buffer()` sends a W1 clear. Estimated `AudioSegmentEnd`. | 6 h | The native-room example shows a talking avatar, and barge-in stops audio within 100 ms. |
| W4 `urun_pipecat.UrunAvatarVideoService` | Simli-shaped `AIService`: TTS audio is resampled to 24 kHz and sent over the WebSocket. W2 output becomes `OutputImageRawFrame` + `TTSAudioRawFrame`. `InterruptionFrame` sends a W1 clear. | 6 h | Example over SmallWebRTC; offline tests against a fake viewer leg. Floor job (pipecat-ai 1.11) green. |

W3 and W4 code against W2's iterator contract from the start. They test with a
fake viewer leg and switch to the real one at integration.

### Phase 2: hosted bridge, agents-js, exact playback (3 workers in parallel, ~1.5 working days wall)

| Worker | Build | Est. | Acceptance |
| --- | --- | --- | --- |
| W5 Hub + adapter | Member → client event lane. The member declares `output_streams` (the mirror of `input_streams`), and the adapter relays them as `output_stream.event`. Realita echoes W1 marks when their sample plays. | 6–8 h | Contract test in hub-sfu and urun-ts. W3/W4 report exact `playback_finished(position)`. |
| W6 Hosted bridge | A CPU service per region that runs W2 + W3's generator inside `AvatarRunner` with `DataStreamAudioReceiver`. It joins customer rooms with the plugin's `publish_on_behalf` token. Uses a uRun API key and one asyncio task per session. | 10–12 h incl. deploy | A Tavus-shaped plugin call puts a talking avatar into a LiveKit Cloud room, and the bridge holds ≤ 40 ms. |
| W7 agents-js plugin | `AvatarSession` in `@urun-sh/agents-js` (hosted mode only): mint the token, call the bridge, set `agentSession.output.audio = new voice.DataStreamAudioOutput(...)`. | 4 h (after W6's API) | The native-room example in JS shows the avatar. |

### Phase 3: cost and (c1)

- Measure Realita at 960x544 on 4 GPUs, or two sessions per x8 node. This
  needs a non-prod Realita deployment [owner call, Open question 1].
- Add the (c1) text-directed service (~4 h on top of W2).

## 5. Open questions for Mark

1. **GPU budget.** Each avatar session holds a whole 8× RTX PRO 6000 node for
   its connected time, listening included. The pool has two such members per
   region. Is that acceptable for launch-after-launch, or should phase 3's
   544p / 4-GPU measurement come before any customer access?
2. **Latency.** Is an added ~1.3 s on top of the voice reply, with the voice
   delayed to stay in sync, acceptable? The floor is set by Realita's 708 ms
   chunk, not by our plumbing.
3. **Order.** LiveKit Python first (proposed), Pipecat first, or both together
   (as planned in phase 1)?
4. **Media leg.** Choose between two approaches:
   - Python SFU viewer leg (W2, client-side, no hub change);
   - a video m-line on `/v1/realtime/calls` (c5: hub-sfu change, standard
     WebRTC clients).
   The first is proposed.
5. **Dependencies.** urun-pipecat ships with `pipecat-ai[openai]` as its only
   runtime dependency. Is an optional `urun-pipecat[avatar]` extra (aiortc,
   PyAV) acceptable? Or should the viewer leg ship as its own package that
   both adapters import?
6. **LiveKit pin.** urun-livekit pins `livekit-agents==1.8.13`. The avatar API
   is the same in 1.9.x. Move the pin as part of this work or leave it?
7. **Interruption residual.** Accept up to about 0.85 s of soundless lip motion
   after a barge-in? The alternative is to freeze the last frame until rest
   resumes.

## Appendix: source pointers (uRun internal)

- Realita: examples `sensenova-realita/README.md`,
  `backend/app.py` (`Controls.feed`, `read_client`, `DialWatch`),
  `backend/realita_runtime/engine.py` (`_LiveDrivingAudio`),
  `backend/realita_runtime/controls.py` (`DirectionQueue`),
  `backend/realita_runtime/realtime_session.json`.
- ltx-realtime, liveavatar, qwen-avatar: examples `ltx-realtime/`,
  `liveavatar/`, `qwen-avatar/`.
- Hub: `docs/api.md` (QUIC calls, media refresh),
  `docker/hub-sfu/src/media/pacer-core.ts` (`PACER_D_CAP_MS`,
  `PACER_BACKLOG_MS`), `docker/hub-sfu/src/realtime/webrtc-sdp.ts` (audio
  only), `docker/hub-sfu/src/realtime/realtime-backend.ts` (`engineSession`,
  `realtime_turns`).
- urun-ts: `docs/inference-api.md` "A model's own realtime controls",
  `packages/openai/src/proxy/openai-realtime/connection.ts` (duplex append and
  clear), `packages/openai/src/transport/video-out.ts` (prior art for video
  over a named stream), `packages/agents-js`.
- urun-python: `urun/core/streaming/webrtc_egress.py` (SFU signaling dialect),
  `rtp_depacketize.py` (aiortc H.264 depayload).
- urun-live: `video/ltx-tap.mjs`, `src/ltxDirector.ts`, `src/audio-sync.ts`.
- Pool sizes: the prod hub config `pools.json` (`realita-realtime` min and
  max 2; member shape `rtx6000:8`).
