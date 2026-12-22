# Changelog

All notable changes to this project are documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.8] — 2026-12-22

### Fixed

- `UrunRealtimeVoiceService` now reports `session.queued`: it logs the wait at
  INFO and calls `session_events` with `queued` and, when the server sends
  them, the queue position and seconds waited. The microphone example shows
  “Waiting for voice capacity…” instead of staying on “Connecting…”. Reported
  by Mark Pupilli.
- A server error event with no `event_id`, such as `queue_timeout` when the
  capacity wait expires, now reaches the pipeline as an `ErrorFrame` instead
  of being dropped as unparseable. `queue_timeout` also calls `session_events`
  with `failed` and the server's message, and the microphone example ends the
  session with that reason.

### Added

- `examples/voice-agent-bot.py`: a single-file voice agent on Pipecat's
  development runner. Talk to it in a browser at <http://localhost:7860>.

### Changed

- README: states that the uRun team develops and maintains the integration,
  and names the Pipecat versions it is tested with (1.11.0 and 1.18.0).
- README: the barge-in stop time is now the measured value, 0.34 s median
  and 0.36 s at the 95th percentile from the caller's first audio frame to
  the last reply sample played. It replaces the old "about 0.2 s".

## [0.1.7] — 2026-12-17

### Fixed

- `UrunRealtimeVoiceService` no longer replays the conversation into a live
  session when its first context arrives after the endpoint has started
  serving, as it does in the restaurant example, whose context aggregators
  never ask for a response up front. The context then only mirrors the
  endpoint's own conversation. The replay sent it back as one "previously
  saved conversation" user message plus a second session update. On
  Pipecat 1.11 it also marked the first tool result as delivered without
  sending the call's `function_call_output`.

## [0.1.6] — 2026-12-17

### Changed

- README: quickstart first. The install, API key and shipped-example steps
  are now one "Quickstart" section at the top.

## [0.1.5] — 2026-12-16

### Added

- `python -m urun_pipecat.examples.restaurant` takes a practice pickup order
  through the microphone with a per-session cart and Python pricing.

### Changed

- Package metadata declares the license as the SPDX expression
  `BSD-2-Clause` and links the issue tracker and changelog.

### Fixed

- An assistant reply's text no longer appears twice in the conversation
  context. The endpoint streams every transcript chunk on two lanes with
  identical text, and the text lane is now dropped, so each reply is recorded
  once on pipecat-ai 1.11.0 through 1.18.0.
- The README's Limits no longer claim that tools set on the `LLMContext` are
  not sent to the session: they are sent after the first context frame and
  replace the tools set in `Settings`.

## [0.1.4] — 2026-12-16

0.1.3 was tagged but never reached PyPI, so 0.1.4 is the first published release with the 0.1.3 changes below.

### Changed

- The build backend is pinned to `hatchling==1.27.0`, which writes Metadata-Version 2.4. Newer hatchling releases write 2.5, which the release workflow's PyPI publish step rejects.

## [0.1.3] — 2026-12-15

### Changed

- The README covers only `UrunRealtimeVoiceService` on the `voice-agent`
  session: install, API key, one example with instructions and a tool,
  the shipped mic demo, limits observed against the production endpoint,
  and compatibility. `UrunLLMService`, `UrunTTSService` and
  `UrunSTTService` are no longer documented there; their code is unchanged.

### Fixed

- `UrunRealtimeVoiceService` works in the standard Pipecat pipeline shape
  with context aggregators on the `voice-agent` endpoint. The endpoint
  owns its turns and reports it on `session.created`
  (`turn_detection.create_response: true`); the service now reads that
  and stops sending `response.create` and `conversation.item.truncate`,
  which the endpoint refuses. Its non-fatal refusals
  (`duplex_engine_owns_turns`, `item_not_found`) no longer end the
  session — Pipecat treats every error event as fatal, so the first user
  turn used to kill the receive loop. Every other error event stays
  fatal.
- A closed session surfaces one error instead of one per audio frame:
  once a send meets the closed connection, later sends are dropped until
  the pipeline stops.

## [0.1.2] — Unreleased

### Fixed

- `python -m urun_pipecat.examples.mic` no longer crashes on launch with
  `AttributeError: 'SpeakerOutput' object has no attribute 'output'`: the
  entry point passed a method of the speaker transport instead of the
  transport itself. A new test runs the example's `main()` with a synthetic
  microphone and fails on the 0.1.1 code with exactly that error.

### Changed

- The audio backend moved into the base install, so there is no extra step
  for the demo: `pip install urun-pipecat` is the whole setup (sounddevice
  on macOS and Windows, whose wheels bundle PortAudio; on Linux, capture
  and playback go through the PipeWire command-line tools — a system
  package, not a pip one). The `mic` extra remains as an alias that
  installs the same requirement, which is already in the base install, so
  `pip install "urun-pipecat[mic]"` keeps working for readers of the old
  README.
- The README and the mic example's README now open with a plain
  `pip install urun-pipecat` instead of the `mic` extra.

## [0.1.1] — Unreleased

### Fixed

- The `mic` extra no longer pulls in PyAudio, so installing it needs no
  compiler and no manual PortAudio setup: the microphone example plays
  through `sounddevice` on macOS and Windows (whose wheels bundle
  PortAudio) and through the PipeWire command-line tools on Linux — a
  system package, not a pip one, as the example's README names. A clean
  `pip install "urun-pipecat[mic]"` is the whole setup on every platform.

### Added

- The README opens with a quickstart: install with the `mic` extra, set
  `URUN_API_KEY`, and run the microphone example from your terminal, so
  the package page shows a working voice session before the service
  reference.
- A packaging test that fails when a shipped example imports anything the
  declared dependencies do not provide, so an example can no longer turn
  a clean `pip install` into a manual install step.

## [0.1.0] — 2026-12-02

### Added

- `urun_pipecat.UrunLLMService`: an OpenAI-compatible LLM service for the
  uRun inference endpoint (`https://inference.urun.sh/v1`), built on
  Pipecat's `OpenAILLMService`.
  - Default uRun base URL; bearer auth with a uRun organization API key
    (`api_key` argument or the `URUN_API_KEY` environment variable), with a
    loud construction-time error when no key is available.
  - Reasoning deltas (`reasoning_content` on the streaming delta) are mapped
    to `LLMThoughtStartFrame` / `LLMThoughtTextFrame` / `LLMThoughtEndFrame`
    — never `LLMTextFrame` — so reasoning reaches observers and logging
    without being sent to TTS.
  - `voice_profile` setting reserved for the uRun voice streaming profile;
    off by default and raises `NotImplementedError` if enabled.
- `urun_pipecat.UrunTTSService`: a thin OpenAI TTS wrapper for uRun's
  `/v1/audio/speech` lane (24 kHz mono PCM16). Defaults the base URL, the
  uRun API key (same loud construction-time check), model
  `qwen3-tts-customvoice:bf16`, voice "Ryan", and 24 kHz; accepts any voice
  string — uRun validates voices server-side against the model's published
  list and answers a `400` naming the accepted set, so no client-side copy
  of the list (the base class's OpenAI voice allowlist is the one check the
  override removes).
- `urun_pipecat.UrunSTTService`: streaming STT over uRun's realtime
  transcription session (`wss://inference.urun.sh/v1/realtime`), a thin
  subclass of Pipecat's `OpenAIRealtimeSTTService`. Defaults the realtime
  URL, the uRun API key (same loud construction-time check), model
  `nemotron-3.5-asr:fp16` and English; appends the model id to the session
  URL at connect time (`&model=...`, URL-encoded), because uRun binds the
  session to its model at WebSocket upgrade time; requires
  `turn_detection=False` — uRun offers no server-side VAD on this session
  yet, so the pipeline's local VAD drives the audio-buffer commits.
  - Finals are commit-driven: the server finalizes a turn only on a
    client commit, so the service commits at every utterance boundary —
    each local-VAD stop (the parent's behavior) and input end — and
    holds appended audio back until the session is configured, because
    an append that lands before the `session.update` locks the session
    as plain realtime and no transcript ever arrives. The transcription
    model is stripped from the outgoing `session.update` (the session is
    already bound to it at upgrade time); a boundary commit that fires
    while audio is still held back is deferred until it flushes, so a
    turn that starts before the session is ready still ends at its own
    boundary. Uncommitted interim text is not durable across
    boundaries. If the session never configures, input end gives it a
    short bounded window to flush held-back speech and then fails
    loudly, instead of silently dropping it at teardown. Send accounting
    reflects what reached the socket: the service owns the wire send, so
    audio whose send failed — including a send silently dropped once
    teardown started — is neither counted as sent nor flushed as
    delivered, and the held-back flush judges each step by its own send
    outcome plus a monotonic error count that no concurrent send can
    reset, so a rejected step keeps its entry queued for the recovered
    session instead of being popped as delivered.
- `urun_pipecat.UrunRealtimeVoiceService`: a combined speech-to-speech voice
  agent over uRun's realtime voice-agent session
  (`wss://inference.urun.sh/v1/realtime?model=voice-agent`), a thin subclass
  of Pipecat's `OpenAIRealtimeLLMService`. Defaults the realtime URL, the
  uRun API key (same loud construction-time check), and model
  `voice-agent`; appends the model id to the session URL at connect time,
  because uRun binds the session to its model at WebSocket upgrade time,
  and strips the model from the outgoing `session.update` (the bound
  session refuses an update naming one).
  - Continuous input: the session does its own turn detection, so the
    service sends whatever audio arrives, silence included, at the
    session's 24 kHz mono — resampling other capture rates and averaging
    interleaved multichannel captures down to mono on the way.
  - uRun's session extensions survive the parent's receive loop: unmodeled
    events are dropped, the legacy `response.audio.delta` alias is
    rewritten to the current event's name, and on the floor Pipecat
    version a response event whose shape is too thin is completed with the
    fields that version's models require instead of being dropped.
  - The adapter ends the parent's receive loop cleanly at a normal session
    close, the way the raw connection's iterator does, so a session's every
    clean close no longer logs as an unexpected exception.
- A microphone quickstart for the voice-agent session
  (`examples/voice-agent-mic/` in the repository): the mic is picked with
  the Sense demo picker, captured by PipeWire source name, and fed to a
  three-processor pipeline (`transport.input()`, `UrunRealtimeVoiceService`,
  `transport.output()`) for a bounded session. While it runs, one concise
  line per milestone — mic streaming, mic signal, agent reply, the bounded
  end, and any error frame — tells a quiet session apart from a dead one.
  The speaker plays through the example's own Pipecat output transport —
  `pw-play` on Linux, sounddevice (whose macOS and Windows wheels bundle
  PortAudio) elsewhere — so a clean `pip install` needs no compiler and no
  system PortAudio. An
  offline test runs the example's own wiring with a synthetic mic, a local
  fake session, and an in-memory sink, covering speech, silence with no
  reply, a failed dial, and shutdown. Running it takes the `mic` extra —
  `pip install "urun-pipecat[mic]"` — plus the PipeWire command-line tools
  on Linux; its README names them.
- The microphone example ships inside the wheel and runs as a module from
  any environment where the wheel is installed (an editable checkout keeps
  running the example by its script path, as its README documents):
  `python -m urun_pipecat.examples.mic --check-mic` (keyless capture
  check) or `python -m urun_pipecat.examples.mic` (a session). The wheel
  maps `examples/voice-agent-mic` into `urun_pipecat.examples.voice_agent_mic`
  at build time, so the example's source stays in one place.
- The microphone example renders its session in the terminal: one status
  line replaced in place — connecting, queued (with the endpoint's
  admission reason), ready only once the backend session *and* the mic
  stream are both up, listening, replying, ended — over a scrolling
  transcript. User captions are on by default and ride the voice session
  itself: the session is configured for input transcription (the GA
  `session.audio.input.transcription` object on the session update), so the
  one connection transcribes the user's speech — interim deltas show as a
  grey line replaced in place, then each turn commits as the transcript
  completes, exactly once however often the endpoint repeats it, and a
  turn the endpoint never completes leaves no stale partial behind
  (`--no-captions` sends no transcription config — no second session is
  constructed or dialed — as the voice-only baseline; the voice session,
  its transcript, and playback are unaffected). The agent's transcript
  shows whenever the endpoint sends one, streamed or as one final block,
  and a reply with no transcript displays as "audio only" rather than a
  fabricated one. The status tracks the speaker, not the network: "Agent
  replying" is driven by the output transport's playout events, so it
  starts when audio is actually played and ends only when the reply has
  finished playing — not when generation ends — and a turn's line commits
  once, whether the transcript finalizes before or after the playout ends.
  On a terminal every line the UI draws is truncated to the terminal's
  width, so the redraw stays exact on any window size.
  When stdout is not a terminal the same states render as plain readable
  lines, and logs stay quiet by default — Pipecat's per-frame logging
  would interleave with the redraw — while the voice session's
  diagnostics still reach the console (`--debug` restores the full
  stream).
- `UrunRealtimeVoiceService` gains a display-only user transcript preview
  (`transcript_preview=True`, off by default): when enabled, the service
  asks the endpoint for the transcription model's current hypothesis of
  the open utterance and pushes each revision upstream as an
  `InterimTranscriptionFrame` carrying a `TranscriptPreviewResult`
  (revision counter and utterance start time), so pipelines can render a
  live line that replaces itself — never appends — and is dropped once
  the utterance's transcript commits. Previews are strictly display
  state: they add no decode work, never enter the conversation history,
  and an endpoint that predates the feature answers the opt-in with an
  error the service swallows, so sessions run identically with it off or
  unsupported.
- `UrunRealtimeVoiceService` gains a `session_events` callback
  (`(state, reason)`, states `queued` / `ready` / `failed`) so callers
  see the endpoint's admission lifecycle instead of inferring it from
  frames, and bridges the endpoint's final-block transcript delivery:
  when a reply carries `response.output_audio_transcript.done` with no
  preceding deltas — the shape production traces showed — the adapter
  synthesizes the delta event the parent's TTS text path expects, in
  order, so the transcript reaches the pipeline once whether the
  endpoint streams deltas, sends only the final block, or both.
- `urun_pipecat.examples.rtvi_ws`: the voice-agent pipeline served to one
  browser client at a time over a WebSocket bot — Pipecat's default RTVI
  support fronts the same `UrunRealtimeVoiceService` session, so the
  `@pipecat-ai` client SDKs (the paired `rtvi-voice-client` example in the
  uRun examples repository among them) dial it, send mic audio, and receive
  the reply audio and both transcripts. A test client speaks the client SDK's
  wire against a local fake of the voice-agent endpoint; the endpoint's
  replaceable transcript previews are deliberately not opted into, because
  RTVI user-transcription partials are deltas and cannot carry the preview's
  replace-whole-text semantics.
- `urun_pipecat.examples.foundational`: a single-file Daily voice pipeline
  (Silero VAD, uRun LLM, `UrunSTTService`, and `UrunTTSService`), with the
  chat/speech base URL, the realtime base URL, and every model selectable
  through environment variables.
- `urun_pipecat.examples.recorded`: the same pipeline over a recording — the
  input WAV is spoken into the pipeline at real time, so VAD boundaries,
  commits, tool round trips, and interruptions behave exactly as they would
  live — and the bot's speech is written back as a WAV, no room or microphone
  needed. A deterministic offline test runs the full cascade against local
  fakes of all three lanes; a separate env-gated seam (`URUN_E2E_DEV=1`)
  runs the identical flow against a real deployment, never in CI.
- The examples ship inside the package
  (`python -m urun_pipecat.examples.<name>`); running them takes the
  `example` extra — `pip install "urun-pipecat[example]"` — which pulls in
  the Daily and Silero dependencies the package itself does not.
- Package skeleton (`pyproject.toml`, `src/` layout, `py.typed`), README,
  tests, and GitHub Actions CI (ruff + pytest on Python 3.11–3.13).

[0.1.1]: https://github.com/urun-sh/urun-pipecat
[0.1.0]: https://github.com/urun-sh/urun-pipecat
