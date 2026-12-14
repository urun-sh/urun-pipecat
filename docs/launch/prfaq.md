# uRun · Voice agents in Pipecat and LiveKit

PRFAQ | Rewritten December 14, 2026 | Launch: December 17, 2026

**Scope.** At launch, uRun supports one product here: the `voice-agent` realtime session, in which uRun runs the whole speech-in, speech-out cascade. Individual models (chat, speech recognition, speech generation) are not supported products at launch, even where `GET /v1/models` lists them. This text does not describe them.

Every claim and snippet below was checked against prod (`wss://inference.urun.sh/v1/realtime?model=voice-agent`) on December 14, 2026, using a normal organization key and clean installs of the published packages. The runs are in [`launch-readiness-2026-12-17.md`](launch-readiness-2026-12-17.md) §8.

## Press release

**Talk to uRun's voice agent from the Pipecat and LiveKit apps you already run**

December 17, 2026 — Python developers can now add uRun's voice agent to a Pipecat pipeline or a LiveKit room. uRun published two packages on PyPI:

- `urun-pipecat`, which adds a Pipecat service;
- `urun-livekit`, which adds a LiveKit Agents model.

Both connect to uRun's `voice-agent` realtime session. Your app sends the user's speech. uRun detects the end of each turn, generates the reply and streams it back as speech, with its transcript.

The voice agent replaces your speech recognizer, language model and voice in one step. Your transport, rooms and participants stay as they are. Everything runs on your uRun API key. No OpenAI key is required.

## Customer FAQ

**1. Who is this for?**
Developers who already run a Pipecat pipeline or a LiveKit agent and want a hosted speech-to-speech agent without rewriting their transport or room setup.

**2. What do I install?**

```
pip install urun-pipecat     # Python 3.11+, pipecat-ai >=1.11,<2
pip install urun-livekit     # Python 3.12+, livekit-agents 1.8.13
```

Set `URUN_API_KEY` on the server. Create a key in the uRun console: https://console.urun.sh/settings/api-keys.

**3. What do I change in Pipecat?**

Put the voice-agent service between your transport's input and output:

```python
from urun_pipecat import UrunRealtimeVoiceService

service = UrunRealtimeVoiceService(model="voice-agent")
```

```python
pipeline = Pipeline([transport.input(), service, transport.output()])
```

The service sends every audio frame from the transport and plays the replies that come back. The session does its own turn detection, so the pipeline needs no local voice-activity detector. `model="voice-agent"` is also the service's default.

`python -m urun_pipecat.examples.mic` runs it with your microphone and speakers.

**4. What do I change in LiveKit?**

In your worker's entrypoint, make the session's model `RealtimeModel`:

```python
from livekit.agents import APIConnectOptions, Agent, AgentSession
from urun_livekit import RealtimeModel

async def entry(ctx):
    model = RealtimeModel(conn_options=APIConnectOptions(max_retry=0))
    session = AgentSession(llm=model)
    await session.start(room=ctx.room, agent=Agent(instructions=""))
```

`RealtimeModel` dials `model=voice-agent` by default. `python -m urun_livekit.examples.native_room dev` runs a complete worker against a LiveKit server. A participant joins with a LiveKit room token. `python -m urun_livekit.examples.native_room console` runs it locally with no server.

**5. What does the voice agent do, and what doesn't it do?**

It takes the user's speech continuously, decides on the server when a turn ends, and streams back the spoken reply with its transcript.

Limits today:
- In LiveKit, `RealtimeModel` does not send `Agent.instructions`, tools or local chat history to the session, and it has no function calling.
- `RealtimeModel` returns the assistant's transcript, not the user's.
- `RealtimeModel` does not support barge-in: speaking over a reply does not cut it off.
- A new session can wait in a capacity queue before it starts. The server sends `session.queued` while it waits. On December 14, three of eight LiveKit sessions (20:42–20:43Z) waited 20–30 s or more. The user's speech, sent during the wait, got no reply before the user left. Sessions at 20:48–20:50Z started in under 0.4 s.
- In testing on December 14, one of the first four Pipecat sessions (19:21Z) returned no reply and no error; the next four all answered. If a session stays silent, reconnect.

**6. How fast is it?**

On December 14, the first reply audio arrived 0.72 s after the user stopped speaking (raw session, warm).

**7. What happens on errors?**

- A bad key is refused when the session connects (HTTP 401). In Pipecat, the refusal reaches your pipeline as an `ErrorFrame` ("server rejected WebSocket connection: HTTP 401").

**8. What will it cost?**

The voice agent bills per session-minute; see https://urun.sh/pricing. LiveKit hosting is separate.

**9. Where do I start or send feedback?**

Install either package from PyPI and run the voice-agent example its README starts with. Send feedback through the uRun console.

## Internal FAQ

**What is proven as of December 14?**

All runs used published packages (urun-pipecat 0.1.2, urun-livekit 0.1.1), clean installs in uRun sandboxes, and prod with a normal key:

- `urun-pipecat` 0.1.2 installs on Python 3.11–3.13 with pipecat-ai 1.11.0, 1.17.0 and 1.18.0.
- `urun-livekit` 0.1.1 installs on Python 3.12–3.13 with livekit-agents 1.8.13.
- The FAQ 3 snippet answered recorded speech through `UrunRealtimeVoiceService` against prod, four times out of four at 20:39–20:41Z. The FAQ 4 snippet, run as a worker on a local LiveKit server, answered a participant's recorded speech in the room, four times out of eight (§8). Every failure came from the capacity queue or from the worker not joining in time; none produced an error. Run results are in report §8.
- A bad key is refused with 401 on the session's WebSocket upgrade, and Pipecat surfaces it as an `ErrorFrame`.

**How does `voice-agent` relate to `sense-latest:bf16`?**

They are not interchangeable, and this text names only `voice-agent`. Prod reads at 20:51–20:52Z:
- `GET /v1/models` lists four ids. `sense-latest:bf16` is `ready: true` with 2 runtimes. `parakeet-tdt-0.6b-v3:bf16`, `qwen3-tts-1.7b-base:bf16` and `qwen3.8-27b:nvfp4` are `ready: false` with 0 runtimes. `voice-agent` is not listed.
- `wss://inference.urun.sh/v1/realtime?model=voice-agent` answered speech anyway. The server's `session.dialing` and `session.ready` events name the model `voice-agent`. It transcribed the input ("Hello from Urun. This is a launch test of speech synthesis.") and replied with 5.44 s of audio ("Hey there! Nice to hear from you. …").
- The same endpoint with `model=sense-latest:bf16` accepted the upgrade. Its `session.dialing` named `sense-latest:bf16`. Then it sent nothing after `conversation.created`: no commit, transcript or audio for the same speech in 27 s.
- The pricing page lists them as separate products: "Voice agent realtime session" per session-minute, and "Sense realtime" at its own rate.

`voice-agent` is the id the packages use (`DEFAULT_MODEL` / `DEFAULT_URUN_VOICE_MODEL`) and the only one that answered speech. What serves it behind the endpoint is not visible from the public API.

**What is deliberately not claimed?**

- Individual models (chat, STT, TTS), or swapping one of them into an existing cascade. They are out of scope at launch.
- Tools or system instructions through the voice agent.
- Barge-in in LiveKit.
- A bound on the voice-agent session's start-up wait. It is not listed in `/v1/models`, so its readiness cannot be read there, and its capacity queue held sessions for 20–30 s or more at 20:42–20:43Z.
- macOS: only Linux was tested.
- `@urun-sh/agents-js`: it is not on npm.
- livekit-agents 1.9: two retry tests fail on it, and the package pins 1.8.13.

**What must be true before this text is published?**

1. `urun-livekit` 0.1.2 on PyPI. Its README creates the join token with the package's own `token` command, while 0.1.1's README needs the LiveKit CLI (`lk token create`).
2. Re-run both snippets against prod on launch morning.
3. Runtime Eng decides on the voice-agent capacity queue (FAQ 5): raise capacity or bound the wait with an error, or keep the FAQ 5 text as written.

**What would change this text?**

A ruling that individual models are supported products. Until then, this text covers the voice agent only.
