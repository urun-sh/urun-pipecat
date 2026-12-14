# uRun · Voice agents in Pipecat and LiveKit

PRFAQ | Rewritten December 14, 2026 | Launch: December 17, 2026

Every claim and snippet below was checked against prod `https://inference.urun.sh/v1` on December 14, 2026, using a normal organization key and clean installs. The sources are [`launch-readiness-2026-12-17.md`](launch-readiness-2026-12-17.md) §3 and §8. Anything prod could not back with a read is left out, including speech-to-text: no STT model on prod returned a transcript.

## Press release

**Put uRun's voice agent, Qwen3.8 and Qwen3-TTS into the Pipecat and LiveKit agents you already run**

December 17, 2026 — Python developers can now use uRun inside the voice agents they already run. uRun published two packages on PyPI:

- `urun-pipecat`, for Pipecat pipelines
- `urun-livekit`, for LiveKit Agents workers

Each package connects to uRun's `voice-agent` realtime session: speech goes in, speech comes back, and the session detects turns itself. Pipecat pipelines can also use uRun's Qwen3.8 for chat and Qwen3-TTS for speech, one service at a time, keeping their own tools and conversation logic. LiveKit workers can call the same two models through LiveKit's OpenAI plugin.

To try Qwen3.8 in an existing Pipecat pipeline, change three things on your chat service: the base URL, the API key and the model. To try the voice agent in LiveKit, pass `urun_livekit.RealtimeModel()` as your session's model.

Everything runs on your uRun API key. No OpenAI key is required.

## Customer FAQ

**1. Who is this for?**
Developers who already have a Pipecat pipeline or a LiveKit agent and want to try uRun without rewriting transport, business logic or tools.

**2. What do I install?**

```
pip install urun-pipecat     # Python 3.11+, pipecat-ai >=1.11,<2
pip install urun-livekit     # Python 3.12+, livekit-agents 1.8.13
```

Set `URUN_API_KEY` on the server. Create a key in the uRun console: https://console.urun.sh/settings/api-keys.

**3. What do I change in Pipecat?**

For chat, keep Pipecat's standard `OpenAILLMService` and point it at uRun:

```python
import os
from pipecat.services.openai.llm import OpenAILLMService

llm = OpenAILLMService(
    base_url="https://inference.urun.sh/v1",
    api_key=os.environ["URUN_API_KEY"],
    settings=OpenAILLMService.Settings(model="qwen3.8-27b:nvfp4"),
)
```

Qwen3.8 is a reasoning model. The stock service drops the reasoning text and speaks only the answer. Tool calls stream in the usual OpenAI shape.

Alternatively, use the uRun services. They read `URUN_API_KEY` and default to the models uRun serves:

```python
from urun_pipecat import UrunLLMService, UrunTTSService

llm = UrunLLMService()  # qwen3.8-27b:nvfp4; reasoning arrives as thought frames, never spoken
tts = UrunTTSService()  # qwen3-tts-1.7b-base:bf16; 24 kHz mono PCM16 in the model's fixed voice
```

For the speech-to-speech session, which replaces STT, LLM and TTS together:

```python
from urun_pipecat import UrunRealtimeVoiceService

service = UrunRealtimeVoiceService(model="voice-agent")
```

`python -m urun_pipecat.examples.mic` runs that session with your microphone and speakers.

**4. What do I change in LiveKit?**

For the voice agent, set the session's model:

```python
from livekit.agents import APIConnectOptions, Agent, AgentSession
from urun_livekit import RealtimeModel

async def entry(ctx):
    model = RealtimeModel(conn_options=APIConnectOptions(max_retry=0))
    session = AgentSession(llm=model)
    await session.start(room=ctx.room, agent=Agent(instructions=""))
```

`python -m urun_livekit.examples.native_room dev` runs a complete worker. A participant joins with a LiveKit room token.

To use uRun for chat and speech in a session that keeps your own speech recognizer, use LiveKit's OpenAI plugin:

```python
import os
from openai import NOT_GIVEN
from livekit.plugins import openai

hub = {"api_key": os.environ["URUN_API_KEY"],
       "base_url": "https://inference.urun.sh/v1"}
llm = openai.LLM(model="qwen3.8-27b:nvfp4", **hub)
tts = openai.TTS(model="qwen3-tts-1.7b-base:bf16", voice=NOT_GIVEN,  # the model's voice is fixed
                 response_format="pcm", sample_rate=24000, **hub)
```

Pass both to `AgentSession(stt=<your STT>, llm=llm, tts=tts, ...)`. `openai.LLM` names the client, not the provider: Qwen runs on uRun.

**5. What does the voice-agent session do, and what doesn't it do?**

It takes continuous speech, detects turns on the server and streams back spoken replies with their transcript. It binds its behavior when it connects. Current limitations:
- In LiveKit it does not take `Agent.instructions`, tools or local chat history.
- It returns the assistant's transcript, not the user's.
- `RealtimeModel` does not support barge-in.

For tools, use the separate chat model in Pipecat.

**6. Which models can I use?**

| Speech to speech | Chat | Speech generation |
|---|---|---|
| `voice-agent`: realtime session at `wss://inference.urun.sh/v1/realtime?model=voice-agent` | `qwen3.8-27b:nvfp4`: 262,144-token context, reasoning, tool calls | `qwen3-tts-1.7b-base:bf16`: one fixed voice; send no `voice` (a request with one gets a 400) |

`GET https://inference.urun.sh/v1/models` with your key lists the chat and speech models and whether each is ready. The `voice-agent` session is not in that list.

**7. How fast is it, and what about cold starts?**

Measured warm on December 14:

| Path | Latency |
|---|---|
| Qwen3.8 | first token in 0.2–0.6 s |
| A short TTS phrase | 1.3–1.8 s end to end |
| The voice agent | first reply audio 0.7 s after the user stops speaking |

Models scale to zero after several minutes idle. The next request then waits for the model to start, and the endpoint answers `503 model_warming` ("the model is starting; retry shortly") until it is up.

On December 14, recovery from zero took:
- Qwen3.8: about 12 minutes once (745 s).
- Qwen3-TTS: about 4.5 minutes once, and about 20 minutes later that day (19:13–19:33Z).

During those 20 minutes, `UrunTTSService` gave up with the `503` after about 349 s on each attempt. Retry on `503`, and give the first request of a session a generous timeout.

**8. What happens on errors?**

- A bad key gets `401`.
- An unknown model id gets `404 model_not_found` with the id in the message.
- The Pipecat services surface both as `ErrorFrame`s, with the server's message.

**9. What will it cost?**

The voice agent bills per session-minute, as listed at https://urun.sh/pricing. Each model bills from the same credit balance. LiveKit hosting is separate.

**10. Where do I start or send feedback?**

Install either package from PyPI and run the example its README starts with. Send feedback through the uRun console.

## Internal FAQ

**What is proven as of December 14?**

All runs used published packages, clean installs in uRun sandboxes, and prod with a normal key:

- `urun-pipecat` 0.1.2 installs on Python 3.11–3.13 with pipecat-ai 1.11.0, 1.17.0 and 1.18.0.
- `urun-livekit` 0.1.1 installs on Python 3.12–3.13 with livekit-agents 1.8.13.
- Qwen3.8 streams through `UrunLLMService` and through stock `OpenAILLMService`, with reasoning kept out of the spoken text. It streamed a `get_weather` tool call and answered the tool result on the next request.
- The voice-agent session answered through `UrunRealtimeVoiceService` (3.7–7.4 s of reply audio). One of four runs, at 19:21Z, returned no reply audio and no error. In LiveKit, the `native_room` worker joined a room on a local LiveKit server and produced 33 s of agent audio.
- Qwen3-TTS returned audio with no `voice` field, through `UrunTTSService` (#26 + #27 defaults) and through LiveKit `openai.TTS(voice=NOT_GIVEN)`.
- Every snippet in this text ran verbatim against prod at 19:33–19:34Z. Results are in [`launch-readiness-2026-12-17.md`](launch-readiness-2026-12-17.md) §8.

**What is deliberately not claimed?**

- **Speech-to-text.** `nemotron-3.5-asr:fp16` returns 404. `parakeet-tdt-0.6b-v3:bf16` is listed, but it returns `503 model_not_serving` on batch and `queue_timeout` on the realtime session.
- **A cascaded STT → LLM → TTS conversation** in either framework.
- **macOS.** Only Linux was tested.
- **`@urun-sh/agents-js`.** It is not on npm.
- **livekit-agents 1.9.** Two retry tests fail on it, and the package pins 1.8.13.
- **Rates for Qwen3.8 and Qwen3-TTS.** They are not on the pricing page.

**What must be true before this text is published?**

1. Release `urun-pipecat` 0.1.3 containing urun-pipecat#26 (omit `voice`) and #27 (defaults to the served models). The `UrunTTSService()` line in FAQ 3 needs both; 0.1.2 defaults to TTS and STT models that prod does not serve.
2. Re-read `GET /v1/models` on launch morning. Every model named above must still be listed, and a warm request must answer.
3. Keep at least one replica of `qwen3.8-27b:nvfp4` and `qwen3-tts-1.7b-base:bf16` warm from launch morning. If that is not done, add the FAQ 7 cold-start numbers to the docs too, not only here, because a first-time user will hit them.
4. If anyone changes scale-to-zero or minimum replicas before launch, re-measure FAQ 7.

**What would change this text?**

The first STT model that returns a transcript on prod. Add it to the table, add `UrunSTTService` and `urun_livekit.STT` back to FAQ 3 and 4, and re-run the cascaded examples before saying so.
