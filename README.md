# urun-pipecat

`UrunRealtimeVoiceService` puts [uRun](https://urun.sh)'s `voice-agent` session in a [Pipecat](https://pipecat.ai) pipeline: one WebSocket takes the user's speech and returns the agent's spoken reply, in place of separate STT, LLM and TTS services.

This integration is developed and maintained by the uRun team.

## Quickstart

Python 3.11 or later:

```bash
pip install urun-pipecat
export URUN_API_KEY="urun_sk_..."   # create a key in https://console.urun.sh/settings/api-keys
python -m urun_pipecat.examples.mic
```

Wear headphones. Speak when the status line shows `●  Listening…`; the session ends after 60 s.

On Linux, run `sudo apt install pipewire-bin` first. If capture fails, run `python -m urun_pipecat.examples.mic --check-mic`.

## Take a restaurant order

With the same microphone setup and `URUN_API_KEY`, put on headphones and run:

```bash
python -m urun_pipecat.examples.restaurant
```

The restaurant demo runs for up to three minutes and accepts the same microphone
options as `mic`. Speak first. Wait for each reply before making the next change:

1. “Sam here. For pickup at 7:30 PM, two veggie burgers, one large fries and two lemonades.”
2. “Swap one burger for a chicken sandwich. No onions on the veggie burger.”
3. “Make that one lemonade and move pickup to 8 PM. Read back my order.”

The menu is $8 per veggie burger, $10 per chicken sandwich, $4 per large fries
and $3 per lemonade. The totals are **$26, $28 and $25**, with no tax or fees.
`update_cart` sets quantities and calculates the total in Python. `get_cart`
reads the current order. Listen for missed changes and repeat them if needed.
Each session starts empty. This demo sends audio to uRun but never submits an
order or collects payment. Press Ctrl+C to exit.

## Example

Put the service between your transport's input and output. The endpoint
detects turns itself, so the pipeline needs no VAD, STT or TTS:

```python
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.events import SessionProperties

from urun_pipecat import UrunRealtimeVoiceService


async def get_weather(params: FunctionCallParams, city: str):
    """Get the current weather for a city.

    Args:
        city: The city, e.g. "Paris".
    """
    await params.result_callback({"city": city, "weather": "sunny, 21 degrees"})


def build_pipeline(transport) -> Pipeline:
    voice = UrunRealtimeVoiceService(
        settings=UrunRealtimeVoiceService.Settings(
            system_instruction="You are a friendly voice assistant. Keep replies short.",
            session_properties=SessionProperties(tools=ToolsSchema(standard_tools=[get_weather])),
        ),
    )
    voice.register_direct_function(get_weather)
    user, assistant = LLMContextAggregatorPair(LLMContext())
    return Pipeline([transport.input(), user, voice, transport.output(), assistant])
```

`transport` is any Pipecat transport (Daily, SmallWebRTC, WebSocket, local
audio). The service sends the audio to the session at 24 kHz mono and
resamples it when the transport captures at another rate.

The instructions and tools in `Settings` are sent to the session; the endpoint
calls the tool, Pipecat runs `get_weather`, and the agent speaks the result.
Speaking over the agent stops its reply about 0.34 s after the caller starts
(median; 0.36 s at the 95th percentile), timed from the caller's first audio
frame to the last reply sample the pipeline plays.

[`examples/voice-agent-bot.py`](https://github.com/urun-sh/urun-pipecat/blob/main/examples/voice-agent-bot.py)
is the same pipeline as a single file on Pipecat's development runner. From a
checkout of this repository, run it and open <http://localhost:7860> to talk
to the agent in your browser:

```bash
pip install urun-pipecat "pipecat-ai[runner,webrtc]"
export URUN_API_KEY="urun_sk_..."
python examples/voice-agent-bot.py
```

Speak first: the agent answers each turn and does not greet you.

## Limits

- Only the `voice-agent` model is available: one endpoint does turn
  detection, speech recognition, the reply and the voice. You can't pick
  separate speech-to-text, LLM or text-to-speech models.
- Tools set in `Settings(session_properties=...)` are sent when the session
  starts, so they're available from the first turn. Tools set on the
  `LLMContext` are also sent — in the session update that follows the first
  context frame — and they replace the tools set in `Settings` rather than
  adding to them. Pass a tool in `Settings` when it must be callable at any
  time, including the first turn.
- The endpoint ends the user's turn after 500 ms of silence.
- When the user cuts a reply short, its transcript still holds the whole
  reply the model wrote, including the words that were never played.
- A new session can wait for capacity before it starts. While it waits, the
  server sends `session.queued` events. The microphone example displays
  “Waiting for voice capacity…” with the position and elapsed wait when
  supplied. Custom pipelines can use the `session_events` callback to
  distinguish `queued` from `ready`. If the wait expires, the server sends a
  `queue_timeout` error and closes the session: the callback gets `failed`
  with the server's message, the pipeline gets an `ErrorFrame`, and the
  microphone example ends. The example's own 60-second session limit also
  counts time spent waiting.

## Compatibility and license

- Python 3.11, 3.12 and 3.13.
- `pipecat-ai[openai]>=1.11,<2`. Tested with Pipecat 1.11.0 (the oldest
  supported version) and 1.18.0; CI runs both ends of the range.

BSD 2-Clause; see [LICENSE](https://github.com/urun-sh/urun-pipecat/blob/main/LICENSE).
Changes are listed in
[CHANGELOG.md](https://github.com/urun-sh/urun-pipecat/blob/main/CHANGELOG.md);
to report a vulnerability, see
[SECURITY.md](https://github.com/urun-sh/urun-pipecat/blob/main/SECURITY.md).
