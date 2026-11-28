#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Live user captions for the voice-agent mic example.

Runs one uRun transcription session (``UrunSTTService``) beside the
voice-agent session so the terminal can show what the user is saying:
grey interim text replaced in place while they speak, then the turn's
final line. The mic is captured once — the exact chunks the voice
session consumes are fed here too — and the caption lane runs in its own
pipeline, fully independent of the voice path.

That independence is what keeps captions from ever costing the voice
session latency, and it holds at every stage:

- ``feed`` only ever does a bounded, non-blocking queue put. When the
  transcription endpoint is slow and the caption lane falls behind, the
  newest chunk is dropped and the shortfall is reported once through the
  error callback — capture timing is never touched.
- The pump that turns queued chunks into pipeline frames holds itself
  back while audio has not reached the endpoint yet (the service's sent
  count against what was pushed), so a send slower than capture cannot
  bank unbounded audio in pipecat's inter-processor queues or in the
  service's held-back queue; the hold-back is what fills ``feed``'s
  queue and triggers the drop notice above.
- ``start`` spawns the caption pipeline and returns without waiting for
  the transcription session to dial, configure, or confirm anything.
- ``stop`` ends the pipeline and gives it a bounded window to close
  cleanly (including the service's own trailing-speech commit), then
  cancels whatever remains; it never raises past the caller.

Every failure inside the caption lane — a refused dial, a dropped
connection, a session that never configures — surfaces through the
error callback and leaves the voice session untouched. The lane is
single-shot about transport failures: the service is constructed with
``reconnect_on_error=False``, so a refused session produces exactly one
dial attempt, the first transport failure is reported once and ends the
lane (``feed`` becomes a no-op), and a refusal (HTTP 401/402/403) reads
as an actionable "captions disabled" notice — captions simply stay off
for the session. A caption callback that raises is contained the same
way: the lane keeps running.

The module does no STT work at import time: no service is constructed
and the VAD's audio stack is not imported until the lane is built, so
wiring that never calls :func:`build_captions` (voice-only runs, the
keyless mic check) does zero STT work.
"""

import asyncio
import os
import re
from collections.abc import Callable

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameProcessor

CAPTIONS_SAMPLE_RATE = 24000
"""Rate of the mic chunks ``feed`` accepts: mono PCM16, 24 kHz — the
voice session's rate, so the fan-out copies chunks verbatim."""

VAD_SAMPLE_RATE = 16000
"""The caption pipeline's audio rate: Silero VAD accepts only 8 and
16 kHz, so the caption lane resamples the mic chunks down to this before
turn detection. The STT service resamples back up to the session's rate
on its side, as it would for any pipeline input rate."""

FEED_QUEUE_CHUNKS = 150
"""Mic chunks ``feed`` may queue before dropping: about six seconds at
the picker's 40 ms blocks. Enough to ride out a slow transcription
endpoint without growing without bound."""

PIPELINE_PENDING_SECONDS = 10.0
"""Audio the caption pipeline may hold beyond what the transcription
service has sent to the endpoint, in seconds at the pipeline's rate.

``feed``'s queue bounds what the lane accepts; this bounds what it has
already handed to the pipeline. Neither pipecat's inter-processor
queues nor the transcription service's held-back audio are bounded
tightly enough to keep captions live on their own, so a transcription
send slower than capture would otherwise bank audio there invisibly —
``feed``'s queue would stay empty and its overload notice would never
fire. The service counts the audio it has actually sent
(``consumed_audio_seconds``), so the pending audio here covers
everything still queued between the pump and the endpoint. When it
passes the cap, the pump stops feeding the pipeline until the service
sends again; ``feed``'s queue then fills, and the existing overload
notice reports the shortfall once (re-arming when the lane catches up).
A recovery burst can briefly hold up to the cap plus ``feed``'s queue
depth, still bounded."""

_PENDING_POLL_INTERVAL = 0.05

STOP_TIMEOUT_SECS = 5.0
"""The bounded window ``stop`` gives the caption pipeline to close
cleanly before cancelling it. Covers the STT service's own input-end
drain (two seconds) plus normal teardown."""

STOP_CANCEL_SECS = 2.0
"""The bounded wait after cancellation: a pipeline teardown that will
not finish even cancelled is abandoned, so ``stop`` stays bounded no
matter how the transcription endpoint behaves."""

CaptionEventCallback = Callable[[str, bool], None]
"""Called as ``on_event(text, final)``.

``final=False`` is the turn's running partial text — the full text so
far, not a fragment — so a UI can replace its interim line in place.
``final=True`` is the turn's complete transcript, delivered exactly once
per turn, after that turn's interims. Callbacks run on the caption
pipeline's task: keep them fast and hand rendering to the UI's own loop.
"""

CaptionErrorCallback = Callable[[str], None]
"""Called with a human-readable message when the caption lane fails or
degrades. Every message starts with ``captions`` so a UI can show it as
a caption-lane note rather than as a voice-session error: ordinary
notices read ``captions: ...``, and a refused dial reads
``captions disabled: ...`` (the session was refused with an HTTP 401,
402, or 403 — captions stay off for the session). Never raised to the
caller, and never a voice-path failure."""

_REFUSED_SESSION_RE = re.compile(r"HTTP (40[123])\b")
"""An HTTP 401/402/403 in an error message: the endpoint refused the
session — a key, plan, or billing refusal that retrying cannot fix."""


def _labeled_error(message: str) -> str:
    """Give an error message the caption lane's label.

    The lane's own notices are labeled where they are raised. Error
    frames arriving from the processors it runs — the transcription
    service's dial and reconnection reports, for example — are foreign
    text, so they are labeled at the one boundary where they enter the
    lane's error channel; already-labeled frames pass through unchanged,
    so nothing is labeled twice.
    """
    if message.startswith("captions:"):
        return message
    return f"captions: {message}"


async def _end_task(task: asyncio.Task, timeout: float) -> None:
    """Cancel a task and wait it out, bounded; abandon what will not die.

    Cancellation is requested once and the wait is bounded: a teardown
    that finishes inside the window returns normally, one that does not
    is left to the loop's own cancellation at shutdown. Either way the
    caller's wait ends on time. ``asyncio.wait`` never re-raises the
    task's outcome, and a cancellation of the caller still propagates.
    """
    if task.done():
        return
    task.cancel()
    await asyncio.wait({task}, timeout=timeout)


def _guarded(callback: Callable, name: str, reporter: "Callable[[str], None] | None") -> Callable:
    """Wrap a UI callback so it cannot break the caption lane.

    A callback that raises is a UI bug, not a caption-lane failure: the
    lane keeps running, and the raise is reported through the error
    callback when there is one to report it through.
    """

    def call(*args):
        try:
            callback(*args)
        except Exception as exc:
            if reporter is not None:
                try:
                    reporter(f"captions: {name} callback raised: {exc}")
                except Exception:
                    pass  # Nothing left to report it through.

    return call


class _CaptionErrorObserver(BaseObserver):
    """Hands the pipeline's error frames to the caption lane.

    Error frames flow upstream — a refused dial, a dropped connection —
    so they never reach the pipeline's downstream end; the observer sees
    every push either way and is the one path that catches them all. It
    forwards them untouched: the lane owns the labeling (its own notices
    are already labeled) and the single-shot failure handling.
    """

    def __init__(self, lane: "UserCaptions"):
        super().__init__(observe_every_push=False)
        self._lane = lane

    async def on_push_frame(self, data: FramePushed):
        if isinstance(data.frame, ErrorFrame):
            self._lane.on_error_frame(data.frame.error)


class _ChunkSource(FrameProcessor):
    """Pulls queued mic chunks into the caption pipeline as audio frames.

    Runs at the caption pipeline's own pace: ``feed`` only fills the
    queue, so neither the endpoint's speed nor the pipeline's backlog
    can reach back into the capture loop. The pump also holds itself
    back while the pipeline is behind on audio — pipecat queues frames
    between processors without bound, so a transcription send slower
    than capture would otherwise bank audio there invisibly (see
    :data:`PIPELINE_PENDING_SECONDS`).
    """

    def __init__(self, captions: "UserCaptions"):
        super().__init__()
        self._captions = captions
        self._pump_task = None
        self._resampler = None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        # Forward first, like the input transport does: the pipeline keeps
        # draining while the pump winds down.
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            # A plain processor has no start(frame) lifecycle hook on any
            # supported version; the input transport's own start runs from
            # its StartFrame handling, and so does this one.
            await self._start_source(frame)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._stop_pump()

    async def _start_source(self, frame: StartFrame):
        from pipecat.audio.utils import create_stream_resampler

        self._resampler = create_stream_resampler()
        self._pump_task = self.create_task(self._pump())

    async def _pump(self):
        queue = self._captions._queue
        while True:
            await self._await_pipeline_capacity()
            chunk = await queue.get()
            if self._captions._overloaded and queue.empty():
                # The lane caught up: a fresh overload reports afresh.
                self._captions._overloaded = False
            try:
                audio = await self._resampler.resample(chunk, CAPTIONS_SAMPLE_RATE, VAD_SAMPLE_RATE)
            except Exception as exc:
                await self.push_error(error_msg=f"captions: resample failed: {exc}")
                continue
            if audio:
                await self.push_frame(InputAudioRawFrame(audio, VAD_SAMPLE_RATE, 1))
                self._captions._pushed_audio_seconds += len(audio) / (VAD_SAMPLE_RATE * 2)

    async def _await_pipeline_capacity(self):
        """Hold back while the pipeline is behind on the audio it was given.

        Pending audio is what the pump pushed minus what the
        transcription service has actually sent — its
        ``consumed_audio_seconds`` counts completed sends, so the
        difference is every bit of audio still queued between the pump
        and the endpoint: pipecat's inter-processor queues, the
        service's held-back audio, and sends still in flight. Past the
        cap the pump stops pulling: ``feed``'s bounded queue fills, its
        drops report the overload once, and both recover when the
        service catches up. The wait polls because the counter moves in
        per-frame steps, and it stays cancellable so ``stop`` remains
        bounded.
        """
        service = self._captions._service
        if service is None:
            return
        while self._captions._pipeline_pending_seconds() > PIPELINE_PENDING_SECONDS:
            await asyncio.sleep(_PENDING_POLL_INTERVAL)

    async def _stop_pump(self):
        if self._pump_task:
            await self.cancel_task(self._pump_task)
            self._pump_task = None


class _CaptionSink(FrameProcessor):
    """Turns transcript frames into caption callbacks, in order.

    Frames flow through unchanged — the pipeline ends here — while the
    transcript events they carry reach the UI's callbacks.
    """

    def __init__(
        self,
        on_event: CaptionEventCallback,
    ):
        super().__init__()
        self._on_event = on_event
        self._partial = ""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame):
            # Deltas are fragments of the turn's text; deliver the running
            # partial so the UI replaces its interim line in place rather
            # than appending fragments.
            self._partial += frame.text
            self._on_event(self._partial, False)
        elif isinstance(frame, TranscriptionFrame):
            self._on_event(frame.text, True)
            self._partial = ""
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            # A turn that never produced a final closed at its boundary;
            # drop its stale partial rather than fold it into the next
            # turn's text. No final is fabricated for what was lost.
            self._partial = ""


class UserCaptions:
    """One transcription session fed from the shared mic capture.

    Construct with :func:`build_captions`. ``feed`` the same mic chunks
    the voice session consumes, ``start`` once before the session runs,
    and ``stop`` when the session ends. All three are safe against the
    caption lane's state: ``feed`` never blocks or raises, ``start`` is
    idempotent, and ``stop`` is idempotent, bounded, and never raises.
    The lane is single-shot: after ``stop`` — or after its first
    transport failure closes it on its own (see
    :func:`_transport_failed`) — ``start`` does nothing and ``feed`` is
    a no-op.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None,
        model: str | None,
        on_event: CaptionEventCallback,
        on_error: CaptionErrorCallback | None,
        vad_analyzer=None,
        queue_chunks: int = FEED_QUEUE_CHUNKS,
    ):
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self._on_event = _guarded(on_event, "event", on_error)
        self._on_error = _guarded(on_error or (lambda message: None), "error", None)
        # Injectable for offline tests; production defaults to Silero,
        # imported when the pipeline is built.
        self._vad_analyzer = vad_analyzer
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_chunks)
        self._task: asyncio.Task | None = None
        self._worker = None
        self._closed = False
        self._failing = False
        self._overloaded = False
        self._dropped = 0
        # The transcription service the pipeline runs, set when the
        # pipeline is built: the pump reads its consumption count to
        # bound the audio queued across the processors' handoff.
        self._service: FrameProcessor | None = None
        # Audio this lane has pushed into its pipeline, in seconds at the
        # pipeline's rate — the producer side of the pending-audio bound
        # (the service's ``consumed_audio_seconds`` is the ack side).
        self._pushed_audio_seconds = 0.0

    def _pipeline_pending_seconds(self) -> float:
        """Audio pushed into the pipeline but not yet sent by the
        transcription service, in seconds — the backlog the pump's cap
        bounds (see :data:`PIPELINE_PENDING_SECONDS`)."""
        service = self._service
        if service is None:
            return 0.0
        return max(0.0, self._pushed_audio_seconds - service.consumed_audio_seconds)

    def on_error_frame(self, message: str) -> None:
        """Route one error frame from the pipeline.

        The lane's own notices arrive labeled and are reported as they
        are — the lane keeps running through them. Anything else is a
        transport failure from the processors the lane runs, and the
        first one ends the lane (see :func:`_transport_failed`).
        """
        if message.startswith("captions:"):
            self._on_error(message)
            return
        self._transport_failed(message)

    def _transport_failed(self, message: str) -> None:
        """End the lane on its first transport failure, with one notice.

        The lane is single-shot: a refused session (HTTP 401/402/403) or
        a dropped connection is not something a retry loop fixes, and a
        lane that keeps running with a dead transport only accumulates
        repetitive errors. The service is constructed with
        ``reconnect_on_error=False`` for the same reason, so a refusal
        produces exactly one dial attempt. The refusal gets the
        actionable notice (the voice session is unaffected); any other
        transport failure is reported with the lane's label. Either way
        the lane closes here — ``feed`` is a no-op from this call on —
        and the pipeline is cancelled rather than ended gracefully, so
        the dead session never runs its held-back-audio drain.
        """
        if self._closed or self._failing:
            return
        self._failing = True
        refused = _REFUSED_SESSION_RE.search(message)
        if refused:
            self._on_error(
                "captions disabled: the transcription endpoint refused the "
                f"session (HTTP {refused.group(1)}). Voice continues — captions "
                "stay off this session; check your uRun plan/key or run "
                "--no-captions."
            )
        else:
            self._on_error(f"captions: {message}")
        self._closed = True
        # Cancellation runs on its own task: this callback runs inside the
        # pipeline's own call tree, which must never cancel itself.
        asyncio.create_task(self._close_now(), name="urun-captions-close")

    async def _close_now(self) -> None:
        """Cancel the pipeline, bounded; the caller of ``stop`` sees a no-op."""
        task = self._task
        self._task = None
        if task is not None and not task.done():
            await _end_task(task, STOP_CANCEL_SECS)

    def feed(self, chunk: bytes) -> None:
        """Queue one mic chunk for the caption lane, without waiting.

        The chunk is mono PCM16 at :data:`CAPTIONS_SAMPLE_RATE` — the
        same bytes the voice session consumes. When the queue is full
        the chunk is dropped: the transcription endpoint is behind real
        time, so holding capture back for it would only delay the voice
        session. The first drop of an overload episode reports the
        shortfall through the error callback; the notice re-arms once
        the lane catches up.
        """
        if self._closed or not chunk:
            return
        try:
            self._queue.put_nowait(chunk)
        except asyncio.QueueFull:
            self._dropped += 1
            if not self._overloaded:
                self._overloaded = True
                self._on_error(
                    "captions: transcription fell behind real time; dropped "
                    f"{self._dropped} mic chunk(s) — captions are incomplete "
                    "until it catches up"
                )

    async def start(self) -> None:
        """Run the caption pipeline in the background, without waiting.

        Returns as soon as the pipeline task exists. The transcription
        session dials, configures, and becomes ready on its own time;
        nothing here awaits it. A no-op once ``stop`` has run.
        """
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(self._run(), name="urun-captions")

    async def stop(self) -> None:
        """End the caption lane, within :data:`STOP_TIMEOUT_SECS`.

        Asks the pipeline to end (so the service commits any trailing
        speech it holds), waits out the bounded window, and cancels
        whatever is still running past it — a hung transcription
        endpoint cannot hold the shutdown open. Idempotent; never
        raises (a cancelled caller re-raises its own cancellation).
        """
        task = self._task
        if task is None:
            return
        self._task = None
        self._closed = True
        worker = self._worker
        if worker is not None and not task.done():
            # The pipeline ends through its own frames, like any input
            # transport would; the queue put does not wait on the lane.
            await worker.queue_frame(EndFrame())
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=STOP_TIMEOUT_SECS)
        except TimeoutError:
            # The graceful window expired with the endpoint still slow or
            # hung: cancel, then give the teardown one bounded beat. A
            # task that still will not die is abandoned — bounded
            # shutdown beats waiting forever on it.
            await _end_task(task, STOP_CANCEL_SECS)
        except asyncio.CancelledError:
            if not task.done():
                # The caller was cancelled: end the pipeline bounded and
                # hand the cancellation back.
                await _end_task(task, STOP_CANCEL_SECS)
                raise
            # The pipeline ended on its own while this stop was waiting —
            # the lane closed itself on a transport failure. The stop is
            # complete either way; re-raising would hand the lane's own
            # cancellation to the caller.
        except Exception as exc:
            # The lane already reported its own failure; this is only a
            # stop that must not raise past the caller.
            await _end_task(task, STOP_CANCEL_SECS)
            self._on_error(f"captions: pipeline ended with an error: {exc}")

    async def _run(self) -> None:
        try:
            await self._run_pipeline()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._on_error(f"captions: {exc}")
        finally:
            self._closed = True

    async def _run_pipeline(self) -> None:
        # Imported here so importing this module — and every run that
        # never starts captions — loads no VAD audio stack and
        # constructs no service.
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.worker import PipelineParams, PipelineWorker
        from pipecat.processors.audio.vad_processor import VADProcessor
        from pipecat.workers.runner import WorkerRunner

        from urun_pipecat import URUN_REALTIME_URL, UrunSTTService

        vad = self._vad_analyzer
        if vad is None:
            from pipecat.audio.vad.silero import SileroVADAnalyzer

            vad = SileroVADAnalyzer()

        settings = None
        if self._model is not None:
            from pipecat.services.openai.stt import OpenAIRealtimeSTTSettings

            settings = OpenAIRealtimeSTTSettings(model=self._model)

        service = UrunSTTService(
            api_key=self._api_key,
            base_url=self._base_url or URUN_REALTIME_URL,
            settings=settings,
            # The lane is single-shot: the parent's own retry loop would
            # re-dial a refused session and accumulate repetitive errors.
            # The first transport failure reaches the lane's observer,
            # which reports it once and closes the lane.
            reconnect_on_error=False,
        )
        self._service = service
        worker = PipelineWorker(
            Pipeline(
                [
                    _ChunkSource(self),
                    VADProcessor(vad_analyzer=vad),
                    service,
                    _CaptionSink(self._on_event),
                ]
            ),
            params=PipelineParams(audio_in_sample_rate=VAD_SAMPLE_RATE),
        )
        # Error frames flow upstream, so the observer — not the sink — is
        # what sees the lane's transport failures; the lane routes them
        # (one notice, then the lane closes itself).
        worker.add_observer(_CaptionErrorObserver(self))
        self._worker = worker
        try:
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            await runner.run()
        finally:
            self._worker = None


def build_captions(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    on_event: CaptionEventCallback,
    on_error: CaptionErrorCallback | None = None,
    vad_analyzer=None,
) -> UserCaptions:
    """Build the caption lane for one voice-agent session.

    Args:
        api_key: A uRun organization API key. Falls back to the
            ``URUN_API_KEY`` environment variable; building without
            either raises ``ValueError`` loudly, at wiring time.
        base_url: WebSocket URL of the uRun realtime endpoint. Defaults
            to the hosted endpoint the package services use.
        model: Transcription model id. Defaults to the package's
            default STT model.
        on_event: Called as ``on_event(text, final)`` for interim and
            final user captions (see :data:`CaptionEventCallback`).
        on_error: Called when the caption lane fails or degrades; the
            voice session never depends on it succeeding. A refused
            dial (HTTP 401/402/403) reports once as a "captions
            disabled: ..." notice and the lane closes itself; captions
            stay off for that session.
        vad_analyzer: Override for the turn-boundary detector. Defaults
            to Silero VAD (loaded lazily); offline tests inject a
            deterministic analyzer instead.

    Returns:
        The caption lane: ``feed`` the shared mic chunks, then ``start``
        and ``stop`` around the voice session.

    Raises:
        ValueError: If no API key is available from ``api_key`` or the
            ``URUN_API_KEY`` environment variable.
    """
    resolved_api_key = api_key or os.environ.get("URUN_API_KEY")
    if not resolved_api_key:
        raise ValueError(
            "captions need a uRun API key: pass api_key=... or set the "
            "URUN_API_KEY environment variable."
        )
    return UserCaptions(
        api_key=resolved_api_key,
        base_url=base_url,
        model=model,
        on_event=on_event,
        on_error=on_error,
        vad_analyzer=vad_analyzer,
    )
