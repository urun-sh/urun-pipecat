import asyncio
import base64
import os

import aiohttp

URL = "wss://inference.urun.sh/v1/realtime?model=voice-agent"
RATE = 24000


async def race(*coroutines):
    tasks = [asyncio.create_task(c) for c in coroutines]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def talk(mic, play, *, url=URL):
    key = os.environ["URUN_API_KEY"]
    # No dial until the audio transport has delivered its first frame.
    await asyncio.wait_for(anext(mic), 10)
    print("Mic frames received. Connecting to URUN (60s total, no retries).", flush=True)
    deadline = asyncio.timeout(60)
    try:
        async with deadline, aiohttp.ClientSession() as http:
            async with http.ws_connect(url, headers={"Authorization": f"Bearer {key}"}) as ws:
                print("WebSocket open. Waiting for session.created.", flush=True)

                async def send():
                    async for pcm in mic:
                        await ws.send_json(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(pcm).decode(),
                            }
                        )

                async def receive():
                    while True:
                        event = await ws.receive_json()
                        kind = event["type"]
                        if kind == "session.created":
                            print("Ready. Speak, then pause.", flush=True)
                        elif kind == "session.queued":
                            print("Queued for capacity.", flush=True)
                        elif kind in ("response.output_audio.delta", "response.audio.delta"):
                            await play(base64.b64decode(event["delta"], validate=True))
                        elif kind.endswith("audio_transcript.done"):
                            print("Agent:", event.get("transcript", ""), flush=True)
                        elif kind == "response.done":
                            print("Response:", event["response"].get("status"), flush=True)
                        elif kind == "error":
                            raise RuntimeError(event.get("error"))

                await race(send(), receive())
    except TimeoutError:
        if not deadline.expired():
            raise
        print("60-second session window ended.")
