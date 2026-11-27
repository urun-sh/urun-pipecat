#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Run the voice-agent microphone example from an installed wheel.

    python -m urun_pipecat.examples.mic --check-mic

The example itself lives at ``examples/voice-agent-mic`` in the repository
and ships inside the wheel as ``urun_pipecat.examples.voice_agent_mic``;
this module is the short ``python -m`` entry point for it.
"""

from urun_pipecat.examples.voice_agent_mic.pipecat_mic import main

if __name__ == "__main__":
    main()
