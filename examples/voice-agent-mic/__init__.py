"""The voice-agent microphone example, shipped inside the wheel.

The example is developed at ``examples/voice-agent-mic`` in the repository
and mapped into the wheel here at build time, so the same source serves
both entry points:

- ``python -m urun_pipecat.examples.mic`` from an installed wheel (a thin
  launcher next to the other shipped examples), where the example's module
  resolves its bundled ``microphone`` sibling by package-relative import;
- ``python examples/voice-agent-mic/pipecat_mic.py`` from a checkout, where
  the script's own directory supplies the sibling.
"""
