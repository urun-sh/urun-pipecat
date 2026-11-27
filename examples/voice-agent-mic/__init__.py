#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The voice-agent microphone example, shipped inside the wheel.

The example's modules import each other by bare name (``from microphone
import ...``) so they also run as plain scripts from this directory. When
the package is imported — as ``python -m urun_pipecat.examples.mic`` from
an installed wheel does — this directory is appended to sys.path so the
bare import keeps resolving to the sibling module. Appended, not
prepended, so it cannot shadow the user's own modules.
"""

import sys
from pathlib import Path

_EXAMPLE_DIR = str(Path(__file__).resolve().parent)
if _EXAMPLE_DIR not in sys.path:
    sys.path.append(_EXAMPLE_DIR)
