#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Installable uRun Pipecat examples.

Each module here is a runnable example (``python -m
urun_pipecat.examples.<name>``) built on the three uRun services. They ship
inside the package, so a plain ``pip install urun-pipecat`` is enough to try
them; the ``example`` extra installs the transports they need::

    pip install "urun-pipecat[example]"
"""
