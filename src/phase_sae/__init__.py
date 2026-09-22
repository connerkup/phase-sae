"""PhaseSAE: Time-Division Multiplexed Dictionary Learning for Memory-Efficient Mechanistic Interpretability.

Reference implementation by Conner Kupferberg (2026).
"""

from phase_sae.models import PhaseMultiplexedSAE, PhaseSAEConfig
from phase_sae.anytime import AnytimeSAE

__version__ = "0.1.0"
__author__ = "Conner Kupferberg"

__all__ = [
    "PhaseMultiplexedSAE",
    "PhaseSAEConfig",
    "AnytimeSAE",
]
