"""Counter-based replayable randomness.

Every draw is keyed by ``(seed, *parts)`` and hashed to a Generator, so any
sequence/column can be regenerated identically in isolation — the substrate the
``resimulate`` counterfactual needs (fraud/plan.md §7.3). Built in from day one
because retrofitting replayability is a rewrite.
"""

from __future__ import annotations

import hashlib

import numpy as np


def key_rng(seed: int, *parts) -> np.random.Generator:
    h = hashlib.blake2b(repr((seed, *parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))
