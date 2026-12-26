"""Replay evaluation (Li et al., 2011): unbiased for uniformly-random logs."""
from __future__ import annotations

import numpy as np

from .data import Logs


def _split_choice(choice, logged_slot):
    """Return (item, slot) chosen by the policy for the current logged event.

    A policy may return an item id, or an ``(item, slot)`` pair. An item-only
    choice is a decision for the slot of the event being replayed, i.e. the
    slot encoded in that event's context, so its slot is the logged slot.
    """
    if isinstance(choice, tuple):
        if len(choice) != 2:
            raise ValueError("policy choice tuple must be (item, slot)")
        return int(choice[0]), int(choice[1])
    return int(choice), None if logged_slot is None else int(logged_slot)


def replay(policy, logs: Logs, features: np.ndarray | None = None, seed: int = 0):
    """Stream logs in time order; keep only rounds where the policy agrees with
    the logger on both the item and the slot, and learn from them.

    A round matches only when the chosen item equals the logged item and the
    chosen slot equals the logged ``position``. Returns matched rewards (in
    order). Logs without a ``position`` field (single-slot stubs) match on the
    item only.
    """
    feats = logs.x if features is None else features
    positions = getattr(logs, "position", None)
    rewards = []
    for i in range(len(logs)):
        logged_slot = None if positions is None else int(positions[i])
        item, slot = _split_choice(policy.select(feats[i]), logged_slot)
        item_match = item == int(logs.action[i])
        slot_match = logged_slot is None or slot == logged_slot
        if item_match and slot_match:
            r = logs.reward[i]
            policy.update(item, feats[i], r)
            rewards.append(r)
    return np.asarray(rewards)
