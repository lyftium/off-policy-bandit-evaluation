"""Replay must match on (item, slot), not on the item alone."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cbope.replay import replay


@dataclass
class L:
    x: np.ndarray
    action: np.ndarray
    position: np.ndarray
    reward: np.ndarray

    def __len__(self):
        return len(self.action)


class PairPolicy:
    """Returns a fixed (item, slot) per round, in order."""

    def __init__(self, choices):
        self.choices = list(choices)
        self.i = 0
        self.updates = []

    def select(self, x):
        c = self.choices[self.i]
        self.i += 1
        return c

    def update(self, a, x, r):
        self.updates.append((int(a), float(r)))


class ItemPolicy:
    def __init__(self, choices):
        self.choices = list(choices)
        self.i = 0
        self.updates = []

    def select(self, x):
        c = self.choices[self.i]
        self.i += 1
        return c

    def update(self, a, x, r):
        self.updates.append((int(a), float(r)))


def _multi_slot():
    # Same item 7 logged in slots 0, 1, 2; item 3 in slot 1.
    action = np.array([7, 7, 7, 3])
    position = np.array([0, 1, 2, 1])
    reward = np.array([1.0, 0.0, 1.0, 1.0])
    x = np.eye(3)[position]
    return L(x=x, action=action, position=position, reward=reward)


def test_pair_policy_matches_only_when_item_and_slot_agree():
    logs = _multi_slot()
    # round 0: (7, 0) exact match -> reward 1
    # round 1: (7, 0) item matches but slot 0 != logged slot 1 -> no match
    # round 2: (7, 2) exact match -> reward 1
    # round 3: (7, 1) slot matches but item differs -> no match
    pol = PairPolicy([(7, 0), (7, 0), (7, 2), (7, 1)])
    matched = replay(pol, logs)
    np.testing.assert_array_equal(matched, [1.0, 1.0])
    assert pol.updates == [(7, 1.0), (7, 1.0)]


def test_pair_policy_same_item_wrong_slot_never_updates():
    logs = _multi_slot()
    pol = PairPolicy([(7, 2), (7, 2), (7, 0), (3, 0)])
    matched = replay(pol, logs)
    assert len(matched) == 0
    assert pol.updates == []


def test_slot_aware_reward_and_count():
    logs = _multi_slot()
    # Policy always names slot 1: only round 1 (item 7, slot 1, reward 0) and
    # round 3 (item 3, slot 1, reward 1) can match.
    pol = PairPolicy([(7, 1), (7, 1), (7, 1), (3, 1)])
    matched = replay(pol, logs)
    np.testing.assert_array_equal(matched, [0.0, 1.0])
    assert len(matched) == 2 and matched.mean() == 0.5


def test_item_only_policy_decides_for_logged_slot():
    logs = _multi_slot()
    # Item-only choices act on the slot of the event being replayed, so the
    # slot condition holds and matching reduces to item equality.
    pol = ItemPolicy([7, 7, 3, 3])
    matched = replay(pol, logs)
    np.testing.assert_array_equal(matched, [1.0, 0.0, 1.0])


def test_logs_without_position_match_on_item():
    class Stub:
        action = np.array([1, 2, 1])
        reward = np.array([0.0, 1.0, 1.0])

        def __len__(self):
            return 3

    pol = ItemPolicy([1, 1, 1])
    matched = replay(pol, Stub(), features=np.ones((3, 1)))
    np.testing.assert_array_equal(matched, [0.0, 1.0])
