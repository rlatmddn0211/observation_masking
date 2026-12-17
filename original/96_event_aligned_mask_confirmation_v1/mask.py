"""Matched temporal masks and the common true-event indicator."""
from __future__ import annotations

import numpy as np


def mask_fields(observations, arm, event_offset, shuffle_offset, event_marker):
    if observations.ndim != 3 or observations.shape[1:] != (32, 43):
        raise ValueError("Expected original 32-by-43 observations")
    positions = np.arange(32)[None, :]
    flags = np.zeros((len(observations), 32, 3), dtype=np.float32)
    if arm in ("POST", "SHUFFLE"):
        starts = event_offset if arm == "POST" else shuffle_offset
        current = positions - starts[:, None]
        flags[:, :, 0] = (0 <= current) & (current < 8)
    elif arm != "FULL":
        raise ValueError(f"Unexpected arm: {arm}")
    flags[:, 1:, 1] = flags[:, :-1, 0]
    flags[:, :, 2] = event_marker
    result = observations.copy()
    result[:, :, :18][flags[:, :, 0].astype(bool)] = 0
    result[:, :, 18:36][flags[:, :, 1].astype(bool)] = 0
    return result, flags


def certify(data):
    x = data["observations"]
    require = np.testing.assert_array_equal
    require(x[:, 1:, 18:36], x[:, :-1, :18])
    event = data["event_offset"]
    shuffle = data["shuffle_offset"]
    marker = data["event_marker"]
    require(np.where(marker)[1], event)
    require(marker.sum(axis=1), np.ones(len(x)))
    for arm, starts in (("FULL", None), ("SHUFFLE", shuffle), ("POST", event)):
        actual, flags = mask_fields(x, arm, event, shuffle, marker)
        expected = np.zeros((len(x), 32), dtype=bool)
        if starts is not None:
            for idx, start in enumerate(starts):
                expected[idx, start:start + 8] = True
        prior = np.column_stack((np.zeros(len(x), dtype=bool), expected[:, :-1]))
        require(flags[:, :, 0], expected)
        require(flags[:, :, 1], prior)
        require(flags[:, :, 2], marker)
        require(actual[:, :, :18][expected], 0)
        require(actual[:, :, 18:36][prior], 0)
        require(actual[:, :, :18][~expected], x[:, :, :18][~expected])
        require(actual[:, :, 18:36][~prior], x[:, :, 18:36][~prior])
        require(actual[:, :, 36:], x[:, :, 36:])
    return {"archive_rows": len(x), "physical_mask_steps": 8, "common_event_channel": True,
            "previous_frame_duplicate_removed": True, "goal_and_task_unchanged": True}
