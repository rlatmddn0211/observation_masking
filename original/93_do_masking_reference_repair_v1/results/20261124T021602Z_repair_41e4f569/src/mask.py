"""Observation-window masking shared by file checks and the worker."""
import numpy as np


def mask_fields(observations, arm):
    if observations.ndim != 3 or observations.shape[1:] != (32, 43):
        raise ValueError("Expected a batch of 32 original 43D observations")
    flags = np.zeros((len(observations), 32, 2), dtype=np.float32)
    if arm == "PRE":
        flags[:, 8:16, 0] = 1
    elif arm == "POST":
        flags[:, 16:24, 0] = 1
    elif arm != "FULL":
        raise ValueError("Unexpected auxiliary arm")
    flags[:, 1:, 1] = flags[:, :-1, 0]
    result = observations.copy()
    result[:, :, :18][flags[:, :, 0].astype(bool)] = 0
    result[:, :, 18:36][flags[:, :, 1].astype(bool)] = 0
    return result, flags


def validate_masks(observations):
    if not np.array_equal(observations[:, 1:, 18:36], observations[:, :-1, :18]):
        raise ValueError("Previous-frame fields differ from the recorded source")
    for arm, hidden_times in (("FULL", []), ("PRE", list(range(8, 16))),
                              ("POST", list(range(16, 24)))):
        values, flags = mask_fields(observations, arm)
        current_mask = flags[:, :, 0].astype(bool)
        previous_mask = flags[:, :, 1].astype(bool)
        if np.flatnonzero(current_mask[0]).tolist() != hidden_times:
            raise ValueError("Wrong physical observation times masked")
        if not np.all(current_mask.sum(axis=1) == len(hidden_times)):
            raise ValueError("Mask counts vary across paired windows")
        if np.any(values[:, :, :18][current_mask]) or np.any(values[:, :, 18:36][previous_mask]):
            raise ValueError("Masked state survives in current or duplicated fields")
        if not np.array_equal(values[:, :, :18][~current_mask], observations[:, :, :18][~current_mask]):
            raise ValueError("Visible current observation changed")
        if not np.array_equal(values[:, :, 18:36][~previous_mask], observations[:, :, 18:36][~previous_mask]):
            raise ValueError("Visible previous observation changed")
        if not np.array_equal(values[:, :, 36:], observations[:, :, 36:]):
            raise ValueError("Goal or task encoding changed")
