"""One explicit bottle-centre frame contract shared by FK/IK and task tensors.

Defaults deliberately retain the original geometry seed. A contact-calibrated
frame is selected only through a seed/config containing its explicit offsets.
All values are metres in each named hand-palm actor frame, order left/right.
"""
from __future__ import annotations

import math

DEFAULT_GRASP_OFFSETS_PALM_M = {
    'left': (.125, -.040, 0.),
    'right': (.125, .040, 0.),
}


def normalize_grasp_offsets(mapping=None):
    source = DEFAULT_GRASP_OFFSETS_PALM_M if mapping is None else mapping
    if set(source) != {'left', 'right'}:
        raise ValueError('Grasp offsets require exactly left and right palm frames')
    result = {}
    for side in ('left', 'right'):
        values = [float(value) for value in source[side]]
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError(f'{side} grasp offset must be three finite metre values')
        if math.sqrt(sum(value * value for value in values)) > .3:
            raise ValueError(f'{side} grasp offset exceeds plausible hand geometry; expected metres')
        result[side] = values
    return result


def seed_grasp_offsets(seed):
    """Older inputs without this field retain the old geometric convention."""
    return normalize_grasp_offsets(seed.get('grasp_offsets_palm_m'))
