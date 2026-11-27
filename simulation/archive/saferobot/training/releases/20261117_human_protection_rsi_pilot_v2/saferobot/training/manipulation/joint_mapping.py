"""Semantic joint groups; bind to actual articulation names, never tensor indices.

The v1.2 velocity-height export controls 12 leg joints. The separate velocity
history export controls 14 joints including waist roll/pitch. Keep these two
controller contracts distinct.
"""
from __future__ import annotations

SIDES = ('left', 'right')
ARM_SUFFIXES = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                'wrist_roll', 'wrist_pitch', 'wrist_yaw')
FINGER_SUFFIXES = ('thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1',
                   'middle_0', 'middle_1')
LEG_SUFFIXES = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
LEGS_12 = tuple(f'{side}_{part}_joint' for side in SIDES for part in LEG_SUFFIXES)
WAIST_3 = ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')
ARMS_14 = tuple(f'{side}_{part}_joint' for side in SIDES for part in ARM_SUFFIXES)
FINGERS_14 = tuple(f'{side}_hand_{part}_joint' for side in SIDES for part in FINGER_SUFFIXES)
BODY_29 = LEGS_12 + WAIST_3 + ARMS_14
ALL_43 = BODY_29 + FINGERS_14
VELOCITY_HEIGHT_LOWER_12 = LEGS_12
VELOCITY_HEIGHT_UPPER_31 = WAIST_3 + ARMS_14 + FINGERS_14
VELOCITY_HISTORY_LOWER_14 = LEGS_12 + ('waist_roll_joint', 'waist_pitch_joint')
VELOCITY_HISTORY_UPPER_29 = ('waist_yaw_joint',) + ARMS_14 + FINGERS_14
FINGERTIP_LINKS = tuple(f'{side}_hand_{part}_link' for side in SIDES
                       for part in ('thumb_2', 'index_1', 'middle_1'))


def joint_indices(actual_names, requested_names):
    """Fail on a missing or duplicate name rather than silently dropping a DOF."""
    if len(actual_names) != len(set(actual_names)):
        raise ValueError('Articulation joint names are not unique')
    missing = sorted(set(requested_names) - set(actual_names))
    if missing:
        raise ValueError('Missing standard G1 joints: '+', '.join(missing))
    lookup = {name: i for i, name in enumerate(actual_names)}
    return [lookup[name] for name in requested_names]


def control_partition(actual_names, controller='velocity_height'):
    if controller == 'velocity_height':
        lower, upper = VELOCITY_HEIGHT_LOWER_12, VELOCITY_HEIGHT_UPPER_31
    elif controller == 'velocity_history':
        lower, upper = VELOCITY_HISTORY_LOWER_14, VELOCITY_HISTORY_UPPER_29
    else:
        raise ValueError(controller)
    if set(lower) & set(upper):
        raise RuntimeError('Upper and lower controllers overlap')
    joint_indices(actual_names, ALL_43)
    return dict(lower_names=lower, upper_names=upper,
                lower_indices=joint_indices(actual_names, lower),
                upper_indices=joint_indices(actual_names, upper))


def migrate_legacy_upper_seed(legacy):
    """Only a pose seed: new wrist joints and hand geometry require FK/IK repair.

    No 23-DOF lower-body policy is migrated or truncated by this function.
    """
    result = dict.fromkeys(VELOCITY_HEIGHT_UPPER_31, 0.)
    result['waist_yaw_joint'] = float(legacy.get('torso_joint', 0.))
    fingers = {'zero':'thumb_0', 'one':'thumb_1', 'two':'thumb_2',
               'three':'index_0', 'four':'index_1', 'five':'middle_0', 'six':'middle_1'}
    for side in SIDES:
        for part in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw'):
            name=f'{side}_{part}_joint'
            result[name]=float(legacy.get(name, 0.))
        result[f'{side}_elbow_joint']=float(legacy.get(f'{side}_elbow_pitch_joint', 0.))
        result[f'{side}_wrist_roll_joint']=float(legacy.get(f'{side}_elbow_roll_joint', 0.))
        for old,new in fingers.items():
            result[f'{side}_hand_{new}_joint']=float(legacy.get(f'{side}_{old}_joint', 0.))
    return result
