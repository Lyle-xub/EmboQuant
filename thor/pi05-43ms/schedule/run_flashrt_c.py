import numpy as np


def validate_action(item, action, expected=None):
    if expected is not None and action.shape != expected:
        raise ValueError(f"{item.id} returned {action.shape}, expected {expected}")
    if not np.isfinite(action).all():
        raise ValueError(f"{item.id} returned a nonfinite action")
    return action


def pi05_observation(item):
    return dict(image=item.front224, wrist_image=item.wrist224, state=item.state)
