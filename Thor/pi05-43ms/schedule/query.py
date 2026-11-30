from unittest.mock import patch

import numpy as np


def infer_with_noise(model, observation, noise):
    if noise is None:
        return model.infer(observation)
    noise = np.asarray(noise).reshape(10, 32)
    original = np.random.randn
    reads = 0

    def draw(*shape):
        nonlocal reads
        if shape != noise.shape:
            return original(*shape)
        reads += 1
        return noise

    with patch.object(np.random, "randn", draw):
        result = model.infer(observation)
    if reads != 1:
        raise RuntimeError(f"Expected one read of initial noise, got {reads}")
    return result


def invoke_with_noise(model, item):
    observation = dict(image=item.front224, wrist_image=item.wrist224, state=item.state)
    return np.asarray(infer_with_noise(model, observation, item.noise)["actions"])
