from unittest.mock import patch

import numpy as np


def invoke_with_noise(model, item):
    noise = item.noise.reshape(10, 32)
    original = np.random.randn
    reads = 0

    def draw(*shape):
        nonlocal reads
        if shape != noise.shape:
            return original(*shape)
        reads += 1
        return noise

    with patch.object(np.random, "randn", draw):
        action = model.infer(dict(image=item.front224, wrist_image=item.wrist224, state=item.state))["actions"]
    if reads != 1:
        raise RuntimeError(f"{item.id}: expected one read of frozen initial noise, got {reads}")
    return np.asarray(action)
