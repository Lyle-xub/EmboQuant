import pytest

import test_register_nvfp4 as register
import test_stream_replay as replay
from emboquant.tuner import KernelChoice, candidates


ENGINE = "persistent_register_depth"


def test_depth_candidate_geometry():
    choice = KernelChoice(ENGINE, 2)
    assert choice in candidates(149, 12288, 2048)
    with pytest.raises(ValueError, match="requires CTA group 2"):
        KernelChoice(ENGINE, 1)
    assert choice not in candidates(287, 12288, 2048)


def test_depth_flat_graph_and_affine_correction():
    register.test_register_nvfp4(ENGINE, 2, 149, 2696, 2048)


@pytest.mark.parametrize("channels,fused", [(5184, False), (5128, False), (5128, True)])
def test_depth_guarded_replay(channels, fused):
    # More than twenty clusters wrap both metadata slots. The plain stores
    # exercise both the swizzled 3-D and the partial-column 2-D descriptor.
    replay.check_guarded_replay(ENGINE, 2, 149, channels, 2048, fused=fused)


def test_depth_concurrent_streams():
    replay.test_two_streams_share_only_weight_bank(ENGINE, 2, 149, 5128, 2048)
