"""FeatureAwareSFC2D.linearization_stages() must match linearize()."""

import numpy as np
import pytest

from feature_aware_space_filling_curves import FeatureAwareSFC2D


@pytest.mark.parametrize("shape", [(8, 8), (12, 20), (16, 10, 3)])
def test_stages_match_linearize(shape):
    image = np.random.default_rng(0).random(shape).astype(np.float32)
    sfc = FeatureAwareSFC2D(image, spatial_blend_weight=0.2)
    stages = sfc.linearization_stages()

    height, width = shape[:2]
    assert len(stages.adjacency_list) == len(stages.features) == (height // 2) * (width // 2)
    assert set(stages.block_tour) == set(stages.adjacency_list)
    assert sorted(stages.curve) == [(i, j) for i in range(height) for j in range(width)]
    indices = [i * width + j for i, j in stages.curve]
    assert indices == sfc.linearize().tolist()


def test_stages_reject_odd_size():
    with pytest.raises(ValueError):
        FeatureAwareSFC2D(np.zeros((5, 4))).linearization_stages()
