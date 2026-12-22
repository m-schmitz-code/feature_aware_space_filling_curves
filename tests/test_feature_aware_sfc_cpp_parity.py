"""Parity tests: the compiled curve assembly (feature_aware_sfc_cpp, use_cpp=True) must give
the same curve as the Python assembly for FeatureAwareSFC2D and 3D.

Run from the project root:

    python -m pytest tests/test_feature_aware_sfc_cpp_parity.py
"""

import random
import sys
import traceback

import numpy as np
import pytest

from feature_aware_space_filling_curves.feature_aware_linearization import Graph
from feature_aware_space_filling_curves import feature_aware_sfc_2d as m2
from feature_aware_space_filling_curves import feature_aware_sfc_3d as m3
from feature_aware_space_filling_curves.feature_aware_sfc_2d import FeatureAwareSFC2D
from feature_aware_space_filling_curves.feature_aware_sfc_3d import FeatureAwareSFC3D
from feature_aware_space_filling_curves.sfc_cpp_tables import encode_tables_2d, encode_tables_3d

pytestmark = pytest.mark.skipif(
    m2._feature_aware_sfc_cpp is None, reason="feature_aware_sfc_cpp not built; run scripts/build_cpp.py")


def blob_field(shape, seed, n_blobs=5, noise=0.05):
    """Noise plus Gaussian blobs in [0, 1] (as evaluation/evaluate_runtime.py)."""
    rng = np.random.default_rng(seed)
    field = rng.normal(scale=noise, size=shape)
    coords = np.indices(shape, dtype=np.float64)
    for _ in range(n_blobs):
        center = [rng.uniform(0, s - 1) for s in shape]
        sigma = [rng.uniform(0.08, 0.25) * s for s in shape]
        d2 = sum(((coords[a] - center[a]) / sigma[a]) ** 2 for a in range(len(shape)))
        field += rng.uniform(0.5, 1.0) * np.exp(-0.5 * d2)
    return ((field - field.min()) / (field.max() - field.min() + 1e-8)).astype(np.float32)


def stripes_field(shape, seed):
    """Few distinct values -> many exact ties in the block graph."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 3, size=shape) * 0.5).astype(np.float32)


def check_2d(image, blend):
    a = FeatureAwareSFC2D(image, spatial_blend_weight=blend, use_cpp=True)
    b = FeatureAwareSFC2D(image, spatial_blend_weight=blend, use_cpp=False)
    # The compiled path must actually run (no silent fallback).
    adj, feats = a._create_graph()
    assert a._assemble_curve_cpp(a._region_tour(Graph(adj, feats))) is not None, "C++ 2D path fell back"
    got, ref = a.linearize(), b.linearize()
    assert np.array_equal(got, ref), "2D curve differs from the Python assembly"
    assert a.last_jump_count == b.last_jump_count, "2D jump count differs"


def check_3d(volume, blend, seed=0):
    a = FeatureAwareSFC3D(volume, spatial_blend_weight=blend, seed=seed, use_cpp=True)
    b = FeatureAwareSFC3D(volume, spatial_blend_weight=blend, seed=seed, use_cpp=False)
    random.seed(seed)
    adj, feats = a._create_graph()
    assert a._assemble_curve_cpp(a._region_tour(Graph(adj, feats))) is not None, "C++ 3D path fell back"
    a.warnings = []
    got, ref = a.linearize(), b.linearize()
    assert np.array_equal(got, ref), "3D curve differs from the Python assembly"
    assert a.warnings == b.warnings, f"3D warnings differ: {a.warnings} vs {b.warnings}"
    assert a.voxel_curve == b.voxel_curve, "3D voxel_curve differs"


def test_2d_blobs():
    for seed in range(20):
        for side in (8, 24, 64, 128):
            for blend in (0.0, 0.2, 0.5):
                check_2d(blob_field((side, side), seed * 1000 + side), blend)


def test_2d_rectangular_and_ties():
    for seed in range(10):
        check_2d(blob_field((40, 96), seed), 0.2)
        check_2d(stripes_field((48, 48), seed), 0.2)
        check_2d(np.zeros((32, 32), np.float32), 0.2)


def test_2d_tiny():
    for shape in ((2, 2), (2, 8), (4, 4), (6, 2)):
        check_2d(blob_field(shape, 1), 0.2)


def test_3d_blobs():
    for seed in range(8):
        for side in (4, 8, 16, 24):
            for blend in (0.0, 0.2):
                check_3d(blob_field((side,) * 3, seed * 100 + side), blend)


def test_3d_shapes_seeds_ties():
    check_3d(blob_field((8, 16, 12), 3), 0.2)
    check_3d(stripes_field((12, 12, 12), 4), 0.2)
    for s in (0, 1, 7, 2 ** 40 + 5, -3):
        check_3d(blob_field((16, 16, 16), 11), 0.2, seed=s)


def test_seed_key_matches_cpython():
    # init_by_array key words for random.seed(int)
    assert m3._python_seed_key(0) == [0]
    assert m3._python_seed_key(2 ** 40 + 5) == [5, 256]
    assert m3._python_seed_key(None) is None


def test_tables_encodable():
    assert encode_tables_2d() is not None
    assert encode_tables_3d(m3.regular_lookup, m3.crossing_lookup) is not None


def main():
    if m2._feature_aware_sfc_cpp is None:
        print("feature_aware_sfc_cpp not built; run python scripts/build_cpp.py")
        return 1
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
