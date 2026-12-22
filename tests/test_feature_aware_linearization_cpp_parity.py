"""Parity tests: the compiled core (use_cpp=True) must reproduce the Python
implementation's tour and stats exactly.

Run from the project root:

    python -m pytest tests/test_feature_aware_linearization_cpp_parity.py
"""

import sys
import traceback

import numpy as np
import pytest

from feature_aware_space_filling_curves.feature_aware_linearization import FeatureAwareLinearization, Graph

try:
    from feature_aware_space_filling_curves import feature_aware_linearization_cpp  # noqa: F401
    HAVE_CPP = True
except ImportError:
    HAVE_CPP = False

pytestmark = pytest.mark.skipif(
    not HAVE_CPP, reason="feature_aware_linearization_cpp not built; run scripts/build_cpp.py")


def grid_graph(h, w, d=3, seed=0, smooth=False):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(h, w, d))
    if smooth:
        # Cheap smoothing so clusters have real spatial structure.
        for _ in range(4):
            base = 0.5 * base + 0.125 * (
                np.roll(base, 1, 0) + np.roll(base, -1, 0)
                + np.roll(base, 1, 1) + np.roll(base, -1, 1)
            )
    adj, feats = {}, []
    for i in range(h):
        for j in range(w):
            adj[(i, j)] = [
                (i + di, j + dj)
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= i + di < h and 0 <= j + dj < w
            ]
            feats.append(base[i, j])
    return Graph(adj, np.array(feats))


def random_connected_graph(n, extra_edges, d=3, seed=0):
    rng = np.random.default_rng(seed)
    adj = {i: set() for i in range(n)}
    order = rng.permutation(n)
    for a, b in zip(order, order[1:]):  # random spanning tree
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    for _ in range(extra_edges):
        a, b = rng.integers(0, n, size=2)
        if a != b:
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))
    return Graph({k: sorted(v) for k, v in adj.items()}, rng.normal(size=(n, d)))


def assert_parity(graph, **kwargs):
    ref = FeatureAwareLinearization(graph, use_cpp=False, **kwargs)
    got = FeatureAwareLinearization(graph, use_cpp=True, **kwargs)
    assert got.cpp_active() and not ref.cpp_active()
    tour_ref = ref._perform_hierarchical_region_growing(graph)
    tour_got = got._perform_hierarchical_region_growing(graph)
    assert tour_got == tour_ref, "compiled tour diverged from the Python tour"
    assert got.stats == ref.stats, f"stats differ: {got.stats} vs {ref.stats}"


def test_grid_default_seed0():
    assert_parity(grid_graph(24, 24, seed=0))


def test_grid_default_seed1():
    assert_parity(grid_graph(24, 24, seed=1))


def test_grid_default_seed2():
    assert_parity(grid_graph(24, 24, seed=2))


def test_grid_smooth_features():
    assert_parity(grid_graph(32, 32, smooth=True, seed=3))


def test_grid_high_dim():
    assert_parity(grid_graph(20, 20, d=32, seed=4))


def test_grid_single_dim_features():
    assert_parity(grid_graph(20, 20, d=1, seed=5))


def test_rectangular_grid():
    assert_parity(grid_graph(8, 60, seed=6))


def test_random_graph():
    assert_parity(random_connected_graph(600, 900, seed=7))


def test_no_stored_hierarchy():
    assert_parity(grid_graph(16, 16, seed=9), use_stored_hierarchy=False)


def test_safe_mode():
    # safe_mode runs Python with every invariant check; same curve as C++.
    g = grid_graph(16, 16, seed=12)
    checked = FeatureAwareLinearization(g, use_cpp=True)
    checked.safe_mode = True
    assert not checked.cpp_active()
    assert checked.linearize() == FeatureAwareLinearization(g, use_cpp=True).linearize()


def test_smooth_grids_and_random_graphs():
    # Smooth fields give many near-ties in the centroid order.
    for stored in (True, False):
        for seed in range(4):
            assert_parity(grid_graph(40, 40, d=1, seed=seed, smooth=True),
                          use_stored_hierarchy=stored)
            assert_parity(random_connected_graph(300, 200, seed=seed),
                          use_stored_hierarchy=stored)


def test_thin_and_small_grids():
    assert_parity(grid_graph(1, 50, seed=0))
    assert_parity(grid_graph(2, 2, seed=0))


def test_tiny_graphs():
    for n in (2, 3, 4):
        assert_parity(random_connected_graph(n, 0, seed=n))


def main():
    if not HAVE_CPP:
        print("feature_aware_linearization_cpp not built; run: python scripts/build_cpp.py")
        return 1
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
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
