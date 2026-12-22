"""Run every example of test_feature_aware_linearization_cpp_parity.py through the Python path in safe_mode.

safe_mode verifies the algorithm's invariants at every split (partition,
connectivity, borders, single occurrence, adjacent chain) and on the final
curve (jumps land next to their pivot, every region is contiguous). Each
example must pass all checks and give the same curve and stats as the
compiled core.

Run from the project root:

    python -m pytest tests/test_feature_aware_linearization_safe_mode.py
"""

import sys

import pytest

from . import test_feature_aware_linearization_cpp_parity as parity
from feature_aware_space_filling_curves.feature_aware_linearization import FeatureAwareLinearization


def assert_safe(graph, **kwargs):
    checked = FeatureAwareLinearization(graph, use_cpp=False, **kwargs)
    checked.safe_mode = True
    assert not checked.cpp_active()
    curve = checked.linearize()  # raises RuntimeError on any violated invariant
    assert sorted(map(repr, curve)) == sorted(map(repr, graph.adjacency_list)), \
        "curve is not a permutation of the nodes"
    if parity.HAVE_CPP:
        fast = FeatureAwareLinearization(graph, use_cpp=True, **kwargs)
        assert fast.linearize() == curve, "safe-mode curve differs from the compiled curve"
        assert fast.stats == checked.stats, f"stats differ: {fast.stats} vs {checked.stats}"


PARITY_EXAMPLES = sorted(name for name, fn in vars(parity).items()
                         if name.startswith("test_") and callable(fn))


@pytest.mark.parametrize("example", PARITY_EXAMPLES)
def test_safe_mode_example(example, monkeypatch):
    if example == "test_safe_mode" and not parity.HAVE_CPP:
        pytest.skip("needs the compiled core")
    # The parity examples call the module-level assert_parity; route them here.
    monkeypatch.setattr(parity, "assert_parity", assert_safe)
    getattr(parity, example)()


def main():
    # The parity examples call the module-level assert_parity; route them here.
    parity.assert_parity = assert_safe
    if not parity.HAVE_CPP:
        print("feature_aware_linearization_cpp not built: checking invariants only, no comparison with C++.")
    tests = [(name, fn) for name, fn in sorted(vars(parity).items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            parity.traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
