"""Connectivity / coverage tests for the 2D SFC block-linearization lookup tables.

The 2D linearizer in ``src/feature_aware_space_filling_curves/feature_aware_sfc_2d.py`` turns a tour over
2x2 super-pixel blocks into a pixel-level space-filling curve.  Each block is
linearized from one of three lookup tables, keyed by a 4-character string over the
directions (up, right, down, left):

    linearization_regular              io-key,  chars in {i, o, x}
    linearization_crossing             ioe-key, chars in {i, o, e, x}
    crossing_excursion_insert_positions   same ioe-keys as linearization_crossing

  * ``i`` = the direction of the predecessor block (tour enters from here)
  * ``o`` = the direction of the successor block  (tour leaves towards here)
  * ``e`` = the direction of a one-block branching / excursion off the crossing
  * ``x`` = unused direction

This module checks two independent properties:

1. COVERAGE - the tables cover *exactly* the set of combinations the assembler can
   ever ask for.  With a predecessor (``i``) and a successor (``o``) always present,
   this is:
       - regular : <=1 `i`, <=1 `o`, at least one of them  -> 20 keys
       - crossing: exactly 1 `i`, 1 `o`, and 1 or 2 `e`     -> 24 + 12 = 36 keys
   We assert the tables contain these and nothing else, and that every insert-position
   list has one entry per excursion.

2. CONNECTIVITY - for every key we build a *minimal* block tour that provokes exactly
   that configuration: a predecessor block (modelled as an ``oxxx``-style start block),
   the block under test in the centre, one-element branchings for every ``e``, and a
   successor block (modelled as an ``ixxx``-style end block).  We run the real
   assembler on that tour and confirm the produced pixel path is 8-connected
   (no discontinuities / jumps) and visits every pixel of every involved block once.

Run directly (``python -m tests.test_feature_aware_sfc_2d_connectivity``) for a report, or via
pytest.
"""

import itertools
import sys

import numpy as np

from feature_aware_space_filling_curves.feature_aware_sfc_2d import (
    FeatureAwareSFC2D,
    linearization_regular,
    linearization_crossing,
    crossing_excursion_insert_positions,
)

# Direction slot order used throughout the module: up, right, down, left.
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
DIR_DELTA = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}
DIR_NAME = {UP: "up", RIGHT: "right", DOWN: "down", LEFT: "left"}


# ----------------------------------------------------------------------------
# Enumeration of every combination the assembler can request.
# ----------------------------------------------------------------------------
def _key_from_slots(in_idx, out_idx, exc_idxs):
    chars = ["x", "x", "x", "x"]
    if in_idx is not None:
        chars[in_idx] = "i"
    for e in exc_idxs:
        chars[e] = "e"
    if out_idx is not None:
        chars[out_idx] = "o"
    return "".join(chars)


def expected_regular_keys():
    """<=1 in, <=1 out, at least one present, in != out."""
    keys = set()
    slots = [UP, RIGHT, DOWN, LEFT]
    options = slots + [None]
    for in_idx in options:
        for out_idx in options:
            if in_idx is None and out_idx is None:
                continue
            if in_idx is not None and in_idx == out_idx:
                continue
            keys.add(_key_from_slots(in_idx, out_idx, ()))
    return keys


def expected_crossing_keys():
    """Exactly one in, one out, and 1 or 2 excursions on the remaining slots."""
    keys = set()
    slots = [UP, RIGHT, DOWN, LEFT]
    for in_idx, out_idx in itertools.permutations(slots, 2):
        remaining = [s for s in slots if s not in (in_idx, out_idx)]
        for exc_count in (1, 2):
            for exc_idxs in itertools.combinations(remaining, exc_count):
                keys.add(_key_from_slots(in_idx, out_idx, exc_idxs))
    return keys


# ----------------------------------------------------------------------------
# Minimal tour construction for a single key.
# ----------------------------------------------------------------------------
def _neighbor(block, idx):
    di, dj = DIR_DELTA[idx]
    return (block[0] + di, block[1] + dj)


def _parse_key(key):
    in_idx = key.index("i") if "i" in key else None
    out_idx = key.index("o") if "o" in key else None
    exc_idxs = [i for i, c in enumerate(key) if c == "e"]
    return in_idx, out_idx, exc_idxs


def build_regular_tour(key, centre):
    """[pred, centre, succ] - pred/succ omitted when the direction is absent."""
    in_idx, out_idx, _ = _parse_key(key)
    tour = []
    if in_idx is not None:
        tour.append(_neighbor(centre, in_idx))
    tour.append(centre)
    if out_idx is not None:
        tour.append(_neighbor(centre, out_idx))
    return tour


def build_crossing_tour(key, centre):
    """[pred, C, exc1, C, (exc2, C,) succ] - each excursion re-visits the crossing."""
    in_idx, out_idx, exc_idxs = _parse_key(key)
    tour = []
    if in_idx is not None:
        tour.append(_neighbor(centre, in_idx))
    tour.append(centre)
    for e in exc_idxs:
        tour.append(_neighbor(centre, e))
        tour.append(centre)
    if out_idx is not None:
        tour.append(_neighbor(centre, out_idx))
    return tour


# ----------------------------------------------------------------------------
# Assembly + connectivity checking.
# ----------------------------------------------------------------------------
# Block grid big enough that the centre block (2, 2) has a neighbour on every
# side; pixel grid is twice the block grid.
BLOCK_GRID = 5
CENTRE = (2, 2)


def _make_linearizer():
    image = np.zeros((BLOCK_GRID * 2, BLOCK_GRID * 2), dtype=np.float32)
    return FeatureAwareSFC2D(image)


def _block_pixels(linearizer, block):
    return set(linearizer._block_pixel_map(block).values())


class CaseResult:
    def __init__(self, key, kind):
        self.key = key
        self.kind = kind
        self.errors = []
        self.diagonal_steps = 0

    @property
    def ok(self):
        return not self.errors


def check_case(key, kind):
    """Exercise one key end-to-end and validate the produced pixel path."""
    result = CaseResult(key, kind)
    linearizer = _make_linearizer()

    if kind == "regular":
        tour = build_regular_tour(key, CENTRE)
    else:
        tour = build_crossing_tour(key, CENTRE)

    unique_blocks = set(tour)
    expected_pixels = set()
    for block in unique_blocks:
        expected_pixels |= _block_pixels(linearizer, block)
    n_expected = len(expected_pixels)

    try:
        curve = linearizer._assemble_curve(tour)
    except Exception as exc:  # noqa: BLE001 - any failure is a reportable defect
        result.errors.append(f"assembler raised {type(exc).__name__}: {exc}")
        return result

    # The assembler appends grid fill-in pixels *after* the real segments, so the
    # first n_expected pixels are exactly our tour's blocks.
    if len(curve) < n_expected:
        result.errors.append(
            f"assembler produced {len(curve)} pixels, expected at least {n_expected}"
        )
        return result

    segment = curve[:n_expected]

    # (a) every involved block pixel is visited exactly once
    if len(set(segment)) != len(segment):
        result.errors.append("duplicate pixels within the assembled segment")
    if set(segment) != expected_pixels:
        missing = expected_pixels - set(segment)
        extra = set(segment) - expected_pixels
        result.errors.append(
            f"segment pixel set mismatch (missing={sorted(missing)}, extra={sorted(extra)})"
        )

    # (b) 8-connectivity: every consecutive step must be a valid step
    for a, b in zip(segment, segment[1:]):
        if not linearizer._is_valid_step(a, b):
            result.errors.append(
                f"discontinuity (not 8-connected) between {a} and {b}"
            )
        elif linearizer._is_diagonal_step(a, b):
            result.diagonal_steps += 1

    # (c) the assembler actually built the key we intended to test
    if kind == "regular":
        io = linearizer.last_regular_block_io.get(CENTRE)
        generated = io.get("io_key") if io else None
    else:
        io = linearizer.last_crossing_block_io.get(CENTRE)
        generated = io.get("ioe_key") if io else None
    if generated != key:
        result.errors.append(
            f"tour exercised key '{generated}', not the intended '{key}'"
        )

    return result


# ----------------------------------------------------------------------------
# Coverage checks (table == exactly the enumerated combinations).
# ----------------------------------------------------------------------------
def coverage_report():
    lines = []
    ok = True

    exp_reg = expected_regular_keys()
    got_reg = set(linearization_regular)
    if got_reg != exp_reg:
        ok = False
        lines.append("REGULAR table coverage mismatch:")
        lines.append(f"  missing: {sorted(exp_reg - got_reg)}")
        lines.append(f"  extra  : {sorted(got_reg - exp_reg)}")
    else:
        lines.append(f"REGULAR  : all {len(exp_reg)} combinations covered, no extras.")

    exp_cross = expected_crossing_keys()
    got_cross = set(linearization_crossing)
    if got_cross != exp_cross:
        ok = False
        lines.append("CROSSING table coverage mismatch:")
        lines.append(f"  missing: {sorted(exp_cross - got_cross)}")
        lines.append(f"  extra  : {sorted(got_cross - exp_cross)}")
    else:
        lines.append(f"CROSSING : all {len(exp_cross)} combinations covered, no extras.")

    got_insert = set(crossing_excursion_insert_positions)
    if got_insert != got_cross:
        ok = False
        lines.append("INSERT-POSITION keys differ from crossing keys:")
        lines.append(f"  crossing-only: {sorted(got_cross - got_insert)}")
        lines.append(f"  insert-only  : {sorted(got_insert - got_cross)}")
    else:
        lines.append("INSERT   : one insert-position list per crossing key.")

    # every insert list length matches the number of excursions in its key
    for key, positions in crossing_excursion_insert_positions.items():
        if len(positions) != key.count("e"):
            ok = False
            lines.append(
                f"INSERT   : key '{key}' has {key.count('e')} excursions "
                f"but {len(positions)} insert positions {positions}"
            )

    return ok, lines


# ----------------------------------------------------------------------------
# pytest entry points
# ----------------------------------------------------------------------------
def test_table_coverage():
    ok, lines = coverage_report()
    assert ok, "\n".join(lines)


def test_regular_configurations_are_8_connected():
    failures = []
    for key in sorted(expected_regular_keys()):
        result = check_case(key, "regular")
        if not result.ok:
            failures.append(f"[regular {key}] " + "; ".join(result.errors))
    assert not failures, "\n".join(failures)


def test_crossing_configurations_are_8_connected():
    failures = []
    for key in sorted(expected_crossing_keys()):
        result = check_case(key, "crossing")
        if not result.ok:
            failures.append(f"[crossing {key}] " + "; ".join(result.errors))
    assert not failures, "\n".join(failures)


# ----------------------------------------------------------------------------
# Standalone runner
# ----------------------------------------------------------------------------
def main():
    print("=" * 74)
    print("SFC 2D linearization - coverage & connectivity test")
    print("=" * 74)

    cov_ok, cov_lines = coverage_report()
    print("\n[1] Table coverage")
    for line in cov_lines:
        print("    " + line)

    print("\n[2] Per-configuration connectivity")
    all_results = []
    for kind, keys in (
        ("regular", sorted(expected_regular_keys())),
        ("crossing", sorted(expected_crossing_keys())),
    ):
        results = [check_case(k, kind) for k in keys]
        all_results.extend(results)
        n_ok = sum(r.ok for r in results)
        n_diag = sum(r.diagonal_steps for r in results if r.ok)
        print(
            f"    {kind:8s}: {n_ok}/{len(results)} configurations 8-connected"
            f"  ({n_diag} diagonal steps across passing cases)"
        )
        for r in results:
            if not r.ok:
                for err in r.errors:
                    print(f"        FAIL {r.key}: {err}")

    conn_ok = all(r.ok for r in all_results)

    print("\n" + "=" * 74)
    if cov_ok and conn_ok:
        print("RESULT: PASS - all combinations covered and 8-connected without jumps.")
        print("=" * 74)
        return 0
    print("RESULT: FAIL - see messages above.")
    print("=" * 74)
    return 1


if __name__ == "__main__":
    sys.exit(main())
