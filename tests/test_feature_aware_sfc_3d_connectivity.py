"""Connectivity / coverage tests for the 3D SFC block-linearization lookup tables.

This is the 3D analogue of ``test_feature_aware_sfc_2d_connectivity.py``.  The 3D
linearizer in ``src/feature_aware_space_filling_curves/feature_aware_sfc_3d.py`` turns a tour over
2x2x2 super-cube blocks into a voxel-level space-filling curve.  Each cube is
ordered from a lookup table keyed by a 6-character string over the six cube faces
(order given by ``FACE_DIRS``): +i/down, -i/up, +j/right, -j/left, +k/back, -k/front.

    chars in {i, o, e, x}
      i = direction of the predecessor block (tour enters from here)
      o = direction of the successor block  (tour leaves towards here)
      e = direction of a one-cube branching / excursion off the crossing
      x = unused face

  * REGULAR_TABLE  : io_key(6)  -> [8 local vertex ids]
  * CROSSING_TABLE : ioe_key(6) -> ([8 local vertex ids], [insert positions])

NOTE: those tables are DUMMY placeholders.  Their per-cube orders are Hamiltonian
(jumpless *inside* a cube) but make no attempt to align with the in/out/excursion
faces, and the tables carry extra keys the assembler never requests.  Therefore
this test is EXPECTED TO FAIL until the real face-aligned tables are authored --
it encodes the specification those tables must satisfy.

Two properties are checked (mirroring the 2D test):

1. COVERAGE - the tables must cover *exactly* the combinations the assembler can
   request, assuming a predecessor (``i``) and successor (``o``) are always present:
       - regular : <=1 `i`, <=1 `o`, at least one, i != o  -> 42 keys
       - crossing: exactly 1 `i`, 1 `o`, and 1..4 `e` on the 4 remaining faces
                   -> 30 * (C(4,1)+C(4,2)+C(4,3)+C(4,4)) = 30 * 15 = 450 keys
   and every crossing insert-position list has one entry per excursion.

2. CONNECTIVITY - for every key we build a minimal cube tour that provokes exactly
   that configuration (a predecessor start-cube, the cube under test, one-cube
   branchings for every ``e``, and a successor end-cube), run the real assembler,
   and confirm the produced voxel path is 26-connected (no discontinuities/jumps)
   and visits every voxel of every involved cube exactly once.  (26-connectivity is
   the 3D analogue of the 2D 8-connectivity; the module permits Chebyshev<=1 between
   segments.  Strict-6-connectivity violations are reported for information.)

Run directly (``python -m tests.test_feature_aware_sfc_3d_connectivity``) for a report,
or via pytest.
"""

import itertools
import sys

import numpy as np

from feature_aware_space_filling_curves import feature_aware_sfc_3d as sfc3d
from feature_aware_space_filling_curves.feature_aware_sfc_3d import (
    FeatureAwareSFC3D,
    FACE_DIRS,
    REGULAR_TABLE,
    CROSSING_TABLE,
    _regular_io_key,
    _is_valid_step_26,
)
from feature_aware_space_filling_curves.hamilton_paths import cube_voxels, face_adjacent

# Face-slot order used throughout the module (index into FACE_DIRS).
DOWN, UP, RIGHT, LEFT, BACK, FRONT = 0, 1, 2, 3, 4, 5
ALL_FACES = [DOWN, UP, RIGHT, LEFT, BACK, FRONT]
FACE_NAME = {0: "down", 1: "up", 2: "right", 3: "left", 4: "back", 5: "front"}


# ----------------------------------------------------------------------------
# Enumeration of every combination the assembler can request.
# ----------------------------------------------------------------------------
def _key_from_faces(in_face, out_face, exc_faces):
    chars = ["x"] * 6
    if in_face is not None:
        chars[in_face] = "i"
    for e in exc_faces:
        chars[e] = "e"
    if out_face is not None and chars[out_face] == "x":
        chars[out_face] = "o"
    return "".join(chars)


def expected_regular_keys():
    """<=1 in, <=1 out, at least one present, in != out."""
    keys = set()
    options = ALL_FACES + [None]
    for in_face in options:
        for out_face in options:
            if in_face is None and out_face is None:
                continue
            if in_face is not None and in_face == out_face:
                continue
            keys.add(_key_from_faces(in_face, out_face, ()))
    return keys


def expected_crossing_keys():
    """Exactly one in, one out, and 1..4 excursions on the remaining 4 faces."""
    keys = set()
    for in_face, out_face in itertools.permutations(ALL_FACES, 2):
        remaining = [f for f in ALL_FACES if f not in (in_face, out_face)]
        for exc_count in range(1, len(remaining) + 1):
            for exc_faces in itertools.combinations(remaining, exc_count):
                keys.add(_key_from_faces(in_face, out_face, exc_faces))
    return keys


# ----------------------------------------------------------------------------
# Minimal tour construction for a single key.
# ----------------------------------------------------------------------------
def _neighbor(block, face):
    d = FACE_DIRS[face]
    return (block[0] + d[0], block[1] + d[1], block[2] + d[2])


def _parse_key(key):
    in_face = key.index("i") if "i" in key else None
    out_face = key.index("o") if "o" in key else None
    exc_faces = [i for i, c in enumerate(key) if c == "e"]
    return in_face, out_face, exc_faces


def build_regular_tour(key, centre):
    """[pred, centre, succ] - pred/succ omitted when the face is absent."""
    in_face, out_face, _ = _parse_key(key)
    tour = []
    if in_face is not None:
        tour.append(_neighbor(centre, in_face))
    tour.append(centre)
    if out_face is not None:
        tour.append(_neighbor(centre, out_face))
    return tour


def build_crossing_tour(key, centre):
    """[pred, C, exc1, C, (exc2, C, ...) succ] - each excursion re-visits C."""
    in_face, out_face, exc_faces = _parse_key(key)
    tour = []
    if in_face is not None:
        tour.append(_neighbor(centre, in_face))
    tour.append(centre)
    for e in exc_faces:
        tour.append(_neighbor(centre, e))
        tour.append(centre)
    if out_face is not None:
        tour.append(_neighbor(centre, out_face))
    return tour


# ----------------------------------------------------------------------------
# Assembly + connectivity checking.
# ----------------------------------------------------------------------------
# Block grid big enough that the centre cube (2, 2, 2) has a neighbour on every
# one of its six faces; voxel grid is twice the block grid.
BLOCK_GRID = 5
CENTRE = (2, 2, 2)


def _make_linearizer():
    volume = np.zeros((BLOCK_GRID * 2,) * 3, dtype=np.float32)
    return FeatureAwareSFC3D(volume)


class _KeyRecorder:
    """Context manager that records the keys the assembler looks up, so we can
    confirm a tour actually exercised the intended configuration."""

    def __init__(self):
        self.regular_keys = []
        self.crossing_keys = []

    def __enter__(self):
        self._orig_regular = sfc3d.regular_lookup
        self._orig_crossing = sfc3d.crossing_lookup

        def regular_lookup(key):
            self.regular_keys.append(key)
            return self._orig_regular(key)

        def crossing_lookup(key):
            self.crossing_keys.append(key)
            return self._orig_crossing(key)

        sfc3d.regular_lookup = regular_lookup
        sfc3d.crossing_lookup = crossing_lookup
        return self

    def __exit__(self, *exc):
        sfc3d.regular_lookup = self._orig_regular
        sfc3d.crossing_lookup = self._orig_crossing
        return False


class CaseResult:
    def __init__(self, key, kind):
        self.key = key
        self.kind = kind
        self.errors = []
        self.non_face_steps = 0  # 26-connected but not strict-6-connected

    @property
    def ok(self):
        return not self.errors


def check_case(key, kind):
    """Exercise one key end-to-end and validate the produced voxel path."""
    result = CaseResult(key, kind)
    linearizer = _make_linearizer()

    if kind == "regular":
        tour = build_regular_tour(key, CENTRE)
    else:
        tour = build_crossing_tour(key, CENTRE)

    unique_blocks = set(tour)
    expected_voxels = set()
    for block in unique_blocks:
        expected_voxels |= set(cube_voxels(block))
    n_expected = len(expected_voxels)

    try:
        with _KeyRecorder() as rec:
            curve = linearizer._assemble_curve(tour)
    except Exception as exc:  # noqa: BLE001 - any failure is a reportable defect
        result.errors.append(f"assembler raised {type(exc).__name__}: {exc}")
        return result

    # The assembler appends raster fill-in voxels *after* the real segments, so the
    # first n_expected voxels are exactly our tour's cubes.
    if len(curve) < n_expected:
        result.errors.append(
            f"assembler produced {len(curve)} voxels, expected at least {n_expected}"
        )
        return result

    segment = curve[:n_expected]

    # (a) every involved cube voxel is visited exactly once
    if len(set(segment)) != len(segment):
        result.errors.append("duplicate voxels within the assembled segment")
    if set(segment) != expected_voxels:
        missing = expected_voxels - set(segment)
        extra = set(segment) - expected_voxels
        result.errors.append(
            f"segment voxel set mismatch (missing={len(missing)}, extra={len(extra)})"
        )

    # (b) 26-connectivity: every consecutive step must be a valid step
    for a, b in zip(segment, segment[1:]):
        if not _is_valid_step_26(a, b):
            result.errors.append(f"discontinuity (not 26-connected) between {a} and {b}")
        elif not face_adjacent(a, b):
            result.non_face_steps += 1

    # (c) the assembler actually built the key we intended to test
    if kind == "regular":
        if key not in rec.regular_keys:
            result.errors.append(
                f"regular key '{key}' was never requested (got {sorted(set(rec.regular_keys))})"
            )
    else:
        if key not in rec.crossing_keys:
            result.errors.append(
                f"tour exercised crossing keys {rec.crossing_keys}, not intended '{key}'"
            )

    return result


# ----------------------------------------------------------------------------
# Coverage checks (table == exactly the enumerated combinations).
# ----------------------------------------------------------------------------
def coverage_report():
    lines = []
    ok = True

    exp_reg = expected_regular_keys()
    got_reg = set(REGULAR_TABLE)
    if got_reg != exp_reg:
        ok = False
        lines.append("REGULAR table coverage mismatch:")
        lines.append(f"  missing: {sorted(exp_reg - got_reg)}")
        lines.append(f"  extra  : {sorted(got_reg - exp_reg)}")
    else:
        lines.append(f"REGULAR  : all {len(exp_reg)} combinations covered, no extras.")

    exp_cross = expected_crossing_keys()
    got_cross = set(CROSSING_TABLE)
    if got_cross != exp_cross:
        ok = False
        missing = sorted(exp_cross - got_cross)
        extra = sorted(got_cross - exp_cross)
        lines.append("CROSSING table coverage mismatch:")
        lines.append(f"  missing ({len(missing)}): {missing[:12]}{' ...' if len(missing) > 12 else ''}")
        lines.append(f"  extra   ({len(extra)}): {extra[:12]}{' ...' if len(extra) > 12 else ''}")
    else:
        lines.append(f"CROSSING : all {len(exp_cross)} combinations covered, no extras.")

    # every crossing entry's insert-position list must match its excursion count
    bad_inserts = []
    for key, entry in CROSSING_TABLE.items():
        _order, positions = entry
        if len(positions) != key.count("e"):
            bad_inserts.append((key, key.count("e"), positions))
    if bad_inserts:
        ok = False
        lines.append(f"INSERT   : {len(bad_inserts)} crossing entries have wrong insert-position count, e.g. {bad_inserts[:5]}")
    else:
        lines.append("INSERT   : one insert-position per excursion in every crossing entry.")

    return ok, lines


# ----------------------------------------------------------------------------
# pytest entry points
# ----------------------------------------------------------------------------
def test_table_coverage():
    ok, lines = coverage_report()
    assert ok, "\n".join(lines)


def test_regular_configurations_are_26_connected():
    failures = []
    for key in sorted(expected_regular_keys()):
        result = check_case(key, "regular")
        if not result.ok:
            failures.append(f"[regular {key}] " + "; ".join(result.errors))
    assert not failures, f"{len(failures)} regular configs failed:\n" + "\n".join(failures[:40])


def test_crossing_configurations_are_26_connected():
    failures = []
    for key in sorted(expected_crossing_keys()):
        result = check_case(key, "crossing")
        if not result.ok:
            failures.append(f"[crossing {key}] " + "; ".join(result.errors))
    assert not failures, f"{len(failures)} crossing configs failed:\n" + "\n".join(failures[:40])


# ----------------------------------------------------------------------------
# Standalone runner
# ----------------------------------------------------------------------------
def main():
    print("=" * 74)
    print("SFC 3D linearization - coverage & connectivity test")
    print("(tables are DUMMY placeholders; failures below are expected until the")
    print(" real face-aligned lookup tables are authored)")
    print("=" * 74)

    cov_ok, cov_lines = coverage_report()
    print("\n[1] Table coverage")
    for line in cov_lines:
        print("    " + line)

    print("\n[2] Per-configuration connectivity")
    all_ok = True
    for kind, keys in (
        ("regular", sorted(expected_regular_keys())),
        ("crossing", sorted(expected_crossing_keys())),
    ):
        results = [check_case(k, kind) for k in keys]
        n_ok = sum(r.ok for r in results)
        n_soft = sum(r.non_face_steps for r in results if r.ok)
        all_ok = all_ok and n_ok == len(results)
        print(
            f"    {kind:8s}: {n_ok}/{len(results)} configurations 26-connected"
            f"  ({n_soft} non-face (26 not 6) steps across passing cases)"
        )
        shown = 0
        for r in results:
            if not r.ok:
                print(f"        FAIL {r.key}: {r.errors[0]}")
                shown += 1
                if shown >= 8:
                    remaining = sum(1 for x in results if not x.ok) - shown
                    if remaining > 0:
                        print(f"        ... and {remaining} more {kind} failures")
                    break

    print("\n" + "=" * 74)
    if cov_ok and all_ok:
        print("RESULT: PASS - all combinations covered and 26-connected without jumps.")
        print("=" * 74)
        return 0
    print("RESULT: FAIL (expected with the DUMMY tables) - see messages above.")
    print("=" * 74)
    return 1


if __name__ == "__main__":
    sys.exit(main())
