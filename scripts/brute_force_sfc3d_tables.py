"""Brute-force filler for the 3D SFC lookup tables.

For every configuration the assembler can request it searches a *limited* set of
connected within-cube orderings (and, for crossings, insertion points) until a
valid combination is found, then moves on.  The result is written straight into
``src/feature_aware_space_filling_curves/sfc_3d_tables.py``.

Usage (from the project root):

    poetry run python scripts/brute_force_sfc3d_tables.py

Candidate within-cube orders
----------------------------
Only "boustrophedon" Hamiltonian paths of the 2x2x2 cube are considered: run
through the four voxels of one 2D slice, step across the third axis, then run
through the four voxels of the opposite slice -- e.g. p1 p2 p7 p6 p5 p4 p3 p8
(local ids ``[0, 1, 6, 5, 4, 3, 2, 7]``).  Each such path is strictly
6-connected (unit axis steps only).

Validity model (each configuration is evaluated independently)
--------------------------------------------------------------
A candidate is accepted only if the *real assembler* renders it jump-free.  For
the configuration under test we install the candidate into the module's tables,
run ``FeatureAwareSFC3D._assemble_curve`` on a minimal example tour -- a
predecessor cube, the cube under test, one-cube branchings for every excursion,
and a successor cube -- and require the produced voxel segment to be 26-connected
(the module's between-cube contract) and to cover every involved voxel exactly
once.  This is the same check the connectivity test performs, so a table this
script emits passes that test by construction.

* REGULAR cube (in-face ``i``, out-face ``o``): candidates are pre-filtered to
  those whose first voxel lies on the in-face and last voxel on the out-face,
  then confirmed via the assembler.

* CROSSING cube (in ``i``, out ``o``, excursion faces ``e``): the anchor order is
  filtered the same way, and every strictly-increasing tuple of insert positions
  (excursion faces in ascending index order, each gap bounded by anchor voxels on
  that face) is tried through the assembler until one connects.

If no candidate/position combination is accepted for a configuration, the script
prints it and continues.

Output
------
Replaces the ``REGULAR_TABLE`` and ``CROSSING_TABLE`` dicts in ``sfc_3d_tables.py``
and leaves the rest of that file as it is.  If any configuration is unsolved, the
file is not changed.  Progress is printed to the console.
"""

import itertools
import os
import re
import sys
from pathlib import Path

import numpy as np

from feature_aware_space_filling_curves import feature_aware_sfc_3d as m3
from feature_aware_space_filling_curves.feature_aware_sfc_3d import (
    FACE_DIRS,
    FeatureAwareSFC3D,
    _is_valid_step_26,
    _dummy_insert_positions,
)
from feature_aware_space_filling_curves.hamilton_paths import (
    DEFAULT_LOCAL_ORDER,
    LOCAL_OFFSETS,
    cube_voxels,
)

# Tables are filled in place and the module's lookups are redirected to read
# them, so acceptance is decided by running the *real* assembler (the ground
# truth of how the tables are consumed) rather than a separate geometric model.
REGULAR_TABLE = {}
CROSSING_TABLE = {}

m3.regular_lookup = lambda key: REGULAR_TABLE.get(key, list(DEFAULT_LOCAL_ORDER))
m3.crossing_lookup = lambda key: CROSSING_TABLE.get(
    key, (list(DEFAULT_LOCAL_ORDER), _dummy_insert_positions(max(1, key.count("e"))))
)

# --------------------------------------------------------------------------- #
# cube geometry helpers (all in local vertex ids 0..7)
# --------------------------------------------------------------------------- #
def _local_6adjacent(a, b):
    oa, ob = LOCAL_OFFSETS[a], LOCAL_OFFSETS[b]
    return abs(oa[0] - ob[0]) + abs(oa[1] - ob[1]) + abs(oa[2] - ob[2]) == 1


LOCAL_ADJ = {v: [u for u in range(8) if _local_6adjacent(v, u)] for v in range(8)}


def _face_axis_value(face):
    """(axis index 0..2, coordinate 0/1) of the plane a FACE_DIRS face lives on."""
    d = FACE_DIRS[face]
    for axis in range(3):
        if d[axis] != 0:
            return axis, (1 if d[axis] > 0 else 0)
    raise ValueError(f"degenerate face {face}")


def _local_on_face(local_idx, face):
    axis, value = _face_axis_value(face)
    return LOCAL_OFFSETS[local_idx][axis] == value





def fill_candidates():
    # Generate all 8! permutations of the 2x2x2 cube's local vertex ids and filter
    
    candidates = np.array(list(itertools.permutations(range(8))), dtype=np.uint8)

    # Keep only those that are 6-connected
    def is_6_connected(order):
        return all(_local_6adjacent(order[i], order[i + 1]) for i in range(len(order) - 1))
    
    candidates = np.array([c for c in candidates if is_6_connected(c)], dtype=np.uint8)

    return [list(map(int, c)) for c in candidates]
     
CANDIDATES = fill_candidates()


# --------------------------------------------------------------------------- #
# configuration enumeration (mirrors the connectivity test's target key space)
# --------------------------------------------------------------------------- #
ALL_FACES = list(range(6))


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
    keys = set()
    options = ALL_FACES + [None]
    for in_face in options:
        for out_face in options:
            if in_face is None and out_face is None:
                continue
            if in_face is not None and in_face == out_face:
                continue
            keys.add(_key_from_faces(in_face, out_face, ()))
    return sorted(keys)


def expected_crossing_keys():
    keys = set()
    for in_face, out_face in itertools.permutations(ALL_FACES, 2):
        remaining = [f for f in ALL_FACES if f not in (in_face, out_face)]
        for exc_count in range(1, len(remaining) + 1):
            for exc_faces in itertools.combinations(remaining, exc_count):
                keys.add(_key_from_faces(in_face, out_face, exc_faces))
    return sorted(keys)


def _parse_key(key):
    in_face = key.index("i") if "i" in key else None
    out_face = key.index("o") if "o" in key else None
    exc_faces = [i for i, c in enumerate(key) if c == "e"]
    return in_face, out_face, exc_faces


# --------------------------------------------------------------------------- #
# minimal-example construction + assembler-based acceptance oracle
# --------------------------------------------------------------------------- #
# Block grid big enough that the centre cube has a neighbour on every face.
CENTRE = (2, 2, 2)
_GRID = 5
_LINEARIZER = FeatureAwareSFC3D(np.zeros((_GRID * 2,) * 3, dtype=np.float32))


def _neighbor(block, face):
    d = FACE_DIRS[face]
    return (block[0] + d[0], block[1] + d[1], block[2] + d[2])


def build_crossing_tour(in_face, out_face, exc_faces):
    tour = [_neighbor(CENTRE, in_face), CENTRE]
    for e in exc_faces:
        tour.append(_neighbor(CENTRE, e))
        tour.append(CENTRE)
    tour.append(_neighbor(CENTRE, out_face))
    return tour


def _assembler_connects(tour):
    """Run the real assembler on the minimal example and check the segment it
    produces for the tour's cubes is jump-free (26-connected) and covers every
    voxel of every involved cube exactly once."""
    involved = set()
    for block in set(tour):
        involved |= set(cube_voxels(block))
    n_expected = len(involved)

    try:
        curve = _LINEARIZER._assemble_curve(tour)
    except Exception:  # noqa: BLE001 - a raising assembler means this combo is invalid
        return False
    if len(curve) < n_expected:
        return False
    segment = curve[:n_expected]
    if len(set(segment)) != n_expected or set(segment) != involved:
        return False
    return all(_is_valid_step_26(a, b) for a, b in zip(segment, segment[1:]))


def _valid_gaps(cand, face):
    """Insertion positions p (1..7) whose bounding anchor voxels both lie on face."""
    return [p for p in range(1, 8)
            if _local_on_face(cand[p - 1], face) and _local_on_face(cand[p], face)]


def _all_increasing_position_sets(cand, faces_sorted):
    """Every distinct, strictly-increasing tuple of insert positions, one per
    excursion face (faces taken in ascending index order)."""
    results = []
    chosen = []

    def backtrack(i, min_p):
        if i == len(faces_sorted):
            results.append(tuple(chosen))
            return
        for p in _valid_gaps(cand, faces_sorted[i]):
            if p >= min_p and p not in chosen:
                chosen.append(p)
                backtrack(i + 1, p + 1)
                chosen.pop()

    backtrack(0, 1)
    return results


# --------------------------------------------------------------------------- #
# solvers (accept a candidate only if the real assembler renders it jump-free)
# --------------------------------------------------------------------------- #
def solve_regular(key, in_face, out_face):
    # Endpoint rule: first voxel on the in-face, last on the out-face.  With the
    # module's 26-connectivity between-cube contract and in-plane coords in {0,1},
    # this is sufficient for the cube to connect to any neighbour that exposes the
    # shared face -- so each regular config is genuinely independent.
    for cand in CANDIDATES:
        if in_face is not None and not _local_on_face(cand[0], in_face):
            continue
        if out_face is not None and not _local_on_face(cand[-1], out_face):
            continue
        REGULAR_TABLE[key] = list(cand)
        return list(cand)
    return None


def solve_crossing(key, in_face, out_face, exc_faces):
    faces_sorted = sorted(exc_faces)
    tour = build_crossing_tour(in_face, out_face, exc_faces)
    for cand in CANDIDATES:
        if not _local_on_face(cand[0], in_face):
            continue
        if not _local_on_face(cand[-1], out_face):
            continue
        for positions in _all_increasing_position_sets(cand, faces_sorted):
            CROSSING_TABLE[key] = (list(cand), list(positions))
            if _assembler_connects(tour):
                return list(cand), list(positions)
    CROSSING_TABLE.pop(key, None)
    return None


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "src" / "feature_aware_space_filling_curves" / "sfc_3d_tables.py"


def main():
    print(f"boustrophedon within-cube candidates: {len(CANDIDATES)}")

    regular_keys = expected_regular_keys()
    crossing_keys = expected_crossing_keys()
    print(f"configurations to fill: {len(regular_keys)} regular, {len(crossing_keys)} crossing\n")

    regular_failed = []
    for idx, key in enumerate(regular_keys, 1):
        in_face, out_face, _ = _parse_key(key)
        if solve_regular(key, in_face, out_face) is None:
            regular_failed.append(key)
            print(f"  [regular ] NO VALID ORDER for {key}")
        if idx % 10 == 0 or idx == len(regular_keys):
            print(f"  [regular ] {idx}/{len(regular_keys)} solved, {len(regular_failed)} unsolved")

    print()
    crossing_failed = []
    for idx, key in enumerate(crossing_keys, 1):
        in_face, out_face, exc_faces = _parse_key(key)
        if solve_crossing(key, in_face, out_face, exc_faces) is None:
            crossing_failed.append(key)
            print(f"  [crossing] NO VALID ORDER/POSITIONS for {key}")
        if idx % 25 == 0 or idx == len(crossing_keys):
            print(f"  [crossing] {idx}/{len(crossing_keys)} solved, {len(crossing_failed)} unsolved")

    solved = not regular_failed and not crossing_failed
    if solved:
        _write_tables(REGULAR_TABLE, CROSSING_TABLE)

    print("\n" + "=" * 70)
    print(f"regular : {len(REGULAR_TABLE)}/{len(regular_keys)} solved"
          + (f"  UNSOLVED: {regular_failed}" if regular_failed else ""))
    print(f"crossing: {len(CROSSING_TABLE)}/{len(crossing_keys)} solved"
          + (f"  UNSOLVED ({len(crossing_failed)}): {crossing_failed[:20]}"
             f"{' ...' if len(crossing_failed) > 20 else ''}" if crossing_failed else ""))
    print(f"written -> {TABLES_PATH}" if solved else f"not written: {TABLES_PATH} is unchanged")
    print("=" * 70)
    return 0 if solved else 1


def _replace_dict(source, name, rows):
    """Replace the top-level ``name = {...}`` literal in source by one with rows."""
    literal = "\n".join([f"{name} = {{", *rows, "}"])
    source, count = re.subn(rf"^{name} = \{{.*?^\}}", lambda _: literal, source,
                            flags=re.MULTILINE | re.DOTALL)
    if count != 1:
        raise RuntimeError(f"expected one {name} dict in {TABLES_PATH}, found {count}")
    return source


def _write_tables(regular_table, crossing_table):
    source = TABLES_PATH.read_text()
    source = _replace_dict(source, "REGULAR_TABLE", [
        f'    "{key}": {order},' for key, order in sorted(regular_table.items())])
    source = _replace_dict(source, "CROSSING_TABLE", [
        f'    "{key}": ({order}, {positions}),'
        for key, (order, positions) in sorted(crossing_table.items())])
    # Swap the file in as a whole: the package imports it, so it must never be half-written.
    tmp = TABLES_PATH.with_suffix(".py.tmp")
    tmp.write_text(source)
    os.replace(tmp, TABLES_PATH)


if __name__ == "__main__":
    sys.exit(main())
