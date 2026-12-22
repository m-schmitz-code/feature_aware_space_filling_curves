import random

import numpy as np


from .feature_aware_linearization import FeatureAwareLinearization, Graph, cpp_available
from .hamilton_paths import (
    DEFAULT_LOCAL_ORDER,
    BranchingMergeError,
    branch_path_between,
    cube_voxels,
    merge_branch_path,
    seed_cube,
)
from .sfc_3d_tables import CROSSING_TABLE, REGULAR_TABLE
from .sfc_cpp_tables import encode_tables_3d

try:
    # Compiled curve assembly (feature_aware_sfc_cpp.cpp, built by scripts/build_cpp.py).
    from . import feature_aware_sfc_cpp as _feature_aware_sfc_cpp
except ImportError:
    _feature_aware_sfc_cpp = None



FACE_DIRS = [
    (1, 0, 0),   # 0  +i  down
    (-1, 0, 0),  # 1  -i  up
    (0, 1, 0),   # 2  +j  right
    (0, -1, 0),  # 3  -j  left
    (0, 0, 1),   # 4  +k  back
    (0, 0, -1),  # 5  -k  front
]

def _direction_index_3d(block, neighbor):
    if neighbor is None:
        return None
    d = (neighbor[0] - block[0], neighbor[1] - block[1], neighbor[2] - block[2])
    try:
        return FACE_DIRS.index(d)
    except ValueError:
        return None


def _regular_io_key(block, prev_block, next_block):
    chars = ["x"] * 6
    ii = _direction_index_3d(block, prev_block)
    oo = _direction_index_3d(block, next_block)
    if ii is not None:
        chars[ii] = "i"
    if oo is not None and chars[oo] == "x":
        chars[oo] = "o"
    return "".join(chars)


def _crossing_io_key(anchor, prev_block, next_block, excursion_faces):
    chars = ["x"] * 6
    ii = _direction_index_3d(anchor, prev_block)
    if ii is not None:
        chars[ii] = "i"
    for f in excursion_faces:
        if f is not None and chars[f] == "x":
            chars[f] = "e"
    oo = _direction_index_3d(anchor, next_block)
    if oo is not None and chars[oo] == "x":
        chars[oo] = "o"
    return "".join(chars)


def _dummy_insert_positions(k):
    """k evenly spread insert indices in the length-8 crossing order."""
    pos = []
    for m in range(k):
        p = int(round((m + 1) * 8 / (k + 1)))
        p = max(1, min(7, p))
        while p in pos:
            p += 1
        pos.append(min(p, 8))
    return sorted(pos)


def regular_lookup(key):
    """Always returns an 8-vertex order (generated fallback if key missing)."""
    return REGULAR_TABLE.get(key, DEFAULT_LOCAL_ORDER)


def crossing_lookup(key):
    """Always returns (order, insert_positions) (generated fallback if missing)."""
    entry = CROSSING_TABLE.get(key)
    if entry is None:
        entry = (list(DEFAULT_LOCAL_ORDER), _dummy_insert_positions(max(1, key.count("e"))))
    return entry

# --------------------------------------------------------------------------- #
# tour -> regular / excursion plan  (dimension-agnostic; mirrors 2D)
# --------------------------------------------------------------------------- #
def build_linearization_plan(tour):
    if not tour:
        return []
    total = {}
    for b in tour:
        total[b] = total.get(b, 0) + 1
    seen = {b: 0 for b in total}

    plan, regular, excursion = [], [], []
    in_exc = False
    anchor = None

    def flush_regular():
        nonlocal regular
        if regular:
            plan.append({"type": "regular", "blocks": regular})
            regular = []

    def flush_excursion():
        nonlocal excursion
        if excursion:
            plan.append({"type": "excursion", "blocks": excursion})
            excursion = []

    for b in tour:
        remaining_after = total[b] - seen[b] - 1
        if not in_exc:
            if remaining_after > 0:
                flush_regular()
                in_exc = True
                anchor = b
                excursion.append(b)
            else:
                regular.append(b)
        else:
            excursion.append(b)
            if b == anchor and remaining_after == 0:
                flush_excursion()
                in_exc = False
                anchor = None
        seen[b] += 1

    flush_regular()
    flush_excursion()
    return plan


def build_occurrence_roles(tour, plan=None):
    """Per-occurrence role along the tour: 'regular', 'crossing' (the anchor
    that opens an excursion segment) or 'excursion' (a branch block). Mirrors
    the 2D ``sfc_2d_plot._occurrence_roles``; the plan's blocks concatenate to the
    tour in order, so a running cursor suffices."""
    if plan is None:
        plan = build_linearization_plan(tour)
    roles = ["regular"] * len(tour)
    cursor = 0
    for seg in plan:
        blocks = seg["blocks"]
        if seg["type"] == "regular":
            for off in range(len(blocks)):
                roles[cursor + off] = "regular"
        elif blocks:
            roles[cursor] = "crossing"
            for off in range(1, len(blocks)):
                roles[cursor + off] = "excursion"
        cursor += len(blocks)
    return roles


def _python_seed_key(seed):
    """The uint32 key CPython's random.seed(int) feeds to init_by_array, or
    None for seeds the compiled path cannot reproduce (None, float, str)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        return None
    n = abs(seed)
    key = []
    while n:
        key.append(n & 0xFFFFFFFF)
        n >>= 32
    return key or [0]


def _is_valid_step_26(a, b):
    """26-connectivity (Chebyshev <= 1), used only between segments."""
    if a == b:
        return False
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= 1

# --------------------------------------------------------------------------- #
# main class
# --------------------------------------------------------------------------- #
class FeatureAwareSFC3D:
    """use_cpp: assemble the voxel curve with the compiled feature_aware_sfc_cpp module (same
    curve as _assemble_curve, including the seeded random Case-A merges);
    falls back to Python if it is not built or the seed is not an int."""

    def __init__(self, volume_3d, spatial_blend_weight=0.2, seed=0, use_cpp=False):
        vol = np.asarray(volume_3d, dtype=np.float32)
        if vol.ndim != 3:
            raise ValueError(f"expected a 3D volume, got shape={vol.shape}")
        self.volume = vol
        self.height, self.width, self.depth = vol.shape
        self.spatial_blend_weight = spatial_blend_weight
        self.seed = seed
        self.use_cpp = bool(use_cpp)
        self.warnings = []
        self.block_tour = None
        self.voxel_curve = None

    # voxel_curve: list of (r, c, d) for visualization. The compiled path
    # stores flat indices and converts them on first access.
    @property
    def voxel_curve(self):
        if getattr(self, "_voxel_curve", None) is None and getattr(self, "_voxel_index", None) is not None:
            r, c, d = np.unravel_index(self._voxel_index, (self.height, self.width, self.depth))
            self._voxel_curve = list(zip(r.tolist(), c.tolist(), d.tolist()))
        return getattr(self, "_voxel_curve", None)

    @voxel_curve.setter
    def voxel_curve(self, value):
        self._voxel_curve = value
        self._voxel_index = None

    # -- public ----------------------------------------------------------- #
    def linearize(self):
        for n, name in ((self.height, "height"), (self.width, "width"), (self.depth, "depth")):
            if n % 2 != 0:
                raise ValueError(f"FeatureAwareSFC3D requires even {name}, got {n}.")
        random.seed(self.seed)


        adjacency, features = self._create_graph()

        graph = Graph(adjacency, features)
        tour = self._region_tour(graph)

        if getattr(self, "use_cpp", False) and _feature_aware_sfc_cpp is not None:
            index = self._assemble_curve_cpp(tour)
            if index is not None:
                self.block_tour = tour
                self.voxel_curve = None
                self._voxel_index = index
                return index

        curve = self._assemble_curve(tour)

        # kept for visualization / inspection
        self.block_tour = tour
        self.voxel_curve = curve

        W, D = self.width, self.depth
        return np.asarray([r * W * D + c * D + d for (r, c, d) in curve], dtype=np.int64)

    def _region_tour(self, graph):
        """Repeated region tour over the cube graph (subclasses may swap the
        region-growing algorithm). Uses the compiled core only if use_cpp
        and it is built."""
        use_cpp = getattr(self, "use_cpp", False) and cpp_available()
        return FeatureAwareLinearization(graph, use_cpp=use_cpp)._perform_hierarchical_region_growing(graph)

    def _assemble_curve_cpp(self, tour):
        """Row-major voxel indices from feature_aware_sfc_cpp, or None to use the Python
        assembly instead (seed or tables not reproducible, or the compiled
        assembly raised)."""
        seed_key = _python_seed_key(self.seed)
        tables = encode_tables_3d(regular_lookup, crossing_lookup) if seed_key is not None else None
        if tables is None:
            return None
        blocks = np.asarray(tour, dtype=np.int64).reshape(-1, 3)
        try:
            index, warnings = _feature_aware_sfc_cpp.assemble_3d(
                blocks, self.height, self.width, self.depth, *tables, seed_key
            )
        except ValueError:
            return None
        self.warnings.extend(warnings)
        return index

    # -- graph over 2x2x2 super-cubes ------------------------------------- #
    def _create_graph(self):
        bh, bw, bd = self.height // 2, self.width // 2, self.depth // 2

        img = self.volume.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = (img - img.mean()) / (img.std() + 1e-8)

        adjacency = {}
        features = []
        for i in range(bh):
            for j in range(bw):
                for k in range(bd):
                    node = (i, j, k)
                    neighbors = []
                    if i > 0:      neighbors.append((i - 1, j, k))
                    if i < bh - 1: neighbors.append((i + 1, j, k))
                    if j > 0:      neighbors.append((i, j - 1, k))
                    if j < bw - 1: neighbors.append((i, j + 1, k))
                    if k > 0:      neighbors.append((i, j, k - 1))
                    if k < bd - 1: neighbors.append((i, j, k + 1))
                    adjacency[node] = neighbors

                    block = img[2 * i:2 * i + 2, 2 * j:2 * j + 2, 2 * k:2 * k + 2]
                    spatial = np.array([
                        i / max(bh - 1, 1),
                        j / max(bw - 1, 1),
                        k / max(bd - 1, 1),
                    ], dtype=np.float32)
                    features.append(np.concatenate([block.reshape(-1), spatial]))

        features = np.asarray(features, dtype=np.float32)
        fdim = features.shape[1] - 3
        fpart, spart = features[:, :fdim], features[:, fdim:]

        fpart = fpart - fpart.mean(axis=0, keepdims=True)
        fpart /= np.sqrt(fpart.shape[1]) * (fpart.std(axis=0, keepdims=True) + 1e-8)
        spart = spart - spart.mean(axis=0, keepdims=True)
        spart /= np.sqrt(spart.shape[1]) * (spart.std(axis=0, keepdims=True) + 1e-8)

        alpha = float(np.clip(self.spatial_blend_weight, 0.0, 1.0))
        combined = np.hstack([np.sqrt(1.0 - alpha) * fpart, np.sqrt(alpha) * spart])
        return adjacency, combined

    # -- assemble voxel curve --------------------------------------------- #
    def _assemble_curve(self, tour):
        plan = build_linearization_plan(tour)
        visited = set()
        curve = []

        def emit(voxels):
            for v in voxels:
                if v not in visited:
                    visited.add(v)
                    curve.append(v)

        def seg_first_block(idx):
            for s in plan[idx + 1:]:
                if s["blocks"]:
                    return s["blocks"][0]
            return None

        def seg_last_block(idx):
            for s in reversed(plan[:idx]):
                if s["blocks"]:
                    return s["blocks"][-1]
            return None

        for seg_idx, seg in enumerate(plan):
            blocks = seg["blocks"]
            if not blocks:
                continue
            total_prev = seg_last_block(seg_idx)
            total_next = seg_first_block(seg_idx)
            if seg["type"] == "regular":
                for pos, block in enumerate(blocks):
                    prev_b = blocks[pos - 1] if pos > 0 else total_prev
                    next_b = blocks[pos + 1] if pos + 1 < len(blocks) else total_next
                    emit(self._regular_block_order(block, prev_b, next_b))
            else:
                emit(self._excursion_group_order(blocks, total_prev, total_next))

        # coverage fallback (raster order for anything unreached)
        if len(curve) != self.height * self.width * self.depth:
            for r in range(self.height):
                for c in range(self.width):
                    for d in range(self.depth):
                        if (r, c, d) not in visited:
                            visited.add((r, c, d))
                            curve.append((r, c, d))
        return curve

    def _regular_block_order(self, block, prev_block=None, next_block=None):
        key = _regular_io_key(block, prev_block, next_block)
        order = regular_lookup(key)
        vox = cube_voxels(block)
        return [vox[v] for v in order]

    def _excursion_group_order(self, blocks, prev_block=None, next_block=None):
        """Crossing + branching handling (mirrors the 2D crossing assembly):

        * the crossing *anchor* cube is ordered from the crossing table
          (``crossing_lookup``), which also yields the insert positions;
        * each excursion branch's inner cubes are stitched into a sub-path with
          the cube merge of hamilton_paths.py;
        * sub-paths are spliced into the anchor order at the table positions.

        Coverage always completes; final de-dup happens in the caller's emit().
        """
        anchor = blocks[0]
        anchor_positions = [idx for idx, b in enumerate(blocks) if b == anchor]

        # split the repeated tour into branches between successive anchor visits
        if len(anchor_positions) >= 2:
            raw_groups = [
                blocks[s:e + 1]
                for s, e in zip(anchor_positions[:-1], anchor_positions[1:])
            ]
        else:
            raw_groups = [blocks]

        groups = []  # (inner_blocks, excursion_face)
        for g in raw_groups:
            inner = [b for b in dict.fromkeys(g) if b != anchor]
            if not inner:
                continue
            face = None
            for b in inner:
                face = _direction_index_3d(anchor, b)
                if face is not None:
                    break
            groups.append((inner, face))

        anchor_vox = cube_voxels(anchor)

        # No real excursion -> just order the anchor from the regular table.
        if not groups:
            order = regular_lookup(_regular_io_key(anchor, prev_block, next_block))
            return [anchor_vox[v] for v in order]

        # Crossing table drives the anchor order and where branches splice in.
        key = _crossing_io_key(anchor, prev_block, next_block, [f for _, f in groups])
        order, insert_positions = crossing_lookup(key)
        if len(insert_positions) != len(groups):
            insert_positions = _dummy_insert_positions(len(groups))

        # The crossing table lists ``insert_positions`` in ascending excursion-face
        # order (the convention the table generator and the connectivity test both
        # follow), but ``groups`` here is in tour-visitation order. Pair each insert
        # position with the group whose face it was authored for, otherwise a branch
        # is spliced at a gap that does not lie on its shared face and jumps.
        face_slots = sorted(
            range(len(groups)),
            key=lambda gi: (groups[gi][1] is None, groups[gi][1]),
        )
        pos_of_group = {gi: insert_positions[slot] for slot, gi in enumerate(face_slots)}

        assembled = [anchor_vox[v] for v in order]
        anchor_only = list(assembled)  # gap references from the un-spliced anchor
        specs = []
        for m, (inner, face) in enumerate(groups):
            p = max(0, min(pos_of_group[m], len(anchor_only)))
            sub_path = None
            # A branch is traversed *face-aware*: it enters/exits at the voxels of
            # the anchor gap (assembled[p-1], assembled[p]) mirrored across the
            # shared face, keeping the whole detour 6-connected. This applies to
            # multi-cube branches too, not just single cubes.
            if 0 < p < len(anchor_only):
                sub_path = branch_path_between(
                    anchor_only[p - 1], anchor_only[p], inner,
                    None if face is None else FACE_DIRS[face],
                )
            if sub_path is None:
                sub_path = self._merge_group_path(inner)
            specs.append((p, sub_path))
        # splice right-to-left so earlier insert indices stay valid
        for p, sub_path in sorted(specs, key=lambda item: item[0], reverse=True):
            assembled = assembled[:p] + sub_path + assembled[p:]
        return assembled

    def _merge_group_path(self, inner_blocks):
        """One 6-connected voxel path over a branch's cubes; falls back to each
        cube in default order (with a recorded warning) if a merge fails."""
        try:
            return merge_branch_path(inner_blocks)
        except BranchingMergeError as exc:
            self.warnings.append(f"branch fallback ({exc}) for {len(inner_blocks)} cubes")
            return [v for block in inner_blocks for v in seed_cube(block)]
