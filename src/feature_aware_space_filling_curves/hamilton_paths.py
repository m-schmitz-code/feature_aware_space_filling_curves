"""Hamiltonian paths through the pixels / voxels of excursion branches.

An excursion branch is a group of 2x2 blocks (2D) or 2x2x2 cubes (3D) that the
block tour visits from a crossing block and returns from. Its cells (pixels or
voxels) must be covered by one jump-free path. This module builds those paths.

Shared, for any dimension:
  hamiltonian_paths        all paths through a small set of cells (DFS)
  bfs_spanning_tree        spanning tree over blocks, parent before child
  kruskal_spanning_tree    spanning tree over blocks, preferred edges first
  tour_tree_edges          the block edges the tour itself walked
  collect_component, walk_component_path   traversal of a cell graph

2D: the 4-cycles of the blocks are merged along the spanning tree
(merge_block_cycles_2d) and the resulting cell graph is walked
(walk_cell_graph_2d).

3D: the cube holding both endpoints is seeded with a Hamiltonian path and the
other cubes are spliced into it one by one (Case A / Case B), see
branch_path_between and merge_branch_path.

The compiled path (cpp/feature_aware_sfc_cpp.cpp) transcribes this code; keep
both in step (tests/test_feature_aware_sfc_cpp_parity.py).
"""

import random


# --------------------------------------------------------------------------- #
# shared
# --------------------------------------------------------------------------- #
def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def face_adjacent(a, b):
    """Strict axis adjacency: exactly one unit step along one axis."""
    return sum(abs(x - y) for x, y in zip(a, b)) == 1


def king_adjacent(a, b):
    """Chebyshev distance 1: axis or diagonal neighbours."""
    return a != b and max(abs(x - y) for x, y in zip(a, b)) <= 1


def chebyshev_distance(a, b):
    return float(max(abs(x - y) for x, y in zip(a, b)))


def axis_directions(ndim):
    """Unit steps per axis, + before -: (1,0,0), (-1,0,0), (0,1,0), ..."""
    dirs = []
    for axis in range(ndim):
        for sign in (1, -1):
            d = [0] * ndim
            d[axis] = sign
            dirs.append(tuple(d))
    return dirs


def block_cells(block, offsets):
    """Cells of a block (side 2) in the order of offsets."""
    base = tuple(2 * x for x in block)
    return [add(base, off) for off in offsets]


def hamiltonian_paths(cells, start, adjacent, length=None):
    """Yield every path from start over distinct cells, one adjacent step at a
    time, with length cells (default: all of them). Depth first, trying the
    cells in list order, so the order of the results is fixed."""
    length = len(cells) if length is None else length
    if start not in cells:
        return
    path, used = [start], {start}

    def dfs():
        if len(path) == length:
            yield list(path)
            return
        current = path[-1]
        for cell in cells:
            if cell in used or not adjacent(current, cell):
                continue
            used.add(cell)
            path.append(cell)
            yield from dfs()
            path.pop()
            used.remove(cell)

    yield from dfs()


def bfs_spanning_tree(blocks, root, directions):
    """Breadth-first spanning tree over axis-adjacent blocks: [(block, d)] in
    parent-before-child order, d the step from parent to child. Blocks not
    reachable from root start new trees (d = None), so every block is listed."""
    block_set = set(blocks)
    order = []
    visited = set()

    def bfs(start):
        queue = [(start, None)]
        visited.add(start)
        while queue:
            blk, d_in = queue.pop(0)
            order.append((blk, d_in))
            for d in directions:
                nb = add(blk, d)
                if nb in block_set and nb not in visited:
                    visited.add(nb)
                    queue.append((nb, d))

    bfs(root)
    for b in blocks:
        if b not in visited:
            bfs(b)
    return order


def tour_tree_edges(group_blocks, anchor, allowed):
    """The distinct axis-adjacent steps the tour took between blocks of allowed,
    leaving out steps from or to anchor. Preferred edges for the spanning tree."""
    if not group_blocks or not allowed:
        return []
    allowed = set(allowed)
    edges = []
    seen = set()
    for a, b in zip(group_blocks[:-1], group_blocks[1:]):
        if anchor in (a, b) or a == b:
            continue
        if a not in allowed or b not in allowed or not face_adjacent(a, b):
            continue
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        edges.append((a, b))
    return edges


def kruskal_spanning_tree(blocks, directions, preferred_edges=None):
    """Spanning tree edges over blocks: the preferred edges first, then the
    remaining axis-adjacent pairs in sorted order. Blocks still not connected
    are attached to the nearest connected block (Manhattan distance), which
    may give a non-adjacent edge."""
    if not blocks:
        return []
    allowed = set(blocks)
    preferred_edges = preferred_edges or []
    parent = {b: b for b in blocks}
    rank = {b: 0 for b in blocks}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    tree_edges = []
    seen = set()
    for a, b in preferred_edges:
        if a not in allowed or b not in allowed or a == b or not face_adjacent(a, b):
            continue
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        if union(a, b):
            tree_edges.append((a, b))
            seen.add(key)
            if len(tree_edges) == len(blocks) - 1:
                return tree_edges

    candidates = []
    for block in blocks:
        for d in directions:
            nb = add(block, d)
            if nb not in allowed:
                continue
            key = tuple(sorted((block, nb)))
            if key in seen:
                continue
            candidates.append((block, nb))
            seen.add(key)
    candidates.sort(key=lambda e: e[0] + e[1])

    for a, b in candidates:
        if union(a, b):
            tree_edges.append((a, b))
            if len(tree_edges) == len(blocks) - 1:
                return tree_edges

    connected = set()
    stack = [blocks[0]]
    while stack:
        node = stack.pop()
        if node in connected:
            continue
        connected.add(node)
        for a, b in tree_edges:
            if a == node and b not in connected:
                stack.append(b)
            elif b == node and a not in connected:
                stack.append(a)

    if len(connected) < len(blocks):
        connected_list = list(connected)
        for block in blocks:
            if block in connected:
                continue
            nearest = min(connected_list,
                          key=lambda other: sum(abs(x - y) for x, y in zip(other, block)))
            tree_edges.append((nearest, block))
            connected.add(block)
            connected_list.append(block)
    return tree_edges


def collect_component(adjacency, start):
    """The cells connected to start in the graph adjacency."""
    stack = [start]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        for nb in adjacency[node]:
            if nb not in seen:
                stack.append(nb)
    return seen


def walk_component_path(adjacency, component, start):
    """Walk the component from start, always to an unvisited neighbour (not
    the previous cell if possible); cells the walk misses are appended in
    sorted order."""
    path = [start]
    seen = {start}
    current, previous = start, None
    while len(seen) < len(component):
        nbs = [n for n in adjacency[current] if n in component and n != previous and n not in seen]
        if not nbs:
            nbs = [n for n in adjacency[current] if n in component and n not in seen]
        if not nbs:
            break
        nxt = nbs[0]
        path.append(nxt)
        seen.add(nxt)
        previous, current = current, nxt
    if len(seen) < len(component):
        path.extend(sorted(node for node in component if node not in seen))
    return path


# --------------------------------------------------------------------------- #
# 2D: merging the 4-cycles of 2x2 blocks
# --------------------------------------------------------------------------- #
PIXEL_OFFSETS_2D = [(0, 0), (0, 1), (1, 0), (1, 1)]  # tl, tr, bl, br
# The 4-cycle of a block as index pairs into PIXEL_OFFSETS_2D: tl-bl, tl-tr, tr-br, bl-br.
_SQUARE_CYCLE = [(0, 2), (0, 1), (1, 3), (2, 3)]


def merge_block_cycles_2d(block_edges):
    """Pixel edges of the 4-cycles of the blocks in block_edges, merged along
    each axis-adjacent block edge: the two cycle edges on the shared side are
    replaced by the two edges across it. An edge removed once stays removed.
    Non-adjacent block edges are ignored. Returns a set of sorted pixel pairs."""
    edges = set()
    removed = set()

    def key(a, b):
        return tuple(sorted((a, b)))

    def add_edge(a, b):
        k = key(a, b)
        if k not in removed:
            edges.add(k)

    def remove_edge(a, b):
        k = key(a, b)
        removed.add(k)
        edges.discard(k)

    for start, end in block_edges:
        if not face_adjacent(start, end):
            continue
        d = tuple(e - s for s, e in zip(start, end))
        s_px = block_cells(start, PIXEL_OFFSETS_2D)
        e_px = block_cells(end, PIXEL_OFFSETS_2D)
        s_side = [i for i, p in enumerate(s_px) if add(p, d) not in s_px]
        e_side = [i for i, p in enumerate(e_px) if add(p, tuple(-x for x in d)) not in e_px]
        for i in s_side:
            add_edge(s_px[i], add(s_px[i], d))
        s_cut = next(e for e in _SQUARE_CYCLE if set(e) == set(s_side))
        e_cut = next(e for e in _SQUARE_CYCLE if set(e) == set(e_side))
        remove_edge(s_px[s_cut[0]], s_px[s_cut[1]])
        remove_edge(e_px[e_cut[0]], e_px[e_cut[1]])
        for px, cut in ((s_px, s_cut), (e_px, e_cut)):
            for i, j in _SQUARE_CYCLE:
                if (i, j) != cut:
                    add_edge(px[i], px[j])
    return edges


def walk_cell_graph_2d(adjacency, current_pos=None):
    """Visit every cell of the graph adjacency (cell -> set of cells): one
    component at a time, each walked from a degree <= 1 cell next to the
    previous position, reversed if its other end lies closer to it."""
    unvisited = set(adjacency)
    result = []
    current_ref = current_pos
    while unvisited:
        component = collect_component(adjacency, next(iter(unvisited)))
        candidates = [n for n in component if len(adjacency[n]) <= 1] or list(component)
        if current_ref is not None:
            near = [p for p in candidates if king_adjacent(current_ref, p)]
            start = min(near or candidates, key=lambda p: chebyshev_distance(current_ref, p))
        else:
            start = candidates[0]

        path = walk_component_path(adjacency, component, start)
        if len(path) > 1 and current_ref is not None:
            def penalty(p):
                return 0.0 if king_adjacent(current_ref, p) else 100.0 + chebyshev_distance(current_ref, p)
            if penalty(path[-1]) < penalty(path[0]):
                path = path[::-1]

        result.extend(path)
        unvisited -= component
        if path:
            current_ref = path[-1]
    return result


# --------------------------------------------------------------------------- #
# 3D: splicing 2x2x2 cubes into a voxel path
# --------------------------------------------------------------------------- #
LOCAL_OFFSETS = [  # local voxel ids 0..7 of a cube
    (0, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (1, 0, 0),
    (1, 0, 1),
    (0, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
]


def _edges(*pairs):
    return {frozenset(p) for p in pairs}


# The 6 Hamiltonian cycles of the cube graph, in local voxel ids.
HAMILTON_EDGES = [
    _edges((0, 3), (2, 3), (1, 2), (1, 6), (6, 7), (4, 7), (4, 5), (0, 5)),
    _edges((0, 1), (1, 2), (2, 7), (6, 7), (5, 6), (4, 5), (3, 4), (0, 3)),
    _edges((0, 1), (1, 2), (2, 3), (3, 4), (4, 7), (6, 7), (5, 6), (0, 5)),
    _edges((0, 1), (1, 6), (5, 6), (4, 5), (4, 7), (2, 7), (2, 3), (0, 3)),
    _edges((0, 3), (3, 4), (4, 7), (2, 7), (1, 2), (1, 6), (5, 6), (0, 5)),
    _edges((0, 1), (1, 6), (6, 7), (2, 7), (2, 3), (3, 4), (4, 5), (0, 5)),
]

_DIRS_3D = axis_directions(3)


def cube_cycle_path(edges, a, b):
    """The Hamiltonian cycle edges opened at edge (a, b): a path from a to b."""
    adj = {v: [] for v in range(8)}
    broken = frozenset((a, b))
    for e in edges:
        if e == broken:
            continue
        u, w = tuple(e)
        adj[u].append(w)
        adj[w].append(u)
    path = [a]
    prev, cur = None, a
    while len(path) < 8:
        nxt = next(x for x in adj[cur] if x != prev)
        path.append(nxt)
        prev, cur = cur, nxt
    return path


DEFAULT_LOCAL_ORDER = cube_cycle_path(HAMILTON_EDGES[0], 0, 5)  # [0,3,2,1,6,7,4,5]


class BranchingMergeError(RuntimeError):
    """Raised when neither Case A nor Case B can stitch a cube in cleanly."""


def cube_voxels(block):
    return block_cells(block, LOCAL_OFFSETS)


def seed_cube(block):
    vox = cube_voxels(block)
    return [vox[v] for v in DEFAULT_LOCAL_ORDER]


def cube_hamiltonian_between(block, start_voxel, end_voxel):
    """A 6-connected path over the cube's 8 voxels from start to end, or None."""
    if start_voxel == end_voxel:
        return None
    vox = cube_voxels(block)
    if end_voxel not in vox:
        return None
    return next((p for p in hamiltonian_paths(vox, start_voxel, face_adjacent) if p[-1] == end_voxel), None)


def _merge_case_a(path, md, vox, pos_of, vox_set):
    """Case A (parallel edge): find a path edge (a,b) on the shared face whose
    mirrored child edge exists in one of the 6 cube cycles, then splice the
    cube's 8-vertex Hamiltonian path between a and b. Returns new path or None."""
    for t in range(len(path) - 1):
        a, b = path[t], path[t + 1]
        ca, cb = add(a, md), add(b, md)
        if ca in vox_set and cb in vox_set:
            c1, c2 = pos_of[ca], pos_of[cb]
            edge = frozenset((c1, c2))
            cycles = list(range(6))
            random.shuffle(cycles)
            for m in cycles:
                if edge in HAMILTON_EDGES[m]:
                    local = cube_cycle_path(HAMILTON_EDGES[m], c1, c2)
                    inserted = [vox[v] for v in local]
                    return path[:t + 1] + inserted + path[t + 1:]
    return None


def _merge_case_b(path, md, vox, vox_set):
    """Case B (two U-detours): when no single parallel edge works, cover the cube
    with two U-detours at two disjoint shared-face path edges. Each detour
    ``[a+md, a+2md, b+2md, b+md]`` is fully 6-connected. Returns new path."""
    md2 = add(md, md)
    boundary = [
        t for t in range(len(path) - 1)
        if add(path[t], md) in vox_set and add(path[t + 1], md) in vox_set
    ]
    # two disjoint (non-adjacent) boundary edges covering the 4 face voxels
    for i in range(len(boundary)):
        for j in range(i + 1, len(boundary)):
            t1, t2 = boundary[i], boundary[j]
            if t2 <= t1 + 1:
                continue
            covered = {path[t1], path[t1 + 1], path[t2], path[t2 + 1]}
            if len(covered) != 4:
                continue
            detours = {}
            all_new = set()
            ok = True
            for t in (t1, t2):
                a, b = path[t], path[t + 1]
                d = [add(a, md), add(a, md2), add(b, md2), add(b, md)]
                if any(v not in vox_set for v in d) or (all_new & set(d)):
                    ok = False
                    break
                detours[t] = d
                all_new.update(d)
            if not ok or len(all_new) != 8:
                continue
            # splice right-to-left so earlier indices stay valid
            new_path = list(path)
            for t in sorted((t1, t2), reverse=True):
                new_path = new_path[:t + 1] + detours[t] + new_path[t + 1:]
            return new_path
    raise BranchingMergeError(
        "Case B failed: need two disjoint shared-face edges covering the cube."
    )


def _verify_merge(old_path, new_path, vox_set):
    """Invariant check: 8 new distinct voxels added, path stays 6-connected."""
    if len(new_path) != len(old_path) + 8:
        raise BranchingMergeError(
            f"merge added {len(new_path) - len(old_path)} voxels, expected 8."
        )
    if len(set(new_path)) != len(new_path):
        raise BranchingMergeError("merge produced a duplicate voxel.")
    if not vox_set.issubset(set(new_path)):
        raise BranchingMergeError("merge did not cover all 8 cube voxels.")
    for u, v in zip(new_path, new_path[1:]):
        if not face_adjacent(u, v):
            raise BranchingMergeError(f"merge broke 6-connectivity at {u}->{v}.")


def merge_cube(path, block, md, strict=True):
    """Merge one 2x2x2 cube into the growing voxel path along direction ``md``
    (from parent to child). Tries Case A, then Case B. Case A draws from the
    global random module (FeatureAwareSFC3D.linearize seeds it)."""
    vox = cube_voxels(block)
    vox_set = set(vox)
    pos_of = {v: i for i, v in enumerate(vox)}

    result = _merge_case_a(path, md, vox, pos_of, vox_set)
    if result is None:
        result = _merge_case_b(path, md, vox, vox_set)

    if strict:
        _verify_merge(path, result, vox_set)
    return result


def merge_branch_path(inner_blocks):
    """One 6-connected voxel path over the cubes of a branch, endpoints free:
    the first cube is seeded, the others merged along a BFS spanning tree.
    Raises BranchingMergeError if a merge cannot be resolved."""
    path = []
    for block, md in bfs_spanning_tree(inner_blocks, inner_blocks[0], _DIRS_3D):
        path = seed_cube(block) if md is None else merge_cube(path, block, md)
    return path


def _merge_group_path_between(inner_blocks, entry, exit_voxel, attempts=12):
    """Endpoint-aware multi-cube branch path: a strict-6-connected Hamiltonian
    path over all voxels of ``inner_blocks`` from ``entry`` to ``exit_voxel``.

    Both endpoints must lie in the same *mouth* cube (the branch cube touching
    the anchor's shared face). That cube is seeded with an ``entry -> exit``
    Hamiltonian; the remaining cubes are stitched in with the Case-A/B
    cube merge, which only ever splices new voxels *inside* the running path and
    therefore leaves the two endpoints untouched. Returns the voxel path, or
    ``None`` if the mouth cube is ambiguous, the seed does not exist, or a merge
    step cannot be resolved (the caller then falls back to a plain merge).

    The Case-A/B merge is randomized (see :func:`_merge_case_a`), so a single
    pass can hit a locally unresolvable configuration; we retry a few times with
    fresh randomization before giving up, which makes success deterministic in
    practice for the small branches that occur here."""
    mouth = (entry[0] // 2, entry[1] // 2, entry[2] // 2)
    if mouth != (exit_voxel[0] // 2, exit_voxel[1] // 2, exit_voxel[2] // 2):
        return None
    if mouth not in inner_blocks:
        return None
    seed = cube_hamiltonian_between(mouth, entry, exit_voxel)
    if seed is None:
        return None
    order = bfs_spanning_tree(inner_blocks, mouth, _DIRS_3D)
    if any(md is None for blk, md in order if blk != mouth):
        return None  # a disconnected remainder can't stay endpoint-aware

    for _ in range(attempts):
        path = seed
        try:
            for block, md in order:
                if block == mouth:
                    continue  # already seeded
                path = merge_cube(path, block, md)
        except BranchingMergeError:
            continue
        if path[0] == entry and path[-1] == exit_voxel:
            return path
    return None


def branch_path_between(gap_prev_voxel, gap_next_voxel, inner_blocks, face_dir):
    """Order an excursion branch (one *or more* cubes) so it enters next to
    ``gap_prev_voxel`` and exits next to ``gap_next_voxel`` (both anchor voxels
    on the shared face, ``face_dir`` the step from anchor to branch), keeping
    the whole detour 6-connected end to end.

    The entry/exit voxels are the gap voxels mirrored across the shared face;
    both must land in the branch cube that touches that face. Returns the
    6-connected voxel path, or ``None`` if the gap voxels do not both lie on
    the shared face or no such Hamiltonian path exists over the branch."""
    if face_dir is None or gap_prev_voxel is None or gap_next_voxel is None:
        return None
    entry = add(gap_prev_voxel, face_dir)
    exit_voxel = add(gap_next_voxel, face_dir)
    unique_inner = list(dict.fromkeys(inner_blocks))
    if len(unique_inner) == 1:
        return cube_hamiltonian_between(unique_inner[0], entry, exit_voxel)

    return _merge_group_path_between(unique_inner, entry, exit_voxel)
