"""Hierarchical region-growing linearization.

The graph is split recursively: the region in hand is bisected by Ward
agglomeration (Euclidean feature distance, merges only between neighbouring
clusters), and its two parts replace it in the tour. Regions are processed
largest first, until every region is a single node.

Two rules keep the tour a connected walk:

1. Anchor-set rule.
   When a region has both a predecessor P and a successor S in the tour, every
   region node on the border to P or S is an anchor. A Ward merge is forbidden
   only if the merged cluster would contain all anchors, so both final parts
   touch a border and at least one order of the two parts is valid. With fewer
   than two neighbours the bisection is unconstrained (any split then has a
   valid order, since the region touches its one neighbour).

2. Centroid order of the two parts.
   Splitting R (between P and S) into parts A and B, the order (A, B) creates
   the transitions P->A and B->S, the order (B, A) creates P->B and A->S. Among
   the valid orders we keep the cheaper one,

       cost(A, B) = |mean(P) - mean(A)| + |mean(B) - mean(S)|

   (a term is dropped when P or S is missing), so the curve steps between
   regions whose mean features are close. A swap must win by a relative 1e-9
   (TIE_TOLERANCE), otherwise the part holding the smallest node index comes
   first. The very first split has no neighbours; it keeps that default order.

A single node bordering both neighbours is a pivot: the tour visits pivot,
part, pivot, part, ... over the components left after removing it.

safe_mode (Python path) checks, at every split: the parts partition the region
and are connected, the region still touches its tour neighbours, splittable
regions occur exactly once in the tour, and pred, new parts..., succ is a walk
of adjacent regions. linearize() then checks that every jump over dropped
pivot repeats lands next to its pivot and that every region ever created is a
contiguous segment of the final curve (test_feature_aware_linearization_safe_mode.py).

Compiled core: with use_cpp=True (default: False) the whole run happens in feature_aware_linearization_cpp
(feature_aware_linearization_cpp.cpp) in one call and gives the same tour as the Python code below
(test_feature_aware_linearization_cpp_parity.py). Rebuild with scripts/build_cpp.py.
"""

from collections import Counter
import heapq
import math
from types import SimpleNamespace

import numpy as np

try:
    # Compiled core (feature_aware_linearization_cpp.cpp, built by scripts/build_cpp.py). Optional:
    # FeatureAwareLinearization only needs it when constructed with use_cpp=True.
    from . import feature_aware_linearization_cpp as _feature_aware_linearization_cpp
except ImportError:
    _feature_aware_linearization_cpp = None

# Relative margin a swap of the two parts must win by (see choose_order). It
# keeps rounding noise (NumPy vs C++ summation order) from flipping near-ties.
TIE_TOLERANCE = 1e-9


def cpp_available():
    """True if the compiled feature_aware_linearization_cpp extension is built."""
    return _feature_aware_linearization_cpp is not None

# FeatureAwareLinearization.stats keys, in the order the compiled core returns them.
STAT_KEYS = ("splits", "double_anchor", "root", "one_sided", "two_sided",
             "only_one_valid", "swapped", "failed")


class HierarchyNode:
    """A node of a region's pending sub-split (a fragment of the Ward dendrogram).

    A leaf carries just its members; an internal node also carries the two child
    clusters whose members union to its own. The linearizer consumes one level
    at a time: when a region splits, its two hierarchy children become the next
    two regions, each retaining its own sub-hierarchy for a later split.
    """

    __slots__ = ("members", "left", "right")

    def __init__(self, members, left=None, right=None):
        self.members = np.asarray(members, dtype=int)
        self.left = left
        self.right = right

    @property
    def size(self):
        return int(self.members.size)

    @property
    def is_leaf(self):
        return self.left is None


class Region:
    """A connected subset of the graph (`mask`) together with its pending split.

    Tour adjacency is owned by the Tour (via `tour_node`) and "still needs
    splitting" is owned by the RegionForest heap, so a Region stores only its
    intrinsic state: members, depth, and pending hierarchy.

    Membership is stored as the region's own node indices (ascending), not as a
    full-length boolean mask. The live regions always partition the graph, so
    the members of all of them together are exactly n indices no matter how
    many regions there are -- whereas one mask per region costs n bytes each
    and grows to n^2 as the tour refines down to singletons. Masks are
    materialised on demand, and only for the few regions in hand
    (:class:`MaskPool`).
    """

    __slots__ = ("id", "members", "size", "depth", "hierarchy", "tour_node")

    def __init__(self, region_id, members, depth, hierarchy=None):
        self.id = int(region_id)
        self.members = np.asarray(members, dtype=np.int64)
        self.size = int(self.members.size)
        self.depth = int(depth)
        self.hierarchy = hierarchy
        self.tour_node = None


class RegionForest:
    """Owns region-id assignment and the split work-heap (largest region first)."""

    def __init__(self):
        self._next_id = 0
        self._heap = []

    def create(self, members, depth, hierarchy=None):
        region = Region(self._next_id, members, depth, hierarchy)
        self._next_id += 1
        return region

    def push(self, region):
        # Only regions of size >= 2 can be split further.
        if region.size >= 2:
            heapq.heappush(self._heap, (-region.size, region.id, region))

    def pop(self):
        # region.id is a unique tiebreak, so Region objects are never compared.
        return heapq.heappop(self._heap)[2] if self._heap else None

    def __bool__(self):
        return bool(self._heap)


class MaskPool:
    """Recycles full-length boolean buffers for the few masks in use at once.

    The algorithm only ever needs masks for a handful of regions at a time (the
    one being split and its two tour neighbours), so buffers are leased rather
    than stored per region. A released buffer is cleared over its own members
    only -- O(region) rather than O(n) -- and handed out again, so a whole run
    touches a constant number of n-byte buffers instead of one per region.
    """

    __slots__ = ("n", "_free")

    def __init__(self, n_nodes):
        self.n = int(n_nodes)
        self._free = []

    def acquire(self, members=None):
        """A clean buffer, with `members` (if given) set to True."""
        buf = self._free.pop() if self._free else np.zeros(self.n, dtype=bool)
        if members is not None:
            buf[members] = True
        return buf

    def release(self, buf, members):
        """Return a buffer set exactly over `members`, leaving it clean."""
        if buf is None:
            return
        buf[members] = False
        self._free.append(buf)


class TourNode:
    """A single occurrence of a Region in the tour (see Tour)."""

    __slots__ = ("region", "prev", "next")

    def __init__(self, region):
        self.region = region
        self.prev = None
        self.next = None


class Tour:
    """Doubly-linked list of region occurrences describing the traversal order.

    A region may appear multiple times (the anchor of a double-anchor split is
    revisited), so occurrences — not regions — are the list nodes. Splittable
    regions appear exactly once and cache their occurrence in `region.tour_node`
    for O(1) neighbour lookup.
    """

    def __init__(self, root):
        self.head = TourNode(root)
        root.tour_node = self.head
        self.length = 1

    def neighbors(self, region):
        node = region.tour_node
        pred = node.prev.region if node.prev is not None else None
        succ = node.next.region if node.next is not None else None
        return pred, succ

    def splice(self, region, sequence):
        """Replace `region`'s occurrence with fresh occurrences for `sequence`
        (a list of Regions, possibly with repeats). O(len(sequence))."""
        node = region.tour_node
        prev, nxt = node.prev, node.next
        occs = [TourNode(r) for r in sequence]
        for a, b in zip(occs, occs[1:]):
            a.next = b
            b.prev = a
        occs[0].prev = prev
        occs[-1].next = nxt
        if prev is not None:
            prev.next = occs[0]
        else:
            self.head = occs[0]
        if nxt is not None:
            nxt.prev = occs[-1]
        self.length += len(occs) - 1
        # Regions occurring exactly once get an O(1) back-pointer; a repeated
        # anchor is terminal and never looked up by occurrence.
        counts = Counter(r.id for r in sequence)
        for occ, r in zip(occs, sequence):
            if counts[r.id] == 1:
                r.tour_node = occ

    def leaves(self):
        node = self.head
        while node is not None:
            yield node.region
            node = node.next



class Graph:
    """Adjacency plus one feature vector per node, optionally edge weights.

    `weights`, when given, mirrors `adjacency_list`: for every node, one weight
    per neighbour in the same order. Only similarity-driven splits read them
    (see GraphCutLinearization); the Ward bisection works on features alone.
    """

    def __init__(self, adjacency_list, features, weights=None):
        self.adjacency_list = adjacency_list
        self.features = features
        self.weights = weights
        self.node_to_index = {node: idx for idx, node in enumerate(adjacency_list.keys())}

    def get_neighbors(self, node):
        return self.adjacency_list[node]

    def get_weights(self, node):
        """Weights of the edges leaving `node`, or None when unweighted."""
        return None if self.weights is None else self.weights[node]

    def get_feature(self, node):
        return self.features[self.node_to_index[node]]

    def n_nodes(self):
        return len(self.adjacency_list)


class FeatureAwareLinearization:
    """Hierarchical region-growing linearization (see the module docstring).

    use_stored_hierarchy: reuse the Ward dendrogram of an earlier bisection
        for a region's next split when one of its orders is valid, instead of
        running a fresh bisection.
    use_cpp: run the compiled core. safe_mode and debug_print always run the
        Python code, which is where the invariant checks and log messages live,
        and so does a subclass that overrides bisect().

    After a run, `stats` counts how often each case occurred (STAT_KEYS).
    """

    def __init__(self, graph: Graph, use_stored_hierarchy=True, use_cpp=False):
        self.graph = graph
        self.use_stored_hierarchy = bool(use_stored_hierarchy)
        self.use_cpp = bool(use_cpp)
        if self.use_cpp and _feature_aware_linearization_cpp is None:
            raise RuntimeError(
                "use_cpp=True but the compiled extension 'feature_aware_linearization_cpp' is not "
                "available. Build it with: python scripts/build_cpp.py "
                "(requires pybind11 and a C++17 compiler)."
            )
        # When True, verify partition / connectivity / tour invariants at every
        # split. They hold whenever the algorithm is correct; debugging only.
        self.safe_mode = False
        self.debug_print = False
        self.stats = {}
        # safe_mode only: node keys by index, and the members of every region
        # created during the last Python run (for the checks in linearize()).
        self._nodes = []
        self._region_log = []

    # ------------------------------------------------------------------ API

    def linearize(self):
        """Node keys in curve order (each node once).

        Repeats (double-anchor pivots) are dropped. In safe_mode two properties
        of the result are verified: every jump over dropped repeats lands next
        to the last repeat dropped (its bridge node), and every region the
        hierarchy ever created occupies a contiguous segment.
        """
        seen = set()
        out = []
        last_skipped = None
        for node in self._perform_hierarchical_region_growing(self.graph):
            if node in seen:
                last_skipped = node  # dropped repeat (bridge)
                continue
            if self.safe_mode and last_skipped is not None:
                if node not in self.graph.get_neighbors(last_skipped):
                    raise RuntimeError(
                        f"safe_mode [jump]: {node!r} does not lie next to its bridge {last_skipped!r}.")
            last_skipped = None
            seen.add(node)
            out.append(node)
        if self.safe_mode:
            pos = {v: i for i, v in enumerate(out)}
            for members in self._region_log:
                p = sorted(pos[self._nodes[m]] for m in members)
                if p[-1] - p[0] != len(p) - 1:
                    raise RuntimeError(
                        f"safe_mode [contiguity]: region of size {len(p)} is not contiguous.")
        return out

    def logger(self, message):
        if self.debug_print:
            print(message)

    def after_split(self, tour, region, children):
        """Called once per committed split; a no-op hook for observers.

        `tour` is the traversal as it now stands (iterate tour.leaves() for the
        regions in order), `region` the one that was just replaced by
        `children`. Python path only.
        """

    def bisect(self, ctx, region_mask, region_nodes, anchors=None):
        """Split one connected region in two, the algorithm's one free choice.

        `ctx` carries the flat graph arrays and region queries (see
        _region_growing_python), `region_nodes` the region's nodes ascending.
        `anchors` (index array of >= 2 nodes, or None): each part must hold at
        least one of them.

        Returns (hierarchy_first, hierarchy_second) -- HierarchyNodes, the first
        holding the smallest node index -- or None when no valid split exists.
        The caller picks the order of the parts.

        The default is Ward agglomeration under the anchor-set rule; subclasses
        override this to change the split criterion (GraphCutLinearization).
        """
        return ctx.agglomerative_bisection(region_mask, region_nodes, anchors)

    def cpp_active(self):
        """True if a run uses the compiled core."""
        return (self.use_cpp and _feature_aware_linearization_cpp is not None
                and not self.safe_mode and not self.debug_print
                and type(self).bisect is FeatureAwareLinearization.bisect)

    def _perform_hierarchical_region_growing(self, graph: Graph):
        """Node keys of the full traversal (double-anchor pivots may repeat)."""
        if self.cpp_active():
            return self._region_growing_cpp(graph)
        return self._region_growing_python(graph)

    # ------------------------------------------------------- compiled path

    @staticmethod
    def _graph_arrays(graph: Graph):
        """(nodes, edge_offset, edge_dst, features) in CSR form."""
        nodes = list(graph.adjacency_list.keys())
        node_to_index = {node: idx for idx, node in enumerate(nodes)}
        adjacency = [
            np.asarray([node_to_index[v] for v in graph.get_neighbors(u)], dtype=np.int64)
            for u in nodes
        ]
        edge_offset = np.zeros(len(nodes) + 1, dtype=np.int64)
        np.cumsum([a.size for a in adjacency], out=edge_offset[1:])
        edge_dst = (np.concatenate(adjacency) if nodes and edge_offset[-1] > 0
                    else np.empty(0, dtype=np.int64))
        features = np.asarray([graph.get_feature(u) for u in nodes], dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        return nodes, edge_offset, edge_dst, np.ascontiguousarray(features)

    def _region_growing_cpp(self, graph: Graph):
        """Marshal the graph once and run the whole recursion in C++."""
        nodes, edge_offset, edge_dst, features = self._graph_arrays(graph)
        status, message, tour, stats = _feature_aware_linearization_cpp.run_linearization(
            edge_offset, edge_dst, features, self.use_stored_hierarchy)
        self.stats = dict(zip(STAT_KEYS, (int(x) for x in stats)))
        if status != 0:
            raise RuntimeError(message)
        return [nodes[i] for i in tour]

    # --------------------------------------------------------- Python path

    def _region_growing_python(self, graph: Graph):
        nodes, edge_offset, edge_dst, features = self._graph_arrays(graph)
        n_nodes = len(nodes)
        stats = dict.fromkeys(STAT_KEYS, 0)
        self.stats = stats
        self._nodes = nodes
        self._region_log = []
        if n_nodes == 0:
            return []

        edge_counts = np.diff(edge_offset).astype(np.intp)  # np.repeat needs intp (int32 on wasm32)
        edge_src = np.repeat(np.arange(n_nodes, dtype=np.int64), edge_counts)
        # Edge weights, mirroring edge_dst (only GraphCutLinearization reads them).
        edge_weight = None
        weight_parts = [graph.get_weights(u) for u in nodes] if hasattr(graph, "get_weights") else None
        if weight_parts is not None and edge_dst.size and all(w is not None for w in weight_parts):
            edge_weight = np.concatenate([np.asarray(w, dtype=float) for w in weight_parts])

        # Reusable scratch buffers, always left clean after use.
        scratch_seen = np.zeros(n_nodes, dtype=bool)
        side = np.zeros(n_nodes, dtype=np.int8)  # 1 = first part, 2 = second part
        local_index = np.full(n_nodes, -1, dtype=np.int64)
        region_means = {}

        # ---------------------------------------------------- graph queries

        def edge_positions(nodes_):
            """(src, edge index) of every edge leaving `nodes_` (index array)."""
            nodes_ = np.asarray(nodes_, dtype=np.int64)
            if nodes_.size == 0 or edge_dst.size == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            counts = edge_counts[nodes_]
            total = int(counts.sum())
            if total == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            starts = np.cumsum(counts) - counts
            positions = (np.arange(total) - np.repeat(starts, counts)
                         + np.repeat(edge_offset[nodes_], counts))
            return np.repeat(nodes_, counts), positions

        def outgoing(nodes_):
            """(src, dst) of every edge leaving `nodes_` (index array)."""
            src, positions = edge_positions(nodes_)
            return src, edge_dst[positions]

        def connected(mask, members):
            """Is the region `mask` (with ascending node list `members`) connected?"""
            members = np.asarray(members, dtype=np.int64)
            if members.size <= 1:
                return members.size == 1
            seen = scratch_seen
            seen[members[0]] = True
            frontier = members[:1]
            reached = 1
            while frontier.size:
                _, dst = outgoing(frontier)
                dst = np.unique(dst[mask[dst] & ~seen[dst]]) if dst.size else dst
                seen[dst] = True
                reached += dst.size
                frontier = dst
            seen[members] = False
            return reached == members.size

        def components_within(mask):
            """Connected components of `mask`, each an ascending index array."""
            remaining = np.flatnonzero(mask)
            seen = scratch_seen
            comps = []
            for start in remaining:
                if seen[start]:
                    continue
                seen[start] = True
                parts = [np.asarray([start], dtype=np.int64)]
                frontier = parts[0]
                while frontier.size:
                    _, dst = outgoing(frontier)
                    dst = np.unique(dst[mask[dst] & ~seen[dst]]) if dst.size else dst
                    seen[dst] = True
                    parts.append(dst)
                    frontier = dst
                comps.append(np.sort(np.concatenate(parts)))
            seen[remaining] = False
            return comps

        def check_partition(region_mask, parts, where):
            """safe_mode: the parts (index arrays) must be non-empty, connected,
            disjoint, and cover the region exactly."""
            union = np.zeros(n_nodes, dtype=bool)
            for members in parts:
                mask = np.zeros(n_nodes, dtype=bool)
                mask[members] = True
                if np.size(members) == 0 or np.any(union & mask):
                    raise RuntimeError(f"safe_mode [{where}]: empty or overlapping part.")
                if not connected(mask, np.sort(members)):
                    raise RuntimeError(f"safe_mode [{where}]: disconnected part.")
                union |= mask
            if not np.array_equal(union, region_mask):
                raise RuntimeError(f"safe_mode [{where}]: parts do not cover the region.")

        def regions_adjacent(a, b):
            """safe_mode: is some node of region `a` adjacent to region `b`?
            (A region counts as adjacent to itself.)"""
            if a.id == b.id:
                return True
            seen = scratch_seen
            seen[b.members] = True
            try:
                _, dst = outgoing(a.members)
                return bool(np.any(seen[dst]))
            finally:
                seen[b.members] = False

        def region_mean(region):
            mean = region_means.get(region.id)
            if mean is None:
                mean = features[region.members].mean(axis=0)
                region_means[region.id] = mean
            return mean

        # ------------------------------------------------- Ward bisection

        def agglomerative_bisection(region_mask, region_nodes, anchors=None):
            """Ward agglomeration of a connected region down to two clusters.

            `anchors` (index array of >= 2 nodes, or None): a merge whose
            result would hold every anchor is forbidden. The first returned
            part is the one holding the smallest node index.

            Returns (hierarchy_first, hierarchy_second) or None.
            """
            n_atoms = region_nodes.size
            if n_atoms < 2:
                return None
            n_anchor = 0 if anchors is None else int(anchors.size)
            # Region-local atom ids via a reused buffer (no O(n) array per split).
            local_index[region_nodes] = np.arange(n_atoms)
            try:
                c_anchor = [0] * n_atoms
                if anchors is not None:
                    for atom in local_index[anchors]:
                        c_anchor[int(atom)] = 1
                c_neigh = [set() for _ in range(n_atoms)]
                src, dst = outgoing(region_nodes)
                if src.size:
                    keep = region_mask[dst]
                    pairs = np.unique(
                        np.stack([local_index[src[keep]], local_index[dst[keep]]], axis=1), axis=0)
                    for a, b in pairs.tolist():
                        c_neigh[a].add(b)
            finally:
                local_index[region_nodes] = -1

            c_min = region_nodes.tolist()
            c_size = [1] * n_atoms
            c_mean = list(features[region_nodes])
            c_version = [0] * n_atoms
            merge_children = {}
            active = set(range(n_atoms))

            def ward_cost(a, b):
                if n_anchor and c_anchor[a] + c_anchor[b] >= n_anchor:
                    return math.inf
                sa, sb = float(c_size[a]), float(c_size[b])
                diff = c_mean[a] - c_mean[b]
                return (sa * sb) / (sa + sb) * float(diff @ diff)

            heap = []

            def push(a, b):
                cost = ward_cost(a, b)
                if cost == math.inf:
                    return
                if a > b:
                    a, b = b, a
                heapq.heappush(heap, (cost, a, b, c_version[a], c_version[b]))

            for a in range(n_atoms):
                for b in c_neigh[a]:
                    if a < b:
                        push(a, b)

            while len(active) > 2:
                merged = False
                while heap:
                    _, a, b, va, vb = heapq.heappop(heap)
                    if a not in active or b not in active:
                        continue
                    if c_version[a] != va or c_version[b] != vb:
                        continue
                    new = len(c_size)
                    sa, sb = c_size[a], c_size[b]
                    c_min.append(min(c_min[a], c_min[b]))
                    c_size.append(sa + sb)
                    c_mean.append((c_mean[a] * sa + c_mean[b] * sb) / (sa + sb))
                    c_anchor.append(c_anchor[a] + c_anchor[b])
                    neigh = (c_neigh[a] | c_neigh[b]) - {a, b}
                    c_neigh.append(neigh)
                    c_version.append(0)
                    merge_children[new] = (a, b)
                    for nb in neigh:
                        s = c_neigh[nb]
                        s.discard(a)
                        s.discard(b)
                        s.add(new)
                    active.discard(a)
                    active.discard(b)
                    c_version[a] += 1
                    c_version[b] += 1
                    active.add(new)
                    for nb in neigh:
                        push(new, nb)
                    merged = True
                    break
                if not merged:
                    return None

            def build(cid):
                if cid in merge_children:
                    left = build(merge_children[cid][0])
                    right = build(merge_children[cid][1])
                    return HierarchyNode(np.concatenate([left.members, right.members]), left, right)
                return HierarchyNode(np.asarray([region_nodes[cid]], dtype=np.int64))

            id0, id1 = sorted(active, key=lambda c: c_min[c])
            if n_anchor and not (c_anchor[id0] and c_anchor[id1]):
                return None
            first, second = build(id0), build(id1)
            if self.safe_mode:
                check_partition(region_mask, [first.members, second.members], "bisection")
            return first, second

        # Everything a bisection needs, gathered once per run. Subclasses get
        # this in bisect() and reuse what they want (GraphCutLinearization).
        ctx = SimpleNamespace(
            n_nodes=n_nodes,
            features=features,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_weight=edge_weight,
            edge_counts=edge_counts,
            edge_offset=edge_offset,
            outgoing=outgoing,
            edge_positions=edge_positions,
            connected=connected,
            components_within=components_within,
            check_partition=check_partition,
            agglomerative_bisection=agglomerative_bisection,
        )

        # ------------------------------------------------------ ordering

        def choose_order(first, second, src, dst, pred, to_pred, succ, to_succ):
            """Order the parts (HierarchyNodes) of a split, or None if no order
            is valid. (src, dst) are the region's outgoing edges, to_pred /
            to_succ flag those entering the predecessor / successor."""
            a, b = first.members, second.members
            side[a] = 1
            side[b] = 2
            try:
                s_side = side[src]
                if not np.any((s_side == 1) & (side[dst] == 2)):
                    return None  # the parts do not touch
                if pred is None and succ is None:
                    stats["root"] += 1
                    return first, second

                def touches(to_nb, part):
                    return bool(np.any(s_side[to_nb] == part))

                ok_ab = ((pred is None or touches(to_pred, 1))
                         and (succ is None or touches(to_succ, 2)))
                ok_ba = ((pred is None or touches(to_pred, 2))
                         and (succ is None or touches(to_succ, 1)))
                stats["two_sided" if (pred is not None and succ is not None) else "one_sided"] += 1
                if not ok_ab and not ok_ba:
                    return None
                if ok_ab != ok_ba:
                    stats["only_one_valid"] += 1
                    return (first, second) if ok_ab else (second, first)

                mean_a = features[a].mean(axis=0)
                mean_b = features[b].mean(axis=0)

                def dist(neighbour, mean):
                    if neighbour is None:
                        return 0.0
                    diff = mean - region_mean(neighbour)
                    return float(np.sqrt(diff @ diff))

                cost_ab = dist(pred, mean_a) + dist(succ, mean_b)
                cost_ba = dist(pred, mean_b) + dist(succ, mean_a)
                if cost_ba < cost_ab - TIE_TOLERANCE * (cost_ab + cost_ba):
                    stats["swapped"] += 1
                    return second, first
                return first, second
            finally:
                side[a] = 0
                side[b] = 0

        # ---------------------------------------------------------- split

        def run_split(region, region_mask, pred, pred_mask, succ, succ_mask):
            """Split one popped region; True if a split was committed."""
            members = region.members
            if self.safe_mode:
                if region.tour_node is None or region.tour_node.region is not region:
                    raise RuntimeError(f"safe_mode [occurrence]: stale tour pointer for region {region.id}.")
                if not connected(region_mask, members):
                    raise RuntimeError(f"safe_mode [pop]: region {region.id} is disconnected.")
            src, dst = outgoing(members)
            to_pred = pred_mask[dst] if pred_mask is not None else None
            to_succ = succ_mask[dst] if succ_mask is not None else None

            # Border nodes per neighbour (all region nodes if, unexpectedly,
            # none -- an invariant violation, which safe_mode reports).
            left = right = None
            if pred is not None:
                left = np.unique(src[to_pred])
                if not left.size:
                    if self.safe_mode:
                        raise RuntimeError(
                            f"safe_mode [border]: region {region.id} does not touch its predecessor.")
                    left = members
            if succ is not None:
                right = np.unique(src[to_succ])
                if not right.size:
                    if self.safe_mode:
                        raise RuntimeError(
                            f"safe_mode [border]: region {region.id} does not touch its successor.")
                    right = members

            def commit(children, sequence):
                tour.splice(region, sequence)
                if self.safe_mode:
                    # Every splittable child occurs exactly once (tour_node
                    # lookups rely on it) ...
                    counts = Counter(r.id for r in sequence)
                    for child in children:
                        if child.size >= 2 and counts[child.id] != 1:
                            raise RuntimeError(
                                f"safe_mode [occurrence]: region {child.id} occurs "
                                f"{counts[child.id]} times in the tour.")
                    # ... and the new stretch pred, sequence..., succ is a walk.
                    chain = (([pred] if pred is not None else []) + list(sequence)
                             + ([succ] if succ is not None else []))
                    for x, y in zip(chain, chain[1:]):
                        if not regions_adjacent(x, y):
                            raise RuntimeError(
                                f"safe_mode [chain]: regions {x.id} and {y.id} are not adjacent.")
                    self._region_log.extend(c.members for c in children)
                for child in children:
                    forest.push(child)
                self.after_split(tour, region, children)
                region_means.pop(region.id, None)

            # A single node borders both neighbours: emit pivot, part, pivot, ...
            if (left is not None and right is not None and left.size == 1
                    and right.size == 1 and left[0] == right[0]):
                pivot = int(left[0])
                rest = region_mask.copy()
                rest[pivot] = False
                parts = components_within(rest)
                if not parts:
                    raise RuntimeError("Double-anchor split found no parts.")
                parts.sort(key=lambda p: -p.size)  # stable: ties keep scan order
                if self.safe_mode:
                    check_partition(region_mask, [np.asarray([pivot]), *parts], "double_anchor")
                anchor = forest.create(np.asarray([pivot], dtype=np.int64), region.depth + 1,
                                       HierarchyNode([pivot]))
                children = [forest.create(p, region.depth + 1, HierarchyNode(p)) for p in parts]
                sequence = [anchor]
                for child in children:
                    sequence.extend([child, anchor])
                commit(children, sequence)  # only the parts are splittable
                stats["double_anchor"] += 1
                return True

            # 1) Reuse the stored hierarchy split if one of its orders is valid.
            ordered = None
            hierarchy = region.hierarchy
            if (self.use_stored_hierarchy and hierarchy is not None and not hierarchy.is_leaf
                    and hierarchy.left.size + hierarchy.right.size == region.size):
                first, second = hierarchy.left, hierarchy.right
                if second.members.min() < first.members.min():
                    first, second = second, first
                ordered = choose_order(first, second, src, dst, pred, to_pred, succ, to_succ)
                if ordered is not None:
                    self.logger(f"Region {region.id}: stored hierarchy split (size {region.size}).")

            # 2) Otherwise a fresh bisection under the anchor-set rule.
            if ordered is None:
                anchors = (np.union1d(left, right)
                           if pred is not None and succ is not None else None)
                if anchors is not None and anchors.size < 2:
                    anchors = None
                grown = self.bisect(ctx, region_mask, members, anchors)
                if grown is None:
                    stats["failed"] += 1
                    self.logger(f"Region {region.id} failed to split (size {region.size}).")
                    return False
                ordered = choose_order(grown[0], grown[1], src, dst, pred, to_pred, succ, to_succ)
                if ordered is None:
                    stats["failed"] += 1
                    self.logger(f"Region {region.id}: no valid order for its split (size {region.size}).")
                    return False

            first, second = ordered
            if self.safe_mode:
                check_partition(region_mask, [first.members, second.members], "split")
            children = [
                forest.create(np.sort(first.members), region.depth + 1, first),
                forest.create(np.sort(second.members), region.depth + 1, second),
            ]
            commit(children, children)
            stats["splits"] += 1
            return True

        # ----------------------------------------------------------- loop

        forest = RegionForest()
        pool = MaskPool(n_nodes)
        root = forest.create(np.arange(n_nodes, dtype=np.int64), depth=0)
        if self.safe_mode:
            self._region_log.append(root.members)
        tour = Tour(root)
        forest.push(root)
        max_splits = 20 * n_nodes

        n_splits = 0
        while forest and n_splits < max_splits:
            region = forest.pop()
            if region.size < 2:
                continue
            # Masks for the region and its two tour neighbours are leased for
            # this iteration only, so the pool holds a constant number of
            # buffers however far the tour has refined.
            pred, succ = tour.neighbors(region)
            region_mask = pool.acquire(region.members)
            pred_mask = pool.acquire(pred.members) if pred is not None else None
            succ_mask = pool.acquire(succ.members) if succ is not None else None
            try:
                if run_split(region, region_mask, pred, pred_mask, succ, succ_mask):
                    n_splits += 1
            finally:
                pool.release(region_mask, region.members)
                if pred_mask is not None:
                    pool.release(pred_mask, pred.members)
                if succ_mask is not None:
                    pool.release(succ_mask, succ.members)

        out = []
        prev = None
        covered = np.zeros(n_nodes, dtype=bool)
        for region in tour.leaves():
            if region.size != 1:
                raise RuntimeError(f"Final region {region.id} is not a single node (size {region.size}).")
            node = int(region.members[0])
            if self.safe_mode and prev is not None:
                _, nb = outgoing(np.asarray([prev]))
                if node != prev and not np.any(nb == node):
                    raise RuntimeError("safe_mode [tour]: consecutive nodes are not adjacent.")
            covered[node] = True
            prev = node
            out.append(nodes[node])
        if not np.all(covered):
            raise RuntimeError("The traversal does not cover every node.")
        return out
