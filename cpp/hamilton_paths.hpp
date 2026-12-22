// hamilton_paths.hpp — compiled counterpart of hamilton_paths.py.
//
// Hamiltonian paths through the pixels / voxels of excursion branches, for
// feature_aware_sfc_cpp.cpp. Each function transcribes the Python function of
// the same name; keep both in step (tests/test_feature_aware_sfc_cpp_parity.py).
//
// A cell (pixel, voxel) or block is a Cell<N>: N ints, compared like Python
// tuples (lexicographic operator<).
//
// Shared, for any dimension:
//   hamiltonian_paths        all paths through a small set of cells (DFS)
//   bfs_spanning_tree        spanning tree over blocks, parent before child
//   kruskal_spanning_tree    spanning tree over blocks, preferred edges first
//   tour_tree_edges          the block edges the tour itself walked
//   collect_component, walk_component_path   traversal of a cell graph
// 2D: merge_block_cycles_2d, walk_cell_graph_2d
// 3D: cube merges (Case A / Case B), merge_branch_path, branch_path_between
//
// Where Python iterates a set, this code iterates in sorted order.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hamilton_paths {

using i64 = std::int64_t;

// Raised wherever the Python code raises ValueError / BranchingMergeError.
struct AsmError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// N ints, compared like Python tuples. Only Cell<2> and Cell<3> are used.
// Named fields and a read-only operator[] (no int& into the cell, as
// std::array's has) let GCC keep cells in registers; with std::array the 2D
// assembly ran about 10% slower. Write with set().
template <std::size_t N>
struct Cell;

template <>
struct Cell<2> {
    int a0, a1;
    int operator[](std::size_t k) const { return k == 0 ? a0 : a1; }
    void set(std::size_t k, int x) { (k == 0 ? a0 : a1) = x; }
    friend bool operator==(const Cell& a, const Cell& b) { return a.a0 == b.a0 && a.a1 == b.a1; }
    friend bool operator!=(const Cell& a, const Cell& b) { return !(a == b); }
    friend bool operator<(const Cell& a, const Cell& b) { return a.a0 < b.a0 || (a.a0 == b.a0 && a.a1 < b.a1); }
};

template <>
struct Cell<3> {
    int a0, a1, a2;
    int operator[](std::size_t k) const { return k == 0 ? a0 : (k == 1 ? a1 : a2); }
    void set(std::size_t k, int x) { (k == 0 ? a0 : (k == 1 ? a1 : a2)) = x; }
    friend bool operator==(const Cell& a, const Cell& b) { return a.a0 == b.a0 && a.a1 == b.a1 && a.a2 == b.a2; }
    friend bool operator!=(const Cell& a, const Cell& b) { return !(a == b); }
    friend bool operator<(const Cell& a, const Cell& b) {
        if (a.a0 != b.a0) return a.a0 < b.a0;
        if (a.a1 != b.a1) return a.a1 < b.a1;
        return a.a2 < b.a2;
    }
};
template <std::size_t N>
using Edge = std::pair<Cell<N>, Cell<N>>;

// ===========================================================================
// shared
// ===========================================================================

template <std::size_t N>
inline Cell<N> add(const Cell<N>& a, const Cell<N>& b) {
    Cell<N> r;
    for (std::size_t k = 0; k < N; ++k) r.set(k, a[k] + b[k]);
    return r;
}

// Strict axis adjacency: exactly one unit step along one axis.
template <std::size_t N>
inline bool face_adjacent(const Cell<N>& a, const Cell<N>& b) {
    int s = 0;
    for (std::size_t k = 0; k < N; ++k) s += std::abs(a[k] - b[k]);
    return s == 1;
}

// Chebyshev distance 1: axis or diagonal neighbours.
template <std::size_t N>
inline bool king_adjacent(const Cell<N>& a, const Cell<N>& b) {
    int m = 0;  // Chebyshev distance; distinct integer cells within 1 means exactly 1
    for (std::size_t k = 0; k < N; ++k) m = std::max(m, std::abs(a[k] - b[k]));
    return m == 1;
}

template <std::size_t N>
inline double chebyshev_distance(const Cell<N>& a, const Cell<N>& b) {
    int m = 0;
    for (std::size_t k = 0; k < N; ++k) m = std::max(m, std::abs(a[k] - b[k]));
    return static_cast<double>(m);
}

template <std::size_t N>
inline int manhattan_distance(const Cell<N>& a, const Cell<N>& b) {
    int s = 0;
    for (std::size_t k = 0; k < N; ++k) s += std::abs(a[k] - b[k]);
    return s;
}

// Adjacency tests as function objects (inlined, unlike function pointers).
struct FaceAdjacent {
    template <std::size_t N>
    bool operator()(const Cell<N>& a, const Cell<N>& b) const { return face_adjacent(a, b); }
};
struct KingAdjacent {
    template <std::size_t N>
    bool operator()(const Cell<N>& a, const Cell<N>& b) const { return king_adjacent(a, b); }
};

// Unit steps per axis, + before -: (1,0,0), (-1,0,0), (0,1,0), ...
template <std::size_t N>
inline const std::vector<Cell<N>>& axis_directions() {
    static const std::vector<Cell<N>> dirs = [] {
        std::vector<Cell<N>> out;
        for (std::size_t axis = 0; axis < N; ++axis)
            for (int sign : {1, -1}) {
                Cell<N> d{};
                d.set(axis, sign);
                out.push_back(d);
            }
        return out;
    }();
    return dirs;
}

// Cells of a block (side 2) in the order of offsets.
template <std::size_t N, std::size_t K>
inline std::array<Cell<N>, K> block_cells(const Cell<N>& block, const std::array<Cell<N>, K>& offsets) {
    Cell<N> base;
    for (std::size_t k = 0; k < N; ++k) base.set(k, 2 * block[k]);
    std::array<Cell<N>, K> out;
    for (std::size_t k = 0; k < K; ++k) out[k] = add(base, offsets[k]);
    return out;
}

namespace detail {
template <class C, class Adjacent, class OnPath>
bool hamiltonian_dfs(const std::vector<C>& cells, Adjacent& adjacent, std::size_t length, std::vector<C>& path,
                     std::vector<char>& used, OnPath& on_path) {
    if (path.size() == length) return on_path(path);
    const C current = path.back();
    for (std::size_t k = 0; k < cells.size(); ++k) {
        if (used[k] || !adjacent(current, cells[k])) continue;
        used[k] = 1;
        path.push_back(cells[k]);
        if (hamiltonian_dfs(cells, adjacent, length, path, used, on_path)) return true;
        path.pop_back();
        used[k] = 0;
    }
    return false;
}
}  // namespace detail

// Every path from start over distinct cells, one adjacent step at a time, with
// length cells; depth first, trying the cells in list order. on_path(path) is
// called for each and returns true to stop the search. Returns true if stopped.
template <class C, class Adjacent, class OnPath>
bool hamiltonian_paths(const std::vector<C>& cells, const C& start, Adjacent adjacent, std::size_t length,
                       OnPath on_path) {
    const auto it = std::find(cells.begin(), cells.end(), start);
    if (it == cells.end()) return false;
    std::vector<C> path{start};
    std::vector<char> used(cells.size(), 0);
    used[static_cast<std::size_t>(it - cells.begin())] = 1;
    return detail::hamiltonian_dfs(cells, adjacent, length, path, used, on_path);
}

// All of them, collected.
template <class C, class Adjacent>
std::vector<std::vector<C>> all_hamiltonian_paths(const std::vector<C>& cells, const C& start, Adjacent adjacent,
                                                  std::size_t length) {
    std::vector<std::vector<C>> out;
    hamiltonian_paths(cells, start, adjacent, length, [&](const std::vector<C>& p) {
        out.push_back(p);
        return false;
    });
    return out;
}

template <std::size_t N>
struct TreeStep {
    Cell<N> block;
    std::optional<Cell<N>> d;  // step from parent to child; none for a root
};

// Breadth-first spanning tree over axis-adjacent blocks, parent before child.
// Blocks not reachable from root start new trees, so every block is listed.
template <std::size_t N>
std::vector<TreeStep<N>> bfs_spanning_tree(const std::vector<Cell<N>>& blocks, const Cell<N>& root,
                                           const std::vector<Cell<N>>& directions) {
    const std::set<Cell<N>> block_set(blocks.begin(), blocks.end());
    std::vector<TreeStep<N>> order;
    std::set<Cell<N>> visited;
    auto bfs = [&](const Cell<N>& start) {
        std::vector<TreeStep<N>> queue{{start, std::nullopt}};
        visited.insert(start);
        for (std::size_t q = 0; q < queue.size(); ++q) {
            const TreeStep<N> item = queue[q];
            order.push_back(item);
            for (const Cell<N>& d : directions) {
                const Cell<N> nb = add(item.block, d);
                if (block_set.count(nb) && !visited.count(nb)) {
                    visited.insert(nb);
                    queue.push_back({nb, d});
                }
            }
        }
    };
    bfs(root);
    for (const Cell<N>& b : blocks)
        if (!visited.count(b)) bfs(b);
    return order;
}

template <std::size_t N>
inline Edge<N> sorted_edge(const Cell<N>& a, const Cell<N>& b) {
    return a < b ? Edge<N>{a, b} : Edge<N>{b, a};
}

// The distinct axis-adjacent steps the tour took between blocks of allowed,
// leaving out steps from or to anchor. Preferred edges for the spanning tree.
template <std::size_t N>
std::vector<Edge<N>> tour_tree_edges(const std::vector<Cell<N>>& group, const Cell<N>& anchor,
                                     const std::vector<Cell<N>>& allowed) {
    std::vector<Edge<N>> out;
    if (group.empty() || allowed.empty()) return out;
    const std::set<Cell<N>> allowed_set(allowed.begin(), allowed.end());
    std::set<Edge<N>> seen;
    for (std::size_t k = 0; k + 1 < group.size(); ++k) {
        const Cell<N> a = group[k], b = group[k + 1];
        if (a == anchor || b == anchor || a == b) continue;
        if (!allowed_set.count(a) || !allowed_set.count(b) || !face_adjacent(a, b)) continue;
        if (!seen.insert(sorted_edge(a, b)).second) continue;
        out.push_back({a, b});
    }
    return out;
}

// Spanning tree edges over blocks: the preferred edges first, then the
// remaining axis-adjacent pairs in sorted order. Blocks still not connected
// are attached to the nearest connected block (Manhattan distance, ties to the
// smallest block), which may give a non-adjacent edge.
template <std::size_t N>
std::vector<Edge<N>> kruskal_spanning_tree(const std::vector<Cell<N>>& blocks, const std::vector<Cell<N>>& directions,
                                           const std::vector<Edge<N>>& preferred) {
    std::vector<Edge<N>> tree;
    const std::size_t n = blocks.size();
    if (n == 0) return tree;
    std::map<Cell<N>, int> index_map;
    for (std::size_t k = 0; k < n; ++k) index_map.emplace(blocks[k], static_cast<int>(k));
    auto index_of = [&](const Cell<N>& b) -> int {
        const auto it = index_map.find(b);
        return it == index_map.end() ? -1 : it->second;
    };
    std::vector<int> parent(n);
    for (std::size_t k = 0; k < n; ++k) parent[k] = static_cast<int>(k);
    auto find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](int a, int b) {
        const int ra = find(a), rb = find(b);
        if (ra == rb) return false;
        parent[rb] = ra;
        return true;
    };

    std::set<Edge<N>> seen;
    for (const Edge<N>& e : preferred) {
        const int a = index_of(e.first), b = index_of(e.second);
        if (a < 0 || b < 0 || e.first == e.second || !face_adjacent(e.first, e.second)) continue;
        const Edge<N> key = sorted_edge(e.first, e.second);
        if (seen.count(key)) continue;
        if (unite(a, b)) {
            tree.push_back(e);
            seen.insert(key);
            if (tree.size() == n - 1) return tree;
        }
    }

    std::vector<Edge<N>> candidates;
    for (const Cell<N>& b : blocks)
        for (const Cell<N>& d : directions) {
            const Cell<N> nb = add(b, d);
            if (index_of(nb) < 0) continue;
            const Edge<N> key = sorted_edge(b, nb);
            if (seen.count(key)) continue;
            candidates.push_back({b, nb});
            seen.insert(key);
        }
    std::stable_sort(candidates.begin(), candidates.end());
    for (const Edge<N>& e : candidates) {
        if (unite(index_of(e.first), index_of(e.second))) {
            tree.push_back(e);
            if (tree.size() == n - 1) return tree;
        }
    }

    std::vector<char> connected(n, 0);
    std::vector<int> stack{0};
    while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        if (connected[u]) continue;
        connected[u] = 1;
        for (const Edge<N>& e : tree) {
            const int a = index_of(e.first), b = index_of(e.second);
            if (a == u && !connected[b]) stack.push_back(b);
            else if (b == u && !connected[a]) stack.push_back(a);
        }
    }
    std::vector<Cell<N>> connected_list;
    for (std::size_t k = 0; k < n; ++k)
        if (connected[k]) connected_list.push_back(blocks[k]);
    std::sort(connected_list.begin(), connected_list.end());
    for (std::size_t k = 0; k < n; ++k) {
        if (connected[k]) continue;
        const Cell<N> b = blocks[k];
        const Cell<N>* nearest = nullptr;
        int nd = 0;
        for (const Cell<N>& o : connected_list) {
            const int d = manhattan_distance(o, b);
            if (!nearest || d < nd) {
                nearest = &o;
                nd = d;
            }
        }
        tree.push_back({*nearest, b});
        connected[k] = 1;
        connected_list.push_back(b);
    }
    return tree;
}

// The nodes connected to start in the index graph adj, sorted.
inline std::vector<int> collect_component(const std::vector<std::vector<int>>& adj, int start) {
    std::vector<int> component;
    std::vector<char> seen(adj.size(), 0);
    std::vector<int> stack{start};
    while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        if (seen[u]) continue;
        seen[u] = 1;
        component.push_back(u);
        for (int v : adj[u])
            if (!seen[v]) stack.push_back(v);
    }
    std::sort(component.begin(), component.end());
    return component;
}

// Walk the (sorted) component from start, always to the first unvisited
// neighbour; nodes the walk misses are appended in sorted order.
inline std::vector<int> walk_component_path(const std::vector<std::vector<int>>& adj,
                                            const std::vector<int>& component, int start) {
    std::vector<int> path{start};
    std::vector<char> seen(adj.size(), 0);
    seen[start] = 1;
    std::size_t n_seen = 1;
    int current = start;
    while (n_seen < component.size()) {
        int next = -1;
        for (int v : adj[current])
            if (!seen[v]) {
                next = v;
                break;
            }
        if (next < 0) break;
        path.push_back(next);
        seen[next] = 1;
        ++n_seen;
        current = next;
    }
    if (n_seen < component.size())
        for (int u : component)
            if (!seen[u]) path.push_back(u);
    return path;
}

// ===========================================================================
// 2D: merging the 4-cycles of 2x2 blocks
// ===========================================================================

inline const std::array<Cell<2>, 4> PIXEL_OFFSETS_2D = {{{0, 0}, {0, 1}, {1, 0}, {1, 1}}};  // tl, tr, bl, br
// The 4-cycle of a block as index pairs into PIXEL_OFFSETS_2D: tl-bl, tl-tr, tr-br, bl-br.
constexpr int SQUARE_CYCLE[4][2] = {{0, 2}, {0, 1}, {1, 3}, {2, 3}};

// Pixel edges of the 4-cycles of the blocks in block_edges, merged along each
// axis-adjacent block edge: the two cycle edges on the shared side are
// replaced by the two edges across it. An edge removed once stays removed.
// Non-adjacent block edges are ignored.
inline std::set<Edge<2>> merge_block_cycles_2d(const std::vector<Edge<2>>& block_edges) {
    std::set<Edge<2>> edges, removed;
    auto add_edge = [&](const Cell<2>& a, const Cell<2>& b) {
        const Edge<2> k = sorted_edge(a, b);
        if (!removed.count(k)) edges.insert(k);
    };
    auto remove_edge = [&](const Cell<2>& a, const Cell<2>& b) {
        const Edge<2> k = sorted_edge(a, b);
        removed.insert(k);
        edges.erase(k);
    };
    // Index into SQUARE_CYCLE of the side of px facing d.
    auto side_cut = [](const std::array<Cell<2>, 4>& px, const Cell<2>& d) {
        int side[2] = {-1, -1}, n_side = 0;
        for (int i = 0; i < 4 && n_side < 2; ++i)
            if (std::find(px.begin(), px.end(), add(px[i], d)) == px.end()) side[n_side++] = i;
        for (int c = 0; c < 4; ++c)
            if (SQUARE_CYCLE[c][0] == side[0] && SQUARE_CYCLE[c][1] == side[1]) return c;
        throw AsmError("block side is not a cycle edge");
    };
    for (const Edge<2>& e : block_edges) {
        const Cell<2> start = e.first, end = e.second;
        if (!face_adjacent(start, end)) continue;
        const Cell<2> d{end[0] - start[0], end[1] - start[1]};
        const Cell<2> back{-d[0], -d[1]};
        const auto s_px = block_cells(start, PIXEL_OFFSETS_2D);
        const auto e_px = block_cells(end, PIXEL_OFFSETS_2D);
        const int s_cut = side_cut(s_px, d), e_cut = side_cut(e_px, back);
        for (int i : SQUARE_CYCLE[s_cut]) add_edge(s_px[i], add(s_px[i], d));
        remove_edge(s_px[SQUARE_CYCLE[s_cut][0]], s_px[SQUARE_CYCLE[s_cut][1]]);
        remove_edge(e_px[SQUARE_CYCLE[e_cut][0]], e_px[SQUARE_CYCLE[e_cut][1]]);
        for (int c = 0; c < 4; ++c)
            if (c != s_cut) add_edge(s_px[SQUARE_CYCLE[c][0]], s_px[SQUARE_CYCLE[c][1]]);
        for (int c = 0; c < 4; ++c)
            if (c != e_cut) add_edge(e_px[SQUARE_CYCLE[c][0]], e_px[SQUARE_CYCLE[c][1]]);
    }
    return edges;
}

// Visit every node of the graph (nodes sorted, adj by node index, sorted): one
// component at a time, each walked from a degree <= 1 node next to the
// previous position, reversed if its other end lies closer to it.
inline std::vector<Cell<2>> walk_cell_graph_2d(const std::vector<Cell<2>>& nodes,
                                               const std::vector<std::vector<int>>& adj,
                                               std::optional<Cell<2>> current_ref) {
    const std::size_t n = nodes.size();
    std::vector<char> done(n, 0);
    std::vector<Cell<2>> result;
    for (std::size_t seed = 0; seed < n; ++seed) {
        if (done[seed]) continue;
        const std::vector<int> component = collect_component(adj, static_cast<int>(seed));
        std::vector<int> candidates;
        for (int u : component)
            if (adj[u].size() <= 1) candidates.push_back(u);
        if (candidates.empty()) candidates = component;

        int start = candidates.front();
        if (current_ref) {
            int best = -1;
            double best_d = 0.0;
            for (int pass = 0; pass < 2 && best < 0; ++pass)  // adjacent candidates first
                for (int u : candidates) {
                    if (pass == 0 && !king_adjacent(*current_ref, nodes[u])) continue;
                    const double d = chebyshev_distance(*current_ref, nodes[u]);
                    if (best < 0 || d < best_d) {
                        best = u;
                        best_d = d;
                    }
                }
            start = best;
        }

        std::vector<Cell<2>> path;
        for (int u : walk_component_path(adj, component, start)) path.push_back(nodes[u]);
        if (path.size() > 1 && current_ref) {
            auto penalty = [&](const Cell<2>& p) {
                return king_adjacent(*current_ref, p) ? 0.0 : 100.0 + chebyshev_distance(*current_ref, p);
            };
            if (penalty(path.back()) < penalty(path.front())) std::reverse(path.begin(), path.end());
        }
        result.insert(result.end(), path.begin(), path.end());
        for (int u : component) done[u] = 1;
        if (!path.empty()) current_ref = path.back();
    }
    return result;
}

// ===========================================================================
// 3D: splicing 2x2x2 cubes into a voxel path
// ===========================================================================

using V = Cell<3>;
using VPath = std::vector<V>;

inline const std::array<V, 8> LOCAL_OFFSETS = {
    {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}, {0, 1, 1}, {1, 1, 1}}};

// The 6 Hamiltonian cycles of the cube graph, in local voxel ids.
constexpr int HAMILTON_EDGES[6][8][2] = {
    {{0, 3}, {2, 3}, {1, 2}, {1, 6}, {6, 7}, {4, 7}, {4, 5}, {0, 5}},
    {{0, 1}, {1, 2}, {2, 7}, {6, 7}, {5, 6}, {4, 5}, {3, 4}, {0, 3}},
    {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 7}, {6, 7}, {5, 6}, {0, 5}},
    {{0, 1}, {1, 6}, {5, 6}, {4, 5}, {4, 7}, {2, 7}, {2, 3}, {0, 3}},
    {{0, 3}, {3, 4}, {4, 7}, {2, 7}, {1, 2}, {1, 6}, {5, 6}, {0, 5}},
    {{0, 1}, {1, 6}, {6, 7}, {2, 7}, {2, 3}, {3, 4}, {4, 5}, {0, 5}},
};

inline bool cycle_has_edge(int m, int a, int b) {
    struct Table {
        bool has[6][8][8] = {};
        Table() {
            for (int c = 0; c < 6; ++c)
                for (const auto& e : HAMILTON_EDGES[c]) has[c][e[0]][e[1]] = has[c][e[1]][e[0]] = true;
        }
    };
    static const Table table;
    return table.has[m][a][b];
}

// Hamiltonian cycle m opened at edge (a, b): a path from a to b.
inline std::array<int, 8> cube_cycle_path(int m, int a, int b) {
    int adj[8][2];
    int deg[8] = {};
    for (const auto& e : HAMILTON_EDGES[m]) {
        if ((e[0] == a && e[1] == b) || (e[0] == b && e[1] == a)) continue;
        adj[e[0]][deg[e[0]]++] = e[1];
        adj[e[1]][deg[e[1]]++] = e[0];
    }
    std::array<int, 8> path{};
    path[0] = a;
    int prev = -1, cur = a;
    for (int k = 1; k < 8; ++k) {
        int nxt = -1;
        for (int t = 0; t < deg[cur]; ++t)
            if (adj[cur][t] != prev) {
                nxt = adj[cur][t];
                break;
            }
        path[k] = nxt;
        prev = cur;
        cur = nxt;
    }
    return path;
}

inline const std::array<int, 8> DEFAULT_LOCAL_ORDER = cube_cycle_path(0, 0, 5);  // [0,3,2,1,6,7,4,5]

inline std::array<V, 8> cube_voxels(const V& block) { return block_cells(block, LOCAL_OFFSETS); }

// Local index of voxel v inside cube block, -1 if outside.
inline int local_index(const V& block, const V& v) {
    const V off{v[0] - 2 * block[0], v[1] - 2 * block[1], v[2] - 2 * block[2]};
    for (std::size_t k = 0; k < 3; ++k)
        if (off[k] < 0 || off[k] > 1) return -1;
    for (int k = 0; k < 8; ++k)
        if (LOCAL_OFFSETS[k] == off) return k;
    return -1;
}

inline VPath seed_cube(const V& block) {
    const auto vox = cube_voxels(block);
    VPath out;
    for (int v : DEFAULT_LOCAL_ORDER) out.push_back(vox[v]);
    return out;
}

// A 6-connected path over the cube's 8 voxels from start to end, or none:
// the first such path of hamiltonian_paths over the cube's voxels. Kept as a
// fixed-size search over local indices (precomputed neighbours, no
// allocation), which is faster than the generic search on this hot path.
inline std::optional<VPath> cube_hamiltonian_between(const V& block, const V& start, const V& end) {
    const int s = local_index(block, start), e = local_index(block, end);
    if (s < 0 || e < 0 || s == e) return std::nullopt;
    struct Search {
        int adj[8][3];
        int deg[8] = {};
        int path[8] = {};
        bool used[8] = {};
        int end = -1;
        bool dfs(int len) {
            if (len == 8) return path[7] == end;
            const int cur = path[len - 1];
            for (int t = 0; t < deg[cur]; ++t) {
                const int nxt = adj[cur][t];
                if (used[nxt]) continue;
                used[nxt] = true;
                path[len] = nxt;
                if (dfs(len + 1)) return true;
                used[nxt] = false;
            }
            return false;
        }
    } search;
    for (int a = 0; a < 8; ++a)  // neighbours in local-index order, as the generic search tries them
        for (int b = 0; b < 8; ++b)
            if (face_adjacent(LOCAL_OFFSETS[a], LOCAL_OFFSETS[b])) search.adj[a][search.deg[a]++] = b;
    search.end = e;
    search.path[0] = s;
    search.used[s] = true;
    if (!search.dfs(1)) return std::nullopt;
    const auto vox = cube_voxels(block);
    VPath out(8);
    for (int k = 0; k < 8; ++k) out[k] = vox[search.path[k]];
    return out;
}

inline int floordiv2(int x) { return x >= 0 ? x / 2 : -((-x + 1) / 2); }

inline std::string vstr(const V& v) {
    return "(" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + ")";
}

// CPython's random module: MT19937 seeded with init_by_array, getrandbits,
// _randbelow_with_getrandbits and shuffle. Stands in for the global random
// state the Python Case-A merge draws from.
class PyRandom {
public:
    explicit PyRandom(const std::vector<std::uint32_t>& key) { init_by_array(key); }

    void shuffle(std::vector<int>& x) {
        for (std::size_t i = x.size() - 1; i >= 1; --i) {
            const std::size_t j = randbelow(static_cast<std::uint32_t>(i + 1));
            std::swap(x[i], x[j]);
        }
    }

private:
    static constexpr int N = 624, M = 397;
    std::uint32_t mt_[N];
    int mti_ = N + 1;

    void init_genrand(std::uint32_t s) {
        mt_[0] = s;
        for (mti_ = 1; mti_ < N; ++mti_)
            mt_[mti_] = 1812433253U * (mt_[mti_ - 1] ^ (mt_[mti_ - 1] >> 30)) + static_cast<std::uint32_t>(mti_);
    }
    void init_by_array(const std::vector<std::uint32_t>& key) {
        init_genrand(19650218U);
        int i = 1;
        std::size_t j = 0;
        const std::size_t klen = key.size();
        for (std::size_t k = (static_cast<std::size_t>(N) > klen ? N : klen); k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525U)) + key[j] + static_cast<std::uint32_t>(j);
            ++i;
            ++j;
            if (i >= N) { mt_[0] = mt_[N - 1]; i = 1; }
            if (j >= klen) j = 0;
        }
        for (int k = N - 1; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941U)) - static_cast<std::uint32_t>(i);
            ++i;
            if (i >= N) { mt_[0] = mt_[N - 1]; i = 1; }
        }
        mt_[0] = 0x80000000U;
    }
    std::uint32_t genrand() {
        static const std::uint32_t mag01[2] = {0x0U, 0x9908b0dfU};
        std::uint32_t y;
        if (mti_ >= N) {
            int kk;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt_[kk] & 0x80000000U) | (mt_[kk + 1] & 0x7fffffffU);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt_[kk] & 0x80000000U) | (mt_[kk + 1] & 0x7fffffffU);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            y = (mt_[N - 1] & 0x80000000U) | (mt_[0] & 0x7fffffffU);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            mti_ = 0;
        }
        y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }
    std::uint32_t getrandbits(int k) { return genrand() >> (32 - k); }
    std::uint32_t randbelow(std::uint32_t n) {
        int k = 0;
        for (std::uint32_t m = n; m; m >>= 1) ++k;  // n.bit_length()
        std::uint32_t r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }
};

// Case A (parallel edge): a path edge (a, b) on the shared face whose mirrored
// cube edge lies on one of the 6 cube cycles (tried in random order); the
// cube's cycle opened there is spliced in between a and b.
inline std::optional<VPath> merge_case_a(const VPath& path, const V& md, const V& block, PyRandom& rng) {
    const auto vox = cube_voxels(block);
    for (std::size_t t = 0; t + 1 < path.size(); ++t) {
        const int c1 = local_index(block, add(path[t], md)), c2 = local_index(block, add(path[t + 1], md));
        if (c1 < 0 || c2 < 0) continue;
        std::vector<int> cycles{0, 1, 2, 3, 4, 5};
        rng.shuffle(cycles);
        for (int m : cycles) {
            if (!cycle_has_edge(m, c1, c2)) continue;
            VPath out(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(t) + 1);
            for (int v : cube_cycle_path(m, c1, c2)) out.push_back(vox[v]);
            out.insert(out.end(), path.begin() + static_cast<std::ptrdiff_t>(t) + 1, path.end());
            return out;
        }
    }
    return std::nullopt;
}

// Case B (two U-detours): cover the cube with two U-detours
// [a+md, a+2md, b+2md, b+md] at two disjoint shared-face path edges.
inline VPath merge_case_b(const VPath& path, const V& md, const V& block) {
    const V md2 = add(md, md);
    auto in_cube = [&](const V& v) { return local_index(block, v) >= 0; };
    std::vector<std::size_t> boundary;
    for (std::size_t t = 0; t + 1 < path.size(); ++t)
        if (in_cube(add(path[t], md)) && in_cube(add(path[t + 1], md))) boundary.push_back(t);
    for (std::size_t i = 0; i < boundary.size(); ++i) {
        for (std::size_t j = i + 1; j < boundary.size(); ++j) {
            const std::size_t t1 = boundary[i], t2 = boundary[j];
            if (t2 <= t1 + 1) continue;
            const std::set<V> covered{path[t1], path[t1 + 1], path[t2], path[t2 + 1]};
            if (covered.size() != 4) continue;
            std::set<V> all_new;
            VPath detours[2];
            bool ok = true;
            const std::size_t ts[2] = {t1, t2};
            for (int k = 0; k < 2 && ok; ++k) {
                const V a = path[ts[k]], b = path[ts[k] + 1];
                const VPath d{add(a, md), add(a, md2), add(b, md2), add(b, md)};
                for (const V& v : d)
                    if (!in_cube(v) || all_new.count(v)) ok = false;
                if (!ok) break;
                detours[k] = d;
                all_new.insert(d.begin(), d.end());
            }
            if (!ok || all_new.size() != 8) continue;
            VPath out(path);
            for (int k = 1; k >= 0; --k)  // right to left, so earlier indices stay valid
                out.insert(out.begin() + static_cast<std::ptrdiff_t>(ts[k]) + 1, detours[k].begin(), detours[k].end());
            return out;
        }
    }
    throw AsmError("Case B failed: need two disjoint shared-face edges covering the cube.");
}

// Invariant check: 8 new distinct voxels added, path stays 6-connected.
inline void verify_merge(const VPath& old_path, const VPath& new_path, const V& block) {
    if (new_path.size() != old_path.size() + 8)
        throw AsmError("merge added " +
                       std::to_string(static_cast<i64>(new_path.size()) - static_cast<i64>(old_path.size())) +
                       " voxels, expected 8.");
    // Duplicates via sorted packed ids (voxel coordinates are >= 0 and < 2^20).
    std::vector<i64> ids;
    ids.reserve(new_path.size());
    for (const V& v : new_path) ids.push_back((static_cast<i64>(v[0]) << 40) | (static_cast<i64>(v[1]) << 20) | v[2]);
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) throw AsmError("merge produced a duplicate voxel.");
    for (const V& v : cube_voxels(block))
        if (std::find(new_path.begin(), new_path.end(), v) == new_path.end())
            throw AsmError("merge did not cover all 8 cube voxels.");
    for (std::size_t k = 0; k + 1 < new_path.size(); ++k)
        if (!face_adjacent(new_path[k], new_path[k + 1]))
            throw AsmError("merge broke 6-connectivity at " + vstr(new_path[k]) + "->" + vstr(new_path[k + 1]) + ".");
}

// Merge one cube into the growing voxel path along md (parent -> child):
// Case A, else Case B.
inline VPath merge_cube(const VPath& path, const V& block, const V& md, PyRandom& rng) {
    std::optional<VPath> result = merge_case_a(path, md, block, rng);
    if (!result) result = merge_case_b(path, md, block);
    verify_merge(path, *result, block);
    return std::move(*result);
}

// One 6-connected voxel path over the cubes of a branch, endpoints free: the
// first cube is seeded, the others merged along a BFS spanning tree. Throws
// AsmError if a merge cannot be resolved.
inline VPath merge_branch_path(const std::vector<V>& inner, PyRandom& rng) {
    VPath path;
    for (const TreeStep<3>& step : bfs_spanning_tree(inner, inner.front(), axis_directions<3>()))
        path = step.d ? merge_cube(path, step.block, *step.d, rng) : seed_cube(step.block);
    return path;
}

// Branch path from entry to exit_voxel, both in the mouth cube: the mouth is
// seeded with an entry -> exit Hamiltonian and the other cubes merged in,
// which keeps the endpoints. Up to 12 attempts (Case A is randomized).
inline std::optional<VPath> merge_group_path_between(const std::vector<V>& inner, const V& entry,
                                                     const V& exit_voxel, PyRandom& rng) {
    const V mouth{floordiv2(entry[0]), floordiv2(entry[1]), floordiv2(entry[2])};
    if (mouth != V{floordiv2(exit_voxel[0]), floordiv2(exit_voxel[1]), floordiv2(exit_voxel[2])})
        return std::nullopt;
    if (std::find(inner.begin(), inner.end(), mouth) == inner.end()) return std::nullopt;
    const auto seed = cube_hamiltonian_between(mouth, entry, exit_voxel);
    if (!seed) return std::nullopt;
    const auto order = bfs_spanning_tree(inner, mouth, axis_directions<3>());
    for (const auto& step : order)
        if (step.block != mouth && !step.d) return std::nullopt;

    for (int attempt = 0; attempt < 12; ++attempt) {
        VPath path = *seed;
        try {
            for (const auto& step : order)
                if (step.block != mouth) path = merge_cube(path, step.block, *step.d, rng);
        } catch (const AsmError&) {
            continue;
        }
        if (path.front() == entry && path.back() == exit_voxel) return path;
    }
    return std::nullopt;
}

// Branch path entering next to gap_prev and leaving next to gap_next (anchor
// voxels on the shared face; face_dir the step from anchor to branch), or none.
inline std::optional<VPath> branch_path_between(const V& gap_prev, const V& gap_next, const std::vector<V>& inner,
                                                const std::optional<V>& face_dir, PyRandom& rng) {
    if (!face_dir) return std::nullopt;
    const V entry = add(gap_prev, *face_dir), exit_voxel = add(gap_next, *face_dir);
    if (inner.size() == 1) return cube_hamiltonian_between(inner[0], entry, exit_voxel);
    return merge_group_path_between(inner, entry, exit_voxel, rng);
}

}  // namespace hamilton_paths
