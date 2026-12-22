// feature_aware_sfc_cpp.cpp — compiled curve assembly for FeatureAwareSFC2D / 3D.
//
// Turns the repeated block tour (from FeatureAwareLinearization on the 2x2 / 2x2x2
// block graph) into the pixel / voxel visiting order. Transcribes
//
//   FeatureAwareSFC2D._assemble_curve   (feature_aware_sfc_2d.py)
//   FeatureAwareSFC3D._assemble_curve   (feature_aware_sfc_3d.py)
//   excursion branch paths              (hamilton_paths.py -> hamilton_paths.hpp)
//
// The lookup tables are not duplicated here: Python encodes them per call
// (sfc_cpp_tables.py, encode_tables_2d / 3d) so the Python dicts stay the single
// source. A table key is a string over {x, i, o, e} per face; it is encoded
// as sum(code(char_k) * 4^k) with x=0, i=1, o=2, e=3.
//
// Parity with the Python code (test_feature_aware_sfc_cpp_parity.py):
//   * 2D: every choice is a first-strict-minimum over the same candidate
//     order as Python. Where Python iterates a set (multi-block excursion
//     pixel graphs) this code iterates in sorted order; that tie-break gave
//     identical curves on every image tested.
//   * 3D: Python's random.shuffle (Case-A cube merge) is reproduced exactly
//     with CPython's MT19937 seeding (init_by_array) and _randbelow.
// Any error raises ValueError; the Python wrapper then reruns the Python
// assembly, which raises the original error (and draws its debug plot).
//
// Build with scripts/build_cpp.py (module feature_aware_sfc_cpp).

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hamilton_paths.hpp"

namespace py = pybind11;

namespace {

using namespace hamilton_paths;

// =========================================================================
// Shared: tour -> regular / excursion plan (build_linearization_plan)
// =========================================================================

struct Segment {
    bool excursion;
    i64 begin, end;  // tour slice [begin, end)
};

// The plan's segments are contiguous slices of the tour, in tour order.
std::vector<Segment> build_plan(const std::vector<i64>& ids, i64 n_ids) {
    std::vector<Segment> plan;
    const i64 t = static_cast<i64>(ids.size());
    if (t == 0) return plan;
    std::vector<i64> total(static_cast<std::size_t>(n_ids), 0), seen(static_cast<std::size_t>(n_ids), 0);
    for (i64 b : ids) ++total[b];

    bool in_exc = false;
    i64 anchor = -1;
    i64 start = 0;  // start of the open segment
    for (i64 k = 0; k < t; ++k) {
        const i64 b = ids[k];
        const i64 remaining_after = total[b] - seen[b] - 1;
        if (!in_exc) {
            if (remaining_after > 0) {
                if (k > start) plan.push_back({false, start, k});
                start = k;
                in_exc = true;
                anchor = b;
            }
        } else if (b == anchor && remaining_after == 0) {
            plan.push_back({true, start, k + 1});
            start = k + 1;
            in_exc = false;
            anchor = -1;
        }
        ++seen[b];
    }
    if (start < t) plan.push_back({in_exc, start, t});
    return plan;
}

// =========================================================================
// 2D
// =========================================================================

using P = Cell<2>;  // pixel (row, col)
using B = Cell<2>;  // 2x2 block (row, col)

using OptP = std::optional<P>;
using OptB = std::optional<B>;
using Path = std::vector<P>;
using RefScore = std::array<double, 8>;

// _is_valid_step / _chebyshev_distance of FeatureAwareSFC2D.
inline bool valid_step(P a, P b) {
    if (a == b) return false;
    return std::max(std::abs(a[0] - b[0]), std::abs(a[1] - b[1])) <= 1;
}
inline double cheb(P a, P b) {
    return static_cast<double>(std::max(std::abs(a[0] - b[0]), std::abs(a[1] - b[1])));
}
inline bool diagonal(P a, P b) { return std::abs(a[0] - b[0]) == 1 && std::abs(a[1] - b[1]) == 1; }
inline double euclid(P a, P b) {
    const double dr = static_cast<double>(a[0] - b[0]), dc = static_cast<double>(a[1] - b[1]);
    return std::sqrt(dr * dr + dc * dc);
}
inline double euclid_center(P a, double r, double c) {
    const double dr = static_cast<double>(a[0]) - r, dc = static_cast<double>(a[1]) - c;
    return std::sqrt(dr * dr + dc * dc);
}

// 0 up, 1 right, 2 down, 3 left; -1 if not a 4-neighbour.
inline int dir_index(B b, B n) {
    if (n[0] == b[0] - 1 && n[1] == b[1]) return 0;
    if (n[0] == b[0] && n[1] == b[1] + 1) return 1;
    if (n[0] == b[0] + 1 && n[1] == b[1]) return 2;
    if (n[0] == b[0] && n[1] == b[1] - 1) return 3;
    return -1;
}
inline int dir_index(B b, const OptB& n) { return n ? dir_index(b, *n) : -1; }

// Block pixels in _block_pixel_map order: 0 tl, 1 tr, 2 bl, 3 br.
inline std::array<P, 4> block_pixels(B b) { return block_cells(b, PIXEL_OFFSETS_2D); }
enum { TL = 0, TR = 1, BL = 2, BR = 3 };

// (v1 = b - a, v2 = c - b): 1 - cos(angle); `degenerate` if a vector is 0.
inline double angle_penalty(P a, P b, P c, double degenerate) {
    const double v10 = static_cast<double>(b[0] - a[0]), v11 = static_cast<double>(b[1] - a[1]);
    const double v20 = static_cast<double>(c[0] - b[0]), v21 = static_cast<double>(c[1] - b[1]);
    const double n1 = std::sqrt(v10 * v10 + v11 * v11);
    const double n2 = std::sqrt(v20 * v20 + v21 * v21);
    if (n1 == 0.0 || n2 == 0.0) return degenerate;
    double cos_val = (v10 * v20 + v11 * v21) / (n1 * n2);
    cos_val = std::max(-1.0, std::min(1.0, cos_val));
    return 1.0 - cos_val;
}

struct Tables2D {
    const i64* reg;        // [256][4], valid where reg_ok
    const std::uint8_t* reg_ok;
    const i64* cross;      // [256][4], valid where cross_ok
    const i64* ins_off;    // [257] offsets into ins_val
    const i64* ins_val;
    const std::uint8_t* cross_ok;
};

class Assembler2D {
public:
    Assembler2D(int height, int width, const Tables2D& t)
        : H_(height), W_(width), bh_(height / 2), bw_(width / 2), t_(t),
          visited_(static_cast<std::size_t>(height) * width, 0),
          stamp_(static_cast<std::size_t>(height) * width, 0) {}

    std::vector<i64> run(const std::vector<B>& tour, i64& jump_count) {
        std::vector<i64> ids(tour.size());
        for (std::size_t k = 0; k < tour.size(); ++k)
            ids[k] = static_cast<i64>(tour[k][0]) * bw_ + tour[k][1];
        const std::vector<Segment> plan = build_plan(ids, static_cast<i64>(bh_) * bw_);

        std::vector<i64> out;
        out.reserve(static_cast<std::size_t>(H_) * W_);
        jump_count = 0;
        OptP current;
        std::optional<P> last;
        auto append = [&](P p) {
            if (last && !valid_step(*last, p)) ++jump_count;
            out.push_back(static_cast<i64>(p[0]) * W_ + p[1]);
            visited_[idx(p)] = 1;
            last = p;
        };

        for (std::size_t s = 0; s < plan.size(); ++s) {
            const Segment& seg = plan[s];
            const OptB total_next = s + 1 < plan.size() ? OptB(tour[plan[s + 1].begin]) : std::nullopt;
            const OptB total_prev = s > 0 ? OptB(tour[plan[s - 1].end - 1]) : std::nullopt;
            const std::vector<B> blocks(tour.begin() + seg.begin, tour.begin() + seg.end);
            const Path local = seg.excursion
                                   ? excursion_blocks(blocks, current, total_prev, total_next)
                                   : regular_blocks(blocks, current, total_prev, total_next);
            for (P p : local) append(p);
            if (last) current = *last;
        }

        if (static_cast<i64>(out.size()) != static_cast<i64>(H_) * W_) {
            for (int r = 0; r < H_; ++r)
                for (int c = 0; c < W_; ++c)
                    if (!visited_[static_cast<std::size_t>(r) * W_ + c]) append(P{r, c});
        }
        return out;
    }

private:
    int H_, W_, bh_, bw_;
    Tables2D t_;
    std::vector<char> visited_;
    std::vector<i64> stamp_;  // temp_visited overlay of a candidate build
    i64 stamp_id_ = 0;

    std::size_t idx(P p) const { return static_cast<std::size_t>(p[0]) * W_ + p[1]; }
    bool vis(P p) const { return visited_[idx(p)] != 0; }
    // visited_pixels | temp_visited of the current candidate build
    bool tvis(P p) const { return visited_[idx(p)] != 0 || stamp_[idx(p)] == stamp_id_; }

    // ---- regular blocks ------------------------------------------------
    Path regular_blocks(const std::vector<B>& blocks, OptP current, const OptB& total_prev,
                        const OptB& total_next) {
        Path lin;
        const std::size_t n = blocks.size();
        for (std::size_t k = 0; k < n; ++k) {
            const B block = blocks[k];
            const OptB prev = k > 0 ? OptB(blocks[k - 1]) : total_prev;
            const OptB next = k + 1 < n ? OptB(blocks[k + 1]) : total_next;
            bool any = false;
            for (P p : block_pixels(block)) any |= !vis(p);
            if (!any) continue;
            const Path local = regular_block_from_table(block, prev, next, current);
            for (P p : local) {
                lin.push_back(p);
                visited_[idx(p)] = 1;
            }
            if (!local.empty()) current = local.back();
        }
        return lin;
    }

    Path regular_block_from_table(B block, const OptB& prev, const OptB& next, const OptP& current) {
        int chars[4] = {0, 0, 0, 0};
        const int in_idx = dir_index(block, prev), out_idx = dir_index(block, next);
        if (in_idx >= 0) chars[in_idx] = 1;
        if (out_idx >= 0 && chars[out_idx] != 1) chars[out_idx] = 2;
        const int code = chars[0] + 4 * chars[1] + 16 * chars[2] + 64 * chars[3];
        const auto px = block_pixels(block);

        if (t_.reg_ok[code]) {
            Path ordered;
            for (int k = 0; k < 4; ++k) {
                const P p = px[static_cast<std::size_t>(t_.reg[code * 4 + k])];
                if (!vis(p)) ordered.push_back(p);
            }
            if (!ordered.empty()) {
                if (current && !valid_step(*current, ordered.front()) &&
                    valid_step(*current, ordered.back())) {
                    std::reverse(ordered.begin(), ordered.end());
                }
                return ordered;
            }
        }

        Path available;
        for (P p : px) if (!vis(p)) available.push_back(p);
        if (available.empty()) return {};
        return linearize_block(block, choose_entry(available, current), next, available);
    }

    static P choose_entry(const Path& available, const OptP& current) {
        if (!current) return available.front();
        const P* best = nullptr;
        double best_d = 0.0;
        for (const P& p : available) {
            if (!valid_step(*current, p)) continue;
            const double d = cheb(*current, p);
            if (!best || d < best_d) { best = &p; best_d = d; }
        }
        if (best) return *best;
        for (const P& p : available) {
            const double d = cheb(*current, p);
            if (!best || d < best_d) { best = &p; best_d = d; }
        }
        return *best;
    }

    Path linearize_block(B block, P entry, const OptB& next, const Path& available) {
        if (std::find(available.begin(), available.end(), entry) == available.end()) {
            const P* best = nullptr;
            double bd = 0.0;
            for (const P& p : available) {
                const double d = euclid(p, entry);
                if (!best || d < bd) { best = &p; bd = d; }
            }
            entry = *best;
        }
        const std::vector<Path> paths = all_hamiltonian_paths(available, entry, KingAdjacent{}, available.size());
        if (paths.empty()) return {entry};

        std::vector<P> exits;
        if (next) {
            const auto pa = block_pixels(block);
            const B nb = *next;
            if (nb[0] == block[0] && nb[1] == block[1] + 1) exits = {pa[TR], pa[BR]};
            else if (nb[0] == block[0] && nb[1] == block[1] - 1) exits = {pa[TL], pa[BL]};
            else if (nb[0] == block[0] + 1 && nb[1] == block[1]) exits = {pa[BL], pa[BR]};
            else if (nb[0] == block[0] - 1 && nb[1] == block[1]) exits = {pa[TL], pa[TR]};
        }
        const Path* best = nullptr;
        double best_cost = 0.0;
        for (const Path& path : paths) {
            const P end = path.back();
            double cost = 0.0;
            if (!exits.empty()) {
                cost = euclid(end, exits[0]);
                for (std::size_t k = 1; k < exits.size(); ++k) cost = std::min(cost, euclid(end, exits[k]));
            } else if (next) {
                cost = euclid_center(end, (*next)[0] * 2 + 0.5, (*next)[1] * 2 + 0.5);
            }
            if (!best || cost < best_cost) { best = &path; best_cost = cost; }
        }
        return *best;
    }

    // ---- excursion segment (crossing block + branches) ------------------
    Path excursion_blocks(const std::vector<B>& blocks, const OptP& current, const OptB& total_prev,
                          const OptB& total_next) {
        if (blocks.empty()) return {};
        const B crossing = blocks.front();

        // _extract_excursion_groups
        std::vector<std::vector<B>> groups;
        std::vector<std::size_t> anchors;
        for (std::size_t k = 0; k < blocks.size(); ++k) if (blocks[k] == crossing) anchors.push_back(k);
        if (anchors.size() >= 2) {
            for (std::size_t a = 0; a + 1 < anchors.size(); ++a) {
                std::vector<B> sub(blocks.begin() + anchors[a], blocks.begin() + anchors[a + 1] + 1);
                if (sub.size() >= 2) groups.push_back(std::move(sub));
            }
        }
        if (groups.empty()) groups.push_back(blocks);

        // _first_adjacent_excursion_neighbor per group
        std::vector<OptB> exc_neighbors;
        for (const auto& g : groups) {
            OptB found;
            for (std::size_t k = 1; k < g.size() && !found; ++k)
                if (g[k] != crossing && dir_index(crossing, g[k]) >= 0) found = g[k];
            for (std::size_t k = 1; k < g.size() && !found; ++k)
                if (g[k] != crossing) found = g[k];
            exc_neighbors.push_back(found);
        }

        // _build_crossing_ioe_key
        int chars[4] = {0, 0, 0, 0};
        const int in_idx = dir_index(crossing, total_prev), out_idx = dir_index(crossing, total_next);
        if (in_idx >= 0) chars[in_idx] = 1;
        for (const OptB& e : exc_neighbors) {
            const int ei = dir_index(crossing, e);
            if (ei < 0) continue;
            if (chars[ei] != 0) throw AsmError("crossing key: excursion direction conflict");
            chars[ei] = 3;
        }
        if (out_idx >= 0) {
            if (chars[out_idx] != 0) throw AsmError("crossing key: output direction conflict");
            chars[out_idx] = 2;
        }
        if (chars[0] != 3 && chars[1] != 3 && chars[2] != 3 && chars[3] != 3)
            throw AsmError("crossing key: missing excursion direction");
        const int code = chars[0] + 4 * chars[1] + 16 * chars[2] + 64 * chars[3];
        if (!t_.cross_ok[code]) throw AsmError("missing crossing lookup");
        std::vector<i64> ins(t_.ins_val + t_.ins_off[code], t_.ins_val + t_.ins_off[code + 1]);
        if (ins.size() != groups.size()) throw AsmError("insert positions do not match excursions");

        const auto px = block_pixels(crossing);
        Path cpath;
        for (int k = 0; k < 4; ++k) {
            const P p = px[static_cast<std::size_t>(t_.cross[code * 4 + k])];
            if (!vis(p)) cpath.push_back(p);
        }
        if (cpath.empty()) throw AsmError("crossing order has no available pixels");

        Path local = assemble_crossing(crossing, cpath, ins, groups, current);
        for (P p : local) {
            if (vis(p)) throw AsmError("pixel already visited in excursion segment");
            visited_[idx(p)] = 1;
        }
        return local;
    }

    Path assemble_crossing(B crossing, const Path& cpath, const std::vector<i64>& ins,
                           const std::vector<std::vector<B>>& groups, const OptP& current) {
        for (i64 v : ins)
            if (v < 0 || v > static_cast<i64>(cpath.size())) throw AsmError("insert index out of range");
        for (std::size_t a = 0; a < ins.size(); ++a)
            for (std::size_t b = a + 1; b < ins.size(); ++b)
                if (ins[a] == ins[b]) throw AsmError("duplicate insert positions");

        std::vector<std::vector<std::size_t>> assignments;
        if (groups.size() <= 1) {
            std::vector<std::size_t> a;
            for (std::size_t k = 0; k < groups.size(); ++k) a.push_back(k);
            assignments.push_back(a);
        } else if (groups.size() == 2) {
            assignments = {{0, 1}, {1, 0}};
        } else {
            throw AsmError("unsupported number of excursions");
        }

        bool have = false;
        Path best_path;
        std::pair<i64, double> best_score{0, 0.0};
        for (const auto& assignment : assignments) {
            std::vector<std::pair<i64, std::size_t>> specs;  // (insert idx, group idx)
            for (std::size_t k = 0; k < assignment.size() && k < ins.size(); ++k)
                specs.push_back({ins[k], assignment[k]});
            std::stable_sort(specs.begin(), specs.end(),
                             [](const auto& x, const auto& y) { return x.first < y.first; });
            Path cand;
            std::pair<i64, double> score;
            try {
                cand = candidate_path(crossing, cpath, specs, groups, current, score);
            } catch (const AsmError&) {
                continue;
            }
            if (!have || score < best_score) {
                have = true;
                best_score = score;
                best_path = std::move(cand);
            }
        }
        if (!have) throw AsmError("failed to assemble crossing");
        return best_path;
    }

    Path candidate_path(B crossing, const Path& cpath, const std::vector<std::pair<i64, std::size_t>>& specs,
                        const std::vector<std::vector<B>>& groups, const OptP& current,
                        std::pair<i64, double>& score) {
        ++stamp_id_;  // fresh temp_visited
        Path parts;
        std::size_t cursor = 0;
        const std::size_t len = cpath.size();
        for (const auto& spec : specs) {
            const std::size_t ins = static_cast<std::size_t>(spec.first);
            for (std::size_t k = cursor; k < ins; ++k) parts.push_back(cpath[k]);

            const OptP start_ref = !parts.empty() ? OptP(parts.back()) : current;
            const OptP end_ref = ins < len ? OptP(cpath[ins]) : std::nullopt;
            const OptP start_prev = parts.size() >= 2 ? OptP(parts[parts.size() - 2]) : current;
            const OptP end_next = ins + 1 < len ? OptP(cpath[ins + 1]) : std::nullopt;

            const std::vector<B>& group = groups[spec.second];
            std::vector<B> inner;  // _unique_inner_excursion_blocks
            std::set<B> inner_seen;
            for (B b : group)
                if (b != crossing && inner_seen.insert(b).second) inner.push_back(b);

            const Path exc = inner_blocks(crossing, inner, group, start_ref, end_ref, start_prev, end_next);
            for (P p : exc) {
                if (tvis(p)) throw AsmError("pixel reused in excursion candidate");
                stamp_[idx(p)] = stamp_id_;
            }
            parts.insert(parts.end(), exc.begin(), exc.end());
            cursor = ins;
        }
        for (std::size_t k = cursor; k < len; ++k) parts.push_back(cpath[k]);

        i64 jumps = 0;
        double dist = 0.0;
        OptP prev = current;
        for (P p : parts) {
            if (prev && !valid_step(*prev, p)) { ++jumps; dist += cheb(*prev, p); }
            prev = p;
        }
        score = {jumps, dist};
        return parts;
    }

    // ---- excursion branch (inner blocks) --------------------------------
    Path inner_blocks(B crossing, const std::vector<B>& unique_blocks, const std::vector<B>& group,
                      const OptP& sr, const OptP& er, const OptP& sap, const OptP& ean) {
        if (unique_blocks.empty()) return {};
        if (unique_blocks.size() == 1)
            return single_element(crossing, unique_blocks[0], sr, er, sap, ean);

        static const std::vector<B> BLOCK_DIRECTIONS{{-1, 0}, {1, 0}, {0, -1}, {0, 1}};  // as feature_aware_sfc_2d.py
        const auto pref = tour_tree_edges(group, crossing, unique_blocks);
        const auto tree = kruskal_spanning_tree(unique_blocks, BLOCK_DIRECTIONS, pref);
        const auto ham = merge_block_cycles_2d(tree);

        Path nodes;
        for (B b : unique_blocks)
            for (P p : block_pixels(b))
                if (!tvis(p)) nodes.push_back(p);
        if (nodes.empty()) return {};
        std::sort(nodes.begin(), nodes.end());
        nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
        auto node_of = [&](P p) -> int {
            auto it = std::lower_bound(nodes.begin(), nodes.end(), p);
            return (it != nodes.end() && *it == p) ? static_cast<int>(it - nodes.begin()) : -1;
        };
        std::vector<std::vector<int>> adj(nodes.size());
        for (const auto& e : ham) {
            const int a = node_of(e.first), b = node_of(e.second);
            if (a < 0 || b < 0) continue;
            adj[a].push_back(b);
            adj[b].push_back(a);
        }
        for (auto& l : adj) std::sort(l.begin(), l.end());

        Path lin = walk_cell_graph_2d(nodes, adj, sr);
        if (lin.empty()) throw AsmError("failed to linearize inner excursion blocks");
        return cut_and_orient(lin, sr, er, sap, ean);
    }

    Path single_element(B crossing, B block, const OptP& sr, const OptP& er, const OptP& sap,
                        const OptP& ean) {
        if (dir_index(block, crossing) < 0) throw AsmError("single-element excursion not adjacent");
        Path available;
        for (P p : block_pixels(block)) if (!tvis(p)) available.push_back(p);
        if (available.empty()) throw AsmError("single-element excursion has no pixels");
        std::vector<Path> cands;
        for (P s : available)
            for (Path& c : all_hamiltonian_paths(available, s, KingAdjacent{}, available.size()))
                cands.push_back(std::move(c));
        if (cands.empty()) throw AsmError("no single-element excursion paths");
        const Path* best = nullptr;
        RefScore best_score{};
        for (const Path& c : cands) {
            const RefScore s = ref_score(c, sr, er, sap, ean);
            if (!best || s < best_score) { best = &c; best_score = s; }
        }
        return *best;
    }

    static RefScore ref_score(const Path& path, const OptP& sr, const OptP& er, const OptP& sap,
                              const OptP& ean) {
        double start_pen = 0.0, end_pen = 0.0, start_align = 0.0, end_align = 0.0;
        double start_turn = 0.0, end_turn = 0.0;
        i64 splice_diag = 0, path_diag = 0;
        const std::size_t n = path.size();
        if (sr) {
            if (valid_step(*sr, path[0])) {
                if (diagonal(*sr, path[0])) ++splice_diag;
            } else {
                start_pen = 1000.0 + cheb(*sr, path[0]);
            }
            if (sap) start_align = angle_penalty(*sap, *sr, path[0], 2.0);
            if (n >= 2) start_turn = angle_penalty(*sr, path[0], path[1], 1.0);
        }
        if (er) {
            if (valid_step(path[n - 1], *er)) {
                if (diagonal(path[n - 1], *er)) ++splice_diag;
            } else {
                end_pen = 1000.0 + cheb(path[n - 1], *er);
            }
            if (ean) end_align = angle_penalty(path[n - 1], *er, *ean, 2.0);
            if (n >= 2) end_turn = angle_penalty(path[n - 2], path[n - 1], *er, 1.0);
        }
        for (std::size_t k = 0; k + 1 < n; ++k) if (diagonal(path[k], path[k + 1])) ++path_diag;
        return {start_pen, static_cast<double>(splice_diag), start_align, end_pen,
                static_cast<double>(path_diag), end_align, start_turn, end_turn};
    }

    Path cut_and_orient(const Path& path, const OptP& sr, const OptP& er, const OptP& sap,
                        const OptP& ean) {
        if (path.size() <= 1) return path;
        const Path* best = nullptr;
        Path best_path;
        RefScore best_score{};
        auto consider = [&](const Path& cand) {
            const RefScore s = ref_score(cand, sr, er, sap, ean);
            if (!best || s < best_score) { best_path = cand; best = &best_path; best_score = s; }
        };
        const Path backward(path.rbegin(), path.rend());
        const Path* orientations[2] = {&path, &backward};
        for (const Path* oriented : orientations) {
            consider(*oriented);
            const std::size_t n = oriented->size();
            if (valid_step(oriented->back(), oriented->front())) {
                Path rot(n);
                for (std::size_t shift = 1; shift < n; ++shift) {
                    for (std::size_t k = 0; k < n; ++k) rot[k] = (*oriented)[(k + shift) % n];
                    consider(rot);
                }
            }
        }
        return best_path;
    }

};

// =========================================================================
// 3D
// =========================================================================

using OptV = std::optional<V>;  // also used for blocks (cube coords)

constexpr int FACE_DIRS[6][3] = {
    {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
inline int dir_index_3d(V block, const OptV& n) {
    if (!n) return -1;
    const int d[3] = {(*n)[0] - block[0], (*n)[1] - block[1], (*n)[2] - block[2]};
    for (int f = 0; f < 6; ++f)
        if (d[0] == FACE_DIRS[f][0] && d[1] == FACE_DIRS[f][1] && d[2] == FACE_DIRS[f][2]) return f;
    return -1;
}
struct Tables3D {
    const i64* reg;        // [4096][8]
    const i64* cross;      // [4096][8]
    const i64* ins_off;    // [4097]
    const i64* ins_val;
};

class Assembler3D {
public:
    Assembler3D(int h, int w, int d, const Tables3D& t, const std::vector<std::uint32_t>& seed_key)
        : H_(h), W_(w), D_(d), bh_(h / 2), bw_(w / 2), bd_(d / 2), t_(t), rng_(seed_key),
          visited_(static_cast<std::size_t>(h) * w * d, 0) {}

    std::vector<i64> run(const std::vector<V>& tour, std::vector<std::string>& warnings) {
        std::vector<i64> ids(tour.size());
        for (std::size_t k = 0; k < tour.size(); ++k) ids[k] = block_id(tour[k]);
        const std::vector<Segment> plan = build_plan(ids, static_cast<i64>(bh_) * bw_ * bd_);

        out_.reserve(static_cast<std::size_t>(H_) * W_ * D_);
        for (std::size_t s = 0; s < plan.size(); ++s) {
            const Segment& seg = plan[s];
            const OptV total_prev = s > 0 ? OptV(tour[plan[s - 1].end - 1]) : std::nullopt;
            const OptV total_next = s + 1 < plan.size() ? OptV(tour[plan[s + 1].begin]) : std::nullopt;
            if (!seg.excursion) {
                for (i64 k = seg.begin; k < seg.end; ++k) {
                    const OptV prev = k > seg.begin ? OptV(tour[k - 1]) : total_prev;
                    const OptV next = k + 1 < seg.end ? OptV(tour[k + 1]) : total_next;
                    emit(regular_order(tour[k], prev, next));
                }
            } else {
                const std::vector<V> blocks(tour.begin() + seg.begin, tour.begin() + seg.end);
                emit(excursion_group_order(blocks, total_prev, total_next, warnings));
            }
        }
        if (static_cast<i64>(out_.size()) != static_cast<i64>(H_) * W_ * D_) {
            for (int r = 0; r < H_; ++r)
                for (int c = 0; c < W_; ++c)
                    for (int d = 0; d < D_; ++d) {
                        const std::size_t i = (static_cast<std::size_t>(r) * W_ + c) * D_ + d;
                        if (!visited_[i]) { visited_[i] = 1; out_.push_back(static_cast<i64>(i)); }
                    }
        }
        return std::move(out_);
    }

private:
    int H_, W_, D_, bh_, bw_, bd_;
    Tables3D t_;
    PyRandom rng_;
    std::vector<char> visited_;
    std::vector<i64> out_;

    i64 block_id(V b) const { return (static_cast<i64>(b[0]) * bw_ + b[1]) * bd_ + b[2]; }

    void emit(const VPath& voxels) {
        for (V v : voxels) {
            const std::size_t i = (static_cast<std::size_t>(v[0]) * W_ + v[1]) * D_ + v[2];
            if (!visited_[i]) { visited_[i] = 1; out_.push_back(static_cast<i64>(i)); }
        }
    }

    static int key_code(const int chars[6]) {
        int code = 0;
        for (int k = 5; k >= 0; --k) code = code * 4 + chars[k];
        return code;
    }

    VPath order_voxels(V block, const i64* order) const {
        const auto vox = cube_voxels(block);
        VPath out(8);
        for (int k = 0; k < 8; ++k) out[k] = vox[static_cast<std::size_t>(order[k])];
        return out;
    }

    VPath regular_order(V block, const OptV& prev, const OptV& next) const {
        int chars[6] = {0, 0, 0, 0, 0, 0};
        const int ii = dir_index_3d(block, prev), oo = dir_index_3d(block, next);
        if (ii >= 0) chars[ii] = 1;
        if (oo >= 0 && chars[oo] == 0) chars[oo] = 2;
        return order_voxels(block, t_.reg + key_code(chars) * 8);
    }

    static std::vector<i64> dummy_insert_positions(i64 k) {
        std::vector<i64> pos;
        for (i64 m = 0; m < k; ++m) {
            // int(round(x)): round half to even, as Python
            i64 p = static_cast<i64>(std::nearbyint(static_cast<double>((m + 1) * 8) / static_cast<double>(k + 1)));
            p = std::max<i64>(1, std::min<i64>(7, p));
            while (std::find(pos.begin(), pos.end(), p) != pos.end()) ++p;
            pos.push_back(std::min<i64>(p, 8));
        }
        std::sort(pos.begin(), pos.end());
        return pos;
    }

    VPath excursion_group_order(const std::vector<V>& blocks, const OptV& prev, const OptV& next,
                                std::vector<std::string>& warnings) {
        const V anchor = blocks.front();
        std::vector<std::size_t> anchor_pos;
        for (std::size_t k = 0; k < blocks.size(); ++k) if (blocks[k] == anchor) anchor_pos.push_back(k);
        std::vector<std::vector<V>> raw;
        if (anchor_pos.size() >= 2) {
            for (std::size_t a = 0; a + 1 < anchor_pos.size(); ++a)
                raw.emplace_back(blocks.begin() + anchor_pos[a], blocks.begin() + anchor_pos[a + 1] + 1);
        } else {
            raw.push_back(blocks);
        }

        struct Group { std::vector<V> inner; int face; };
        std::vector<Group> groups;
        for (const auto& g : raw) {
            std::vector<V> inner;  // dict.fromkeys(g) without the anchor
            std::set<V> inner_seen;
            for (V b : g)
                if (b != anchor && inner_seen.insert(b).second) inner.push_back(b);
            if (inner.empty()) continue;
            int face = -1;
            for (V b : inner) {
                face = dir_index_3d(anchor, b);
                if (face >= 0) break;
            }
            groups.push_back({std::move(inner), face});
        }

        const auto anchor_vox = cube_voxels(anchor);
        if (groups.empty()) return regular_order(anchor, prev, next);

        int chars[6] = {0, 0, 0, 0, 0, 0};
        const int ii = dir_index_3d(anchor, prev);
        if (ii >= 0) chars[ii] = 1;
        for (const Group& g : groups)
            if (g.face >= 0 && chars[g.face] == 0) chars[g.face] = 3;
        const int oo = dir_index_3d(anchor, next);
        if (oo >= 0 && chars[oo] == 0) chars[oo] = 2;
        const int code = key_code(chars);
        const i64* order = t_.cross + code * 8;
        std::vector<i64> ins(t_.ins_val + t_.ins_off[code], t_.ins_val + t_.ins_off[code + 1]);
        if (ins.size() != groups.size()) ins = dummy_insert_positions(static_cast<i64>(groups.size()));

        // Insert positions are listed in ascending face order (None last).
        std::vector<std::size_t> face_slots(groups.size());
        for (std::size_t k = 0; k < groups.size(); ++k) face_slots[k] = k;
        std::stable_sort(face_slots.begin(), face_slots.end(), [&](std::size_t a, std::size_t b) {
            const bool na = groups[a].face < 0, nb = groups[b].face < 0;
            if (na != nb) return !na;
            if (na) return false;
            return groups[a].face < groups[b].face;
        });
        std::vector<i64> pos_of_group(groups.size());
        for (std::size_t slot = 0; slot < face_slots.size(); ++slot) pos_of_group[face_slots[slot]] = ins[slot];

        VPath assembled(8);
        for (int k = 0; k < 8; ++k) assembled[k] = anchor_vox[static_cast<std::size_t>(order[k])];
        const VPath anchor_only = assembled;

        std::vector<std::pair<i64, VPath>> specs;
        for (std::size_t m = 0; m < groups.size(); ++m) {
            const i64 p = std::max<i64>(0, std::min<i64>(pos_of_group[m], static_cast<i64>(anchor_only.size())));
            std::optional<VPath> sub;
            if (0 < p && p < static_cast<i64>(anchor_only.size()))
                sub = branch_path_between(anchor_only[p - 1], anchor_only[p], groups[m].inner,
                                          face_dir(groups[m].face), rng_);
            if (!sub) sub = merge_group_path(groups[m].inner, warnings);
            specs.push_back({p, std::move(*sub)});
        }
        std::stable_sort(specs.begin(), specs.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& spec : specs)
            assembled.insert(assembled.begin() + spec.first, spec.second.begin(), spec.second.end());
        return assembled;
    }

    static std::optional<V> face_dir(int face) {
        if (face < 0) return std::nullopt;
        return V{FACE_DIRS[face][0], FACE_DIRS[face][1], FACE_DIRS[face][2]};
    }

    // One path over a branch's cubes; each cube in default order (with a
    // warning) if a merge fails.
    VPath merge_group_path(const std::vector<V>& inner, std::vector<std::string>& warnings) {
        try {
            return merge_branch_path(inner, rng_);
        } catch (const AsmError& exc) {
            warnings.push_back(std::string("branch fallback (") + exc.what() + ") for " +
                               std::to_string(inner.size()) + " cubes");
            VPath out;
            for (const V& b : inner) {
                const VPath o = seed_cube(b);
                out.insert(out.end(), o.begin(), o.end());
            }
            return out;
        }
    }
};

}  // namespace

using I64Array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using U8Array = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

static py::array_t<std::int64_t> to_array(const std::vector<i64>& v) {
    py::array_t<std::int64_t> out(static_cast<py::ssize_t>(v.size()));
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

// (curve, jump_count). curve: row-major pixel indices in visiting order.
static py::tuple assemble_2d(I64Array tour, int height, int width, I64Array reg, U8Array reg_ok,
                             I64Array cross, I64Array ins_off, I64Array ins_val, U8Array cross_ok) {
    if (tour.ndim() != 2 || (tour.shape(0) > 0 && tour.shape(1) != 2))
        throw std::runtime_error("assemble_2d: tour must have shape (T, 2)");
    if (reg.size() != 256 * 4 || reg_ok.size() != 256 || cross.size() != 256 * 4 ||
        ins_off.size() != 257 || cross_ok.size() != 256)
        throw std::runtime_error("assemble_2d: bad table shapes");
    std::vector<B> blocks(static_cast<std::size_t>(tour.shape(0)));
    const i64* td = tour.data();
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        blocks[k] = B{static_cast<int>(td[2 * k]), static_cast<int>(td[2 * k + 1])};
        if (blocks[k][0] < 0 || blocks[k][1] < 0 || blocks[k][0] >= height / 2 || blocks[k][1] >= width / 2)
            throw std::runtime_error("assemble_2d: tour block out of range");
    }
    Tables2D t{reg.data(), reg_ok.data(), cross.data(), ins_off.data(), ins_val.data(), cross_ok.data()};
    std::vector<i64> curve;
    i64 jumps = 0;
    std::string error;
    {
        py::gil_scoped_release release;
        try {
            Assembler2D a(height, width, t);
            curve = a.run(blocks, jumps);
        } catch (const AsmError& e) {
            error = e.what();
        }
    }
    if (!error.empty()) throw py::value_error(error);
    return py::make_tuple(to_array(curve), jumps);
}

// (curve, warnings). curve: row-major voxel indices in visiting order.
static py::tuple assemble_3d(I64Array tour, int height, int width, int depth, I64Array reg,
                             I64Array cross, I64Array ins_off, I64Array ins_val,
                             std::vector<std::uint32_t> seed_key) {
    if (tour.ndim() != 2 || (tour.shape(0) > 0 && tour.shape(1) != 3))
        throw std::runtime_error("assemble_3d: tour must have shape (T, 3)");
    if (reg.size() != 4096 * 8 || cross.size() != 4096 * 8 || ins_off.size() != 4097)
        throw std::runtime_error("assemble_3d: bad table shapes");
    if (seed_key.empty()) throw std::runtime_error("assemble_3d: empty seed key");
    std::vector<V> blocks(static_cast<std::size_t>(tour.shape(0)));
    const i64* td = tour.data();
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        blocks[k] = V{static_cast<int>(td[3 * k]), static_cast<int>(td[3 * k + 1]), static_cast<int>(td[3 * k + 2])};
        if (blocks[k][0] < 0 || blocks[k][1] < 0 || blocks[k][2] < 0 || blocks[k][0] >= height / 2 ||
            blocks[k][1] >= width / 2 || blocks[k][2] >= depth / 2)
            throw std::runtime_error("assemble_3d: tour block out of range");
    }
    Tables3D t{reg.data(), cross.data(), ins_off.data(), ins_val.data()};
    std::vector<i64> curve;
    std::vector<std::string> warnings;
    std::string error;
    {
        py::gil_scoped_release release;
        try {
            Assembler3D a(height, width, depth, t, seed_key);
            curve = a.run(blocks, warnings);
        } catch (const AsmError& e) {
            error = e.what();
        }
    }
    if (!error.empty()) throw py::value_error(error);
    return py::make_tuple(to_array(curve), warnings);
}

PYBIND11_MODULE(feature_aware_sfc_cpp, m) {
    m.doc() = "Compiled curve assembly for FeatureAwareSFC2D / FeatureAwareSFC3D.";
    m.def("assemble_2d", &assemble_2d, py::arg("tour"), py::arg("height"), py::arg("width"),
          py::arg("reg"), py::arg("reg_ok"), py::arg("cross"), py::arg("ins_off"), py::arg("ins_val"),
          py::arg("cross_ok"));
    m.def("assemble_3d", &assemble_3d, py::arg("tour"), py::arg("height"), py::arg("width"),
          py::arg("depth"), py::arg("reg"), py::arg("cross"), py::arg("ins_off"), py::arg("ins_val"),
          py::arg("seed_key"));
}
