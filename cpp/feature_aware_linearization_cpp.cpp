#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

using i64 = std::int64_t;

constexpr double TIE_TOLERANCE = 1e-9;

// Stats layout, mirrors STAT_KEYS in feature_aware_linearization.py.
enum Stat { S_SPLITS, S_DOUBLE_ANCHOR, S_ROOT, S_ONE_SIDED, S_TWO_SIDED,
            S_ONLY_ONE_VALID, S_SWAPPED, S_FAILED, S_COUNT };

// One bisection's dendrogram; every cluster is a contiguous slice of leaf_seq
// (dendrogram in-order, first part then second part).
struct Tree {
    std::vector<std::array<i64, 2>> merges;  // children of cluster id n_atoms + i
    std::vector<i64> csize;
    i64 n_atoms = 0;
    std::vector<i64> leaf_seq;
};

struct Hier {  // a region's pending sub-split; null tree = leaf
    std::shared_ptr<Tree> tree;
    i64 cid = -1;
    i64 lo = 0, hi = 0;
};

struct Region {
    std::vector<i64> members;  // ascending
    Hier hier;
    i64 tour_occ = -1;
    std::vector<double> mean;  // cached mean feature (empty = not computed)
};

struct Span {
    const i64* data;
    i64 len;
};

// A candidate split: two parts with their sub-hierarchies.
struct Parts {
    Span first, second;
    Hier first_hier, second_hier;
};

class Runner {
public:
    Runner(const i64* offsets, const i64* dst, const double* feats, i64 n, i64 d,
           bool use_stored_hierarchy)
        : off_(offsets), dst_(dst), feats_(feats), n_(n), d_(d),
          use_stored_(use_stored_hierarchy),
          region_mask_(n, 0), pred_mask_(n, 0), succ_mask_(n, 0),
          mask_b_(n, 0), seen_(n, 0), assign_(n, -1), stats_(S_COUNT, 0) {}

    int run(std::vector<i64>& tour_out, std::string& message) {
        std::vector<i64> all(static_cast<std::size_t>(n_));
        std::iota(all.begin(), all.end(), i64(0));
        const i64 root = create_region(std::move(all), Hier{});
        occ_region_.push_back(root);
        occ_prev_.push_back(-1);
        occ_next_.push_back(-1);
        head_ = 0;
        regions_[root].tour_occ = 0;
        push_region(root);

        const i64 max_splits = 20 * n_;
        i64 n_splits = 0;
        while (!heap_.empty() && n_splits < max_splits) {
            const i64 rid = -heap_.top().second;
            heap_.pop();
            if (static_cast<i64>(regions_[rid].members.size()) < 2) continue;

            const i64 occ = regions_[rid].tour_occ;
            const i64 pocc = occ_prev_[occ], socc = occ_next_[occ];
            pred_rid_ = pocc >= 0 ? occ_region_[pocc] : -1;
            succ_rid_ = socc >= 0 ? occ_region_[socc] : -1;
            set_mask(region_mask_, regions_[rid].members, 1);
            if (pred_rid_ >= 0) set_mask(pred_mask_, regions_[pred_rid_].members, 1);
            if (succ_rid_ >= 0) set_mask(succ_mask_, regions_[succ_rid_].members, 1);

            int rc = 0;
            const bool ok = split_region(rid, rc, message);

            set_mask(region_mask_, regions_[rid].members, 0);
            if (pred_rid_ >= 0) set_mask(pred_mask_, regions_[pred_rid_].members, 0);
            if (succ_rid_ >= 0) set_mask(succ_mask_, regions_[succ_rid_].members, 0);
            if (rc != 0) return rc;
            if (ok) ++n_splits;
        }

        std::vector<char> covered(static_cast<std::size_t>(n_), 0);
        for (i64 o = head_; o >= 0; o = occ_next_[o]) {
            const Region& reg = regions_[occ_region_[o]];
            if (reg.members.size() != 1) {
                message = "Final region " + std::to_string(occ_region_[o]) +
                          " is not a single node (size " +
                          std::to_string(reg.members.size()) + ").";
                return 1;
            }
            covered[reg.members[0]] = 1;
            tour_out.push_back(reg.members[0]);
        }
        for (i64 u = 0; u < n_; ++u) {
            if (!covered[u]) {
                message = "The traversal does not cover every node.";
                return 1;
            }
        }
        return 0;
    }

    const std::vector<i64>& stats() const { return stats_; }

private:
    const i64* off_;
    const i64* dst_;
    const double* feats_;
    i64 n_, d_;
    bool use_stored_;

    std::vector<Region> regions_;
    std::vector<i64> occ_region_, occ_prev_, occ_next_;
    i64 head_ = -1;
    std::priority_queue<std::pair<i64, i64>> heap_;  // (size, -id): largest, then smallest id
    std::vector<char> region_mask_, pred_mask_, succ_mask_, mask_b_, seen_;
    std::vector<i64> assign_;
    std::vector<i64> stats_;
    i64 pred_rid_ = -1, succ_rid_ = -1;

    // Clusters (size 2 * region size): mean, size, smallest node, anchor
    // count, active flag, incidence-list head, neighbour mark.
    std::vector<double> w_mean_;
    std::vector<i64> w_csize_, w_cmin_, w_canchor_, w_head_, w_mark_;
    std::vector<char> w_act_;
    // Edges between clusters: endpoints, alive flag; e_next_ links the
    // incidence nodes (node 2e sits in e_u_[e]'s list, 2e + 1 in e_v_[e]'s).
    std::vector<i64> e_u_, e_v_, e_next_;
    std::vector<char> e_alive_;
    std::vector<i64> touched_;
    // Indexed binary min-heap over edge ids, key (h_cost_, h_a_, h_b_);
    // h_pos_[e] is e's slot in h_data_, -1 if absent.
    std::vector<i64> h_data_, h_pos_, h_a_, h_b_;
    std::vector<double> h_cost_;

    template <typename T>
    static void grow(std::vector<T>& v, i64 size) {
        if (static_cast<i64>(v.size()) < size) v.resize(static_cast<std::size_t>(size));
    }

    // ---- indexed heap ------------------------------------------------------
    bool heap_less(i64 x, i64 y) const {
        if (h_cost_[x] != h_cost_[y]) return h_cost_[x] < h_cost_[y];
        if (h_a_[x] != h_a_[y]) return h_a_[x] < h_a_[y];
        return h_b_[x] < h_b_[y];
    }
    void heap_place(i64 slot, i64 e) {
        h_data_[slot] = e;
        h_pos_[e] = slot;
    }
    void heap_sift_up(i64 slot) {
        const i64 e = h_data_[slot];
        while (slot > 0) {
            const i64 parent = (slot - 1) >> 1;
            if (!heap_less(e, h_data_[parent])) break;
            heap_place(slot, h_data_[parent]);
            slot = parent;
        }
        heap_place(slot, e);
    }
    void heap_sift_down(i64 slot) {
        const i64 n = static_cast<i64>(h_data_.size());
        const i64 e = h_data_[slot];
        while (true) {
            i64 child = 2 * slot + 1;
            if (child >= n) break;
            if (child + 1 < n && heap_less(h_data_[child + 1], h_data_[child])) ++child;
            if (!heap_less(h_data_[child], e)) break;
            heap_place(slot, h_data_[child]);
            slot = child;
        }
        heap_place(slot, e);
    }
    void heap_push(i64 e) {
        h_data_.push_back(e);
        heap_sift_up(static_cast<i64>(h_data_.size()) - 1);
    }
    void heap_update(i64 e) {
        const i64 slot = h_pos_[e];
        heap_sift_up(slot);
        heap_sift_down(h_pos_[e]);
    }
    void heap_remove(i64 e) {
        const i64 slot = h_pos_[e];
        const i64 last = h_data_.back();
        h_data_.pop_back();
        h_pos_[e] = -1;
        if (last == e) return;
        heap_place(slot, last);
        heap_update(last);
    }
    i64 heap_pop() {
        const i64 e = h_data_[0];
        heap_remove(e);
        return e;
    }

    // ---- bookkeeping -------------------------------------------------------
    i64 create_region(std::vector<i64>&& members, Hier hier) {
        regions_.push_back(Region{std::move(members), std::move(hier), -1, {}});
        return static_cast<i64>(regions_.size()) - 1;
    }

    void push_region(i64 rid) {
        const i64 size = static_cast<i64>(regions_[rid].members.size());
        if (size >= 2) heap_.push({size, -rid});
    }

    static void set_mask(std::vector<char>& mask, const std::vector<i64>& nodes, char value) {
        for (i64 u : nodes) mask[u] = value;
    }
    static void set_mask_span(std::vector<char>& mask, Span s, char value) {
        for (i64 i = 0; i < s.len; ++i) mask[s.data[i]] = value;
    }

    void splice(i64 rid, const std::vector<i64>& seq) {
        const i64 occ = regions_[rid].tour_occ;
        const i64 prev = occ_prev_[occ], nxt = occ_next_[occ];
        i64 first_new = -1, last_new = -1;
        std::vector<i64> new_occs;
        new_occs.reserve(seq.size());
        for (i64 srid : seq) {
            const i64 o = static_cast<i64>(occ_region_.size());
            occ_region_.push_back(srid);
            occ_prev_.push_back(last_new);
            occ_next_.push_back(-1);
            if (last_new >= 0) occ_next_[last_new] = o;
            if (first_new < 0) first_new = o;
            last_new = o;
            new_occs.push_back(o);
        }
        occ_prev_[first_new] = prev;
        occ_next_[last_new] = nxt;
        if (prev >= 0) occ_next_[prev] = first_new; else head_ = first_new;
        if (nxt >= 0) occ_prev_[nxt] = last_new;
        for (std::size_t i = 0; i < seq.size(); ++i) {
            int count = 0;
            for (i64 other : seq) count += (other == seq[i]);
            if (count == 1) regions_[seq[i]].tour_occ = new_occs[i];
        }
    }

    // ---- graph queries -----------------------------------------------------
    bool has_border(Span nodes, const std::vector<char>& mask) const {
        for (i64 i = 0; i < nodes.len; ++i) {
            const i64 u = nodes.data[i];
            for (i64 e = off_[u]; e < off_[u + 1]; ++e)
                if (mask[dst_[e]]) return true;
        }
        return false;
    }

    std::vector<i64> border_nodes(const std::vector<i64>& members,
                                  const std::vector<char>& mask) const {
        std::vector<i64> out;
        for (i64 u : members) {
            for (i64 e = off_[u]; e < off_[u + 1]; ++e) {
                if (mask[dst_[e]]) { out.push_back(u); break; }
            }
        }
        if (out.empty()) return members;
        return out;
    }

    std::vector<std::vector<i64>> components_without(const std::vector<i64>& members, i64 pivot) {
        std::vector<std::vector<i64>> comps;
        for (i64 start : members) {
            if (start == pivot || seen_[start]) continue;
            std::vector<i64> comp{start};
            seen_[start] = 1;
            std::size_t cursor = 0;
            while (cursor < comp.size()) {
                const i64 u = comp[cursor++];
                for (i64 e = off_[u]; e < off_[u + 1]; ++e) {
                    const i64 v = dst_[e];
                    if (v == pivot || !region_mask_[v] || seen_[v]) continue;
                    seen_[v] = 1;
                    comp.push_back(v);
                }
            }
            comps.push_back(std::move(comp));
        }
        for (i64 u : members) seen_[u] = 0;
        return comps;
    }

    // ---- ordering costs ----------------------------------------------------
    void mean_of(const i64* nodes, i64 len, std::vector<double>& out) const {
        out.assign(static_cast<std::size_t>(d_), 0.0);
        for (i64 i = 0; i < len; ++i) {
            const double* row = feats_ + nodes[i] * d_;
            for (i64 k = 0; k < d_; ++k) out[k] += row[k];
        }
        for (i64 k = 0; k < d_; ++k) out[k] /= static_cast<double>(len);
    }

    const std::vector<double>& region_mean(i64 rid) {
        Region& reg = regions_[rid];
        if (reg.mean.empty())
            mean_of(reg.members.data(), static_cast<i64>(reg.members.size()), reg.mean);
        return reg.mean;
    }

    // |mean(neighbour) - mean(part)|, the centroid ordering cost.
    double centroid_cost(i64 neighbour, const std::vector<double>& part_mean) {
        const std::vector<double>& nb = region_mean(neighbour);
        double acc = 0.0;
        for (i64 k = 0; k < d_; ++k) {
            const double diff = part_mean[k] - nb[k];
            acc += diff * diff;
        }
        return std::sqrt(acc);
    }

    // choose_order: 0 = no valid order, 1 = keep (first, second), 2 = swap.
    int choose_order(Span first, Span second) {
        set_mask_span(mask_b_, second, 1);
        const bool touching = has_border(first, mask_b_);
        set_mask_span(mask_b_, second, 0);
        if (!touching) return 0;

        const bool has_p = pred_rid_ >= 0, has_s = succ_rid_ >= 0;
        if (!has_p && !has_s) {
            ++stats_[S_ROOT];
            return 1;  // first split: default order
        }
        const bool p1 = has_p && has_border(first, pred_mask_);
        const bool p2 = has_p && has_border(second, pred_mask_);
        const bool s1 = has_s && has_border(first, succ_mask_);
        const bool s2 = has_s && has_border(second, succ_mask_);
        const bool ok_ab = (!has_p || p1) && (!has_s || s2);
        const bool ok_ba = (!has_p || p2) && (!has_s || s1);

        ++stats_[(has_p && has_s) ? S_TWO_SIDED : S_ONE_SIDED];
        if (!ok_ab && !ok_ba) return 0;
        if (ok_ab != ok_ba) {
            ++stats_[S_ONLY_ONE_VALID];
            return ok_ab ? 1 : 2;
        }
        std::vector<double> mean_first, mean_second;
        mean_of(first.data, first.len, mean_first);
        mean_of(second.data, second.len, mean_second);
        // Same summation order as the Python order_cost: P term, then S term.
        const double cost_ab = (has_p ? centroid_cost(pred_rid_, mean_first) : 0.0) +
                               (has_s ? centroid_cost(succ_rid_, mean_second) : 0.0);
        const double cost_ba = (has_p ? centroid_cost(pred_rid_, mean_second) : 0.0) +
                               (has_s ? centroid_cost(succ_rid_, mean_first) : 0.0);
        if (cost_ba < cost_ab - TIE_TOLERANCE * (cost_ab + cost_ba)) {
            ++stats_[S_SWAPPED];
            return 2;
        }
        return 1;
    }

    // ---- Ward bisection with the anchor-set rule ---------------------------
    // `anchors` empty = unconstrained. On success fills `out` with the part
    // holding the smallest node index first.
    bool ward_bisection(const std::vector<i64>& members, const std::vector<i64>& anchors,
                        std::shared_ptr<Tree>& tree_out, i64& first_id, i64& second_id,
                        i64& len_first) {
        const i64 n_atoms = static_cast<i64>(members.size());
        if (n_atoms < 2) return false;
        const i64 n_anchor = static_cast<i64>(anchors.size());

        for (i64 i = 0; i < n_atoms; ++i) assign_[members[i]] = i;


        const i64 cap = 2 * n_atoms;
        grow(w_mean_, static_cast<std::size_t>(cap * d_));
        grow(w_csize_, cap);
        grow(w_cmin_, cap);
        grow(w_canchor_, cap);
        grow(w_head_, cap);
        grow(w_mark_, cap);
        grow(w_act_, cap);
        std::fill_n(w_canchor_.begin(), cap, 0);
        std::fill_n(w_act_.begin(), cap, 0);
        std::fill_n(w_mark_.begin(), cap, -1);
        std::fill_n(w_head_.begin(), cap, -1);
        double* const mean = w_mean_.data();
        std::vector<i64>& csize = w_csize_;
        std::vector<i64>& cmin = w_cmin_;
        std::vector<i64>& canchor = w_canchor_;
        std::vector<char>& act = w_act_;
        std::vector<i64>& head = w_head_;
        std::vector<i64>& mark = w_mark_;

        e_u_.clear();
        e_v_.clear();
        e_next_.clear();
        e_alive_.clear();
        auto add_edge = [&](i64 a, i64 b) {
            const i64 e = static_cast<i64>(e_u_.size());
            e_u_.push_back(a);
            e_v_.push_back(b);
            e_alive_.push_back(1);
            e_next_.push_back(head[a]);  // node 2e in a's list
            head[a] = 2 * e;
            e_next_.push_back(head[b]);  // node 2e + 1 in b's list
            head[b] = 2 * e + 1;
        };

        for (i64 i = 0; i < n_atoms; ++i) {
            const i64 u = members[i];
            const double* row = feats_ + u * d_;
            for (i64 k = 0; k < d_; ++k) mean[i * d_ + k] = row[k];
            csize[i] = 1;
            cmin[i] = u;
            act[i] = 1;
        }
        for (i64 i = 0; i < n_atoms; ++i) {
            const i64 u = members[i];
            for (i64 e = off_[u]; e < off_[u + 1]; ++e) {
                const i64 v = dst_[e];
                if (!region_mask_[v]) continue;
                const i64 aid = assign_[v];
                // One edge per pair: added from its smaller end, duplicates skipped.
                if (aid > i && mark[aid] != i) {
                    mark[aid] = i;
                    add_edge(i, aid);
                }
            }
        }
        std::fill_n(mark.begin(), n_atoms, -1);
        for (i64 u : anchors) canchor[assign_[u]] = 1;
        for (i64 u : members) assign_[u] = -1;

        const i64 n_edges = static_cast<i64>(e_u_.size());
        h_data_.clear();
        grow(h_pos_, n_edges);
        grow(h_cost_, n_edges);
        grow(h_a_, n_edges);
        grow(h_b_, n_edges);
        std::fill_n(h_pos_.begin(), n_edges, -1);

        std::vector<std::array<i64, 2>> merge_children;
        merge_children.reserve(static_cast<std::size_t>(n_atoms));
        i64 active_count = n_atoms;
        i64 next_id = n_atoms;

        // Insert, re-key or (if the merge is forbidden) remove edge e = {ca, cb}.
        auto set_key = [&](i64 e, i64 ca, i64 cb) {
            if (n_anchor && canchor[ca] + canchor[cb] >= n_anchor) {  // cost +inf
                if (h_pos_[e] >= 0) heap_remove(e);
                return;
            }
            const double sa = static_cast<double>(csize[ca]);
            const double sb = static_cast<double>(csize[cb]);
            const double* pa = mean + ca * d_;
            const double* pb = mean + cb * d_;
            double acc = 0.0;
            for (i64 k = 0; k < d_; ++k) {
                const double diff = pa[k] - pb[k];
                acc += diff * diff;
            }
            h_cost_[e] = (sa * sb) / (sa + sb) * acc;
            h_a_[e] = ca < cb ? ca : cb;
            h_b_[e] = ca < cb ? cb : ca;
            if (h_pos_[e] < 0) heap_push(e); else heap_update(e);
        };
        auto kill = [&](i64 e) {
            e_alive_[e] = 0;
            if (h_pos_[e] >= 0) heap_remove(e);
        };

        for (i64 e = 0; e < n_edges; ++e) set_key(e, e_u_[e], e_v_[e]);

        while (active_count > 2) {
            if (h_data_.empty()) return false;
            const i64 fe = heap_pop();
            const i64 a = h_a_[fe], b = h_b_[fe];
            e_alive_[fe] = 0;
            const i64 nw = next_id++;
            const i64 sa = csize[a], sb = csize[b];
            for (i64 k = 0; k < d_; ++k)
                mean[nw * d_ + k] = (mean[a * d_ + k] * static_cast<double>(sa) +
                                     mean[b * d_ + k] * static_cast<double>(sb)) /
                                    static_cast<double>(sa + sb);
            csize[nw] = sa + sb;
            cmin[nw] = std::min(cmin[a], cmin[b]);
            canchor[nw] = canchor[a] + canchor[b];
            act[a] = 0;
            act[b] = 0;
            act[nw] = 1;
            --active_count;
            merge_children.push_back({a, b});

            // Move the surviving incidence nodes of a and b into nw's list.
            touched_.clear();
            i64 tail = -1;
            for (const i64 c : {a, b}) {
                i64 node = head[c];
                while (node >= 0) {
                    const i64 next = e_next_[node];
                    const i64 e = node >> 1;
                    if (e_alive_[e]) {
                        const bool c_is_u = e_u_[e] == c;
                        const i64 x = c_is_u ? e_v_[e] : e_u_[e];
                        if (x == a || x == b) {
                            kill(e);
                        } else if (mark[x] >= 0) {
                            kill(e);  // nw already reaches x through another edge
                        } else {
                            mark[x] = e;
                            touched_.push_back(x);
                            if (c_is_u) e_u_[e] = nw; else e_v_[e] = nw;
                            e_next_[node] = -1;
                            if (tail < 0) head[nw] = node; else e_next_[tail] = node;
                            tail = node;
                        }
                    }
                    node = next;
                }
                head[c] = -1;
            }
            for (const i64 x : touched_) {
                set_key(mark[x], nw, x);
                mark[x] = -1;
            }
        }

        i64 id0 = -1, id1 = -1;
        for (i64 cid = 0; cid < next_id; ++cid) {
            if (!act[cid]) continue;
            if (id0 < 0) id0 = cid; else id1 = cid;
        }
        if (id1 < 0) return false;
        if (cmin[id1] < cmin[id0]) std::swap(id0, id1);
        if (n_anchor && !(canchor[id0] && canchor[id1])) return false;

        auto leaf_order = [&](i64 root, std::vector<i64>& order) {
            std::vector<i64> stack{root};
            while (!stack.empty()) {
                const i64 cid = stack.back();
                stack.pop_back();
                if (cid < n_atoms) {
                    order.push_back(cid);
                } else {
                    const auto& ch = merge_children[cid - n_atoms];
                    stack.push_back(ch[1]);  // left pops first
                    stack.push_back(ch[0]);
                }
            }
        };
        std::vector<i64> order_first, order_second;
        leaf_order(id0, order_first);
        leaf_order(id1, order_second);

        auto tree = std::make_shared<Tree>();
        tree->merges = std::move(merge_children);
        tree->csize.assign(csize.begin(), csize.begin() + next_id);
        tree->n_atoms = n_atoms;
        tree->leaf_seq.reserve(static_cast<std::size_t>(n_atoms));
        for (i64 a : order_first) tree->leaf_seq.push_back(members[a]);
        for (i64 a : order_second) tree->leaf_seq.push_back(members[a]);

        tree_out = std::move(tree);
        first_id = id0;
        second_id = id1;
        len_first = static_cast<i64>(order_first.size());
        return true;
    }

    static std::vector<i64> sorted_copy(Span s) {
        std::vector<i64> out(s.data, s.data + s.len);
        std::sort(out.begin(), out.end());
        return out;
    }

    // Commit the ordered parts (orientation 1 keep, 2 swap).
    void commit(i64 rid, const Parts& p, int orientation) {
        Span left = p.first, right = p.second;
        Hier left_hier = p.first_hier, right_hier = p.second_hier;
        if (orientation == 2) {
            std::swap(left, right);
            std::swap(left_hier, right_hier);
        }
        const i64 l = create_region(sorted_copy(left), std::move(left_hier));
        const i64 r = create_region(sorted_copy(right), std::move(right_hier));
        splice(rid, {l, r});
        push_region(l);
        push_region(r);
        ++stats_[S_SPLITS];
    }

    static i64 span_min(Span s) {
        return *std::min_element(s.data, s.data + s.len);
    }

    // ---- one popped region (run_split) -------------------------------------
    bool split_region(i64 rid, int& rc, std::string& message) {
        const std::vector<i64> members = regions_[rid].members;  // copy: regions_ may grow
        const bool has_p = pred_rid_ >= 0, has_s = succ_rid_ >= 0;
        std::vector<i64> left, right;
        if (has_p) left = border_nodes(members, pred_mask_);
        if (has_s) right = border_nodes(members, succ_mask_);

        if (has_p && has_s && left.size() == 1 && right.size() == 1 && left[0] == right[0])
            return double_anchor_split(rid, members, left[0], rc, message);

        // 1) Reuse the stored hierarchy split if some order is valid.
        if (use_stored_) {
            const Hier hier = regions_[rid].hier;  // keeps the tree alive
            if (hier.tree && hier.cid >= hier.tree->n_atoms) {
                const Tree& tree = *hier.tree;
                const auto& ch = tree.merges[hier.cid - tree.n_atoms];
                const i64 mid = hier.lo + tree.csize[ch[0]];
                Parts p{Span{tree.leaf_seq.data() + hier.lo, mid - hier.lo},
                        Span{tree.leaf_seq.data() + mid, hier.hi - mid},
                        Hier{hier.tree, ch[0], hier.lo, mid},
                        Hier{hier.tree, ch[1], mid, hier.hi}};
                if (span_min(p.second) < span_min(p.first)) {
                    std::swap(p.first, p.second);
                    std::swap(p.first_hier, p.second_hier);
                }
                const int orientation = choose_order(p.first, p.second);
                if (orientation != 0) {
                    commit(rid, p, orientation);
                    return true;
                }
            }
        }

        // 2) Fresh Ward bisection under the anchor-set rule.
        std::vector<i64> anchors;
        if (has_p && has_s) {
            std::set_union(left.begin(), left.end(), right.begin(), right.end(),
                           std::back_inserter(anchors));
            if (anchors.size() < 2) anchors.clear();
        }
        std::shared_ptr<Tree> tree;
        i64 first_id = -1, second_id = -1, len_first = 0;
        if (!ward_bisection(members, anchors, tree, first_id, second_id, len_first)) {
            ++stats_[S_FAILED];
            return false;
        }
        const i64 total = static_cast<i64>(tree->leaf_seq.size());
        Parts p{Span{tree->leaf_seq.data(), len_first},
                Span{tree->leaf_seq.data() + len_first, total - len_first},
                Hier{tree, first_id, 0, len_first},
                Hier{tree, second_id, len_first, total}};
        const int orientation = choose_order(p.first, p.second);
        if (orientation == 0) {
            ++stats_[S_FAILED];
            return false;
        }
        commit(rid, p, orientation);
        return true;
    }

    bool double_anchor_split(i64 rid, const std::vector<i64>& members, i64 pivot,
                             int& rc, std::string& message) {
        region_mask_[pivot] = 0;
        std::vector<std::vector<i64>> comps = components_without(members, pivot);
        region_mask_[pivot] = 1;
        if (comps.empty()) {
            message = "Double-anchor split found no parts.";
            rc = 2;
            return false;
        }
        std::stable_sort(comps.begin(), comps.end(),
                         [](const std::vector<i64>& a, const std::vector<i64>& b) {
                             return a.size() > b.size();
                         });
        for (auto& comp : comps) std::sort(comp.begin(), comp.end());

        const i64 anchor = create_region({pivot}, Hier{});
        std::vector<i64> parts;
        parts.reserve(comps.size());
        for (auto& comp : comps) parts.push_back(create_region(std::move(comp), Hier{}));
        std::vector<i64> sequence{anchor};
        for (i64 part : parts) {
            sequence.push_back(part);
            sequence.push_back(anchor);
        }
        splice(rid, sequence);
        for (i64 part : parts) push_region(part);
        ++stats_[S_DOUBLE_ANCHOR];
        return true;
    }
};

}  // namespace


static py::tuple run_linearization(
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> offsets_in,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> dst_in,
    py::array_t<double, py::array::c_style | py::array::forcecast> features_in,
    bool use_stored_hierarchy)
{
    const auto offsets = offsets_in.unchecked<1>();
    const auto dst = dst_in.unchecked<1>();
    const auto feats = features_in.unchecked<2>();
    const i64 n = feats.shape(0);
    const i64 d = feats.shape(1);
    if (offsets.shape(0) != n + 1)
        throw std::runtime_error("run_linearization: edge_offset must have length n + 1");
    for (py::ssize_t e = 0; e < dst.shape(0); ++e)
        if (dst(e) < 0 || dst(e) >= n)
            throw std::runtime_error("run_linearization: edge target out of range");
    if (n == 0)
        return py::make_tuple(0, std::string(), py::array_t<std::int64_t>(0),
                              py::array_t<std::int64_t>(S_COUNT));

    std::vector<i64> tour;
    std::vector<i64> stats;
    std::string message;
    int status;
    {
        py::gil_scoped_release release;
        Runner runner(offsets.data(0), dst.data(0), feats.data(0, 0), n, d,
                      use_stored_hierarchy);
        status = runner.run(tour, message);
        stats = runner.stats();
    }

    py::array_t<std::int64_t> tour_out(static_cast<py::ssize_t>(tour.size()));
    auto t = tour_out.mutable_unchecked<1>();
    for (std::size_t i = 0; i < tour.size(); ++i) t(static_cast<py::ssize_t>(i)) = tour[i];
    py::array_t<std::int64_t> stats_out(static_cast<py::ssize_t>(stats.size()));
    auto s = stats_out.mutable_unchecked<1>();
    for (std::size_t i = 0; i < stats.size(); ++i) s(static_cast<py::ssize_t>(i)) = stats[i];
    return py::make_tuple(status, message, tour_out, stats_out);
}

PYBIND11_MODULE(feature_aware_linearization_cpp, m) {
    m.doc() = "Compiled FeatureAwareLinearization (anchor-set rule, centroid part order).";
    m.def("run_linearization", &run_linearization,
          py::arg("edge_offset"), py::arg("edge_dst"), py::arg("features"),
          py::arg("use_stored_hierarchy"),
          "Run the full recursion; returns (status, message, tour, stats).");
}
