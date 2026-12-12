#pragma once
#include "graph.h"
#include "beyond_blossom/unstructured/flooder/detector_node.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace sbb::paged_repair {
namespace bb = beyond_blossom;
using Node = bb::DetectorNode;
using Time = bb::cumulative_time_int;
using Radius = bb::VaryingCT;
struct Arc {
    int32_t delta;
    bb::weight_int weight;
    bb::obs_int mask;
};
constexpr int32_t boundary = INT32_MIN;

// Graph templates own forward edges; an incoming row can only depend on the
// preceding layer and the current layer. Each distinct pair is compiled once.
// The longest run of a repeated physical layer uses a reciprocal multiply.
class Topology {
    struct Row {
        std::vector<Arc> all, cut;
    };
    const Graph& graph_;
    std::vector<Row> rows_;
    std::vector<uint32_t> bases_;
    uint32_t bulk_lo_ = 0, bulk_hi_ = 0, bulk_base_ = 0, period_ = 1;
    uint64_t reciprocal_ = 0;

public:
    explicit Topology(const Graph& g) : graph_(g) {
        std::map<std::pair<int, int>, uint32_t> known;
        uint32_t previous = UINT32_MAX, streak = 0, best = 0;
        for (int t = 0; t <= g.rounds; ++t) {
            uint32_t lo = g.offset(t), hi = g.offset(t + 1);
            auto key = std::pair{t ? g.layer_type(t - 1) : -1, g.layer_type(t)};
            auto [it, inserted] = known.try_emplace(key, rows_.size());
            uint32_t base = it->second;
            bases_.push_back(base);
            if (hi > lo && (streak = base == previous ? streak + 1 : 1) > best) {
                best = streak;
                period_ = hi - lo;
                bulk_lo_ = g.offset(t + 1 - streak);
                bulk_hi_ = hi;
                bulk_base_ = base;
            }
            previous = base;
            if (hi == lo) {
                streak = 0;
                previous = UINT32_MAX;
            }
            if (!inserted) continue;
            rows_.resize(size_t(base) + hi - lo);
            auto add = [&](int u, int v, Edge e) {
                if (e.w <= 0 || e.w % 2 || e.obs < 0 || e.obs > 1)
                    throw std::invalid_argument("Unsupported repair graph edge");
                auto& row = rows_[base + u - lo].all;
                if (v < 0 && !row.empty() && row[0].delta == boundary)
                    throw std::invalid_argument("Parallel physical boundary edges");
                row.push_back({v < 0 ? boundary : v - u, bb::weight_int(e.w), bb::obs_int(e.obs)});
                if (v < 0) std::swap(row.front(), row.back());
            };
            if (t)
                g.for_layer(t - 1, [&](Edge e) {
                    if (e.v >= int(lo)) add(e.v, e.u, e);
                });
            g.for_layer(t, [&](Edge e) {
                add(e.u, e.v, e);
                if (e.v >= int(lo) && e.v < int(hi)) add(e.v, e.u, e);
            });
            for (uint32_t u = lo; u < hi; ++u) {
                auto& row = rows_[base + u - lo];
                bb::weight_int w = std::numeric_limits<bb::weight_int>::max();
                bb::obs_int obs = 0;
                bool changed = false;
                for (auto a : row.all) {
                    if (a.delta == boundary) {
                        w = a.weight;
                        obs = a.mask;
                    } else if (int64_t(u) + a.delta >= hi) {
                        changed = true;
                        auto half = (a.weight / 2) & ~bb::weight_int{1};
                        if (half < w) {
                            w = half;
                            obs = bb::obs_int{1} << 63;
                        }
                    }
                }
                if (changed) {
                    row.cut.push_back({boundary, w, obs});
                    for (auto a : row.all)
                        if (a.delta != boundary && int64_t(u) + a.delta < hi) row.cut.push_back(a);
                }
            }
        }
        reciprocal_ = UINT64_MAX / period_ + 1;
    }
    std::span<const Arc> row(uint32_t id, bool cut) const {
        uint32_t index;
        if (id >= bulk_lo_ && id < bulk_hi_) {
            uint32_t x = id - bulk_lo_;
            uint32_t q = period_ == 1 ? x : uint32_t((static_cast<__uint128_t>(x) * reciprocal_) >> 64);
            index = bulk_base_ + x - q * period_;
        } else {
            int t = graph_.time_of(id);
            index = bases_[t] + id - graph_.offset(t);
        }
        const auto& r = rows_[index];
        return cut && !r.cut.empty() ? r.cut : r.all;
    }
};

// A pointer cached in a reused page is live only if its epoch and physical
// detector ID both match. Native BB holds stable node pointers while a solve
// is active; deque growth preserves them without reserving the complete graph.
class SparseNodes {
    struct State : Node {
        uint64_t stamp = 0;
        std::span<const Arc> row;
    };
    static constexpr unsigned page_bits = 8;
    using Page = std::array<State*, 1u << page_bits>;
    const Topology& topology_;
    std::vector<Page*> index_;
    std::vector<std::unique_ptr<Page>> pages_;
    std::vector<uint32_t> used_;
    std::deque<State> states_;
    size_t live_ = 0;
    uint32_t cut_lo_ = 0, cut_hi_ = 0;
    uint64_t epoch_ = 0;

public:
    SparseNodes(const Topology& topology, size_t n)
        : topology_(topology), index_((n + (1u << page_bits) - 1) >> page_bits) {}
    void begin(uint32_t cut_lo, uint32_t cut_hi) {
        for (auto p : used_)
            index_[p] = nullptr;
        used_.clear();
        live_ = 0;
        cut_lo_ = cut_lo;
        cut_hi_ = cut_hi;
        epoch_ += uint64_t{1} << 32;
        if (!epoch_) {
            for (auto& p : pages_)
                p->fill(nullptr);
            epoch_ = uint64_t{1} << 32;
        }
    }
    static uint32_t id(const Node* n) { return uint32_t(static_cast<const State*>(n)->stamp); }
    static std::span<const Arc> row(const Node& n) { return static_cast<const State&>(n).row; }
    Node* find(uint32_t id) const {
        auto* p = index_[id >> page_bits];
        if (!p) return nullptr;
        auto* v = (*p)[id & ((1u << page_bits) - 1)];
        return v && v->stamp == (epoch_ | id) ? v : nullptr;
    }
    Node* get(uint32_t id) {
        auto key = id >> page_bits;
        auto*& p = index_[key];
        if (!p) {
            if (used_.size() == pages_.size()) pages_.push_back(std::make_unique<Page>());
            p = pages_[used_.size()].get();
            used_.push_back(key);
        }
        auto*& result = (*p)[id & ((1u << page_bits) - 1)];
        if (result && result->stamp == (epoch_ | id)) return result;
        if (live_ == states_.size()) states_.emplace_back();
        State& s = states_[live_++];
        s.reset();
        s.row = topology_.row(id, id >= cut_lo_ && id < cut_hi_);
        s.stamp = epoch_ | id;
        result = &s;
        return result;
    }
};

struct Bands {
    const Topology* topology;
    SparseNodes* pool;
};
inline thread_local const Bands* current = nullptr;
struct Binding {
    const Bands* before;
    explicit Binding(const Bands* p) : before(std::exchange(current, p)) {}
    ~Binding() { current = before; }
};
inline auto growing_radius(const Node* n) {
    return n->local_radius();
}
inline auto neighbor_state(const Node& n, const Node& v) {
    return std::pair{n.has_same_owner_as(v), v.local_radius()};
}
inline void arrive(const Node*) {
}
inline void promote(const Node*) {
}
inline void probe(const Node*) {
}
inline Node* neighbor(Node& n, size_t i) {
    if (!current) return n.neighbors[i];
    auto a = SparseNodes::row(n)[i];
    return a.delta == boundary ? nullptr : current->pool->get(SparseNodes::id(&n) + a.delta);
}
inline auto mask(const Node& n, size_t i) {
    return current ? SparseNodes::row(n)[i].mask : n.neighbor_observables[i];
}
inline size_t reverse_slot(Node& n, Node* other) {
    if (!current) return n.index_of_neighbor(other);
    auto row = SparseNodes::row(n);
    int64_t delta = int64_t(SparseNodes::id(other)) - SparseNodes::id(&n);
    for (size_t i = 0; i < row.size(); ++i)
        if (row[i].delta == delta) return i;
    throw std::logic_error("Missing implicit reverse arc");
}
inline std::pair<size_t, Time> implicit_scan(const Node& n, Radius radius) {
    const auto edges = SparseNodes::row(n);
    uint32_t u = SparseNodes::id(&n);
    size_t slot = SIZE_MAX;
    Time best = std::numeric_limits<Time>::max();
    size_t first = !edges.empty() && edges[0].delta == boundary;
    if (radius.is_growing()) {
        if (first) {
            slot = 0;
            best = edges[0].weight - radius.y_intercept();
        }
        for (size_t j = first; j < edges.size(); ++j) {
            auto e = edges[j];
            auto* v = current->pool->find(u + e.delta);
            Radius other{0};
            if (v && v->region_that_arrived_top) {
                if (n.has_same_owner_as(*v)) continue;
                other = v->local_radius();
                if (other.is_shrinking()) continue;
            }
            Time t = e.weight - radius.y_intercept() - other.y_intercept();
            if (other.is_growing()) t >>= 1;
            if (t < best) {
                best = t;
                slot = j;
            }
        }
    } else {
        for (size_t j = first; j < edges.size(); ++j) {
            auto e = edges[j];
            auto* v = current->pool->find(u + e.delta);
            if (!v) continue;
            auto other = v->local_radius();
            if (other.is_growing()) {
                Time t = e.weight - radius.y_intercept() - other.y_intercept();
                if (t < best) {
                    best = t;
                    slot = j;
                }
            }
        }
    }
    return {slot, best};
}
} // namespace sbb::paged_repair
