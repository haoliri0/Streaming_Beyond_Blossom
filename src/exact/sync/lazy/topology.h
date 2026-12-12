#pragma once
#include "graph.h"
#include "beyond_blossom/unstructured/flooder/detector_node.h"
#include <map>
#include <span>

namespace sbb::lazy {
// Incoming arcs depend only on the previous layer type. Outgoing arcs use the
// current type. Store relative neighbors once per pair of layer types and
// share all three physical/left-cut/right-cut variants across time.
class Topology {
    using Weight = beyond_blossom::weight_int;
    using Mask = beyond_blossom::obs_int;

public:
    enum Side { whole = 0, prefix = 1, suffix = 2 };
    static constexpr int32_t boundary = INT32_MIN;
    struct Arc {
        int32_t delta;
        Weight weight;
        Mask mask;
    };

private:
    struct Row {
        std::vector<Arc> edges[3];
    };
    std::vector<Row> rows_;
    std::vector<uint32_t> canonical_;
    static void make_cut(Row& row, Side side, int u, int split) {
        auto& cut = row.edges[side];
        const auto& all = row.edges[whole];
        const bool prefix_side = side == prefix;
        const auto crosses = [&](const Arc& a) {
            return a.delta != boundary && ((u + a.delta < split) != prefix_side);
        };
        if (std::none_of(all.begin(), all.end(), crosses)) return;
        Weight best = std::numeric_limits<Weight>::max();
        Mask mask = 0;
        for (const auto& a : all) {
            if (a.delta == boundary) {
                best = a.weight;
                mask = a.mask;
            } else if (crosses(a)) {
                Weight first = (a.weight / 2) & ~Weight{1};
                Weight w = prefix_side ? first : a.weight - first;
                if (w < best) {
                    best = w;
                    mask = Mask{1} << (prefix_side ? 63 : 62);
                }
            }
        }
        cut.push_back({boundary, best, mask});
        for (const auto& a : all)
            if (a.delta != boundary && !crosses(a)) cut.push_back(a);
    }

public:
    void configure(const Graph& graph) {
        std::map<std::pair<int, int>, uint32_t> known;
        canonical_.resize(graph.offset(graph.rounds + 1));
        for (int t = 0; t <= graph.rounds; ++t) {
            int lo = graph.offset(t), hi = graph.offset(t + 1);
            auto key = std::pair{t ? graph.layer_type(t - 1) : -1, graph.layer_type(t)};
            auto [it, fresh] = known.try_emplace(key, static_cast<uint32_t>(rows_.size()));
            uint32_t base = it->second;
            if (fresh) {
                rows_.resize(size_t(base) + hi - lo);
                const auto add = [&](int u, int v, const Edge& e) {
                    if (e.w <= 0 || (e.w & 1) || e.obs < 0 || e.obs > 1)
                        throw std::invalid_argument("Invalid physical edge in periodic topology");
                    auto& arcs = rows_[base + u - lo].edges[whole];
                    if (v < 0 && !arcs.empty() && arcs[0].delta == boundary)
                        throw std::invalid_argument("Parallel physical boundary edges");
                    arcs.push_back(
                        {v < 0 ? boundary : v - u, static_cast<Weight>(e.w), static_cast<Mask>(e.obs)});
                    if (v < 0) std::swap(arcs.front(), arcs.back());
                };
                if (t)
                    graph.for_layer(t - 1, [&](Edge e) {
                        if (e.v >= lo) add(e.v, e.u, e);
                    });
                graph.for_layer(t, [&](Edge e) {
                    add(e.u, e.v, e);
                    if (e.v >= lo && e.v < hi) add(e.v, e.u, e);
                });
                for (int u = lo; u < hi; ++u) {
                    auto& row = rows_[base + u - lo];
                    make_cut(row, prefix, u, hi);
                    make_cut(row, suffix, u, lo);
                }
            }
            for (int u = lo; u < hi; ++u)
                canonical_[u] = base + u - lo;
        }
    }
    bool changed(uint32_t id, Side side) const { return !rows_[canonical_[id]].edges[side].empty(); }
    std::span<const Arc> at(uint32_t id, Side side) const {
        const auto& row = rows_[canonical_[id]];
        const auto& cut = row.edges[side];
        return side == whole || !cut.empty() ? cut : row.edges[whole];
    }
};
} // namespace sbb::lazy
