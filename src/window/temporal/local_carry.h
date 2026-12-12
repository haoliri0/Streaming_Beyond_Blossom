#pragma once
#include "graph.h"
#include <span>

namespace sbb {
// This matching is used only to propose the incoming parity of a window.
// The committed decoder checks the full parity vector before using its output.
class LocalCarryMatching {
    struct Neighbor {
        int node, cost;
    };
    std::vector<int> offsets_, boundary_, choice_;
    std::vector<Neighbor> neighbors_;
    std::vector<uint8_t> marked_;

public:
    LocalCarryMatching(const Graph& graph, int first, int last) {
        const int base = graph.offset(first), end = graph.offset(last), n = end - base;
        offsets_.resize(size_t(n) + 1);
        boundary_.assign(n, INT32_MAX);
        choice_.resize(n);
        marked_.resize(n);
        if (first)
            graph.for_layer(first - 1, [&](Edge e) {
                if (e.v >= base && e.v < end) boundary_[e.v - base] = std::min(boundary_[e.v - base], e.w);
            });
        for (int t = first; t < last; ++t)
            graph.for_layer(t, [&](Edge e) {
                const int u = e.u - base;
                if (e.v < 0 || e.v >= end)
                    boundary_[u] = std::min(boundary_[u], e.w);
                else {
                    ++offsets_[u + 1];
                    ++offsets_[e.v - base + 1];
                }
            });
        for (int i = 0; i < n; ++i)
            offsets_[i + 1] += offsets_[i];
        neighbors_.resize(offsets_.back());
        auto next = offsets_;
        for (int t = first; t < last; ++t)
            graph.for_layer(t, [&](Edge e) {
                if (e.v < 0 || e.v >= end) return;
                const int u = e.u - base, v = e.v - base;
                neighbors_[next[u]++] = {v, e.w};
                neighbors_[next[v]++] = {u, e.w};
            });
    }

    void guess(std::span<const uint64_t> input, int cut, int base, std::vector<uint32_t>& parity,
               std::vector<uint64_t>& residual) {
        residual.clear();
        for (auto u : input)
            marked_[u] = 1;
        for (auto id : input) {
            const int u = int(id);
            int best = boundary_[u], other = best == INT32_MAX ? -2 : -1;
            for (int i = offsets_[u]; i < offsets_[u + 1]; ++i) {
                auto [v, cost] = neighbors_[i];
                if (marked_[v] && (cost < best || (cost == best && other >= 0 && v < other))) {
                    best = cost;
                    other = v;
                }
            }
            choice_[u] = other;
        }
        for (auto id : input) {
            const int u = int(id), v = choice_[u];
            if (v == -1) continue;
            if (v < 0 || choice_[v] != u)
                residual.push_back(id);
            else if (u < cut && v >= cut)
                parity.push_back(uint32_t(base + v));
        }
        for (auto u : input)
            marked_[u] = 0;
    }
};
} // namespace sbb
