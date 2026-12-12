#pragma once

#include "graph.h"
#include <map>
#include <span>
#include <utility>

namespace sbb {

// Split the independent CSS components without changing a weight, logical
// label, time layer or detector order within either component.
class CssPartition {
    std::array<Graph, 2> graphs_{Graph{}, Graph{}};
    // Sign identifies component; complement gives the second component's ID.
    std::vector<int> addresses_;

public:
    explicit CssPartition(const Graph& src, bool dense_addresses = true) {
        std::vector<std::vector<int>> local(src.layers_.size());
        for (auto& g : graphs_) {
            g.distance = src.distance;
            g.rounds = src.rounds;
            g.scale = src.scale;
            g.offsets_.push_back(0);
        }
        for (size_t i = 0; i < src.layers_.size(); i++) {
            std::array<int, 2> count{};
            for (auto [x, y] : src.layers_[i].coordinates) {
                const int c = ((x + y) / 2) & 1;
                int ordinal = count[c]++;
                local[i].push_back(c ? ~ordinal : ordinal);
            }
        }
        std::map<std::pair<int, int>, int> types;
        for (int t = 0; t <= src.rounds; ++t) {
            int curr = src.layer_type(t);
            int next = t < src.rounds ? src.layer_type(t + 1) : -1;
            int size = int(local[curr].size());
            auto [it, fresh] = types.emplace(std::pair{curr, next}, int(types.size()));
            if (fresh) {
                for (auto& g : graphs_)
                    g.layers_.emplace_back();
                for (int u = 0; u < size; u++) {
                    int c = local[curr][u] < 0;
                    graphs_[c].layers_.back().coordinates.push_back(src.layers_[curr].coordinates[u]);
                }
                for (auto e : src.layers_[curr].edges) {
                    int source = local[curr][e.u], c = source < 0;
                    e.u = c ? ~source : source;
                    if (e.v >= 0) {
                        bool forward = e.v >= size;
                        int dest = forward ? local.at(next).at(e.v - size) : local[curr].at(e.v);
                        if ((dest < 0) != bool(c))
                            throw std::invalid_argument("CSS projection splits an ordinary edge");
                        e.v = c ? ~dest : dest;
                        if (forward) e.v += int(graphs_[c].layers_.back().coordinates.size());
                    }
                    graphs_[c].layers_.back().edges.push_back(e);
                }
            }
            if (dense_addresses)
                for (int a : local[curr]) {
                    int encoded = a < 0 ? ~(graphs_[1].offsets_.back() + ~a) : graphs_[0].offsets_.back() + a;
                    addresses_.push_back(encoded);
                }
            for (auto& g : graphs_) {
                g.types_.push_back(it->second);
                const auto count = int(g.layers_[it->second].coordinates.size());
                g.offsets_.push_back(g.offsets_.back() + count);
            }
        }
    }
    const Graph& component(int c) const { return graphs_.at(c); }
    void split(std::span<const uint32_t> events, std::array<std::vector<uint32_t>, 2>& parts) const {
        parts[0].clear();
        parts[1].clear();
        for (uint32_t id : events) {
            int a = addresses_.at(id);
            if (a < 0)
                parts[1].push_back(~a);
            else
                parts[0].push_back(a);
        }
    }
};

} // namespace sbb
