#pragma once
#include "graph.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

namespace sbb {
// Physical shortest paths between defects are the metric edges of MWPM. A
// pair costing more than two feasible boundary routes can never occur in an
// optimum. Distances here use the full known graph, independent of syndrome.
struct NoPhysicalMonomer : std::runtime_error {
    using std::runtime_error::runtime_error;
};
class TerminalContacts {
public:
    struct Neighbor {
        int delta;
        int64_t cost;
        uint8_t observable;
    };
    struct Row {
        std::vector<Neighbor> earlier;
        struct Word {
            int delta;
            uint32_t begin;
            uint64_t mask;
        };
        std::vector<Word> words;
        int last_possible = 0; // rounds after the source
        int64_t boundary = INT64_MAX;
        uint8_t boundary_observable = 0;
        struct Monomer {
            int64_t cost = INT64_MAX;
            uint8_t obs = 0;
        };
        std::vector<Monomer> virtual_boundary;
        Monomer monomer(int remaining, bool final) const {
            if (!final && remaining >= 0 && size_t(remaining) < virtual_boundary.size() &&
                virtual_boundary[remaining].cost < boundary)
                return virtual_boundary[remaining];
            return {boundary, boundary_observable};
        }
    };

private:
    struct Arc {
        int delta, weight;
        uint8_t obs;
    };
    struct Node {
        std::vector<Arc> arcs;
        int boundary = INT32_MAX;
        uint8_t obs = 0;
        int64_t upper = INT64_MAX;
    };
    struct Layer {
        std::vector<Node> nodes;
    };
    struct Horizon {
        int begin = 0, end = 0;
        std::vector<std::unique_ptr<Row>> rows;
    };
    const Graph& g_;
    std::vector<Layer> types_;
    std::vector<int> type_of_time_, horizon_of_time_;
    std::vector<Horizon> horizons_;
    int64_t max_bound_ = 0, min_step_ = INT64_MAX;
    int reach_ = 0;
    bool true_bound_ = true;
    std::vector<int> physical_at_;
    std::vector<std::vector<Row::Monomer>> physical_;
    int64_t bound(int t, int rank) const {
        return true_bound_ ? physical_[physical_at_[t]][rank].cost
                           : types_[type_of_time_[t]].nodes[rank].upper;
    }
    size_t built_ = 0, contacts_ = 0;
    struct Path {
        int64_t cost;
        uint32_t u;
        uint8_t obs;
        bool operator>(Path other) const {
            return std::tie(cost, u, obs) > std::tie(other.cost, other.u, other.obs);
        }
    };

public:
    explicit TerminalContacts(const Graph& g) : g_(g) {
        std::map<std::tuple<int, int, int>, int> index;
        type_of_time_.reserve(g.rounds + 1);
        for (int t = 0; t <= g.rounds; ++t) {
            auto key = std::tuple{t ? g.layer_type(t - 1) : -1, g.layer_type(t),
                                  t < g.rounds ? g.layer_type(t + 1) : -1};
            auto [it, fresh] = index.emplace(key, types_.size());
            type_of_time_.push_back(it->second);
            if (!fresh) continue;
            int lo = g.offset(t), hi = g.offset(t + 1);
            auto& nodes = types_.emplace_back().nodes;
            nodes.resize(hi - lo);
            for (int j = std::max(0, t - 1); j <= t; ++j)
                g.for_layer(j, [&](Edge e) {
                    if (e.u >= lo) {
                        auto& n = nodes[e.u - lo];
                        if (e.v < 0) {
                            if (e.w < n.boundary) {
                                n.boundary = e.w;
                                n.obs = e.obs;
                            }
                        } else
                            n.arcs.push_back({e.v - e.u, e.w, uint8_t(e.obs)});
                        if (e.v >= hi) min_step_ = std::min<int64_t>(min_step_, e.w);
                    }
                    if (e.v >= lo && e.v < hi)
                        nodes[e.v - lo].arcs.push_back({e.u - e.v, e.w, uint8_t(e.obs)});
                });
            std::priority_queue<Path, std::vector<Path>, std::greater<Path>> queue;
            for (size_t j = 0; j < nodes.size(); ++j)
                if (nodes[j].boundary != INT32_MAX) {
                    nodes[j].upper = nodes[j].boundary;
                    queue.push({nodes[j].upper, uint32_t(j), 0});
                }
            while (!queue.empty()) {
                auto [cost, u, unused] = queue.top();
                queue.pop();
                if (cost != nodes[u].upper) continue;
                for (auto a : nodes[u].arcs) {
                    int v = int(u) + a.delta;
                    if (v < 0 || size_t(v) >= nodes.size()) continue;
                    auto n = cost + a.weight;
                    if (n < nodes[v].upper) {
                        nodes[v].upper = n;
                        queue.push({n, uint32_t(v), 0});
                    }
                }
            }
            for (const auto& n : nodes) {
                if (n.upper == INT64_MAX || n.upper >= INT64_MAX / 4)
                    throw NoPhysicalMonomer("No bounded same-layer physical route");
                max_bound_ = std::max(max_bound_, n.upper);
            }
        }
        if (auto* v = std::getenv("TERMINAL_TRUE_BOUND")) true_bound_ = std::stoi(v) != 0;
        if (true_bound_) {
            // A within-layer physical route of cost <=M exists at every
            // site. No shortest route from the central layer can travel more
            // than floor(M/m) time steps. Solve all physical monomers for
            // that layer together, sharing translated window templates.
            int radius =
                min_step_ == INT64_MAX ? 0 : int(std::min<int64_t>(g.rounds, max_bound_ / min_step_));
            int64_t max_physical = 0;
            std::map<std::vector<int>, int> templates;
            for (int t = 0; t <= g.rounds; ++t) {
                int a = std::max(0, t - radius), b = std::min(g.rounds, t + radius) + 1;
                std::vector<int> key{t - a};
                key.insert(key.end(), type_of_time_.begin() + a, type_of_time_.begin() + b);
                auto [hit, fresh] = templates.emplace(key, physical_.size());
                physical_at_.push_back(hit->second);
                if (!fresh) continue;
                int lo = g.offset(a), hi = g.offset(b);
                std::vector<Row::Monomer> state(hi - lo);
                std::vector<int> layer(hi - lo);
                std::priority_queue<Path, std::vector<Path>, std::greater<Path>> queue;
                for (int j = a; j < b; ++j)
                    for (int u = g.offset(j); u < g.offset(j + 1); ++u) {
                        layer[u - lo] = j;
                        const auto& v = types_[type_of_time_[j]].nodes[u - g.offset(j)];
                        if (v.boundary == INT32_MAX) continue;
                        state[u - lo] = {v.boundary, v.obs};
                        queue.push({v.boundary, uint32_t(u), v.obs});
                    }
                while (!queue.empty()) {
                    auto [cost, u, obs] = queue.top();
                    queue.pop();
                    if (cost != state[u - lo].cost) continue;
                    int j = layer[u - lo];
                    const auto& v = types_[type_of_time_[j]].nodes[u - g.offset(j)];
                    for (auto e : v.arcs) {
                        int k = int(u) + e.delta;
                        int64_t d = cost + e.weight;
                        if (k < lo || k >= hi || d >= state[k - lo].cost || d > max_bound_) continue;
                        state[k - lo] = {d, uint8_t(obs ^ e.obs)};
                        queue.push({d, uint32_t(k), uint8_t(obs ^ e.obs)});
                    }
                }
                auto& center = physical_.emplace_back(state.begin() + g.offset(t) - lo,
                                                      state.begin() + g.offset(t + 1) - lo);
                for (size_t i = 0; i < center.size(); ++i) {
                    if (center[i].cost > types_[type_of_time_[t]].nodes[i].upper)
                        throw std::logic_error("Lost physical path");
                    max_physical = std::max(max_physical, center[i].cost);
                }
            }
            max_bound_ = max_physical;
        }
        reach_ = min_step_ == INT64_MAX ? 0 : int(std::min<int64_t>(g.rounds, 2 * max_bound_ / min_step_));
        std::map<std::vector<int>, int> schedules;
        for (int t = 0; t <= g.rounds; ++t) {
            int a = std::max(0, t - reach_), b = std::min(g.rounds, t + reach_) + 1;
            std::vector<int> key{t - a};
            key.insert(key.end(), type_of_time_.begin() + a, type_of_time_.begin() + b);
            auto [it, added] = schedules.emplace(key, horizons_.size());
            if (added) {
                auto& h = horizons_.emplace_back();
                h.begin = t - a;
                h.end = b - t;
                h.rows.resize(g.offset(t + 1) - g.offset(t));
            }
            horizon_of_time_.push_back(it->second);
        }
    }
    const Row& row(uint32_t source, int t) {
        auto& horizon = horizons_[horizon_of_time_.at(t)];
        int rank = source - g_.offset(t);
        auto& ptr = horizon.rows.at(rank);
        if (ptr) return *ptr;
        ptr = std::make_unique<Row>();
        auto& r = *ptr;
        ++built_;
        int a = t - horizon.begin, b = t + horizon.end;
        int lo = g_.offset(a), hi = g_.offset(b);
        std::vector<int> layer(hi - lo);
        for (int j = a; j < b; ++j)
            std::fill(layer.begin() + g_.offset(j) - lo, layer.begin() + g_.offset(j + 1) - lo, j);
        const auto& n = types_[type_of_time_[t]].nodes[rank];
        int64_t price = bound(t, rank), limit = price + max_bound_;
        if (true_bound_) {
            auto physical = physical_[physical_at_[t]][rank];
            r.boundary = physical.cost;
            r.boundary_observable = physical.obs;
        }
        r.virtual_boundary.resize(
            std::min<int64_t>(g_.rounds - t, min_step_ == INT64_MAX ? 0 : price / min_step_ + 1) + 1);
        std::vector<int64_t> distance(hi - lo, INT64_MAX);
        std::priority_queue<Path, std::vector<Path>, std::greater<Path>> queue;
        queue.push({0, source, 0});
        distance[source - lo] = 0;
        // Any path from this old terminal to a future open boundary costs
        // more than its feasible physical monomer after this many rounds.
        r.last_possible = min_step_ == INT64_MAX ? 0 : int(price / min_step_) + 1;
        while (!queue.empty()) {
            auto [cost, u, obs] = queue.top();
            queue.pop();
            if (cost != distance[u - lo]) continue;
            int j = layer[u - lo];
            const auto& v = types_[type_of_time_[j]].nodes[u - g_.offset(j)];
            if (v.boundary != INT32_MAX && cost + v.boundary < r.boundary) {
                r.boundary = cost + v.boundary;
                r.boundary_observable = obs ^ v.obs;
            }
            if (cost <= price + bound(j, u - g_.offset(j))) {
                if (u < source)
                    r.earlier.push_back({int(u) - int(source), cost, obs});
                else
                    r.last_possible = std::max(r.last_possible, j - t);
            }
            for (auto e : v.arcs) {
                int k = int(u) + e.delta;
                int remaining = j + 1 - t;
                if (k >= g_.offset(j + 1) && remaining > 0 && size_t(remaining) < r.virtual_boundary.size()) {
                    auto& stub = r.virtual_boundary[remaining];
                    int64_t cut = cost + ((e.weight / 2) & ~1);
                    if (cut < stub.cost) stub = {cut, obs};
                }
                int64_t next = cost + e.weight;
                if (k < lo || k >= hi || next > limit || next >= distance[k - lo]) continue;
                distance[k - lo] = next;
                queue.push({next, uint32_t(k), uint8_t(obs ^ e.obs)});
            }
        }
        if (r.boundary > n.upper) throw std::logic_error("Full metric omitted a physical boundary route");
        std::sort(r.earlier.begin(), r.earlier.end(), [](auto a, auto b) { return a.delta < b.delta; });
        for (size_t i = 0; i < r.earlier.size(); ++i) {
            int delta = r.earlier[i].delta;
            int base = delta - int(uint32_t(delta) & 63);
            if (r.words.empty() || r.words.back().delta != base) r.words.push_back({base, uint32_t(i), 0});
            r.words.back().mask |= uint64_t{1} << (uint32_t(delta) & 63);
        }
        contacts_ += r.earlier.size();
        return r;
    }
    int reach() const { return reach_; }
    size_t rows_built() const { return built_; }
    size_t neighbors_cached() const { return contacts_; }
};
} // namespace sbb
