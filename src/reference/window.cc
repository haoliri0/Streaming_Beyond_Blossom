#include "window.h"

#include "beyond_blossom/driver/backend_user_graph.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace sbb {
namespace {
uint64_t edge_key(int u, int v) {
    if (v != -1 && u > v) std::swap(u, v);
    return (uint64_t(uint32_t(u)) << 32) | uint32_t(v);
}

struct LocalEdge {
    int w, obs;
    bool artificial;
};

class WindowPlan {
public:
    std::unordered_map<uint64_t, LocalEdge> labels;
    std::unique_ptr<beyond_blossom::structured::ComponentDecoder> decoder;

    // The far-time cut turns outgoing edges into temporary boundary edges at
    // their original cost. The past side is closed: cross-past edges have
    // already been assigned to an earlier commit.
    WindowPlan(const Graph& g, int start, int end) {
        const int base = g.offset(start);
        const int n = g.offset(end) - base;
        beyond_blossom::BackendUserGraph local(n, 1);
        beyond_blossom::StaticGridSpec spec{size_t(g.distance), size_t(end - start - 1), true, {}, {}};
        for (int t = start; t < end; ++t) {
            for (int u = g.offset(t); u < g.offset(t + 1); ++u) {
                auto xy = g.xy(u);
                spec.coordinates.push_back({xy[0], xy[1], t - start});
            }
            g.for_layer(t, [&](Edge e) {
                if (e.v >= 0 && e.u > e.v) std::swap(e.u, e.v);
                int u = e.u - base;
                if (u < 0 || u >= n) throw std::logic_error("Layer does not own the earlier endpoint");
                bool cut = e.v >= base + n;
                int v = cut || e.v < 0 ? -1 : e.v - base;
                if (v < -1 || (e.w & 1) || e.w <= 0)
                    throw std::invalid_argument("Expected positive even edge costs and ordered layers");
                LocalEdge label{e.w, cut ? 0 : e.obs, cut};
                auto [it, fresh] = labels.emplace(edge_key(u, v), label);
                if (!fresh) {
                    if (v >= 0) throw std::logic_error("Duplicate ordinary window edge");
                    // A physical and several temporary boundaries may coincide.
                    // Preserve the cheapest edge, preferring physical on ties.
                    auto& old = it->second;
                    if (e.w < old.w || (e.w == old.w && !cut)) old = label;
                }
                if (v >= 0) {
                    local.add_or_merge_edge(u, v, e.obs ? std::vector<size_t>{0} : std::vector<size_t>{},
                                            e.w / 2, -1);
                }
            });
        }
        for (int u = 0; u < n; ++u) {
            auto it = labels.find(edge_key(u, -1));
            if (it == labels.end()) continue;
            const auto& e = it->second;
            local.add_or_merge_boundary_edge(u, e.obs ? std::vector<size_t>{0} : std::vector<size_t>{},
                                             e.w / 2, -1);
        }
        decoder = std::make_unique<beyond_blossom::structured::ComponentDecoder>(
            local, spec, beyond_blossom::NUM_DISTINCT_WEIGHTS, true, true);
        decoder->initialize_serial_seed_storage();
        parent_.resize(n, -1);
        touches_.resize(n);
    }

    // Union selected ordinary edges only. Physical and artificial boundaries
    // must never join separate correction paths just because both use v=-1.
    void inspect_edge(int u, int v, int limit, bool artificial) {
        int a = activate(u, limit);
        if (v < 0) {
            if (artificial) touches_[a] |= 2;
        } else {
            int b = activate(v, limit);
            if (a != b) {
                parent_[b] = a;
                touches_[a] |= touches_[b];
            }
        }
    }

    bool finish_inspection() {
        bool found = false;
        for (int u : touched_) {
            found |= touches_[u] == 3;
            parent_[u] = -1;
        }
        touched_.clear();
        return found;
    }

private:
    std::vector<int> parent_, touched_;
    std::vector<uint8_t> touches_;

    int activate(int u, int limit) {
        if (parent_[u] == -1) {
            parent_[u] = u;
            touches_[u] = u < limit;
            touched_.push_back(u);
        }
        while (parent_[u] != u) {
            parent_[u] = parent_[parent_[u]];
            u = parent_[u];
        }
        return u;
    }
};

// Reduce a sparse list of parity toggles to a unique syndrome.
template <class T> void parity_reduce(std::vector<T>& events) {
    std::sort(events.begin(), events.end());
    size_t out = 0;
    for (size_t i = 0; i < events.size();) {
        size_t j = i + 1;
        while (j < events.size() && events[j] == events[i])
            ++j;
        if ((j - i) & 1) events[out++] = events[i];
        i = j;
    }
    events.resize(out);
}
} // namespace

struct WindowDecoder::Impl {
    const Graph& graph;
    std::map<std::vector<int>, std::unique_ptr<WindowPlan>> plans;
    int received = 0;
    int holding_from = 0;
    bool done = false, flagged = false;
    int pred = 0;
    int64_t cost = 0;
    std::vector<uint32_t> held;
    std::vector<uint64_t> syndrome;
    std::vector<int64_t> edges;

    std::vector<int> plan_key(int start, int end) const {
        std::vector<int> key{end == graph.rounds + 1};
        for (int t = start; t < end; ++t)
            key.push_back(graph.layer_type(t));
        return key;
    }

    explicit Impl(const Graph& g) : graph(g) {
        // Construction is shot-independent. Repeated bulk windows share one
        // topology and MWPM workspace, irrespective of stream duration.
        for (int start = 0; start < graph.rounds; start += g.distance) {
            const bool final = start + 2 * g.distance >= graph.rounds;
            int end = final ? graph.rounds + 1 : start + 2 * g.distance;
            auto key = plan_key(start, end);
            if (!plans.contains(key))
                plans.emplace(std::move(key), std::make_unique<WindowPlan>(g, start, end));
            if (final) break;
        }
    }

    void push(std::span<const uint32_t> data, bool final, std::vector<Edge>* trace) {
        if (done) throw std::logic_error("Call reset() before starting the next shot");
        const int next = std::min(received + graph.distance, graph.rounds);
        if (final != (next == graph.rounds)) throw std::invalid_argument("Unexpected final block");
        const int end = next + int(final);
        for (auto u : data)
            if (u < uint32_t(graph.offset(received)) || u >= uint32_t(graph.offset(end)))
                throw std::invalid_argument("Event does not belong to current input block");
        if (holding_from == received && !final) {
            held.assign(data.begin(), data.end());
            received = next;
            return;
        }

        const int base = graph.offset(holding_from);
        const int commit_end = final ? end : received;
        const int limit = graph.offset(commit_end) - base;
        auto& plan = *plans.at(plan_key(holding_from, end));
        syndrome.clear();
        for (auto u : held)
            syndrome.push_back(u - base);
        for (auto u : data)
            syndrome.push_back(u - base);
        parity_reduce(syndrome);
        edges.clear();
        if (!syndrome.empty()) plan.decoder->decode_to_edges(syndrome, edges);
        // Keep current raw data and XOR precisely the syndrome caused in it by
        // corrections we commit. Tentative edges wholly inside it are unused.
        held.clear();
        if (!final) held.assign(data.begin(), data.end());
        for (size_t i = 0; i < edges.size(); i += 2) {
            int u = static_cast<int>(edges[i]), v = static_cast<int>(edges[i + 1]);
            if (v >= 0 && u > v) std::swap(u, v);
            const auto& label = plan.labels.at(edge_key(u, v));
            if (!final && !flagged) plan.inspect_edge(u, v, limit, label.artificial);
            if (u >= limit) continue;
            if (label.artificial) throw std::logic_error("Attempted to commit a temporary boundary");
            if (v >= limit) held.push_back(v + base);
            cost += label.w;
            pred ^= label.obs;
            if (trace) trace->push_back({u + base, v < 0 ? -1 : v + base, label.w, label.obs});
        }
        if (!final && !flagged) flagged = plan.finish_inspection();
        holding_from = commit_end;
        received = next;
        done = final;
    }
};

WindowDecoder::WindowDecoder(const Graph& graph) : impl_(std::make_unique<Impl>(graph)) {
}
WindowDecoder::~WindowDecoder() = default;

void WindowDecoder::reset() {
    impl_->received = impl_->holding_from = impl_->pred = 0;
    impl_->done = impl_->flagged = false;
    impl_->cost = 0;
    impl_->held.clear();
}
void WindowDecoder::push(std::span<const uint32_t> events, bool final, std::vector<Edge>* trace) {
    impl_->push(events, final, trace);
}
int64_t WindowDecoder::weight() const {
    return impl_->cost;
}
int WindowDecoder::prediction() const {
    return impl_->pred;
}
bool WindowDecoder::flagged() const {
    return impl_->flagged;
}
} // namespace sbb
