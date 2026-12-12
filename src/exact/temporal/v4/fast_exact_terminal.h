#pragma once
#include "fast_exact_contacts.h"
#include "beyond_blossom/driver/mwpm_decoding.h"
#include <bit>
#include <numeric>
#include <span>
#include <unordered_map>

namespace sbb {
class TerminalExactDecoder {
public:
    struct Score {
        int64_t weight = 0;
        uint8_t observable = 0;
    };
    struct Stats {
        size_t peak_events = 0, peak_edges = 0, retired_events = 0, retired_components = 0;
        size_t solved = 0, subset_solves = 0, blossom_solves = 0, stable = 0;
    };

private:
    using Row = TerminalContacts::Row;
    struct Vertex {
        uint32_t id;
        int time;
        const Row* metric;
    };
    struct EdgeMetric {
        uint32_t a, b;
        int64_t cost;
        uint8_t obs;
    };
    struct Component {
        std::vector<Vertex> vertices;
        std::vector<EdgeMetric> edges;
        int expiry = -1, latest = -1;
        bool dirty = true, sensitive = false;
        Score score{};
    };
    struct Owner {
        Component* component;
        uint32_t index;
    };
    const Graph& graph_;
    TerminalContacts metric_;
    std::unordered_map<Component*, std::unique_ptr<Component>> active_;
    std::unordered_map<uint32_t, Owner> owner_;
    std::vector<Row::Monomer> boundary_;
    std::vector<int64_t> dp_, weights_;
    std::vector<uint8_t> obs_, edge_obs_;
    std::vector<uint32_t> sorted_;
    struct LiveWord {
        uint32_t page = UINT32_MAX;
        uint64_t bits = 0;
    };
    std::vector<LiveWord> live_words_;
    bool masked_ = true;
    uint64_t word(int64_t key) const {
        if (key < 0) return 0;
        const auto& p = live_words_[size_t(key) & (live_words_.size() - 1)];
        return p.page == uint32_t(key) ? p.bits : 0;
    }
    uint64_t range(int64_t base) const {
        int64_t shift = uint64_t(base) & 63;
        int64_t key = (base - shift) / 64;
        auto a = word(key);
        return shift ? (a >> shift) | (word(key + 1) << (64 - shift)) : a;
    }
    void mark(uint32_t id) {
        uint32_t key = id >> 6;
        auto& p = live_words_[key & (live_words_.size() - 1)];
        if (p.page != key) {
            p.page = key;
            p.bits = 0;
        }
        p.bits |= uint64_t{1} << (id & 63);
    }
    void unmark(uint32_t id) {
        uint32_t key = id >> 6;
        auto& p = live_words_[key & (live_words_.size() - 1)];
        if (p.page == key) p.bits &= ~(uint64_t{1} << (id & 63));
    }
    int next_ = 0, subset_limit_ = 12;
    bool done_ = false;
    Score permanent_{}, published_{};
    Stats stats_{};
    static Score sum(Score a, Score b) { return {a.weight + b.weight, uint8_t(a.observable ^ b.observable)}; }
    Component* unite(Component* a, Component* b) {
        if (a == b) return a;
        if (a->vertices.size() < b->vertices.size()) std::swap(a, b);
        uint32_t base = a->vertices.size();
        for (auto& v : b->vertices) {
            owner_.at(v.id) = {a, uint32_t(a->vertices.size())};
            a->vertices.push_back(v);
        }
        for (auto e : b->edges) {
            e.a += base;
            e.b += base;
            a->edges.push_back(e);
        }
        a->expiry = std::max(a->expiry, b->expiry);
        a->latest = std::max(a->latest, b->latest);
        a->dirty = true;
        active_.erase(b);
        return a;
    }
    void add(uint32_t id, int t, bool keep_edges = true) {
        const auto& row = metric_.row(id, t);
        auto fresh = std::make_unique<Component>();
        auto* c = fresh.get();
        c->vertices.push_back({id, t, &row});
        c->expiry = t + row.last_possible;
        c->latest = t;
        active_.emplace(c, std::move(fresh));
        if (!owner_.emplace(id, Owner{c, 0}).second) throw std::invalid_argument("Duplicate terminal");
        auto join = [&](const TerminalContacts::Neighbor& e) {
            auto at = owner_.find(int(id) + e.delta);
            if (at == owner_.end()) return;
            c = unite(c, at->second.component);
            if (keep_edges) c->edges.push_back({owner_.at(id).index, at->second.index, e.cost, e.observable});
        };
        if (masked_) {
            for (auto group : row.words) {
                auto present = range(int64_t(id) + group.delta) & group.mask;
                for (; present; present &= present - 1) {
                    auto bit = present & -present;
                    join(row.earlier[group.begin + std::popcount(group.mask & (bit - 1))]);
                }
            }
            mark(id);
        } else
            for (auto e : row.earlier)
                join(e);
    }
    Score subsets(const Component& c) {
        int n = c.vertices.size();
        uint32_t end = uint32_t{1} << n;
        weights_.assign(n * n, INT64_MAX);
        edge_obs_.resize(n * n);
        for (auto e : c.edges) {
            int j = e.a * n + e.b, k = e.b * n + e.a;
            weights_[j] = weights_[k] = e.cost;
            edge_obs_[j] = edge_obs_[k] = e.obs;
        }
        dp_.resize(end);
        obs_.resize(end);
        dp_[0] = 0;
        obs_[0] = 0;
        for (uint32_t mask = 1; mask < end; ++mask) {
            int i = std::countr_zero(mask);
            uint32_t rest = mask & (mask - 1);
            int64_t best = boundary_[i].cost + dp_[rest];
            uint8_t obs = boundary_[i].obs ^ obs_[rest];
            for (auto bits = rest; bits; bits &= bits - 1) {
                int j = std::countr_zero(bits), k = i * n + j;
                uint32_t rem = rest ^ (uint32_t{1} << j);
                if (weights_[k] == INT64_MAX || dp_[rem] + weights_[k] >= best) continue;
                best = dp_[rem] + weights_[k];
                obs = obs_[rem] ^ edge_obs_[k];
            }
            dp_[mask] = best;
            obs_[mask] = obs;
        }
        return {dp_[end - 1], obs_[end - 1]};
    }
    Score blossom(const Component& c) {
        namespace bb = beyond_blossom;
        // A two-valent interior vertex subdivides a large integer metric
        // length exactly. Only original terminals receive a detection event.
        constexpr int64_t unit = int64_t{1} << 28;
        size_t n = c.vertices.size(), extra = 0;
        auto additional = [&](int64_t w) { return size_t(w ? (w - 1) / unit : 0); };
        for (auto b : boundary_)
            extra += additional(b.cost);
        for (auto e : c.edges)
            if (e.cost <= boundary_[e.a].cost + boundary_[e.b].cost) extra += additional(e.cost);
        bb::MatchingGraph m(n + extra, 1);
        std::array<std::vector<size_t>, 2> mask{{{}, {0}}};
        size_t next = n;
        auto insert = [&](size_t u, size_t v, int64_t w, uint8_t o) {
            while (w > unit) {
                m.add_edge(u, next, unit, mask[o]);
                o = 0;
                u = next++;
                w -= unit;
            }
            if (v == SIZE_MAX)
                m.add_boundary_edge(u, w, mask[o]);
            else
                m.add_edge(u, v, w, mask[o]);
        };
        for (size_t i = 0; i < n; ++i)
            insert(i, SIZE_MAX, boundary_[i].cost, boundary_[i].obs);
        for (auto e : c.edges)
            if (e.cost <= boundary_[e.a].cost + boundary_[e.b].cost) insert(e.a, e.b, e.cost, e.obs);
        bb::Mwpm matcher(bb::GraphFlooder(std::move(m)));
        std::vector<uint64_t> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        auto s = bb::decode_detection_events_for_up_to_64_observables(matcher, ids, false);
        return {s.weight, uint8_t(s.obs_mask)};
    }
    void solve(Component& c, int cut, bool final) {
        ++stats_.solved;
        c.dirty = c.sensitive = false;
        boundary_.clear();
        for (auto v : c.vertices) {
            auto b = v.metric->monomer(cut - v.time, final);
            boundary_.push_back(b);
            c.sensitive |= b.cost < v.metric->boundary;
        }
        if (c.vertices.size() == 1) {
            c.score = {boundary_[0].cost, boundary_[0].obs};
            return;
        }
        if (c.vertices.size() == 2) {
            c.score = {boundary_[0].cost + boundary_[1].cost, uint8_t(boundary_[0].obs ^ boundary_[1].obs)};
            for (auto e : c.edges)
                if (e.cost < c.score.weight) c.score = {e.cost, e.obs};
            return;
        }
        if (int(c.vertices.size()) <= subset_limit_) {
            ++stats_.subset_solves;
            c.score = subsets(c);
        } else {
            ++stats_.blossom_solves;
            c.score = blossom(c);
        }
    }
    void accept(std::span<const uint32_t> events, int end, bool final, bool keep_edges) {
        if (!std::is_sorted(events.begin(), events.end())) {
            sorted_.assign(events.begin(), events.end());
            std::sort(sorted_.begin(), sorted_.end());
            events = sorted_;
        }
        int t = next_;
        uint32_t lower = graph_.offset(t), hi = graph_.offset(end + int(final));
        for (auto u : events) {
            if (u < lower || u >= hi) throw std::invalid_argument("Terminal outside block");
            while (u >= uint32_t(graph_.offset(t + 1)))
                ++t;
            add(u, t, keep_edges);
        }
    }
    void materialize_edges(Component& component) {
        for (size_t i = 0; i < component.vertices.size(); ++i) {
            auto v = component.vertices[i];
            for (auto e : v.metric->earlier) {
                auto hit = owner_.find(int(v.id) + e.delta);
                if (hit != owner_.end() && hit->second.component == &component)
                    component.edges.push_back({uint32_t(i), hit->second.index, e.cost, e.observable});
            }
        }
    }

public:
    explicit TerminalExactDecoder(const Graph& g, int subset_limit = 12)
        : graph_(g), metric_(g), subset_limit_(subset_limit) {
        if (auto* v = std::getenv("TERMINAL_MASKS")) masked_ = std::stoi(v) != 0;
        size_t width = 0;
        for (int t = 0; t <= g.rounds; ++t)
            width = std::max(width, size_t(g.offset(t + 1) - g.offset(t)));
        size_t cells =
            std::min<size_t>(g.offset(g.rounds + 1), width * (size_t(metric_.reach()) + g.distance + 3));
        live_words_.resize(std::bit_ceil(std::max<size_t>(2, (cells + 63) / 64 + 2)));
        if (subset_limit < 0 || subset_limit > 20)
            throw std::invalid_argument("Terminal subset limit must be 0..20");
    }
    void reset() {
        active_.clear();
        owner_.clear();
        std::fill(live_words_.begin(), live_words_.end(), LiveWord{});
        stats_ = {};
        permanent_ = published_ = {};
        next_ = 0;
        done_ = false;
    }
    void push(std::span<const uint32_t> events, bool final) {
        int end = std::min(graph_.rounds, next_ + graph_.distance);
        if (done_ || final != (end == graph_.rounds))
            throw std::invalid_argument("Invalid terminal prefix sequence");
        accept(events, end, final, true);
        stats_.peak_events = std::max(stats_.peak_events, owner_.size());
        size_t edges = 0;
        published_ = permanent_;
        for (auto it = active_.begin(); it != active_.end();) {
            auto* c = it->first;
            edges += c->edges.size();
            if (c->dirty || c->sensitive)
                solve(*c, end, final);
            else
                ++stats_.stable;
            published_ = sum(published_, c->score);
            if (final || c->expiry < end) {
                permanent_ = sum(permanent_, c->score);
                stats_.retired_events += c->vertices.size();
                ++stats_.retired_components;
                for (auto v : c->vertices) {
                    owner_.erase(v.id);
                    if (masked_) unmark(v.id);
                }
                it = active_.erase(it);
            } else
                ++it;
        }
        stats_.peak_edges = std::max(stats_.peak_edges, edges);
        next_ = end;
        done_ = final;
    }
    // Companion to a separate exact prefix solver. It keeps candidate
    // connectivity alone and constructs pair costs only when a component
    // leaves the future interaction cone. No open component is solved.
    void closed_components(std::span<const uint32_t> events, int start, int end, int lookback,
                           std::vector<uint32_t>& retired) {
        if (start != next_ || end <= start || end > graph_.rounds)
            throw std::invalid_argument("Out-of-order terminal ledger");
        accept(events, end, false, false);
        retired.clear();
        for (auto it = active_.begin(); it != active_.end();) {
            auto& c = *it->second;
            if (c.expiry >= end || int64_t(c.latest) + lookback >= end) {
                ++it;
                continue;
            }
            materialize_edges(c);
            solve(c, end, true);
            permanent_ = sum(permanent_, c.score);
            for (auto v : c.vertices) {
                retired.push_back(v.id);
                owner_.erase(v.id);
                if (masked_) unmark(v.id);
            }
            ++stats_.retired_components;
            stats_.retired_events += c.vertices.size();
            it = active_.erase(it);
        }
        next_ = end;
    }
    bool contains(uint32_t id) const { return owner_.contains(id); }
    Score closed_score() const { return permanent_; }
    int64_t weight() const { return published_.weight; }
    int prediction() const { return published_.observable; }
    const Stats& stats() const { return stats_; }
};
} // namespace sbb
