#pragma once
#include "fast_exact_contacts.h"
#include <span>
#include <unordered_map>

namespace sbb {
// An expired terminal knows its complete set of potentially optimal partners.
// Force a pair if every possible alternative can be replaced locally, using
// the two old partners' metric edge or their separate physical boundaries.
class ExchangeRetirement {
    struct Adj {
        uint32_t id;
        int64_t cost;
        uint8_t obs;
        bool excluded = false;
    };
    struct Vertex {
        uint32_t id;
        int expiry;
        bool queued = false;
        const TerminalContacts::Row* metric;
        std::vector<Adj> adj;
    };
    using Due = std::pair<int, uint32_t>;
    const Graph& graph_;
    TerminalContacts geometry_;
    std::unordered_map<uint32_t, Vertex> live_;
    std::priority_queue<Due, std::vector<Due>, std::greater<Due>> due_;
    std::vector<uint32_t> queue_, sorted_;
    int next_ = 0;
    struct Link {
        const Vertex* peer;
        int64_t cost;
    };
    std::vector<Link> alternatives_, others_;
    int64_t physical_weight_ = 0;
    int observable_ = 0;
    size_t pairs_ = 0, monomers_ = 0, peak_ = 0, checks_ = 0, eliminated_ = 0, witness_tests_ = 0;
    int witness_limit_ = 0;
    int64_t bridge(const Vertex& a, const Vertex& b) const {
        auto it =
            std::lower_bound(a.adj.begin(), a.adj.end(), b.id, [](Adj x, uint32_t id) { return x.id < id; });
        int64_t cap = a.metric->boundary + b.metric->boundary;
        return it != a.adj.end() && it->id == b.id ? std::min(cap, it->cost) : cap;
    }
    void neighbors(const Vertex& a, uint32_t skip, std::vector<Link>& out) {
        out.clear();
        for (auto e : a.adj) {
            if (e.id == skip || e.excluded) continue;
            auto found = live_.find(e.id);
            if (found != live_.end() && e.cost <= a.metric->boundary + found->second.metric->boundary)
                out.push_back({&found->second, e.cost});
        }
    }
    bool can_force(const Vertex& u, const Vertex& v, int64_t price) {
        ++checks_;
        auto bu = u.metric->boundary, bv = v.metric->boundary;
        if (price > bu + bv) return false;
        neighbors(u, v.id, alternatives_);
        neighbors(v, u.id, others_);
        for (auto a : alternatives_)
            if (price + a.peer->metric->boundary > a.cost + bv) return false;
        for (auto b : others_)
            if (price + b.peer->metric->boundary > b.cost + bu) return false;
        for (auto a : alternatives_)
            for (auto b : others_) {
                if (a.peer == b.peer) continue; // two ordinary mates must differ
                if (price + bridge(*a.peer, *b.peer) > a.cost + b.cost) return false;
            }
        return true;
    }
    // If uv were used, expired w would have some known mate x (possibly its
    // physical boundary). Strictly cheaper uncrossings for every such x rule
    // out uv in every optimal completion. Excluded edges remain valid metric
    // paths in bridge(), so a witness may use them as feasible alternatives.
    bool excludes(const Vertex& u, const Vertex& v, int64_t uv, const Vertex& w) {
        ++witness_tests_;
        int64_t uw = bridge(u, w), vw = bridge(v, w);
        if (std::min(uw + v.metric->boundary, vw + u.metric->boundary) >= uv + w.metric->boundary)
            return false;
        for (auto e : w.adj) {
            if (e.excluded || e.id == u.id || e.id == v.id) continue;
            auto at = live_.find(e.id);
            if (at == live_.end()) continue;
            const auto& x = at->second;
            if (std::min(uw + bridge(v, x), vw + bridge(u, x)) >= uv + e.cost) return false;
        }
        return true;
    }
    std::vector<std::pair<int64_t, uint32_t>> witnesses_;
    void remove_dominated(Vertex& u, int end) {
        witnesses_.clear();
        for (auto e : u.adj) {
            if (e.excluded) continue;
            auto at = live_.find(e.id);
            if (at == live_.end() || at->second.expiry >= end) continue;
            witnesses_.emplace_back(e.cost, e.id);
        }
        size_t n = std::min(witnesses_.size(), size_t(witness_limit_));
        std::partial_sort(witnesses_.begin(), witnesses_.begin() + n, witnesses_.end());
        for (auto& e : u.adj) {
            if (e.excluded) continue;
            auto at = live_.find(e.id);
            if (at == live_.end()) continue;
            auto& v = at->second;
            for (size_t i = 0; i < n; ++i) {
                auto id = witnesses_[i].second;
                if (id == v.id || !excludes(u, v, e.cost, live_.at(id))) continue;
                e.excluded = true;
                auto peer = std::lower_bound(v.adj.begin(), v.adj.end(), u.id,
                                             [](Adj a, uint32_t b) { return a.id < b; });
                if (peer == v.adj.end() || peer->id != u.id)
                    throw std::logic_error("Missing symmetric candidate edge");
                peer->excluded = true;
                ++eliminated_;
                enqueue(v, end);
                break;
            }
        }
    }
    void enqueue(Vertex& v, int end) {
        if (v.queued || v.expiry >= end) return;
        v.queued = true;
        queue_.push_back(v.id);
    }
    void erase(uint32_t id, int end, std::vector<uint32_t>& removed) {
        auto it = live_.find(id);
        for (auto e : it->second.adj) {
            auto other = live_.find(e.id);
            if (other != live_.end()) enqueue(other->second, end);
        }
        removed.push_back(id);
        live_.erase(it);
    }

public:
    explicit ExchangeRetirement(const Graph& g) : graph_(g), geometry_(g) {
        if (auto* v = std::getenv("TERMINAL_EXCLUDE_WITNESSES"))
            witness_limit_ = std::clamp(std::stoi(v), 0, 128);
    }
    void reset() {
        live_.clear();
        due_ = {};
        queue_.clear();
        next_ = observable_ = 0;
        physical_weight_ = 0;
        pairs_ = monomers_ = peak_ = checks_ = eliminated_ = witness_tests_ = 0;
    }
    void close(std::span<const uint32_t> events, int start, int end, int lookback,
               std::vector<uint32_t>& removed) {
        if (start != next_ || end <= start || end > graph_.rounds)
            throw std::invalid_argument("Out-of-order exchange ledger");
        if (!std::is_sorted(events.begin(), events.end())) {
            sorted_.assign(events.begin(), events.end());
            std::sort(sorted_.begin(), sorted_.end());
            events = sorted_;
        }
        int t = start;
        uint32_t lower = graph_.offset(start), upper = graph_.offset(end);
        for (auto id : events) {
            if (id < lower || id >= upper)
                throw std::invalid_argument("Exchange terminal outside arrived block");
            while (id >= uint32_t(graph_.offset(t + 1)))
                ++t;
            auto& row = geometry_.row(id, t);
            int expiry = t + std::max(row.last_possible, lookback);
            auto [at, created] = live_.try_emplace(id, Vertex{id, expiry, false, &row, {}});
            if (!created) throw std::invalid_argument("Duplicate exchange terminal");
            auto& v = at->second;
            for (auto e : row.earlier) {
                auto q = live_.find(id + e.delta);
                if (q == live_.end()) continue;
                auto& p = q->second;
                if (e.cost > row.boundary + p.metric->boundary) continue;
                v.adj.push_back({p.id, e.cost, e.observable});
                p.adj.push_back({id, e.cost, e.observable});
            }
            due_.emplace(expiry, id);
        }
        peak_ = std::max(peak_, live_.size());
        removed.clear();
        queue_.clear();
        while (!due_.empty() && due_.top().first < end) {
            auto id = due_.top().second;
            due_.pop();
            auto at = live_.find(id);
            if (at != live_.end()) enqueue(at->second, end);
        }
        while (!queue_.empty()) {
            uint32_t id = queue_.back();
            queue_.pop_back();
            auto at = live_.find(id);
            if (at == live_.end()) continue;
            auto& u = at->second;
            u.queued = false;
            if (witness_limit_) remove_dominated(u, end);
            bool monomer = true, matched = false;
            for (auto e : u.adj) {
                if (e.excluded) continue;
                auto hit = live_.find(e.id);
                if (hit == live_.end()) continue;
                auto& v = hit->second;
                if (e.cost < u.metric->boundary + v.metric->boundary) monomer = false;
                if (v.expiry >= end || !can_force(u, v, e.cost)) continue;
                physical_weight_ += e.cost;
                observable_ ^= e.obs;
                ++pairs_;
                erase(e.id, end, removed);
                erase(id, end, removed);
                matched = true;
                break;
            }
            if (!matched && monomer) {
                physical_weight_ += u.metric->boundary;
                observable_ ^= u.metric->boundary_observable;
                ++monomers_;
                erase(id, end, removed);
            }
        }
        next_ = end;
    }
    int64_t weight() const { return physical_weight_; }
    int prediction() const { return observable_; }
    bool contains(uint32_t id) const { return live_.contains(id); }
    size_t peak() const { return peak_; }
    size_t pairs() const { return pairs_; }
    size_t monomers() const { return monomers_; }
    size_t checks() const { return checks_; }
    size_t excluded() const { return eliminated_; }
    size_t witness_tests() const { return witness_tests_; }
    size_t retained() const { return live_.size(); }
};
} // namespace sbb
