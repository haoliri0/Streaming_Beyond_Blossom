#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <span>
#include <vector>
#include "lazy/sparse_nodes.h"
#include "beyond_blossom/unstructured/matcher/mwpm.h"

namespace sbb::detail {

// A settled top-level match (or boundary match) and its nested blossom cycles
// form one contribution. Operations below never mutate the BB primal/dual state.
class FusionAccounting {
    using Node = beyond_blossom::DetectorNode;
    using Region = beyond_blossom::GraphFillRegion;
    using Result = beyond_blossom::MatchingResult;

    Node* base_ = nullptr;
    lazy::SparseNodes* pool_ = nullptr;
    uint32_t physical(const Node* n) const { return pool_ ? pool_->id(n) : static_cast<uint32_t>(n - base_); }
    std::vector<uint8_t> changed_;
    std::vector<uint32_t> old_sources_;

    // Expand precisely the alternating internal edges BB would select during
    // destructive extraction, while leaving all historical parents intact.
    static Result internal(const Region* r, const Node* external_source) {
        Result out{0, r->radius.y_intercept()};
        const auto& cycle = r->blossom_children;
        if (cycle.empty()) return out;
        auto* exposed = external_source->region_that_arrived;
        while (exposed && exposed->blossom_parent != r)
            exposed = exposed->blossom_parent;
        auto pos = std::find_if(cycle.begin(), cycle.end(),
                                [exposed](const auto& c) { return c.region == exposed; });
        if (pos == cycle.end()) throw std::logic_error("Exposed source outside blossom");
        size_t i = static_cast<size_t>(pos - cycle.begin());
        out += internal(exposed, external_source);
        for (size_t k = 1; k < cycle.size(); k += 2) {
            const auto& a = cycle[(i + k) % cycle.size()];
            const auto& b = cycle[(i + k + 1) % cycle.size()];
            out.obs_mask ^= a.edge.obs_mask;
            out += internal(a.region, a.edge.loc_from);
            out += internal(b.region, a.edge.loc_to);
        }
        return out;
    }

    static Result component(const Region* r) {
        const auto& match = r->match;
        auto out = internal(r, match.edge.loc_from);
        out.obs_mask ^= match.edge.obs_mask;
        if (match.region) out += internal(match.region, match.edge.loc_to);
        return out;
    }

    void mark_sources(const Region* r) {
        if (r->blossom_children.empty()) {
            auto id = physical(r->shell_area.front());
            changed_[id] = 1;
            old_sources_.push_back(id);
        } else {
            for (const auto& c : r->blossom_children)
                mark_sources(c.region);
        }
    }

    void add_if_representative(uint32_t id, Result& out) const {
        const Node* seed = pool_ ? pool_->find(id) : base_ + id;
        const Region* r = seed->region_that_arrived_top;
        const auto& edge = r->match.edge;
        if (edge.loc_from == seed && (!edge.loc_to || seed < edge.loc_to)) out += component(r);
    }

public:
    void init(Node* base, size_t n, lazy::SparseNodes* pool = nullptr) {
        pool_ = pool;
        base_ = base;
        changed_.resize(n);
    }

    // Until the end of this block, all constituents of any settled component
    // are either already marked, or all belong to an unchanged old match.
    void invalidate(Region* r, uint32_t leaf_start, Result& total) {
        auto id = physical(r->match.edge.loc_from);
        if (id >= leaf_start || changed_[id]) return;
        const auto previous = component(r);
        total.weight -= previous.weight;
        total.obs_mask ^= previous.obs_mask;
        mark_sources(r);
        if (r->match.region) mark_sources(r->match.region);
    }

    void settle(std::span<const uint32_t> new_sources, Result& total) {
        for (auto id : new_sources)
            add_if_representative(id, total);
        for (auto id : old_sources_)
            add_if_representative(id, total);
        clear();
    }

    void clear() {
        for (auto id : old_sources_)
            changed_[id] = 0;
        old_sources_.clear();
    }
};

} // namespace sbb::detail
