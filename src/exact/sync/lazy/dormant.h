#pragma once
#include <cstdint>
#include <limits>
#include <vector>
#include "beyond_blossom/unstructured/matcher/mwpm.h"
#include "exact_accounting.h"
#include "topology.h"

namespace sbb::lazy {
using Node = beyond_blossom::DetectorNode;
using Mwpm = beyond_blossom::Mwpm;
using Result = beyond_blossom::MatchingResult;
using Region = beyond_blossom::GraphFillRegion;

// BB one-hop matches start as two frozen singleton regions (or one on a
// boundary), with no scheduled events. Their duals remain visible in every
// collision calculation. Promote a pair to ordinary revisable regions only
// when it actually collides or loses its artificial boundary.
class Dormant {
    static constexpr uint32_t boundary = UINT32_MAX;
    // Physical label 0 and the two virtual seam labels are the only
    // observables carried by a dormant direct match in this decoder.
    static uint32_t pack(uint64_t mask) { return (mask & 1) | ((mask >> 61) & 6); }
    static uint64_t unpack(uint32_t bits) { return (bits & 1) | (uint64_t(bits & 6) << 61); }
    struct Seed {
        uint32_t id, mate, radius, bits;
        uint64_t mask() const { return unpack(bits); }
    };
    Result* early_total_ = nullptr;
    Node* base_ = nullptr;
    SparseNodes* pool_ = nullptr;
    Node* get(uint32_t id) const { return pool_ ? pool_->get(id) : base_ + id; }
    uint32_t physical(const Node* n) const { return pool_ ? pool_->id(n) : static_cast<uint32_t>(n - base_); }
    Mwpm* core_ = nullptr;
    std::vector<uint64_t>* active_history_ = nullptr;
    std::vector<uint32_t> tags_;
    std::vector<Seed> seeds_;
    std::vector<uint32_t> active_leaf_;
    std::vector<Node*> roots_;
    uint32_t epoch_ = 2;
    uint32_t slot(const Node* n) const { return tags_[physical(n)] - epoch_; }
    static void publish(Node* node, Region* r, uint32_t radius, int growth) {
        r->radius = beyond_blossom::VaryingCT::from_base_and_growth(radius, growth);
        r->shell_area.push_back(node);
        node->reached_from_source = node;
        node->radius_of_arrival = 0;
        node->region_that_arrived = node->region_that_arrived_top = r;
        node->wrapped_radius_cached = 0;
    }
    Region* materialize_one(const Seed& seed) {
        auto* r = core_->flooder.region_arena.alloc_default_constructed();
        publish(get(seed.id), r, seed.radius, 0);
        active_history_->push_back(seed.id);
        tags_[seed.id] = epoch_ - 1;
        return r;
    }

public:
    void init(Mwpm& core, std::vector<uint64_t>& history, size_t size, SparseNodes* pool = nullptr) {
        pool_ = pool;
        core_ = &core;
        active_history_ = &history;
        base_ = core.flooder.graph.nodes.data();
        tags_.resize(size);
    }
    void bind_leaf(Node* origin, size_t length) {
        reset();
        base_ = origin;
        if (tags_.size() < length) tags_.resize(length);
    }
    // The source leaf owns independent BB arenas. Its remaining direct matches
    // are self-contained numeric records, so rebasing them preserves every
    // dormant dual and its ability to be reopened by a later native tree.
    void absorb(const Dormant& leaf, std::span<const uint32_t> global_ids, uint32_t base) {
        if (leaf.seeds_.empty()) return;
        const auto start = static_cast<uint32_t>(seeds_.size());
        seeds_.resize(size_t(start) + leaf.seeds_.size());
        for (uint32_t i = 0; i < global_ids.size(); ++i) {
            uint32_t id = global_ids[i], local = id - base;
            if (leaf.tags_[local] - leaf.epoch_ != i) continue;
            auto s = leaf.seeds_[i];
            s.id = id;
            if (s.mate != boundary) s.mate += start;
            seeds_[start + i] = s;
            tags_[id] = epoch_ + start + i;
        }
    }
    void reset() {
        const uint64_t next = uint64_t(epoch_) + seeds_.size() + 2;
        if (next + tags_.size() >= UINT32_MAX) {
            std::fill(tags_.begin(), tags_.end(), 0);
            epoch_ = 2;
        } else {
            epoch_ = static_cast<uint32_t>(next);
        }
        early_total_ = nullptr;
        seeds_.clear();
        active_leaf_.clear();
        roots_.clear();
    }
    // Adjacent empty vertices dominate a flood scan. With the hook installed,
    // one compact tag determines whether BB region pointers need to be read.
    void mark_native(const Node* n) { tags_[physical(n)] = epoch_ - 1; }
    bool native_id(uint32_t id) const { return tags_[id] == epoch_ - 1; }
    bool native(const Node* n) const { return native_id(physical(n)); }
    beyond_blossom::VaryingCT radius(const Node* n) const { return radius_id(physical(n)); }
    beyond_blossom::VaryingCT radius_id(uint32_t id) const {
        uint32_t k = tags_[id] - epoch_;
        return k < seeds_.size() ? beyond_blossom::VaryingCT::from_base_and_growth(seeds_[k].radius, 0)
                                 : beyond_blossom::VaryingCT{0};
    }
    // With both half-edge matches removed, a tight physical edge can join
    // their singleton duals immediately. Subsequent trees can still reopen
    // this pair. Both provisional boundary contributions have been accounted.
    void splice_boundary(uint32_t id, uint64_t here, uint64_t across, Result& total,
                         const Topology* topo = nullptr) {
        const uint32_t i = tags_[id] - epoch_;
        if (i >= seeds_.size()) return;
        auto& a = seeds_[i];
        if (a.mate != boundary || !(a.mask() & here)) return;
        const auto connect = [&](uint32_t other, uint32_t w, uint64_t mask) {
            const uint32_t j = tags_[other] - epoch_;
            if (j >= seeds_.size()) return false;
            auto& b = seeds_[j];
            if (b.mate != boundary || !(b.mask() & across) || uint64_t(a.radius) + b.radius != w)
                return false;
            total.obs_mask ^= a.mask() ^ b.mask() ^ mask;
            a.mate = j;
            b.mate = i;
            a.bits = b.bits = pack(mask);
            return true;
        };
        if (topo) {
            for (const auto& e : topo->at(id, Topology::whole))
                if (e.delta != Topology::boundary && connect(id + e.delta, e.weight, e.mask)) return;
        } else {
            const auto* n = base_ + id;
            for (size_t e = 0; e < n->neighbors.size(); ++e)
                if (n->neighbors[e] &&
                    connect(physical(n->neighbors[e]), n->neighbor_weights[e], n->neighbor_observables[e]))
                    return;
        }
    }
    void materialize(const Node* n, uint64_t require_mask = 0) { materialize_id(physical(n), require_mask); }
    void materialize_id(uint32_t id, uint64_t require_mask = 0) {
        uint32_t k = tags_[id] - epoch_;
        if (k >= seeds_.size()) return;
        const auto& seed = seeds_[k];
        if (require_mask && !(seed.mask() & require_mask)) return;
        if (early_total_) {
            early_total_->obs_mask ^= seed.mask();
            early_total_->weight -= seed.radius;
            active_leaf_.push_back(seed.id);
            if (seed.mate != boundary) {
                const auto& other = seeds_[seed.mate];
                early_total_->weight -= other.radius;
                active_leaf_.push_back(other.id);
            }
        }
        auto* r = materialize_one(seed);
        auto* u = get(seed.id);
        if (seed.mate == boundary) {
            r->match = {nullptr, {u, nullptr, seed.mask()}};
        } else {
            const auto& other = seeds_[seed.mate];
            auto* mate = materialize_one(other);
            r->add_match(mate, {u, get(other.id), seed.mask()});
        }
    }
    void begin_credit(Result& total) {
        early_total_ = &total;
        active_leaf_.clear();
    }
    void settle_credit(detail::FusionAccounting& acct, Result& total) {
        early_total_ = nullptr;
        acct.settle(active_leaf_, total);
    }
    template <class Pre> void import(const Pre& pre, std::span<const uint32_t> ids) {
        auto& core = *core_;
        if (pre.skipped) {
            for (auto u : ids) {
                auto* n = get(u);
                mark_native(n);
                core.create_detection_event(n);
                if (early_total_) active_leaf_.push_back(u);
                active_history_->push_back(u);
            }
            return;
        }
        const auto offset = static_cast<uint32_t>(seeds_.size());
        seeds_.resize(size_t(offset) + ids.size());
        roots_.clear();
        for (size_t i = 0; i < ids.size(); i++) {
            const uint32_t id = ids[i];
            const auto& x = pre.seeds[i];
            if (x.mate == Pre::UNMATCHED) {
                auto* n = get(id);
                auto* r = core.flooder.region_arena.alloc_default_constructed();
                mark_native(n);
                publish(n, r, x.radius, +1);
                auto* root = core.node_arena.alloc_unconstructed();
                new (root) beyond_blossom::AltTreeNode(r);
                r->alt_tree_node = root;
                roots_.push_back(n);
                active_history_->push_back(id);
                if (early_total_) active_leaf_.push_back(id);
            } else {
                uint32_t how = x.mate == Pre::BOUNDARY ? boundary : static_cast<uint32_t>(offset + x.mate);
                seeds_[offset + i] = {id, how, x.radius, pack(x.match_observables)};
                if (early_total_) {
                    early_total_->weight += x.radius;
                    if (how == boundary || i < x.mate) early_total_->obs_mask ^= x.match_observables;
                }
                tags_[id] = epoch_ + offset + static_cast<uint32_t>(i);
            }
        }
        for (auto* root : roots_)
            core.flooder.reschedule_events_at_detector_node(*root);
    }
    void settle(std::span<const uint32_t> incoming, detail::FusionAccounting& acct, Result& total) {
        active_leaf_.clear();
        for (uint32_t id : incoming) {
            uint32_t k = tags_[id] - epoch_;
            if (k >= seeds_.size()) {
                active_leaf_.push_back(id);
                continue;
            }
            const auto& s = seeds_[k];
            if (s.mate == boundary || id < seeds_[s.mate].id) {
                total.obs_mask ^= s.mask();
                total.weight += s.radius;
                if (s.mate != boundary) total.weight += seeds_[s.mate].radius;
            }
        }
        acct.settle(active_leaf_, total);
    }
};
} // namespace sbb::lazy
