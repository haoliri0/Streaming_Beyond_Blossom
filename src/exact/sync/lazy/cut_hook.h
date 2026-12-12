#pragma once
#include <cstdint>
#include <utility>
#include "dormant.h"
#include "topology.h"
namespace beyond_blossom {
class DetectorNode;
}
namespace sbb::lazy {
using Node = beyond_blossom::DetectorNode;

// Two open boundary bands per caller. Node pointers are in one stable arena.
struct Band {
    const Node *lo = nullptr, *hi = nullptr;
    void* owner = nullptr;
    void (*activate)(void*, const Node*) = nullptr;
    const Node* split = nullptr;
    uint32_t first_id = 0, end_id = 0, split_id = 0;
    void (*activate_id)(void*, uint32_t) = nullptr;
    Topology::Side side_id(uint32_t id) const {
        if (owner && id >= first_id && id < end_id)
            return id < split_id ? Topology::prefix : Topology::suffix;
        return Topology::whole;
    }
    void probe_id(uint32_t id) const {
        if (owner && id >= first_id && id < end_id) activate_id(owner, id);
    }
    Topology::Side side(const Node* n) const {
        if (owner && n >= lo && n < hi) return n < split ? Topology::prefix : Topology::suffix;
        return Topology::whole;
    }
    void probe(const Node* n) const {
        if (owner && n >= lo && n < hi) activate(owner, n);
    }
};
struct Bands {
    Band left, right;
    Dormant* dormant = nullptr;
    bool cache_occupancy = false;
    const Topology* topology = nullptr;
    Node* base = nullptr;
    SparseNodes* pool = nullptr;
    uint32_t physical(const Node& n) const { return pool ? pool->id(&n) : uint32_t(&n - base); }
    std::span<const Topology::Arc> row_id(uint32_t id) const {
        auto side = left.side_id(id);
        if (side == Topology::whole) side = right.side_id(id);
        return topology->at(id, side);
    }
    auto row(const Node& n) const {
        if (pool) return row_id(pool->id(&n));
        auto side = left.side(&n);
        if (side == Topology::whole) side = right.side(&n);
        return topology->at(static_cast<uint32_t>(&n - base), side);
    }
    void probe_id(uint32_t id) const {
        left.probe_id(id);
        right.probe_id(id);
    }
    void probe(const Node* n) const {
        if (pool)
            probe_id(pool->id(n));
        else {
            left.probe(n);
            right.probe(n);
        }
    }
};
inline thread_local const Bands* current = nullptr;
struct Binding {
    const Bands* old;
    explicit Binding(const Bands* value) : old(std::exchange(current, value)) {}
    ~Binding() { current = old; }
};
inline auto radius(const Node* n) {
    if (!n->region_that_arrived_top && current && current->dormant) return current->dormant->radius(n);
    return n->local_radius();
}
inline void arrive(const Node* n) {
    if (current && current->cache_occupancy) current->dormant->mark_native(n);
}
inline auto growing_radius(const Node* n) {
    if (current && current->cache_occupancy && !current->dormant->native(n))
        return beyond_blossom::VaryingCT{0};
    return radius(n);
}
inline auto neighbor_state(const Node& src, const Node& neighbor) {
    if (current && current->cache_occupancy && !current->dormant->native(&neighbor))
        return std::pair{false, current->dormant->radius(&neighbor)};
    return std::pair{src.has_same_owner_as(neighbor), radius(&neighbor)};
}
inline Node* neighbor(Node& n, size_t i) {
    if (!current || !current->topology) return n.neighbors[i];
    auto delta = current->row(n)[i].delta;
    if (delta == Topology::boundary) return nullptr;
    return current->pool ? current->pool->get(current->pool->id(&n) + delta) : &n + delta;
}
inline auto mask(const Node& n, size_t i) {
    return current && current->topology ? current->row(n)[i].mask : n.neighbor_observables[i];
}
inline auto reverse_slot(Node& n, Node* other) {
    if (!current || !current->topology) return n.index_of_neighbor(other);
    auto row = current->row(n);
    auto d = current->pool ? int64_t(current->pool->id(other)) - current->pool->id(&n) : other - &n;
    for (size_t i = 0; i < row.size(); ++i)
        if (row[i].delta == d) return i;
    throw std::logic_error("Missing reverse physical arc");
}
template <bool sparse>
inline std::pair<size_t, beyond_blossom::cumulative_time_int> scan_rows(const Node& n,
                                                                        beyond_blossom::VaryingCT rad) {
    using Time = beyond_blossom::cumulative_time_int;
    Time best = std::numeric_limits<Time>::max();
    size_t slot = SIZE_MAX;
    const uint32_t id = current->physical(n);
    const auto row = sparse ? current->row_id(id) : current->row(n);
    size_t begin = !row.empty() && row[0].delta == Topology::boundary;
    if (rad.is_growing()) {
        if (begin) {
            best = row[0].weight - rad.y_intercept();
            slot = 0;
        }
        for (size_t j = begin; j < row.size(); ++j) {
            auto [same, other] = [&] {
                if constexpr (sparse) {
                    uint32_t v = id + row[j].delta;
                    if (!current->dormant->native_id(v))
                        return std::pair{false, current->dormant->radius_id(v)};
                    const auto* node = current->pool->find(v);
                    return std::pair{n.has_same_owner_as(*node), node->local_radius()};
                } else
                    return neighbor_state(n, *(&n + row[j].delta));
            }();
            if (same || other.is_shrinking()) continue;
            Time t = row[j].weight - rad.y_intercept() - other.y_intercept();
            if (other.is_growing()) t >>= 1;
            if (t < best) {
                best = t;
                slot = j;
            }
        }
    } else {
        for (size_t j = begin; j < row.size(); ++j) {
            auto other = [&] {
                if constexpr (sparse) {
                    uint32_t v = id + row[j].delta;
                    if (!current->dormant->native_id(v)) return beyond_blossom::VaryingCT{0};
                    return current->pool->find(v)->local_radius();
                } else
                    return growing_radius(&n + row[j].delta);
            }();
            if (!other.is_growing()) continue;
            Time t = row[j].weight - rad.y_intercept() - other.y_intercept();
            if (t < best) {
                best = t;
                slot = j;
            }
        }
    }
    return {slot, best};
}
inline auto implicit_scan(const Node& n, beyond_blossom::VaryingCT r) {
    return current->pool ? scan_rows<true>(n, r) : scan_rows<false>(n, r);
}
inline void promote(const Node* n) {
    if (!n->region_that_arrived && current && current->dormant) current->dormant->materialize(n);
}
inline void probe(const Node* n) {
    if (current) current->probe(n);
}
} // namespace sbb::lazy
