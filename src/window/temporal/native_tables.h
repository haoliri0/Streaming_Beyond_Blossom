#pragma once
#include "shared_geometry.h"
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace sbb {
// Search can read weights and observable vectors many times, but never writes
// them in this uncorrelated, single-observable decoder. Preserve every entry,
// including absent directions and ordered observable lists.
template <class Grid> void compact_window_search_grid(Grid& g) {
    if (g.weights.empty()) return;
    std::unordered_map<uint64_t, std::vector<uint32_t>> buckets;
    auto indices = std::make_shared<std::vector<uint32_t>>(g.weights.size());
    std::vector<uint32_t> representatives;
    for (size_t cell = 0; cell < g.weights.size(); ++cell) {
        const auto& weights = g.weights[cell].values;
        const auto& labels = g.observables[cell];
        uint64_t hash = 14695981039346656037ull;
        for (size_t k = 0; k < weights.size(); ++k)
            hash = (hash ^ (uint64_t(weights[k]) * 2 + !labels[k].empty())) * 1099511628211ull;
        auto& alternatives = buckets[hash];
        auto found = std::find_if(alternatives.begin(), alternatives.end(), [&](uint32_t index) {
            const auto at = representatives[index];
            return weights == g.weights[at].values && labels == g.observables[at];
        });
        if (found != alternatives.end())
            (*indices)[cell] = *found;
        else {
            if (representatives.size() >= UINT32_MAX) throw std::length_error("Too many search-grid rows");
            auto index = uint32_t(representatives.size());
            representatives.push_back(uint32_t(cell));
            alternatives.push_back(index);
            (*indices)[cell] = index;
        }
    }
    g.weights.compact(representatives, indices);
    g.observables.compact(representatives, indices);
}

template <class Grid> struct WindowNativeTables {
    decltype(std::declval<Grid>().cell_node_indices) indices;
    decltype(std::declval<Grid>().kinds) kinds;
    decltype(std::declval<Grid>().present) present;
    decltype(std::declval<Grid>().boundary_mask) boundary;
    decltype(std::declval<Grid>().minimum_edge) minimum;
    decltype(std::declval<Grid>().weights) weights;
    decltype(std::declval<Grid>().observables) observables;
    explicit WindowNativeTables(const Grid& g)
        : indices(g.cell_node_indices), kinds(g.kinds), present(g.present), boundary(g.boundary_mask),
          minimum(g.minimum_edge), weights(g.weights), observables(g.observables) {}

    bool equivalent(const WindowNativeTables& other) const {
        auto same = [](const auto& a, const auto& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i] != b[i]) return false;
            return true;
        };
        if (weights.size() != other.weights.size()) return false;
        for (size_t i = 0; i < weights.size(); ++i)
            if (weights[i].values != other.weights[i].values) return false;
        return same(indices, other.indices) && same(kinds, other.kinds) && same(present, other.present) &&
               same(boundary, other.boundary) && same(minimum, other.minimum) &&
               same(observables, other.observables);
    }
    void bind(Grid& g) const {
        g.cell_node_indices.share_from(indices);
        g.kinds.share_from(kinds);
        g.present.share_from(present);
        g.boundary_mask.share_from(boundary);
        g.minimum_edge.share_from(minimum);
        g.weights.share_from(weights);
        g.observables.share_from(observables);
    }
};
template <class Grid>
std::shared_ptr<const void> share_window_native_grid(WindowTableRegistry& pool, std::vector<int> key,
                                                     Grid& grid) {
    auto local = std::make_shared<WindowNativeTables<Grid>>(grid);
    auto owner = pool.intern(std::move(key), local);
    if (owner != local) owner->bind(grid);
    return owner;
}
} // namespace sbb
