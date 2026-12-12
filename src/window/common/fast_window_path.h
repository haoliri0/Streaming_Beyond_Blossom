#pragma once

#include <fast_window_predecode.h>
#include <unordered_map>

namespace sbb::detail {

// Cache native paths on canonically equivalent rooted, oriented stencil
// neighborhoods. This includes boundaries and every incident integer cost.
class ShortPathCache {
    struct Signature {
        std::array<uint32_t, 13> value{};
        bool operator==(const Signature&) const = default;
    };
    struct Hash {
        size_t operator()(const Signature& s) const {
            size_t h = 0x9e3779b9;
            for (auto x : s.value)
                h = (h ^ x) * 1099511628211ULL;
            return h;
        }
    };
    std::vector<uint32_t> classes_;
    std::vector<int16_t> direction_;
    std::vector<uint32_t> lookup_;
    int shift_ = 0, directions_ = 0;

public:
    struct Path {
        int count = 0;
        std::array<int, 2> slot{};
    };

private:
    std::vector<Path> paths_{{}};

public:
    ShortPathCache(const CompactOneHop& pre, const bs::OneHopPredecoder::Grid& grid) {
        if (!pre.supports_cached_seeds()) return;
        const int n = grid.kinds.size();
        classes_.resize(n);
        for (int i = 0; i < n; ++i)
            if (grid.present[i]) classes_[i] = 1 + pre.class_id(i);
        int m = 0;
        std::vector<uint32_t> next(n);
        // For a two-edge path of cost <3*w_min, each search front
        // traverses at most two edges before native termination. A ball
        // of radius four about its oriented source contains both fronts.
        for (int depth = 0; depth < 4; ++depth) {
            std::unordered_map<Signature, uint32_t, Hash> unique;
            for (int i = 0; i < n; ++i)
                if (grid.present[i]) {
                    Signature row;
                    row.value[0] = classes_[i];
                    auto mask = grid.present[i] & ~grid.boundary_mask[i];
                    for (; mask; mask &= mask - 1) {
                        auto k = std::countr_zero(unsigned(mask));
                        row.value[k + 1] = classes_[ptrdiff_t(i) + grid.selected_offset(k)];
                    }
                    auto [it, fresh] = unique.try_emplace(row, unique.size() + 1);
                    next[i] = it->second;
                }
            m = unique.size();
            classes_.swap(next);
        }
        for (int i = 0; i < 12; ++i)
            shift_ = std::max(shift_, 2 * std::abs(int(grid.selected_offset(i))));
        direction_.assign(2 * shift_ + 1, -1);
        // Reserve the last direction for a true or artificial boundary.
        for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 12; ++j) {
                int k = shift_ + grid.selected_offset(i) + grid.selected_offset(j);
                if (direction_[k] < 0) direction_[k] = directions_++;
            }
        ++directions_;
        lookup_.resize(size_t(m + 1) * directions_);
    }
    int index(uint32_t cell, int delta, bool boundary) const {
        if (lookup_.empty()) return -1;
        int idx = boundary ? directions_ - 1
                           : (unsigned(delta + shift_) < direction_.size() ? direction_[delta + shift_] : -1);
        return idx < 0 ? -1 : int(classes_[cell]) * directions_ + idx;
    }
    const Path* find(int index) const {
        if (index < 0 || !lookup_[index]) return nullptr;
        return &paths_[lookup_[index]];
    }
    void insert(int index, const Path& path) {
        if (index < 0 || lookup_[index]) return;
        lookup_[index] = paths_.size();
        paths_.push_back(path);
    }
};
} // namespace sbb::detail
