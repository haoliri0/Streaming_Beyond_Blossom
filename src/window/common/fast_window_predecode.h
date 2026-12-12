#pragma once

#include "beyond_blossom/structured/predecode/one_hop_predecoder.h"
#include "beyond_blossom/structured/grid/circuit_stencil.h"

#include <array>
#include <map>

namespace sbb::detail {
namespace bs = beyond_blossom::structured;

// BB's one-hop dual initialization with a plan-local table of immutable
// weight rows. Outside-candidate neighbors have zero radius, so a complete
// minimum is min(the static row minimum, w_j - r_j over occupied neighbors).
class CompactOneHop {
    struct Row {
        std::array<uint32_t, 12> weight;
        uint32_t min_weight;
        uint16_t present, boundary;
        auto operator<=>(const Row&) const = default;
    };
    std::vector<Row> table_;
    std::vector<uint16_t> row_;
    std::vector<uint16_t> masks_;
    std::array<std::vector<uint32_t>, 13> deferred_;
    using Grid = bs::OneHopPredecoder::Grid;
    using Seed = bs::PredecodeSeed;
    using RangeKernel = void (*)(CompactOneHop&, Grid&, std::span<Seed>, bs::OneHopPredecoder&, const void*);
#ifdef SBB_WINDOW_ASYNC_CSS
    RangeKernel kernel_ = nullptr, kernel16_ = nullptr, core_ = nullptr;
    int core_mode_ = 0;
    bool core_check_ = false;
    std::vector<uint16_t> by_detector_;
    std::vector<uint64_t> row_bits_;
#else
    RangeKernel kernel_ = nullptr, kernel16_ = nullptr;
#endif
    using MaskKernel = uint16_t (*)(const uint32_t*, uint16_t);
    MaskKernel mask_kernel_ = nullptr;
    std::span<const uint8_t> frozen_;
    size_t matched_frozen_ = 0;
    bool simple_ = false, saturation_ = false;
    std::vector<uint8_t> saturated_;

    template <int N, bs::CircuitStencilKind Stencil, class Rank, size_t... I>
    static inline uint16_t mask(const Rank* at, uint16_t present, std::index_sequence<I...>) {
        using Storage = bs::CircuitStorage<bs::CircuitStencil<Stencil>>;
        using Box = beyond_blossom::StaticGridBox<N, N, 1>;
        return present & ((uint16_t(at[Box::template offset<Storage::directions[I]>()] != 0) << I) | ...);
    }

    template <int N, bs::CircuitStencilKind Stencil, class Rank>
    static void run_kernel(CompactOneHop& p, Grid& g, std::span<Seed> seeds, bs::OneHopPredecoder& predecoder,
                           const void* ranks) {
        const auto* active = static_cast<const Rank*>(ranks);
        auto* offsets = g.predecode.offsets.data();
        const auto row = [&](uint32_t cell) -> const Row& { return p.table_[p.row_[cell]]; };
        auto mask_at = [&](uint32_t cell, const Row& r) {
            return mask<N, Stencil>(active + cell, r.present, std::make_index_sequence<12>{});
        };
        auto limit = [&](uint32_t cell, const Row& r, uint16_t bits) {
            auto bound = r.min_weight;
            while (bits) {
                unsigned k = std::countr_zero(bits);
                bits &= bits - 1;
                const auto j = active[cell + offsets[k]] - 1;
                bound = std::min(bound, r.weight[k] - seeds[j].radius);
            }
            return bound & ~uint32_t{1};
        };
        size_t matched = p.matched_frozen_;
        if (p.saturation_) p.saturated_.assign(seeds.size(), 0);
        auto saturate = [&](uint32_t i, uint16_t mask, const Row& r) {
            auto& x = seeds[i];
            if (p.saturation_ && p.saturated_[i]) return;
            if (p.simple_ && (!mask || !(mask & (mask - 1)))) {
                uint32_t bound = r.min_weight;
                if (mask) {
                    int k = std::countr_zero(mask);
                    bound = std::min(bound, r.weight[k] - seeds[active[x.cell + offsets[k]] - 1].radius);
                }
                x.radius = bound & ~uint32_t{1};
            } else
                x.radius = limit(x.cell, r, mask);
            if (p.saturation_) p.saturated_[i] = 1;
        };
        auto visit = [&](uint32_t i, uint16_t nearby, const Row& r) {
            auto& s = seeds[i];
            saturate(i, nearby, r);
            for (auto bits = nearby; bits; bits &= bits - 1) {
                unsigned k = std::countr_zero(bits);
                uint32_t j = active[s.cell + offsets[k]] - 1;
                auto& other = seeds[j];
                if (other.mate != Seed::UNMATCHED) continue;
                auto w = r.weight[k];
                if (s.radius + other.radius < w) {
                    const auto& rr = row(other.cell);
                    if (!p.saturation_ || !p.saturated_[j]) saturate(j, mask_at(other.cell, rr), rr);
                }
                if (s.radius + other.radius == w) {
                    s.mate = j;
                    other.mate = i;
                    s.match_slot = k;
                    other.match_slot = k ^ 1;
                    matched += 2;
                    return;
                }
            }
            if (r.boundary) {
                unsigned k = std::countr_zero(r.boundary);
                if (s.radius == r.weight[k]) {
                    s.mate = Seed::BOUNDARY;
                    s.match_slot = k;
                    ++matched;
                }
            }
        };
        p.masks_.resize(seeds.size());
        uint16_t used = 0;
        for (uint32_t i = 0; i < seeds.size(); ++i) {
            auto& s = seeds[i];
            if (s.mate != Seed::UNMATCHED || (i < p.frozen_.size() && p.frozen_[i])) continue;
            const auto& r = row(s.cell);
            uint16_t m = mask_at(s.cell, r);
            uint16_t options = m | r.boundary;
            if ((options & (options - 1)) == 0) {
                visit(i, m, r);
                continue;
            }
            unsigned degree = std::popcount(options);
            used |= uint16_t(1) << degree;
            p.masks_[i] = m;
            p.deferred_[degree].push_back(i);
        }
        for (; used; used &= used - 1) {
            auto& list = p.deferred_[std::countr_zero(used)];
            for (auto i : list)
                if (seeds[i].mate == Seed::UNMATCHED) visit(i, p.masks_[i], row(seeds[i].cell));
            list.clear();
        }
        // The packed import path reads seed radii and installs collision states.
        // Only the fixed parallel import API reads the auxiliary radii grid.
        predecoder.complete = matched == seeds.size();
        predecoder.result_pending = predecoder.complete;
    }

#ifdef SBB_WINDOW_ASYNC_CSS
    // Included in CompactOneHop. The packed solver preserves the native degree
    // buckets and rank order. A saturated unmatched radius cannot change because
    // an incident tight cap remains tight while all seed radii are nondecreasing.
    template <int N, bs::CircuitStencilKind S, size_t... K>
    static uint16_t row_mask(const uint64_t* words, uint32_t cell, uint16_t present,
                             std::index_sequence<K...>) {
        constexpr auto dirs = bs::CircuitStorage<bs::CircuitStencil<S>>::directions;
        const uint64_t* w = words + cell / N;
        unsigned x = cell % N;
        return present & ((uint16_t((w[beyond_blossom::SURFACE_OFFSETS[dirs[K]][1] +
                                       N * beyond_blossom::SURFACE_OFFSETS[dirs[K]][2]] >>
                                     (x + beyond_blossom::SURFACE_OFFSETS[dirs[K]][0])) &
                                    1)
                           << K) |
                          ...);
    }
    template <int N, bs::CircuitStencilKind S, size_t... I>
    static uint16_t collision_mask(const beyond_blossom::GridCollisionState* at, uint16_t present,
                                   std::index_sequence<I...>) {
        using Storage = bs::CircuitStorage<bs::CircuitStencil<S>>;
        using Box = beyond_blossom::StaticGridBox<N, N, 1>;
        return present &
               ((uint16_t(at[Box::template offset<Storage::directions[I]>()].top_region_id != 0) << I) | ...);
    }
    template <int N, bs::CircuitStencilKind S, int Parity, class Rank, size_t... I>
    static uint16_t half_cell_mask(const Rank* at, uint16_t present, std::index_sequence<I...>) {
        using Storage = bs::CircuitStorage<bs::CircuitStencil<S>>;
        using Box = beyond_blossom::StaticGridBox<N, N, 1>;
        return present &
               ((uint16_t(at[(Box::template offset<Storage::directions[I]>() + Parity) >> 1] != 0) << I) |
                ...);
    }
    template <int N, bs::CircuitStencilKind S, bool Bits, bool Collision = false, class Half = void>
    static void core_kernel(CompactOneHop& p, Grid& grid, std::span<Seed> seeds,
                            bs::OneHopPredecoder& decoder, const void* storage) {
        const auto* active = grid.predecode.active.data();
        const auto* offsets = grid.predecode.offsets.data();
        const auto* half =
            static_cast<const std::conditional_t<std::is_void_v<Half>, uint16_t, Half>*>(storage);
        auto rank = [&](uint32_t c) -> uint32_t {
            if constexpr (!std::is_void_v<Half>)
                return half[c >> 1];
            else if constexpr (Collision)
                return grid.collision_states[c].top_region_id;
            else
                return active[c];
        };
        if constexpr (Bits) {
            p.row_bits_.assign(grid.nt * grid.ny, 0);
            for (const auto& s : seeds)
                p.row_bits_[s.cell / N] |= uint64_t{1} << (s.cell % N);
        }
        auto mask_at = [&](const Seed& s, const Row& r) {
            if constexpr (!std::is_void_v<Half>) {
                const auto* at = half + (s.cell >> 1);
                return s.cell & 1 ? half_cell_mask<N, S, 1>(at, r.present, std::make_index_sequence<12>{})
                                  : half_cell_mask<N, S, 0>(at, r.present, std::make_index_sequence<12>{});
            } else if constexpr (Collision)
                return collision_mask<N, S>(grid.collision_states.data() + s.cell, r.present,
                                            std::make_index_sequence<12>{});
            else if constexpr (Bits)
                return row_mask<N, S>(p.row_bits_.data(), s.cell, r.present, std::make_index_sequence<12>{});
            else
                return mask<N, S>(active + s.cell, r.present, std::make_index_sequence<12>{});
        };
        auto row = [&](const Seed& s) -> const Row& { return p.table_[p.by_detector_[s.detector_id]]; };
        auto cap = [&](Seed& s, const Row& r, uint16_t m) {
            if (s.match_slot & 128) return;
            uint32_t bound = r.min_weight;
            for (; m && bound; m &= m - 1) {
                int k = std::countr_zero(m);
                bound = std::min(bound, r.weight[k] - seeds[rank(s.cell + offsets[k]) - 1].radius);
            }
            s.radius = bound;
            s.match_slot = 128;
        };
        size_t matched = 0;
        auto visit = [&](uint32_t i, const Row& r, uint16_t m) {
            auto& s = seeds[i];
            cap(s, r, m);
            for (; m; m &= m - 1) {
                unsigned slot = std::countr_zero(m), j = rank(s.cell + offsets[slot]) - 1;
                auto& other = seeds[j];
                if (other.mate != Seed::UNMATCHED) continue;
                auto w = r.weight[slot];
                if (s.radius + other.radius < w && !(other.match_slot & 128)) {
                    const auto& rr = row(other);
                    cap(other, rr, mask_at(other, rr));
                }
                if (s.radius + other.radius == w) {
                    s.mate = j;
                    s.match_slot = slot;
                    other.mate = i;
                    other.match_slot = slot ^ 1;
                    matched += 2;
                    return;
                }
            }
            if (r.boundary) {
                unsigned slot = std::countr_zero(r.boundary);
                if (s.radius == r.weight[slot]) {
                    s.mate = Seed::BOUNDARY;
                    s.match_slot = slot;
                    ++matched;
                }
            }
        };
        p.masks_.resize(seeds.size());
        unsigned used = 0;
        for (uint32_t i = 0; i < seeds.size(); ++i) {
            auto& s = seeds[i];
            if (s.mate != Seed::UNMATCHED) continue;
            const auto& r = row(s);
            auto m = mask_at(s, r);
            uint16_t options = m | r.boundary;
            if (!m && !options) {
                s.radius = r.min_weight;
                s.match_slot = 128;
                continue;
            }
            if ((options & (options - 1)) == 0) {
                visit(i, r, m);
                continue;
            }
            unsigned degree = std::popcount(options);
            used |= 1u << degree;
            p.masks_[i] = m;
            p.deferred_[degree].push_back(i);
        }
        for (; used; used &= used - 1) {
            auto& list = p.deferred_[std::countr_zero(used)];
            for (auto i : list)
                if (seeds[i].mate == Seed::UNMATCHED) visit(i, row(seeds[i]), p.masks_[i]);
            list.clear();
        }
        decoder.complete = matched == seeds.size();
        decoder.result_pending = decoder.complete;
    }
#endif
    template <int N, bs::CircuitStencilKind Stencil> void bind_strategy() {
#ifdef SBB_WINDOW_ASYNC_CSS
        if (core_mode_ == 1) core_ = &core_kernel<N, Stencil, false>;
        if constexpr (N < 64)
            if (core_mode_ == 2) core_ = &core_kernel<N, Stencil, true>;
#endif
        kernel_ = &run_kernel<N, Stencil, uint32_t>;
        kernel16_ = &run_kernel<N, Stencil, uint16_t>;
        mask_kernel_ = [](const uint32_t* a, uint16_t present) {
            return mask<N, Stencil>(a, present, std::make_index_sequence<12>{});
        };
    }
    template <int N> void bind(bs::CircuitStencilKind stencil) {
        if (stencil == bs::CircuitStencilKind::x)
            bind_strategy<N, bs::CircuitStencilKind::x>();
        else if (stencil == bs::CircuitStencilKind::z)
            bind_strategy<N, bs::CircuitStencilKind::z>();
    }

public:
    explicit CompactOneHop(Grid& grid) {
#ifdef SBB_WINDOW_ASYNC_CSS
        if (auto cfg = std::getenv("SBB_WINDOW_CORE_KERNEL")) core_mode_ = std::atoi(cfg);
        core_check_ = std::getenv("SBB_WINDOW_CORE_CHECK") != nullptr;
#endif
        if (auto c = std::getenv("SBB_WINDOW_SIMPLE_RADIUS")) simple_ = std::atoi(c);
        if (auto c = std::getenv("SBB_WINDOW_SATURATED")) saturation_ = std::atoi(c);
        if constexpr (bs::STRUCTURED_STORAGE_DIRECTIONS != 12) return;
        switch (grid.nx) {
#define SBB_BIND_N(N)                                                                                        \
    case N:                                                                                                  \
        bind<N>(grid.stencil_kind);                                                                          \
        break
            SBB_BIND_N(5);
            SBB_BIND_N(7);
            SBB_BIND_N(9);
            SBB_BIND_N(11);
            SBB_BIND_N(13);
            SBB_BIND_N(15);
            SBB_BIND_N(17);
            SBB_BIND_N(19);
            SBB_BIND_N(21);
            SBB_BIND_N(23);
            SBB_BIND_N(25);
            SBB_BIND_N(27);
            SBB_BIND_N(29);
            SBB_BIND_N(31);
            SBB_BIND_N(33);
            SBB_BIND_N(35);
            SBB_BIND_N(37);
            SBB_BIND_N(39);
            SBB_BIND_N(41);
            SBB_BIND_N(43);
            SBB_BIND_N(45);
            SBB_BIND_N(47);
            SBB_BIND_N(49);
            SBB_BIND_N(51);
            SBB_BIND_N(53);
            SBB_BIND_N(55);
            SBB_BIND_N(57);
            SBB_BIND_N(59);
            SBB_BIND_N(61);
            SBB_BIND_N(63);
            SBB_BIND_N(65);
            SBB_BIND_N(67);
            SBB_BIND_N(69);
            SBB_BIND_N(71);
            SBB_BIND_N(73);
            SBB_BIND_N(75);
            SBB_BIND_N(77);
            SBB_BIND_N(79);
            SBB_BIND_N(81);
            SBB_BIND_N(83);
#undef SBB_BIND_N
        }
        if (!kernel_) return;
        std::map<Row, uint16_t> ids;
        row_.resize(grid.present.size());
        for (size_t c = 0; c < row_.size(); ++c) {
            Row r{{}, UINT32_MAX, grid.present[c], grid.boundary_mask[c]};
            for (unsigned k = 0; k < 12; ++k)
                if (r.present & (1u << k)) {
                    r.weight[k] = grid.weights[c][k];
                    r.min_weight = std::min(r.min_weight, r.weight[k]);
                }
            auto [it, fresh] = ids.try_emplace(r, table_.size());
            if (fresh) {
                if (table_.size() > UINT16_MAX) throw std::length_error("Too many local weight classes");
                table_.push_back(r);
            }
            row_[c] = it->second;
        }
    }
#ifdef SBB_WINDOW_ASYNC_CSS
    template <class Component> void prepare_detector_rows(const Component& c) {
        if (!core_) return;
        by_detector_.resize(c.global_detectors.size());
        for (size_t i = 0; i < by_detector_.size(); ++i)
            by_detector_[i] = row_[c.mwpm.flooder.graph.node(i).grid_cell];
    }
#endif
    uint16_t occupied(const uint32_t* base, uint32_t cell) const {
        const auto& r = table_[row_[cell]];
        return mask_kernel_(base + cell, r.present & ~r.boundary);
    }
    uint32_t min_weight(uint32_t cell) const { return table_[row_[cell]].min_weight; }
    uint16_t boundary(uint32_t cell) const { return table_[row_[cell]].boundary; }
    uint32_t weight(uint32_t cell, int slot) const { return table_[row_[cell]].weight[slot]; }
    int class_id(size_t cell) const { return row_[cell]; }
    bool supports_cached_seeds() const { return kernel_ != nullptr; }
    void run(Grid& grid, bs::OneHopPredecoder& decoder, std::span<const uint8_t> frozen = {},
             size_t matched = 0, const uint16_t* ranks16 = nullptr) {
        frozen_ = frozen;
        matched_frozen_ = matched;
        if (!kernel_) {
            decoder.run(&grid);
            return;
        }
#ifdef SBB_WINDOW_ASYNC_CSS
        if (core_ && !ranks16 && frozen.empty() && !matched) {
            auto storage = decoder.seed_view.storage;
            if (core_check_) {
                std::vector<Seed> copy(storage.begin(), storage.end());
                kernel_(*this, grid, copy, decoder, grid.predecode.active.data());
                bool complete = decoder.complete;
                core_(*this, grid, storage, decoder, nullptr);
                for (size_t i = 0; i < copy.size(); ++i) {
                    auto& a = copy[i];
                    auto& b = storage[i];
                    if (a.radius != b.radius || a.mate != b.mate ||
                        (a.mate != Seed::UNMATCHED && a.match_slot != b.match_slot))
                        throw std::logic_error("Compiled one-hop kernel mismatch");
                }
                if (complete != decoder.complete)
                    throw std::logic_error("Compiled one-hop completion mismatch");
            } else
                core_(*this, grid, storage, decoder, nullptr);
            return;
        }
#endif
        if (ranks16)
            kernel16_(*this, grid, decoder.seed_view.storage, decoder, ranks16);
        else
            kernel_(*this, grid, decoder.seed_view.storage, decoder, grid.predecode.active.data());
    }
};
} // namespace sbb::detail
